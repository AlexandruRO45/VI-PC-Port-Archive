//! Diagnostics: when each submission began and ended on the card, for the
//! timeline (`crate::timeline`). Lists made ahead, each a timestamp and its
//! way into memory the PC reads, go ahead of and behind every submission
//! while the timeline records.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use windows::core::Interface;

use super::*;

const LEGACY_SLOTS: usize = 1024;
const PROFILE_SLOTS: usize = 768;
const PENDING: u64 = u64::MAX;

struct Stamps {
    /// The first half the lists that go ahead, then those that go behind.
    lists: Vec<ID3D12CommandList>,
    /// The mapping of what they write, a tick count each.
    back: usize,
    /// Keeps it all.
    _kept: (ID3D12CommandAllocator, ID3D12QueryHeap, ID3D12Resource),
    /// The card's ticks and the PC's counter at one moment.
    calibrated: (u64, u64),
    /// Zero: unused. `PENDING`: reserved but not yet covered by a fence.
    fences: Vec<AtomicU64>,
}

// SAFETY: free-threaded objects, and a mapping only read.
unsafe impl Send for Stamps {}
// SAFETY: as above.
unsafe impl Sync for Stamps {}

static STAMPS: OnceLock<Option<Stamps>> = OnceLock::new();
static NEXT: AtomicUsize = AtomicUsize::new(0);
static RESERVE: Mutex<()> = Mutex::new(());

/// Makes the lists, before the recording begins.
pub(crate) fn timeline_ready() {
    let Some(host) = host() else {
        return;
    };
    let bounded = crate::timeline::profiling();
    super::gpu_samples::init(host);
    STAMPS.get_or_init(|| {
        match host.make_stamps(if bounded { PROFILE_SLOTS } else { LEGACY_SLOTS }) {
            Ok(stamps) => Some(stamps),
            Err(e) => {
                tracing::warn!(error = %e, "the timeline is without the card's times");
                None
            }
        }
    });
}

/// The place of the next submission's stamps, if the timeline records.
pub(super) fn take() -> Option<usize> {
    if !crate::timeline::on() {
        return None;
    }
    let stamps = STAMPS.get()?.as_ref()?;
    let _reserve = RESERVE.lock().unwrap_or_else(|e| e.into_inner());
    if !crate::timeline::on() {
        return None;
    }
    let at = NEXT.fetch_add(1, Ordering::Relaxed);
    stamps.fences.get(at)?.store(PENDING, Ordering::Release);
    Some(at)
}

/// Called only after enqueuing a successful signal covering both resolves.
pub(super) fn mark(at: Option<usize>, fence: u64) {
    if let Some(at) = at
        && let Some(Some(stamps)) = STAMPS.get()
    {
        stamps.fences[at].store(fence, Ordering::Release);
    }
}

/// The list that goes ahead of the submission at `at`, and the one behind.
pub(super) fn lists(at: usize) -> Option<(ID3D12CommandList, ID3D12CommandList)> {
    let stamps = STAMPS.get()?.as_ref()?;
    Some((
        stamps.lists[at].clone(),
        stamps.lists[stamps.fences.len() + at].clone(),
    ))
}

/// By place, from when to when a submission ran on the card, in ticks of
/// the PC's counter. Once the card has run them.
pub(crate) fn timeline_stamps(clock: Option<TraceClock>) -> Vec<(u64, u64)> {
    clock.map_or_else(Vec::new, |clock| times(timeline_stamps_attempted(), clock))
}

pub(crate) fn timeline_stamps_attempted() -> usize {
    NEXT.load(Ordering::Relaxed)
}

pub(crate) fn timeline_clock() -> Option<TraceClock> {
    let (stamps, host) = (STAMPS.get()?.as_ref()?, host()?);
    let (mut card, mut pc) = (0, 0);
    // SAFETY: queue queries with valid output pointers.
    let gpu_hz = unsafe {
        host.queue.GetClockCalibration(&mut card, &mut pc).ok()?;
        host.queue.GetTimestampFrequency().ok()?
    };
    TraceClock::fit(
        stamps.calibrated,
        (card, pc),
        gpu_hz,
        crate::timeline::tick_frequency(),
    )
}

/// The stamps are used from the first again, for the next timeline.
pub(crate) fn timeline_restart() {
    let _reserve = RESERVE.lock().unwrap_or_else(|e| e.into_inner());
    if let (Some(Some(stamps)), Some(host)) = (STAMPS.get(), host()) {
        // SAFETY: query only; no GPU wait.
        let completed = unsafe { host.fence.GetCompletedValue() };
        if stamps.fences.iter().any(|f| {
            let fence = f.load(Ordering::Acquire);
            fence != 0 && !readable(fence, completed)
        }) {
            // Future legacy captures can use remaining slots and try again.
            return;
        }
        for fence in &stamps.fences {
            fence.store(0, Ordering::Relaxed);
        }
    }
    NEXT.store(0, Ordering::Relaxed);
}

pub(super) fn readable(fence: u64, completed: u64) -> bool {
    fence != 0 && fence != PENDING && completed != u64::MAX && fence <= completed
}

/// A fit shared by submission brackets and in-list brackets on the direct queue.
#[derive(Clone, Copy)]
pub(crate) struct TraceClock {
    gpu: u64,
    qpc: u64,
    qpc_per_gpu_tick: f64,
    qpc_hz: u64,
}

impl TraceClock {
    fn fit(first: (u64, u64), last: (u64, u64), gpu_hz: u64, qpc_hz: u64) -> Option<Self> {
        if gpu_hz == 0 || qpc_hz == 0 {
            return None;
        }
        let delta_gpu = last.0.saturating_sub(first.0);
        let delta_qpc = last.1.saturating_sub(first.1);
        let qpc_per_gpu_tick = if delta_gpu > 0 && delta_qpc > 0 {
            delta_qpc as f64 / delta_gpu as f64
        } else {
            qpc_hz as f64 / gpu_hz as f64
        };
        Some(Self {
            gpu: last.0,
            qpc: last.1,
            qpc_per_gpu_tick,
            qpc_hz,
        })
    }

    pub(super) fn time(self, ticks: u64) -> u64 {
        let delta = (i128::from(ticks) - i128::from(self.gpu)) as f64;
        let qpc = i128::from(self.qpc).saturating_add((delta * self.qpc_per_gpu_tick).round() as i128);
        qpc.clamp(0, i128::from(u64::MAX)) as u64
    }

    pub(super) fn duration_us(self, ticks: u64) -> f64 {
        ticks as f64 * self.qpc_per_gpu_tick * 1e6 / self.qpc_hz as f64
    }
}

/// The first `taken` of them.
fn times(taken: usize, clock: TraceClock) -> Vec<(u64, u64)> {
    let (Some(Some(stamps)), Some(host)) = (STAMPS.get(), host()) else {
        return Vec::new();
    };
    // SAFETY: plain query on the execution fence.
    let completed = unsafe { host.fence.GetCompletedValue() };
    let room = stamps.fences.len();
    (0..taken.min(room))
        .map(|at| {
            if !readable(stamps.fences[at].load(Ordering::Acquire), completed) {
                return (0, 0);
            }
            // SAFETY: only this retired pair is read; the export owns reuse.
            let (from, to) = unsafe {
                let back = stamps.back as *const u64;
                (
                    back.add(at).read_volatile(),
                    back.add(room + at).read_volatile(),
                )
            };
            if from == 0 || to < from {
                (0, 0)
            } else {
                (clock.time(from), clock.time(to))
            }
        })
        .collect()
}

impl Host {
    fn make_stamps(&self, room: usize) -> windows::core::Result<Stamps> {
        let (buffer, back) = self.timestamp_readback(16 * room as u64)?;
        // SAFETY: new query heap, allocator and lists; valid resolve offsets.
        unsafe {
            let mut heap: Option<ID3D12QueryHeap> = None;
            self.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: 2 * room as u32,
                    NodeMask: 0,
                },
                &mut heap,
            )?;
            let heap = heap.ok_or_else(windows::core::Error::empty)?;
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let mut lists = Vec::with_capacity(2 * room);
            for at in 0..2 * room as u32 {
                let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &allocator,
                    None,
                )?;
                list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, at);
                list.ResolveQueryData(
                    &heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    at,
                    1,
                    &buffer,
                    u64::from(at) * 8,
                );
                list.Close()?;
                lists.push(list.cast()?);
            }
            let (mut card, mut pc) = (0, 0);
            self.queue.GetClockCalibration(&mut card, &mut pc)?;
            Ok(Stamps {
                lists,
                back,
                _kept: (allocator, heap, buffer),
                calibrated: (card, pc),
                fences: (0..room).map(|_| AtomicU64::new(0)).collect(),
            })
        }
    }

    pub(super) fn timestamp_readback(
        &self,
        size: u64,
    ) -> windows::core::Result<(ID3D12Resource, usize)> {
        let buffer = self
            .read_back_buffer(size)
            .ok_or_else(windows::core::Error::empty)?;
        let mut mapped = std::ptr::null_mut();
        // SAFETY: CPU-readable buffer and a valid output pointer. Only fence-retired ranges are read.
        unsafe { buffer.Map(0, None, Some(&mut mapped))? };
        if mapped.is_null() {
            return Err(windows::core::Error::empty());
        }
        Ok((buffer, mapped as usize))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Submission and in-list brackets must align on the same calibrated clock.
    #[test]
    fn a_submissions_times_are_the_pcs() {
        let Some(host) = host() else {
            assert!(
                std::env::var_os("VICTORY_REQUIRE_GPU").is_none(),
                "D3D12 adapter unavailable"
            );
            return;
        };
        if std::env::var_os("VICTORY_REQUIRE_GPU").is_some() {
            let (adapter, name, _) =
                victory_shader::emit::host::hardware_adapter().expect("hardware adapter");
            if let Ok(requested) = std::env::var("VICTORY_ADAPTER") {
                assert!(name.to_lowercase().contains(&requested.to_lowercase()), "{name}");
            }
            // SAFETY: plain queries of the selected adapter and device.
            unsafe {
                let expected = adapter.GetDesc1().unwrap().AdapterLuid;
                let actual = host.device.GetAdapterLuid();
                assert_eq!((actual.HighPart, actual.LowPart), (expected.HighPart, expected.LowPart));
            }
            println!("Timestamp fixture adapter: {name}");
        }
        timeline_ready();
        let (ahead, behind) = lists(5).expect("submission query lists");
        let probe =
            super::super::gpu_samples::Probe::new(host).expect("in-list query heap and readback");
        let (allocator, list) = host.make_prelude().expect("direct list");
        // SAFETY: private allocator and list; first use since creation.
        let id = unsafe {
            allocator.Reset().unwrap();
            list.Reset(&allocator, None).unwrap();
            let sample = probe.begin(&list, "fixture", false).unwrap();
            let id = sample.id;
            drop(sample);
            list.Close().unwrap();
            id
        };
        let sent = crate::timeline::ticks();
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Behind every submission published and not sent yet
            // (`VICTORY_SUBMIT_SPLIT`), whose fence values are lower.
            super::wait_sent();
            *submitted += 1;
            // SAFETY: closed lists; the fence and event are the host's, under
            // its lock.
            unsafe {
                host.queue.ExecuteCommandLists(&[
                    Some(ahead),
                    Some(list.cast().unwrap()),
                    Some(behind),
                ]);
                host.queue.Signal(&host.fence, *submitted).unwrap();
                mark(Some(5), *submitted);
                probe.mark(&[id], Some(*submitted));
                host.fence
                    .SetEventOnCompletion(*submitted, host.event)
                    .unwrap();
                assert_eq!(WaitForSingleObject(host.event, 10_000), windows::Win32::Foundation::WAIT_OBJECT_0);
            }
        }
        let done = crate::timeline::ticks();
        let clock = timeline_clock().expect("direct queue calibration");
        let times = times(6, clock);
        assert_eq!(times[4], (0, 0), "not run");
        let (from, to) = times[5];
        // (The two clocks agree to some tens of microseconds.)
        let near = crate::timeline::tick_frequency() / 5_000;
        assert!(
            from <= to && from + near >= sent && to <= done + near,
            "{sent} {from} {to} {done}"
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gpu-samples.tsv");
        probe
            .write(host, &path, (sent.saturating_sub(near), done + near), clock)
            .unwrap();
        let tsv = std::fs::read_to_string(&path).unwrap();
        let row: Vec<_> = tsv
            .lines()
            .nth(2)
            .expect("in-list timestamp bracket")
            .split('\t')
            .collect();
        let start = row[2].parse::<u64>().unwrap();
        let end = row[3].parse::<u64>().unwrap();
        assert!(
            from <= start && start <= end && end <= to,
            "{from} {start} {end} {to}"
        );
        probe.mark(&[id], None);
        probe.write(host, &path, (0, u64::MAX), clock).unwrap();
        assert_eq!(std::fs::read_to_string(path).unwrap().lines().count(), 2);
    }

    #[test]
    fn clock_uses_the_measured_rate_and_preserves_large_counter_values() {
        let origin = 9_007_199_254_740_993;
        let clock = TraceClock::fit((100, origin), (200, origin + 300), 10, 1_000_000).unwrap();
        assert_eq!(clock.time(101), origin + 3);
        assert_eq!(clock.time(199), origin + 297);
        assert_eq!(clock.duration_us(4), 12.0);
        let nominal = TraceClock::fit((200, origin), (200, origin), 10, 30).unwrap();
        assert_eq!(nominal.time(199), origin - 3);
    }

    #[test]
    fn only_a_completed_live_fence_is_readable() {
        assert!(!readable(0, 9));
        assert!(!readable(PENDING, 9));
        assert!(!readable(10, 9));
        assert!(!readable(1, u64::MAX));
        assert!(readable(9, 9));
    }
}
