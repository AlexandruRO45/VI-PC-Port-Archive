//! Sparse diagnostic brackets in existing direct lists. Export never drains the queue.

use super::{Host, host, stamps};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;

const CAPACITY: usize = 2048;
const DRAW_STRIDE: usize = 128;
const PENDING: u64 = u64::MAX;

struct Row {
    kind: &'static str,
    fence: u64,
}

pub(super) struct Probe {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    address: usize,
    rows: Mutex<Vec<Row>>,
    commands: AtomicUsize,
    overflow: AtomicUsize,
}

static PROBE: OnceLock<Option<Probe>> = OnceLock::new();

pub(super) fn init(host: &Host) {
    if crate::timeline::profiling()
        && !super::timing()
        && crate::switch::on("VICTORY_FRAME_TRACE_GPU_SAMPLES")
    {
        PROBE.get_or_init(|| {
            Probe::new(host)
                .map_err(|error| tracing::warn!(%error, "in-list GPU timestamp probe unavailable"))
                .ok()
        });
    }
}

pub(super) fn enabled() -> bool {
    PROBE.get().is_some_and(Option::is_some)
}

impl Probe {
    pub(super) fn new(host: &Host) -> windows::core::Result<Self> {
        let (back, address) = host.timestamp_readback(CAPACITY as u64 * 16)?;
        let mut heap = None;
        // SAFETY: private query storage and a valid output pointer.
        unsafe {
            host.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: (CAPACITY * 2) as u32,
                    NodeMask: 0,
                },
                &mut heap,
            )?;
        }
        Ok(Self {
            heap: heap.ok_or_else(windows::core::Error::empty)?,
            back,
            address,
            rows: Mutex::new(Vec::with_capacity(CAPACITY)),
            commands: AtomicUsize::new(0),
            overflow: AtomicUsize::new(0),
        })
    }

    pub(super) fn begin<'a>(
        &'a self,
        list: &'a ID3D12GraphicsCommandList,
        kind: &'static str,
        sparse: bool,
    ) -> Option<Sample<'a>> {
        if sparse {
            let n = self.commands.fetch_add(1, Ordering::Relaxed) as u64;
            // Avoid always sampling the same position in a periodic command stream.
            let mixed = (n ^ (n >> 17)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            if mixed >> (64 - DRAW_STRIDE.trailing_zeros()) != 0 {
                return None;
            }
        }
        let id = {
            let mut rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
            if rows.len() == CAPACITY {
                self.overflow.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let id = rows.len() as u32;
            rows.push(Row {
                kind,
                fence: PENDING,
            });
            id
        };
        // SAFETY: the owner is recording an open direct list. The query slot is unique.
        unsafe { list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, id * 2) };
        Some(Sample {
            probe: self,
            list,
            id,
        })
    }

    /// Invalidate before each enqueue (including replays), then publish the
    /// newest fence only after it has been enqueued. The snapshot takes the
    /// same lock, so it cannot read while a replay is being enqueued.
    pub(super) fn mark(&self, ids: &[u32], fence: Option<u64>) {
        let mut rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
        for &id in ids {
            rows[id as usize].fence = fence.unwrap_or(PENDING);
        }
    }

    fn snapshot(
        &self,
        host: &Host,
        (lo, hi): (u64, u64),
        clock: stamps::TraceClock,
    ) -> (usize, usize, Vec<Reading>) {
        let rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: plain fence query. Each range is read only after its newest resolve retired.
        let completed = unsafe { host.fence.GetCompletedValue() };
        let mut readings = Vec::new();
        let mut ready = 0;
        for (i, row) in rows
            .iter()
            .enumerate()
            .filter(|(_, row)| stamps::readable(row.fence, completed))
        {
            // SAFETY: within the mapping and protected by the retired fence and row lock.
            let (first, last) = unsafe {
                let data = (self.address as *const u64).add(i * 2);
                (data.read_volatile(), data.add(1).read_volatile())
            };
            if first == 0 || last < first {
                continue;
            }
            ready += 1;
            let (start, end) = (clock.time(first), clock.time(last));
            if start >= lo && end <= hi {
                readings.push(Reading {
                    kind: row.kind,
                    fence: row.fence,
                    start,
                    end,
                    us: clock.duration_us(last - first),
                });
            }
        }
        (rows.len(), ready, readings)
    }

    pub(super) fn write(
        &self,
        host: &Host,
        path: &Path,
        window: (u64, u64),
        clock: stamps::TraceClock,
    ) -> io::Result<()> {
        let (total, ready, readings) = self.snapshot(host, window, clock);
        let partial = path.with_extension("tsv.partial");
        {
            let mut out = io::BufWriter::new(std::fs::File::create(&partial)?);
            let overflow = self.overflow.load(Ordering::Relaxed);
            writeln!(
                out,
                "# clock=timeline allocated={total} readable={ready} in_window={} budget_misses={overflow} draw_stride={DRAW_STRIDE}",
                readings.len()
            )?;
            writeln!(out, "category\tfence\tqpc_start\tqpc_end\tgpu_us")?;
            for Reading {
                kind,
                fence,
                start,
                end,
                us,
            } in readings
            {
                writeln!(out, "{kind}\t{fence}\t{start}\t{end}\t{us:.3}")?;
            }
            out.flush()?;
        }
        std::fs::rename(partial, path)
    }
}

struct Reading {
    kind: &'static str,
    fence: u64,
    start: u64,
    end: u64,
    us: f64,
}

pub(crate) struct Sample<'a> {
    probe: &'a Probe,
    list: &'a ID3D12GraphicsCommandList,
    pub(super) id: u32,
}

impl Drop for Sample<'_> {
    fn drop(&mut self) {
        // SAFETY: same open direct list and query pair as at the start of the bracket.
        unsafe {
            self.list.EndQuery(
                &self.probe.heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                self.id * 2 + 1,
            );
            self.list.ResolveQueryData(
                &self.probe.heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                self.id * 2,
                2,
                &self.probe.back,
                u64::from(self.id) * 16,
            );
        }
    }
}

pub(super) fn begin<'a>(
    list: &'a ID3D12GraphicsCommandList,
    kind: &'static str,
    sparse: bool,
) -> Option<Sample<'a>> {
    let probe = PROBE.get()?.as_ref()?;
    if !crate::timeline::on() {
        return None;
    }
    probe.begin(list, kind, sparse)
}

pub(super) fn mark(ids: &[u32], fence: Option<u64>) {
    if !ids.is_empty()
        && let Some(Some(probe)) = PROBE.get()
    {
        probe.mark(ids, fence);
    }
}

pub(crate) fn write(
    path: &Path,
    window: (u64, u64),
    clock: stamps::TraceClock,
) -> io::Result<bool> {
    if let (Some(Some(probe)), Some(host)) = (PROBE.get(), host()) {
        probe.write(host, path, window, clock)?;
        return Ok(true);
    }
    Ok(false)
}
