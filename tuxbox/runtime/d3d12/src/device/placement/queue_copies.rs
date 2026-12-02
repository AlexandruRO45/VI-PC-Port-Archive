//! Move between Xbox page order and native image footprints on the guest queue.
use super::*;
use std::collections::HashSet;
use std::mem::ManuallyDrop;
use std::sync::atomic::AtomicU64;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

mod detile;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Run {
    tiled: u64,
    linear: u64,
    bytes: u64,
}

fn runs(
    tiled: Range<u64>,
    linear: Range<u64>,
    walk: impl FnOnce(&mut dyn FnMut(Range<usize>, Range<usize>) -> Result<()>) -> Result<()>,
    mut emit: impl FnMut(Run),
) -> Result<()> {
    let mut last: Option<Run> = None;
    walk(&mut |src, dst| {
        if src.is_empty()
            || src.len() != dst.len()
            || src.end as u64 > tiled.end - tiled.start
            || dst.end as u64 > linear.end - linear.start
        {
            return Err(windows::core::Error::from_hresult(E_INVALIDARG));
        }
        let run = Run {
            tiled: tiled.start + src.start as u64,
            linear: linear.start + dst.start as u64,
            bytes: src.len() as u64,
        };
        if let Some(prev) = last.as_mut()
            && prev.tiled + prev.bytes == run.tiled
            && prev.linear + prev.bytes == run.linear
        {
            prev.bytes += run.bytes;
        } else if let Some(finished) = last.replace(run) {
            emit(finished);
        }
        Ok(())
    })?;
    if let Some(run) = last {
        emit(run);
    }
    Ok(())
}

/// Each list is submitted in its own ExecuteCommandLists call. Buffers and
/// simultaneous-access images decay between the copy source and destination uses.
#[derive(Default)]
pub(super) struct QueuedCopies {
    pub(super) before: Vec<ID3D12CommandList>,
    pub(super) after: Vec<ID3D12CommandList>,
    allocators: Vec<ID3D12CommandAllocator>,
    textures: Vec<(Arc<Texture>, residency::Held)>,
    scratch: Option<ID3D12Resource>,
    tables: Vec<(detile::Kernel, Arc<detile::Table>)>,
}

/// Copy commands and dispatches touch the scratch buffer in different
/// states, so each has its own list.
struct Lists {
    bytes: ID3D12GraphicsCommandList,
    kernel: Option<ID3D12GraphicsCommandList>,
    image: ID3D12GraphicsCommandList,
}

impl Lists {
    fn new(device: &ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE, holds: &mut QueuedCopies) -> Result<Self> {
        let mut recording = || {
            let (allocator, list) = writeback::recording(device, kind)?;
            holds.allocators.push(allocator);
            Ok::<_, windows::core::Error>(list)
        };
        Ok(Self { bytes: recording()?, kernel: None, image: recording()? })
    }

    fn kernel(
        &mut self,
        device: &ID3D12Device,
        kind: D3D12_COMMAND_LIST_TYPE,
        allocators: &mut Vec<ID3D12CommandAllocator>,
    ) -> Result<&ID3D12GraphicsCommandList> {
        if self.kernel.is_none() {
            let (allocator, list) = writeback::recording(device, kind)?;
            allocators.push(allocator);
            self.kernel = Some(list);
        }
        Ok(self.kernel.as_ref().expect("list made above"))
    }

    fn close_kernel(&self) -> Result<Option<ID3D12CommandList>> {
        self.kernel.as_ref().map(Self::close).transpose()
    }

    fn close(list: &ID3D12GraphicsCommandList) -> Result<ID3D12CommandList> {
        // SAFETY: this is our private recording, closed exactly once.
        unsafe { list.Close()? };
        list.cast()
    }
}

fn next_footprint(end: u64, bytes: u64) -> Result<Range<u64>> {
    let start = end.checked_next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT.into()).ok_or(E_OUTOFMEMORY)?;
    Ok(start..start.checked_add(bytes).ok_or(E_OUTOFMEMORY)?)
}

/// Scratch of finished batches, for later ones: (device, flags, buffer).
/// Every batch used to make its own, and a busy stretch kept dozens of
/// 100 MiB buffers alive at once.
static SPARE_SCRATCH: Mutex<Vec<(usize, i32, ID3D12Resource)>> = Mutex::new(Vec::new());
/// Scratch sizes are rounded up to this, so buffers fit more batches.
const SCRATCH_STEP: u64 = 4 << 20;
/// Spare scratch kept, in bytes.
const SPARE_BYTES: u64 = 512 << 20;

fn width(buffer: &ID3D12Resource) -> u64 {
    // SAFETY: the resource is live; the call only reads its description.
    unsafe { buffer.GetDesc() }.Width
}

/// Scratch bytes of batches the GPU has not finished. The CPU can submit
/// loading batches far faster than the GPU runs them; with nothing to hold it
/// back, 67 batches once held 7.6 GB and the driver ran out of system memory.
static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
const IN_FLIGHT_LIMIT: u64 = 1 << 30;
/// A submission waits at most this long for earlier ones. The GPU's progress
/// may depend on a signal this thread gives after it submits.
const IN_FLIGHT_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// Hold a queue submission back while too much scratch is in flight. Called
/// before the submission takes any lock: a title thread waiting here must not
/// keep other title threads, which may give the signals the GPU waits on,
/// from creating resources or views.
pub(crate) fn wait_for_scratch() {
    if IN_FLIGHT.load(Ordering::Acquire) <= IN_FLIGHT_LIMIT {
        return;
    }
    let begin = std::time::Instant::now();
    while IN_FLIGHT.load(Ordering::Acquire) > IN_FLIGHT_LIMIT && begin.elapsed() < IN_FLIGHT_WAIT {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// A spare at least `desc.Width` long and at most twice that, or a new one.
/// Never waits: this runs under the submission lock (see `wait_for_scratch`).
fn spare_scratch(device: &ID3D12Device, mut desc: D3D12_RESOURCE_DESC) -> Result<ID3D12Resource> {
    desc.Width = desc.Width.checked_next_multiple_of(SCRATCH_STEP).ok_or(E_OUTOFMEMORY)?;
    let buffer = spare_or_new(device, &desc)?;
    IN_FLIGHT.fetch_add(width(&buffer), Ordering::AcqRel);
    Ok(buffer)
}

fn spare_or_new(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Result<ID3D12Resource> {
    let key = (device.as_raw().addr(), desc.Flags.0);
    {
        let mut spares = lock(&SPARE_SCRATCH);
        let fits = |buffer: &ID3D12Resource| (desc.Width..=desc.Width * 2).contains(&width(buffer));
        if let Some(at) = spares.iter().position(|(d, f, buffer)| (*d, *f) == key && fits(buffer)) {
            return Ok(spares.swap_remove(at).2);
        }
    }
    charged_buffer(device, crate::device::charges::Category::Staging, desc)
}

impl Drop for QueuedCopies {
    /// The owner drops the copies once the GPU has finished them.
    fn drop(&mut self) {
        let Some(scratch) = self.scratch.take() else { return };
        IN_FLIGHT.fetch_sub(width(&scratch), Ordering::AcqRel);
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: the resource is live, and `device` a local the call fills.
        if unsafe { scratch.GetDevice(&mut device) }.is_err() {
            return;
        }
        let Some(device) = device else { return };
        // SAFETY: the resource is live; the call only reads its description.
        let flags = unsafe { scratch.GetDesc() }.Flags.0;
        let mut spares = lock(&SPARE_SCRATCH);
        let kept: u64 = spares.iter().map(|(.., buffer)| width(buffer)).sum();
        if kept + width(&scratch) <= SPARE_BYTES {
            spares.push((device.as_raw().addr(), flags, scratch));
        }
    }
}

/// What a queue-backed image's last gather saw: `gpu_writes`' counter and the
/// tiles that had memory.
#[derive(Clone, Copy)]
pub(super) struct Gathered {
    seen: u64,
    tiles: u32,
}

/// `TUXBOX_GATHER_ALWAYS=1` gathers every image every batch, as before.
fn gather_always() -> bool {
    static ALWAYS: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("TUXBOX_GATHER_ALWAYS").as_deref() == Ok("1"));
    *ALWAYS
}

/// Whether an image still holds its pages' bytes from its last gather.
/// Nothing may have changed them since: no CPU write or mapping change (XMem's
/// watch says so, `Held` meaning only that the GPU could write them), no GPU
/// write the provider recorded over the range, and no mip given memory since.
/// A scatter of another image over the same pages notes its range to XMem.
fn unchanged(texture: &Texture) -> bool {
    let Some(last) = *lock(&texture.gathered) else { return false };
    let Some(Some(watch)) = texture.queue_watch.get() else { return false };
    matches!(watch.state(), tracking::State::Clean | tracking::State::Held)
        && last.tiles == texture.residency.backed_tiles()
        && !gpu_writes::written_since(&texture.range(), last.seen)
}

/// Arm the watch before the GPU reads the pages: a write after this is seen.
fn note_gather(texture: &Texture) {
    let watch = texture.queue_watch.get_or_init(|| tracking::Watch::new(texture.address, texture.size));
    if let Some(watch) = watch {
        watch.rearm();
    }
    let gathered = Gathered { seen: gpu_writes::begin(), tiles: texture.residency.backed_tiles() };
    *lock(&texture.gathered) = watch.is_some().then_some(gathered);
}

impl QueuedCopies {
    pub(super) fn record(
        device: &ID3D12Device,
        kind: D3D12_COMMAND_LIST_TYPE,
        reads: &[Arc<Texture>],
        writes: &[Arc<Texture>],
        may_skip: bool,
    ) -> Result<Self> {
        let mut holds = Self::default();
        if reads.is_empty() {
            return Ok(holds);
        }
        let dispatches = kind != D3D12_COMMAND_LIST_TYPE_COPY;
        let writers: HashSet<_> = writes.iter().map(Arc::as_ptr).collect();
        let may_skip = may_skip && !gather_always();
        if may_skip && reads.iter().any(|texture| lock(&texture.gathered).is_some()) {
            // XMem's marks of CPU writes arrive with a scan.
            tracking::scan_since(tracking::arrival());
        }
        let fresh: Vec<bool> = reads.iter().map(|texture| may_skip && unchanged(texture)).collect();
        let mut bytes = 0;
        for (texture, &fresh) in reads.iter().zip(&fresh) {
            if fresh && !writers.contains(&Arc::as_ptr(texture)) {
                continue;
            }
            // A writeback may only scatter mips for which the host image has storage.
            if texture.residency.first() != 0 {
                return Err(E_OUTOFMEMORY.into());
            }
            for mip in &texture.mips {
                bytes = next_footprint(bytes, mip.bytes)?.end;
            }
        }
        if bytes == 0 {
            holds.textures = reads.iter().map(|texture| (texture.clone(), texture.hold())).collect();
            return Ok(holds);
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if dispatches { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        let scratch = spare_scratch(device, desc)?;
        let mut gather = Lists::new(device, kind, &mut holds)?;
        let mut scatter = (!writes.is_empty()).then(|| Lists::new(device, kind, &mut holds)).transpose()?;
        let mut end = 0;
        for (texture, &fresh) in reads.iter().zip(&fresh) {
            let raw = texture.queue_backing().ok_or(E_INVALIDARG)?;
            let subpage = texture.address % u64::from(D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES);
            let writes = writers.contains(&Arc::as_ptr(texture));
            if fresh && !writes {
                holds.textures.push((texture.clone(), texture.hold()));
                continue;
            }
            for (level, mip) in texture.mips.iter().enumerate() {
                let footprint = next_footprint(end, mip.bytes)?;
                end = footprint.end;
                let start = subpage.checked_add(mip.source.start).ok_or(E_INVALIDARG)?;
                let limit = subpage.checked_add(mip.source.end).ok_or(E_INVALIDARG)?;
                let detiled = if dispatches {
                    detile::prepare(device, texture, level, || {
                        let mut found = Vec::new();
                        runs(
                            0..limit - start,
                            0..mip.bytes,
                            |visit| texture.layout_runs(level, visit),
                            |run| {
                                found.push(run);
                            },
                        )?;
                        Ok(found)
                    })?
                } else {
                    None
                };
                let pitch = mip.footprint.Footprint.RowPitch;
                if let Some(detiled) = detiled {
                    if !fresh {
                        let list = gather.kernel(device, kind, &mut holds.allocators)?;
                        detile::record(
                            list,
                            &detiled,
                            (raw, subpage, start),
                            (&scratch, footprint.start, pitch),
                            true,
                        )?;
                    }
                    if let Some(writer) = scatter.as_mut().filter(|_| writes) {
                        let list = writer.kernel(device, kind, &mut holds.allocators)?;
                        detile::record(
                            list,
                            &detiled,
                            (raw, subpage, start),
                            (&scratch, footprint.start, pitch),
                            false,
                        )?;
                    }
                    holds.tables.push(detiled);
                } else {
                    let writer = scatter.as_ref().filter(|_| writes);
                    runs(
                        start..limit,
                        footprint.clone(),
                        |visit| texture.layout_runs(level, visit),
                        |run| {
                            if !fresh {
                                // SAFETY: the checked mip ranges lie inside the raw buffer and scratch footprint.
                                unsafe {
                                    gather.bytes.CopyBufferRegion(&scratch, run.linear, raw, run.tiled, run.bytes)
                                };
                            }
                            if let Some(writer) = writer {
                                // SAFETY: the reverse copy uses the same run, excluding tile and row padding.
                                unsafe {
                                    writer.bytes.CopyBufferRegion(raw, run.tiled, &scratch, run.linear, run.bytes);
                                };
                            }
                        },
                    )?;
                }
                let writer = scatter.as_ref().filter(|_| writes);
                let mut linear = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(scratch.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: footprint.start,
                            ..mip.footprint
                        },
                    },
                };
                let mut image = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(texture.native.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: u32::try_from(level).expect("subresource index"),
                    },
                };
                // SAFETY: both union tags describe the active fields; the recordings
                // retain the native resource and its backing heaps through completion.
                unsafe {
                    if !fresh {
                        gather.image.CopyTextureRegion(&image, 0, 0, 0, &linear, None);
                    }
                    if let Some(writer) = writer {
                        writer.image.CopyTextureRegion(&linear, 0, 0, 0, &image, None);
                    }
                    ManuallyDrop::drop(&mut image.pResource);
                    ManuallyDrop::drop(&mut linear.pResource);
                }
            }
            if !fresh {
                note_gather(texture);
            }
            if writes {
                // Other images over these pages, at this address or another,
                // must gather again. So must this one: the mark also lands on
                // its own watch, armed just above.
                tracking::note(texture.address, texture.size);
            }
            holds.textures.push((texture.clone(), texture.hold()));
        }
        holds.before = [Some(Lists::close(&gather.bytes)?), gather.close_kernel()?, Some(Lists::close(&gather.image)?)]
            .into_iter()
            .flatten()
            .collect();
        if let Some(scatter) = scatter {
            holds.after =
                [Some(Lists::close(&scatter.image)?), Some(Lists::close(&scatter.bytes)?), scatter.close_kernel()?]
                    .into_iter()
                    .flatten()
                    .collect();
        }
        holds.scratch = Some(scratch);
        Ok(holds)
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/queue_copies.rs"]
mod tests;
