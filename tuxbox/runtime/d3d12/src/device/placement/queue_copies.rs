//! Move between Xbox page order and native image footprints on the guest queue.
use super::*;
use std::collections::HashSet;
use std::mem::ManuallyDrop;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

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
}

struct Lists {
    bytes: ID3D12GraphicsCommandList,
    image: ID3D12GraphicsCommandList,
}

impl Lists {
    fn new(device: &ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE, holds: &mut QueuedCopies) -> Result<Self> {
        let mut recording = || {
            let (allocator, list) = writeback::recording(device, kind)?;
            holds.allocators.push(allocator);
            Ok::<_, windows::core::Error>(list)
        };
        Ok(Self { bytes: recording()?, image: recording()? })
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

impl QueuedCopies {
    pub(super) fn record(
        device: &ID3D12Device,
        kind: D3D12_COMMAND_LIST_TYPE,
        reads: &[Arc<Texture>],
        writes: &[Arc<Texture>],
    ) -> Result<Self> {
        let mut holds = Self::default();
        if reads.is_empty() {
            return Ok(holds);
        }
        let mut bytes = 0;
        for texture in reads {
            // A writeback may only scatter mips for which the host image has storage.
            if texture.residency.first() != 0 {
                return Err(E_OUTOFMEMORY.into());
            }
            for mip in &texture.mips {
                bytes = next_footprint(bytes, mip.bytes)?.end;
            }
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let scratch = charged_buffer(device, crate::device::charges::Category::Staging, &desc)?;
        let gather = Lists::new(device, kind, &mut holds)?;
        let scatter = (!writes.is_empty()).then(|| Lists::new(device, kind, &mut holds)).transpose()?;
        let writers: HashSet<_> = writes.iter().map(Arc::as_ptr).collect();
        let mut end = 0;
        for texture in reads {
            let raw = texture.queue_backing().ok_or(E_INVALIDARG)?;
            let subpage = texture.address % u64::from(D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES);
            let writer = scatter.as_ref().filter(|_| writers.contains(&Arc::as_ptr(texture)));
            for (level, mip) in texture.mips.iter().enumerate() {
                let footprint = next_footprint(end, mip.bytes)?;
                end = footprint.end;
                let start = subpage.checked_add(mip.source.start).ok_or(E_INVALIDARG)?;
                let limit = subpage.checked_add(mip.source.end).ok_or(E_INVALIDARG)?;
                runs(
                    start..limit,
                    footprint.clone(),
                    |visit| texture.layout_runs(level, visit),
                    |run| {
                        // SAFETY: the checked mip ranges lie inside the raw buffer and scratch footprint.
                        unsafe { gather.bytes.CopyBufferRegion(&scratch, run.linear, raw, run.tiled, run.bytes) };
                        if let Some(writer) = writer {
                            // SAFETY: the reverse copy uses the same run, excluding tile and row padding.
                            unsafe { writer.bytes.CopyBufferRegion(raw, run.tiled, &scratch, run.linear, run.bytes) };
                        }
                    },
                )?;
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
                    gather.image.CopyTextureRegion(&image, 0, 0, 0, &linear, None);
                    if let Some(writer) = writer {
                        writer.image.CopyTextureRegion(&linear, 0, 0, 0, &image, None);
                    }
                    ManuallyDrop::drop(&mut image.pResource);
                    ManuallyDrop::drop(&mut linear.pResource);
                }
            }
            holds.textures.push((texture.clone(), texture.hold()));
        }
        holds.before = vec![Lists::close(&gather.bytes)?, Lists::close(&gather.image)?];
        if let Some(scatter) = scatter {
            holds.after = vec![Lists::close(&scatter.image)?, Lists::close(&scatter.bytes)?];
        }
        holds.scratch = Some(scratch);
        Ok(holds)
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/queue_copies.rs"]
mod tests;
