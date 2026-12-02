//! Host tile heaps for the Xbox GPU page table. A physical backing hold lives
//! on each heap, independently of the CPU mapping at the destination VA.
use super::*;
use windows::Win32::Foundation::ERROR_INVALID_ADDRESS;

pub(super) const TILE_BYTES: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;

#[derive(Clone)]
pub(crate) struct GpuTile {
    piece: Arc<pages::PieceHeap>,
    address: u64,
}

impl GpuTile {
    pub(crate) fn host_address(&self) -> u64 {
        self.address
    }

    pub(crate) fn read(&self, offset: u64, out: &mut [u8]) -> bool {
        offset.checked_add(out.len() as u64).is_some_and(|end| end <= TILE_BYTES)
            && backing::read_host(self.address + offset, out).is_ok()
    }

    pub(crate) fn write(&self, offset: u64, bytes: &[u8]) -> windows::core::Result<()> {
        if offset.checked_add(bytes.len() as u64).is_none_or(|end| end > TILE_BYTES) {
            return Err(E_INVALIDARG.into());
        }
        backing::write_host_slice(self.address + offset, bytes)
    }

    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.piece.native
    }
}

pub(in crate::device) fn unbacked_reservation_page(address: u64) -> bool {
    use windows::Win32::System::Memory::{MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut region = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: VirtualQuery only inspects the memory map and fills a local record.
    let queried = unsafe { VirtualQuery(Some(address as _), &mut region, size_of_val(&region)) };
    queried != 0
        && region.State == MEM_RESERVE
        && (region.BaseAddress as u64)
            .checked_add(region.RegionSize as u64)
            .is_some_and(|end| address.checked_add(TILE_BYTES).is_some_and(|page_end| end >= page_end))
        && gpu_reservation(address, TILE_BYTES) != 0
}

/// Import one physical page. A reservation without a backing starts with a
/// NULL tile. An ordinary host pointer has no XMem hold that pins its memory.
pub(crate) fn gpu_tile(device: &Device, address: u64) -> windows::core::Result<Option<GpuTile>> {
    if !address.is_multiple_of(TILE_BYTES) || address.checked_add(TILE_BYTES).is_none() {
        return Err(E_INVALIDARG.into());
    }
    super::super::placement::held_pages_watchable(|| super::super::host_profile::quiet_imports(device));
    let backing = match backing::acquire_tile(address) {
        Ok(backing::AcquiredBacking::Contiguous(value)) => value,
        Ok(backing::AcquiredBacking::Scattered { .. }) => return Err(E_INVALIDARG.into()),
        // XMem can keep an unmapped CPU view committed for an earlier import.
        // Its physical page table is authoritative for an aperture it owns.
        Err(e)
            if e.code() == HRESULT::from_win32(ERROR_INVALID_ADDRESS.0)
                && gpu_reservation(address, TILE_BYTES) != 0 =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };
    let Some(guard) = BackingGuard::new(None, backing.hold) else {
        return if unbacked_reservation_page(address) { Ok(None) } else { Err(E_NOTIMPL.into()) };
    };
    let base = backing.address;
    let end = base.checked_add(TILE_BYTES).ok_or(E_INVALIDARG)?;
    let userptr = super::super::placement::lazy::pin_userptr(base..end);
    validate_shared_range(base, end)?;
    if shadow::contains_mapped_pages(base, TILE_BYTES)
        && super::super::host_profile::needs_mirror(super::super::host_profile::section_import(device))
    {
        // A CPU-to-GPU mirror would lose writes through an alias on another queue.
        return Err(E_NOTIMPL.into());
    }
    let api = device.native.cast::<ID3D12Device13>().map_err(|_| E_NOTIMPL)?;
    device
        .state
        .page_pools
        .direct_piece(&api, base, TILE_BYTES, &guard, "GPU page mapping", Some(userptr))
        .map(|piece| Some(GpuTile { piece, address: base }))
}

fn gpu_tile_tier(device: &Device) -> D3D12_TILED_RESOURCES_TIER {
    *device.state.gpu_tiles.get_or_init(|| {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: the feature record is a writable local of the supplied size.
        let result = unsafe {
            device.native.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                u32::try_from(size_of_val(&options)).expect("a small record"),
            )
        };
        if result.is_ok() && device.native.cast::<ID3D12Device13>().is_ok() {
            options.TiledResourcesTier
        } else {
            D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED
        }
    })
}

pub(crate) fn supports_gpu_tiles(device: &Device) -> bool {
    gpu_tile_tier(device).0 >= D3D12_TILED_RESOURCES_TIER_1.0
}

/// A private view of the same GPU pages as the translated image. A gather
/// can touch an unbound tile, whose zero reads and discarded stores need tier 2.
pub(crate) fn texture_page_buffer(device: &Device, bytes: u64) -> windows::core::Result<Option<ID3D12Resource>> {
    if gpu_tile_tier(device).0 < D3D12_TILED_RESOURCES_TIER_2.0 {
        return Ok(None);
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut native = None;
    // SAFETY: the descriptor and output storage are valid for this call.
    unsafe { device.native.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut native)? };
    native.map(Some).ok_or_else(|| E_POINTER.into())
}

/// The GPU mapping can change under a recorded list, so its native resource
/// and GPU virtual address must remain stable for the life of the placement.
pub(super) fn sparse_buffer(
    device: &Device,
    address: u64,
    guest: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    publish: bool,
) -> windows::core::Result<Option<(ID3D12Resource, super::super::ResourceState)>> {
    let base = address & !(TILE_BYTES - 1);
    let offset = address - base;
    let width = offset.checked_add(guest.Width).ok_or(E_INVALIDARG)?;
    let size = width.checked_next_multiple_of(TILE_BYTES).ok_or(E_INVALIDARG)?;
    if guest.Width == 0 || gpu_reservation(base, size) == 0 {
        return Ok(None);
    }
    if !supports_gpu_tiles(device) {
        return Ok(None);
    }
    let tiles = u32::try_from(size / TILE_BYTES).map_err(|_| E_INVALIDARG)?;
    let desc = D3D12_RESOURCE_DESC {
        Width: width,
        Alignment: 0,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAGS(guest.Flags.0 & super::super::format::HOST_FLAGS),
        ..*guest
    };
    let mut native = None;
    // SAFETY: the native description and output are locals.
    unsafe { device.native.CreateReservedResource(&desc, state, None, &mut native)? };
    let native: ID3D12Resource = native.ok_or(E_POINTER)?;
    let mapping = device.state.gpu_mappings.register_buffer(device, base, tiles, &native)?;
    use super::super::placement::gpu_writes::{Reach, writable};
    let reach =
        if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) { Reach::Unordered } else { Reach::Named };
    writable(address..base.checked_add(width).ok_or(E_INVALIDARG)?, reach, &mapping);
    device.state.shader_imports.add(
        &native,
        base,
        width,
        desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        crate::device::shader_buffers::Backing::Sparse(Arc::downgrade(&mapping)),
    );
    let buffer = super::super::views::TextureAddress::mapped_buffer(device, &native, address, offset, mapping, publish);
    Ok(Some((native, super::super::ResourceState::from(super::super::Backing::Addressed(buffer, *guest)))))
}

/// A buffer addressed only by a recorded command has no guest-created
/// resource to keep its GPU mapping registered. Retain its ordinary resource
/// proxy with the allocator until the recording completes.
pub(crate) fn gpu_buffer_for_recording(
    device: &Device,
    address: u64,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
) -> windows::core::Result<Option<(ID3D12Resource, u64)>> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    let Some((native, state)) = sparse_buffer(device, address, &desc, D3D12_RESOURCE_STATE_COMMON, false)? else {
        return Ok(None);
    };
    // SAFETY: the buffer is live and the call only reads its GPU address.
    let gpu = unsafe { native.GetGPUVirtualAddress() }.checked_add(address % TILE_BYTES).ok_or(E_INVALIDARG)?;
    let mut holder = core::ptr::null_mut();
    // SAFETY: RESOURCE is the guest resource table for this state. Wrap passes
    // its one COM reference to the local output, then to the allocator's holder.
    unsafe {
        wrap_pageable(Ok(native), &RESOURCE, device, state, &mut holder).ok()?;
        Ok(Some((ID3D12Resource::from_raw(holder), gpu)))
    }
}
