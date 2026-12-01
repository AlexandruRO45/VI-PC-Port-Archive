//! Descriptor heap sweep on the card (`VICTORY_GPU_HEAP_MAP`).
//!
//! Without it, `descriptor::sync_heaps` reads every changed 4 KiB page of a
//! title's descriptor heap on the CPU, compares 32-byte records against the
//! last-seen buffer, and filters out unchanged slots (`38.5 ms/frame` in
//! `victory-nvidia-play-20261201-113414-40180.log`).
//!
//! With `VICTORY_GPU_HEAP_MAP=1`, when a round has at least `MIN_GPU_HEAP_SLOTS`
//! (`4096`) candidate slots, the changed ranges are packed into a ping-pong
//! upload ring and dispatched to a dedicated `COMPUTE` queue:
//! - **Map** (`[numthreads(64, 1, 1)]`): each thread compares one 32-byte
//!   descriptor against the VRAM shadow copy (`gpu_shadow`) and updates it.
//! - **Reduce**: a 64-thread groupshared prefix sum compacts only changed
//!   `(slot_index, words[8])` entries into a readback buffer (`MAX_DIRTY_SLOTS_PER_FRAME`).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

/// Minimum candidate slots in a round before offloading to the GPU MapReduce pass.
pub(crate) const MIN_GPU_HEAP_SLOTS: usize = 4096;

/// Maximum compacted dirty slots returned per GPU MapReduce dispatch.
pub(crate) const MAX_DIRTY_SLOTS_PER_FRAME: usize = 65536;

/// `VICTORY_GPU_HEAP_MAP`: 0 (unset) off; 1 on.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_HEAP_MAP"))
}

/// One compacted changed descriptor slot returned by the GPU MapReduce pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DirtySlot {
    pub(crate) index: u32,
    pub(crate) words: [u32; 8],
}

const _: () = assert!(size_of::<DirtySlot>() == 36);

const SOURCE: &str = r#"
#define RS "RootFlags(0), CBV(b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2)"

cbuffer Params : register(b0) {
    uint slot_count;
    uint max_dirty;
    uint heap_slots;
};

ByteAddressBuffer src_records : register(t0);
StructuredBuffer<uint> src_indices : register(t1);
RWByteAddressBuffer gpu_shadow : register(u0);
RWByteAddressBuffer out_meta : register(u1);

struct DirtySlot {
    uint index;
    uint w0, w1, w2, w3, w4, w5, w6, w7;
};
RWStructuredBuffer<DirtySlot> out_slots : register(u2);

groupshared uint gs_scan[64];
groupshared uint gs_base;

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 gid_dt : SV_DispatchThreadID, uint gtid : SV_GroupIndex) {
    uint gid = gid_dt.x;
    bool valid = gid < slot_count;
    uint dirty = 0u;
    uint slot_idx = 0u;
    uint4 a0 = uint4(0, 0, 0, 0);
    uint4 a1 = uint4(0, 0, 0, 0);

    if (valid) {
        slot_idx = src_indices[gid];
        if (slot_idx < heap_slots) {
            uint src_off = gid * 32u;
            a0 = src_records.Load4(src_off);
            a1 = src_records.Load4(src_off + 16u);
            uint dst_off = slot_idx * 32u;
            uint4 b0 = gpu_shadow.Load4(dst_off);
            uint4 b1 = gpu_shadow.Load4(dst_off + 16u);
            if (any(a0 != b0) || any(a1 != b1)) {
                dirty = 1u;
                gpu_shadow.Store4(dst_off, a0);
                gpu_shadow.Store4(dst_off + 16u, a1);
            }
        }
    }

    // Group-shared Hillis-Steele inclusive prefix sum (64 threads).
    gs_scan[gtid] = dirty;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint offset = 1u; offset < 64u; offset <<= 1u) {
        uint add = (gtid >= offset) ? gs_scan[gtid - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        gs_scan[gtid] += add;
        GroupMemoryBarrierWithGroupSync();
    }

    if (gtid == 63u) {
        uint total = gs_scan[63];
        if (total > 0u) {
            out_meta.InterlockedAdd(0u, total, gs_base);
        } else {
            gs_base = 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (dirty != 0u) {
        uint dst = gs_base + gs_scan[gtid] - 1u;
        if (dst < max_dirty) {
            DirtySlot s;
            s.index = slot_idx;
            s.w0 = a0.x; s.w1 = a0.y; s.w2 = a0.z; s.w3 = a0.w;
            s.w4 = a1.x; s.w5 = a1.y; s.w6 = a1.z; s.w7 = a1.w;
            out_slots[dst] = s;
        } else {
            out_meta.Store(4u, 1u);
        }
    }
}
"#;

pub(crate) struct Pipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: immutable D3D12 objects are free-threaded.
unsafe impl Send for Pipeline {}
// SAFETY: immutable D3D12 objects are free-threaded.
unsafe impl Sync for Pipeline {}

fn compile_pipeline(device: &ID3D12Device) -> windows::core::Result<Pipeline> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: static HLSL source and valid output pointers.
    let compiled = unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            windows::core::s!("heap mapreduce"),
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: valid D3DBlob buffer.
            let text = unsafe { std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize()) };
            tracing::warn!("heap mapreduce shader: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: compiled blob contains embedded root signature + cs_5_1 bytecode.
    unsafe {
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Pipeline { root, pso })
    }
}

fn transition_barrier(res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: caller ensures `res` outlives the barrier slice passed to ResourceBarrier.
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn uav_barrier(res: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: caller ensures `res` outlives the barrier slice passed to ResourceBarrier.
                pResource: unsafe { std::mem::transmute_copy(res) },
            }),
        },
    }
}

fn make_buffer(device: &ID3D12Device, heap_type: D3D12_HEAP_TYPE, size: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> windows::core::Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: valid device, heap props, and resource desc.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res)? };
    res.ok_or_else(windows::core::Error::empty)
}

struct RingSlot {
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    cbv: ID3D12Resource,
    src_records: ID3D12Resource,
    src_indices: ID3D12Resource,
    src_cap: usize,
    out_meta_uav: ID3D12Resource,
    out_slots_uav: ID3D12Resource,
    out_meta_rb: ID3D12Resource,
    out_slots_rb: ID3D12Resource,
    zero_meta: ID3D12Resource,
}

impl RingSlot {
    fn new(device: &ID3D12Device, initial_slots: usize) -> windows::core::Result<Self> {
        let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        // SAFETY: valid device and compute command list creation.
        unsafe {
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(ty)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, ty, &alloc, None)?;
            let _ = list.Close();
            let cbv = make_buffer(device, D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let src_records = make_buffer(device, D3D12_HEAP_TYPE_UPLOAD, initial_slots as u64 * 32, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let src_indices = make_buffer(device, D3D12_HEAP_TYPE_UPLOAD, initial_slots as u64 * 4, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let out_meta_uav = make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
            let out_slots_bytes = MAX_DIRTY_SLOTS_PER_FRAME as u64 * size_of::<DirtySlot>() as u64;
            let out_slots_uav = make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, out_slots_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
            let out_meta_rb = make_buffer(device, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let out_slots_rb = make_buffer(device, D3D12_HEAP_TYPE_READBACK, out_slots_bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let zero_meta = make_buffer(device, D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            zero_meta.Map(0, None, Some(&mut p))?;
            std::ptr::write_bytes(p, 0, 256);
            zero_meta.Unmap(0, None);
            Ok(Self {
                alloc,
                list,
                cbv,
                src_records,
                src_indices,
                src_cap: initial_slots,
                out_meta_uav,
                out_slots_uav,
                out_meta_rb,
                out_slots_rb,
                zero_meta,
            })
        }
    }

    fn ensure_src_capacity(&mut self, device: &ID3D12Device, needed: usize) -> windows::core::Result<()> {
        if needed <= self.src_cap {
            return Ok(());
        }
        let cap = needed.next_power_of_two();
        self.src_records = make_buffer(device, D3D12_HEAP_TYPE_UPLOAD, cap as u64 * 32, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        self.src_indices = make_buffer(device, D3D12_HEAP_TYPE_UPLOAD, cap as u64 * 4, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        self.src_cap = cap;
        Ok(())
    }
}

struct GpuShadow {
    res: ID3D12Resource,
    slots: u32,
}

pub(crate) struct FastFlow {
    device: ID3D12Device,
    pipe: Pipeline,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    event: HANDLE,
    fence_val: u64,
    ring: [RingSlot; 2],
    next: usize,
    shadows: HashMap<u64, GpuShadow>,
}

// SAFETY: guarded by a Mutex; D3D12 objects and Win32 event handle are safe to send across threads.
unsafe impl Send for FastFlow {}

impl Drop for FastFlow {
    fn drop(&mut self) {
        if !self.event.is_invalid() {
            // SAFETY: valid event handle owned by FastFlow.
            unsafe { let _ = CloseHandle(self.event); }
        }
    }
}

impl FastFlow {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let pipe = compile_pipeline(device)?;
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        // SAFETY: valid device, queue, fence, and event creation.
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&qdesc)?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            let ring = [RingSlot::new(device, 16384)?, RingSlot::new(device, 16384)?];
            Ok(Self {
                device: device.clone(),
                pipe,
                queue,
                fence,
                event,
                fence_val: 0,
                ring,
                next: 0,
                shadows: HashMap::new(),
            })
        }
    }

    /// Runs the GPU MapReduce pass over `records` (`32 * indices.len()` bytes)
    /// and `indices`, updating the per-heap VRAM shadow and returning `None` on
    /// overflow (`> MAX_DIRTY_SLOTS_PER_FRAME`) or D3D12 error.
    #[cfg(test)]
    pub(crate) fn find_changed(&mut self, heap_key: u64, heap_slots: u32, records: &[u8], indices: &[u32]) -> Option<Vec<DirtySlot>> {
        let n = indices.len();
        if records.len() < n * 32 {
            return None;
        }
        self.find_changed_into(heap_key, heap_slots, n, |dst_records, dst_indices| {
            dst_records.copy_from_slice(&records[..n * 32]);
            dst_indices.copy_from_slice(indices);
        })
    }

    /// Maps the upload buffers once so `fill` can populate `n` slots directly
    /// (including in parallel across threads), then runs the GPU MapReduce pass.
    pub(crate) fn find_changed_into(
        &mut self,
        heap_key: u64,
        heap_slots: u32,
        n: usize,
        fill: impl FnOnce(&mut [u8], &mut [u32]),
    ) -> Option<Vec<DirtySlot>> {
        if n == 0 {
            return Some(Vec::new());
        }
        let shadow_entry = match self.shadows.get(&heap_key) {
            Some(s) if s.slots >= heap_slots => s,
            _ => {
                let res = make_buffer(
                    &self.device,
                    D3D12_HEAP_TYPE_DEFAULT,
                    u64::from(heap_slots) * 32,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                )
                .ok()?;
                self.shadows.insert(heap_key, GpuShadow { res, slots: heap_slots });
                self.shadows.get(&heap_key)?
            }
        };
        let shadow_res = shadow_entry.res.clone();
        let idx = self.next;
        self.next = 1 - idx;
        let slot = &mut self.ring[idx];
        slot.ensure_src_capacity(&self.device, n).ok()?;

        // SAFETY: mapping upload buffers we own, writing exact bounds via `fill`, then executing on our compute queue.
        unsafe {
            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            slot.cbv.Map(0, None, Some(&mut p)).ok()?;
            let params = [n as u32, MAX_DIRTY_SLOTS_PER_FRAME as u32, heap_slots];
            std::ptr::copy_nonoverlapping(params.as_ptr(), p.cast::<u32>(), 3);
            slot.cbv.Unmap(0, None);

            let mut rec_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            slot.src_records.Map(0, None, Some(&mut rec_ptr)).ok()?;
            let mut idx_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            if slot.src_indices.Map(0, None, Some(&mut idx_ptr)).is_err() {
                slot.src_records.Unmap(0, Some(&D3D12_RANGE::default()));
                return None;
            }
            let dst_records = std::slice::from_raw_parts_mut(rec_ptr.cast::<u8>(), n * 32);
            let dst_indices = std::slice::from_raw_parts_mut(idx_ptr.cast::<u32>(), n);
            fill(dst_records, dst_indices);
            slot.src_records.Unmap(0, None);
            slot.src_indices.Unmap(0, None);

            slot.alloc.Reset().ok()?;
            slot.list.Reset(&slot.alloc, Some(&self.pipe.pso)).ok()?;
            slot.list.CopyBufferRegion(&slot.out_meta_uav, 0, &slot.zero_meta, 0, 8);
            slot.list.ResourceBarrier(&[transition_barrier(&slot.out_meta_uav, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            slot.list.SetComputeRootSignature(&self.pipe.root);
            slot.list.SetComputeRootConstantBufferView(0, slot.cbv.GetGPUVirtualAddress());
            slot.list.SetComputeRootShaderResourceView(1, slot.src_records.GetGPUVirtualAddress());
            slot.list.SetComputeRootShaderResourceView(2, slot.src_indices.GetGPUVirtualAddress());
            slot.list.SetComputeRootUnorderedAccessView(3, shadow_res.GetGPUVirtualAddress());
            slot.list.SetComputeRootUnorderedAccessView(4, slot.out_meta_uav.GetGPUVirtualAddress());
            slot.list.SetComputeRootUnorderedAccessView(5, slot.out_slots_uav.GetGPUVirtualAddress());
            slot.list.Dispatch((n as u32).div_ceil(64), 1, 1);

            slot.list.ResourceBarrier(&[
                uav_barrier(&slot.out_meta_uav),
                transition_barrier(&slot.out_meta_uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition_barrier(&slot.out_slots_uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            slot.list.CopyBufferRegion(&slot.out_meta_rb, 0, &slot.out_meta_uav, 0, 8);
            let max_copy = MAX_DIRTY_SLOTS_PER_FRAME.min(n) as u64 * size_of::<DirtySlot>() as u64;
            slot.list.CopyBufferRegion(&slot.out_slots_rb, 0, &slot.out_slots_uav, 0, max_copy);
            slot.list.ResourceBarrier(&[
                transition_barrier(&slot.out_meta_uav, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                transition_barrier(&slot.out_slots_uav, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
            slot.list.Close().ok()?;

            let lists: [Option<ID3D12CommandList>; 1] = [Some(slot.list.cast().ok()?)];
            self.queue.ExecuteCommandLists(&lists);
            self.fence_val += 1;
            self.queue.Signal(&self.fence, self.fence_val).ok()?;
            if self.fence.GetCompletedValue() < self.fence_val {
                self.fence.SetEventOnCompletion(self.fence_val, self.event).ok()?;
                WaitForSingleObject(self.event, INFINITE);
            }

            let mut meta_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let meta_range = D3D12_RANGE { Begin: 0, End: 8 };
            slot.out_meta_rb.Map(0, Some(&meta_range), Some(&mut meta_ptr)).ok()?;
            let meta = std::slice::from_raw_parts(meta_ptr.cast::<u32>(), 2);
            let count = meta[0] as usize;
            let overflow = meta[1];
            slot.out_meta_rb.Unmap(0, Some(&D3D12_RANGE::default()));
            if overflow != 0 || count > MAX_DIRTY_SLOTS_PER_FRAME {
                return None;
            }
            if count == 0 {
                return Some(Vec::new());
            }

            let mut out = vec![DirtySlot::default(); count];
            let slots_range = D3D12_RANGE {
                Begin: 0,
                End: count * size_of::<DirtySlot>(),
            };
            let mut slots_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            slot.out_slots_rb.Map(0, Some(&slots_range), Some(&mut slots_ptr)).ok()?;
            std::ptr::copy_nonoverlapping(slots_ptr.cast::<DirtySlot>(), out.as_mut_ptr(), count);
            slot.out_slots_rb.Unmap(0, Some(&D3D12_RANGE::default()));
            Some(out)
        }
    }
}

static FLOW: OnceLock<Option<Mutex<FastFlow>>> = OnceLock::new();

/// Runs the global `FastFlow` GPU MapReduce pass on `host().device`, letting
/// `fill` populate `n` slots directly into the mapped upload buffers.
pub(crate) fn find_changed_into(
    heap_key: u64,
    heap_slots: u32,
    n: usize,
    fill: impl FnOnce(&mut [u8], &mut [u32]),
) -> Option<Vec<DirtySlot>> {
    let flow = FLOW.get_or_init(|| {
        let host = crate::host::host()?;
        match FastFlow::new(&host.device) {
            Ok(f) => {
                tracing::info!("descriptor heap sweeps run on the card (VICTORY_GPU_HEAP_MAP)");
                Some(Mutex::new(f))
            }
            Err(e) => {
                tracing::warn!(error = %e, "VICTORY_GPU_HEAP_MAP: shader or compute queue failed; using CPU sweep");
                None
            }
        }
    });
    flow.as_ref()?.lock().unwrap_or_else(|e| e.into_inner()).find_changed_into(heap_key, heap_slots, n, fill)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};

    fn warp_device() -> Option<ID3D12Device> {
        // SAFETY: enumerating WARP software adapter for headless unit testing.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
            let adapter: IDXGIAdapter1 = factory.EnumWarpAdapter().ok()?;
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev).ok()?;
            dev
        }
    }

    #[test]
    fn gpu_mapreduce_compacts_only_changed_slots() {
        let Some(device) = warp_device() else {
            return;
        };
        let mut flow = FastFlow::new(&device).expect("FastFlow::new");
        let n = 130usize;
        let mut records = vec![0u8; n * 32];
        let indices: Vec<u32> = (0..n as u32).collect();
        // Set 3 non-zero slots (0, 63, 129) across 3 threadgroups.
        for &idx in &[0usize, 63, 129] {
            records[idx * 32..idx * 32 + 4].copy_from_slice(&(idx as u32 + 100).to_le_bytes());
        }
        let mut first = flow.find_changed(0x1000, 256, &records, &indices).expect("pass 1");
        first.sort_by_key(|s| s.index);
        assert_eq!(first.iter().map(|s| s.index).collect::<Vec<_>>(), vec![0, 63, 129]);
        assert_eq!(first[1].words[0], 163);

        // Second pass with identical data must return 0 dirty slots.
        let second = flow.find_changed(0x1000, 256, &records, &indices).expect("pass 2");
        assert!(second.is_empty());

        // Mutate slot 70 only; must return only slot 70.
        records[70 * 32 + 8..70 * 32 + 12].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        let third = flow.find_changed(0x1000, 256, &records, &indices).expect("pass 3");
        assert_eq!(third.len(), 1);
        assert_eq!(third[0].index, 70);
        assert_eq!(third[0].words[2], 0xDEAD_BEEF);
    }
}
