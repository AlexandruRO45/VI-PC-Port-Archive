//! XboxBvhBuilder.dll HLE: the console's ray-tracing BVH builder.
//!
//! The title imports a C++ class (`XboxBvhBuilder`) by its MSVC-mangled
//! member names. Host GPUs this targets (Intel Iris Xe) have no DXR, so no
//! acceleration structure is ever built: builds and copies are no-ops, and
//! prebuild info reports small fixed sizes so the title's allocations
//! succeed. Leaving prebuild info unfilled (zero sizes) makes the title hit
//! a breakpoint (an assert) during Game Init.
//!
//! All members use the x64 convention with `this` as the first argument.
#![allow(non_snake_case)]

use std::ffi::c_void;

use crate::HleExport;

/// Bytes reported for every result, scratch and update-scratch buffer.
/// Nonzero and 256-byte aligned (D3D12 acceleration structure alignment).
const PREBUILD_BYTES: u64 = 4096;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO`.
#[repr(C)]
struct PrebuildInfo {
    result_data_max_size: u64,
    scratch_data_size: u64,
    update_scratch_data_size: u64,
}

/// `XboxBvhBuilder::XboxBvhBuilder(ID3D12Device11*, bool)`.
extern "system" fn ctor(this: *mut c_void, _device: *mut c_void, _flag: u8) -> *mut c_void {
    this
}

/// `XboxBvhBuilder::~XboxBvhBuilder()`.
extern "system" fn dtor(_this: *mut c_void) {}

/// `BuildRaytracingAccelerationStructureBatched2X(list, count, descs)`: no-op.
extern "system" fn build_batched(
    _this: *mut c_void,
    _list: *mut c_void,
    _count: u32,
    _descs: *const c_void,
) {
}

/// `CopyRaytracingAccelerationStructure(list, dst, src, mode)`: no-op.
extern "system" fn copy(_this: *mut c_void, _list: *mut c_void, _dst: u64, _src: u64, _mode: u32) {}

/// `GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream, out)`.
extern "system" fn prebuild_info(
    _this: *mut c_void,
    _inputs: *const c_void,
    _stream: *const c_void,
    out: *mut c_void,
) {
    if out.is_null() {
        return;
    }
    // SAFETY: the title passes a writable PREBUILD_INFO.
    unsafe {
        out.cast::<PrebuildInfo>().write_unaligned(PrebuildInfo {
            result_data_max_size: PREBUILD_BYTES,
            scratch_data_size: PREBUILD_BYTES,
            update_scratch_data_size: PREBUILD_BYTES,
        });
    }
}

/// `RehydrateRaytracingAccelerationStructureBatched2X(...)`: S_OK, no-op.
extern "system" fn rehydrate_batched(
    _this: *mut c_void,
    _list: *mut c_void,
    _count: u32,
    _descs: *const c_void,
    _sizes: *const u64,
) -> i32 {
    0
}

/// `Set64BitMortonCodes(bool)`: no-op.
extern "system" fn set_64bit_morton_codes(_this: *mut c_void, _enable: u8) {}

fn export(name: &'static str, address: usize) -> HleExport {
    HleExport { name, address }
}

/// Module registration.
pub fn module() -> crate::HleModule {
    crate::HleModule {
        name: "xboxbvhbuilder",
        dlls: &["xboxbvhbuilder.dll"],
        exports: vec![
            export("??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z", ctor as usize),
            export("??1XboxBvhBuilder@@QEAA@XZ", dtor as usize),
            export(
                "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
                build_batched as usize,
            ),
            export(
                "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
                copy as usize,
            ),
            export(
                "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
                prebuild_info as usize,
            ),
            export(
                "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
                rehydrate_batched as usize,
            ),
            export(
                "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
                set_64bit_morton_codes as usize,
            ),
        ],
    }
}
