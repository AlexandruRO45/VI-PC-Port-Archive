//! `XboxBvhBuilder.dll`: stub ray-tracing BVH build/copy/rehydrate calls
//! when `VICTORY_BVH_BUILDER` is off (`!= "1"`). The GPU side already skips
//! ray-tracing BVH shaders in that mode, so skipping the CPU-side build avoids
//! `D3D12 XDXR Error: Failed to allocate upload buffer` on Series X and
//! pool-exhaustion null writes in heavy scenes.

use std::ffi::c_void;

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

pub const BVH_BUILDER_DLL: &str = "xboxbvhbuilder.dll";

fn enabled() -> bool {
    let bvh_on = std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1");
    let stub_off = std::env::var_os("VICTORY_BVH_STUB").is_some_and(|v| v == "0");
    !bvh_on && !stub_off
}

pub struct Interpose<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for Interpose<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if !dll.eq_ignore_ascii_case(BVH_BUILDER_DLL) || !enabled() {
            return found;
        }
        match (&found, symbol) {
            (&Resolution::Found { .. }, ImportSymbol::Name { name, .. }) => {
                if let Some(ours) = stub_for(name) {
                    tracing::info!(name, "XboxBvhBuilder: stubbed (VICTORY_BVH_BUILDER is off)");
                    return Resolution::Found {
                        address: ours,
                        provenance: Provenance::Hle,
                    };
                }
                found
            }
            _ => found,
        }
    }
}

fn stub_for(name: &str) -> Option<usize> {
    match name {
        "?BuildRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@IPEBUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC@@@Z" => {
            Some(noop_void as *const () as usize)
        }
        "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z" => {
            Some(noop_void as *const () as usize)
        }
        "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z" => {
            Some(noop_void as *const () as usize)
        }
        "?CpuValidateResultX@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z" => {
            Some(noop_void as *const () as usize)
        }
        "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z" => {
            Some(noop_s_ok as *const () as usize)
        }
        "?RehydrateRaytracingAccelerationStructureBatchedX@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z" => {
            Some(noop_s_ok as *const () as usize)
        }
        "?RehydrateRaytracingAccelerationStructureX@XboxBvhBuilder@@QEAAJPEAUID3D12Device11@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z" => {
            Some(noop_s_ok as *const () as usize)
        }
        "?ValidateRehydrateAccelerationStructureBuildDesc@XboxBvhBuilder@@QEAAJPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z" => {
            Some(noop_s_ok as *const () as usize)
        }
        _ => None,
    }
}

extern "system" fn noop_void(
    _this: *mut c_void,
    _a: *mut c_void,
    _b: *const c_void,
    _c: u64,
    _d: *const c_void,
) {
}

extern "system" fn noop_s_ok(
    _this: *mut c_void,
    _a: *mut c_void,
    _b: u64,
    _c: *const c_void,
    _d: *const c_void,
) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyResolver(usize);
    impl ImportResolver for DummyResolver {
        fn resolve(&self, _dll: &str, _symbol: &ImportSymbol) -> Resolution {
            Resolution::Found {
                address: self.0,
                provenance: Provenance::Title,
            }
        }
    }

    #[test]
    fn stubs_build_methods_and_keeps_constructor() {
        let inner = DummyResolver(0x1234);
        let interpose = Interpose { inner: &inner };

        let build = ImportSymbol::Name {
            name: "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z".into(),
            hint: 0,
        };
        let ctor = ImportSymbol::Name {
            name: "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z".into(),
            hint: 0,
        };
        let prebuild = ImportSymbol::Name {
            name: "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z".into(),
            hint: 0,
        };

        assert!(matches!(
            interpose.resolve(BVH_BUILDER_DLL, &build),
            Resolution::Found { provenance: Provenance::Hle, address } if address != 0x1234
        ));
        assert!(matches!(
            interpose.resolve(BVH_BUILDER_DLL, &ctor),
            Resolution::Found { provenance: Provenance::Title, address: 0x1234 }
        ));
        assert!(matches!(
            interpose.resolve(BVH_BUILDER_DLL, &prebuild),
            Resolution::Found { provenance: Provenance::Title, address: 0x1234 }
        ));
    }
}
