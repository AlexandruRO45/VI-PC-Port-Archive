//! The D3D12 Agility SDK exports: Windows 10 support.
//!
//! Windows 10's built-in Direct3D 12 stops at Shader Model 6.5 and refuses
//! the root signatures with directly indexed descriptor heaps that every
//! translated shader uses. With these two exports Direct3D 12 loads
//! Microsoft's newer runtime (`D3D12Core.dll`) from a `D3D12` folder beside
//! victory.exe when there is one (`scripts\get-d3d12.ps1` fetches it), and
//! Windows' own otherwise. The version must match that DLL: Agility SDK
//! 1.620.x is 620. `build.rs` has the linker export both.
//!
//! Tested on Windows 10 22H2 (19045) with an RTX 5070 Ti: the shaders
//! translate, the pipelines compile and the title runs.

#![allow(non_upper_case_globals)]

#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKVersion: u32 = 620;

#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKPath: &[u8; 9] = b".\\D3D12\\\0";
