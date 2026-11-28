//! Mesh dispatch execution via emulation (Phase 5).
//!
//! Runs the compute shader to generate vertex/index buffers, then draws.
//! Not yet implemented.

use windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList;

pub(crate) fn execute(
    _list: &ID3D12GraphicsCommandList,
    _x: u32,
) -> Result<(), String> {
    Err("mesh dispatch emulation not yet implemented".to_string())
}
