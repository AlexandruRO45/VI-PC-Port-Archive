//! Mesh emulation compute pipeline creation (Phase 5).
//!
//! Creates the D3D12 compute pipeline that runs the mesh shader logic.
//! Not yet implemented.

use windows::Win32::Graphics::Direct3D12::ID3D12Device;

pub(crate) fn create_compute_pipeline(
    _device: &ID3D12Device,
    _hlsl_source: &str,
    _entry_point: &str,
) -> Result<windows::Win32::Graphics::Direct3D12::ID3D12PipelineState, String> {
    Err("mesh emulation compute pipeline not yet implemented".to_string())
}
