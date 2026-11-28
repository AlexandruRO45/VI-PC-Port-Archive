//! Mesh shader emulation on the host GPU (Phase 5).
//!
//! When the host lacks native mesh shader support, mesh dispatches are
//! emulated by running a compute shader that generates vertex and index
//! buffers, then drawing with DrawInstanced/DrawIndexedInstanced.
//!
//! Not yet implemented: returns clear errors instead of dropping silently.

/// Whether mesh programs are emulated (compute + draw) on this host: one
/// without mesh shaders (the Iris Xe). On by default there;
/// `VICTORY_MESH_EMULATION=0` drops their draws as before.
pub(crate) fn emulating() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    std::env::var_os("VICTORY_MESH_EMULATION").is_none_or(|v| v != "0")
        && *ON.get_or_init(|| crate::host::host().is_some_and(|h| !h.mesh_shaders()))
}

pub(crate) mod pipeline;
pub(crate) mod buffers;
pub(crate) mod dispatch;

/// A mesh emulation pipeline: the compute shader that generates geometry,
/// plus the host resources it needs.
#[derive(Debug)]
pub(crate) struct MeshEmulation {
    /// The compute pipeline that runs the mesh shader logic.
    pub(crate) compute_pipeline: Option<windows::Win32::Graphics::Direct3D12::ID3D12PipelineState>,
    /// Root signature for the compute shader.
    pub(crate) root_signature: Option<windows::Win32::Graphics::Direct3D12::ID3D12RootSignature>,
    /// Whether this host can run mesh emulation (compute + draw path available).
    pub(crate) available: bool,
}

impl MeshEmulation {
    /// Create a new mesh emulation pipeline. Returns an error if the host
    /// cannot support it.
    pub(crate) fn new(
        _device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    ) -> Result<Self, String> {
        Err("mesh shader emulation not yet implemented: compute shader backend missing".to_string())
    }
}

/// Run a mesh dispatch via emulation: execute the compute shader to
/// generate vertex/index buffers, then draw.
#[allow(unused_variables)]
pub(crate) fn dispatch_mesh_emulated(
    _list: &crate::host::HostList,
    _emulation: &MeshEmulation,
    _x: u32,
) -> Result<(), String> {
    Err("mesh shader emulation not yet implemented".to_string())
}
