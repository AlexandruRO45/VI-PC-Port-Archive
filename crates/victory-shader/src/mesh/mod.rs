//! Mesh shader lowering: translates a translated mesh shader program into
//! a compute shader that generates vertex and index buffers, plus indirect
//! draw arguments. This is the Phase 5 mesh emulation backend.
//!
//! Architecture:
//!
//! Mesh Shader IR
//!     ↓
//! Lowering (this module)
//!     ↓
//! Compute Shader DXIL (via victory_shader::emit)
//!     ↓
//! Vertex Buffer / Index Buffer / Indirect Arguments
//!     ↓
//! DrawInstanced / DrawIndexedInstanced on host GPU

pub(crate) mod lowering;
pub(crate) mod ir;
pub(crate) mod outputs;

/// Result of lowering a mesh shader: the compute shader source (HLSL),
/// the expected vertex buffer size, index buffer size, and indirect
/// argument buffer size.
#[derive(Debug, Clone)]
pub(crate) struct MeshLowering {
    /// HLSL source for the compute shader that emulates the mesh shader.
    pub(crate) hlsl_source: String,
    /// Entry point name in the compute shader.
    pub(crate) entry_point: String,
    /// Maximum vertex count the compute shader can produce.
    pub(crate) max_vertices: u32,
    /// Maximum index count the compute shader can produce.
    pub(crate) max_indices: u32,
    /// Number of primitives per mesh dispatch group.
    pub(crate) primitives_per_group: u32,
    /// Whether the mesh shader uses per-primitive attributes.
    pub(crate) has_per_primitive_attributes: bool,
}

/// Lower a mesh shader's translated IR into a compute shader that writes
/// vertex and index buffers.
pub(crate) fn lower_mesh_shader() -> Result<MeshLowering, String> {
    // Phase 5 stub: the real lowering translates SSA IR to HLSL compute.
    // For now, return a clear error so draw.rs knows emulation is not
    // yet available instead of dropping silently.
    Err("mesh shader lowering not yet implemented: no compute shader backend".to_string())
}
