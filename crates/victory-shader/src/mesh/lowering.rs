//! Mesh shader lowering implementation (Phase 5).
//!
//! Translates a mesh shader program into a compute shader that generates
//! vertex and index buffers. Not yet implemented: returns a clear error.

use super::{MeshLowering};
use crate::mesh::ir::Program;
use crate::mesh::outputs::MeshOutputs;

/// Lower a mesh shader's IR into a compute shader source.
pub(crate) fn lower(
    _program: &Program,
    _outputs: &MeshOutputs,
) -> Result<MeshLowering, String> {
    Err("mesh shader lowering not yet implemented: compute shader backend missing".to_string())
}
