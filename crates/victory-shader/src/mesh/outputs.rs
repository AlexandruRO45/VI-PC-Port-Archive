//! Mesh shader output descriptions.

/// Description of a mesh shader output stream.
#[derive(Debug, Clone)]
pub(crate) struct MeshOutputs {
    /// Vertex output elements.
    pub(crate) vertex: Vec<VertexElement>,
    /// Index output format.
    pub(crate) index_format: IndexFormat,
    /// Per-primitive outputs.
    pub(crate) primitive: Vec<PrimitiveElement>,
}

#[derive(Debug, Clone)]
pub(crate) struct VertexElement {
    pub(crate) name: String,
    pub(crate) format: VertexFormat,
    pub(crate) offset: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VertexFormat {
    Float32x4,
    Float32x3,
    Float32x2,
    Float32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IndexFormat {
    R16Uint,
    R32Uint,
}

#[derive(Debug, Clone)]
pub(crate) struct PrimitiveElement {
    pub(crate) name: String,
    pub(crate) format: PrimitiveFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrimitiveFormat {
    Float32x4,
    Float32,
}
