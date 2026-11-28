//! Mesh emulation vertex/index buffers (Phase 5).
//!
//! Buffers produced by the compute shader and consumed by DrawInstanced.
//! Not yet implemented.

pub(crate) struct MeshBuffers {
    pub(crate) vertex_buffer: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    pub(crate) index_buffer: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    pub(crate) vertex_count: u32,
    pub(crate) index_count: u32,
}

impl MeshBuffers {
    pub(crate) fn new() -> Self {
        Self {
            vertex_buffer: None,
            index_buffer: None,
            vertex_count: 0,
            index_count: 0,
        }
    }
}
