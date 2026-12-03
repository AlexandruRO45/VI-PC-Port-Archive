//! Allocation of list scratch memory.

use super::Host;
use std::sync::OnceLock;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// Whether lists' scratch memory lies in the card's own memory, mapped by the
/// CPU (`D3D12_HEAP_TYPE_GPU_UPLOAD`, with a resizable BAR), instead of upload
/// memory in the PC's (`VICTORY_SCRATCH_VRAM=1`; off by default, and where
/// the system offers no such memory).
///
/// The card reads scratch while it runs the list: the batched argument
/// clamps' tables of jobs ([`crate::indirect::batch`]), rectangles' corners,
/// constants. From upload memory each read crosses the bus, and a clamp
/// waits for its table's count, then its jobs, between two full waits, 187
/// times a frame. Replayed with only the "list scratch" buffers in the
/// card's memory (`victory replay --buffers vram --only-buffers name=list
/// scratch`), a frame on an RX 7900 XTX took 30.96 and 30.80 ms against
/// 32.16 and 31.76 in turns (2026-12-02). The CPU only writes scratch
/// (`write_volatile`, never read back), as mapped card memory wants: a read
/// of it crosses the bus a few bytes at a time.
fn scratch_vram() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SCRATCH_VRAM").is_some_and(|v| v == "1");
        tracing::info!(on, "lists' scratch in the card's memory the CPU maps (VICTORY_SCRATCH_VRAM=1)");
        on
    })
}

/// A buffer for scratch of `size` bytes: in the card's memory with
/// [`scratch_vram`] where the system offers it, else upload memory.
#[track_caller]
pub(super) fn buffer(host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if scratch_vram()
        && let Some(made) = host.mapped_card_buffer(size, false)
    {
        return Some(made);
    }
    host.upload_buffer(size)
}
