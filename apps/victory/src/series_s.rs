//! Series S renderer selection for the supported executable.

use anyhow::{Context, Result, ensure};
use victory_loader::PreparedImage;

const SUPPORTED_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SELECTORS: [(u32, [u8; 6]); 2] = [
    (0x007e_93f0, [0x48, 0x83, 0xec, 0x28, 0x80, 0x3d]),
    (0x0540_0190, [0x48, 0x83, 0xec, 0x28, 0x48, 0x8b]),
];
// mov eax, 6; ret. Renderer 6 is the title's temporal resolve.
const TEMPORAL: [u8; 6] = [0xb8, 6, 0, 0, 0, 0xc3];

/// Selects the title's temporal resolve during setup and at frame time.
/// From VIctory-NVIDIA's Series S choice (ba360f5, GPL-3.0-or-later).
pub(super) fn select_temporal_resolve(image: &mut PreparedImage) -> Result<()> {
    ensure!(
        image.original_hash.to_hex().as_str() == SUPPORTED_BUILD,
        "Series S temporal resolve is only supported for the Series 1.0.2.1 executable"
    );
    let mut offsets = [0; SELECTORS.len()];
    for ((rva, expected), offset) in SELECTORS.into_iter().zip(&mut offsets) {
        *offset =
            image.info.rva_to_file_offset(rva).with_context(|| {
                format!("Series S renderer selector {rva:#x} is not file-backed")
            })? as usize;
        ensure!(
            image.bytes.get(*offset..*offset + expected.len()) == Some(expected.as_slice()),
            "unexpected bytes at Series S renderer selector {rva:#x}"
        );
    }
    for offset in offsets {
        image.bytes[offset..offset + TEMPORAL.len()].copy_from_slice(&TEMPORAL);
    }
    Ok(())
}
