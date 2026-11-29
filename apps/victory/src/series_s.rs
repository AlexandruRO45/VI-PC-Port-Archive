//! Series S renderer selection for the supported executable.

use anyhow::{Context, Result, ensure};
use std::ops::Range;
use victory_loader::PreparedImage;

const SUPPORTED_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SELECTORS: [(u32, [u8; 6]); 2] = [
    (0x007e_93f0, [0x48, 0x83, 0xec, 0x28, 0x80, 0x3d]),
    (0x0540_0190, [0x48, 0x83, 0xec, 0x28, 0x48, 0x8b]),
];
// mov eax, 6; ret. Renderer 6 is the title's temporal resolve.
const TEMPORAL: [u8; 6] = [0xb8, 6, 0, 0, 0, 0xc3];

#[derive(Clone, Copy)]
pub(super) enum Mode {
    Standard,
    Native720,
}

impl Mode {
    pub(super) fn requested() -> Option<Self> {
        match std::env::var("VICTORY_SERIES_S_TEMPORAL").as_deref() {
            Ok("1") => Some(Self::Standard),
            Ok("720p") => Some(Self::Native720),
            _ => None,
        }
    }
}

/// Selects the title's temporal resolve during setup and at frame time.
/// From VIctory-NVIDIA's Series S choice (ba360f5, GPL-3.0-or-later).
pub(super) fn prepare(image: &mut PreparedImage, mode: Mode) -> Result<()> {
    ensure!(
        image.original_hash.to_hex().as_str() == SUPPORTED_BUILD,
        "Series S temporal resolve is only supported for the Series 1.0.2.1 executable"
    );
    let mut ranges = [0..0, 0..0];
    for ((rva, expected), range) in SELECTORS.into_iter().zip(&mut ranges) {
        *range = file_range(image, rva, expected.len())?;
        ensure!(
            image.bytes[range.clone()] == expected,
            "unexpected bytes at Series S renderer selector {rva:#x}"
        );
    }
    if matches!(mode, Mode::Native720) {
        prepare_720p(image)?;
    }
    for range in ranges {
        image.bytes[range].copy_from_slice(&TEMPORAL);
    }
    Ok(())
}

fn file_range(image: &PreparedImage, rva: u32, len: usize) -> Result<Range<usize>> {
    let start = image
        .info
        .rva_to_file_offset(rva)
        .with_context(|| format!("Series S patch at {rva:#x} is not file-backed"))?
        as usize;
    let last_rva = rva + u32::try_from(len - 1)?;
    let end = start + len;
    ensure!(
        image
            .info
            .rva_to_file_offset(last_rva)
            .map(|offset| offset as usize)
            == Some(end - 1)
            && end <= image.bytes.len(),
        "Series S patch at {rva:#x} crosses file-backed data"
    );
    Ok(start..end)
}

/// Keep the legacy UI layout and make both scene and output 1280×720. The
/// video settings hook follows VIctory-NVIDIA's 1440p work, based on DexNom's
/// fork. The original executable is never modified.
fn prepare_720p(image: &mut PreparedImage) -> Result<()> {
    const SETTINGS: u32 = 0x01d7_0b98;
    const CAVE: u32 = 0x055f_f285;
    const SETTINGS_LEN: usize = 11;
    const CAVE_LEN: usize = 59;
    const STOCK_SETTINGS: &str = "9d8829e6720f7624fd7004b8905ccfd6e1d9c6610ec186100f8350e091344038";

    let settings = file_range(image, SETTINGS, SETTINGS_LEN)?;
    let cave = file_range(image, CAVE, CAVE_LEN)?;
    let scale = file_range(image, 0x028f_1e7e, 4)?;
    let pool = file_range(image, 0x0247_ad45, 5)?;
    ensure!(
        blake3::hash(&image.bytes[settings.clone()])
            .to_hex()
            .as_str()
            == STOCK_SETTINGS
            && image.bytes[cave.clone()].iter().all(|&byte| byte == 0xcc)
            && image.bytes[scale.clone()] == (2.0f32 / 3.0).to_le_bytes()
            && image.bytes[pool.clone()] == [0xb8, 0, 0, 0x20, 5],
        "unexpected Series S 720p settings, pool, scale or padding bytes"
    );

    // Repeat the settings store, then write the output width and height.
    let mut code = Vec::from([0xc5, 0xfe, 0x7f, 0x86, 0x38, 0x06, 0, 0, 0x48, 0xb8]);
    code.extend_from_slice(&1280u32.to_le_bytes());
    code.extend_from_slice(&720u32.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x89, 0x86, 0x54, 0x06, 0, 0, 0xc5, 0xf8, 0x77]);
    let jump_back = i32::try_from(
        i64::from(SETTINGS) + SETTINGS_LEN as i64 - i64::from(CAVE) - code.len() as i64 - 5,
    )?;
    code.push(0xe9);
    code.extend_from_slice(&jump_back.to_le_bytes());
    let jump_out = i32::try_from(i64::from(CAVE) - i64::from(SETTINGS) - 5)?;
    let mut hook = [0x90; SETTINGS_LEN];
    hook[0] = 0xe9;
    hook[1..5].copy_from_slice(&jump_out.to_le_bytes());

    // 72 MiB covers two 4K legacy UI surfaces and two 720p UI targets,
    // rounded up to the title allocator's 2 MiB granularity.
    image.bytes[pool].copy_from_slice(&[0xb8, 0, 0, 0x80, 4]);
    image.bytes[scale].copy_from_slice(&1.0f32.to_le_bytes());
    image.bytes[cave.start..cave.start + code.len()].copy_from_slice(&code);
    image.bytes[settings].copy_from_slice(&hook);
    Ok(())
}
