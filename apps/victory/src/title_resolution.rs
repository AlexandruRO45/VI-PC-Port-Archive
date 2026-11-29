//! Early UI resolution for the identified Series 1.0.2.1 title.
//!
//! The title constructs an in-memory 3840x2160 `uiResolution` tree before it
//! opens its saved settings.xml. Its reflected width decoder then copies that
//! value into the display manager. This patch changes only the two numeric
//! nodes in that exact reflected field, before either dimension is decoded.
//! It edits the loader's derived image, never the title executable.

use anyhow::{Context, Result, ensure};
use victory_loader::PreparedImage;

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SITE: u32 = 0x4064984;
const ORIGINAL: [u8; 8] = [0x48, 0x89, 0xd1, 0xe8, 0x94, 0x99, 0x0d, 0xfc];
const CAVE: u32 = 0x55ff284;
const CAVE_SIZE: usize = 60;
const WIDTH_FIELD: u32 = 0x6c3870f;
const CONVERT_INTEGER: u32 = 0x13e320;
// The same title function reserves a fixed 82/64 MiB UI work area. At 720p
// that leaves 67 MiB unused and triggers its <=2 MiB remaining assertion.
// A debugger run measured 1 MiB remaining with both choices set to 16 MiB.
const RESERVE_LARGE: u32 = 0x247ad46;
const ORIGINAL_LARGE: [u8; 4] = 0x0520_0000u32.to_le_bytes();
const RESERVE_SMALL: u32 = 0x247ad4b;
const ORIGINAL_SMALL: [u8; 4] = 0x0400_0000u32.to_le_bytes();
const RESERVE_720P: [u8; 4] = 0x0100_0000u32.to_le_bytes();

fn displacement(after: u32, target: u32) -> Result<[u8; 4]> {
    let delta = i64::from(target) - i64::from(after);
    Ok(i32::try_from(delta)
        .context("title resolution jump is out of range")?
        .to_le_bytes())
}

/// A direct jump from the decoder to a checked, exact-build code cave.
fn site_jump() -> Result<[u8; 8]> {
    let mut out = [0x90; 8];
    out[0] = 0xe9;
    out[1..5].copy_from_slice(&displacement(SITE + 5, CAVE)?);
    Ok(out)
}

fn decoder(width: u32, height: u32) -> Result<Vec<u8>> {
    let mut code = Vec::with_capacity(CAVE_SIZE);
    // Compare the field's exact reflection descriptor. Other width fields
    // use this same integer decoder, so they must retain their own values.
    code.extend_from_slice(&[0x48, 0x8d, 0x05]); // lea rax,[rip+WIDTH_FIELD]
    code.extend_from_slice(&displacement(CAVE + 7, WIDTH_FIELD)?);
    code.extend_from_slice(&[0x48, 0x39, 0x47, 0x08]); // cmp [rdi+8],rax
    let skip = code.len() + 1;
    code.extend_from_slice(&[0x75, 0]); // jne original decoder

    code.extend_from_slice(&[0x48, 0x8b, 0x42, 0x08]); // width value object
    code.extend_from_slice(&[0xc7, 0x40, 0x08]);
    code.extend_from_slice(&width.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x8b, 0x42, 0x30]); // height sibling node
    code.extend_from_slice(&[0x48, 0x8b, 0x40, 0x08]); // height value object
    code.extend_from_slice(&[0xc7, 0x40, 0x08]);
    code.extend_from_slice(&height.to_le_bytes());

    let original = code.len();
    code.extend_from_slice(&[0x48, 0x89, 0xd1]); // mov rcx,rdx
    let call = code.len();
    code.push(0xe8);
    code.extend_from_slice(&displacement(CAVE + call as u32 + 5, CONVERT_INTEGER)?);
    let back = code.len();
    code.push(0xe9);
    code.extend_from_slice(&displacement(CAVE + back as u32 + 5, SITE + 8)?);
    code[skip] =
        u8::try_from(original - skip - 1).context("title resolution branch is too long")?;
    ensure!(
        code.len() <= CAVE_SIZE,
        "title resolution hook exceeds its code cave"
    );
    Ok(code)
}

fn offset(image: &PreparedImage, rva: u32, len: usize) -> Result<usize> {
    let text = image
        .info
        .sections
        .iter()
        .find(|section| section.name == ".text")
        .context("identified title has no .text section")?;
    ensure!(
        rva >= text.rva
            && rva
                .checked_add(len as u32)
                .is_some_and(|end| end <= text.rva + text.virtual_size),
        "title resolution patch is outside executable .text"
    );
    let at = image
        .info
        .rva_to_file_offset(rva)
        .context("title resolution RVA is not file-backed")? as usize;
    ensure!(
        at.checked_add(len)
            .is_some_and(|end| end <= image.bytes.len()),
        "title resolution patch exceeds image"
    );
    Ok(at)
}

/// Returns true only when this exact title build receives a paired override.
pub fn patch(image: &mut PreparedImage, width: u32, height: u32) -> Result<bool> {
    if image.original_hash.to_hex().as_str() != BUILD {
        return Ok(false);
    }
    ensure!(
        (width, height) == (1280, 720),
        "early title UI resolution is currently verified only at 1280x720"
    );
    let site = offset(image, SITE, ORIGINAL.len())?;
    let cave = offset(image, CAVE, CAVE_SIZE)?;
    let reserve_large = offset(image, RESERVE_LARGE, ORIGINAL_LARGE.len())?;
    let reserve_small = offset(image, RESERVE_SMALL, ORIGINAL_SMALL.len())?;
    ensure!(
        image.bytes[site..site + ORIGINAL.len()] == ORIGINAL,
        "title resolution decoder changed"
    );
    ensure!(
        image.bytes[cave..cave + CAVE_SIZE]
            .iter()
            .all(|&b| b == 0xcc),
        "title resolution code cave is occupied"
    );
    ensure!(
        image.bytes[reserve_large..reserve_large + ORIGINAL_LARGE.len()] == ORIGINAL_LARGE
            && image.bytes[reserve_small..reserve_small + ORIGINAL_SMALL.len()] == ORIGINAL_SMALL,
        "title UI work-area reserve changed"
    );
    let code = decoder(width, height)?;
    let jump = site_jump()?;
    image.bytes[cave..cave + code.len()].copy_from_slice(&code);
    image.bytes[site..site + jump.len()].copy_from_slice(&jump);
    image.bytes[reserve_large..reserve_large + RESERVE_720P.len()].copy_from_slice(&RESERVE_720P);
    image.bytes[reserve_small..reserve_small + RESERVE_720P.len()].copy_from_slice(&RESERVE_720P);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hook_targets_exact_decoder_and_returns_after_original_call() {
        let code = decoder(1280, 720).unwrap();
        assert_eq!(code.len(), 52);
        assert_eq!(code[0..3], [0x48, 0x8d, 0x05]);
        let field_delta = i32::from_le_bytes(code[3..7].try_into().unwrap());
        assert_eq!(
            i64::from(CAVE + 7) + i64::from(field_delta),
            i64::from(WIDTH_FIELD)
        );
        let call = code.len() - 10;
        assert_eq!(code[call], 0xe8);
        let call_delta = i32::from_le_bytes(code[call + 1..call + 5].try_into().unwrap());
        assert_eq!(
            i64::from(CAVE + call as u32 + 5) + i64::from(call_delta),
            i64::from(CONVERT_INTEGER)
        );
        let back = code.len() - 5;
        assert_eq!(code[back], 0xe9);
        let back_delta = i32::from_le_bytes(code[back + 1..back + 5].try_into().unwrap());
        assert_eq!(
            i64::from(CAVE + back as u32 + 5) + i64::from(back_delta),
            i64::from(SITE + 8)
        );
        let jump = site_jump().unwrap();
        assert_eq!(
            i64::from(SITE + 5) + i64::from(i32::from_le_bytes(jump[1..5].try_into().unwrap())),
            i64::from(CAVE)
        );
    }

    #[test]
    fn measured_720p_reserve_replaces_both_title_choices() {
        assert_eq!(u32::from_le_bytes(ORIGINAL_LARGE), 82 * 1024 * 1024);
        assert_eq!(u32::from_le_bytes(ORIGINAL_SMALL), 64 * 1024 * 1024);
        assert_eq!(u32::from_le_bytes(RESERVE_720P), 16 * 1024 * 1024);
    }
}
