//! Native SDR display profiles for the supported Series X retail image
//! (the supported build): the title presents at 3840x2160 on Series X, its
//! scene drawn smaller and scaled up by its own temporal pass. With a native
//! output asked for (`VICTORY_NATIVE_1440P=1` for 2560x1440,
//! `VICTORY_NATIVE_ULTRAWIDE=1` for 3440x1440, or `VICTORY_RENDER_1080P=1` for
//! a 1920x1080 scene scaled to 1440p), the image's SDR display mode, the
//! scanout reservation, the temporal scene scale and the Settings viewport
//! load are patched before it is mapped: the title then makes that output,
//! and no 4K pass runs.
//!
//! Ported from DexNom's fork (DexNom/VIctory, `apps/victory/src/native_1440p.rs`,
//! GPL-3.0-or-later), its native 1440p part only. Every field is checked
//! against the stock bytes first: another build is refused, not patched.

use anyhow::{Context, Result, ensure};
use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
use victory_hle::streamline::Mode;
use victory_loader::PreparedImage;

/// Whether `bytes` are the stock ones whose BLAKE3 hash (hex) is `hash`.
/// The stock bytes of each place patched are kept as their hash only: no
/// bytes of the title are in this repository.
pub(super) fn same(bytes: &[u8], hash: &str) -> bool {
    blake3::hash(bytes).to_hex().as_str() == hash
}

pub(super) const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
pub(super) const WIDTH: u32 = 2560;
pub(super) const HEIGHT: u32 = 1440;
/// The 3440x1440 ultrawide output (`VICTORY_NATIVE_ULTRAWIDE=1`), the same
/// 1440p-tall profile a step wider. Height stays `HEIGHT`.
pub(super) const ULTRAWIDE_WIDTH: u32 = 3440;
pub(super) fn ultrawide_output(value: Option<&str>) -> Option<((u32, u32), &'static str)> {
    match value {
        Some("1" | "3440x1440") => Some(((ULTRAWIDE_WIDTH, HEIGHT), "ultrawide")),
        Some("3840x1080") => Some(((3840, 1080), "3840x1080")),
        Some("5120x1440") => Some(((5120, 1440), "5120x1440")),
        _ => None,
    }
}

const SDR_MODE: u32 = 0x0615_c100;
const STOCK_SDR_MODE: &str = "abfb5438d8153b6a0b8d08f33f4f0066e5383925b55aacc5f669131f3f51d4cf";
const SCANOUT_RESERVATION: u32 = 0x0247_ad4a;
const STOCK_SCANOUT_RESERVATION: &str = "092b2fd9854a87744a1283c450072b33fcee8713120f25e33a760e6e3c0a262c";
const TEMPORAL_SCALE: u32 = 0x028f_1e7e;
const UI_VIEWPORT_LOAD: u32 = 0x0580_48d4;
const STOCK_UI_VIEWPORT_LOAD: &str = "977fec47bc1ce1900aa670cbd98438e24f179b3aa5fb248d5f553a1801e26fd1";

fn scene_for((width, height): (u32, u32), render_1080p: bool) -> (u32, u32, f32) {
    if render_1080p {
        (1920, 1080, 1920.0 / width as f32)
    } else {
        (width, height, 1.0)
    }
}

/// Patches the verified retail image for the selected output and returns the scene size.
pub(super) fn prepare(image: &mut PreparedImage, render_1080p: bool, output: (u32, u32)) -> Result<(u32, u32)> {
    let (width, height) = output;
    ensure!(
        image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "1440p output is only known for the retail build {RETAIL_BUILD}"
    );

    let mode = field::<16>(image, SDR_MODE)?;
    ensure!(same(&mode[..], STOCK_SDR_MODE), "unexpected Series X SDR mode");
    mode[..4].copy_from_slice(&width.to_le_bytes());
    mode[4..8].copy_from_slice(&height.to_le_bytes());

    // Two 64 KiB-aligned, tiled RGBA8 scanout buffers. The reservation is
    // rounded to 2 MiB, matching the title's allocation check. `width` need
    // not be a multiple of 64: the tiled layout rounds the pitch up to the
    // 64 KiB block's 128-texel width (3440 lays out as 3456), so no guess is
    // made here. If `Texture::new` still refuses the surface, the error is
    // returned as-is rather than rounded to a width that might not match the
    // title's own.
    let texture = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d,
        width,
        height,
        depth_or_array: 1,
        mips: 1,
        format: 28,
        samples: 1,
        swizzle: Swizzle::SW_64KB_D_X,
    })
    .map_err(|error| anyhow::anyhow!("scanout layout for a {width}x{height} output: {error:?}"))?;
    let pool_size =
        u32::try_from((texture.size.next_multiple_of(64 * 1024) * 2).next_multiple_of(2 << 20))?;
    let reservation = field::<5>(image, SCANOUT_RESERVATION)?;
    ensure!(same(&reservation[..], STOCK_SCANOUT_RESERVATION), "unexpected Series X scanout reservation");
    reservation[1..].copy_from_slice(&pool_size.to_le_bytes());

    let scale = field::<4>(image, TEMPORAL_SCALE)?;
    ensure!(*scale == (2.0f32 / 3.0).to_le_bytes(), "unexpected Series X temporal scene scale");
    let (render_width, render_height, render_scale) = scene_for(output, render_1080p);
    *scale = render_scale.to_le_bytes();

    // Settings lays out its preview panels with a viewport setter of its
    // own that loads the legacy UI size (3840x2160) even when a 1440p UI
    // surface was made: it reads the selected SDR mode instead.
    let viewport = field::<8>(image, UI_VIEWPORT_LOAD)?;
    ensure!(same(&viewport[..], STOCK_UI_VIEWPORT_LOAD), "unexpected Settings viewport size load");
    let displacement = (SDR_MODE as i32) - (UI_VIEWPORT_LOAD as i32 + 8);
    viewport[4..].copy_from_slice(&displacement.to_le_bytes());
    Ok((render_width, render_height))
}

const LEGACY_UI_WIDTH: u32 = 3840;
const LEGACY_UI_HEIGHT: u32 = 2160;
/// The shared video-settings copy used at startup and for later settings changes.
const SETTINGS_COPY: u32 = 0x01d7_0b98;
const STOCK_SETTINGS_COPY: &str =
    "9d8829e6720f7624fd7004b8905ccfd6e1d9c6610ec186100f8350e091344038";
const SETTINGS_COPY_LEN: usize = 11;
/// Free padding within the image executable section.
const SETTINGS_CAVE: u32 = 0x055f_f285;
const SETTINGS_CAVE_LEN: usize = 59;

pub(super) fn ui_layout_size((width, height): (u32, u32)) -> (u32, u32) {
    let width = u64::from(width) * u64::from(LEGACY_UI_HEIGHT);
    let height = u64::from(height);
    let width = (width + height / 2).checked_div(height).unwrap_or_default();
    if (u64::from(LEGACY_UI_WIDTH)..=7680).contains(&width) {
        (width as u32, LEGACY_UI_HEIGHT)
    } else {
        (LEGACY_UI_WIDTH, LEGACY_UI_HEIGHT)
    }
}

/// Writes separate layout and output sizes into each video settings copy.
fn settings_cave_bytes(
    output: (u32, u32),
    layout: (u32, u32),
    stock_copy: &[u8; SETTINGS_COPY_LEN],
) -> Result<Vec<u8>> {
    let pair = |w: u32, h: u32| (u64::from(h) << 32 | u64::from(w)).to_le_bytes();
    let mut cave = Vec::with_capacity(SETTINGS_CAVE_LEN);
    cave.extend_from_slice(&stock_copy[..8]);
    cave.extend_from_slice(&[0xc6, 0x86, 0x38, 0x06, 0, 0, 0x01]); // mov byte [rsi+0x638], 1
    cave.extend_from_slice(&[0x48, 0xb8]); // mov rax, legacy size
    cave.extend_from_slice(&pair(layout.0, layout.1));
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x3c, 0x06, 0, 0]); // mov [rsi+0x63c], rax
    cave.extend_from_slice(&[0x48, 0xb8]); // mov rax, output size
    cave.extend_from_slice(&pair(output.0, output.1));
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x54, 0x06, 0, 0]); // mov [rsi+0x654], rax
    cave.extend_from_slice(&stock_copy[8..]);
    let back = i64::from(SETTINGS_COPY) + SETTINGS_COPY_LEN as i64
        - (i64::from(SETTINGS_CAVE) + cave.len() as i64 + 5);
    cave.push(0xe9); // jmp back
    cave.extend_from_slice(&i32::try_from(back)?.to_le_bytes());
    ensure!(
        cave.len() <= SETTINGS_CAVE_LEN,
        "settings cave code too long"
    );
    Ok(cave)
}

/// `jmp cave` and NOPs over the copy's last store.
fn settings_copy_bytes() -> Result<[u8; SETTINGS_COPY_LEN]> {
    let mut site = [0x90; SETTINGS_COPY_LEN];
    site[0] = 0xe9;
    let to = i64::from(SETTINGS_CAVE) - (i64::from(SETTINGS_COPY) + 5);
    site[1..5].copy_from_slice(&i32::try_from(to)?.to_le_bytes());
    Ok(site)
}

/// Bytes of one 64 KiB-aligned, 64 KiB-tiled RGBA8 UI surface.
fn ui_surface_bytes(width: u32, height: u32) -> Result<u64> {
    let texture = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d,
        width,
        height,
        depth_or_array: 1,
        mips: 1,
        format: 28,
        samples: 1,
        swizzle: Swizzle::SW_64KB_D_X,
    })
    .map_err(|error| anyhow::anyhow!("UI surface layout ({width}x{height}): {error:?}"))?;
    Ok(texture.size.next_multiple_of(64 * 1024))
}

/// The title allocates two layout surfaces and two SDR targets from this pool.
/// It asserts that fewer than 2 MiB remain after allocation.
fn ui_pool_size(layout: (u32, u32), targets: (u32, u32)) -> Result<u32> {
    Ok(u32::try_from(
        ((ui_surface_bytes(layout.0, layout.1)? + ui_surface_bytes(targets.0, targets.1)?) * 2)
            .next_multiple_of(2 << 20),
    )?)
}

/// Apply the widescreen settings and allocate the UI pool for both surface sizes.
pub(super) fn prepare_wide(image: &mut PreparedImage, output: (u32, u32)) -> Result<(u32, u32)> {
    ensure!(
        image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "ultrawide HUD layout needs the retail build {RETAIL_BUILD}"
    );
    let layout = ui_layout_size(output);
    let pool_size = ui_pool_size(layout, output)?;
    let site_patch = settings_copy_bytes()?;
    ensure!(
        same(field::<16>(image, SDR_MODE)?, STOCK_SDR_MODE),
        "unexpected Series X SDR mode"
    );
    ensure!(
        same(
            field::<5>(image, SCANOUT_RESERVATION)?,
            STOCK_SCANOUT_RESERVATION
        ),
        "unexpected Series X UI pool"
    );
    let stock = field::<SETTINGS_COPY_LEN>(image, SETTINGS_COPY)?;
    ensure!(same(stock, STOCK_SETTINGS_COPY), "unexpected settings copy");
    let code = settings_cave_bytes(output, layout, stock)?;
    ensure!(
        field::<SETTINGS_CAVE_LEN>(image, SETTINGS_CAVE)?
            .iter()
            .all(|&b| b == 0xcc),
        "settings cave is occupied"
    );
    ensure!(
        *field::<4>(image, TEMPORAL_SCALE)? == (2.0_f32 / 3.0).to_le_bytes(),
        "unexpected Series X temporal scene scale"
    );

    let mode = field::<16>(image, SDR_MODE)?;
    mode[..4].copy_from_slice(&output.0.to_le_bytes());
    mode[4..8].copy_from_slice(&output.1.to_le_bytes());
    field::<5>(image, SCANOUT_RESERVATION)?[1..].copy_from_slice(&pool_size.to_le_bytes());
    field::<SETTINGS_CAVE_LEN>(image, SETTINGS_CAVE)?[..code.len()].copy_from_slice(&code);
    *field::<SETTINGS_COPY_LEN>(image, SETTINGS_COPY)? = site_patch;
    *field::<4>(image, TEMPORAL_SCALE)? = 1.0_f32.to_le_bytes();
    Ok(output)
}

pub(super) fn hud_layout(output: (u32, u32), enabled: bool) -> Option<(u32, u32)> {
    let layout = ui_layout_size(output);
    (enabled && layout.0 > LEGACY_UI_WIDTH).then_some(layout)
}

#[test]
fn ultrawide_hud_layout_is_opt_in() {
    assert_eq!(hud_layout((3440, 1440), false), None);
    assert_eq!(hud_layout((5120, 1440), false), None);
    assert_eq!(hud_layout((2560, 1440), true), None);
    assert_eq!(hud_layout((3440, 1440), true), Some((5160, 2160)));
    assert_eq!(hud_layout((5120, 1440), true), Some((7680, 2160)));
}

/// The title's renderer selection: renderer 6 (the title's own temporal
/// pass), or on Series S with the upscaler there the FidelityFX path, 7.
const RENDERER_SELECTION: u32 = 0x007e_9421;
const STOCK_RENDERER_SELECTION: &str = "f0633abf37df17124108b1e37be64645bd4b2412b0524c2f89334f22bd948464";
/// The FidelityFX path's render size: the console check's result (Series S)
/// is noted as the FidelityFX quality mode and picks the scaled branch,
/// whose scale multiplies the output size.
const UPSCALER_SIZING: u32 = 0x028e_f69a;
const STOCK_UPSCALER_SIZING: &str = "2ae2ac102d12ca003cb218413ef018e4dba68fc2003654a30c1743e13a820ffd";
/// The native branch's load of 1.0, and the scaled branch's of the scale.
const NATIVE_LOAD: u32 = 0x028e_f6a8;
const STOCK_NATIVE_LOAD: &str = "2579c24601d173b086a8136edf54ffd82720e6bf186f9139274bb09a45ddadf5";
const SCALED_LOAD: u32 = 0x028e_f6b2;
const STOCK_SCALED_LOAD: &str = "e218882c95d2e16163a409d55b3451519414eb87c4d6220785dc09852d4e14f4";
/// The scale the scaled branch loads (shared with other code: not written).
const UPSCALER_SCALE: u32 = 0x0615_d95c;

/// Makes the title render through its FidelityFX upscaler path (renderer 7,
/// as Series S does) with the scene at `mode`'s scale of the output, so that
/// DLSS can take its upscale dispatches over (`victory_hle::modules::fidelityfx`).
/// On Series X the stock title uses its own temporal pass instead and never
/// loads its upscaler. The FidelityFX quality mode the title notes is
/// `mode`'s; the temporal scene scale (the title's own pass, and
/// `prepare`'s 1440p patch) is set to the same scale, as the stock Series X
/// image pairs them (2/3 each). Every patched instruction is checked against
/// the stock bytes first; nothing is written if one differs.
///
/// From DexNom's fork (DexNom/VIctory, `apps/victory/src/native_1440p.rs`,
/// `prepare_fsr_4k`, GPL-3.0-or-later), there for a 4K output; kept here
/// with the 1440p one.
pub(super) fn prepare_upscaler(image: &mut PreparedImage, mode: Mode) -> Result<()> {
    ensure!(
        image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "the upscaler path is only known for the retail build {RETAIL_BUILD}"
    );
    ensure!(same(&field::<8>(image, RENDERER_SELECTION)?[..], STOCK_RENDERER_SELECTION), "unexpected renderer selection");
    ensure!(same(&field::<14>(image, UPSCALER_SIZING)?[..], STOCK_UPSCALER_SIZING), "unexpected upscaler render size selection");
    ensure!(same(&field::<10>(image, NATIVE_LOAD)?[..], STOCK_NATIVE_LOAD), "unexpected upscaler native scale load");
    ensure!(same(&field::<8>(image, SCALED_LOAD)?[..], STOCK_SCALED_LOAD), "unexpected upscaler scaled load");
    ensure!(*field::<4>(image, UPSCALER_SCALE)? == (2.0f32 / 3.0).to_le_bytes(), "unexpected upscaler scale");
    let temporal = f32::from_le_bytes(*field::<4>(image, TEMPORAL_SCALE)?);
    ensure!(
        temporal == 2.0 / 3.0 || temporal == 1.0,
        "unexpected temporal scene scale {temporal} (stock 2/3, or 1 with the 1440p output)"
    );
    // Renderer 7 every time it is asked (the console check has run).
    *field::<8>(image, RENDERER_SELECTION)? = [0xb8, 7, 0, 0, 0, 0x90, 0x90, 0x90];
    // `mov eax, mode; mov [r14+0x90], eax; jmp scaled`.
    *field::<14>(image, UPSCALER_SIZING)? = [0xb8, mode.ffx_mode(), 0, 0, 0, 0x41, 0x89, 0x86, 0x90, 0, 0, 0, 0xeb, 0x0a];
    if mode != Mode::Quality {
        // The jump leaves the native branch unreached: its load's operand
        // becomes a literal of ours, which the scaled branch loads.
        let literal = NATIVE_LOAD + 4;
        *field::<4>(image, literal)? = mode.scale().to_le_bytes();
        let displacement = literal as i32 - (SCALED_LOAD as i32 + 8);
        *field::<4>(image, SCALED_LOAD + 4)? = displacement.to_le_bytes();
    }
    *field::<4>(image, TEMPORAL_SCALE)? = mode.scale().to_le_bytes();
    Ok(())
}

fn field<const N: usize>(image: &mut PreparedImage, rva: u32) -> Result<&mut [u8; N]> {
    let offset = image.info.rva_to_file_offset(rva).context("display profile field missing")? as usize;
    image
        .bytes
        .get_mut(offset..offset + N)
        .context("incomplete display profile field")?
        .try_into()
        .context("invalid display profile field length")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widescreen_allocations_cover_both_ui_surface_pairs() {
        for output in [(3440, 1440), (5120, 1440), (3840, 1080)] {
            let layout = ui_layout_size(output);
            let used = (ui_surface_bytes(layout.0, layout.1).unwrap()
                + ui_surface_bytes(output.0, output.1).unwrap())
                * 2;
            let reserved = u64::from(ui_pool_size(layout, output).unwrap());
            assert!(reserved >= used && reserved - used < 2 << 20);
            assert_eq!(reserved % (2 << 20), 0);
        }
    }

    #[test]
    fn patches_the_three_retail_ultrawide_profiles() {
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        for output in [(3440, 1440), (5120, 1440), (3840, 1080)] {
            let mut image = victory_loader::prepare(&bytes).unwrap();
            let original_copy = *field::<SETTINGS_COPY_LEN>(&mut image, SETTINGS_COPY).unwrap();
            assert_eq!(prepare_wide(&mut image, output).unwrap(), output);
            let mode = field::<16>(&mut image, SDR_MODE).unwrap();
            assert_eq!(mode[..4], output.0.to_le_bytes());
            assert_eq!(mode[4..8], output.1.to_le_bytes());
            let layout = ui_layout_size(output);
            let pool = field::<5>(&mut image, SCANOUT_RESERVATION).unwrap();
            assert_eq!(
                pool[1..],
                ui_pool_size(layout, output).unwrap().to_le_bytes()
            );
            let cave = field::<SETTINGS_CAVE_LEN>(&mut image, SETTINGS_CAVE).unwrap();
            let expected = settings_cave_bytes(output, layout, &original_copy).unwrap();
            assert_eq!(cave[..expected.len()], expected);
            assert!(prepare_wide(&mut image, output).is_err());
        }
    }



    #[test]
    fn native_ultrawide_accepts_presets_and_keeps_the_legacy_switch() {
        assert_eq!(ultrawide_output(None), None);
        assert_eq!(ultrawide_output(Some("0")), None);
        assert_eq!(ultrawide_output(Some("1")), Some(((3440, 1440), "ultrawide")));
        assert_eq!(ultrawide_output(Some("3440x1440")), ultrawide_output(Some("1")));
        assert_eq!(ultrawide_output(Some("3840x1080")), Some(((3840, 1080), "3840x1080")));
        assert_eq!(ultrawide_output(Some("5120x1440")), Some(((5120, 1440), "5120x1440")));
        assert_eq!(ultrawide_output(Some("8192x2048")), None);
    }

    /// With the retail executable named by `VICTORY_DISPLAY_PROFILE_TEST_IMAGE`
    /// (not part of the repository): the four fields hold what a 1440p
    /// output needs, for both scene sizes and both widths; without it,
    /// nothing is checked.
    #[test]
    fn patches_the_retail_image_for_1440p() {
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        for (output, render_1080p, scene) in [
            ((WIDTH, HEIGHT), false, (2560, 1440)),
            ((WIDTH, HEIGHT), true, (1920, 1080)),
            ((ULTRAWIDE_WIDTH, HEIGHT), false, (3440, 1440)),
            ((3840, 1080), false, (3840, 1080)),
            ((5120, 1440), false, (5120, 1440)),
        ] {
            let mut image = victory_loader::prepare(&bytes).unwrap();
            assert_eq!(prepare(&mut image, render_1080p, output).unwrap(), scene);
            let mode = *field::<16>(&mut image, SDR_MODE).unwrap();
            assert_eq!(mode[..4], output.0.to_le_bytes());
            assert_eq!(mode[4..8], output.1.to_le_bytes());
            let scale = f32::from_le_bytes(*field::<4>(&mut image, TEMPORAL_SCALE).unwrap());
            assert_eq!((output.0 as f32 * scale) as u32, scene.0);
            let load = *field::<8>(&mut image, UI_VIEWPORT_LOAD).unwrap();
            let disp = i32::from_le_bytes(load[4..].try_into().unwrap());
            assert_eq!(UI_VIEWPORT_LOAD.wrapping_add(8).wrapping_add_signed(disp), SDR_MODE);
            // Patched once, the image is no longer the stock one: refused.
            assert!(prepare(&mut image, render_1080p, output).is_err());
        }
    }

    /// The width-dependent scene/scale arithmetic, without the retail image:
    /// the full output at scale 1, and 1920x1080 at 1920/width.
    #[test]
    fn scene_and_scale_follow_the_width() {
        assert_eq!(scene_for((3840, 1080), false), (3840, 1080, 1.0));
        assert_eq!(scene_for((5120, 1440), false), (5120, 1440, 1.0));
        assert_eq!(scene_for((WIDTH, HEIGHT), false), (2560, 1440, 1.0));
        assert_eq!(scene_for((WIDTH, HEIGHT), true), (1920, 1080, 0.75));
        assert_eq!(scene_for((ULTRAWIDE_WIDTH, HEIGHT), false), (3440, 1440, 1.0));
        let (w, h, scale) = scene_for((ULTRAWIDE_WIDTH, HEIGHT), true);
        assert_eq!((w, h), (1920, 1080));
        assert!((scale - 1920.0 / 3440.0).abs() < 1e-6, "scale {scale}");
    }

    /// With the retail executable (as above): the upscaler path at each
    /// scale, alone (4K output) and after the 1440p patch; the scaled
    /// branch then loads the mode's scale and the noted mode is its
    /// FidelityFX mode.
    #[test]
    fn patches_the_upscaler_path() {
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        for native in [false, true] {
            for mode in [Mode::Dlaa, Mode::Quality, Mode::Balanced, Mode::Performance, Mode::UltraPerformance] {
                let mut image = victory_loader::prepare(&bytes).unwrap();
                if native {
                    prepare(&mut image, false, (WIDTH, HEIGHT)).unwrap();
                }
                prepare_upscaler(&mut image, mode).unwrap();
                assert_eq!(*field::<8>(&mut image, RENDERER_SELECTION).unwrap(), [0xb8, 7, 0, 0, 0, 0x90, 0x90, 0x90]);
                let sizing = *field::<14>(&mut image, UPSCALER_SIZING).unwrap();
                assert_eq!(sizing[1], mode.ffx_mode());
                assert_eq!(sizing[12..], [0xeb, 0x0a]);
                // The jump lands on the scaled load.
                assert_eq!(UPSCALER_SIZING + 14 + 0x0a, SCALED_LOAD);
                let disp = i32::from_le_bytes(*field::<4>(&mut image, SCALED_LOAD + 4).unwrap());
                let loaded = (SCALED_LOAD + 8).wrapping_add_signed(disp);
                assert_eq!(f32::from_le_bytes(*field::<4>(&mut image, loaded).unwrap()), mode.scale());
                assert_eq!(f32::from_le_bytes(*field::<4>(&mut image, TEMPORAL_SCALE).unwrap()), mode.scale());
                // The shared constant stays as it was.
                assert_eq!(*field::<4>(&mut image, UPSCALER_SCALE).unwrap(), (2.0f32 / 3.0).to_le_bytes());
                // Patched once, refused.
                assert!(prepare_upscaler(&mut image, mode).is_err());
            }
        }
    }
}
