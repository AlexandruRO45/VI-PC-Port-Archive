//! A 2560x1440 SDR display for the supported Series X retail image (the game,
//! 1.0.2.1): the title presents at 3840x2160 on Series X, its scene drawn at
//! 2560x1440 and scaled up by its own temporal pass. With 1440p asked for
//! (`VICTORY_NATIVE_1440P=1`, or `VICTORY_RENDER_1080P=1` for a 1920x1080
//! scene scaled to 1440p), the image's SDR display mode, the scanout
//! reservation, the temporal scene scale and the Settings viewport load are
//! patched before it is mapped: the title then makes a 1440p output, and no
//! 4K pass runs.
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
fn same(bytes: &[u8], hash: &str) -> bool {
    blake3::hash(bytes).to_hex().as_str() == hash
}

pub(super) const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
pub(super) const WIDTH: u32 = 2560;
pub(super) const HEIGHT: u32 = 1440;
const SDR_MODE: u32 = 0x0615_c100;
const STOCK_SDR_MODE: &str = "abfb5438d8153b6a0b8d08f33f4f0066e5383925b55aacc5f669131f3f51d4cf";
const SCANOUT_RESERVATION: u32 = 0x0247_ad4a;
const TEMPORAL_SCALE: u32 = 0x028f_1e7e;
const UI_VIEWPORT_LOAD: u32 = 0x0580_48d4;

/// Patches `image` for a 2560x1440 output; the scene is drawn at 2560x1440,
/// or at 1920x1080 with `render_1080p`. Returns the scene's size.
pub(super) fn prepare(image: &mut PreparedImage, render_1080p: bool) -> Result<(u32, u32)> {
    ensure!(
        image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "1440p output is only known for the retail build {RETAIL_BUILD}"
    );

    let mode = field::<16>(image, SDR_MODE)?;
    ensure!(same(&mode[..], STOCK_SDR_MODE), "unexpected Series X SDR mode");
    mode[..4].copy_from_slice(&WIDTH.to_le_bytes());
    mode[4..8].copy_from_slice(&HEIGHT.to_le_bytes());

    // Two 64 KiB-aligned, tiled RGBA8 scanout buffers. The reservation is
    // rounded to 2 MiB, matching the title's allocation check.
    let texture = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d,
        width: WIDTH,
        height: HEIGHT,
        depth_or_array: 1,
        mips: 1,
        format: 28,
        samples: 1,
        swizzle: Swizzle::SW_64KB_D_X,
    })
    .map_err(|error| anyhow::anyhow!("1440p scanout layout: {error:?}"))?;
    let pool_size =
        u32::try_from((texture.size.next_multiple_of(64 * 1024) * 2).next_multiple_of(2 << 20))?;
    let reservation = field::<5>(image, SCANOUT_RESERVATION)?;
    ensure!(*reservation == [0xb9, 0, 0, 0, 4], "unexpected Series X scanout reservation");
    reservation[1..].copy_from_slice(&pool_size.to_le_bytes());

    let scale = field::<4>(image, TEMPORAL_SCALE)?;
    ensure!(*scale == (2.0f32 / 3.0).to_le_bytes(), "unexpected Series X temporal scene scale");
    let (render_width, render_height) = if render_1080p { (1920, 1080) } else { (WIDTH, HEIGHT) };
    *scale = (render_width as f32 / WIDTH as f32).to_le_bytes();

    // Settings lays out its preview panels with a viewport setter of its
    // own that loads the legacy UI size (3840x2160) even when a 1440p UI
    // surface was made: it reads the selected SDR mode instead.
    let viewport = field::<8>(image, UI_VIEWPORT_LOAD)?;
    ensure!(
        *viewport == [0xc5, 0xfb, 0x10, 0x0d, 0x10, 0xf0, 0x13, 0x05],
        "unexpected Settings viewport size load"
    );
    let displacement = (SDR_MODE as i32) - (UI_VIEWPORT_LOAD as i32 + 8);
    viewport[4..].copy_from_slice(&displacement.to_le_bytes());
    Ok((render_width, render_height))
}

/// The settings' output size, as the settings function (+0x22434a0) applies
/// it: `mov eax, [rsi+204h]` (the width), and `mov edx, [rsi+208h]` /
/// `mov edi, [rsi+208h]` (the height, on its two branches). It goes to the
/// title's output size (+0xa9438cc), from which the window, the back buffers
/// (the scene's plane on Series S) and the render size follow.
const OUTPUT_WIDTH_LOAD: u32 = 0x0224_3531;
const STOCK_OUTPUT_WIDTH_LOAD: &str = "38d77a38e466c4271809db47ca422b9d5faf83331526c8a5d0b45c05af2169c0";
const OUTPUT_HEIGHT_LOAD: u32 = 0x0224_353b;
const STOCK_OUTPUT_HEIGHT_LOAD: &str = "55ba1a8346736f2315598cadd243645fe8e11a9f9009d13872a3404d111f980e";
const OUTPUT_HEIGHT_LOAD_2: u32 = 0x0224_3548;
const STOCK_OUTPUT_HEIGHT_LOAD_2: &str = "1cbfb2fdb244eed020db8a91aaba0c4deb4cde01a7b0863de9b1cb3c18f4e939";
/// The back buffers' size (the scene's plane on Series S, +0x75e6fe0), copied
/// from the output size by +0x5eb24f0: `mov eax, [output width]`,
/// `mov edx, [output height]`. It is copied before the settings are first
/// applied (a run with only the loads above: output 2560x1440, back buffers
/// still the Series S default 1920x1080, 2026-11-30), and the back buffers
/// are made again only when the interface plane comes or goes.
const BACK_BUFFER_WIDTH_LOAD: u32 = 0x05eb_24f0;
const STOCK_BACK_BUFFER_WIDTH_LOAD: &str = "2a91cc048b8c53355b9026f2ffe0164e74fe1fa070f0e9f04975d294e17662ed";
const BACK_BUFFER_HEIGHT_LOAD: u32 = 0x05eb_24f6;
const STOCK_BACK_BUFFER_HEIGHT_LOAD: &str = "35b97e6ba5cc1e07d26a518981f565f23544bfccc4c8fa015c852ab3ed81d50b";
/// The scene's size, as the render settings give it (+0x1de4030:
/// `mov ebp, [rsi+114h]`, `mov r12d, [rsi+118h]`; Series S: 1920x1080): the
/// render size and the temporal pass's output follow from it. With only the
/// output and back buffers at 1440p the scene was drawn at 1920x1080 into the
/// top left of the 2560x1440 plane (2026-11-30).
const SCENE_WIDTH_LOAD: u32 = 0x01de_4070;
const STOCK_SCENE_WIDTH_LOAD: &str = "56c837394ed0fe38bacdaa3988e41bbc7b5e8d8beb38d38b538f2f195383047b";
const SCENE_HEIGHT_LOAD: u32 = 0x01de_40a5;
const STOCK_SCENE_HEIGHT_LOAD: &str = "89394e968c3f5abba55496bcf1d78fe7531ff27bbc7339d7585fced5abb86d50";
/// The Series S scanout reservation (`mov eax, 5200000h`, beside the Series X
/// one at [`SCANOUT_RESERVATION`]): two 4K interface planes and two 1080p back
/// buffers. Larger back buffers do not fit (the title's memory hook refuses
/// them, a breakpoint in +0x247ad10, 2026-11-30), and a reservation more than
/// 2 MiB too large is the title's own breakpoint there.
const SERIES_S_SCANOUT_RESERVATION: u32 = 0x0247_ad45;
const STOCK_SERIES_S_SCANOUT_RESERVATION: &str = "a340c3009ebea30910fc5d24339991a39686454bd0a3764238c252b0cdc657f3";

/// The title's memory buckets per console (+0x6186250, 0x50 bytes a console,
/// Series S first; nine sizes from +8), which +0x1e1ced0 copies by the
/// device type. Series S's graphics bucket (the third, write-combined, 1277
/// MB against Series X's 2199 MB) overflows with a 1440p scene: a buffer of
/// the scene's is refused and the title stops at its allocator's breakpoint
/// (+0x4fac40e, 2026-11-30). The Series S row takes the Series X row's sizes,
/// read from the image itself.
const MEMORY_BUCKETS: u32 = 0x0618_6250;
const MEMORY_BUCKETS_ROW: u32 = 0x50;
const STOCK_SERIES_S_BUCKETS: &str = "c6e65038cd7fc42a7a564af05dfef6ede61075dda03e9d2865f204563ec07c92";
/// The transient render-target pool's pages by console (+0x1d488a0:
/// `mov eax, 1290h` for Series S, `mov esi, 2C60h` for Series X, 64 KiB
/// each): Series S's 297 MB do not hold a 1440p frame's targets (363 MB
/// asked, the pool's breakpoint at +0x2473e88, 2026-11-30). Series S takes
/// the Series X count.
const SERIES_S_TRANSIENT_PAGES: u32 = 0x01d4_88ac;
const STOCK_SERIES_S_TRANSIENT_PAGES: &str = "5c0e42b2b8384115308796b9a5ea188317ef4e2b85e5c1d97ed1b49b2d12beca";
const SERIES_X_TRANSIENT_PAGES: u32 = 0x01d4_88b1;
const STOCK_SERIES_X_TRANSIENT_PAGES: &str = "8f36c9bf87669dca017b5548f2efaab7bd12d0cd6e2d63f9bc76cbd922889c5c";

/// Bytes of the scanout reservation for two interface planes of 3840x2160
/// and two back buffers of `width` x `height`: tiled RGBA8 (64 KiB swizzle),
/// each on 64 KiB, the whole on 2 MiB.
fn series_s_scanout_bytes(width: u32, height: u32) -> Result<u32> {
    let one = |width, height| -> Result<u64> {
        let t = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width,
            height,
            depth_or_array: 1,
            mips: 1,
            format: 28,
            samples: 1,
            swizzle: Swizzle::SW_64KB_D_X,
        })
        .map_err(|error| anyhow::anyhow!("scanout layout {width}x{height}: {error:?}"))?;
        Ok(t.size.next_multiple_of(64 * 1024))
    };
    let total = (one(3840, 2160)? * 2 + one(width, height)? * 2).next_multiple_of(2 << 20);
    Ok(u32::try_from(total)?)
}
/// The two functions that pick the upscaler by console (VIctory's
/// `KnownBuild::patches`, from fxceless/victory-fork#798): on a Series S
/// with the FidelityFX capability, type 7 (the FidelityFX path), else 6 (the
/// title's own temporal pass). Checked by their first six bytes.
const UPSCALER_CHOICE: u32 = 0x007e_93f0;
const STOCK_UPSCALER_CHOICE: &str = "59defa2d93d274a16cd8a17ae9a0781c0e283f76e0c3bf806365f103d0a6b6bc";
const UPSCALER_CHOICE_COPY: u32 = 0x0540_0190;
const STOCK_UPSCALER_CHOICE_COPY: &str = "056848759fb757bfa292bfe7b546396cef1a21105581cae15e4394773a6518fc";

/// The 1440p profile on the Series S identity (`VICTORY_NATIVE_1440P=1`):
/// the title presents two planes there, its scene and its interface, and
/// draws the interface at 3840x2160 on a plane of its own (the display mode
/// the console reports stays 4K); our composer blends the interface over the
/// scene (premultiplied, as VIctory's archive branch did). Only the output
/// size is changed, to 2560x1440, and with it the scene's plane: the title's
/// temporal pass draws a Series S scene at its full output size (its scale is
/// 1.0 there, +0x1fb4300, against 2/3 on Series X), so the scene is drawn at
/// 2560x1440. Series X draws its interface on the 4K canvas and projects
/// parts of it wrongly on a 1440p target (`draw::State::native_frontend_viewport`);
/// on its own plane it needs no fix.
///
/// The Series S FidelityFX upscaler is made for its own sizes only (1080p
/// out) and fails at a 1440p output, so with `own_upscaler` (no DLSS path)
/// both upscaler choices return 6, the title's own temporal pass, as on
/// Series X ([`own_upscaler`]); with the DLSS path [`prepare_upscaler`] takes
/// renderer 7 over. Every patched place is checked against the stock bytes
/// first; nothing is written if one differs.
pub(super) fn prepare_series_s(image: &mut PreparedImage) -> Result<()> {
    ensure!(
        image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "the Series S 1440p profile is only known for the retail build {RETAIL_BUILD}"
    );
    ensure!(same(&field::<6>(image, OUTPUT_WIDTH_LOAD)?[..], STOCK_OUTPUT_WIDTH_LOAD), "unexpected output width load");
    ensure!(same(&field::<6>(image, OUTPUT_HEIGHT_LOAD)?[..], STOCK_OUTPUT_HEIGHT_LOAD), "unexpected output height load");
    ensure!(
        same(&field::<6>(image, OUTPUT_HEIGHT_LOAD_2)?[..], STOCK_OUTPUT_HEIGHT_LOAD_2),
        "unexpected output height load (second branch)"
    );
    ensure!(
        same(&field::<6>(image, BACK_BUFFER_WIDTH_LOAD)?[..], STOCK_BACK_BUFFER_WIDTH_LOAD),
        "unexpected back buffer width load"
    );
    ensure!(
        same(&field::<6>(image, BACK_BUFFER_HEIGHT_LOAD)?[..], STOCK_BACK_BUFFER_HEIGHT_LOAD),
        "unexpected back buffer height load"
    );
    ensure!(
        same(&field::<5>(image, SERIES_S_SCANOUT_RESERVATION)?[..], STOCK_SERIES_S_SCANOUT_RESERVATION),
        "unexpected Series S scanout reservation"
    );
    // The stock reservation is this sum for 1080p back buffers.
    ensure!(
        series_s_scanout_bytes(1920, 1080)? == 0x0520_0000,
        "the Series S scanout reservation does not add up to the stock size"
    );
    ensure!(
        same(&field::<0x48>(image, MEMORY_BUCKETS + 8)?[..], STOCK_SERIES_S_BUCKETS),
        "unexpected Series S memory buckets"
    );
    let series_x_buckets = *field::<0x48>(image, MEMORY_BUCKETS + MEMORY_BUCKETS_ROW + 8)?;
    let bucket = |row: &[u8; 0x48], i: usize| u64::from_le_bytes(row[i * 8..i * 8 + 8].try_into().unwrap_or([0; 8]));
    ensure!(
        bucket(&series_x_buckets, 2) > bucket(field::<0x48>(image, MEMORY_BUCKETS + 8)?, 2),
        "the Series X graphics bucket is not the larger one"
    );
    ensure!(same(&field::<6>(image, SCENE_WIDTH_LOAD)?[..], STOCK_SCENE_WIDTH_LOAD), "unexpected scene width load");
    ensure!(same(&field::<7>(image, SCENE_HEIGHT_LOAD)?[..], STOCK_SCENE_HEIGHT_LOAD), "unexpected scene height load");
    ensure!(
        same(&field::<5>(image, SERIES_S_TRANSIENT_PAGES)?[..], STOCK_SERIES_S_TRANSIENT_PAGES),
        "unexpected Series S transient pool size"
    );
    ensure!(
        same(&field::<5>(image, SERIES_X_TRANSIENT_PAGES)?[..], STOCK_SERIES_X_TRANSIENT_PAGES),
        "unexpected Series X transient pool size"
    );
    let reservation = series_s_scanout_bytes(WIDTH, HEIGHT)?;
    field::<5>(image, SERIES_S_SCANOUT_RESERVATION)?[1..].copy_from_slice(&reservation.to_le_bytes());
    *field::<0x48>(image, MEMORY_BUCKETS + 8)? = series_x_buckets;
    // The Series X immediate into the Series S `mov eax, imm32`.
    let series_x_pages: [u8; 4] = field::<5>(image, SERIES_X_TRANSIENT_PAGES)?[1..].try_into()?;
    field::<5>(image, SERIES_S_TRANSIENT_PAGES)?[1..].copy_from_slice(&series_x_pages);
    let [w0, w1, w2, w3] = WIDTH.to_le_bytes();
    let [h0, h1, h2, h3] = HEIGHT.to_le_bytes();
    // `mov eax, 2560; nop`, `mov edx, 1440; nop`, `mov edi, 1440; nop`.
    *field::<6>(image, OUTPUT_WIDTH_LOAD)? = [0xb8, w0, w1, w2, w3, 0x90];
    *field::<6>(image, OUTPUT_HEIGHT_LOAD)? = [0xba, h0, h1, h2, h3, 0x90];
    *field::<6>(image, OUTPUT_HEIGHT_LOAD_2)? = [0xbf, h0, h1, h2, h3, 0x90];
    *field::<6>(image, BACK_BUFFER_WIDTH_LOAD)? = [0xb8, w0, w1, w2, w3, 0x90];
    *field::<6>(image, BACK_BUFFER_HEIGHT_LOAD)? = [0xba, h0, h1, h2, h3, 0x90];
    // `mov ebp, 2560; nop`, `mov r12d, 1440; nop`.
    *field::<6>(image, SCENE_WIDTH_LOAD)? = [0xbd, w0, w1, w2, w3, 0x90];
    *field::<7>(image, SCENE_HEIGHT_LOAD)? = [0x41, 0xbc, h0, h1, h2, h3, 0x90];
    Ok(())
}

/// Both upscaler choices return 6: the title's own temporal pass on Series S
/// too, whose FidelityFX upscaler is made for its own sizes only. Checked
/// against the stock bytes first; nothing is written if one differs.
pub(super) fn own_upscaler(image: &mut PreparedImage) -> Result<()> {
    ensure!(
        image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "the upscaler choice is only known for the retail build {RETAIL_BUILD}"
    );
    ensure!(same(&field::<6>(image, UPSCALER_CHOICE)?[..], STOCK_UPSCALER_CHOICE), "unexpected upscaler choice");
    ensure!(
        same(&field::<6>(image, UPSCALER_CHOICE_COPY)?[..], STOCK_UPSCALER_CHOICE_COPY),
        "unexpected upscaler choice (the per-frame copy)"
    );
    // `mov eax, 6; ret`.
    *field::<6>(image, UPSCALER_CHOICE)? = [0xb8, 6, 0, 0, 0, 0xc3];
    *field::<6>(image, UPSCALER_CHOICE_COPY)? = [0xb8, 6, 0, 0, 0, 0xc3];
    Ok(())
}

/// The title's renderer selection: `mov eax, 6; cmovne eax, ecx` (the
/// title's own temporal pass, or on Series S with the upscaler there the
/// FidelityFX path, 7).
const RENDERER_SELECTION: u32 = 0x007e_9421;
const STOCK_RENDERER_SELECTION: &str = "f0633abf37df17124108b1e37be64645bd4b2412b0524c2f89334f22bd948464";
/// The FidelityFX path's render size: the console check's result (Series S)
/// is noted as the FidelityFX quality mode and picks the scaled branch
/// (`movzx eax, al; mov [r14+0x90], eax; test al, al; jne`), whose scale
/// multiplies the output size.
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

    /// With the retail executable named by `VICTORY_DISPLAY_PROFILE_TEST_IMAGE`
    /// (not part of the repository): the four fields hold what a 1440p
    /// output needs, for both scene sizes; without it, nothing is checked.
    #[test]
    fn patches_the_retail_image_for_1440p() {
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        for (render_1080p, scene) in [(false, (2560, 1440)), (true, (1920, 1080))] {
            let mut image = victory_loader::prepare(&bytes).unwrap();
            assert_eq!(prepare(&mut image, render_1080p).unwrap(), scene);
            let mode = *field::<16>(&mut image, SDR_MODE).unwrap();
            assert_eq!(mode[..4], WIDTH.to_le_bytes());
            assert_eq!(mode[4..8], HEIGHT.to_le_bytes());
            let scale = f32::from_le_bytes(*field::<4>(&mut image, TEMPORAL_SCALE).unwrap());
            assert_eq!((WIDTH as f32 * scale) as u32, scene.0);
            let load = *field::<8>(&mut image, UI_VIEWPORT_LOAD).unwrap();
            let disp = i32::from_le_bytes(load[4..].try_into().unwrap());
            assert_eq!(UI_VIEWPORT_LOAD.wrapping_add(8).wrapping_add_signed(disp), SDR_MODE);
            // Patched once, the image is no longer the stock one: refused.
            assert!(prepare(&mut image, render_1080p).is_err());
        }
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
                    prepare(&mut image, false).unwrap();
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

    /// With the retail executable (as above): the Series S profile's output
    /// loads give 2560x1440, the upscaler choices 6, and either works with
    /// the upscaler path after it.
    #[test]
    fn patches_the_series_s_profile() {
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let mut image = victory_loader::prepare(&bytes).unwrap();
        prepare_series_s(&mut image).unwrap();
        let width = *field::<6>(&mut image, OUTPUT_WIDTH_LOAD).unwrap();
        assert_eq!((width[0], u32::from_le_bytes(width[1..5].try_into().unwrap())), (0xb8, WIDTH));
        let back = *field::<6>(&mut image, BACK_BUFFER_WIDTH_LOAD).unwrap();
        assert_eq!(u32::from_le_bytes(back[1..5].try_into().unwrap()), WIDTH);
        for at in [OUTPUT_HEIGHT_LOAD, OUTPUT_HEIGHT_LOAD_2, BACK_BUFFER_HEIGHT_LOAD] {
            let height = *field::<6>(&mut image, at).unwrap();
            assert_eq!(u32::from_le_bytes(height[1..5].try_into().unwrap()), HEIGHT);
        }
        let mut own = victory_loader::prepare(&bytes).unwrap();
        prepare_series_s(&mut own).unwrap();
        own_upscaler(&mut own).unwrap();
        assert_eq!(*field::<6>(&mut own, UPSCALER_CHOICE).unwrap(), [0xb8, 6, 0, 0, 0, 0xc3]);
        assert!(own_upscaler(&mut own).is_err());
        prepare_upscaler(&mut image, Mode::Quality).unwrap();
        // Patched once, refused.
        assert!(prepare_series_s(&mut image).is_err());
    }
}
