//! Native output sizes, for a title profile's `native_output` group
//! (`docs/title-profile-format.md`): the display mode (`output_width` x
//! `output_height`), the scanout reservation for it (`scanout_bytes`), and
//! the scene's scale of the output (`scene_scale`). The numbers here are the
//! console's: what a 1440p-tall output is, and how its tiled scanout
//! surfaces lay out.
//!
//! The native-output idea and its sizes come from DexNom's fork
//! (DexNom/VIctory, GPL-3.0-or-later).

use anyhow::Result;
use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

pub(super) const WIDTH: u32 = 2560;
pub(super) const HEIGHT: u32 = 1440;
pub(super) const ULTRAWIDE_WIDTH: u32 = 3440;
// The unscaled 3440x1440 scene exceeded the stock budget (upstream PR #422).
const WIDE_SCENE_SCALE: f32 = 0.7;
const LEGACY_UI: (u32, u32) = (3840, 2160);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Output {
    Standard,
    Native1200,
    Ultrawide,
    Superwide1080,
    Superwide1440,
    Scaled1080,
}

impl Output {
    pub(super) fn ultrawide(value: Option<&str>) -> Option<Self> {
        match value {
            Some("1" | "3440x1440") => Some(Self::Ultrawide),
            Some("3840x1080") => Some(Self::Superwide1080),
            Some("5120x1440") => Some(Self::Superwide1440),
            _ => None,
        }
    }

    fn named(value: &str) -> Option<Self> {
        let (width, height) = value.trim().split_once('x')?;
        let size = (width.trim().parse().ok()?, height.trim().parse().ok()?);
        (Self::Native1200.size() == size).then_some(Self::Native1200)
    }

    pub(super) fn size(self) -> (u32, u32) {
        match self {
            Self::Standard | Self::Scaled1080 => (WIDTH, HEIGHT),
            Self::Native1200 => (1920, 1200),
            Self::Ultrawide => (ULTRAWIDE_WIDTH, HEIGHT),
            Self::Superwide1080 => (3840, 1080),
            Self::Superwide1440 => (5120, 1440),
        }
    }

    pub(super) fn is_wide(self) -> bool {
        matches!(
            self,
            Self::Ultrawide | Self::Superwide1080 | Self::Superwide1440
        )
    }

    #[cfg(windows)]
    pub(super) fn is_superwide(self) -> bool {
        matches!(self, Self::Superwide1080 | Self::Superwide1440)
    }

    pub(super) fn scene(self) -> (u32, u32, f32) {
        let (width, height) = self.size();
        match self {
            Self::Scaled1080 => (1920, 1080, 0.75),
            Self::Ultrawide => (
                (width as f32 * WIDE_SCENE_SCALE).round() as u32,
                (height as f32 * WIDE_SCENE_SCALE).round() as u32,
                WIDE_SCENE_SCALE,
            ),
            _ => (width, height, 1.0),
        }
    }

    pub(super) fn hud_layout(self, enabled: bool) -> Option<(u32, u32)> {
        let (width, height) = self.size();
        let layout_width = (width * LEGACY_UI.1 + height / 2) / height;
        (enabled && self.is_wide()).then_some((layout_width, LEGACY_UI.1))
    }
}

fn surface_bytes((width, height): (u32, u32)) -> Result<u64> {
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
    Ok(texture.size.next_multiple_of(64 * 1024))
}

pub(super) fn scanout_bytes(output: (u32, u32), ui: Option<(u32, u32)>) -> Result<u32> {
    let layout = ui.map(surface_bytes).transpose()?.unwrap_or(0);
    Ok(u32::try_from(
        ((surface_bytes(output)? + layout) * 2).next_multiple_of(2 << 20),
    )?)
}

pub(super) fn wide_shadow_scene((width, height): (u32, u32)) -> Result<bool> {
    if width <= 4096 {
        return Ok(false);
    }
    anyhow::ensure!(
        width <= 8192 && (1..=2048).contains(&height),
        "the {width}x{height} scene exceeds the wide directional-shadow tiles (8192x2048)"
    );
    Ok(true)
}

#[cfg(windows)]
pub(super) fn requested_output() -> Option<Output> {
    let wide = std::env::var("VICTORY_NATIVE_ULTRAWIDE").ok();
    Output::ultrawide(wide.as_deref())
        .or_else(|| {
            std::env::var("VICTORY_NATIVE_OUTPUT")
                .ok()
                .and_then(|value| Output::named(&value))
        })
        .or_else(|| enabled("VICTORY_RENDER_1080P").then_some(Output::Scaled1080))
        .or_else(|| enabled("VICTORY_NATIVE_1440P").then_some(Output::Standard))
}

#[cfg(windows)]
pub(super) fn hud_requested() -> bool {
    enabled("VICTORY_ULTRAWIDE_HUD")
}

#[cfg(windows)]
fn enabled(key: &str) -> bool {
    std::env::var_os(key).is_some_and(|value| value == "1")
}

#[cfg(windows)]
pub(super) fn requested_upscaler(
    asked: &victory_hle::streamline::Asked,
) -> (
    victory_hle::streamline::Available,
    Option<victory_hle::streamline::Mode>,
) {
    let available = victory_hle::streamline::init(asked);
    let acts = available.dlss
        || available.framegen
        || available.fsr_upscale
        || enabled("VICTORY_FSR_PATH");
    (available, acts.then_some(asked.mode))
}

#[cfg(windows)]
pub(super) fn upscaler_values(mode: victory_hle::streamline::Mode) -> victory_profile::Values {
    victory_profile::Values::default()
        .u8("upscaler_mode", mode.ffx_mode())
        .f32("upscaler_scale", mode.scale())
}

#[cfg(windows)]
pub(super) fn scale_values(scale: f32) -> victory_profile::Values {
    victory_profile::Values::default().f32("scene_scale", scale)
}

#[cfg(windows)]
pub(super) fn apply_stock_upscaler(
    mode: victory_hle::streamline::Mode,
    profile: Option<&victory_profile::Profile>,
    image: &mut victory_loader::PreparedImage,
) -> Result<()> {
    use anyhow::Context;

    let profile = profile.context("the upscaler needs a matching title profile")?;
    victory_loader::patch_groups::apply_prepared(
        profile,
        &[
            ("upscaler_path", &upscaler_values(mode)),
            ("scene_scale", &scale_values(mode.scale())),
        ],
        image,
    )?;
    Ok(())
}

#[cfg(windows)]
fn scene_needs_wide_pool((width, height): (u32, u32)) -> bool {
    u64::from(width) * u64::from(height) > u64::from(WIDTH) * u64::from(HEIGHT)
}

#[cfg(windows)]
pub(super) struct PlannedOutput {
    runs: Vec<(u64, Vec<u8>)>,
    array: Option<(u32, u32)>,
    pub scene: (u32, u32),
    pub wide_shadow: bool,
    pub hud: Option<((u32, u32), victory_hle::ultrawide::Plan)>,
    pub upscaler: Option<victory_hle::streamline::Mode>,
}

#[cfg(windows)]
impl PlannedOutput {
    pub(super) fn apply(&self, image: &mut victory_loader::PreparedImage) -> Result<()> {
        if let Some((rva, bytes)) = self.array {
            image.reserve_scene_array(rva, bytes)?;
        }
        victory_loader::patch_groups::write_prepared(&self.runs, image);
        Ok(())
    }
}

#[cfg(windows)]
pub(super) fn plan_output(
    preset: Output,
    hud: bool,
    route: Option<victory_hle::streamline::Mode>,
    profile: &victory_profile::Profile,
    image: &victory_loader::PreparedImage,
    execute: bool,
) -> Result<PlannedOutput> {
    use anyhow::Context;
    use victory_profile::Values;

    let hud = preset.hud_layout(hud);
    let (width, height) = preset.size();
    let (scene, scale) = if let Some(upscaler) = route {
        let [w, h] = upscaler.render_size([width, height]);
        ((w, h), upscaler.scale())
    } else {
        let (w, h, scale) = preset.scene();
        ((w, h), scale)
    };
    let wide_shadow = wide_shadow_scene(scene)?;
    if wide_shadow {
        anyhow::ensure!(
            profile.wide_shadow_tiles_ready(),
            "the {}x{} scene needs directional-shadow tiles with checked writers and readers from the title profile",
            scene.0,
            scene.1
        );
    }

    let output = Values::default()
        .u32("output_width", width)
        .u32("output_height", height)
        .u32("scanout_bytes", scanout_bytes(preset.size(), hud)?);
    let scale = scale_values(scale);
    let mut groups = vec![("native_output", &output), ("scene_scale", &scale)];
    if hud.is_none() && profile.has_group("native_viewport") {
        groups.push(("native_viewport", &output));
    }

    let upscaler = route.map(upscaler_values);
    if let Some(up) = &upscaler {
        groups.push(("upscaler_path", up));
    }

    let memory = Values::default();
    let array = if scene_needs_wide_pool(scene) {
        let place = |name| {
            profile
                .place(name)
                .with_context(|| format!("the title profile needs {name}"))
        };
        let rva = u32::try_from(place("wide_scene_array_rva")?)?;
        let bytes = u32::try_from(place("wide_scene_array_bytes")?)?;
        let minimum = place(if preset == Output::Superwide1440 {
            "wide_target_commit_bytes"
        } else {
            "wide_scene_commit_bytes"
        })?;
        anyhow::ensure!(
            minimum != 0,
            "the wide display commit budget must be positive"
        );
        if execute && let Some(available) = available_commit() {
            anyhow::ensure!(
                minimum <= available,
                "the {width}-pixel output needs {} MiB of available Windows commit; {} MiB is available",
                minimum.div_ceil(1 << 20),
                available >> 20
            );
        }
        groups.push(("wide_scene_pool", &memory));
        if preset == Output::Superwide1440 {
            groups.push(("wide_target_heap", &memory));
        }
        Some((rva, bytes))
    } else {
        None
    };

    let hud_values = hud.map(|(width, height)| {
        Values::default()
            .u32("output_width", preset.size().0)
            .u32("output_height", preset.size().1)
            .u32("ui_width", width)
            .u32("ui_height", height)
    });
    if let Some(values) = &hud_values {
        groups.push(("wide_hud", values));
    }
    let runs = victory_loader::patch_groups::plan_prepared(profile, &groups, image)?;
    let hud = hud
        .map(|layout| {
            victory_hle::ultrawide::Plan::from_profile(profile, image).map(|plan| (layout, plan))
        })
        .transpose()?;
    Ok(PlannedOutput {
        runs,
        array,
        scene,
        wide_shadow,
        hud,
        upscaler: route,
    })
}

#[cfg(windows)]
pub(super) fn plan_with_fallback(
    preset: Output,
    hud: bool,
    route: Option<victory_hle::streamline::Mode>,
    profile: &victory_profile::Profile,
    image: &victory_loader::PreparedImage,
    execute: bool,
) -> Result<PlannedOutput> {
    if let Some(mode) = route {
        let routed = if preset == Output::Scaled1080 {
            Output::Standard
        } else {
            preset
        };
        match plan_output(routed, hud, Some(mode), profile, image, execute) {
            Ok(plan) => return Ok(plan),
            Err(error) => {
                println!("upscaling      the FidelityFX path was not patched in: {error:#}")
            }
        }
    }
    plan_output(preset, hud, None, profile, image, execute)
}

#[cfg(windows)]
fn available_commit() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: Windows fills the initialized, correctly sized structure.
    let found = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    found.then_some(status.ullAvailPageFile)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_and_scale_follow_the_width() {
        assert_eq!(Output::Standard.scene(), (2560, 1440, 1.0));
        assert_eq!(Output::Native1200.scene(), (1920, 1200, 1.0));
        assert_eq!(Output::Scaled1080.scene(), (1920, 1080, 0.75));
        assert_eq!(Output::Ultrawide.scene(), (2408, 1008, WIDE_SCENE_SCALE));
        assert_eq!(Output::Superwide1080.scene(), (3840, 1080, 1.0));
        assert_eq!(Output::Superwide1440.scene(), (5120, 1440, 1.0));
    }

    #[test]
    fn a_wide_scene_without_an_upscaler_stays_inside_the_profile_budget() {
        let (w, h, scale) = Output::Ultrawide.scene();
        assert!(w <= WIDTH && h <= HEIGHT, "{w}x{h}");
        assert_eq!(ULTRAWIDE_WIDTH as f32 * scale, w as f32);
        assert_eq!(HEIGHT as f32 * scale, h as f32);
    }

    #[test]
    fn only_known_outputs_are_named() {
        assert_eq!(Output::named("1920x1200"), Some(Output::Native1200));
        assert_eq!(Output::named(" 1920 x 1200 "), Some(Output::Native1200));
        assert_eq!(Output::named("3840x2400"), None);
        assert_eq!(Output::named("junk"), None);
    }

    #[test]
    fn scanouts_are_whole_2_mib() {
        for preset in [
            Output::Standard,
            Output::Native1200,
            Output::Ultrawide,
            Output::Superwide1080,
            Output::Superwide1440,
        ] {
            let (width, height) = preset.size();
            let bytes = scanout_bytes(preset.size(), None).unwrap();
            assert_eq!(bytes % (2 << 20), 0);
            assert!(u64::from(bytes) >= 2 * u64::from(width) * u64::from(height) * 4);
        }
    }

    #[test]
    fn wide_hud_is_opt_in_and_reserves_both_surface_pairs() {
        let wide = Output::Superwide1440;
        assert_eq!(wide.hud_layout(false), None);
        assert_eq!(Output::Standard.hud_layout(true), None);
        assert_eq!(Output::Ultrawide.hud_layout(true), Some((5160, 2160)));
        assert_eq!(wide.hud_layout(true), Some((7680, 2160)));
        let bytes = scanout_bytes(wide.size(), wide.hud_layout(true)).unwrap();
        let surfaces =
            2 * (surface_bytes(wide.size()).unwrap() + surface_bytes((7680, 2160)).unwrap());
        assert_eq!(u64::from(bytes), surfaces.next_multiple_of(2 << 20));
    }

    #[test]
    fn selects_shadow_tiles_for_the_rendered_scene() {
        assert_eq!(Output::ultrawide(Some("1")), Some(Output::Ultrawide));
        assert_eq!(
            Output::ultrawide(Some("3840x1080")),
            Some(Output::Superwide1080)
        );
        assert!(!wide_shadow_scene(Output::Superwide1080.size()).unwrap());
        assert!(wide_shadow_scene(Output::Superwide1440.size()).unwrap());
        assert!(!wide_shadow_scene((4096, 1440)).unwrap());
        assert!(wide_shadow_scene((8192, 2048)).unwrap());
        assert!(wide_shadow_scene((8193, 1440)).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn fidelityfx_on_stock_output_survives_a_refused_native_plan() {
        use victory_hle::streamline::Mode;

        let exe = std::fs::read(std::env::current_exe().unwrap()).unwrap();
        let mut image = victory_loader::prepare(&exe).unwrap();
        let section = &image.info.sections[0];
        let file = section.file_offset as usize;
        let rva = section.rva;
        let text = format!(
            "format = 1\n[image]\nblake3 = \"{}\"\n\
             [[patch]]\ngroup = \"upscaler_path\"\noffset = {rva}\n\
             stock = \"{:02x}\"\nreplace = \"{{upscaler_mode:u8}}\"\n\
             [[patch]]\ngroup = \"scene_scale\"\noffset = {}\n\
             stock = \"{}\"\nreplace = \"{{scene_scale:f32}}\"\n",
            image.original_hash.to_hex(),
            image.bytes[file],
            rva + 1,
            victory_profile::hex_of(&image.bytes[file + 1..file + 5])
        );
        let profile = victory_profile::Profile::parse(
            &text, std::path::Path::new("."), image.original_hash.as_bytes(),
        ).unwrap();
        let mode = Mode::Balanced;
        assert!(plan_with_fallback(Output::Standard, false, Some(mode), &profile, &image, false).is_err());
        apply_stock_upscaler(mode, Some(&profile), &mut image).unwrap();
        assert_eq!(image.bytes[file], mode.ffx_mode());
        assert_eq!(&image.bytes[file + 1..file + 5], &mode.scale().to_le_bytes());
    }

    #[cfg(windows)]
    #[test]
    fn wide_budgets_are_applied_only_when_the_effective_scene_exceeds_stock() {
        use std::{fmt::Write, path::Path};
        use victory_hle::streamline::Mode;

        let exe = std::fs::read(std::env::current_exe().unwrap()).unwrap();
        let image = victory_loader::prepare(&exe).unwrap();
        let section = &image.info.sections[0];
        let file = section.file_offset as usize;
        let rva = section.rva;
        let mut profile = format!("format = 1\n[image]\nblake3 = \"{}\"\n", image.original_hash.to_hex());
        for (i, group) in ["native_output", "scene_scale", "upscaler_path", "wide_scene_pool", "wide_target_heap"].iter().enumerate() {
            writeln!(
                profile,
                "[[patch]]\ngroup = \"{group}\"\noffset = {}\nstock = \"{:02x}\"\nreplace = \"{:02x}\"",
                rva + i as u32, image.bytes[file + i], !image.bytes[file + i],
            ).unwrap();
        }
        let stock_budget = victory_profile::Profile::parse(&profile, Path::new("."), image.original_hash.as_bytes()).unwrap();
        for (name, value) in [
            ("wide_scene_array_rva", image.info.size_of_image),
            ("wide_scene_array_bytes", 4096),
            ("wide_scene_commit_bytes", 1),
            ("wide_target_commit_bytes", 2),
        ] {
            writeln!(profile, "[[place]]\nname = \"{name}\"\nvalue = {value}").unwrap();
        }
        for (i, role) in ["writer", "scalar_reader", "vector_reader"].into_iter().enumerate() {
            writeln!(
                profile,
                "[[shader]]\nrole = \"wide_shadow_tiles.{role}\"\ndigest = \"{i:032x}\"\n\
                 [[code_patch]]\nrole = \"wide_shadow_tiles\"\ndigest = \"{i:032x}\"\n\
                 offset = 0\nexpect = \"00\"\nreplace = \"01\"",
            ).unwrap();
        }
        let wide_budget = victory_profile::Profile::parse(&profile, Path::new("."), image.original_hash.as_bytes()).unwrap();

        for (output, mode, pool, heap) in [
            (Output::Standard, None, false, false),
            (Output::Ultrawide, None, false, false),
            (Output::Ultrawide, Some(Mode::Dlaa), true, false),
            (Output::Superwide1080, None, true, false),
            (Output::Superwide1440, Some(Mode::Quality), false, false),
            (Output::Superwide1440, None, true, true),
        ] {
            let profile = if pool { &wide_budget } else { &stock_budget };
            let plan = plan_output(output, false, mode, profile, &image, false).unwrap();
            let writes = |i: u32| plan.runs.iter().any(|(at, _)| *at == u64::from(rva + i));
            assert_eq!(plan.array, pool.then_some((image.info.size_of_image, 4096)), "{output:?}, {mode:?}");
            assert_eq!(writes(3), pool, "{output:?}, {mode:?}");
            assert_eq!(writes(4), heap, "{output:?}, {mode:?}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn refusing_upscaling_rechecks_the_effective_scene_for_shadow_patches() {
        use std::path::Path;
        use victory_hle::streamline::Mode;

        let bytes = std::fs::read(std::env::current_exe().unwrap()).unwrap();
        let image = victory_loader::prepare(&bytes).unwrap();
        let base_rva = image.info.sections[0].rva;
        let base_file = image.info.sections[0].file_offset as usize;
        let mut profile = format!(
            "format = 1\n[image]\nblake3 = \"{}\"\n",
            image.original_hash.to_hex()
        );
        for (i, group) in [
            "native_output",
            "scene_scale",
            "wide_scene_pool",
            "wide_target_heap",
        ]
        .iter()
        .enumerate()
        {
            profile.push_str(&format!(
                "[[patch]]\ngroup = \"{group}\"\noffset = {}\nstock = \"{:02x}\"\nreplace = \"..\"\n",
                base_rva + i as u32,
                image.bytes[base_file + i],
            ));
        }
        for (name, value) in [
            ("wide_scene_array_rva", image.info.size_of_image),
            ("wide_scene_array_bytes", 4096),
            ("wide_target_commit_bytes", 1),
        ] {
            profile.push_str(&format!("[[place]]\nname = \"{name}\"\nvalue = {value}\n"));
        }
        let profile = victory_profile::Profile::parse(
            &profile,
            Path::new("."),
            image.original_hash.as_bytes(),
        )
        .unwrap();
        let rejected = plan_with_fallback(
            Output::Superwide1440,
            false,
            Some(Mode::Balanced),
            &profile,
            &image,
            false,
        );
        assert!(
            rejected
                .err()
                .unwrap()
                .to_string()
                .contains("5120x1440 scene needs directional-shadow tiles")
        );
    }
}
