//! Title-profile inputs for the widescreen interface and its mapped callbacks.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use victory_gpu::HudState;
use victory_loader::callhook::{self, Before, Regs};
use victory_loader::{LoadedImage, PreparedImage};
use victory_profile::{Profile, Values};
use windows_sys::Win32::System::Diagnostics::Debug::{ReadProcessMemory, WriteProcessMemory};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const LEGACY_WIDTH: u32 = 3840;
static ACTIVE: OnceLock<Active> = OnceLock::new();

struct Active {
    base: usize,
    layout: (u32, u32),
    locations: Locations,
    last_map_cursor: Mutex<Option<Instant>>,
}

struct Locations {
    frontend: usize,
    user_pause: usize,
    menu_pause: usize,
    pause_phase: usize,
    movie_ready: usize,
    modal_manager: usize,
    local_player: usize,
    hud_manager: usize,
    component_fn: usize,
    quick_select_id: u32,
    pause_menu_id: u32,
    shop_menu_id: u32,
    modal_state: usize,
    entries: usize,
    count: usize,
    entry_stride: usize,
    entry_component: usize,
    component_fn_slot: usize,
    component_state: usize,
    component_flags: usize,
    component_transition: usize,
    movie_mode: usize,
    movie_surface: usize,
    movie_left: usize,
    movie_width: usize,
}

struct Hook {
    site: usize,
    target: usize,
    before: Before,
}

pub struct Plan {
    hooks: Vec<Hook>,
    locations: Locations,
    letterbox: bool,
}

const EXECUTABLE: u32 = 0x2000_0000;

fn in_section(image: &PreparedImage, address: usize, len: usize, executable: bool) -> bool {
    image.info.sections.iter().any(|section| {
        let start = section.rva as usize;
        let size = if executable {
            if section.characteristics & EXECUTABLE == 0 {
                return false;
            }
            if section.virtual_size == 0 {
                section.file_size
            } else {
                section.file_size.min(section.virtual_size)
            }
        } else {
            section.virtual_size.max(section.file_size)
        };
        address
            .checked_sub(start)
            .and_then(|offset| offset.checked_add(len))
            .is_some_and(|end| end <= size as usize)
    })
}

impl Plan {
    pub fn from_profile(profile: &Profile, image: &PreparedImage) -> Result<Self> {
        victory_gpu::validate_wide_hud_profile(profile).map_err(anyhow::Error::msg)?;
        let place = |name| -> Result<usize> {
            let value = profile
                .place(name)
                .with_context(|| format!("the title profile needs {name}"))?;
            Ok(usize::try_from(value)?)
        };
        let saved = |name, len| -> Result<usize> {
            let at = place(name)?;
            ensure!(
                in_section(image, at, len, false),
                "{name} is outside the title image"
            );
            Ok(at)
        };
        let number = |name| -> Result<u32> { Ok(u32::try_from(place(name)?)?) };
        let field = |name| -> Result<usize> {
            let at = place(name)?;
            ensure!(
                at < 4096,
                "{name} is outside the supported interface layout"
            );
            Ok(at)
        };
        let locations = Locations {
            frontend: saved("hud.frontend", 1)?,
            user_pause: saved("hud.user_pause", 1)?,
            menu_pause: saved("hud.menu_pause", 1)?,
            pause_phase: saved("hud.pause_phase", 4)?,
            movie_ready: saved("hud.movie_ready", 1)?,
            modal_manager: saved("hud.modal_manager", 8)?,
            local_player: saved("hud.local_player", 8)?,
            hud_manager: saved("hud.manager", 8)?,
            component_fn: saved("hud.component_function", 1)?,
            quick_select_id: number("hud.quick_select_id")?,
            pause_menu_id: number("hud.pause_menu_id")?,
            shop_menu_id: number("hud.shop_menu_id")?,
            modal_state: field("hud.modal_state")?,
            entries: field("hud.entries")?,
            count: field("hud.count")?,
            entry_stride: field("hud.entry_stride")?,
            entry_component: field("hud.entry_component")?,
            component_fn_slot: field("hud.component_function_slot")?,
            component_state: field("hud.component_state")?,
            component_flags: field("hud.component_flags")?,
            component_transition: field("hud.component_transition")?,
            movie_mode: field("hud.movie_mode")?,
            movie_surface: field("hud.movie_surface")?,
            movie_left: field("hud.movie_left")?,
            movie_width: field("hud.movie_width")?,
        };
        ensure!(
            locations.entry_component >= 4
                && locations.entry_component + 8 <= locations.entry_stride,
            "the title profile described an invalid interface entry"
        );
        ensure!(
            in_section(image, locations.component_fn, 1, true),
            "the component function must be in executable code"
        );

        let sites = [
            ("hud.map_cursor_call", map_cursor_before as Before),
            ("hud.map_snap_call", map_snap_before as Before),
            ("hud.map_ray.destination", map_cursor_ray_before as Before),
            ("hud.map_ray.pin", map_cursor_ray_before as Before),
            ("hud.map_ray.interior", map_cursor_ray_before as Before),
            ("hud.map_ray.region", map_cursor_ray_before as Before),
            (
                "hud.loading_viewport_call",
                loading_viewport_before as Before,
            ),
        ];
        let checked = profile
            .group("wide_hud_hooks")
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        ensure!(
            checked.len() == sites.len(),
            "the HUD hook group needs exactly the supported call sites"
        );
        let runs = victory_loader::patch_groups::plan_prepared(
            profile,
            &[("wide_hud_hooks", &Values::default())],
            image,
        )
        .map_err(|error| anyhow::anyhow!("{error}"))?;
        ensure!(
            runs.is_empty(),
            "the HUD hook group validates stock calls without writing them"
        );

        let mut hooks = Vec::with_capacity(sites.len());
        let letterbox = std::env::var_os("VICTORY_UI_LETTERBOX").is_none_or(|value| value != "0");
        for (name, before) in sites {
            let site = place(name)?;
            ensure!(
                checked
                    .iter()
                    .any(|patch| patch.offset == site as u64 && patch.stock_len == 5)
                    && in_section(image, site, 5, true)
                    && !hooks.iter().any(|hook: &Hook| hook.site == site),
                "{name} must be a unique checked executable call"
            );
            let file = image
                .info
                .rva_to_file_offset(u32::try_from(site)?)
                .context("HUD call is not file-backed")? as usize;
            let bytes = image
                .bytes
                .get(file..file + 5)
                .context("HUD call is outside the image file")?;
            ensure!(bytes[0] == 0xe8, "{name} must be a direct call");
            let disp = i32::from_le_bytes(bytes[1..].try_into()?);
            let target = (site + 5)
                .checked_add_signed(disp as isize)
                .context("invalid HUD call destination")?;
            ensure!(
                in_section(image, target, 1, true),
                "{name} must call code in the title image"
            );
            hooks.push(Hook {
                site,
                target,
                before,
            });
        }
        if !letterbox {
            hooks.pop();
        }
        Ok(Self {
            hooks,
            locations,
            letterbox,
        })
    }

    /// # Safety
    /// The matching image must be mapped and no title thread may run yet.
    pub unsafe fn install(
        self,
        image: &LoadedImage,
        output: (u32, u32),
        layout: (u32, u32),
    ) -> Result<()> {
        ensure!(
            (3841..=7680).contains(&layout.0) && layout.1 == 2160,
            "unsupported ultrawide interface layout"
        );
        let base = image.base();
        for hook in &self.hooks {
            ensure!(
                callhook::mapped_call_targets(base + hook.site, base + hook.target),
                "a mapped HUD call no longer targets its checked destination"
            );
        }
        for hook in self.hooks {
            // SAFETY: this call was validated both before and after mapping.
            unsafe { callhook::redirect_call(base + hook.site, base + hook.target, hook.before) }?;
        }
        ensure!(
            ACTIVE
                .set(Active {
                    base,
                    layout,
                    locations: self.locations,
                    last_map_cursor: Mutex::new(None)
                })
                .is_ok(),
            "a wide interface is already active"
        );
        victory_gpu::set_world_marker_output(output, layout);
        victory_gpu::set_gameplay_hud_probe(title_hud_state);
        if self.letterbox {
            victory_gpu::set_loading_ui_probe(loading_ui_active);
        }
        Ok(())
    }
}

fn read<const N: usize>(base: usize, offset: usize) -> Option<[u8; N]> {
    let at = base.checked_add(offset)?;
    let mut bytes = [0; N];
    // SAFETY: Windows checks the source mapping and copies at most N bytes.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            at as _,
            bytes.as_mut_ptr().cast(),
            N,
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(bytes)
}

fn write_f32(base: usize, offset: usize, value: f32) {
    if let Some(at) = base.checked_add(offset) {
        let bytes = value.to_le_bytes();
        // SAFETY: Windows checks the target mapping and writes at most four bytes.
        unsafe {
            WriteProcessMemory(
                GetCurrentProcess(),
                at as _,
                bytes.as_ptr().cast(),
                bytes.len(),
                std::ptr::null_mut(),
            );
        }
    }
}

fn pointer(base: usize, offset: usize) -> Option<usize> {
    let address = usize::from_le_bytes(read(base, offset)?);
    (address >= 0x1_0000 && (address >> 47) == 0 && address.is_multiple_of(4)).then_some(address)
}

fn active_component(active: &Active, hash: u32, transitions: bool) -> Option<bool> {
    let config = &active.locations;
    let manager = pointer(active.base, config.hud_manager)?;
    let entries = pointer(manager, config.entries)?;
    let count = usize::from(u16::from_le_bytes(read(manager, config.count)?));
    if !(1..=4096).contains(&count) {
        return None;
    }
    let mut lo = 0;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = entries.checked_add(mid * config.entry_stride)?;
        match u32::from_le_bytes(read(entry, 0)?).cmp(&hash) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                let component = pointer(entry, config.entry_component)?;
                let vtable = pointer(component, 0)?;
                if pointer(vtable, config.component_fn_slot)? != active.base + config.component_fn {
                    return Some(false);
                }
                let [state] = read(component, config.component_state)?;
                if transitions {
                    return Some(matches!(state, 2 | 3));
                }
                let flags = u32::from_le_bytes(read(component, config.component_flags)?);
                return Some(
                    state == 2
                        && read(component, config.component_transition)? == [0, 0]
                        && (flags & 2 != 0 || flags & 1 == 0),
                );
            }
        }
    }
    Some(false)
}

fn title_hud_state() -> HudState {
    let Some(active) = ACTIVE.get() else {
        return HudState::OtherMenu;
    };
    let config = &active.locations;
    let base = active.base;
    if read(base, config.local_player) == Some([0; 8]) {
        return HudState::Startup;
    }
    if read(base, config.frontend) != Some([0]) {
        return HudState::OtherMenu;
    }
    if active_component(active, config.pause_menu_id, true) == Some(true)
        || active
            .last_map_cursor
            .lock()
            .is_ok_and(|last| last.is_some_and(|at| at.elapsed() < Duration::from_millis(250)))
    {
        return HudState::Pause;
    }
    if active_component(active, config.shop_menu_id, false) == Some(true) {
        return HudState::OtherMenu;
    }
    if active_component(active, config.quick_select_id, false) == Some(true) {
        return HudState::Gameplay;
    }
    if read(base, config.pause_phase) != Some([0; 4])
        || pointer(base, config.modal_manager)
            .is_some_and(|modal| read(modal, config.modal_state) != Some([0; 4]))
    {
        return HudState::OtherMenu;
    }
    if read(base, config.user_pause) == Some([0]) && read(base, config.menu_pause) == Some([0]) {
        HudState::Gameplay
    } else {
        HudState::Pause
    }
}

fn loading_ui_active() -> bool {
    ACTIVE.get().is_some_and(|active| {
        let phase = read(active.base, active.locations.pause_phase).map(u32::from_le_bytes);
        phase == Some(3)
            || (phase == Some(2)
                && read(active.base, active.locations.movie_ready)
                    .is_some_and(|[ready]| ready != 0))
    })
}

fn map_cursor_gutter(layout_width: u32) -> f32 {
    layout_width.saturating_sub(LEGACY_WIDTH) as f32 * 0.5
}

fn adjust_position(address: usize, delta: f32) {
    if let Some(value) = read(address, 0).map(f32::from_le_bytes) {
        write_f32(address, 0, value + delta);
    }
}

unsafe extern "C" fn map_cursor_before(regs: *mut Regs) {
    if let Some(active) = ACTIVE.get() {
        if let Ok(mut last) = active.last_map_cursor.lock() {
            *last = Some(Instant::now());
        }
        // SAFETY: the loader thunk passes its live saved registers.
        let address = unsafe { (*regs).r8 as usize };
        adjust_position(
            address,
            -map_cursor_gutter(active.layout.0) / active.layout.0 as f32,
        );
    }
}

unsafe extern "C" fn map_cursor_ray_before(regs: *mut Regs) {
    if let Some(active) = ACTIVE.get() {
        // SAFETY: the loader thunk passes its live saved registers.
        adjust_position(
            unsafe { (*regs).rdx as usize },
            map_cursor_gutter(active.layout.0),
        );
    }
}

unsafe extern "C" fn map_snap_before(regs: *mut Regs) {
    if let Some(active) = ACTIVE.get() {
        // SAFETY: the loader thunk passes its live saved registers.
        adjust_position(
            unsafe { (*regs).r8 as usize },
            map_cursor_gutter(active.layout.0),
        );
    }
}

fn loading_viewport_x(layout: (u32, u32), surface: [f32; 2], absolute: bool) -> Option<(f32, f32)> {
    if surface != [layout.0 as f32, layout.1 as f32] {
        return None;
    }
    let units = if absolute { 1.0 } else { layout.0 as f32 };
    Some((
        map_cursor_gutter(layout.0) / units,
        LEGACY_WIDTH as f32 / units,
    ))
}

unsafe extern "C" fn loading_viewport_before(regs: *mut Regs) {
    if let Some(active) = ACTIVE.get() {
        let config = &active.locations;
        // SAFETY: the loader thunk passes its live saved registers.
        let movie = unsafe { (*regs).rcx as usize };
        if let (Some([mode]), Some(surface)) = (
            read(movie, config.movie_mode),
            read::<8>(movie, config.movie_surface),
        ) {
            let surface = [
                f32::from_le_bytes(surface[..4].try_into().unwrap()),
                f32::from_le_bytes(surface[4..].try_into().unwrap()),
            ];
            if let Some((left, width)) = loading_viewport_x(active.layout, surface, mode & 4 != 0) {
                write_f32(movie, config.movie_left, left);
                write_f32(movie, config.movie_width, width);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_widget_and_map_queries_share_the_wide_gutter() {
        assert_eq!(map_cursor_gutter(3840), 0.0);
        assert_eq!(map_cursor_gutter(5160), 660.0);
        assert_eq!(map_cursor_gutter(7680), 1920.0);
    }

    #[test]
    fn viewport_letterboxes_only_the_wide_loading_surface() {
        assert_eq!(
            loading_viewport_x((7680, 2160), [7680.0, 2160.0], false),
            Some((0.25, 0.5))
        );
        assert_eq!(
            loading_viewport_x((5160, 2160), [5160.0, 2160.0], true),
            Some((660.0, 3840.0))
        );
        assert_eq!(
            loading_viewport_x((7680, 2160), [3840.0, 2160.0], true),
            None
        );
    }
}
