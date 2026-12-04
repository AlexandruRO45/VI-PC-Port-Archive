//! The launcher's window, drawn by us (GDI+ for artwork, translucent dusk-plum
//! layers, and vector shapes; GDI for ClearType text). Styled after GTA VI's
//! native Settings & Pause UI over the Vice City waterfront illustration, with
//! the GTA VI-styled ReVIctory emblem centered on Home and a persistent bottom
//! launch dock with Play on the right.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::Result;
use windows_sys::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Dwm::DwmSetWindowAttribute;
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::Graphics::GdiPlus::*;
use windows_sys::Win32::System::Com::{COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoInitializeEx};
use windows_sys::Win32::System::Console::{FreeConsole, GetConsoleProcessList};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Controls::EM_SETCUEBANNER;
use windows_sys::Win32::UI::Controls::Dialogs::{
    GetOpenFileNameW, OFN_FILEMUSTEXIST, OFN_HIDEREADONLY, OFN_NOCHANGEDIR, OPENFILENAMEW,
};
use windows_sys::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_SYSTEM_AWARE, GetDpiForSystem, SetProcessDpiAwarenessContext,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    EnableWindow, ReleaseCapture, SetFocus, TME_LEAVE, TRACKMOUSEEVENT, TrackMouseEvent, VK_ESCAPE, VK_RETURN,
};
use windows_sys::Win32::UI::Shell::{SHCreateMemStream, ShellExecuteW};
use windows_sys::Win32::UI::WindowsAndMessaging::*;

use super::choices::{
    CAPS, Choices, INPLACE_MODES, OUTPUT_RESOLUTIONS, PROFILES, THREAD_PROFILES, extra, logical_cpus,
    thread_counts, threads_for,
};
use super::pagefile::{self, PagefileHealth, PagefileInfo};
use super::profile_dialog;
use super::{
    BUSY, CANCELLED_CODE, CacheHealth, Job, Progress, TITLE, cancel, detected_gpus, fmt_num, home, keep, kept,
    load_save_profiles, probe_cache, selected_gpu, start, wide,
};
use victory_hle::profiles::{self, ProfileInfo};
use victory_shader::emit::host::{AdapterInfo, GpuVendor};

/// A job is over: its exit code, and what it was.
pub(super) const DONE: u32 = WM_APP + 1;
const MOUSE_LEAVE: u32 = 0x2a3;
const EXE: i32 = 100;
const EXTRA: i32 = 101;

const WIDTH: i32 = 1152;
const HEIGHT: i32 = 648;
const TOP_H: i32 = 52;
const BOTTOM_Y: i32 = 560;
const BOTTOM_H: i32 = HEIGHT - BOTTOM_Y;

// Embedded Vice City waterfront background and GTA VI-styled ReVIctory emblem.
const BACKGROUND_BYTES: &[u8] = include_bytes!("../../assets/background.jpg");
const LOGO_BYTES: &[u8] = include_bytes!("../../assets/logo.png");

// GTA VI dusk violet-plum palette (matched to the in-game F1 overlay & GTA VI menus).
// 0xRRGGBB for GDI text; 0xAARRGGBB for GDI+ alpha-blended fills & gradients.
const NIGHT_RGB: u32 = 0x161022;
const FIELD_RGB: u32 = 0x231736;
const INK: u32 = 0xf6f2fa;
const SUBTEXT: u32 = 0xd0c4de;
const DIM: u32 = 0xb0a2c2;
const FAINT: u32 = 0x8b7ca1;
const INK_DARK: u32 = 0x181020;

const ROSE: u32 = 0xf68ab2;
const ROSE_TOGGLE: u32 = 0xf898b6;
const ROSE_BRIGHT: u32 = 0xff72a8;
const ROSE_HOT: u32 = 0xff8bbd;
const ORANGE: u32 = 0xff9e5c;
const ORANGE_HOT: u32 = 0xffb77d;
const TEAL: u32 = 0x44daca;
const AMBER: u32 = 0xffc660;
const CLOSE_HOT: u32 = 0xd9385e;
const AMD_RED: u32 = 0xff5263;
const NVIDIA_GREEN: u32 = 0x76d62e;
const INTEL_BLUE: u32 = 0x5ab0ff;

const TOP_BAR_ARGB: u32 = 0xd8171124;
const BOTTOM_BAR_ARGB: u32 = 0xe8140d20;
const SHELL_TOP_ARGB: u32 = 0xe02c1840;
const SHELL_BOT_ARGB: u32 = 0xde642c60;
const HAIRLINE_ARGB: u32 = 0x2cffffff;
const HAIRLINE_SOFT_ARGB: u32 = 0x1effffff;
const BORDER_CRISP_ARGB: u32 = 0x44ffffff;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tab {
    Home,
    Graphics,
    Performance,
    Tools,
}

impl Tab {
    const ALL: [Tab; 4] = [Tab::Home, Tab::Graphics, Tab::Performance, Tab::Tools];

    fn prev(self) -> Tab {
        let i = Self::ALL.iter().position(|&t| t == self).unwrap_or(0);
        Self::ALL[(i + Self::ALL.len() - 1) % Self::ALL.len()]
    }

    fn next(self) -> Tab {
        let i = Self::ALL.iter().position(|&t| t == self).unwrap_or(0);
        Self::ALL[(i + 1) % Self::ALL.len()]
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Scope {
    Global,
    Tab(Tab),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum What {
    // Top bar & window controls
    TabHome,
    TabGraphics,
    TabPerformance,
    TabTools,
    GpuSelect,
    Minimize,
    Close,
    // Home screen
    HomeSummary,
    HomePagefile,
    // Graphics tab
    Fsr,
    FsrVersion,
    Framegen,
    FramegenVersion,
    Resolution,
    Ultrawide,
    Cap,
    Console,
    Borderless,
    RayTracing,
    PcQuality,
    // Performance tab
    Fast,
    Stream,
    Soft,
    Log,
    GpuOpt,
    Inplace,
    Threads,
    Safe,
    Defaults,
    // Game & Tools tab
    Browse,
    SaveProfile,
    ProfileNew,
    ProfileDuplicate,
    ProfileRename,
    ProfileDelete,
    ProfileFolder,
    Prepare,
    SkipIntro,
    Shaders,
    Warm,
    WarmAll,
    ToolsLogs,
    ToolsPagefile,
    // Bottom launch dock
    StatusArea,
    Play,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Tab,
    GpuPill,
    WinBtn,
    HomePill,
    /// A GTA VI flat row with `< Value >` stepping.
    Step,
    /// A GTA VI flat row with a rose-pink pill switch.
    Switch,
    Button,
    BottomLink,
}

struct Widget {
    what: What,
    scope: Scope,
    kind: Kind,
    label: &'static str,
    help: &'static str,
    at: [i32; 4],
}

const fn gfx_row(what: What, kind: Kind, label: &'static str, y: i32, help: &'static str) -> Widget {
    Widget { what, scope: Scope::Tab(Tab::Graphics), kind, label, help, at: [42, y, 640, 36] }
}

const fn perf_row(what: What, kind: Kind, label: &'static str, y: i32, help: &'static str) -> Widget {
    Widget { what, scope: Scope::Tab(Tab::Performance), kind, label, help, at: [42, y, 640, 34] }
}

const fn tools_row(what: What, kind: Kind, label: &'static str, y: i32, help: &'static str) -> Widget {
    Widget { what, scope: Scope::Tab(Tab::Tools), kind, label, help, at: [42, y, 640, 36] }
}

const fn button(what: What, scope: Scope, label: &'static str, at: [i32; 4], help: &'static str) -> Widget {
    Widget { what, scope, kind: Kind::Button, label, help, at }
}

const WIDGETS: [Widget; 45] = [
    // --- Global top bar ---
    Widget { what: What::TabHome, scope: Scope::Global, kind: Kind::Tab, label: "HOME", help: "Launcher home screen.", at: [331, 12, 96, 28] },
    Widget { what: What::TabGraphics, scope: Scope::Global, kind: Kind::Tab, label: "GRAPHICS", help: "Upscaling, frame generation, output resolution, ultrawide, and display options.", at: [429, 12, 116, 28] },
    Widget { what: What::TabPerformance, scope: Scope::Global, kind: Kind::Tab, label: "PERFORMANCE", help: "Renderer optimizations, presets, and launch overrides.", at: [547, 12, 136, 28] },
    Widget { what: What::TabTools, scope: Scope::Global, kind: Kind::Tab, label: "GAME & TOOLS", help: "Game executable location, shader translation, and pipeline warming.", at: [685, 12, 136, 28] },
    Widget { what: What::GpuSelect, scope: Scope::Global, kind: Kind::GpuPill, label: "GPU", help: "Detected GPU (NVIDIA mode is set automatically; click to switch on multi-GPU PCs). NVIDIA support is work in progress and may have bugs.", at: [838, 13, 218, 26] },
    Widget { what: What::Minimize, scope: Scope::Global, kind: Kind::WinBtn, label: "\u{2014}", help: "Minimize launcher.", at: [1068, 12, 34, 28] },
    Widget { what: What::Close, scope: Scope::Global, kind: Kind::WinBtn, label: "\u{2715}", help: "Save settings and close launcher.", at: [1106, 12, 34, 28] },
    // --- Home tab ---
    Widget { what: What::HomeSummary, scope: Scope::Tab(Tab::Home), kind: Kind::HomePill, label: "Profile", help: "Click to configure Graphics and Performance settings.", at: [266, 456, 620, 40] },
    Widget { what: What::HomePagefile, scope: Scope::Tab(Tab::Home), kind: Kind::HomePill, label: "Pagefile warning", help: "Windows pagefile is below 32 GB — click for guided or automatic setup.", at: [266, 504, 620, 34] },
    // --- Graphics tab ---
    gfx_row(What::Fsr, Kind::Step, "Upscaler", 84, "PC upscaler in place of the game's own (NVIDIA DLSS or AMD FSR). Lower profiles free up the graphics card, not the processor."),
    gfx_row(What::FsrVersion, Kind::Step, "Upscaler engine", 122, "NVIDIA DLSS (RTX GPUs via Streamline), AMD FSR 4 where supported, or AMD FSR 3.1. FSR versions can also switch in game (F1)."),
    gfx_row(What::Framegen, Kind::Switch, "Frame generation", 160, "Generated frames between the game's real frames (NVIDIA DLSS FG + Reflex, or AMD FSR FG). Needs a PC upscaler. Can be switched in game (F1)."),
    gfx_row(What::FramegenVersion, Kind::Step, "Generated by", 198, "NVIDIA DLSS Frame Generation (2x on RTX 40+, 3x/4x Multi Frame Gen on RTX 50+ with Reflex), or AMD FSR 4 / FSR 3.1."),
    gfx_row(What::Resolution, Kind::Step, "Output resolution", 272, "Game presentation resolution (default 4K, native monitor, 16:9, 16:10, 21:9, or 32:9). Lower resolutions reduce GPU load; non-16:9 modes automatically enable the Hor+ ultrawide patch."),
    gfx_row(What::Ultrawide, Kind::Switch, "Ultrawide aspect patch", 310, "Removes the console 16:9 aspect-ratio snap so the camera renders true Hor+ perspective for 16:10, 21:9, and 32:9 displays without stretching."),
    gfx_row(What::Cap, Kind::Step, "Frame cap", 348, "The game's frame rate. Can be changed in game (F1), and is kept."),
    gfx_row(What::Console, Kind::Step, "Console", 386, "The console the game believes it runs on: it picks its resolution and memory by it."),
    gfx_row(What::Borderless, Kind::Switch, "Borderless full screen", 424, "The picture over the whole screen, without a window frame."),
    gfx_row(What::RayTracing, Kind::Switch, "Ray-traced lighting", 462, "The game's own ray-traced indirect light: better lit interiors, about a third slower."),
    gfx_row(What::PcQuality, Kind::Switch, "PC High quality preset", 500, "Applies tuned PC High quality levels (shadows, volumetrics, raymarch, water, decals, compute scratch), small-object cull 1.35, and LOD scale 0.85 for higher native FPS."),
    // --- Performance tab ---
    perf_row(What::Fast, Kind::Switch, "Fast renderer", 84, "The renderer settings measured to save time. Recommended."),
    perf_row(What::Stream, Kind::Switch, "Larger streaming limits", 119, "The game's streaming limits raised from the console's. Recommended."),
    perf_row(What::Soft, Kind::Switch, "Software page table", 154, "Streams through a page table of ours: no freezes while driving. Recommended."),
    perf_row(What::Log, Kind::Switch, "Write a log", 189, "A log of each run in the logs folder."),
    perf_row(What::GpuOpt, Kind::Switch, "Extra GPU optimizations", 224, "Enables full GPU optimizations: port 5 CBVs, ReBAR mapped windows, v14 safe fast-math + native FP16, auto indirect clamp, surgical recomp (mode 2), no-RT GI preset when RT is off, and aggressive barrier joining."),
    perf_row(What::Inplace, Kind::Step, "In-place memory", 259, "Exposes title RAM directly to the GPU (ID3D12Device13) instead of shadow-copying it. Pins up to 4 GiB of RAM up front; no shader rebuild needed."),
    perf_row(What::Threads, Kind::Step, "Worker threads", 294, "Command-list translator (thin) and host-copy refresh (wide) threads. Auto scales to your CPU core count."),
    button(What::Safe, Scope::Tab(Tab::Performance), "SAFE SETTINGS", [42, 370, 312, 36], "Turns the newer, faster ways off: the first thing to try when something is wrong."),
    button(What::Defaults, Scope::Tab(Tab::Performance), "RESTORE DEFAULTS", [370, 370, 312, 36], "Everything as it is recommended for your GPU. The game's place stays."),
    // --- Game & Tools tab ---
    button(What::Browse, Scope::Tab(Tab::Tools), "BROWSE", [572, 84, 110, 36], "Where the game is. Found by itself if this program is in the game's folder."),
    tools_row(What::SaveProfile, Kind::Step, "Save profile", 158, "Separate save-game profiles for playthroughs and testing. Default keeps your existing saves untouched; also switchable in-game via Account Picker (Y)."),
    button(What::ProfileNew, Scope::Tab(Tab::Tools), "NEW PROFILE", [42, 200, 122, 34], "Creates a new isolated save profile (empty for a fresh save, or copied from the active profile)."),
    button(What::ProfileDuplicate, Scope::Tab(Tab::Tools), "DUPLICATE", [171, 200, 122, 34], "Copies the active profile's saves into a new profile so you can test or branch safely."),
    button(What::ProfileRename, Scope::Tab(Tab::Tools), "RENAME", [300, 200, 122, 34], "Renames the selected custom save profile without losing its saves. The Default profile is protected."),
    button(What::ProfileDelete, Scope::Tab(Tab::Tools), "DELETE", [429, 200, 122, 34], "Deletes the selected custom save profile. The Default profile is protected and cannot be deleted."),
    button(What::ProfileFolder, Scope::Tab(Tab::Tools), "OPEN FOLDER", [558, 200, 124, 34], "Opens the active save profile's folder in Explorer."),
    tools_row(What::Prepare, Kind::Switch, "Translate and warm before playing", 272, "Does both before every start. Quick when there is nothing new."),
    tools_row(What::SkipIntro, Kind::Switch, "Skip starting intro", 310, "Skips only the game's 4K startup intro movie. In-game cutscenes, TVs, phone calls, and menu backgrounds still play normally."),
    button(What::Shaders, Scope::Tab(Tab::Tools), "TRANSLATE", [42, 388, 204, 38], "Translates the game's shaders ahead of time. Once after each update; may take a while."),
    button(What::Warm, Scope::Tab(Tab::Tools), "WARM USED", [260, 388, 204, 38], "Compiles what you have met so far, so it does not stutter next time."),
    button(What::WarmAll, Scope::Tab(Tab::Tools), "WARM ALL", [478, 388, 204, 38], "Compiles everything ever recorded. Long the first time; goes on where it was stopped."),
    button(What::ToolsLogs, Scope::Tab(Tab::Tools), "OPEN LOGS FOLDER", [42, 470, 240, 36], "Opens the folder where run logs and launcher output are kept."),
    button(What::ToolsPagefile, Scope::Tab(Tab::Tools), "PAGEFILE SETUP", [294, 470, 240, 36], "Checks your Windows pagefile (32 GB+ recommended to prevent 1.5s streaming stutter spikes and out-of-memory crashes) and helps configure it automatically or manually."),
    // --- Global bottom bar ---
    Widget { what: What::StatusArea, scope: Scope::Global, kind: Kind::BottomLink, label: "System status", help: "Click to open Game & Tools or locate the game executable.", at: [28, 572, 850, 64] },
    button(What::Play, Scope::Global, "PLAY", [896, 578, 228, 52], "Starts the game once warm; when showing WARM FIRST, click to translate shaders and warm used pipelines."),
];

/// Decoded GDI+ bitmaps kept for the process's life.
struct Assets {
    background: usize,
    logo: usize,
    logo_w: u32,
    logo_h: u32,
}

static ASSETS: OnceLock<Assets> = OnceLock::new();

fn decode_bitmap(bytes: &[u8]) -> (usize, u32, u32) {
    // SAFETY: `SHCreateMemStream` copies `bytes` into an in-memory COM IStream;
    // GDI+ decodes the image and takes its own ref if needed, then we release ours.
    unsafe {
        let stream = SHCreateMemStream(bytes.as_ptr(), bytes.len() as u32);
        if stream.is_null() {
            return (0, 0, 0);
        }
        let mut bmp: *mut GpBitmap = null_mut();
        let ok = GdipCreateBitmapFromStream(stream, &mut bmp) == Ok && !bmp.is_null();
        // Release our IStream reference (COM IUnknown::Release is vtable slot 2).
        let vtbl = *(stream as *const *const *const c_void);
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(2));
        release(stream);
        if !ok {
            return (0, 0, 0);
        }
        let (mut w, mut h) = (0u32, 0u32);
        GdipGetImageWidth(bmp.cast(), &mut w);
        GdipGetImageHeight(bmp.cast(), &mut h);
        (bmp as usize, w, h)
    }
}

fn assets() -> &'static Assets {
    ASSETS.get_or_init(|| {
        let (background, _, _) = decode_bitmap(BACKGROUND_BYTES);
        let (logo, logo_w, logo_h) = decode_bitmap(LOGO_BYTES);
        Assets { background, logo, logo_w, logo_h }
    })
}

struct State {
    choices: Choices,
    tab: Tab,
    hot: Option<usize>,
    /// Last focused/hovered setting on the active settings tab (drives both the
    /// GTA VI white selection bar and the right-hand contextual inspector).
    selected: Option<usize>,
    status: String,
    cache: CacheHealth,
    progress: Option<Progress>,
    gpu: Option<AdapterInfo>,
    gpus: Vec<AdapterInfo>,
    pagefile: PagefileInfo,
    title_data_dir: Option<PathBuf>,
    profiles: Vec<ProfileInfo>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static DPI: AtomicU32 = AtomicU32::new(96);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(f)
}

fn px(v: i32) -> i32 {
    v * DPI.load(Ordering::Relaxed) as i32 / 96
}

fn colour(rgb: u32) -> COLORREF {
    (rgb & 0xff) << 16 | rgb & 0xff00 | rgb >> 16
}

fn first_inspectable(tab: Tab) -> Option<usize> {
    WIDGETS.iter().position(|w| {
        w.scope == Scope::Tab(tab) && matches!(w.kind, Kind::Step | Kind::Switch | Kind::Button)
    })
}

fn upscaler_render_size(profile_idx: usize, (w, h): (u32, u32)) -> Option<(u32, u32)> {
    let scale: f32 = match profile_idx {
        1 => 2.0 / 3.0,
        2 => 1.0 / 1.7,
        3 => 0.5,
        _ => return None,
    };
    Some(((w as f32 * scale) as u32, (h as f32 * scale) as u32))
}

fn aspect_label(w: u32, h: u32) -> &'static str {
    let ratio = w as f64 / h.max(1) as f64;
    if (ratio - 16.0 / 9.0).abs() < 0.03 {
        "16:9 Standard"
    } else if (ratio - 16.0 / 10.0).abs() < 0.03 {
        "16:10 Widescreen"
    } else if (ratio - 21.0 / 9.0).abs() < 0.12 {
        "21:9 Ultrawide"
    } else if (ratio - 32.0 / 9.0).abs() < 0.15 {
        "32:9 Super Ultrawide"
    } else if ratio > 16.0 / 9.0 {
        "Ultrawide"
    } else {
        "Custom"
    }
}

/// The texts a [`Kind::Step`] goes through, and which is shown.
fn values(what: What, c: &Choices) -> (Vec<String>, usize) {
    values_for(what, c, &[])
}

fn values_for(what: What, c: &Choices, save_profiles: &[ProfileInfo]) -> (Vec<String>, usize) {
    let fixed = |names: &[&str], at: usize| (names.iter().map(|n| (*n).to_owned()).collect(), at);
    match what {
        What::Fsr => {
            let out = c.effective_output();
            if out == (3840, 2160) {
                fixed(&PROFILES.map(|(_, name)| name), c.fsr)
            } else {
                let (w, h) = out;
                let names = PROFILES
                    .iter()
                    .enumerate()
                    .map(|(i, (_, fallback))| match (i, upscaler_render_size(i, out)) {
                        (1, Some((rw, rh))) => format!("Quality ({rw}\u{00d7}{rh} \u{2192} {w}\u{00d7}{h})"),
                        (2, Some((rw, rh))) => format!("Balanced ({rw}\u{00d7}{rh} \u{2192} {w}\u{00d7}{h})"),
                        (3, Some((rw, rh))) => format!("Performance ({rw}\u{00d7}{rh} \u{2192} {w}\u{00d7}{h})"),
                        _ => (*fallback).to_owned(),
                    })
                    .collect();
                (names, c.fsr.min(PROFILES.len() - 1))
            }
        }
        What::FsrVersion => fixed(
            &["FSR 4", "FSR 3.1", "NVIDIA DLSS"],
            if c.dlss { 2 } else { usize::from(!c.fsr4) },
        ),
        What::FramegenVersion => fixed(
            &["FSR 4", "FSR 3.1", "DLSS FG (2x)", "DLSS FG (3x)", "DLSS FG (4x)"],
            match c.dlss_fg {
                2 => 2,
                3 => 3,
                4 => 4,
                _ => usize::from(c.framegen_3),
            },
        ),
        What::Resolution => {
            let mut names: Vec<String> = OUTPUT_RESOLUTIONS
                .iter()
                .map(|(k, label)| {
                    if *k == "native"
                        && let Some((mw, mh)) = victory_loader::resolution::primary_monitor_size()
                    {
                        format!("Native ({mw}\u{00d7}{mh})")
                    } else {
                        (*label).to_owned()
                    }
                })
                .collect();
            let cur = c.output.trim();
            let at = if cur.is_empty() || cur.eq_ignore_ascii_case("3840x2160") {
                0
            } else if cur.eq_ignore_ascii_case("auto") {
                1
            } else if let Some(pos) = OUTPUT_RESOLUTIONS
                .iter()
                .position(|(k, _)| !k.is_empty() && k.eq_ignore_ascii_case(cur))
            {
                pos
            } else {
                names.push(format!("{cur} (Custom)"));
                names.len() - 1
            };
            (names, at)
        }
        What::Console => fixed(&["Xbox Series X", "Xbox Series S"], usize::from(c.series_s)),
        What::Inplace => fixed(&INPLACE_MODES, usize::from(c.inplace.min(2))),
        What::Threads => {
            let cpus = logical_cpus();
            let names: Vec<String> = THREAD_PROFILES
                .iter()
                .enumerate()
                .map(|(i, (_, label))| {
                    let (thin, wide) = threads_for(i, cpus);
                    format!("{label} ({thin} thin \u{00b7} {wide} wide)")
                })
                .collect();
            (names, c.threads.min(THREAD_PROFILES.len() - 1))
        }
        What::SaveProfile => {
            if save_profiles.is_empty() {
                return (vec!["Default (Player)".to_owned()], 0);
            }
            let names: Vec<String> = save_profiles
                .iter()
                .map(|p| {
                    if p.is_default {
                        format!("{} ({})", p.name, p.gamertag)
                    } else {
                        p.name.clone()
                    }
                })
                .collect();
            let active = profiles::display_name(&c.save_profile);
            let at = save_profiles
                .iter()
                .position(|p| p.name.eq_ignore_ascii_case(&active))
                .unwrap_or(0);
            (names, at)
        }
        What::Cap => {
            let near = |v: &str| matches!((v.parse::<f64>(), c.cap.parse::<f64>()), (Result::Ok(a), Result::Ok(b)) if (a - b).abs() < 0.05);
            match CAPS.iter().position(|(v, _)| near(v)) {
                Some(at) => fixed(&CAPS.map(|(_, name)| name), at),
                // One the menu in the game was set to.
                None => {
                    let mut all: Vec<String> = CAPS.iter().map(|(_, n)| (*n).to_owned()).collect();
                    let ms = c.cap.parse::<f64>().unwrap_or(0.0);
                    all.push(format!("{:.0} fps", 1000.0 / ms.max(1.0)));
                    let at = all.len() - 1;
                    (all, at)
                }
            }
        }
        _ => (Vec::new(), 0),
    }
}

#[cfg(test)]
fn choose(what: What, at: usize, c: &mut Choices) {
    choose_for(what, at, c, &[]);
}

fn choose_for(what: What, at: usize, c: &mut Choices, save_profiles: &[ProfileInfo]) {
    match what {
        What::Fsr => c.fsr = at.min(PROFILES.len() - 1),
        What::FsrVersion => match at {
            0 => {
                c.dlss = false;
                c.fsr4 = true;
            }
            1 => {
                c.dlss = false;
                c.fsr4 = false;
            }
            _ => {
                c.dlss = true;
                c.fsr4 = false;
            }
        },
        What::FramegenVersion => match at {
            0 => {
                c.dlss_fg = 0;
                c.framegen_3 = false;
            }
            1 => {
                c.dlss_fg = 0;
                c.framegen_3 = true;
            }
            2..=4 => {
                c.dlss_fg = at as u8;
                c.dlss = true;
                c.fsr4 = false;
            }
            _ => {}
        },
        What::Resolution => {
            if let Some((key, _)) = OUTPUT_RESOLUTIONS.get(at) {
                c.output = (*key).to_owned();
                let (w, h) = c.effective_output();
                c.ultrawide = victory_loader::resolution::is_non_16_9(w, h);
            }
        }
        What::Console => c.series_s = at == 1,
        What::Inplace => c.inplace = at.min(2) as u8,
        What::Threads => c.threads = at.min(THREAD_PROFILES.len() - 1),
        What::SaveProfile => {
            if let Some(p) = save_profiles.get(at) {
                c.save_profile = if p.is_default { String::new() } else { p.name.clone() };
            }
        }
        What::Cap => {
            if let Some((v, _)) = CAPS.get(at) {
                c.cap = (*v).to_owned();
            }
        }
        _ => {}
    }
}

fn active_profile<'a>(c: &Choices, save_profiles: &'a [ProfileInfo]) -> Option<&'a ProfileInfo> {
    let want = profiles::display_name(&c.save_profile);
    save_profiles
        .iter()
        .find(|p| p.name.eq_ignore_ascii_case(&want))
        .or_else(|| save_profiles.first())
}

fn switch_of(what: What, c: &mut Choices) -> Option<&mut bool> {
    Some(match what {
        What::Framegen => &mut c.framegen,
        What::Ultrawide => &mut c.ultrawide,
        What::Borderless => &mut c.borderless,
        What::RayTracing => &mut c.ray_tracing,
        What::PcQuality => &mut c.pc_quality,
        What::Fast => &mut c.fast,
        What::Stream => &mut c.stream,
        What::Soft => &mut c.soft,
        What::Log => &mut c.log,
        What::GpuOpt => &mut c.gpu_opt,
        What::Prepare => &mut c.prepare,
        What::SkipIntro => &mut c.skip_intro,
        _ => return None,
    })
}

/// Whether it can be used: some need the upscaler, some nothing running
/// (except `Play`, which acts as `CANCEL` while a build/warm progress job runs,
/// triggers Translate/Warm when cache is cold or stale, and launches once warm).
fn usable(what: What, c: &Choices, cache: CacheHealth, has_progress: bool) -> bool {
    match what {
        What::Fsr => !c.series_s,
        What::FsrVersion | What::Framegen => !c.series_s && c.fsr != 0,
        What::FramegenVersion => !c.series_s && c.fsr != 0 && c.framegen,
        What::Threads => c.fast,
        What::GpuSelect => !BUSY.load(Ordering::Acquire),
        What::SaveProfile | What::ProfileNew | What::ProfileDuplicate => !BUSY.load(Ordering::Acquire),
        What::ProfileRename | What::ProfileDelete => !BUSY.load(Ordering::Acquire) && !profiles::is_default_name(&c.save_profile),
        What::Play => (!BUSY.load(Ordering::Acquire) && !matches!(cache, CacheHealth::Checking)) || has_progress,
        What::Shaders | What::Warm | What::WarmAll => !BUSY.load(Ordering::Acquire),
        _ => true,
    }
}

/// Jobs started when clicking the hero `WARM FIRST` button before the cache is warm.
fn warm_jobs_for(cache: CacheHealth) -> Vec<Job> {
    match cache {
        CacheHealth::Cold => vec![Job::Shaders, Job::Warm],
        CacheHealth::NeedsWork(c) => {
            let mut jobs = Vec::new();
            if !c.shaders_fresh {
                jobs.push(Job::Shaders);
            }
            if !c.shaders_fresh || c.used_missing > 0 {
                jobs.push(Job::Warm);
            }
            jobs
        }
        CacheHealth::Checking | CacheHealth::Warm(_) => Vec::new(),
    }
}

fn cache_summary(health: CacheHealth) -> (String, u32) {
    match health {
        CacheHealth::Checking => ("Checking cache...".into(), SUBTEXT),
        CacheHealth::Cold => ("Cache empty — run Translate, then Warm Used".into(), AMBER),
        CacheHealth::NeedsWork(c) => match (!c.shaders_fresh, c.used_missing > 0) {
            (true, true) => (
                format!(
                    "Rebuild needed: shaders stale  \u{00b7}  {} used pipelines to warm",
                    fmt_num(c.used_missing)
                ),
                AMBER,
            ),
            (true, false) => ("Shaders out of date for current settings".into(), AMBER),
            (false, true) => (
                format!(
                    "{} of {} used pipelines need warming",
                    fmt_num(c.used_missing),
                    fmt_num(c.used_total)
                ),
                AMBER,
            ),
            (false, false) => ("Up to date".into(), TEAL),
        },
        CacheHealth::Warm(c) => {
            if c.used_total > 0 {
                (format!("Up to date  \u{00b7}  {} used pipelines warm", fmt_num(c.used_total)), TEAL)
            } else {
                (format!("Shaders up to date ({})", fmt_num(c.shaders_count)), TEAL)
            }
        }
    }
}

fn short_profile_summary(c: &Choices) -> String {
    let mut parts: Vec<String> = Vec::new();
    parts.push(if c.series_s { "SERIES S".into() } else { "SERIES X".into() });
    let fsr_on = c.fsr != 0 && !c.series_s;
    if !fsr_on {
        parts.push("NATIVE UPSCALER".into());
    } else {
        let ver = if c.dlss {
            "DLSS"
        } else if c.fsr4 {
            "FSR 4"
        } else {
            "FSR 3.1"
        };
        let tier = match c.fsr {
            1 => "QUALITY",
            2 => "BALANCED",
            _ => "PERFORMANCE",
        };
        parts.push(format!("{ver} {tier}"));
    }
    if c.framegen && fsr_on {
        parts.push(match c.dlss_fg {
            2..=4 => format!("DLSS FG {}X", c.dlss_fg),
            _ if c.framegen_3 => "FG 3.1".into(),
            _ => "FRAME GEN".into(),
        });
    }
    let (out_w, out_h) = c.effective_output();
    let custom_out = !c.output.trim().is_empty() && (out_w, out_h) != (3840, 2160);
    let non_16_9 = victory_loader::resolution::is_non_16_9(out_w, out_h);
    if custom_out {
        let res_tag = match (out_w, out_h) {
            (1280, 720) => "720P".into(),
            (1920, 1080) => "1080P".into(),
            (2560, 1440) => "1440P".into(),
            _ if non_16_9 => format!("{out_w}\u{00d7}{out_h} UW"),
            _ => format!("{out_w}\u{00d7}{out_h}"),
        };
        parts.push(res_tag);
    } else if c.ultrawide {
        parts.push("ULTRAWIDE".into());
    }
    let (caps, cap_i) = values(What::Cap, c);
    if let Some(cap) = caps.get(cap_i) {
        parts.push(cap.to_ascii_uppercase());
    }
    if c.ray_tracing {
        parts.push("RT".into());
    }
    if c.nvidia {
        parts.push("NVIDIA".into());
    }
    if !profiles::is_default_name(&c.save_profile) {
        parts.push(format!("SAVE: {}", c.save_profile.trim().to_ascii_uppercase()));
    }
    parts.push(if c.safe() { "SAFE MODE".into() } else { "FAST".into() });
    parts.join("  \u{00b7}  ")
}

/// The shapes and text of one painting pass.
struct Canvas {
    graphics: *mut GpGraphics,
    dc: HDC,
}

impl Canvas {
    fn path(&self, at: [i32; 4], radius: i32, f: impl FnOnce(*mut GpPath)) {
        let [x, y, w, h] = at.map(|v| px(v) as f32);
        let r = (px(radius) as f32).min(w / 2.0).min(h / 2.0);
        let mut path = null_mut();
        // SAFETY: a path of ours, closed, used and released.
        unsafe {
            GdipCreatePath(FillModeAlternate, &mut path);
            if r <= 0.5 {
                let rect = RectF { X: x, Y: y, Width: w, Height: h };
                GdipAddPathRectangle(path, rect.X, rect.Y, rect.Width, rect.Height);
            } else {
                let d = r * 2.0;
                GdipAddPathArc(path, x, y, d, d, 180.0, 90.0);
                GdipAddPathArc(path, x + w - d, y, d, d, 270.0, 90.0);
                GdipAddPathArc(path, x + w - d, y + h - d, d, d, 0.0, 90.0);
                GdipAddPathArc(path, x, y + h - d, d, d, 90.0, 90.0);
                GdipClosePathFigure(path);
            }
            f(path);
            GdipDeletePath(path);
        }
    }

    fn fill_rect_argb(&self, at: [i32; 4], argb: u32) {
        let [x, y, w, h] = at.map(|v| px(v) as f32);
        let mut brush = null_mut();
        // SAFETY: a brush of ours on a live canvas.
        unsafe {
            GdipCreateSolidFill(argb, &mut brush);
            GdipFillRectangle(self.graphics, brush.cast(), x, y, w, h);
            GdipDeleteBrush(brush.cast());
        }
    }

    fn round_argb(&self, at: [i32; 4], radius: i32, argb: u32) {
        self.path(at, radius, |path| {
            let mut brush = null_mut();
            // SAFETY: a brush of ours on a live canvas.
            unsafe {
                GdipCreateSolidFill(argb, &mut brush);
                GdipFillPath(self.graphics, brush.cast(), path);
                GdipDeleteBrush(brush.cast());
            }
        });
    }

    fn stroke_round_argb(&self, at: [i32; 4], radius: i32, width: f32, argb: u32) {
        self.path(at, radius, |path| {
            let mut pen = null_mut();
            // SAFETY: a pen of ours on a live canvas.
            unsafe {
                GdipCreatePen1(argb, width * DPI.load(Ordering::Relaxed) as f32 / 96.0, UnitPixel, &mut pen);
                GdipDrawPath(self.graphics, pen, path);
                GdipDeletePen(pen);
            }
        });
    }

    fn line_argb(&self, x1: i32, y1: i32, x2: i32, y2: i32, width: f32, argb: u32) {
        let mut pen = null_mut();
        // SAFETY: a pen of ours on a live canvas.
        unsafe {
            GdipCreatePen1(argb, width * DPI.load(Ordering::Relaxed) as f32 / 96.0, UnitPixel, &mut pen);
            GdipDrawLine(self.graphics, pen, px(x1) as f32, px(y1) as f32, px(x2) as f32, px(y2) as f32);
            GdipDeletePen(pen);
        }
    }

    fn gradient_h_argb(&self, at: [i32; 4], radius: i32, left: u32, right: u32) {
        self.path(at, radius, |path| {
            let [x, y, w, _] = at.map(|v| px(v) as f32);
            let (from, to) = (PointF { X: x - 0.5, Y: y }, PointF { X: x + w + 0.5, Y: y });
            let mut brush = null_mut();
            // SAFETY: a brush of ours on a live canvas.
            unsafe {
                GdipCreateLineBrush(&from, &to, left, right, WrapModeTileFlipXY, &mut brush);
                GdipFillPath(self.graphics, brush.cast(), path);
                GdipDeleteBrush(brush.cast());
            }
        });
    }

    fn gradient_v_argb(&self, at: [i32; 4], top: u32, bottom: u32) {
        let [x, y, w, h] = at.map(|v| px(v) as f32);
        let (from, to) = (PointF { X: x, Y: y - 0.5 }, PointF { X: x, Y: y + h + 0.5 });
        let mut brush = null_mut();
        // SAFETY: a brush of ours on a live canvas.
        unsafe {
            GdipCreateLineBrush(&from, &to, top, bottom, WrapModeTileFlipXY, &mut brush);
            GdipFillRectangle(self.graphics, brush.cast(), x, y, w, h);
            GdipDeleteBrush(brush.cast());
        }
    }

    fn gradient_diag_argb(&self, at: [i32; 4], tl: u32, br: u32) {
        let [x, y, w, h] = at.map(|v| px(v) as f32);
        let (from, to) = (PointF { X: x, Y: y }, PointF { X: x + w, Y: y + h });
        let mut brush = null_mut();
        // SAFETY: a brush of ours on a live canvas.
        unsafe {
            GdipCreateLineBrush(&from, &to, tl, br, WrapModeTileFlipXY, &mut brush);
            GdipFillRectangle(self.graphics, brush.cast(), x, y, w, h);
            GdipDeleteBrush(brush.cast());
        }
    }

    /// Signature GTA VI 4-stop white-to-lavender horizontal highlight bar.
    fn selection_bar(&self, at: [i32; 4]) {
        let [x, y, w, h] = at.map(|v| px(v) as f32);
        let (from, to) = (PointF { X: x - 0.5, Y: y }, PointF { X: x + w + 0.5, Y: y });
        let stops: [u32; 4] = [0xfcffffff, 0xf8ffffff, 0xa8eee0f2, 0x7cdec6e4];
        let pos: [f32; 4] = [0.0, 0.56, 0.78, 1.0];
        let mut brush = null_mut();
        // SAFETY: valid 4-stop preset blend on a live GDI+ linear gradient brush.
        unsafe {
            GdipCreateLineBrush(&from, &to, stops[0], stops[3], WrapModeTileFlipXY, &mut brush);
            GdipSetLinePresetBlend(brush, stops.as_ptr(), pos.as_ptr(), stops.len() as i32);
            GdipFillRectangle(self.graphics, brush.cast(), x, y, w, h);
            GdipDeleteBrush(brush.cast());
        }
        self.stroke_round_argb(at, 0, 1.0, 0x70ffffff);
    }

    /// Soft radial dusk-plum backdrop glow behind the centered logo on Home.
    fn radial_glow(&self, cx: i32, cy: i32, rx: i32, ry: i32, center_argb: u32) {
        let (cx, cy, rx, ry) = (px(cx) as f32, px(cy) as f32, px(rx) as f32, px(ry) as f32);
        let mut path = null_mut();
        let mut brush = null_mut();
        // SAFETY: path + path-gradient brush created, drawn, and deleted here.
        unsafe {
            GdipCreatePath(FillModeAlternate, &mut path);
            GdipAddPathEllipse(path, cx - rx, cy - ry, rx * 2.0, ry * 2.0);
            if GdipCreatePathGradientFromPath(path, &mut brush) == Ok && !brush.is_null() {
                GdipSetPathGradientCenterColor(brush, center_argb);
                let surround = [0x00180e28u32];
                let mut count = 1i32;
                GdipSetPathGradientSurroundColorsWithCount(brush, surround.as_ptr(), &mut count);
                GdipFillPath(self.graphics, brush.cast(), path);
                GdipDeleteBrush(brush.cast());
            }
            GdipDeletePath(path);
        }
    }

    fn circle_argb(&self, cx: i32, cy: i32, r: i32, argb: u32) {
        let (cx, cy, r) = (px(cx) as f32, px(cy) as f32, px(r) as f32);
        let mut brush = null_mut();
        // SAFETY: a brush of ours on a live canvas.
        unsafe {
            GdipCreateSolidFill(argb, &mut brush);
            GdipFillEllipse(self.graphics, brush.cast(), cx - r, cy - r, r * 2.0, r * 2.0);
            GdipDeleteBrush(brush.cast());
        }
    }

    fn triangle_argb(&self, pts: [(f32, f32); 3], argb: u32) {
        let scale = DPI.load(Ordering::Relaxed) as f32 / 96.0;
        let poly = pts.map(|(x, y)| PointF { X: x * scale, Y: y * scale });
        let mut brush = null_mut();
        // SAFETY: 3-point polygon on a live canvas.
        unsafe {
            GdipCreateSolidFill(argb, &mut brush);
            GdipFillPolygon(self.graphics, brush.cast(), poly.as_ptr(), 3, FillModeAlternate);
            GdipDeleteBrush(brush.cast());
        }
    }

    /// Draws the signature GTA VI hollow rose-pink `VI` monogram in the top-left.
    fn draw_vi_monogram(&self, x: f32, y: f32, h: f32, argb: u32) {
        let s = DPI.load(Ordering::Relaxed) as f32 / 96.0;
        let p = |dx: f32, dy: f32| PointF { X: (x + dx * h) * s, Y: (y + dy * h) * s };
        let v_pts = [
            p(0.00, 0.00),
            p(0.28, 0.00),
            p(0.47, 0.56),
            p(0.66, 0.00),
            p(0.94, 0.00),
            p(0.56, 1.00),
            p(0.38, 1.00),
        ];
        let i_pts = [p(1.04, 0.00), p(1.30, 0.00), p(1.30, 1.00), p(1.04, 1.00)];
        let mut pen = null_mut();
        // SAFETY: vector polygon outlines drawn and released here.
        unsafe {
            GdipCreatePen1(argb, 1.35 * s, UnitPixel, &mut pen);
            GdipDrawPolygon(self.graphics, pen, v_pts.as_ptr(), v_pts.len() as i32);
            GdipDrawPolygon(self.graphics, pen, i_pts.as_ptr(), i_pts.len() as i32);
            GdipDeletePen(pen);
        }
    }

    fn image(&self, bitmap: usize, at: [i32; 4]) {
        if bitmap == 0 {
            return;
        }
        let [x, y, w, h] = at.map(px);
        // SAFETY: valid process-lifetime GpBitmap drawn onto a live GpGraphics.
        unsafe {
            GdipDrawImageRectI(self.graphics, bitmap as *mut GpImage, x, y, w, h);
        }
    }

    fn text(&self, text: &str, at: [i32; 4], size: i32, weight: i32, rgb: u32, format: DRAW_TEXT_FORMAT) {
        let [x, y, w, h] = at.map(px);
        let mut rect = RECT { left: x, top: y, right: x + w, bottom: y + h };
        let mut line = wide(text);
        line.pop();
        // SAFETY: a font of ours, restored and deleted; `line` has `line.len()` UTF-16 units.
        unsafe {
            let font = CreateFontW(-px(size), 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, 5, 0, wide("Segoe UI").as_ptr());
            let old = SelectObject(self.dc, font);
            SetTextColor(self.dc, colour(rgb));
            DrawTextW(self.dc, line.as_mut_ptr(), line.len() as i32, &mut rect, format | DT_NOPREFIX);
            SelectObject(self.dc, old);
            DeleteObject(font);
        }
    }
}

const LINE: DRAW_TEXT_FORMAT = DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS;

fn tab_of(what: What) -> Option<Tab> {
    match what {
        What::TabHome => Some(Tab::Home),
        What::TabGraphics => Some(Tab::Graphics),
        What::TabPerformance => Some(Tab::Performance),
        What::TabTools => Some(Tab::Tools),
        _ => None,
    }
}

fn gpu_accent(gpu: Option<&AdapterInfo>) -> (&'static str, u32) {
    match gpu.map(|g| g.vendor) {
        Some(GpuVendor::Nvidia) => ("NVIDIA", NVIDIA_GREEN),
        Some(GpuVendor::Amd) => ("AMD", AMD_RED),
        Some(GpuVendor::Intel) => ("INTEL", INTEL_BLUE),
        _ => ("GPU", SUBTEXT),
    }
}

fn draw_top_bar(c: &Canvas, s: &State) {
    c.fill_rect_argb([0, 0, WIDTH, TOP_H], TOP_BAR_ARGB);
    c.line_argb(0, TOP_H, WIDTH, TOP_H, 1.0, HAIRLINE_ARGB);

    // Top-left signature hollow rose-pink VI monogram + wordmark.
    c.draw_vi_monogram(22.0, 15.0, 22.0, 0xee00_0000 | ROSE);
    c.text("ReVIctory", [62, 12, 78, 28], 15, 700, INK, LINE);
    c.text(concat!("v", env!("CARGO_PKG_VERSION")), [140, 14, 60, 26], 11, 400, FAINT, LINE);

    // Top-right GPU vendor & adapter pill (AMD / NVIDIA) left of window controls.
    // Clickable when multiple hardware GPUs are present to switch VICTORY_D3D12_ADAPTER.
    if let Some(gpu) = &s.gpu {
        let (vendor_lbl, col) = gpu_accent(Some(gpu));
        let pill_idx = WIDGETS.iter().position(|w| w.what == What::GpuSelect);
        let hot = pill_idx.is_some() && s.hot == pill_idx;
        let multi = s.gpus.len() > 1;
        let pill = [838, 13, 218, 26];
        let fill_alpha = if hot && multi { 0x3a00_0000 } else { 0x2000_0000 };
        let stroke_alpha = if hot && multi { 0xb000_0000 } else { 0x5c00_0000 };
        c.round_argb(pill, 4, fill_alpha | col);
        c.stroke_round_argb(pill, 4, 1.0, stroke_alpha | col);
        c.circle_argb(pill[0] + 12, pill[1] + 13, 4, 0xff00_0000 | col);
        let short = gpu.short_name();
        let text = if short.is_empty() {
            vendor_lbl.to_owned()
        } else {
            format!("{vendor_lbl}  \u{00b7}  {short}")
        };
        let right_pad = if multi { 26 } else { 8 };
        c.text(&text, [pill[0] + 22, pill[1], pill[2] - 22 - right_pad, pill[3]], 11, 700, col, LINE);
        if multi {
            c.text("\u{21c4}", [pill[0] + pill[2] - 24, pill[1], 20, pill[3]], 12, 700, if hot { INK } else { col }, LINE | DT_CENTER);
        }
    }

    // Top-bar widgets (GTA VI tab strip and window controls).
    for (n, w) in WIDGETS.iter().enumerate() {
        if w.scope != Scope::Global || w.at[1] >= TOP_H {
            continue;
        }
        let hot = s.hot == Some(n);
        match w.kind {
            Kind::Tab => {
                let selected = tab_of(w.what) == Some(s.tab);
                if selected {
                    c.round_argb(w.at, 2, 0xffffffff);
                    c.text(w.label, w.at, 12, 700, INK_DARK, LINE | DT_CENTER);
                } else {
                    c.fill_rect_argb(w.at, if hot { 0x34ffffff } else { 0x16ffffff });
                    c.text(w.label, w.at, 12, 600, if hot { 0xffffff } else { SUBTEXT }, LINE | DT_CENTER);
                }
            }
            Kind::WinBtn => {
                let bg = if !hot {
                    0x00000000
                } else if w.what == What::Close {
                    0xe800_0000 | CLOSE_HOT
                } else {
                    0x28ffffff
                };
                if bg != 0 {
                    c.round_argb(w.at, 3, bg);
                }
                c.text(w.label, w.at, 13, 600, if hot { 0xffffff } else { SUBTEXT }, LINE | DT_CENTER);
            }
            _ => {}
        }
    }
}

fn draw_home(c: &Canvas, s: &State, a: &Assets) {
    // Subtle top and bottom atmospheric dusk-plum vignettes so chrome and dock blend smoothly.
    c.gradient_v_argb([0, TOP_H, WIDTH, 68], 0x62140c20, 0x00140c20);
    c.gradient_v_argb([0, BOTTOM_Y - 96, WIDTH, 96], 0x00140c20, 0x94140c20);

    // Work-in-progress warning banner when an NVIDIA GPU is active.
    if s.choices.nvidia || s.gpu.as_ref().is_some_and(|g| g.vendor.is_nvidia()) {
        let banner = [230, 66, 700, 32];
        c.round_argb(banner, 4, 0xcc221324);
        c.stroke_round_argb(banner, 4, 1.0, 0x9000_0000 | AMBER);
        c.fill_rect_argb([banner[0] + 1, banner[1] + 5, 3, banner[3] - 10], 0xff00_0000 | AMBER);
        c.text(
            "NVIDIA GPU SUPPORT IS WORK IN PROGRESS  \u{00b7}  MAY HAVE BUGS OR NOT WORK CORRECTLY",
            [banner[0] + 14, banner[1], banner[2] - 28, banner[3]],
            11,
            700,
            AMBER,
            LINE | DT_CENTER,
        );
    }

    // Centered GTA VI-styled ReVIctory logo over the Vice City waterfront.
    let (draw_w, draw_h) = if a.logo_w > 0 && a.logo_h > 0 {
        let w = 532i32;
        let h = ((a.logo_h as f64 * w as f64) / a.logo_w as f64).round() as i32;
        (w, h)
    } else {
        (532, 312)
    };
    let lx = (WIDTH - draw_w) / 2;
    let ly = TOP_H + (BOTTOM_Y - TOP_H - draw_h) / 2 - 26;

    // Gentle dusk-plum depth halo so the white block lettering and gold border pop off the sky.
    c.radial_glow(WIDTH / 2, ly + draw_h / 2 + 8, draw_w / 2 + 56, draw_h / 2 + 34, 0x481a0e2c);
    c.image(a.logo, [lx, ly, draw_w, draw_h]);

    // Sleek floating launch-profile pill below the logo.
    if let Some((n, pill)) = WIDGETS.iter().enumerate().find(|(_, w)| w.what == What::HomeSummary) {
        let hot = s.hot == Some(n);
        let missing_exe = !Path::new(&s.choices.exe).is_file();
        let bg = if hot { 0xdc241638 } else { 0xc6180f28 };
        let border = if missing_exe {
            0x9000_0000 | AMBER
        } else if hot {
            0xa800_0000 | ROSE
        } else {
            BORDER_CRISP_ARGB
        };
        c.round_argb(pill.at, 4, bg);
        c.stroke_round_argb(pill.at, 4, 1.0, border);
        // Thin signature rose or amber accent bar on the left edge of the pill.
        c.fill_rect_argb(
            [pill.at[0] + 1, pill.at[1] + 5, 3, pill.at[3] - 10],
            0xff00_0000 | if missing_exe { AMBER } else { ROSE_BRIGHT },
        );
        let text = if missing_exe {
            "SELECT GAME_SCARLETT_MASTER.EXE TO PLAY  \u{00b7}  CLICK TO BROWSE".to_owned()
        } else {
            short_profile_summary(&s.choices)
        };
        c.text(&text, [pill.at[0] + 14, pill.at[1], pill.at[2] - 28, pill.at[3]], 12, 600, if missing_exe { AMBER } else { INK }, LINE | DT_CENTER);
    }

    // Subtle amber warning pill beneath the profile pill when Windows' pagefile is below 32 GB.
    if Path::new(&s.choices.exe).is_file()
        && s.pagefile.needs_attention()
        && let Some((n, pill)) = WIDGETS.iter().enumerate().find(|(_, w)| w.what == What::HomePagefile)
    {
        let hot = s.hot == Some(n);
        let bg = if hot { 0xe4301c28 } else { 0xcc221324 };
        let border = if hot { 0xdd00_0000 | AMBER } else { 0x9000_0000 | AMBER };
        c.round_argb(pill.at, 4, bg);
        c.stroke_round_argb(pill.at, 4, 1.0, border);
        c.fill_rect_argb([pill.at[0] + 1, pill.at[1] + 5, 3, pill.at[3] - 10], 0xff00_0000 | AMBER);
        let text = match s.pagefile.health() {
            PagefileHealth::Low => format!(
                "LOW PAGEFILE ({})  \u{00b7}  32 GB+ RECOMMENDED  \u{00b7}  CLICK FOR SETUP HELP",
                s.pagefile.live_gb_text()
            ),
            PagefileHealth::PendingReboot => format!(
                "PAGEFILE SET TO {}  \u{00b7}  RESTART WINDOWS TO APPLY",
                s.pagefile.configured_text()
            ),
            PagefileHealth::Ok => String::new(),
        };
        c.text(&text, [pill.at[0] + 14, pill.at[1], pill.at[2] - 28, pill.at[3]], 11, 700, AMBER, LINE | DT_CENTER);
    }
}

fn draw_inspector(c: &Canvas, s: &State, active_idx: Option<usize>) {
    // Vertical GTA VI divider rule between left list and right inspector.
    c.line_argb(708, TOP_H + 22, 708, BOTTOM_Y - 24, 1.0, HAIRLINE_ARGB);

    let x = 734;
    let w = WIDTH - x - 42;
    let y = TOP_H + 24;

    let Some(wgt) = active_idx.and_then(|i| WIDGETS.get(i)) else {
        return;
    };

    // Uppercase setting heading + signature fading rose-pink rule (exact match to GTA VI Settings).
    c.text(&wgt.label.to_ascii_uppercase(), [x, y, w, 26], 16, 700, INK, LINE);
    c.gradient_h_argb([x, y + 30, w, 2], 0, 0xff00_0000 | ROSE_TOGGLE, ROSE_TOGGLE);

    // Description body.
    c.text(wgt.help, [x, y + 44, w, 120], 13, 400, SUBTEXT, DT_WORDBREAK);

    // Contextual metadata block underneath a subtle hairline.
    let my = y + 178;
    c.line_argb(x, my, x + w, my, 1.0, HAIRLINE_ARGB);

    let mut meta: Vec<(&str, String, u32)> = Vec::new();
    match wgt.what {
        What::Fsr | What::FsrVersion | What::Framegen => {
            if s.choices.series_s {
                meta.push(("REQUIRES", "Xbox Series X mode".into(), AMBER));
            } else {
                if s.choices.dlss {
                    meta.push(("ENGINE", "NVIDIA DLSS (Streamline 2.14)".into(), NVIDIA_GREEN));
                    meta.push(("REQUIRES", "NVIDIA RTX 20+ GPU".into(), SUBTEXT));
                } else {
                    meta.push(("ENGINE", if s.choices.fsr4 { "AMD FSR 4".into() } else { "AMD FSR 3.1".into() }, SUBTEXT));
                }
                meta.push(("IN-GAME SYNC", "Shared with F1 menu".into(), ROSE));
            }
        }
        What::Resolution | What::Ultrawide => {
            let (out_w, out_h) = s.choices.effective_output();
            let non_16_9 = victory_loader::resolution::is_non_16_9(out_w, out_h);
            let uw_active = s.choices.ultrawide || non_16_9;
            meta.push(("OUTPUT", format!("{out_w}\u{00d7}{out_h}"), INK));
            meta.push((
                "ASPECT RATIO",
                format!("{} ({:.2}:1)", aspect_label(out_w, out_h), out_w as f64 / out_h.max(1) as f64),
                if non_16_9 { ROSE } else { SUBTEXT },
            ));
            meta.push((
                "HOR+ PATCH",
                if uw_active {
                    if non_16_9 { "Active (auto)".into() } else { "Active".into() }
                } else {
                    "Off (16:9 stock)".into()
                },
                if uw_active { TEAL } else { DIM },
            ));
            if let Some((mw, mh)) = victory_loader::resolution::primary_monitor_size() {
                meta.push(("PRIMARY MONITOR", format!("{mw}\u{00d7}{mh}"), SUBTEXT));
            }
            if !s.choices.series_s
                && let Some((rw, rh)) = upscaler_render_size(s.choices.fsr, (out_w, out_h))
            {
                meta.push(("RENDER TARGET", format!("{rw}\u{00d7}{rh}"), TEAL));
            }
            meta.push(("SHADER CACHE", "No rebuild needed".into(), TEAL));
        }
        What::Cap => {
            meta.push(("IN-GAME SYNC", "Shared with F1 menu".into(), ROSE));
        }
        What::FramegenVersion => {
            if s.choices.series_s {
                meta.push(("REQUIRES", "Xbox Series X mode".into(), AMBER));
            } else if s.choices.dlss_fg >= 2 {
                meta.push(("ENGINE", format!("NVIDIA DLSS FG ({}x + Reflex)", s.choices.dlss_fg), NVIDIA_GREEN));
                meta.push(("REQUIRES", "RTX 40/50 + Win HAGS".into(), SUBTEXT));
            } else {
                meta.push(("REQUIRES", "PC upscaler + Frame gen".into(), SUBTEXT));
            }
        }
        What::PcQuality => {
            meta.push(("QUALITY PRESET", if s.choices.pc_quality { "PC High (tuned)".into() } else { "Stock Series X".into() }, if s.choices.pc_quality { TEAL } else { SUBTEXT }));
            meta.push(("SHADER CACHE", "No rebuild needed".into(), TEAL));
        }
        What::Fast | What::Stream | What::Soft | What::GpuOpt | What::Safe | What::Defaults => {
            let mode = if s.choices.safe() { ("SAFE MODE", AMBER) } else { ("FAST MODE", TEAL) };
            meta.push(("RENDERER MODE", mode.0.into(), mode.1));
            if wgt.what == What::GpuOpt && s.choices.gpu_opt && !matches!(s.cache, CacheHealth::Warm(_)) {
                meta.push(("CACHE", "Needs Translate + Warm".into(), AMBER));
            }
        }
        What::Inplace => {
            meta.push(("MEMORY IMPACT", if s.choices.inplace > 0 { "Pins up to 4 GiB RAM".into() } else { "No extra RAM pinned".into() }, if s.choices.inplace > 0 { AMBER } else { SUBTEXT }));
            meta.push(("SHADER CACHE", "No rebuild needed".into(), TEAL));
        }
        What::Threads => {
            let cpus = logical_cpus();
            let (thin, wide) = thread_counts(s.choices.threads);
            meta.push(("DETECTED CPUS", format!("{cpus} logical threads"), SUBTEXT));
            meta.push(("ACTIVE POOL", if s.choices.fast { format!("{thin} thin \u{00b7} {wide} wide") } else { "Safe mode (default)".into() }, if s.choices.fast { TEAL } else { DIM }));
        }
        What::SaveProfile
        | What::ProfileNew
        | What::ProfileDuplicate
        | What::ProfileRename
        | What::ProfileDelete
        | What::ProfileFolder => {
            if let Some(p) = active_profile(&s.choices, &s.profiles) {
                meta.push(("ACTIVE PROFILE", p.name.clone(), if p.is_default { TEAL } else { ROSE }));
                meta.push(("IN-GAME NAME", p.gamertag.clone(), INK));
                meta.push((
                    "STORAGE",
                    if p.is_default {
                        "Legacy saves/ (protected)".into()
                    } else {
                        "Isolated save-profiles/".into()
                    },
                    if p.is_default { TEAL } else { SUBTEXT },
                ));
                let data_text = if p.files == 0 {
                    "Empty (new game)".into()
                } else {
                    format!(
                        "{} \u{00b7} {} file{}",
                        profiles::format_size(p.bytes),
                        p.files,
                        if p.files == 1 { "" } else { "s" }
                    )
                };
                meta.push(("SAVE DATA", data_text, SUBTEXT));
            }
            meta.push(("PROFILES", format!("{} available", s.profiles.len().max(1)), SUBTEXT));
            meta.push(("IN-GAME SWITCH", "Account Picker (Y)".into(), ROSE));
        }
        What::SkipIntro => {
            meta.push(("SCOPE", "Startup intro only (4K)".into(), TEAL));
            meta.push(("CUTSCENES", "Preserved".into(), SUBTEXT));
        }
        What::ToolsPagefile => {
            let pf = &s.pagefile;
            let (live_col, state_lbl, state_col) = match pf.health() {
                PagefileHealth::Ok => (TEAL, "OK (32 GB+)", TEAL),
                PagefileHealth::PendingReboot => (AMBER, "Restart Windows", AMBER),
                PagefileHealth::Low => (AMBER, "Below 32 GB", AMBER),
            };
            meta.push(("STATUS", state_lbl.into(), state_col));
            meta.push(("ACTIVE PAGEFILE", pf.live_gb_text(), live_col));
            meta.push(("CONFIGURED", pf.configured_text(), SUBTEXT));
            meta.push(("INSTALLED RAM", pagefile::fmt_gb(pf.phys_mb), SUBTEXT));
            meta.push(("RECOMMENDED", "32 \u{2013} 48 GB".into(), TEAL));
            meta.push(("FREE SPACE", format!("{} on {}", pagefile::fmt_gb(pf.free_mb), pf.drive), SUBTEXT));
        }
        What::ToolsLogs => {
            meta.push(("LOGGING", if s.choices.log { "Enabled (Write a log)".into() } else { "Off (Performance tab)".into() }, if s.choices.log { TEAL } else { AMBER }));
            meta.push(("FOLDER", "%LOCALAPPDATA%\\revictory\\logs".into(), SUBTEXT));
        }
        What::Browse | What::Prepare | What::Shaders | What::Warm | What::WarmAll => {
            let found = Path::new(&s.choices.exe).is_file();
            meta.push(("GAME BINARY", if found { "Located".into() } else { "Not selected".into() }, if found { TEAL } else { AMBER }));
            match s.cache {
                CacheHealth::Checking => {
                    meta.push(("SHADERS", "Checking...".into(), SUBTEXT));
                }
                CacheHealth::Cold => {
                    meta.push(("SHADERS", "Not translated".into(), AMBER));
                    meta.push(("USED PIPELINES", "None recorded".into(), DIM));
                }
                CacheHealth::NeedsWork(c) | CacheHealth::Warm(c) => {
                    let (sh_lbl, sh_col) = if c.shaders_fresh {
                        (format!("Up to date ({})", fmt_num(c.shaders_count)), TEAL)
                    } else if c.shaders_any {
                        ("Rebuild needed".into(), AMBER)
                    } else {
                        ("Not translated".into(), AMBER)
                    };
                    meta.push(("SHADERS", sh_lbl, sh_col));
                    let (pl_lbl, pl_col) = if c.used_total == 0 {
                        ("None recorded yet".into(), DIM)
                    } else if c.used_missing > 0 {
                        (format!("{} to warm / {}", fmt_num(c.used_missing), fmt_num(c.used_total)), AMBER)
                    } else {
                        (format!("{} / {} warm", fmt_num(c.used_total), fmt_num(c.used_total)), TEAL)
                    };
                    meta.push(("USED PIPELINES", pl_lbl, pl_col));
                }
            }
        }
        _ => {}
    }

    if wgt.kind == Kind::Step {
        let (all, at) = values_for(wgt.what, &s.choices, &s.profiles);
        if let Some(cur) = all.get(at) {
            meta.push(("CURRENT", cur.clone(), INK));
        }
    } else if wgt.kind == Kind::Switch {
        let mut copy = s.choices.clone();
        let on = switch_of(wgt.what, &mut copy).is_some_and(|b| *b);
        meta.push(("STATE", if on { "Enabled".into() } else { "Disabled".into() }, if on { ROSE } else { DIM }));
    }

    let mut ry = my + 14;
    for (k, v, col) in meta {
        c.text(k, [x, ry, 130, 22], 11, 600, DIM, LINE);
        c.text(&v, [x + 130, ry, w - 130, 22], 12, 600, col, LINE | DT_RIGHT);
        ry += 26;
    }

    // Compact hint footer in the inspector, tailored per tab.
    let footer_hint = match s.tab {
        Tab::Graphics => "Click a row to toggle or step. Right-click a stepper to step back.",
        Tab::Performance => "Click a row to toggle or step. Right-click a stepper to step back.",
        Tab::Tools => "Enter launches the game  \u{00b7}  Esc returns Home.",
        Tab::Home => "",
    };
    c.text(footer_hint, [x, BOTTOM_Y - 56, w, 34], 11, 400, FAINT, DT_WORDBREAK);
}

fn draw_settings_stage(c: &Canvas, s: &State) {
    // Translucent dusk violet-to-plum GTA VI glass wash over the waterfront art.
    c.gradient_diag_argb([0, TOP_H, WIDTH, BOTTOM_Y - TOP_H], SHELL_TOP_ARGB, SHELL_BOT_ARGB);

    // Section headings & native EDIT frames per tab.
    match s.tab {
        Tab::Graphics => {
            c.text("UPSCALING & FRAME GENERATION", [42, 60, 640, 20], 13, 700, INK, LINE);
            c.text("DISPLAY & CONSOLE", [42, 248, 640, 20], 13, 700, INK, LINE);
        }
        Tab::Performance => {
            c.text("RENDERER & STREAMING", [42, 62, 640, 20], 13, 700, INK, LINE);
            c.text("PRESETS", [42, 346, 640, 20], 13, 700, INK, LINE);
            c.text("LAUNCH OVERRIDES", [42, 424, 640, 20], 13, 700, INK, LINE);
            c.round_argb([42, 448, 640, 34], 3, 0xff00_0000 | FIELD_RGB);
            c.stroke_round_argb([42, 448, 640, 34], 3, 1.0, BORDER_CRISP_ARGB);
            c.text("Semicolon-separated VICTORY_* variables applied over all other settings.", [42, 486, 640, 20], 11, 400, DIM, LINE);
            if s.choices.nvidia || s.gpu.as_ref().is_some_and(|g| g.vendor.is_nvidia()) {
                let notice = [42, 514, 640, 32];
                c.round_argb(notice, 4, 0xcc221324);
                c.stroke_round_argb(notice, 4, 1.0, 0x9000_0000 | AMBER);
                c.fill_rect_argb([notice[0] + 1, notice[1] + 5, 3, notice[3] - 10], 0xff00_0000 | AMBER);
                c.text(
                    "NVIDIA mode is set automatically. NVIDIA GPU support is work in progress and may have bugs.",
                    [notice[0] + 12, notice[1], notice[2] - 20, notice[3]],
                    11,
                    600,
                    AMBER,
                    LINE,
                );
            }
        }
        Tab::Tools => {
            c.text("GAME EXECUTABLE", [42, 60, 640, 20], 13, 700, INK, LINE);
            c.round_argb([42, 84, 518, 36], 3, 0xff00_0000 | FIELD_RGB);
            c.stroke_round_argb([42, 84, 518, 36], 3, 1.0, BORDER_CRISP_ARGB);
            c.text("SAVE PROFILES", [42, 134, 240, 20], 13, 700, INK, LINE);
            let prof_summary = match active_profile(&s.choices, &s.profiles) {
                Some(p) => format!(
                    "{} profile{}  \u{00b7}  {}",
                    s.profiles.len(),
                    if s.profiles.len() == 1 { "" } else { "s" },
                    profiles::format_size(p.bytes)
                ),
                None => "1 profile".to_owned(),
            };
            let prof_col = if profiles::is_default_name(&s.choices.save_profile) { TEAL } else { ROSE };
            c.text(&prof_summary, [286, 134, 396, 20], 12, 600, prof_col, LINE | DT_RIGHT);
            c.text("BEFORE PLAYING", [42, 248, 640, 20], 13, 700, INK, LINE);
            c.text("SHADERS & PIPELINE CACHE", [42, 362, 260, 20], 13, 700, INK, LINE);
            let (summary, scol) = cache_summary(s.cache);
            c.text(&summary, [306, 362, 376, 20], 12, 600, scol, LINE | DT_RIGHT);
            c.text("DIAGNOSTICS", [42, 444, 640, 20], 13, 700, INK, LINE);
        }
        Tab::Home => return,
    }

    // Determine which widget is highlighted (hovered tab widget, else remembered selection).
    let active_idx = s
        .hot
        .filter(|&i| WIDGETS[i].scope == Scope::Tab(s.tab))
        .or_else(|| s.selected.filter(|&i| WIDGETS[i].scope == Scope::Tab(s.tab)))
        .or_else(|| first_inspectable(s.tab));

    let mut choices = s.choices.clone();
    let has_progress = s.progress.is_some();
    for (n, w) in WIDGETS.iter().enumerate() {
        if w.scope != Scope::Tab(s.tab) {
            continue;
        }
        let on = usable(w.what, &s.choices, s.cache, has_progress);
        let highlighted = active_idx == Some(n);
        let hot = on && s.hot == Some(n);
        let [x, y, wide, h] = w.at;

        match w.kind {
            Kind::Step => {
                if highlighted {
                    c.selection_bar(w.at);
                } else {
                    c.line_argb(x, y + h, x + wide, y + h, 1.0, HAIRLINE_ARGB);
                }
                let label_col = if !on {
                    if highlighted { 0x6c5e78 } else { FAINT }
                } else if highlighted {
                    INK_DARK
                } else {
                    INK
                };
                c.text(w.label, [x + 12, y, 210, h], 14, if highlighted { 600 } else { 400 }, label_col, LINE);

                let (all, at) = values_for(w.what, &s.choices, &s.profiles);
                let value = all.get(at).map_or("", String::as_str);
                let count = format!("{} / {}", at + 1, all.len().max(1));

                let val_col = if !on {
                    if highlighted { 0x6c5e78 } else { FAINT }
                } else if highlighted {
                    INK_DARK
                } else {
                    INK
                };
                let idx_col = if highlighted { 0x4b3b5a } else { DIM };
                c.text(value, [x + 216, y, wide - 318, h], 13, 600, val_col, LINE | DT_RIGHT);
                c.text(&count, [x + wide - 96, y, 42, h], 12, 400, idx_col, LINE | DT_RIGHT);
                c.text("\u{2039}", [x + wide - 48, y - 2, 20, h], 19, 600, val_col, LINE | DT_CENTER);
                c.text("\u{203a}", [x + wide - 26, y - 2, 20, h], 19, 600, val_col, LINE | DT_CENTER);
            }
            Kind::Switch => {
                if highlighted {
                    c.selection_bar(w.at);
                } else {
                    c.line_argb(x, y + h, x + wide, y + h, 1.0, HAIRLINE_ARGB);
                }
                let set = switch_of(w.what, &mut choices).is_some_and(|b| *b);
                let label_col = if !on {
                    if highlighted { 0x6c5e78 } else { FAINT }
                } else if highlighted {
                    INK_DARK
                } else {
                    INK
                };
                c.text(w.label, [x + 12, y, wide - 80, h], 14, if highlighted { 600 } else { 400 }, label_col, LINE);

                // Authentic GTA VI pill toggle (rose-pink track when ON, translucent track when OFF).
                let track = [x + wide - 48, y + (h - 18) / 2, 36, 18];
                let track_fill = if set && on {
                    0xff00_0000 | ROSE_TOGGLE
                } else if highlighted {
                    0x583c2648
                } else {
                    0x2effffff
                };
                let track_border = if set && on {
                    0x902e1426
                } else if highlighted {
                    0x902e1c38
                } else {
                    0x70ffffff
                };
                c.round_argb(track, 9, track_fill);
                c.stroke_round_argb(track, 9, 1.0, track_border);
                let knob_cx = if set { track[0] + track[2] - 9 } else { track[0] + 9 };
                c.circle_argb(knob_cx, track[1] + 9, 6, if on { 0xffffffff } else { 0xff8b7ca1 });
            }
            Kind::Button => {
                let needs_action = on
                    && ((w.what == What::Shaders && s.cache.needs_shaders())
                        || (w.what == What::Warm && s.cache.needs_warm())
                        || (w.what == What::ToolsPagefile && s.pagefile.needs_attention()));
                let (fill, border, fg) = if !on {
                    (0x14ffffff, HAIRLINE_SOFT_ARGB, FAINT)
                } else if hot {
                    (0xffffffff, 0xffffffff, INK_DARK)
                } else if needs_action {
                    (0x2800_0000 | AMBER, 0xaa00_0000 | AMBER, AMBER)
                } else {
                    (0x1effffff, BORDER_CRISP_ARGB, INK)
                };
                c.round_argb(w.at, 3, fill);
                c.stroke_round_argb(w.at, 3, 1.0, border);
                c.text(w.label, w.at, 12, 700, fg, LINE | DT_CENTER);
            }
            _ => {}
        }
    }

    draw_inspector(c, s, active_idx);
}

fn draw_bottom_bar(c: &Canvas, s: &State) {
    c.fill_rect_argb([0, BOTTOM_Y, WIDTH, BOTTOM_H], BOTTOM_BAR_ARGB);
    c.line_argb(0, BOTTOM_Y, WIDTH, BOTTOM_Y, 1.0, HAIRLINE_ARGB);
    // Subtle GTA VI rose-pink shimmer accent fading across the left half of the dock edge.
    c.gradient_h_argb([0, BOTTOM_Y + 1, 460, 2], 0, 0x9000_0000 | ROSE_TOGGLE, ROSE_TOGGLE);

    // Left: live system & launcher status strip (status headline + compact status chips + telemetry line).
    let exe_ok = Path::new(&s.choices.exe).is_file();
    let busy = BUSY.load(Ordering::Acquire);
    let is_error = s.status.starts_with("Ended with") || s.status.starts_with("Not started");
    let (dot_col, state_label, state_col) = if busy {
        (ROSE_BRIGHT, "WORKING", ROSE_BRIGHT)
    } else if !exe_ok {
        (AMBER, "GAME MISSING", AMBER)
    } else if is_error {
        (AMBER, "LAST RUN ERROR", AMBER)
    } else if matches!(s.cache, CacheHealth::Checking) {
        (SUBTEXT, "CHECKING CACHE", SUBTEXT)
    } else if !matches!(s.cache, CacheHealth::Warm(_)) {
        (AMBER, "CACHE REQUIRED", AMBER)
    } else {
        (TEAL, "READY TO PLAY", INK)
    };

    if let Some((n, area)) = WIDGETS.iter().enumerate().find(|(_, w)| w.what == What::StatusArea) {
        if let Some(p) = &s.progress {
            // Live embedded progress bar for shader translation & pipeline warming.
            let x = area.at[0] + 6;
            let w = area.at[2] - 16;
            let row1_y = area.at[1] + 2;
            c.circle_argb(x + 4, row1_y + 10, 4, 0xff00_0000 | ROSE_BRIGHT);
            let heading = if p.steps > 1 {
                format!("STEP {}/{}  \u{00b7}  {}", p.step, p.steps, p.title.to_ascii_uppercase())
            } else {
                p.title.to_ascii_uppercase()
            };
            c.text(&heading, [x + 16, row1_y, w - 116, 20], 12, 700, INK, LINE);
            let pct_text = match (p.done.min(p.total) * 100).checked_div(p.total) {
                Some(pct) => format!("{pct}%"),
                None => "WORKING".to_owned(),
            };
            let pct_col = if p.total > 0 && p.done >= p.total { TEAL } else { ROSE_BRIGHT };
            c.text(&pct_text, [x + w - 96, row1_y, 96, 20], 12, 700, pct_col, LINE | DT_RIGHT);

            let bar = [x, area.at[1] + 27, w, 10];
            c.round_argb(bar, 5, 0x24ffffff);
            c.stroke_round_argb(bar, 5, 1.0, 0x40ffffff);
            let fill_w = if p.total > 0 {
                let ratio = p.done.min(p.total) as f64 / p.total as f64;
                ((w as f64) * ratio).round() as i32
            } else {
                (w / 4).max(40)
            };
            if fill_w > 0 {
                let fill = [bar[0], bar[1], fill_w.clamp(10, w), bar[3]];
                if p.total > 0 && p.done >= p.total {
                    c.round_argb(fill, 5, 0xff00_0000 | TEAL);
                } else {
                    c.gradient_h_argb(fill, 5, 0xff00_0000 | ROSE_BRIGHT, 0xff00_0000 | ORANGE);
                }
            }
            c.text(&p.detail, [x, area.at[1] + 42, w, 20], 12, 400, SUBTEXT, LINE);
        } else {
            let hot = s.hot == Some(n);
            if hot {
                c.round_argb(area.at, 4, 0x14ffffff);
            }
            let row1_y = area.at[1] + 5;
            c.circle_argb(area.at[0] + 10, row1_y + 11, 4, 0xff00_0000 | dot_col);
            c.text(state_label, [area.at[0] + 22, row1_y, 122, 22], 12, 700, state_col, LINE);

            // Compact status badges along row 1.
            let mut cx = area.at[0] + 148;
            let cache_badge = match s.cache {
                CacheHealth::Checking => ("CHECKING...", SUBTEXT, 86),
                CacheHealth::Cold => ("CACHE COLD", AMBER, 86),
                CacheHealth::NeedsWork(_) => ("REBUILD CACHE", AMBER, 104),
                CacheHealth::Warm(_) => ("CACHE WARM", TEAL, 88),
            };
            let (gpu_label, gpu_col) = if s.gpu.is_none() && s.choices.nvidia {
                ("NVIDIA", NVIDIA_GREEN)
            } else {
                gpu_accent(s.gpu.as_ref())
            };
            let gpu_badge = (gpu_label, gpu_col, if gpu_label.len() > 4 { 66 } else { 52 });
            let mut badges: Vec<(String, u32, i32)> = vec![
                (cache_badge.0.to_owned(), cache_badge.1, cache_badge.2),
                if s.choices.safe() {
                    ("SAFE MODE".to_owned(), AMBER, 80)
                } else {
                    ("FAST MODE".to_owned(), TEAL, 80)
                },
                if s.choices.prepare {
                    ("AUTO-WARM".to_owned(), ROSE, 84)
                } else if s.choices.log {
                    ("LOGS ON".to_owned(), SUBTEXT, 68)
                } else {
                    ("LOGS OFF".to_owned(), FAINT, 72)
                },
                (gpu_badge.0.to_owned(), gpu_badge.1, gpu_badge.2),
            ];
            if !profiles::is_default_name(&s.choices.save_profile) {
                let mut label = format!("SAVE: {}", s.choices.save_profile.trim().to_ascii_uppercase());
                if label.len() > 18 {
                    label.truncate(17);
                    label.push('\u{2026}');
                }
                let bw = (label.len() as i32 * 6 + 18).clamp(76, 138);
                badges.push((label, ROSE, bw));
            }
            match s.pagefile.health() {
                PagefileHealth::Low => badges.push(("PAGEFILE <32GB".to_owned(), AMBER, 108)),
                PagefileHealth::PendingReboot => badges.push(("REBOOT NEEDED".to_owned(), AMBER, 106)),
                PagefileHealth::Ok => {}
            }
            for (label, col, bw) in badges {
                let chip = [cx, row1_y + 1, bw, 20];
                c.round_argb(chip, 3, 0x2200_0000 | col);
                c.stroke_round_argb(chip, 3, 1.0, 0x5500_0000 | col);
                c.text(&label, chip, 10, 700, col, LINE | DT_CENTER);
                cx += bw + 8;
            }

            // Row 2: hover help, active job / post-run message, cache alert, or live telemetry.
            let has_live_msg = !s.status.is_empty()
                && s.status != "Ready."
                && !s.status.starts_with("Choose the game");
            let hovered_help = s
                .hot
                .map(|idx| &WIDGETS[idx])
                .filter(|w| w.what != What::StatusArea && (w.scope == Scope::Global || s.tab == Tab::Home))
                .map(|w| w.help);

            let (detail, detail_col): (String, u32) = if let Some(help) = hovered_help {
                (help.to_owned(), DIM)
            } else if busy {
                (s.status.clone(), ROSE)
            } else if is_error {
                (s.status.clone(), AMBER)
            } else if has_live_msg {
                (s.status.clone(), TEAL)
            } else if !exe_ok {
                (format!("Click here to locate {TITLE} and enable launch."), AMBER)
            } else if matches!(s.cache, CacheHealth::Cold | CacheHealth::NeedsWork(_)) {
                let (msg, col) = cache_summary(s.cache);
                (format!("{msg}  \u{00b7}  Click here to open Game & Tools"), col)
            } else if s.pagefile.health() == PagefileHealth::Low {
                (
                    format!(
                        "Windows pagefile is {} (32 GB+ recommended to prevent stutter/crashes)  \u{00b7}  Click here to set up",
                        s.pagefile.live_gb_text()
                    ),
                    AMBER,
                )
            } else if s.pagefile.health() == PagefileHealth::PendingReboot {
                (
                    format!(
                        "Pagefile set to {}  \u{00b7}  Restart Windows before playing so it takes effect",
                        s.pagefile.configured_text()
                    ),
                    AMBER,
                )
            } else {
                let overrides = extra(&s.choices.extra).len();
                let mut parts = vec![
                    if s.choices.dlss || s.gpu.as_ref().is_some_and(|g| g.vendor.is_nvidia()) {
                        "Streamline 2.14 + FidelityFX 2.4 bundled".to_owned()
                    } else {
                        "FidelityFX 2.4.0 bundled".to_owned()
                    },
                    "In-game F1 sync active".to_owned(),
                ];
                if overrides > 0 {
                    parts.push(format!("{overrides} override{}", if overrides == 1 { "" } else { "s" }));
                } else {
                    parts.push("Game binary verified".to_owned());
                }
                (parts.join("  \u{00b7}  "), SUBTEXT)
            };
            c.text(&detail, [area.at[0] + 6, area.at[1] + 34, area.at[2] - 12, 22], 12, 400, detail_col, LINE);
        }
    }

    // Far-right hero PLAY button (or CANCEL while a build/warm job runs).
    if let Some((n, w)) = WIDGETS.iter().enumerate().find(|(_, w)| w.what == What::Play) {
        let has_progress = s.progress.is_some();
        let on = usable(w.what, &s.choices, s.cache, has_progress);
        let hot = on && s.hot == Some(n);
        if has_progress {
            let (fill, border, fg) = if hot {
                (0xff00_0000 | CLOSE_HOT, 0xffffffff, INK)
            } else {
                (0x3000_0000 | CLOSE_HOT, 0xcc00_0000 | ROSE_BRIGHT, ROSE_BRIGHT)
            };
            c.round_argb(w.at, 4, fill);
            c.stroke_round_argb(w.at, 4, 1.0, border);
            c.text("CANCEL", w.at, 17, 700, fg, LINE | DT_CENTER);
        } else if on && matches!(s.cache, CacheHealth::Warm(_)) {
            let (l, r) = if hot { (ROSE_HOT, ORANGE_HOT) } else { (ROSE_BRIGHT, ORANGE) };
            c.gradient_h_argb(w.at, 4, 0xff00_0000 | l, 0xff00_0000 | r);
            c.stroke_round_argb(w.at, 4, 1.0, if hot { 0x90ffffff } else { 0x44ffffff });
            // Crisp vector play triangle.
            let tx = w.at[0] as f32 + 72.0;
            let ty = w.at[1] as f32 + (w.at[3] as f32) * 0.5;
            c.triangle_argb([(tx, ty - 7.5), (tx, ty + 7.5), (tx + 12.5, ty)], 0xff00_0000 | INK_DARK);
            c.text("PLAY", [w.at[0] + 20, w.at[1], w.at[2] - 20, w.at[3]], 19, 700, INK_DARK, LINE | DT_CENTER);
        } else if on {
            let (fill, border, fg) = if hot {
                (0xff00_0000 | AMBER, 0xffffffff, INK_DARK)
            } else {
                (0x3400_0000 | AMBER, 0xcc00_0000 | AMBER, AMBER)
            };
            c.round_argb(w.at, 4, fill);
            c.stroke_round_argb(w.at, 4, 1.0, border);
            c.text("WARM FIRST", w.at, 15, 700, fg, LINE | DT_CENTER);
        } else if busy {
            c.round_argb(w.at, 4, 0xff2b1f3f);
            c.stroke_round_argb(w.at, 4, 1.0, HAIRLINE_ARGB);
            c.text("BUSY...", w.at, 17, 700, FAINT, LINE | DT_CENTER);
        } else {
            c.round_argb(w.at, 4, 0xff2b1f3f);
            c.stroke_round_argb(w.at, 4, 1.0, HAIRLINE_ARGB);
            c.text("CHECKING...", w.at, 15, 700, SUBTEXT, LINE | DT_CENTER);
        }
    }
}

fn draw(c: &Canvas, s: &State) {
    let a = assets();
    // Full-bleed Vice City sunset waterfront illustration.
    if a.background != 0 {
        c.image(a.background, [0, 0, WIDTH, HEIGHT]);
    } else {
        c.fill_rect_argb([0, 0, WIDTH, HEIGHT], 0xff00_0000 | NIGHT_RGB);
    }

    match s.tab {
        Tab::Home => draw_home(c, s, a),
        Tab::Graphics | Tab::Performance | Tab::Tools => draw_settings_stage(c, s),
    }

    draw_top_bar(c, s);
    draw_bottom_bar(c, s);

    // Subtle crisp outer border around the frameless window.
    c.stroke_round_argb([0, 0, WIDTH - 1, HEIGHT - 1], 0, 1.0, 0x38ffffff);
}

fn paint(window: HWND) {
    let mut p = PAINTSTRUCT::default();
    // SAFETY: one off-screen painting of our window, blitted once to prevent flicker.
    unsafe {
        let dc = BeginPaint(window, &mut p);
        let (w, h) = (px(WIDTH), px(HEIGHT));
        let memory = CreateCompatibleDC(dc);
        let bitmap = CreateCompatibleBitmap(dc, w, h);
        let old = SelectObject(memory, bitmap);
        let night = CreateSolidBrush(colour(NIGHT_RGB));
        FillRect(memory, &RECT { left: 0, top: 0, right: w, bottom: h }, night);
        DeleteObject(night);
        SetBkMode(memory, TRANSPARENT as i32);
        let mut graphics = null_mut();
        if GdipCreateFromHDC(memory, &mut graphics) == Ok {
            GdipSetSmoothingMode(graphics, SmoothingModeAntiAlias);
            GdipSetInterpolationMode(graphics, InterpolationModeHighQualityBicubic);
            let canvas = Canvas { graphics, dc: memory };
            with(|s| draw(&canvas, s));
            GdipDeleteGraphics(graphics);
        }
        BitBlt(dc, 0, 0, w, h, memory, 0, 0, SRCCOPY);
        SelectObject(memory, old);
        DeleteObject(bitmap);
        DeleteDC(memory);
        EndPaint(window, &p);
    }
}

fn again(window: HWND) {
    // SAFETY: our window.
    unsafe { InvalidateRect(window, null(), 0) };
}

fn sync_edits(window: HWND, tab: Tab) {
    // SAFETY: child EDIT controls of our window; only shown on the tab that hosts them.
    unsafe {
        let exe = GetDlgItem(window, EXE);
        let extra = GetDlgItem(window, EXTRA);
        if !exe.is_null() {
            ShowWindow(exe, if tab == Tab::Tools { SW_SHOW } else { SW_HIDE });
        }
        if !extra.is_null() {
            ShowWindow(extra, if tab == Tab::Performance { SW_SHOW } else { SW_HIDE });
        }
    }
}

fn switch_tab(window: HWND, tab: Tab) {
    let leaving_perf = with(|s| s.tab == Tab::Performance && tab != Tab::Performance).unwrap_or(false);
    let changed = with(|s| {
        if s.tab == tab {
            return false;
        }
        s.tab = tab;
        s.hot = None;
        s.selected = first_inspectable(tab);
        true
    })
    .unwrap_or(false);
    if changed {
        if leaving_perf {
            let typed = text(window, EXTRA).trim().to_owned();
            let extra_changed = with(|s| {
                if s.choices.extra != typed {
                    s.choices.extra = typed;
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
            if extra_changed {
                refresh_cache(window);
            }
        }
        sync_edits(window, tab);
        // SAFETY: return focus to main window so Q/E/Enter/Esc keep working cleanly.
        unsafe { SetFocus(window) };
        again(window);
    }
}

fn text(window: HWND, id: i32) -> String {
    let mut buffer = vec![0u16; 4096];
    // SAFETY: a control of our window, and the buffer's length.
    let n = unsafe { GetWindowTextW(GetDlgItem(window, id), buffer.as_mut_ptr(), buffer.len() as i32) };
    String::from_utf16_lossy(&buffer[..n.max(0) as usize])
}

fn set_text(window: HWND, id: i32, text: &str) {
    // SAFETY: a control of our window, a NUL-terminated text.
    unsafe { SetWindowTextW(GetDlgItem(window, id), wide(text).as_ptr()) };
}

pub(super) fn status(window: HWND, text: &str) {
    with(|s| s.status = text.to_owned());
    again(window);
}

pub(super) fn progress(window: HWND, p: Option<Progress>) {
    with(|s| s.progress = p);
    again(window);
}

pub(super) fn cache_updated(window: HWND, health: CacheHealth) {
    with(|s| s.cache = health);
    again(window);
}

fn refresh_cache(window: HWND) {
    with(|s| s.cache = CacheHealth::Checking);
    again(window);
    probe_cache(window, chosen(window));
}

pub(super) fn say(window: HWND, text: &str) {
    // SAFETY: NUL-terminated texts.
    unsafe { MessageBoxW(window, wide(text).as_ptr(), wide("ReVIctory").as_ptr(), MB_OK | MB_ICONWARNING) };
}

pub(super) fn hide(window: HWND) {
    // SAFETY: our window.
    unsafe { ShowWindow(window, SW_HIDE) };
}

pub(super) fn done(window: HWND, code: u32, job: Job) {
    // SAFETY: a message to our window (gone: not delivered).
    unsafe { PostMessageW(window, DONE, code as WPARAM, job as LPARAM) };
}

/// What the window shows, with what is typed in.
fn chosen(window: HWND) -> Choices {
    let (exe, extra) = (text(window, EXE), text(window, EXTRA));
    with(|s| {
        s.choices.exe = exe.trim().trim_matches('"').to_owned();
        s.choices.extra = extra.trim().to_owned();
        s.choices.clone()
    })
    .unwrap_or_default()
}

fn show(window: HWND, c: Choices) {
    set_text(window, EXE, &c.exe);
    set_text(window, EXTRA, &c.extra);
    with(|s| s.choices = c);
    again(window);
}

fn browse(window: HWND) {
    let mut file = vec![0u16; 1024];
    let filter = wide(&format!("The game ({TITLE})\0{TITLE}\0Programs\0*.exe\0"));
    let mut dialog = OPENFILENAMEW {
        lStructSize: size_of::<OPENFILENAMEW>() as u32,
        hwndOwner: window,
        lpstrFilter: filter.as_ptr(),
        lpstrFile: file.as_mut_ptr(),
        nMaxFile: file.len() as u32,
        Flags: OFN_FILEMUSTEXIST | OFN_HIDEREADONLY | OFN_NOCHANGEDIR,
        ..Default::default()
    };
    // SAFETY: a filled description whose buffers outlive the call.
    if unsafe { GetOpenFileNameW(&mut dialog) } != 0 {
        let n = file.iter().position(|&c| c == 0).unwrap_or(0);
        let picked = String::from_utf16_lossy(&file[..n]);
        set_text(window, EXE, &picked);
        with(|s| {
            s.choices.exe = picked;
            if s.status.starts_with("Choose the game") {
                s.status = "Ready.".to_owned();
            }
        });
        refresh_profiles(window);
        again(window);
    }
}

/// The visible widget at `(x, y)` (96-DPI logical coordinates) for `s`.
fn under(s: &State, x: i32, y: i32) -> Option<usize> {
    WIDGETS.iter().position(|w| {
        if w.what == What::HomePagefile && !(s.pagefile.needs_attention() && Path::new(&s.choices.exe).is_file()) {
            return false;
        }
        if w.what == What::GpuSelect && s.gpu.is_none() {
            return false;
        }
        (w.scope == Scope::Global || w.scope == Scope::Tab(s.tab))
            && (w.at[0]..w.at[0] + w.at[2]).contains(&x)
            && (w.at[1]..w.at[1] + w.at[3]).contains(&y)
    })
}

fn open_pagefile_helper(window: HWND) {
    let info = with(|s| {
        s.pagefile = pagefile::probe();
        s.pagefile.clone()
    });
    let Some(info) = info else { return };
    let msg = pagefile::assist(window, &info);
    let refreshed = pagefile::probe();
    with(|s| {
        s.pagefile = refreshed;
        if let Some(m) = msg {
            s.status = m;
        }
    });
    again(window);
}

fn pressed(window: HWND, n: usize, x: i32, back: bool) {
    let w = &WIDGETS[n];
    if !with(|s| usable(w.what, &s.choices, s.cache, s.progress.is_some())).unwrap_or(false) {
        return;
    }
    match w.kind {
        Kind::Tab => {
            if let Some(tab) = tab_of(w.what) {
                switch_tab(window, tab);
            }
            return;
        }
        Kind::GpuPill => {
            let switched = with(|s| {
                if s.gpus.len() < 2 {
                    return None;
                }
                let cur = s
                    .gpu
                    .as_ref()
                    .and_then(|g| s.gpus.iter().position(|a| a.name == g.name && a.vendor_id == g.vendor_id && a.device_id == g.device_id))
                    .unwrap_or(0);
                let len = s.gpus.len();
                let next_i = if back { (cur + len - 1) % len } else { (cur + 1) % len };
                let next = s.gpus[next_i].clone();
                s.gpu = Some(next.clone());
                s.choices.adapter = next.name.clone();
                s.choices.apply_vendor_defaults(next.vendor);
                let vram_gb = (next.vram_mb + 512) / 1024;
                s.status = if vram_gb > 0 {
                    format!("Selected GPU: {} ({vram_gb} GB) — vendor defaults applied.", next.name)
                } else {
                    format!("Selected GPU: {} — vendor defaults applied.", next.name)
                };
                Some(s.choices.clone())
            })
            .flatten();
            if let Some(c) = switched {
                let _ = keep(&c);
                refresh_cache(window);
                again(window);
            }
            return;
        }
        Kind::WinBtn => {
            // SAFETY: our own window.
            unsafe {
                match w.what {
                    What::Minimize => {
                        ShowWindow(window, SW_MINIMIZE);
                    }
                    What::Close => {
                        PostMessageW(window, WM_CLOSE, 0, 0);
                    }
                    _ => {}
                }
            }
            return;
        }
        Kind::HomePill => {
            if w.what == What::HomePagefile {
                open_pagefile_helper(window);
                return;
            }
            let missing = with(|s| !Path::new(&s.choices.exe).is_file()).unwrap_or(false);
            if missing {
                browse(window);
            } else {
                switch_tab(window, Tab::Graphics);
            }
            return;
        }
        Kind::BottomLink => {
            if with(|s| s.progress.is_some()).unwrap_or(false) {
                return;
            }
            let missing = with(|s| !Path::new(&s.choices.exe).is_file()).unwrap_or(false);
            if missing {
                browse(window);
            } else if with(|s| matches!(s.cache, CacheHealth::Warm(_)) && s.pagefile.needs_attention()).unwrap_or(false) {
                open_pagefile_helper(window);
            } else {
                switch_tab(window, Tab::Tools);
            }
            return;
        }
        Kind::Step => {
            // Clicking the left arrow (`‹`) steps back; clicking the right arrow (`›`) or value steps forward.
            let left_arrow = x >= w.at[0] + w.at[2] - 50 && x < w.at[0] + w.at[2] - 26;
            let back = back || left_arrow;
            let save_now = with(|s| {
                s.selected = Some(n);
                let (all, at) = values_for(w.what, &s.choices, &s.profiles);
                let len = all.len().max(1);
                choose_for(
                    w.what,
                    if back { (at + len - 1) % len } else { (at + 1) % len },
                    &mut s.choices,
                    &s.profiles,
                );
                if w.what == What::SaveProfile {
                    let active = profiles::display_name(&s.choices.save_profile);
                    s.status = format!("Active save profile: {active}");
                    Some(s.choices.clone())
                } else {
                    None
                }
            })
            .flatten();
            if let Some(c) = save_now {
                let _ = keep(&c);
            }
        }
        Kind::Switch => {
            with(|s| {
                s.selected = Some(n);
                if let Some(b) = switch_of(w.what, &mut s.choices) {
                    *b = !*b;
                }
            });
            if matches!(w.what, What::Fast | What::GpuOpt) {
                refresh_cache(window);
            }
        }
        Kind::Button => act(window, w.what),
    }
    again(window);
}

fn open_folder_in_explorer(window: HWND, dir: &Path, label: &str) {
    if let Err(e) = std::fs::create_dir_all(dir) {
        say(window, &format!("Could not create {label} folder {}: {e:#}", dir.display()));
        return;
    }
    let path = dir.to_string_lossy().replace('/', "\\");
    let path = path.strip_prefix(r"\\?\").unwrap_or(&path);
    let verb = wide("open");
    let target = wide(path);
    // SAFETY: STA COM init + standard Win32 ShellExecuteW on an existing directory.
    let rc = unsafe {
        let _ = CoInitializeEx(null(), (COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) as u32);
        ShellExecuteW(window, verb.as_ptr(), target.as_ptr(), null(), null(), SW_SHOWNORMAL) as isize
    };
    if rc > 32 {
        status(window, &format!("Opened {label} folder: {path}"));
        return;
    }
    match std::process::Command::new("explorer.exe").arg(path).spawn() {
        Result::Ok(_) => status(window, &format!("Opened {label} folder: {path}")),
        Err(e) => say(window, &format!("Could not open {label} folder ({path}): ShellExecuteW={rc}, explorer={e}")),
    }
}

fn open_logs_folder(window: HWND) {
    let logs = match home() {
        Result::Ok(h) => h.join("logs"),
        Err(e) => {
            say(window, &format!("Could not locate the logs folder: {e:#}"));
            return;
        }
    };
    open_folder_in_explorer(window, &logs, "logs");
}

fn refresh_profiles(window: HWND) {
    let exe = with(|s| s.choices.exe.clone()).unwrap_or_default();
    let (title_dir, list) = load_save_profiles(&exe);
    with(|s| {
        s.title_data_dir = title_dir;
        // If the previously selected custom profile no longer exists on disk, fall back to Default.
        if !profiles::is_default_name(&s.choices.save_profile)
            && !list.iter().any(|p| p.name.eq_ignore_ascii_case(&s.choices.save_profile))
        {
            s.choices.save_profile.clear();
        }
        s.profiles = list;
    });
    again(window);
}

fn require_title_data_dir(window: HWND) -> Option<PathBuf> {
    refresh_profiles(window);
    let dir = with(|s| s.title_data_dir.clone()).flatten();
    if dir.is_none() {
        say(
            window,
            &format!("Locate {TITLE} first so ReVIctory knows which title's save folder to manage."),
        );
    }
    dir
}

fn create_save_profile(window: HWND, duplicate: bool) {
    let Some(title_dir) = require_title_data_dir(window) else { return };
    let (existing, active_name) = with(|s| {
        let names = s.profiles.iter().map(|p| p.name.clone()).collect::<Vec<_>>();
        let active = profiles::display_name(&s.choices.save_profile);
        (names, active)
    })
    .unwrap_or_else(|| (Vec::new(), profiles::DEFAULT_NAME.to_owned()));

    let (title, subtitle, initial, copy_label, copy_default) = if duplicate {
        let suggested = {
            let base = if active_name.len() + 5 <= profiles::MAX_NAME_LEN {
                format!("{active_name} Copy")
            } else {
                "Profile Copy".to_owned()
            };
            if existing.iter().any(|p| p.eq_ignore_ascii_case(&base)) {
                String::new()
            } else {
                base
            }
        };
        (
            "Duplicate Save Profile",
            format!("Copy all saves from \"{active_name}\" into a new profile:"),
            suggested,
            None,
            true,
        )
    } else {
        (
            "New Save Profile",
            "Create a separate save profile (Default saves stay untouched):".to_owned(),
            String::new(),
            Some(format!("Copy current saves from \"{active_name}\"")),
            false,
        )
    };

    let Some(res) = profile_dialog::prompt(
        window,
        title,
        &subtitle,
        &initial,
        existing,
        copy_label.as_deref(),
        copy_default,
        "Create",
    ) else {
        return;
    };

    let copy_from = (duplicate || res.copy_current).then_some(active_name.as_str());
    match profiles::create(&title_dir, &res.name, copy_from) {
        Result::Ok(created) => {
            let saved = with(|s| {
                s.choices.save_profile = created.name.clone();
                s.status = if copy_from.is_some() {
                    format!("Created \"{}\" (copied from \"{active_name}\").", created.name)
                } else {
                    format!("Created empty save profile \"{}\".", created.name)
                };
                s.choices.clone()
            });
            refresh_profiles(window);
            if let Some(c) = saved {
                let _ = keep(&c);
            }
        }
        Err(e) => say(window, &e),
    }
}

fn rename_save_profile(window: HWND) {
    let Some(title_dir) = require_title_data_dir(window) else { return };
    let (active_name, existing) = with(|s| {
        let active = profiles::display_name(&s.choices.save_profile);
        let others: Vec<String> = s
            .profiles
            .iter()
            .filter(|p| !p.name.eq_ignore_ascii_case(&active))
            .map(|p| p.name.clone())
            .collect();
        (active, others)
    })
    .unwrap_or_else(|| (profiles::DEFAULT_NAME.to_owned(), Vec::new()));

    if profiles::is_default_name(&active_name) {
        say(window, "The Default profile is protected and cannot be renamed.");
        return;
    }

    let subtitle = format!("Enter a new name for save profile \"{active_name}\":");
    let Some(res) = profile_dialog::prompt(
        window,
        "Rename Save Profile",
        &subtitle,
        &active_name,
        existing,
        None,
        false,
        "Rename",
    ) else {
        return;
    };

    if res.name == active_name {
        return;
    }

    match profiles::rename(&title_dir, &active_name, &res.name) {
        Result::Ok(renamed) => {
            let saved = with(|s| {
                s.choices.save_profile = renamed.name.clone();
                s.status = format!("Renamed save profile \"{active_name}\" to \"{}\".", renamed.name);
                s.choices.clone()
            });
            refresh_profiles(window);
            if let Some(c) = saved {
                let _ = keep(&c);
            }
        }
        Err(e) => say(window, &e),
    }
}

fn delete_save_profile(window: HWND) {
    let Some(title_dir) = require_title_data_dir(window) else { return };
    let (active_name, detail) = with(|s| {
        let name = profiles::display_name(&s.choices.save_profile);
        let detail = active_profile(&s.choices, &s.profiles).map(|p| {
            if p.files == 0 {
                "empty".to_owned()
            } else {
                format!("{}, {} files", profiles::format_size(p.bytes), p.files)
            }
        });
        (name, detail.unwrap_or_default())
    })
    .unwrap_or_else(|| (profiles::DEFAULT_NAME.to_owned(), String::new()));

    if profiles::is_default_name(&active_name) {
        say(window, "The Default profile is protected and cannot be deleted.");
        return;
    }

    let prompt = format!(
        "Permanently delete save profile \"{active_name}\" ({detail})?\n\n\
         Your Default saves and all other profiles will not be affected."
    );
    // SAFETY: standard Win32 Yes/No confirmation box over our window.
    let answer = unsafe {
        MessageBoxW(
            window,
            wide(&prompt).as_ptr(),
            wide("Delete Save Profile").as_ptr(),
            MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2,
        )
    };
    if answer != IDYES {
        return;
    }

    match profiles::delete(&title_dir, &active_name) {
        Result::Ok(()) => {
            let saved = with(|s| {
                s.choices.save_profile.clear();
                s.status = format!("Deleted save profile \"{active_name}\". Switched to Default.");
                s.choices.clone()
            });
            refresh_profiles(window);
            if let Some(c) = saved {
                let _ = keep(&c);
            }
        }
        Err(e) => say(window, &e),
    }
}

fn open_profile_folder(window: HWND) {
    let Some(title_dir) = require_title_data_dir(window) else { return };
    let active = with(|s| s.choices.save_profile.clone()).unwrap_or_default();
    let dir = profiles::saves_dir_for(&title_dir, &active);
    let label = format!("{} save profile", profiles::display_name(&active));
    open_folder_in_explorer(window, &dir, &label);
}

fn act(window: HWND, what: What) {
    let jobs = match what {
        What::Browse => return browse(window),
        What::ProfileNew => {
            create_save_profile(window, false);
            return;
        }
        What::ProfileDuplicate => {
            create_save_profile(window, true);
            return;
        }
        What::ProfileRename => {
            rename_save_profile(window);
            return;
        }
        What::ProfileDelete => {
            delete_save_profile(window);
            return;
        }
        What::ProfileFolder => {
            open_profile_folder(window);
            return;
        }
        What::Defaults => {
            let cur = chosen(window);
            let vendor = with(|s| s.gpu.as_ref().map(|g| g.vendor)).flatten();
            show(
                window,
                Choices {
                    exe: cur.exe,
                    adapter: cur.adapter,
                    save_profile: cur.save_profile,
                    ..Choices::default_for(vendor)
                },
            );
            refresh_cache(window);
            return;
        }
        What::Safe => {
            with(|s| {
                let c = &mut s.choices;
                (c.fast, c.stream, c.soft, c.gpu_opt, c.pc_quality, c.inplace) = (false, false, false, false, false, 0);
            });
            refresh_cache(window);
            return;
        }
        What::ToolsLogs => {
            open_logs_folder(window);
            return;
        }
        What::ToolsPagefile => {
            open_pagefile_helper(window);
            return;
        }
        What::Shaders => vec![Job::Shaders],
        What::Warm => vec![Job::Warm],
        What::WarmAll => vec![Job::WarmAll],
        What::Play if with(|s| s.progress.is_some()).unwrap_or(false) => {
            cancel();
            status(window, "Cancelling...");
            return;
        }
        What::Play => {
            let (cache, prepare) = with(|s| (s.cache, s.choices.prepare)).unwrap_or((CacheHealth::Checking, false));
            match cache {
                CacheHealth::Checking => return,
                CacheHealth::Cold | CacheHealth::NeedsWork(_) => warm_jobs_for(cache),
                CacheHealth::Warm(_) if prepare => vec![Job::Shaders, Job::Warm, Job::Play],
                CacheHealth::Warm(_) => vec![Job::Play],
            }
        }
        _ => return,
    };
    let c = chosen(window);
    if !Path::new(&c.exe).is_file() {
        return say(window, &format!("Choose the game's {TITLE} first (or put this program into its folder)."));
    }
    if let Err(e) = keep(&c) {
        say(window, &format!("The settings could not be saved: {e:#}"));
    }
    start(window, jobs, c);
}

unsafe extern "system" fn procedure(window: HWND, message: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    let place = || {
        let dpi = DPI.load(Ordering::Relaxed) as i32;
        let [x, y] = [l & 0xffff, l >> 16 & 0xffff].map(|v| i32::from(v as u16 as i16) * 96 / dpi);
        (x, y)
    };
    match message {
        WM_PAINT => {
            paint(window);
            0
        }
        WM_ERASEBKGND => 1,
        WM_MOUSEMOVE => {
            let (x, y) = place();
            let now = with(|s| under(s, x, y)).flatten();
            let changed = with(|s| {
                let prev = std::mem::replace(&mut s.hot, now);
                if let Some(i) = now
                    && WIDGETS[i].scope == Scope::Tab(s.tab)
                    && matches!(WIDGETS[i].kind, Kind::Step | Kind::Switch | Kind::Button)
                {
                    s.selected = Some(i);
                }
                prev != now
            })
            .unwrap_or(false);
            if changed {
                again(window);
            }
            let mut track = TRACKMOUSEEVENT {
                cbSize: size_of::<TRACKMOUSEEVENT>() as u32,
                dwFlags: TME_LEAVE,
                hwndTrack: window,
                dwHoverTime: 0,
            };
            // SAFETY: a filled description of our window.
            unsafe { TrackMouseEvent(&mut track) };
            0
        }
        MOUSE_LEAVE => {
            with(|s| s.hot = None);
            again(window);
            0
        }
        WM_LBUTTONDOWN | WM_LBUTTONDBLCLK | WM_RBUTTONDOWN => {
            let (x, y) = place();
            // SAFETY: our window.
            unsafe { SetFocus(window) };
            let hit = with(|s| under(s, x, y)).flatten();
            if let Some(n) = hit {
                let back = message == WM_RBUTTONDOWN;
                if !back || matches!(WIDGETS[n].kind, Kind::Step | Kind::GpuPill) {
                    pressed(window, n, x, back);
                }
            } else if message == WM_LBUTTONDOWN && y < TOP_H {
                // Drag the frameless launcher by any empty region of the top bar.
                // SAFETY: standard Win32 title-bar drag initiation for our window.
                unsafe {
                    ReleaseCapture();
                    SendMessageW(window, WM_NCLBUTTONDOWN, HTCAPTION as WPARAM, 0);
                }
            }
            0
        }
        WM_SETCURSOR if (l & 0xffff) as u32 == HTCLIENT => {
            if w as HWND != window {
                // SAFETY: let child EDIT controls keep their I-beam cursor.
                return unsafe { DefWindowProcW(window, message, w, l) };
            }
            let mut at = POINT::default();
            // SAFETY: pointer position in our window's client space.
            let hand = unsafe {
                GetCursorPos(&mut at);
                ScreenToClient(window, &mut at);
                let dpi = DPI.load(Ordering::Relaxed) as i32;
                let (cx, cy) = (at.x * 96 / dpi, at.y * 96 / dpi);
                with(|s| {
                    under(s, cx, cy).is_some_and(|n| {
                        let w = &WIDGETS[n];
                        if w.what == What::StatusArea && s.progress.is_some() {
                            return false;
                        }
                        if w.what == What::GpuSelect && s.gpus.len() < 2 {
                            return false;
                        }
                        usable(w.what, &s.choices, s.cache, s.progress.is_some())
                    })
                })
                .unwrap_or(false)
            };
            // SAFETY: a standard system cursor.
            unsafe { SetCursor(LoadCursorW(null_mut(), if hand { IDC_HAND } else { IDC_ARROW })) };
            1
        }
        WM_CTLCOLOREDIT => {
            static BRUSH: OnceLock<usize> = OnceLock::new();
            // SAFETY: the edit's own device context; a brush for the process's life.
            unsafe {
                SetTextColor(w as HDC, colour(INK));
                SetBkColor(w as HDC, colour(FIELD_RGB));
                *BRUSH.get_or_init(|| CreateSolidBrush(colour(FIELD_RGB)) as usize) as LRESULT
            }
        }
        WM_COMMAND if (w >> 16) as u32 == EN_CHANGE => {
            // Keep bottom bar status and save profile discovery live as the user edits the game path.
            let id = (w & 0xffff) as i32;
            if id == EXE {
                let exe = text(window, EXE);
                with(|s| s.choices.exe = exe.trim().trim_matches('"').to_owned());
                refresh_profiles(window);
            }
            0
        }
        WM_KEYDOWN if w == usize::from(VK_RETURN) => {
            if !BUSY.load(Ordering::Acquire) {
                act(window, What::Play);
            }
            0
        }
        WM_KEYDOWN if w == usize::from(VK_ESCAPE) => {
            let on_home = with(|s| s.tab == Tab::Home).unwrap_or(true);
            if on_home {
                // SAFETY: a message to our window.
                unsafe { PostMessageW(window, WM_CLOSE, 0, 0) };
            } else {
                switch_tab(window, Tab::Home);
            }
            0
        }
        WM_KEYDOWN if w == usize::from(b'Q') || w == usize::from(b'E') => {
            if let Some(cur) = with(|s| s.tab) {
                switch_tab(window, if w == usize::from(b'Q') { cur.prev() } else { cur.next() });
            }
            0
        }
        DONE => {
            let (code, play) = (w as u32, l == Job::Play as LPARAM);
            show(window, kept());
            refresh_profiles(window);
            refresh_cache(window);
            // SAFETY: our window.
            unsafe {
                ShowWindow(window, SW_SHOW);
                SetForegroundWindow(window);
            }
            match code {
                0 => status(window, if play { "The game has ended." } else { "Done." }),
                CANCELLED_CODE => status(window, "Cancelled."),
                u32::MAX => status(window, "Not started."),
                _ => status(window, &format!("Ended with {code:#010X}. Check logs: launcher-output.txt and the newest play log.")),
            }
            0
        }
        WM_CLOSE => {
            if BUSY.load(Ordering::Acquire) {
                let msg = if with(|s| s.progress.is_some()).unwrap_or(false) {
                    "A shader or pipeline build is running. Click CANCEL first, or wait for it to finish."
                } else {
                    "Wait until what is running has ended (or close its window)."
                };
                say(window, msg);
                return 0;
            }
            let _ = keep(&chosen(window));
            // SAFETY: our window.
            unsafe { DestroyWindow(window) };
            0
        }
        WM_DESTROY => {
            // SAFETY: ends this thread's message loop.
            unsafe { PostQuitMessage(0) };
            0
        }
        // SAFETY: as the system called us.
        _ => unsafe { DefWindowProcW(window, message, w, l) },
    }
}

/// The two editable fields (shown only on the tab that owns them).
fn edits(window: HWND) {
    for (id, [x, y, w, h], size, hint) in [
        (EXE, [54, 93, 494, 18], 14, "game_scarlett_master.exe"),
        (EXTRA, [54, 456, 616, 18], 13, "VICTORY_NAME=value; VICTORY_OTHER=value"),
    ] {
        // SAFETY: a control in our window, with a font for the process's life.
        unsafe {
            let edit = CreateWindowExW(
                0,
                wide("EDIT").as_ptr(),
                wide("").as_ptr(),
                WS_CHILD | WS_TABSTOP | ES_AUTOHSCROLL as u32,
                px(x),
                px(y),
                px(w),
                px(h),
                window,
                id as usize as _,
                GetModuleHandleW(null()),
                null(),
            );
            let font = CreateFontW(-px(size), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, wide("Segoe UI").as_ptr());
            SendMessageW(edit, WM_SETFONT, font as usize, 1);
            SendMessageW(edit, EM_SETCUEBANNER, 1, wide(hint).as_ptr() as isize);
            EnableWindow(edit, 1);
        }
    }
}

/// Shows the launcher until it is closed.
pub(super) fn run() -> Result<()> {
    let mut processes = [0u32; 4];
    let mut token = 0;
    let startup = GdiplusStartupInput { GdiplusVersion: 1, ..Default::default() };
    // SAFETY: a buffer of that length. Started from Explorer the console is
    // ours alone, and not needed. GDI+ for the life of the process.
    unsafe {
        if GetConsoleProcessList(processes.as_mut_ptr(), processes.len() as u32) == 1 {
            FreeConsole();
        }
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_SYSTEM_AWARE);
        DPI.store(GetDpiForSystem().max(96), Ordering::Relaxed);
        anyhow::ensure!(GdiplusStartup(&mut token, &startup, null_mut()) == Ok, "GDI+ could not be started");
    }
    let mut first = kept();
    let (title_data_dir, profiles) = load_save_profiles(&first.exe);
    if !profiles::is_default_name(&first.save_profile)
        && !profiles.iter().any(|p| p.name.eq_ignore_ascii_case(&first.save_profile))
    {
        first.save_profile.clear();
    }
    let gpus = detected_gpus().to_vec();
    let gpu = selected_gpu(&first.adapter);
    let pf = pagefile::probe();
    let ready = if first.exe.is_empty() { "Choose the game's executable to begin." } else { "Ready." };
    *STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(State {
        choices: first.clone(),
        tab: Tab::Home,
        hot: None,
        selected: None,
        status: ready.to_owned(),
        cache: CacheHealth::Checking,
        progress: None,
        gpu,
        gpus,
        pagefile: pf,
        title_data_dir,
        profiles,
    });
    let class = wide("ReVIctoryLauncher");
    // SAFETY: a window class and frameless launcher window; messages are handled on this thread.
    unsafe {
        let instance = GetModuleHandleW(null());
        let description = WNDCLASSW {
            style: CS_DBLCLKS | CS_DROPSHADOW,
            lpfnWndProc: Some(procedure),
            hInstance: instance,
            lpszClassName: class.as_ptr(),
            ..Default::default()
        };
        anyhow::ensure!(RegisterClassW(&description) != 0, "the launcher's window class was refused");
        let style = WS_POPUP | WS_MINIMIZEBOX | WS_SYSMENU | WS_CLIPCHILDREN;
        let (w, h) = (px(WIDTH), px(HEIGHT));
        let x = (GetSystemMetrics(SM_CXSCREEN) - w) / 2;
        let y = (GetSystemMetrics(SM_CYSCREEN) - h) / 2;
        let name = wide("ReVIctory");
        let window =
            CreateWindowExW(0, class.as_ptr(), name.as_ptr(), style, x, y, w, h, null_mut(), null_mut(), instance, null());
        anyhow::ensure!(!window.is_null(), "the launcher's window could not be made");
        // Windows 11 rounded corners + dark dusk-plum border.
        let corner_round = 2i32; // DWMWCP_ROUND
        let border = colour(0x4a2968);
        DwmSetWindowAttribute(window, 33, (&raw const corner_round).cast(), 4);
        DwmSetWindowAttribute(window, 34, (&raw const border).cast(), 4);
        edits(window);
        sync_edits(window, Tab::Home);
        show(window, first);
        refresh_cache(window);
        ShowWindow(window, SW_SHOW);
        let mut message = MSG::default();
        while GetMessageW(&mut message, null_mut(), 0, 0) > 0 {
            // Return and Escape in a text field go to the window; Q/E stay free for typing.
            if message.message == WM_KEYDOWN
                && message.hwnd != window
                && (message.wParam == usize::from(VK_RETURN) || message.wParam == usize::from(VK_ESCAPE))
            {
                SendMessageW(window, WM_KEYDOWN, message.wParam, message.lParam);
                continue;
            }
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
    Result::Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_lies_over_anything_else_or_outside() {
        let exe = std::env::current_exe().unwrap().to_string_lossy().into_owned();
        let low_pf = PagefileInfo {
            live_mb: 8_192,
            phys_mb: 32_768,
            configured_initial_mb: 0,
            configured_max_mb: 0,
            system_managed: true,
            drive: "C:".into(),
            free_mb: 120_000,
        };
        for tab in Tab::ALL {
            let state = State {
                choices: Choices { exe: exe.clone(), ..Choices::default() },
                tab,
                hot: None,
                selected: None,
                status: "Ready.".into(),
                cache: CacheHealth::Checking,
                progress: None,
                gpu: Some(AdapterInfo {
                    vendor: GpuVendor::Nvidia,
                    vendor_id: 0x10de,
                    device_id: 0x2783,
                    name: "NVIDIA GeForce RTX 4070 SUPER".into(),
                    vram_mb: 12288,
                }),
                gpus: Vec::new(),
                pagefile: low_pf.clone(),
                title_data_dir: None,
                profiles: Vec::new(),
            };
            let visible: Vec<(usize, &Widget)> = WIDGETS
                .iter()
                .enumerate()
                .filter(|(_, w)| w.scope == Scope::Global || w.scope == Scope::Tab(tab))
                .collect();
            for (pos, &(n, a)) in visible.iter().enumerate() {
                let [x, y, w, h] = a.at;
                assert!(x >= 0 && y >= 0 && x + w <= WIDTH && y + h <= HEIGHT, "{tab:?} {:?}", a.what);
                for &(_, b) in &visible[pos + 1..] {
                    let apart = x + w <= b.at[0]
                        || b.at[0] + b.at[2] <= x
                        || y + h <= b.at[1]
                        || b.at[1] + b.at[3] <= y;
                    assert!(apart, "{tab:?}: {:?} and {:?}", a.what, b.what);
                }
                assert_eq!(under(&state, x + w / 2, y + h / 2), Some(n), "{tab:?} {:?}", a.what);
            }
        }
    }

    #[test]
    fn values_are_gone_through() {
        let mut c = Choices::default();
        for what in [
            What::Fsr,
            What::FsrVersion,
            What::FramegenVersion,
            What::Resolution,
            What::Cap,
            What::Console,
            What::Inplace,
            What::Threads,
        ] {
            let all = values(what, &c).0.len();
            for at in 0..all {
                choose(what, at, &mut c);
                assert_eq!(values(what, &c).1, at, "{what:?}");
            }
        }
        // Selecting an ultrawide preset turns on the Hor+ ultrawide patch automatically;
        // returning to default 4K (index 0) turns it back off.
        let uw_idx = OUTPUT_RESOLUTIONS.iter().position(|(k, _)| *k == "3440x1440").unwrap();
        choose(What::Resolution, uw_idx, &mut c);
        assert!(c.ultrawide);
        choose(What::Resolution, 0, &mut c);
        assert!(!c.ultrawide);
        // Custom resolution written manually is shown cleanly.
        c.output = "3000x2000".into();
        assert_eq!(values(What::Resolution, &c).0.last().unwrap(), "3000x2000 (Custom)");
        // One of the menu's own is shown, and left by the next press.
        c.cap = "20.000".into();
        assert_eq!(values(What::Cap, &c).0.last().unwrap(), "50 fps");
    }

    #[test]
    fn play_requires_warm_cache_unless_cancelling() {
        let c = Choices::default();
        let warm = CacheHealth::Warm(crate::launcher::CacheCounts {
            shaders_fresh: true,
            shaders_any: true,
            shaders_count: 15_000,
            used_total: 2_100,
            used_missing: 0,
            known_total: 84_000,
            known_missing: 81_900,
        });
        let warm_only = CacheHealth::NeedsWork(crate::launcher::CacheCounts {
            shaders_fresh: true,
            shaders_any: true,
            shaders_count: 15_000,
            used_total: 2_100,
            used_missing: 120,
            known_total: 84_000,
            known_missing: 82_020,
        });
        let stale_both = CacheHealth::NeedsWork(crate::launcher::CacheCounts {
            shaders_fresh: false,
            shaders_any: true,
            shaders_count: 0,
            used_total: 2_100,
            used_missing: 2_100,
            known_total: 84_000,
            known_missing: 84_000,
        });
        assert!(!usable(What::Play, &c, CacheHealth::Checking, false));
        assert!(usable(What::Play, &c, CacheHealth::Cold, false));
        assert!(usable(What::Play, &c, warm_only, false));
        assert!(usable(What::Play, &c, warm, false));
        assert!(usable(What::Play, &c, CacheHealth::Checking, true));
        assert_eq!(warm_jobs_for(CacheHealth::Cold), vec![Job::Shaders, Job::Warm]);
        assert_eq!(warm_jobs_for(stale_both), vec![Job::Shaders, Job::Warm]);
        assert_eq!(warm_jobs_for(warm_only), vec![Job::Warm]);
        assert!(warm_jobs_for(warm).is_empty());
    }

    #[test]
    fn embedded_assets_decode_and_tabs_render() {
        let mut token = 0;
        let startup = GdiplusStartupInput { GdiplusVersion: 1, ..Default::default() };
        // SAFETY: initialize GDI+ for headless bitmap verification.
        unsafe {
            assert_eq!(GdiplusStartup(&mut token, &startup, null_mut()), Ok);
        }
        let a = assets();
        assert_ne!(a.background, 0, "embedded background JPEG did not decode");
        assert_ne!(a.logo, 0, "embedded ReVIctory logo PNG did not decode");
        assert!(a.logo_w > 200 && a.logo_h > 100);

        let dump_dir = std::env::var_os("VICTORY_LAUNCHER_SHOTS").map(std::path::PathBuf::from);
        let sample = Choices {
            exe: r"C:\Games\GTA6\game_scarlett_master.exe".into(),
            fsr: 1,
            fsr4: true,
            framegen: true,
            cap: "16.667".into(),
            ..Choices::default()
        };

        let amd_gpu = Some(AdapterInfo {
            vendor: GpuVendor::Amd,
            vendor_id: 0x1002,
            device_id: 0,
            name: "AMD Radeon RX 9070 XT".into(),
            vram_mb: 16384,
        });
        let nv_gpu = Some(AdapterInfo {
            vendor: GpuVendor::Nvidia,
            vendor_id: 0x10de,
            device_id: 0,
            name: "NVIDIA GeForce RTX 4070".into(),
            vram_mb: 12288,
        });

        let pf_ok = PagefileInfo {
            live_mb: 32_768,
            phys_mb: 32_768,
            configured_initial_mb: 32_768,
            configured_max_mb: 49_152,
            system_managed: false,
            drive: "C:".into(),
            free_mb: 120_000,
        };
        let pf_low = PagefileInfo {
            live_mb: 8_192,
            phys_mb: 32_768,
            configured_initial_mb: 0,
            configured_max_mb: 0,
            system_managed: true,
            drive: "C:".into(),
            free_mb: 120_000,
        };

        let sample_profiles = vec![
            ProfileInfo {
                name: "Default".into(),
                gamertag: "Player".into(),
                is_default: true,
                saves_dir: PathBuf::from(r"C:\Data\7952987A\saves"),
                bytes: 14_800_000,
                files: 18,
                modified_secs: None,
            },
            ProfileInfo {
                name: "Testing".into(),
                gamertag: "Testing".into(),
                is_default: false,
                saves_dir: PathBuf::from(r"C:\Data\7952987A\save-profiles\Testing"),
                bytes: 0,
                files: 0,
                modified_secs: None,
            },
        ];

        for tab in Tab::ALL {
            let state = State {
                choices: sample.clone(),
                tab,
                hot: None,
                selected: first_inspectable(tab),
                status: "Ready.".into(),
                cache: CacheHealth::Warm(crate::launcher::CacheCounts {
                    shaders_fresh: true,
                    shaders_any: true,
                    shaders_count: 15_000,
                    used_total: 2_100,
                    used_missing: 0,
                    known_total: 84_000,
                    known_missing: 81_900,
                }),
                progress: None,
                gpu: amd_gpu.clone(),
                gpus: vec![amd_gpu.clone().unwrap(), nv_gpu.clone().unwrap()],
                pagefile: pf_ok.clone(),
                title_data_dir: Some(PathBuf::from(r"C:\Data\7952987A")),
                profiles: sample_profiles.clone(),
            };
            // SAFETY: render into a 32-bit DIB section via our exact `draw()` path.
            unsafe {
                let screen = GetDC(null_mut());
                let dc = CreateCompatibleDC(screen);
                let bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: WIDTH,
                        biHeight: -HEIGHT,
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let mut bits: *mut c_void = null_mut();
                let dib = CreateDIBSection(dc, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
                assert!(!dib.is_null() && !bits.is_null());
                let old = SelectObject(dc, dib);
                SetBkMode(dc, TRANSPARENT as i32);
                let mut graphics = null_mut();
                assert_eq!(GdipCreateFromHDC(dc, &mut graphics), Ok);
                GdipSetSmoothingMode(graphics, SmoothingModeAntiAlias);
                GdipSetInterpolationMode(graphics, InterpolationModeHighQualityBicubic);
                let canvas = Canvas { graphics, dc };
                draw(&canvas, &state);
                GdipDeleteGraphics(graphics);
                GdiFlush();

                if let Some(dir) = &dump_dir {
                    let _ = std::fs::create_dir_all(dir);
                    let len = (WIDTH * HEIGHT * 4) as usize;
                    let raw = std::slice::from_raw_parts(bits as *const u8, len);
                    let name = format!("{tab:?}.bgra").to_ascii_lowercase();
                    let _ = std::fs::write(dir.join(name), raw);
                }

                SelectObject(dc, old);
                DeleteObject(dib);
                DeleteDC(dc);
                ReleaseDC(null_mut(), screen);
            }
        }

        // Also exercise the stale-cache alert, low-pagefile alert + inspector, NVIDIA GPU badge/inspector, and live progress bar + CANCEL button paths.
        for (extra_i, extra_state) in [
            State {
                choices: sample.clone(),
                tab: Tab::Tools,
                hot: None,
                selected: WIDGETS.iter().position(|w| w.what == What::ToolsPagefile),
                status: "Ready.".into(),
                cache: CacheHealth::NeedsWork(crate::launcher::CacheCounts {
                    shaders_fresh: false,
                    shaders_any: true,
                    shaders_count: 0,
                    used_total: 2_100,
                    used_missing: 1_842,
                    known_total: 84_000,
                    known_missing: 84_000,
                }),
                progress: None,
                gpu: amd_gpu.clone(),
                gpus: Vec::new(),
                pagefile: pf_low.clone(),
                title_data_dir: None,
                profiles: sample_profiles.clone(),
            },
            State {
                choices: Choices {
                    exe: std::env::current_exe().unwrap().to_string_lossy().into_owned(),
                    save_profile: "Testing".into(),
                    ..sample.clone()
                },
                tab: Tab::Home,
                hot: None,
                selected: None,
                status: "Ready.".into(),
                cache: CacheHealth::Warm(crate::launcher::CacheCounts {
                    shaders_fresh: true,
                    shaders_any: true,
                    shaders_count: 15_000,
                    used_total: 2_100,
                    used_missing: 0,
                    known_total: 84_000,
                    known_missing: 81_900,
                }),
                progress: None,
                gpu: amd_gpu,
                gpus: Vec::new(),
                pagefile: pf_low,
                title_data_dir: None,
                profiles: sample_profiles.clone(),
            },
            State {
                choices: Choices {
                    exe: sample.exe.clone(),
                    ..Choices::default_for(Some(GpuVendor::Nvidia))
                },
                tab: Tab::Home,
                hot: None,
                selected: None,
                status: "Ready.".into(),
                cache: CacheHealth::Cold,
                progress: None,
                gpu: nv_gpu.clone(),
                gpus: vec![nv_gpu.clone().unwrap()],
                pagefile: pf_ok.clone(),
                title_data_dir: None,
                profiles: sample_profiles.clone(),
            },
            State {
                choices: Choices {
                    exe: sample.exe.clone(),
                    ..Choices::default_for(Some(GpuVendor::Nvidia))
                },
                tab: Tab::Performance,
                hot: None,
                selected: first_inspectable(Tab::Performance),
                status: "Ready.".into(),
                cache: CacheHealth::Warm(crate::launcher::CacheCounts {
                    shaders_fresh: true,
                    shaders_any: true,
                    shaders_count: 15_000,
                    used_total: 2_100,
                    used_missing: 0,
                    known_total: 84_000,
                    known_missing: 81_900,
                }),
                progress: None,
                gpu: nv_gpu.clone(),
                gpus: vec![nv_gpu.clone().unwrap()],
                pagefile: pf_ok.clone(),
                title_data_dir: None,
                profiles: sample_profiles.clone(),
            },
            State {
                choices: Choices {
                    exe: sample.exe.clone(),
                    fsr: 1,
                    framegen: true,
                    ..Choices::default_for(Some(GpuVendor::Nvidia))
                },
                tab: Tab::Graphics,
                hot: None,
                selected: WIDGETS.iter().position(|w| w.what == What::FramegenVersion),
                status: "Ready.".into(),
                cache: CacheHealth::Warm(crate::launcher::CacheCounts {
                    shaders_fresh: true,
                    shaders_any: true,
                    shaders_count: 15_000,
                    used_total: 2_100,
                    used_missing: 0,
                    known_total: 84_000,
                    known_missing: 81_900,
                }),
                progress: None,
                gpu: nv_gpu.clone(),
                gpus: vec![nv_gpu.clone().unwrap()],
                pagefile: pf_ok.clone(),
                title_data_dir: None,
                profiles: sample_profiles.clone(),
            },
            State {
                choices: sample,
                tab: Tab::Home,
                hot: None,
                selected: None,
                status: "Warming the pipelines you have used ...".into(),
                cache: CacheHealth::Checking,
                progress: Some(Progress {
                    step: 2,
                    steps: 2,
                    title: "Warming the pipelines you have used".into(),
                    done: 1_280,
                    total: 2_000,
                    detail: "1,280 / 2,000  \u{00b7}  420 cached, 860 compiled  \u{00b7}  14s".into(),
                }),
                gpu: nv_gpu,
                gpus: Vec::new(),
                pagefile: pf_ok,
                title_data_dir: None,
                profiles: sample_profiles,
            },
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: headless 32-bit DIB render of the extra UI states.
            unsafe {
                let screen = GetDC(null_mut());
                let dc = CreateCompatibleDC(screen);
                let bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: WIDTH,
                        biHeight: -HEIGHT,
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let mut bits: *mut c_void = null_mut();
                let dib = CreateDIBSection(dc, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
                assert!(!dib.is_null() && !bits.is_null());
                let old = SelectObject(dc, dib);
                SetBkMode(dc, TRANSPARENT as i32);
                let mut graphics = null_mut();
                assert_eq!(GdipCreateFromHDC(dc, &mut graphics), Ok);
                GdipSetSmoothingMode(graphics, SmoothingModeAntiAlias);
                GdipSetInterpolationMode(graphics, InterpolationModeHighQualityBicubic);
                let canvas = Canvas { graphics, dc };
                draw(&canvas, &extra_state);
                GdipDeleteGraphics(graphics);
                GdiFlush();
                if let Some(dir) = &dump_dir {
                    let _ = std::fs::create_dir_all(dir);
                    let len = (WIDTH * HEIGHT * 4) as usize;
                    let raw = std::slice::from_raw_parts(bits as *const u8, len);
                    let _ = std::fs::write(dir.join(format!("extra_{extra_i}.bgra")), raw);
                }
                SelectObject(dc, old);
                DeleteObject(dib);
                DeleteDC(dc);
                ReleaseDC(null_mut(), screen);
            }
        }
    }
}
