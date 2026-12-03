//! Live translucent rounded-corner TrueType statistics HUD (`VICTORY_PANEL=1` or
//! `VICTORY_PANEL=compact` or `fps`).
//!
//! Hotkeys (only while the game window has focus):
//! - `F3` (tap): hide / show.
//! - `Shift+F3`: next mode: full, compact, fps (just the frame rate).
//! - `F3` held + arrow key: move to the corner in that direction (no wrap-around,
//!   and back there from a place `F4` set).
//! - `F3` held + `+`/`=` or `-` (main row or keypad): one size step up or down
//!   (one pixel of character width: about 7-12 %, the same on both axes).
//! - `F3` held + `0`: back to the default scale (`VICTORY_PANEL_SCALE`, else 1).
//! - `F4` held + arrow key: move the panel anywhere in the window (a hundredth
//!   of it per press, repeating while held); the first move leaves the corner
//!   it was drawn in. It stays inside the window.
//! - `F4` held + `+`/`-`: the same size steps.
//! - `F4` held + `0`: back to the default size, in its corner.
//! - `F4` tapped: edit mode, off by default. The panel is framed and its four
//!   corners bracketed in cyan, and the cursor over it says what a drag does.
//! - Dragging the panel bends it like jelly, as KDE's wobbly windows do: a
//!   cloth over the panel springs after the cursor and settles when the panel
//!   is let go. It is a little see-through until then.
//!   `VICTORY_PANEL_WOBBLE=0` (or `off`) keeps it rigid.
//! - Mouse: a left drag on the panel's body moves it anywhere in the window
//!   (as `F4`'s arrows do); a drag on any of its four corners resizes it, both
//!   axes together so the text keeps its shape, and the corner opposite the
//!   one dragged stands still. This needs no key. `F3` + an arrow takes it
//!   back to a corner.
//! - While edit mode is on, oneko's cat (its own sprites) runs around the
//!   whole window after the cursor, sits to wash and scratch when it stops,
//!   and curls up asleep.
//!
//! With `VICTORY_MENU=1` (off by default) `F1` opens a settings menu over the
//! panel's place: Up/Down select, Left/Right change, Delete clears, `F1` or
//! Esc closes. It edits the README's `run.conf` settings, saved at once to
//! `VICTORY_MENU_FILE` (`run.sh` sources it after `run.conf`); they apply at
//! the next start. The game still receives the keys while the menu is open.
//!
//! Renders real anti-aliased monospace TrueType text (`DejaVu Sans Mono` via GDI
//! into a 32-bit memory DIB) and alpha-blends it onto the swapchain backbuffer
//! (in a corner, or anywhere `F4` puts it) with an analytical SDF rounded
//! rectangle, hairline border, and
//! smoked-glass translucent backdrop (~76% opacity). Every text slot is
//! measured: a value that would not fit is drawn tighter instead of cut.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicU8, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Gdi::*;
use windows::core::{PCSTR, PCWSTR, s, w};
use windows_sys::Win32::Foundation::FILETIME;
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes};
use windows::Win32::UI::WindowsAndMessaging::{
    GetClientRect, GetCursorPos, HTCLIENT, PostMessageW, WM_MOUSEMOVE, WM_SETCURSOR,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_ADD, VK_DELETE, VK_DOWN, VK_ESCAPE, VK_F1, VK_F3, VK_F4, VK_LBUTTON, VK_RETURN, VK_LEFT, VK_NUMPAD0, VK_OEM_MINUS,
    VK_OEM_PLUS, VK_RIGHT, VK_SHIFT, VK_SUBTRACT, VK_UP,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::neko;
use super::{Host, HostList, transition};
use victory_core::{menu, panel_edit};

const EVERY: Duration = Duration::from_millis(250);
/// How see-through the panel is while a drag holds it.
const DRAG_FADE: f32 = 0.62;
/// KWin's wobbly windows: a 4 x 4 grid of points over the panel, each pulled
/// toward the neighbours it belongs beside and, while a drag holds one, toward
/// that point's place. Every step, every point is pulled, gains speed from the
/// pull, and moves by that speed; letting go leaves the cloth to spring itself
/// flat. `STIFFNESS` is the pull, `DRAG` how much speed survives a step, `MOVE`
/// how far a step's speed carries a point. KWin's own cloth is 0.16, 0.50 and
/// 0.25; a softer pull and a slower fade of the swing (0.09, 0.65) take about
/// twice as long to settle, and bend a little deeper while dragged.
const WOBBLE_STIFFNESS: f32 = 0.09;
const WOBBLE_DRAG: f32 = 0.65;
const WOBBLE_MOVE: f32 = 0.25;
/// Let go, the cloth is eased home instead of sprung: this much of the pull and
/// of the memory of its speed, so it glides flat without overshooting.
const WOBBLE_RELAX_PULL: f32 = 0.50;
const WOBBLE_RELAX_DRAG: f32 = 0.60;
/// KWin steps the cloth every 10 ms whatever the frame rate, and in
/// milliseconds, so its numbers carry over as they are.
const WOBBLE_STEP: f32 = 10.0;
/// The most speed and pull a point may have, as KWin caps them.
const WOBBLE_MAX: f32 = 1000.0;
/// KWin calls the cloth settled below these sums of pull and speed.
const WOBBLE_STOP_ACC: f32 = 5.0;
const WOBBLE_STOP_VEL: f32 = 0.5;
/// The cloth's points per side, as KWin's own grid.
const GRID: usize = 4;
const POINTS: usize = GRID * GRID;
/// The eight points around a point, as `(across, down)`.
const NEIGHBOURS: [(i32, i32); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];
/// Edges of the panel that a resize leaves where they are, so only the edge
/// dragged bends.
const FREEZE_TOP: u8 = 1;
const FREEZE_BOTTOM: u8 = 2;
const FREEZE_LEFT: u8 = 4;
const FREEZE_RIGHT: u8 = 8;
/// The panel's mesh: the cells the vertex shader splits it into, so the cloth
/// can bend it. These are the shader's `NX` and `NY`.
const MESH_X: u32 = 16;
const MESH_Y: u32 = 10;
const GRAPH_BARS: usize = 110;
const WINDOW_SAMPLES: usize = 240;
const HITCH_MS: f64 = 80.0;
const UPLOADS: usize = 4;

const MODE_HIDDEN: u8 = 0;
const MODE_FULL: u8 = 1;
const MODE_COMPACT: u8 = 2;
/// The settings menu (`VICTORY_MENU=1`, `F1`): drawn instead of the panel.
const MODE_MENU: u8 = 3;
/// Just the frame rate.
const MODE_FPS: u8 = 4;
const FPS_SIZE: (u32, u32) = (150, 30);
/// Width in units, and the most setting rows shown at once (more scroll).
const MENU_WIDE: u32 = 660;
const MENU_ROWS: usize = 22;
/// Units: the title, a row, and the description and footer below the rows.
const MENU_HEAD: u32 = 28;
const MENU_ROW: u32 = 15;
const MENU_FOOT: u32 = 62;

/// The character width in pixels that fits the menu in the window: about
/// 62% of its height and 72% of its width, never under the panel's own size.
fn menu_advance(width: u32, height: u32, rows: usize) -> i32 {
    let (wide, tall) = menu_size(rows);
    let by_height = height as f64 * 0.62 * 6.0 / f64::from(tall);
    let by_width = width as f64 * 0.72 * 6.0 / f64::from(wide);
    (by_height.min(by_width).round() as i32).clamp(base_advance(height), ADVANCE_MAX)
}

/// The menu's size in units for `rows` settings.
fn menu_size(rows: usize) -> (u32, u32) {
    (MENU_WIDE, MENU_HEAD + MENU_ROW * rows.min(MENU_ROWS) as u32 + MENU_FOOT)
}

/// Layout size in units. One unit is a sixth of a regular-font character's
/// width on both axes, so the panel always scales evenly.
const FULL_SIZE: (u32, u32) = (660, 216);
const COMPACT_SIZE: (u32, u32) = (420, 66);
/// Gap to both screen edges of whichever corner the panel sits in.
const MARGIN: i32 = 12;
/// Character width in pixels, the panel's size, from smallest to largest.
const ADVANCE_MIN: i32 = 5;
const ADVANCE_MAX: i32 = 48;
/// Presents a replaced HUD's resources are kept for before release, so no
/// in-flight command list still reads them.
const RETIRE_AFTER: u32 = 64;
/// A held `F4` arrow moves again this soon, like a keyboard's own repeat.
const MOVE_REPEAT: Duration = Duration::from_millis(40);

const CORNER_RIGHT: u8 = 1;
const CORNER_BOTTOM: u8 = 2;

const BG_R: u8 = 14;
const BG_G: u8 = 16;
const BG_B: u8 = 22;

const SHADER_SRC: &str = r#"
#define RS "RootConstants(num32BitConstants=40, b0, visibility=SHADER_VISIBILITY_ALL), DescriptorTable(SRV(t0, numDescriptors=1), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Size : register(b0) {
    float4 panel;   // size in pixels, character scale, fade (1 as built, less while dragged)
    float4 window;  // the panel's place in the window, and the window's size, in pixels
    float4 grid[8]; // the cloth's 4 x 4 points in pixels: xy of point 2k, zw of 2k+1
};
Texture2D<float4> hud : register(t0);
SamplerState samp : register(s0);

struct V { float4 pos : SV_Position; float2 uv : TEXCOORD0; };

// The panel is a mesh, not one quad, so the cloth can bend it: 16 x 10 cells.
#define NX 16
#define NY 10
#define GRID 4

// The cloth's point `i`,`j`: two of them are packed into one cbuffer float4.
float2 woven(uint i, uint j) {
    uint k = j * GRID + i;
    float4 pair = grid[k >> 1];
    return (k & 1) ? pair.zw : pair.xy;
}

[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    uint cell = id / 6;
    uint corner = id % 6;
    float across = (corner == 1 || corner == 2 || corner == 4) ? 1.0 : 0.0;
    float down = (corner == 2 || corner == 4 || corner == 5) ? 1.0 : 0.0;
    float2 at = float2(float(cell % NX), float(cell / NX));
    float2 uv = (at + float2(across, down)) / float2(float(NX), float(NY));
    V v;
    v.uv = uv;
    // As KWin's wobbly windows: draw the 4 x 4 cloth as a bicubic Bezier, so
    // the panel stretches through the points instead of moving as one piece.
    float4 bx = float4(
        (1.0 - uv.x) * (1.0 - uv.x) * (1.0 - uv.x),
        3.0 * (1.0 - uv.x) * (1.0 - uv.x) * uv.x,
        3.0 * (1.0 - uv.x) * uv.x * uv.x,
        uv.x * uv.x * uv.x);
    float4 by = float4(
        (1.0 - uv.y) * (1.0 - uv.y) * (1.0 - uv.y),
        3.0 * (1.0 - uv.y) * (1.0 - uv.y) * uv.y,
        3.0 * (1.0 - uv.y) * uv.y * uv.y,
        uv.y * uv.y * uv.y);
    float2 px = float2(0.0, 0.0);
    [unroll] for (uint j = 0; j < GRID; ++j) {
        [unroll] for (uint i = 0; i < GRID; ++i) {
            px += bx[i] * by[j] * woven(i, j);
        }
    }
    // The viewport is the whole window, so the cloth may bend the panel past
    // the rect it was placed in without the clip volume cutting it off.
    // y flips: window pixels count down, clip space up.
    float2 at_window = px + window.xy;
    v.pos = float4(
        at_window / window.zw * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return v;
}

float rounded_box_sdf(float2 p, float2 half_size, float radius) {
    float2 q = abs(p) - half_size + radius;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}

[RootSignature(RS)]
float4 ps(V v) : SV_Target {
    float2 px = v.uv * panel.xy;
    float2 half_size = panel.xy * 0.5;
    float sdf = rounded_box_sdf(px - half_size, half_size - 0.5, 8.0 * panel.z);
    float mask = 1.0 - smoothstep(-0.75, 0.75, sdf);
    if (mask <= 0.001) discard;

    float3 base_bg = float3(14.0 / 255.0, 16.0 / 255.0, 22.0 / 255.0);
    float3 col = hud.SampleLevel(samp, v.uv, 0).rgb;

    float diff = max(abs(col.r - base_bg.r), max(abs(col.g - base_bg.g), abs(col.b - base_bg.b)));
    float fg = saturate(diff * 8.0);
    float alpha = lerp(0.76, 0.98, fg) * mask * panel.w;

    float edge = sdf / panel.z;
    float border = smoothstep(-1.6, -0.6, edge) * (1.0 - smoothstep(-0.4, 0.6, edge));
    col = lerp(col, float3(0.42, 0.46, 0.56), border * 0.55);
    alpha = max(alpha, border * 0.55 * mask * panel.w);

    return float4(col, alpha);
}

// oneko's cat is one quad over the whole window: `panel.xy` is its size and
// `window.xy` its place, the constants the panel's mesh uses too.
[RootSignature(RS)]
V cat_vs(uint id : SV_VertexID) {
    float across = (id == 1 || id == 2 || id == 4) ? 1.0 : 0.0;
    float down = (id == 2 || id == 4 || id == 5) ? 1.0 : 0.0;
    V v;
    v.uv = float2(across, down);
    float2 at_window = window.xy + float2(across, down) * panel.xy;
    v.pos = float4(
        at_window / window.zw * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return v;
}

[RootSignature(RS)]
float4 cat_ps(V v) : SV_Target {
    float4 c = hud.SampleLevel(samp, v.uv, 0);
    // The frames are pixel art with hard edges: nothing to blend into.
    if (c.a < 0.5) discard;
    return c;
}
"#;

fn initial_mode() -> u8 {
    match std::env::var("VICTORY_PANEL")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("compact") | Some("2") => MODE_COMPACT,
        Some("fps") => MODE_FPS,
        Some("0") | Some("off") | Some("false") => MODE_HIDDEN,
        _ => MODE_FULL,
    }
}

/// The mode a `VICTORY_PANEL` value names (`full` for anything else).
fn mode_named(value: &str) -> u8 {
    match value.trim() {
        "compact" | "2" => MODE_COMPACT,
        "fps" => MODE_FPS,
        "0" | "off" | "false" => MODE_HIDDEN,
        _ => MODE_FULL,
    }
}

/// Sets the panel's mode now: what the menu's `VICTORY_PANEL` row chose.
fn set_mode(mode: u8) {
    mode_cell().store(mode, Ordering::Relaxed);
    if mode != MODE_HIDDEN {
        last_visible_cell().store(mode, Ordering::Relaxed);
    }
}

fn asked_scale() -> f64 {
    static ASKED: OnceLock<f64> = OnceLock::new();
    *ASKED.get_or_init(|| {
        std::env::var("VICTORY_PANEL_SCALE")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && (0.25..=4.0).contains(v))
            .unwrap_or(1.0)
    })
}

/// Whether a drag bends the panel: `VICTORY_PANEL_WOBBLE`, on unless it is
/// `0`, `off`, `false` or `no`.
fn wobble_asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| match std::env::var("VICTORY_PANEL_WOBBLE") {
        Ok(v) => !matches!(v.trim(), "0" | "off" | "false" | "no"),
        Err(_) => true,
    })
}

/// The resolution-only panel scale in thirds, as before the scale hotkeys:
/// `VICTORY_PANEL_SCALE` included, never below 1.
fn base_thirds(height: u32) -> i32 {
    ((f64::from(height) / 900.0 * asked_scale() * 3.0).round() as i32).clamp(3, 18)
}

/// Default character width in pixels for this output height: six units at
/// the resolution scale (10 px at 1440p).
fn base_advance(height: u32) -> i32 {
    base_thirds(height) * 2
}

/// Character width in pixels the panel is drawn at: the default plus the
/// `F3` +/- steps, one pixel each.
fn advance_for(height: u32) -> i32 {
    let base = base_advance(height);
    BASE_ADVANCE.store(base, Ordering::Relaxed);
    (base + SCALE_STEPS.load(Ordering::Relaxed)).clamp(ADVANCE_MIN, ADVANCE_MAX)
}

/// How many pixels a oneko sprite pixel is drawn at: the resolution's scale
/// only, so the cat does not change size with the panel's `F3` steps. Five
/// pixel characters is ten at 1440p, and a sprite pixel a fifth of one.
fn cat_scale(height: u32) -> i32 {
    (base_advance(height) / 5).max(1)
}

fn mode_cell() -> &'static AtomicU8 {
    static MODE: OnceLock<AtomicU8> = OnceLock::new();
    MODE.get_or_init(|| AtomicU8::new(initial_mode()))
}

fn last_visible_cell() -> &'static AtomicU8 {
    static LAST: OnceLock<AtomicU8> = OnceLock::new();
    LAST.get_or_init(|| {
        let init = initial_mode();
        AtomicU8::new(match init {
            MODE_COMPACT | MODE_FPS => init,
            _ => MODE_FULL,
        })
    })
}

/// `CORNER_RIGHT | CORNER_BOTTOM` bits; 0 is top-left.
static CORNER: AtomicU8 = AtomicU8::new(0);

/// `F4` free placement: 1 once the panel is anywhere, 0 while it is in a corner.
static FREE: AtomicU8 = AtomicU8::new(0);
/// The free place from the window's top-left, in pixels.
static FREE_X: AtomicI32 = AtomicI32::new(0);
static FREE_Y: AtomicI32 = AtomicI32::new(0);
/// The window, and the place last drawn in it: `F4` steps by a hundredth of
/// the window and starts from where the panel already was.
static WINDOW: [AtomicI32; 2] = [AtomicI32::new(1920), AtomicI32::new(1080)];
static LAST_PLACE: [AtomicI32; 2] = [AtomicI32::new(0), AtomicI32::new(0)];

/// `F3` +/- steps from the default size, one pixel of character width each.
static SCALE_STEPS: AtomicI32 = AtomicI32::new(0);
/// The last default character width, to keep the steps within range.
static BASE_ADVANCE: AtomicI32 = AtomicI32::new(10);

#[derive(Clone, Copy)]
enum Chord {
    /// Corner placement, `F3`'s arrows.
    Left,
    Right,
    Up,
    Down,
    /// Free placement, `F4`'s arrows: in hundredths of the window.
    MoveLeft,
    MoveRight,
    MoveUp,
    MoveDown,
    Grow,
    Shrink,
    Reset,
    /// Back to the default size, in a corner (`F4` + `0`).
    ResetPlace,
}

impl Chord {
    /// The step a movement chord takes, in hundredths of the window; (0, 0)
    /// for the others, which do not repeat while held.
    fn steps(self) -> (i32, i32) {
        match self {
            Chord::MoveLeft => (-1, 0),
            Chord::MoveRight => (1, 0),
            Chord::MoveUp => (0, -1),
            Chord::MoveDown => (0, 1),
            _ => (0, 0),
        }
    }
}

/// Keys that act while `F3` is held. `+` shares a key with `=` on US-style
/// layouts (`VK_OEM_PLUS` either way); the keypad keys work too.
const CHORDS: [(u16, Chord); 10] = [
    (VK_LEFT, Chord::Left),
    (VK_RIGHT, Chord::Right),
    (VK_UP, Chord::Up),
    (VK_DOWN, Chord::Down),
    (VK_OEM_PLUS, Chord::Grow),
    (VK_ADD, Chord::Grow),
    (VK_OEM_MINUS, Chord::Shrink),
    (VK_SUBTRACT, Chord::Shrink),
    (b'0' as u16, Chord::Reset),
    (VK_NUMPAD0, Chord::Reset),
];

/// Keys that act while `F4` is held: free placement anywhere in the window.
const F4_CHORDS: [(u16, Chord); 10] = [
    (VK_LEFT, Chord::MoveLeft),
    (VK_RIGHT, Chord::MoveRight),
    (VK_UP, Chord::MoveUp),
    (VK_DOWN, Chord::MoveDown),
    (VK_OEM_PLUS, Chord::Grow),
    (VK_ADD, Chord::Grow),
    (VK_OEM_MINUS, Chord::Shrink),
    (VK_SUBTRACT, Chord::Shrink),
    (b'0' as u16, Chord::ResetPlace),
    (VK_NUMPAD0, Chord::ResetPlace),
];

fn key_down(vk: u16) -> bool {
    // SAFETY: plain Windows key-state query.
    unsafe { GetAsyncKeyState(i32::from(vk)) < 0 }
}

fn foreground_is_ours() -> bool {
    let mut process = 0;
    // SAFETY: plain foreground-window query.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

/// Where the cursor is on the surface the panel is drawn on, in its pixels.
///
/// The mouse comes in window-client pixels, and the panel is not always drawn
/// at those: the swap chain can be the title's frame size, which the window
/// scales, and a DPI-unaware window gets a scaled cursor. Mapping the client
/// area onto `space` puts a press on the pixels it is over either way.
fn cursor_in(hwnd: HWND, space: (u32, u32)) -> Option<(i32, i32)> {
    let mut at = POINT::default();
    let mut rect = RECT::default();
    // SAFETY: plain cursor and window queries; `at` and `rect` are ours.
    unsafe {
        GetCursorPos(&mut at).ok()?;
        if !ScreenToClient(hwnd, &mut at).as_bool() {
            return None;
        }
        GetClientRect(hwnd, &mut rect).ok()?;
    }
    let (wide, tall) = (rect.right - rect.left, rect.bottom - rect.top);
    if wide <= 0 || tall <= 0 {
        return None;
    }
    Some((
        (i64::from(at.x) * i64::from(space.0) / i64::from(wide)) as i32,
        (i64::from(at.y) * i64::from(space.1) / i64::from(tall)) as i32,
    ))
}

/// Toggles edit mode: the panel is framed in cyan and the cursor over it says
/// what a drag does. The mouse needs it for nothing; it is how to see that the
/// panel can be dragged, and where its resize corner is.
fn toggle_edit() {
    let editing = !panel_edit::editing();
    panel_edit::set_editing(editing);
    panel_edit::set_cursor_shape(0);
    if editing {
        show();
        neko::wake();
    }
    tracing::info!(
        editing,
        "panel: edit mode (drag it to move, a corner to resize)"
    );
}

/// Asks the window's own thread for its cursor: while the panel is edited the
/// cursor is shown, with the shape [`panel_edit::cursor_shape`] names; after,
/// it goes back to being the title's. That thread owns the cursor; setting it
/// from this one does not show.
fn ask_for_cursor(hwnd: HWND) {
    let at = LPARAM(((WM_MOUSEMOVE << 16) | HTCLIENT) as isize);
    // SAFETY: a message to the window this panel is drawn in, which only asks
    // for the cursor to be set.
    unsafe {
        let _ = PostMessageW(Some(hwnd), WM_SETCURSOR, WPARAM(hwnd.0 as usize), at);
    }
}

/// A press on the panel being dragged: the body moves it, a corner resizes it.
#[derive(Clone, Copy)]
struct Drag {
    /// Character width in pixels at the press, and the panel's size then.
    advance: i32,
    size: (u32, u32),
    /// The cursor at the press, and the panel's place then.
    from: (i32, i32),
    place: (i32, i32),
    /// The corner held, as `CORNER_RIGHT` and `CORNER_BOTTOM` bits; `None` for
    /// the body, which moves instead of resizing.
    resize: Option<u8>,
}

/// The cloth KWin's wobbly windows makes of a window: a 4 x 4 grid of points
/// over the panel, each pulled toward its neighbours and its own place, moving
/// by the speed the pull gives it. A drag holds the point under the cursor at
/// the panel's place, so the rest of the cloth stretches after it, then eases
/// flat again when it is let go.
#[derive(Default)]
struct Wobble {
    /// Where each point is, in pixels from the panel's place.
    pos: [(f32, f32); POINTS],
    /// How fast each point moves, in pixels a step.
    vel: [(f32, f32); POINTS],
    /// The point a drag holds: it is pulled straight to its place, not to its
    /// neighbours.
    held: usize,
    /// Whether the cloth is live: a drag holds it, or it is still springing
    /// flat after one.
    live: bool,
    /// Milliseconds not yet stepped: the cloth moves in 10 ms steps however
    /// long the frames are.
    owed: f32,
    /// Edges a resize holds still, so only the edge dragged bends.
    frozen: u8,
    /// Whether the last step left nothing pulling and nothing moving.
    rest: bool,
    /// Whether a drag holds the cloth now, rather than it easing home after
    /// one: a held cloth keeps its full pull, a let-go one is eased.
    dragged: bool,
}

impl Wobble {
    /// Where the cloth's points stand when it is flat: a 4 x 4 grid over a
    /// panel of `size`.
    fn flat(size: (u32, u32)) -> [(f32, f32); POINTS] {
        let wide = size.0.max(1) as f32 / (GRID - 1) as f32;
        let tall = size.1.max(1) as f32 / (GRID - 1) as f32;
        let mut out = [(0.0, 0.0); POINTS];
        for (k, point) in out.iter_mut().enumerate() {
            *point = ((k % GRID) as f32 * wide, (k / GRID) as f32 * tall);
        }
        out
    }

    /// The points to draw through: the cloth's own while it is live, and the
    /// flat grid otherwise.
    fn points(&self, size: (u32, u32)) -> [(f32, f32); POINTS] {
        if self.live {
            self.pos
        } else {
            Self::flat(size)
        }
    }

    /// A press on `at` takes the cloth by the point nearest it; a resize starts
    /// with every edge pinned, until one goes.
    fn press(&mut self, place: (i32, i32), size: (u32, u32), at: (i32, i32), resize: bool) {
        *self = Wobble::default();
        self.pos = Self::flat(size);
        let across = (GRID - 1) as f32;
        let wide = size.0.max(1) as f32;
        let tall = size.1.max(1) as f32;
        let i = ((at.0 - place.0) as f32 / wide * across + 0.5).clamp(0.0, across) as usize;
        let j = ((at.1 - place.1) as f32 / tall * across + 0.5).clamp(0.0, across) as usize;
        self.held = j * GRID + i;
        self.live = wobble_asked();
        self.frozen = if resize {
            FREEZE_TOP | FREEZE_BOTTOM | FREEZE_LEFT | FREEZE_RIGHT
        } else {
            0
        };
    }

    /// The place moved by `dx`,`dy` and the panel is `size` now: the cloth stays
    /// where it was on screen, so it lags the place, and the edges that did not
    /// move are pinned.
    fn drive(&mut self, dx: f32, dy: f32, size: (u32, u32), frozen: u8, dt: f32) {
        self.dragged = true;
        if !wobble_asked() {
            self.live = false;
            return;
        }
        if !self.live {
            return;
        }
        for point in &mut self.pos {
            point.0 -= dx;
            point.1 -= dy;
        }
        self.frozen = frozen;
        self.advance(size, dt);
    }

    /// No drag: the cloth eases flat from wherever the drag left it.
    fn settle(&mut self, size: (u32, u32), dt: f32) {
        self.dragged = false;
        if !self.live {
            return;
        }
        if !wobble_asked() {
            self.live = false;
            return;
        }
        self.advance(size, dt);
        if self.rest {
            self.live = false;
        }
    }

    /// Runs the steps the frame owes, in KWin's 10 ms slices. A frame that
    /// stalled cannot owe a hundred of them: eight at most.
    fn advance(&mut self, size: (u32, u32), dt: f32) {
        self.owed += dt;
        let mut steps = 0;
        self.rest = false;
        while self.owed >= WOBBLE_STEP && steps < 8 {
            self.owed -= WOBBLE_STEP;
            self.step(size);
            steps += 1;
        }
        if self.owed >= WOBBLE_STEP {
            self.owed = 0.0;
        }
    }

    /// One step of KWin's cloth: every point is pulled toward its neighbours
    /// and its place, gains speed from that pull, and moves by the speed.
    fn step(&mut self, size: (u32, u32)) {
        let flat = Self::flat(size);
        let wide = size.0.max(1) as f32 / (GRID - 1) as f32;
        let tall = size.1.max(1) as f32 / (GRID - 1) as f32;
        // A drag pulls the cloth with its full strength; once let go the same
        // cloth is eased home, pulled softer and keeping less of its speed, so
        // it settles instead of snapping back.
        let (stiffness, damping) = if self.dragged {
            (WOBBLE_STIFFNESS, WOBBLE_DRAG)
        } else {
            (
                WOBBLE_STIFFNESS * WOBBLE_RELAX_PULL,
                WOBBLE_DRAG * WOBBLE_RELAX_DRAG,
            )
        };
        let mut pull = [(0.0, 0.0); POINTS];
        for j in 0..GRID {
            for i in 0..GRID {
                let at = j * GRID + i;
                if at == self.held {
                    // The held point is dragged: pulled straight to its place.
                    pull[at] = (
                        (flat[at].0 - self.pos[at].0) * stiffness,
                        (flat[at].1 - self.pos[at].1) * stiffness,
                    );
                    continue;
                }
                let (mut sx, mut sy) = (0.0, 0.0);
                let mut around = 0.0;
                for (di, dj) in NEIGHBOURS {
                    let (ni, nj) = (i as i32 + di, j as i32 + dj);
                    if !(0..GRID as i32).contains(&ni) || !(0..GRID as i32).contains(&nj) {
                        continue;
                    }
                    let nb = nj as usize * GRID + ni as usize;
                    // A neighbour pulls until it is a cell away, not past it.
                    sx += self.pos[nb].0 - self.pos[at].0 - di as f32 * wide;
                    sy += self.pos[nb].1 - self.pos[at].1 - dj as f32 * tall;
                    around += 1.0;
                }
                pull[at] = (sx * stiffness / around, sy * stiffness / around);
            }
        }
        smear(&mut pull);
        let mut pulling = 0.0;
        for at in 0..POINTS {
            let pull = (cap(pull[at].0), cap(pull[at].1));
            self.vel[at].0 = pull.0 * WOBBLE_STEP + self.vel[at].0 * damping;
            self.vel[at].1 = pull.1 * WOBBLE_STEP + self.vel[at].1 * damping;
            pulling += pull.0.abs() + pull.1.abs();
        }
        smear(&mut self.vel);
        let mut moving = 0.0;
        for at in 0..POINTS {
            self.vel[at] = (cap(self.vel[at].0), cap(self.vel[at].1));
            self.pos[at].0 += self.vel[at].0 * WOBBLE_STEP * WOBBLE_MOVE;
            self.pos[at].1 += self.vel[at].1 * WOBBLE_STEP * WOBBLE_MOVE;
            moving += self.vel[at].0.abs() + self.vel[at].1.abs();
        }
        self.pin(&flat);
        self.rest = pulling < WOBBLE_STOP_ACC && moving < WOBBLE_STOP_VEL;
    }

    /// Keeps an edge a resize did not move flat: only the row or column the
    /// resize moved is left free to bend.
    fn pin(&mut self, flat: &[(f32, f32); POINTS]) {
        for j in 0..GRID {
            for i in 0..GRID {
                let at = j * GRID + i;
                if self.frozen & FREEZE_TOP != 0 && j < GRID - 1 {
                    self.pos[at].1 = flat[at].1;
                }
                if self.frozen & FREEZE_BOTTOM != 0 && j > 0 {
                    self.pos[at].1 = flat[at].1;
                }
                if self.frozen & FREEZE_LEFT != 0 && i < GRID - 1 {
                    self.pos[at].0 = flat[at].0;
                }
                if self.frozen & FREEZE_RIGHT != 0 && i > 0 {
                    self.pos[at].0 = flat[at].0;
                }
            }
        }
    }
}

/// KWin's cap on a point's speed and pull, both signs.
fn cap(v: f32) -> f32 {
    v.clamp(-WOBBLE_MAX, WOBBLE_MAX)
}

/// KWin's `heightRingLinearMean`: each point becomes as much of itself as of
/// all its neighbours together, which takes the spikes out of the cloth.
fn smear(data: &mut [(f32, f32); POINTS]) {
    let source = *data;
    for j in 0..GRID {
        for i in 0..GRID {
            let at = j * GRID + i;
            let (mut sx, mut sy) = (0.0, 0.0);
            let mut around = 0.0;
            for (di, dj) in NEIGHBOURS {
                let (ni, nj) = (i as i32 + di, j as i32 + dj);
                if !(0..GRID as i32).contains(&ni) || !(0..GRID as i32).contains(&nj) {
                    continue;
                }
                let nb = nj as usize * GRID + ni as usize;
                sx += source[nb].0;
                sy += source[nb].1;
                around += 1.0;
            }
            data[at] = (
                (sx + around * source[at].0) / (2.0 * around),
                (sy + around * source[at].1) / (2.0 * around),
            );
        }
    }
}

/// The left mouse button over the panel, between frames. It needs no modifier
/// or hotkey: a drag is only a drag while the cursor is on the panel.
struct Mouse {
    down: bool,
    drag: Option<Drag>,
    /// The cursor shape shown last: 0 none of ours, 1 move, 2/3 the
    /// diagonals' resize.
    shape: u8,
    /// The cloth the drag bends the panel with.
    wobble: Wobble,
    /// How opaque the panel is: less while it is dragged.
    fade: f32,
    /// When the last frame was, for the spring's step.
    since: Option<Instant>,
}

impl Default for Mouse {
    fn default() -> Mouse {
        Mouse {
            down: false,
            drag: None,
            shape: 0,
            wobble: Wobble::default(),
            fade: 1.0,
            since: None,
        }
    }
}

impl Mouse {
    /// A drag moved the panel's place by `dx`,`dy` (and, resizing, changed its
    /// size): the cloth is left behind by that much, and the panel becomes a
    /// little see-through.
    fn follow(&mut self, dx: i32, dy: i32, size: (u32, u32), frozen: u8, dt: f32) {
        self.wobble
            .drive(dx as f32, dy as f32, size, frozen, dt * 1000.0);
        self.fade += (DRAG_FADE - self.fade) * (dt * 12.0).min(1.0);
    }

    /// No drag: the cloth eases flat and the panel comes back to full opacity.
    fn settle(&mut self, size: (u32, u32), dt: f32) {
        self.wobble.settle(size, dt * 1000.0);
        self.fade += (1.0 - self.fade) * (dt * 10.0).min(1.0);
    }

    /// Follows the left button from the panel's place and size this frame, and
    /// in edit mode puts the cursor that says what a drag does. Returns
    /// whether a drag moved the panel; a resize lands in the next frame's
    /// size, as the size follows the character width.
    fn poll(
        &mut self,
        hwnd: HWND,
        space: (u32, u32),
        place: (i32, i32),
        size: (u32, u32),
        advance: i32,
        editing: bool,
    ) -> bool {
        let cursor = cursor_in(hwnd, space);
        let (w, h) = (size.0 as i32, size.1 as i32);
        let now = Instant::now();
        let dt = self
            .since
            .map_or(1.0 / 60.0, |then| (now - then).as_secs_f32())
            .clamp(0.001, 0.1);
        self.since = Some(now);
        // A corner square of two characters resizes; the body moves. `grip`
        // draws its bracket to the same size, so the handle seen is the one the
        // mouse has to reach. The corners also reach a few pixels past the
        // panel, so the corner itself, not a spot inside it, is what is grabbed.
        let grip = advance * 2;
        const SLACK: i32 = 4;
        let (over, corner) = cursor.map_or((false, None), |at| {
            let over =
                at.0 >= place.0 && at.1 >= place.1 && at.0 < place.0 + w && at.1 < place.1 + h;
            let (right, bottom) =
                (at.0 >= place.0 + w - grip, at.1 >= place.1 + h - grip);
            let near = at.0 >= place.0 - SLACK
                && at.1 >= place.1 - SLACK
                && at.0 <= place.0 + w + SLACK
                && at.1 <= place.1 + h + SLACK;
            let near_left = at.0 < place.0 + grip;
            let near_top = at.1 < place.1 + grip;
            let bits = (near && (right || near_left) && (bottom || near_top)).then_some(
                (if right { CORNER_RIGHT } else { 0 })
                    | (if bottom { CORNER_BOTTOM } else { 0 }),
            );
            (over, bits)
        });
        if editing {
            let want = match corner {
                // The two diagonals have their own cursor.
                Some(bits) if bits == 0 || bits == (CORNER_RIGHT | CORNER_BOTTOM) => 2,
                Some(_) => 3,
                None if over => 1,
                None => 0,
            };
            if want != self.shape {
                self.shape = want;
                panel_edit::set_cursor_shape(want);
            }
        } else if self.shape != 0 {
            self.shape = 0;
            panel_edit::set_cursor_shape(0);
        }
        let down = key_down(VK_LBUTTON) && foreground_is_ours();
        let pressed = down && !self.down;
        self.down = down;
        if !down {
            self.drag = None;
            self.settle(size, dt);
            return false;
        }
        let Some(at) = cursor else { return false };
        if pressed {
            let held = over || corner.is_some();
            // The cloth is taken by the point nearest the press.
            if held {
                self.wobble.press(place, size, at, corner.is_some());
            }
            self.drag = held.then_some(Drag {
                advance,
                size,
                from: at,
                place,
                resize: corner,
            });
            return false;
        }
        let Some(drag) = self.drag else {
            self.settle(size, dt);
            return false;
        };
        let (dx, dy) = (at.0 - drag.from.0, at.1 - drag.from.1);
        if let Some(bits) = drag.resize {
            // The longer side of the drag sets the scale: one character width
            // more per panel width dragged, both axes together. Dragging away
            // from the panel grows it, whichever of the four corners is held.
            let (right, bottom) = (bits & CORNER_RIGHT != 0, bits & CORNER_BOTTOM != 0);
            let fx = f64::from(if right { dx } else { -dx }) / f64::from(drag.size.0.max(1));
            let fy = f64::from(if bottom { dy } else { -dy }) / f64::from(drag.size.1.max(1));
            let factor = 1.0 + if fx.abs() >= fy.abs() { fx } else { fy };
            let advance = (f64::from(drag.advance) * factor).round() as i32;
            let advance = advance.clamp(ADVANCE_MIN, ADVANCE_MAX);
            let base = BASE_ADVANCE.load(Ordering::Relaxed);
            SCALE_STEPS.store(
                (advance - base).clamp(ADVANCE_MIN - base, ADVANCE_MAX - base),
                Ordering::Relaxed,
            );
            // The corner opposite the one held stands still: the panel's size
            // follows the character width, so its place has to follow the size.
            let scale = f64::from(advance) / f64::from(drag.advance.max(1));
            let wide = (f64::from(drag.size.0) * scale).round() as i32;
            let tall = (f64::from(drag.size.1) * scale).round() as i32;
            let x = if right {
                drag.place.0
            } else {
                drag.place.0 + drag.size.0 as i32 - wide
            };
            let y = if bottom {
                drag.place.1
            } else {
                drag.place.1 + drag.size.1 as i32 - tall
            };
            // A resize keeps the panel inside the window, the same clamp `draw`
            // applies; past the edge the cloth would otherwise be driven on
            // after the panel itself had stopped.
            let x = x.clamp(0, (space.0 as i32 - wide).max(0));
            let y = y.clamp(0, (space.1 as i32 - tall).max(0));
            // A resize moves the place too (the opposite corner is held), so
            // the cloth trails that; the edges left where they were are pinned.
            let mut frozen = 0;
            if y == drag.place.1 {
                frozen |= FREEZE_TOP;
            }
            if y + tall == drag.place.1 + drag.size.1 as i32 {
                frozen |= FREEZE_BOTTOM;
            }
            if x == drag.place.0 {
                frozen |= FREEZE_LEFT;
            }
            if x + wide == drag.place.0 + drag.size.0 as i32 {
                frozen |= FREEZE_RIGHT;
            }
            let now = (wide.max(1) as u32, tall.max(1) as u32);
            self.follow(x - place.0, y - place.1, now, frozen, dt);
            FREE_X.store(x, Ordering::Relaxed);
            FREE_Y.store(y, Ordering::Relaxed);
            FREE.store(1, Ordering::Relaxed);
            return false;
        }
        // Where the drag wants the panel, kept inside the window just as `draw`
        // keeps it: the delta is the move the place makes, not the distance the
        // cursor has pushed past the edge.
        let to_x = (drag.place.0 + dx).clamp(0, (space.0 as i32 - w).max(0));
        let to_y = (drag.place.1 + dy).clamp(0, (space.1 as i32 - h).max(0));
        if to_x == place.0 && to_y == place.1 {
            // Held against the edge: the panel cannot move, but the cloth still
            // eases back to flat under the cursor.
            self.follow(0, 0, size, 0, dt);
            return false;
        }
        self.follow(to_x - place.0, to_y - place.1, size, 0, dt);
        FREE_X.store(to_x, Ordering::Relaxed);
        FREE_Y.store(to_y, Ordering::Relaxed);
        FREE.store(1, Ordering::Relaxed);
        true
    }
}

fn show() {
    if mode_cell().load(Ordering::Relaxed) == MODE_HIDDEN {
        let restore = last_visible_cell().load(Ordering::Relaxed);
        mode_cell().store(restore, Ordering::Relaxed);
    }
}

/// Steps the free place by a hundredth of the window, starting from where the
/// panel was last drawn, so its first move leaves the corner without a jump.
/// `draw` keeps it inside the window.
fn free_move(dx: i32, dy: i32) {
    if FREE.load(Ordering::Relaxed) == 0 {
        FREE_X.store(LAST_PLACE[0].load(Ordering::Relaxed), Ordering::Relaxed);
        FREE_Y.store(LAST_PLACE[1].load(Ordering::Relaxed), Ordering::Relaxed);
        FREE.store(1, Ordering::Relaxed);
    }
    let step = |i: usize| (WINDOW[i].load(Ordering::Relaxed) / 100).max(2);
    FREE_X.fetch_add(dx * step(0), Ordering::Relaxed);
    FREE_Y.fetch_add(dy * step(1), Ordering::Relaxed);
}

fn apply(chord: Chord) {
    let corner = CORNER.load(Ordering::Relaxed);
    let steps = SCALE_STEPS.load(Ordering::Relaxed);
    let base = BASE_ADVANCE.load(Ordering::Relaxed);
    let step = |d: i32| {
        let next = (steps + d).clamp(ADVANCE_MIN - base, ADVANCE_MAX - base);
        SCALE_STEPS.store(next, Ordering::Relaxed);
    };
    let corner_to = |bits: u8| {
        CORNER.store(bits, Ordering::Relaxed);
        // A corner is not a free place.
        FREE.store(0, Ordering::Relaxed);
    };
    match chord {
        Chord::Left => corner_to(corner & !CORNER_RIGHT),
        Chord::Right => corner_to(corner | CORNER_RIGHT),
        Chord::Up => corner_to(corner & !CORNER_BOTTOM),
        Chord::Down => corner_to(corner | CORNER_BOTTOM),
        Chord::MoveLeft => free_move(-1, 0),
        Chord::MoveRight => free_move(1, 0),
        Chord::MoveUp => free_move(0, -1),
        Chord::MoveDown => free_move(0, 1),
        Chord::Grow => step(1),
        Chord::Shrink => step(-1),
        Chord::Reset => SCALE_STEPS.store(0, Ordering::Relaxed),
        Chord::ResetPlace => {
            SCALE_STEPS.store(0, Ordering::Relaxed);
            FREE.store(0, Ordering::Relaxed);
        }
    }
}

/// The settings menu while it is open.
static MENU: std::sync::Mutex<Option<menu::Menu>> = std::sync::Mutex::new(None);
/// Set when what the menu shows changed.
static MENU_CHANGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn menu_open() -> bool {
    MENU.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

fn menu_file() -> Option<std::path::PathBuf> {
    std::env::var_os("VICTORY_MENU_FILE").map(Into::into)
}

/// Saves the settings and ends the game; with `restart`, with the flag set
/// that `run.sh` answers by starting it again with them.
fn leave(m: &menu::Menu, restart: bool) {
    if let Some(file) = menu_file() {
        let flag = || std::fs::write(menu::restart_flag(&file), "");
        if let Err(e) = m.save(&file).and_then(|()| if restart { flag() } else { Ok(()) }) {
            tracing::warn!(error = %e, "menu: not leaving, the settings or the flag were not written");
            return;
        }
    } else if restart {
        return;
    }
    tracing::info!(restart, "menu: leaving");
    std::process::exit(0);
}

/// Keys of the menu, edge-detected: F1, Esc, Up, Down, Left, Right, Delete.
#[derive(Default)]
struct MenuKeys {
    held: u8,
}

impl MenuKeys {
    fn poll(&mut self) {
        if !menu::enabled() || !foreground_is_ours() {
            self.held = 0;
            return;
        }
        const KEYS: [u16; 8] = [
            VK_F1, VK_ESCAPE, VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT, VK_DELETE, VK_RETURN,
        ];
        let mut held = 0u8;
        for (i, &vk) in KEYS.iter().enumerate() {
            if key_down(vk) {
                held |= 1 << i;
            }
        }
        let pressed = held & !self.held;
        self.held = held;
        if pressed == 0 {
            return;
        }
        let mut guard = MENU.lock().unwrap_or_else(|e| e.into_inner());
        let open = guard.is_some();
        let toggled = pressed & 1 != 0 || (open && pressed & 2 != 0);
        if toggled {
            menu::set_open(!open);
        }
        if toggled {
            *guard = if open {
                None
            } else {
                Some(menu::Menu::load(
                    &std::path::PathBuf::from(
                        std::env::var_os("VICTORY_MENU_DEFS").unwrap_or_default(),
                    ),
                    &menu_file().unwrap_or_default(),
                ))
            };
        } else if let Some(m) = guard.as_mut() {
            let mut edited = true;
            match pressed >> 2 {
                p if p & 1 != 0 => m.up(),
                p if p & 2 != 0 => m.down(),
                p if p & 4 != 0 => m.change(-1),
                p if p & 8 != 0 => m.change(1),
                p if p & 16 != 0 => m.reset(),
                p if p & 32 != 0 && m.action().is_some() => {
                    leave(m, m.action() == Some(menu::Action::Restart));
                    edited = false;
                }
                _ => edited = false,
            }
            if edited && pressed & 0b1100 == 0 {
                if m.settings[m.selected].name == "VICTORY_PANEL" {
                    set_mode(mode_named(m.effective(m.selected).0));
                }
                if let Some(path) = menu_file() {
                    if let Err(e) = m.save(&path) {
                        tracing::warn!(error = %e, "menu: settings not saved");
                    }
                }
            }
        }
        MENU_CHANGED.store(true, Ordering::Relaxed);
    }
}

/// `F3` and `F4` state between frames. A plain `F3` tap hides / shows on
/// release, so that holding it for a chord does not also toggle the panel.
#[derive(Default)]
struct Hotkeys {
    f3: bool,
    chorded: bool,
    held: u16,
    f4: bool,
    /// Set while `F4` is held for a chord: it does not also toggle edit mode.
    f4_chorded: bool,
    /// The `F4` chords held last frame.
    f4_held: u16,
    /// When the held `F4` arrow last moved: they repeat while held.
    repeat: Option<Instant>,
}

impl Hotkeys {
    fn poll(&mut self) {
        if !foreground_is_ours() {
            *self = Hotkeys::default();
            return;
        }
        let f3 = key_down(VK_F3);
        let mut held = 0u16;
        for (i, &(vk, _)) in CHORDS.iter().enumerate() {
            if key_down(vk) {
                held |= 1 << i;
            }
        }
        let pressed = held & !self.held;
        self.held = held;

        if f3 && !self.f3 {
            self.chorded = false;
            if key_down(VK_SHIFT) {
                let next = match mode_cell().load(Ordering::Relaxed) {
                    MODE_FULL => MODE_COMPACT,
                    MODE_COMPACT => MODE_FPS,
                    _ => MODE_FULL,
                };
                mode_cell().store(next, Ordering::Relaxed);
                last_visible_cell().store(next, Ordering::Relaxed);
                self.chorded = true;
            }
        }
        if f3 && pressed != 0 {
            for (i, &(_, chord)) in CHORDS.iter().enumerate() {
                if pressed & (1 << i) != 0 {
                    apply(chord);
                }
            }
            show();
            self.chorded = true;
        }
        if !f3 && self.f3 && !self.chorded {
            let cur = mode_cell().load(Ordering::Relaxed);
            if cur == MODE_HIDDEN {
                show();
            } else {
                last_visible_cell().store(cur, Ordering::Relaxed);
                mode_cell().store(MODE_HIDDEN, Ordering::Relaxed);
            }
        }
        self.f3 = f3;

        // `F4`: free placement. A held arrow repeats like a keyboard's.
        let f4 = key_down(VK_F4);
        if f4 && !self.f4 {
            self.f4_chorded = false;
        }
        let mut f4_held = 0u16;
        for (i, &(vk, _)) in F4_CHORDS.iter().enumerate() {
            if key_down(vk) {
                f4_held |= 1 << i;
            }
        }
        let f4_pressed = f4_held & !self.f4_held;
        self.f4_held = f4_held;
        if f4 && f4_pressed != 0 {
            for (i, &(_, chord)) in F4_CHORDS.iter().enumerate() {
                if f4_pressed & (1 << i) != 0 {
                    apply(chord);
                }
            }
            show();
            self.f4_chorded = true;
            self.repeat = Some(Instant::now());
        } else if f4 && self.repeat.is_none_or(|at| at.elapsed() >= MOVE_REPEAT) {
            let mut moved = false;
            for (i, &(_, chord)) in F4_CHORDS.iter().enumerate() {
                if f4_held & (1 << i) != 0 && chord.steps() != (0, 0) {
                    apply(chord);
                    moved = true;
                }
            }
            if moved {
                self.repeat = Some(Instant::now());
            }
        }
        if !f4 {
            self.repeat = None;
            // A plain tap, no chord: edit mode.
            if self.f4 && !self.f4_chorded {
                toggle_edit();
            }
        }
        self.f4 = f4;
    }
}

const fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
    COLORREF((r as u32) | ((g as u32) << 8) | ((b as u32) << 16))
}

const COL_BG: COLORREF = rgb(BG_R, BG_G, BG_B);
const COL_TRACK: COLORREF = rgb(24, 27, 36);
const COL_RULE: COLORREF = rgb(62, 68, 84);
const COL_DIM: COLORREF = rgb(146, 154, 168);
const COL_TEXT: COLORREF = rgb(236, 240, 246);
const COL_GREEN: COLORREF = rgb(92, 222, 130);
const COL_AMBER: COLORREF = rgb(240, 190, 78);
const COL_RED: COLORREF = rgb(236, 86, 86);
const COL_CYAN: COLORREF = rgb(104, 206, 244);

fn fps_col(fps: f64) -> COLORREF {
    if fps >= 29.0 {
        COL_GREEN
    } else if fps >= 20.0 {
        COL_AMBER
    } else {
        COL_RED
    }
}

fn ms_col(ms: f64) -> COLORREF {
    if ms <= 34.5 {
        COL_GREEN
    } else if ms <= 52.0 {
        COL_AMBER
    } else {
        COL_RED
    }
}

fn pct_col(pct: f64, warn: f64, crit: f64) -> COLORREF {
    if pct >= crit {
        COL_RED
    } else if pct >= warn {
        COL_AMBER
    } else {
        COL_GREEN
    }
}

#[derive(Default)]
struct CpuClock {
    last_wall: Option<Instant>,
    last_proc: u64,
    last_sys_busy: u64,
    last_sys_total: u64,
    proc_pct: f64,
    proc_cores: f64,
    sys_pct: f64,
}

fn ft_u64(ft: FILETIME) -> u64 {
    u64::from(ft.dwLowDateTime) | (u64::from(ft.dwHighDateTime) << 32)
}

impl CpuClock {
    fn sample(&mut self, now: Instant) {
        let (mut c, mut e, mut k, mut u) = (
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
        );
        let (mut si, mut sk, mut su) = (
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
        );
        // SAFETY: plain Windows timing queries on our own process.
        let ok_p =
            unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) } != 0;
        let ok_s = unsafe { GetSystemTimes(&mut si, &mut sk, &mut su) } != 0;
        let proc_ticks = if ok_p {
            ft_u64(k).saturating_add(ft_u64(u))
        } else {
            0
        };
        let sys_total = if ok_s {
            ft_u64(sk).saturating_add(ft_u64(su))
        } else {
            0
        };
        let sys_busy = if ok_s {
            sys_total.saturating_sub(ft_u64(si))
        } else {
            0
        };
        if let Some(prev) = self.last_wall {
            let wall_ticks = now.duration_since(prev).as_secs_f64() * 1e7;
            if wall_ticks > 1.0 {
                let dp = proc_ticks.saturating_sub(self.last_proc) as f64;
                let cpus = std::thread::available_parallelism().map_or(16, usize::from) as f64;
                self.proc_cores = (dp / wall_ticks).clamp(0.0, cpus);
                self.proc_pct = (self.proc_cores / cpus * 100.0).clamp(0.0, 100.0);
                let dt = sys_total.saturating_sub(self.last_sys_total) as f64;
                let db = sys_busy.saturating_sub(self.last_sys_busy) as f64;
                if dt > 1.0 {
                    self.sys_pct = (db / dt * 100.0).clamp(0.0, 100.0);
                }
            }
        }
        self.last_wall = Some(now);
        self.last_proc = proc_ticks;
        self.last_sys_busy = sys_busy;
        self.last_sys_total = sys_total;
    }
}

fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

fn system_ram() -> (u64, u64, u64, u32) {
    // SAFETY: plain Windows system memory query.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return (0, 0, 0, 0);
    }
    (
        m.ullTotalPhys,
        m.ullAvailPhys,
        m.ullAvailPageFile,
        m.dwMemoryLoad,
    )
}

fn gpu_name(host: &Host) -> String {
    let Some(adapter) = host.adapter.as_ref() else {
        return "Host D3D12 GPU".to_owned();
    };
    // SAFETY: plain DXGI descriptor query.
    let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
        return "Host D3D12 GPU".to_owned();
    };
    let end = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    let name = String::from_utf16_lossy(&desc.Description[..end])
        .trim()
        .to_owned();
    if name.is_empty() {
        "Host D3D12 GPU".to_owned()
    } else {
        name
    }
}

/// The CPU's brand string (CPUID leaves `0x8000_0002..=4`), without the
/// trademark marks, ` Processor` and Intel's ` CPU @ <clock>` tail.
fn cpu_name() -> &'static str {
    static NAME: OnceLock<String> = OnceLock::new();
    NAME.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::__cpuid;
            #[allow(unused_unsafe)]
            // SAFETY: CPUID exists on every x86-64 CPU.
            let max = unsafe { __cpuid(0x8000_0000) }.eax;
            if max >= 0x8000_0004 {
                let mut bytes = Vec::with_capacity(48);
                for leaf in 0x8000_0002u32..=0x8000_0004 {
                    #[allow(unused_unsafe)]
                    // SAFETY: leaf checked against the highest extended leaf.
                    let r = unsafe { __cpuid(leaf) };
                    for reg in [r.eax, r.ebx, r.ecx, r.edx] {
                        bytes.extend_from_slice(&reg.to_le_bytes());
                    }
                }
                let raw = String::from_utf8_lossy(&bytes).replace('\0', " ");
                let mut name = raw
                    .replace("(R)", "")
                    .replace("(TM)", "")
                    .replace("(tm)", "");
                if let Some(at) = name.find(" CPU @") {
                    name.truncate(at);
                }
                let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
                let name = name.strip_suffix(" Processor").unwrap_or(&name).to_owned();
                if !name.is_empty() {
                    return name;
                }
            }
        }
        "Unknown CPU".to_owned()
    })
}

/// `AMD Ryzen 7 9800X3D 8-Core` -> `AMD Ryzen 7 9800X3D` (compact line).
fn short_cpu(name: &str) -> &str {
    match name.rsplit_once(' ') {
        Some((head, last)) if last.ends_with("-Core") => head,
        _ => name,
    }
}

/// `AMD Radeon RX 9070 XT (RADV GFX1201)` -> `RX 9070 XT (RADV GFX1201)`.
fn short_gpu(name: &str) -> &str {
    [
        "AMD Radeon ",
        "NVIDIA GeForce ",
        "Intel Arc ",
        "Intel(R) Arc(TM) ",
    ]
    .iter()
    .find_map(|p| name.strip_prefix(p))
    .unwrap_or(name)
}

/// A counter that stays within six characters: `21914`, `148k`, `12.8M`.
fn count(n: u64) -> String {
    if n < 100_000 {
        n.to_string()
    } else if n < 10_000_000 {
        format!("{}k", (n + 500) / 1000)
    } else {
        format!("{:.1}M", n as f64 / 1e6)
    }
}

/// What renders the title's frame below the output size, and at what scale.
struct Upscaler {
    scale: f32,
    name: &'static str,
    short: &'static str,
}

impl Upscaler {
    /// The title's render size for `output`, as it computes it (truncated).
    fn render_size(&self, output: [u32; 2]) -> [u32; 2] {
        output.map(|v| (v as f32 * self.scale) as u32)
    }
}

/// From the switches the loader applies: `VICTORY_FSR_4K` (FSR 4 to the
/// output size, 4K unless `VICTORY_OUTPUT` is set, at its preset's scale),
/// else the title's own upscaler at `VICTORY_RENDER_SCALE` (0.5 to 1.0; 2/3
/// without it, the title's Series X default), served by FSR 4 with
/// `VICTORY_FSR_HOST=1`.
fn upscaler() -> &'static Upscaler {
    static IT: OnceLock<Upscaler> = OnceLock::new();
    IT.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_ascii_lowercase());
        let fsr = |scale, name, short| Upscaler { scale, name, short };
        match var("VICTORY_FSR_4K").as_deref() {
            Some("quality") => fsr(2.0 / 3.0, "FSR 4 Quality", "FSR4 Q"),
            Some("balanced") => fsr(1.0 / 1.7, "FSR 4 Balanced", "FSR4 B"),
            Some("performance") => fsr(0.5, "FSR 4 Performance", "FSR4 P"),
            _ => {
                let host = var("VICTORY_FSR_HOST").as_deref() == Some("1");
                Upscaler {
                    scale: var("VICTORY_RENDER_SCALE")
                        .and_then(|v| v.parse::<f32>().ok())
                        .filter(|s| (0.5..=1.0).contains(s))
                        .unwrap_or(2.0 / 3.0),
                    name: if host { "FSR 4" } else { "Built in" },
                    short: if host { "FSR4" } else { "Built in" },
                }
            }
        }
    })
}

#[derive(Clone, Copy, Default)]
struct Counters([u64; COUNTERS]);

const COUNTERS: usize = 11;

impl Counters {
    fn now() -> Counters {
        use super::{CARD_CLOCK_US, PREPARING};
        let get = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        let record_ns = crate::copystat::peek(crate::copystat::C::RecordNs);
        #[cfg(not(feature = "diagnostics"))]
        let record_ns = 0;
        Counters([
            super::worked(),                    // 0: submit thread busy us
            get(&CARD_CLOCK_US[0]),             // 1: GPU idle us
            get(&CARD_CLOCK_US[1]),             // 2: GPU idle behind us us
            get(&CARD_CLOCK_US[2]),             // 3: CPU wait on GPU us
            get(&PREPARING[0]),                 // 4: copy prep us
            get(&PREPARING[1]),                 // 5: copy prep bytes
            get(&PREPARING[2]),                 // 6: tex upload us
            get(&PREPARING[3]),                 // 7: tex upload bytes
            get(&crate::shadow::CARD_STATS[0]), // 8: buffer upload bytes
            crate::draw::drawn(),               // 9: draw calls
            record_ns,                          // 10: record ns (diag)
        ])
    }

    fn since(self, before: Counters, frames: f64) -> [f64; COUNTERS] {
        let mut out = [0.0; COUNTERS];
        for (i, out) in out.iter_mut().enumerate() {
            let (was, is) = (before.0[i], self.0[i]);
            *out = if is >= was { is - was } else { is } as f64 / frames;
        }
        out
    }
}

struct Snapshot {
    fps: f64,
    ms: f64,
    low_1pct_fps: f64,
    worst_ms: f64,
    hitches_10s: usize,
    last_hitch: Option<(f64, u64)>,
    output_size: [u32; 2],
    render_size: [u32; 2],
    upscaler: &'static Upscaler,
    mode_tag: String,
    proc_cpu_pct: f64,
    proc_cores: f64,
    sys_cpu_pct: f64,
    c: [f64; COUNTERS],
    dropped: u64,
    overlay_us: f64,
    adapter: String,
    cpu: &'static str,
    vram_used: u64,
    vram_budget: u64,
    shared_used: u64,
    vram_rt: u64,
    vram_tex: u64,
    vram_buf: u64,
    vram_bvh: u64,
    tex_alive_n: u64,
    tex_q_due: u64,
    tex_q_wait: u64,
    tex_staging: u64,
    host_lists_alive: u64,
    um_ram: u64,
    um_vram: u64,
    um_inplace: u64,
    um_refused: u64,
    private_bytes: u64,
    working_bytes: u64,
    sys_total: u64,
    sys_avail: u64,
    commit_left: u64,
    mem_load_pct: u32,
    bars_ms: Vec<f32>,
}

struct GdiSurface {
    w: u32,
    h: u32,
    /// The layout's size in units (six per regular character, on both axes).
    wide: i32,
    tall: i32,
    /// Width in pixels of ten regular-font characters; a unit is a sixth of
    /// a character on both axes.
    ten_chars: i32,
    dc: HDC,
    bmp: HBITMAP,
    old_bmp: HGDIOBJ,
    font_head: HFONT,
    font_bold: HFONT,
    font_reg: HFONT,
    bits: *const u8,
}

// SAFETY: owned exclusively by `Panel` under the presenter mutex.
unsafe impl Send for GdiSurface {}

impl Drop for GdiSurface {
    fn drop(&mut self) {
        // SAFETY: resources created by `GdiSurface::new`.
        unsafe {
            let _ = SelectObject(self.dc, self.old_bmp);
            let _ = DeleteObject(self.font_head.into());
            let _ = DeleteObject(self.font_bold.into());
            let _ = DeleteObject(self.font_reg.into());
            let _ = DeleteObject(self.bmp.into());
            let _ = DeleteDC(self.dc);
        }
    }
}

fn make_font(height: i32, weight: i32, face: PCWSTR) -> HFONT {
    // SAFETY: plain GDI TrueType font creation.
    unsafe {
        CreateFontW(
            -height,
            0,
            0,
            0,
            weight,
            0,
            0,
            0,
            DEFAULT_CHARSET,
            OUT_TT_PRECIS,
            CLIP_DEFAULT_PRECIS,
            ANTIALIASED_QUALITY,
            (FIXED_PITCH.0 | FF_MODERN.0) as u32,
            face,
        )
    }
}

fn text_width(dc: HDC, font: HFONT, s: &[u16]) -> i32 {
    let mut size = windows::Win32::Foundation::SIZE::default();
    // SAFETY: valid memory DC and font.
    unsafe {
        let _ = SelectObject(dc, font.into());
        let _ = GetTextExtentPoint32W(dc, s, &mut size);
    }
    size.cx
}

/// A regular font whose characters are `advance` pixels wide (DejaVu Sans
/// Mono's are 0.602 em, rounded by GDI), its em height and the width of ten
/// characters. Falls back to the nearest it found for another face.
fn font_for_advance(dc: HDC, face: PCWSTR, advance: i32) -> (HFONT, i32, i32) {
    let ten: Vec<u16> = "0000000000".encode_utf16().collect();
    let mut height = (advance * 1000 + 301) / 602;
    let mut tried: Option<(HFONT, i32, i32)> = None;
    for _ in 0..4 {
        let font = make_font(height, FW_NORMAL.0 as i32, face);
        let ten_chars = text_width(dc, font, &ten).max(10);
        let got = (ten_chars + 5) / 10;
        let better = tried
            .as_ref()
            .is_none_or(|t| (got - advance).abs() < ((t.2 + 5) / 10 - advance).abs());
        if better {
            if let Some((old, _, _)) = tried.replace((font, height, ten_chars)) {
                // SAFETY: a font this function made and no DC holds selected.
                unsafe {
                    let _ = DeleteObject(old.into());
                }
            }
        } else {
            // SAFETY: as above.
            unsafe {
                let _ = DeleteObject(font.into());
            }
        }
        if got == advance {
            break;
        }
        height += if got < advance { 1 } else { -1 };
    }
    tried.expect("one font was made")
}

/// Head box width in units: fits "999.9 FPS  9999.9 ms" in the head font.
const HEAD_W: i32 = 156;
const BADGE_X: i32 = 171;

impl GdiSurface {
    fn new(wide: u32, tall: u32, advance: i32) -> Option<Self> {
        // SAFETY: self-contained GDI memory DC + top-down 32-bit BGRA DIB section.
        unsafe {
            let dc = CreateCompatibleDC(None);
            if dc.is_invalid() {
                return None;
            }
            let face = w!("DejaVu Sans Mono");
            let (font_reg, em, ten_chars) = font_for_advance(dc, face, advance);
            let font_bold = make_font(em, FW_BOLD.0 as i32, face);
            let font_head = make_font((em * 6 + 2) / 5, FW_BOLD.0 as i32, face);
            let unit = |v: u32| ((v as i32 * ten_chars * 2 + 60).div_euclid(120)) as u32;
            let (w, h) = (unit(wide), unit(tall));
            let free = || {
                let _ = DeleteObject(font_head.into());
                let _ = DeleteObject(font_bold.into());
                let _ = DeleteObject(font_reg.into());
                let _ = DeleteDC(dc);
            };
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: w as i32,
                    biHeight: -(h as i32),
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
            let Ok(bmp) = CreateDIBSection(Some(dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0)
            else {
                free();
                return None;
            };
            if bits.is_null() {
                let _ = DeleteObject(bmp.into());
                free();
                return None;
            }
            let old_bmp = SelectObject(dc, bmp.into());
            let _ = SetBkMode(dc, TRANSPARENT);
            Some(Self {
                w,
                h,
                wide: wide as i32,
                tall: tall as i32,
                ten_chars,
                dc,
                bmp,
                old_bmp,
                font_head,
                font_bold,
                font_reg,
                bits: bits.cast(),
            })
        }
    }

    /// Units (six per regular character, on both axes) to pixels.
    fn px(&self, v: i32) -> i32 {
        (v * self.ten_chars * 2 + 60).div_euclid(120)
    }

    fn fill_px(&self, r: RECT, col: COLORREF) {
        // SAFETY: valid memory DC owned by `self`.
        unsafe {
            let brush = CreateSolidBrush(col);
            FillRect(self.dc, &r, brush);
            let _ = DeleteObject(brush.into());
        }
    }

    fn fill_rect(&self, x0: i32, y0: i32, x1: i32, y1: i32, col: COLORREF) {
        self.fill_px(
            RECT {
                left: self.px(x0),
                top: self.px(y0),
                right: self.px(x1),
                bottom: self.px(y1),
            },
            col,
        );
    }

    /// Draw `s` in a slot `max_w` units wide; returns the drawn width in
    /// units. Text that is too long is first drawn with tighter character
    /// spacing (up to a third of a character each), and cut with "..." only
    /// past that.
    fn text(&self, font: HFONT, x: i32, y: i32, max_w: i32, s: &str, col: COLORREF) -> i32 {
        let mut wide: Vec<u16> = s.encode_utf16().collect();
        if wide.is_empty() {
            return 0;
        }
        let left = self.px(x);
        let avail = self.px(x + max_w) - left;
        let need = text_width(self.dc, font, &wide);
        let n = wide.len() as i32;
        let squeeze = if need > avail {
            ((need - avail + n - 1) / n).min((self.ten_chars / 30).max(1))
        } else {
            0
        };
        // SAFETY: valid memory DC and font owned by `self`.
        unsafe {
            let _ = SelectObject(self.dc, font.into());
            let _ = SetTextColor(self.dc, col);
            SetTextCharacterExtra(self.dc, -squeeze);
            let mut r = RECT {
                left,
                top: self.px(y),
                right: left + avail,
                bottom: self.px(y + 20),
            };
            DrawTextW(
                self.dc,
                &mut wide,
                &mut r,
                DT_LEFT | DT_TOP | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS,
            );
            SetTextCharacterExtra(self.dc, 0);
        }
        let drawn = (need - squeeze * n).min(avail);
        (drawn * 60 + self.ten_chars - 1) / self.ten_chars
    }

    fn section(&self, x: i32, y: i32, col_w: i32, title: &str) {
        let mid_y = y + 5;
        self.fill_rect(x, mid_y, x + 6, mid_y + 1, COL_RULE);
        let used = self.text(self.font_bold, x + 9, y, col_w - 11, title, COL_TEXT);
        let after = x + 9 + used + 4;
        if after < x + col_w - 3 {
            self.fill_rect(after, mid_y, x + col_w - 3, mid_y + 1, COL_RULE);
        }
    }

    /// Label (12 characters) and value (the rest of the column, 22
    /// characters at the full panel's 210-unit columns).
    fn kv(&self, x: i32, y: i32, col_w: i32, label: &str, val: &str, col: COLORREF) {
        let val_x = x + 75;
        self.text(self.font_reg, x + 3, y, 70, label, COL_DIM);
        self.text(
            self.font_reg,
            val_x,
            y,
            (x + col_w - val_x - 2).max(20),
            val,
            col,
        );
    }

    fn graph(&self, s: &Snapshot, gx: i32, gy: i32, bars_max: usize, gh: i32) -> i32 {
        let gw = (bars_max as i32) * 3;
        self.fill_rect(gx, gy, gx + gw, gy + gh, COL_TRACK);
        self.fill_rect(gx, gy + gh / 2, gx + gw, gy + gh / 2 + 1, COL_RULE);
        let skip = s.bars_ms.len().saturating_sub(bars_max);
        let slice = &s.bars_ms[skip..];
        let start = bars_max.saturating_sub(slice.len());
        for (i, &ft) in slice.iter().enumerate() {
            let bx = gx + ((start + i) as i32) * 3;
            let frac = (f64::from(ft) / 66.67).clamp(0.06, 1.0);
            let bh = ((frac * gh as f64).round() as i32).clamp(1, gh);
            let col = if ft <= 34.0 {
                COL_GREEN
            } else if ft <= 50.0 {
                COL_AMBER
            } else {
                COL_RED
            };
            self.fill_rect(bx, gy + gh - bh, bx + 2, gy + gh, col);
        }
        gw
    }

    /// A bracket in each corner: the four places a drag resizes the panel. An
    /// arm is two characters long, the size [`Mouse::poll`] gives its corner,
    /// so the handle drawn is the one the mouse hits. Only in edit mode, where
    /// the panel is the thing being handled.
    fn grip(&self) {
        let (w, h) = (self.wide, self.tall);
        let arm = self.px(12);
        let t = (self.px(2)).max(1);
        let col = COL_CYAN;
        for (right, bottom) in [(false, false), (true, false), (false, true), (true, true)] {
            let (x, y) = (
                if right { w - t - arm } else { t },
                if bottom { h - t - t } else { t },
            );
            self.fill_rect(x, y, x + arm, y + t, col);
            let (x, y) = (
                if right { w - t - t } else { t },
                if bottom { h - t - arm } else { t },
            );
            self.fill_rect(x, y, x + t, y + arm, col);
        }
    }

    /// A bright frame just inside the panel's edge, clear of its text: edit
    /// mode is on.
    fn edit_frame(&self) {
        let (w, h) = (self.wide, self.tall);
        let (a, t) = (3, 2);
        self.fill_rect(a, a, w - a, a + t, COL_CYAN);
        self.fill_rect(a, h - a - t, w - a, h - a, COL_CYAN);
        self.fill_rect(a, a, a + t, h - a, COL_CYAN);
        self.fill_rect(w - a - t, a, w - a, h - a, COL_CYAN);
    }

    fn paint(&self, s: &Snapshot, mode: u8) {
        let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
        let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
        let compact = mode == MODE_COMPACT;
        let editing = panel_edit::editing();
        self.fill_px(
            RECT {
                left: 0,
                top: 0,
                right: self.w as i32,
                bottom: self.h as i32,
            },
            COL_BG,
        );

        if mode == MODE_FPS {
            let head = format!("{:5.1} FPS", s.fps);
            self.text(self.font_head, 9, 6, self.wide - 18, &head, fps_col(s.fps));
            if editing {
                self.edit_frame();
                self.grip();
            }
            return;
        }
        let head = format!("{:5.1} FPS  {:5.1} ms", s.fps, s.ms);
        self.text(self.font_head, 9, 6, HEAD_W, &head, fps_col(s.fps));
        // The size the title renders at, the output size, and what scales it;
        // just the size when it renders at the output size.
        let sizes = |upscaler: &str| {
            let [ow, oh] = s.output_size;
            let [rw, rh] = s.render_size;
            if s.render_size == s.output_size {
                format!("{ow}x{oh} [Native]")
            } else {
                format!("{rw}x{rh} -> {ow}x{oh} [{upscaler}]")
            }
        };
        let badge = if compact {
            format!(
                "{} | {}",
                sizes(s.upscaler.short),
                crate::framegen::hud_tag()
            )
        } else {
            format!(
                "VIctory {} | {} | {} | {}",
                env!("VICTORY_BUILD"),
                s.mode_tag,
                sizes(s.upscaler.name),
                crate::framegen::hud_tag()
            )
        };
        self.text(
            self.font_bold,
            BADGE_X,
            7,
            self.wide - BADGE_X - 9,
            &badge,
            COL_CYAN,
        );

        let vram_pct = if s.vram_budget > 0 {
            s.vram_used as f64 * 100.0 / s.vram_budget as f64
        } else {
            0.0
        };
        let gpu_idle = (s.c[1] / 1e3).min(s.ms);
        let gpu_busy = (s.ms - gpu_idle).max(0.0);
        let hitch_col = if s.hitches_10s == 0 {
            COL_GREEN
        } else {
            COL_RED
        };

        if compact {
            let gw = self.graph(s, 9, 21, 100, 14);
            let rx = 9 + gw + 6;
            self.text(
                self.font_reg,
                rx,
                22,
                self.wide - rx - 9,
                &format!("{} hitch", s.hitches_10s),
                hitch_col,
            );
            let strip = format!(
                "1% {:.1} | S {:.0} G {:.0}ms | V {:.1}/{:.1}G {:.0}% | R {:.1}G",
                s.low_1pct_fps,
                s.c[0] / 1e3,
                gpu_busy,
                gb(s.vram_used),
                gb(s.vram_budget),
                vram_pct,
                gb(s.working_bytes)
            );
            self.text(self.font_reg, 9, 38, self.wide - 18, &strip, COL_TEXT);
            let hw = format!("{} · {}", short_cpu(s.cpu), short_gpu(&s.adapter));
            self.text(self.font_reg, 9, 51, self.wide - 18, &hw, COL_DIM);
            if editing {
                self.edit_frame();
                self.grip();
            }
            return;
        }

        // ── Hardware line: CPU, GPU, RAM ──
        let mut x = 9;
        for (label, value) in [
            ("CPU", s.cpu.to_owned()),
            ("GPU", s.adapter.clone()),
            ("RAM", format!("{:.1} GB", gb(s.sys_total))),
        ] {
            let room = self.wide - 9 - x;
            if room < 30 {
                break;
            }
            self.text(self.font_reg, x, 21, 24, label, COL_DIM);
            x += 24;
            let used = self.text(self.font_reg, x, 21, room - 24, &value, COL_TEXT);
            x += used + 18;
        }

        let gx = 9;
        let gw = self.graph(s, gx, 35, 96, 14);
        let right_x = gx + gw + 10;
        let hitch_s = match s.last_hitch {
            Some((hms, ago)) => format!(
                "1% {:4.1}  Hitches: {} ({:.0}ms, {}s ago)",
                s.low_1pct_fps, s.hitches_10s, hms, ago
            ),
            None => format!(
                "1% {:4.1}  Hitches: 0  Max: {:.0}ms",
                s.low_1pct_fps, s.worst_ms
            ),
        };
        self.text(
            self.font_reg,
            right_x,
            36,
            self.wide - right_x - 9,
            &hitch_s,
            hitch_col,
        );

        let top_y = 55;
        let row_h = 12;
        let col_w = 210;
        let c1 = 9;
        let c2 = c1 + col_w + 6;
        let c3 = c2 + col_w + 6;
        let r = |row: i32| top_y + row * row_h;

        // ── Column 1: Frames & CPU ──
        self.section(c1, r(0), col_w, "Frames");
        self.kv(
            c1,
            r(1),
            col_w,
            "1% low",
            &format!("{:.1} FPS", s.low_1pct_fps),
            fps_col(s.low_1pct_fps),
        );
        self.kv(
            c1,
            r(2),
            col_w,
            "Worst",
            &format!("{:.1} ms", s.worst_ms),
            ms_col(s.worst_ms),
        );
        self.kv(
            c1,
            r(3),
            col_w,
            "Output",
            &format!("{}x{}", s.output_size[0], s.output_size[1]),
            COL_TEXT,
        );
        self.kv(
            c1,
            r(4),
            col_w,
            "Dropped",
            &format!("{} draws", count(s.dropped)),
            if s.dropped == 0 { COL_GREEN } else { COL_AMBER },
        );

        self.section(c1, r(6), col_w, "CPU");
        self.kv(
            c1,
            r(7),
            col_w,
            "VIctory",
            &format!("{:.0}% ({:.1} cores)", s.proc_cpu_pct, s.proc_cores),
            pct_col(s.proc_cpu_pct, 65.0, 85.0),
        );
        self.kv(
            c1,
            r(8),
            col_w,
            "Machine",
            &format!("{:.0}%", s.sys_cpu_pct),
            pct_col(s.sys_cpu_pct, 75.0, 92.0),
        );
        self.kv(
            c1,
            r(9),
            col_w,
            "Submit",
            &format!("{:.1} ms/f", s.c[0] / 1e3),
            ms_col(s.c[0] / 1e3),
        );
        self.kv(
            c1,
            r(10),
            col_w,
            "Copy prep",
            &format!("{:.1} ms/f", s.c[4] / 1e3),
            ms_col(s.c[4] / 1e3 * 1.4),
        );
        self.kv(
            c1,
            r(11),
            col_w,
            "xmem pool",
            &format!("V {:.1} GB  R {:.1} GB", gb(s.um_vram), gb(s.um_ram)),
            COL_GREEN,
        );
        self.text(
            self.font_reg,
            c1 + 3,
            r(12) + 1,
            col_w,
            "Drag to move  ·  corners resize",
            COL_DIM,
        );
        self.text(
            self.font_reg,
            c3 + 3,
            r(12) + 1,
            col_w,
            "F3 hide  Shift+F3 mode  F4 edit",
            COL_DIM,
        );
        if editing {
            self.edit_frame();
            self.grip();
        }

        // ── Column 2: GPU & VRAM ──
        self.section(c2, r(0), col_w, "GPU");
        self.kv(
            c2,
            r(1),
            col_w,
            "Draws",
            &format!("{}/f", count(s.c[9] as u64)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(2),
            col_w,
            "GPU / Wait",
            &format!("{:.1} / {:.1} ms", gpu_busy, s.c[3] / 1e3),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(3),
            col_w,
            "Prep / Tex",
            &format!("{:.1} / {:.1} ms", s.c[4] / 1e3, s.c[6] / 1e3),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(4),
            col_w,
            "Transfers",
            &format!("{:.1} MB/f up", mb(s.c[8] as u64 + s.c[7] as u64)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(5),
            col_w,
            "xmem maps",
            &format!(
                "{} direct / {} ref",
                count(s.um_inplace),
                count(s.um_refused)
            ),
            if s.um_refused == 0 {
                COL_GREEN
            } else {
                COL_AMBER
            },
        );

        self.section(c2, r(7), col_w, "GPU Memory");
        self.kv(
            c2,
            r(8),
            col_w,
            "VRAM",
            &format!(
                "{:.2}/{:.2} GB ({:.0}%)",
                gb(s.vram_used),
                gb(s.vram_budget),
                vram_pct
            ),
            pct_col(vram_pct, 82.0, 91.0),
        );
        self.kv(
            c2,
            r(9),
            col_w,
            "Shared GPU",
            &format!("{:.2} GB", gb(s.shared_used)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(10),
            col_w,
            "RT / Tex",
            &format!("{:.2} / {:.2} GB", gb(s.vram_rt), gb(s.vram_tex)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(11),
            col_w,
            "Buf / BVH",
            &format!("{:.2} / {:.2} GB", gb(s.vram_buf), gb(s.vram_bvh)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(12),
            col_w,
            "Tex queue",
            &format!("{} due / {} wait", count(s.tex_q_due), count(s.tex_q_wait)),
            if s.tex_q_due > 400 {
                COL_AMBER
            } else {
                COL_GREEN
            },
        );

        // ── Column 3: Translation & System Memory ──
        self.section(c3, r(0), col_w, "Translation");
        self.kv(
            c3,
            r(1),
            col_w,
            "Tex alive",
            &format!("{} handles", count(s.tex_alive_n)),
            COL_TEXT,
        );
        self.kv(
            c3,
            r(2),
            col_w,
            "Tex staging",
            &format!("{:.0} MB", mb(s.tex_staging)),
            COL_TEXT,
        );
        self.kv(
            c3,
            r(3),
            col_w,
            "Host lists",
            &format!("{} alive", count(s.host_lists_alive)),
            COL_TEXT,
        );
        self.kv(
            c3,
            r(4),
            col_w,
            "HUD cost",
            &format!("{:.0} us/f", s.overlay_us),
            COL_DIM,
        );

        self.section(c3, r(6), col_w, "Process & System");
        self.kv(
            c3,
            r(7),
            col_w,
            "Private",
            &format!("{:.2} GB", gb(s.private_bytes)),
            COL_TEXT,
        );
        self.kv(
            c3,
            r(8),
            col_w,
            "Working set",
            &format!("{:.2} GB", gb(s.working_bytes)),
            COL_TEXT,
        );

        let sys_used = s.sys_total.saturating_sub(s.sys_avail);
        let sys_pct = if s.sys_total > 0 {
            sys_used as f64 * 100.0 / s.sys_total as f64
        } else {
            0.0
        };
        let (pressure, pcol) = if s.mem_load_pct >= 92 || gb(s.sys_avail) < 2.0 {
            ("Critical", COL_RED)
        } else if s.mem_load_pct >= 82 || gb(s.sys_avail) < 4.5 {
            ("Elevated", COL_AMBER)
        } else {
            ("Normal", COL_GREEN)
        };
        self.kv(
            c3,
            r(9),
            col_w,
            "System RAM",
            &format!(
                "{:.1}/{:.1} GB ({:.0}%)",
                gb(sys_used),
                gb(s.sys_total),
                sys_pct
            ),
            pct_col(sys_pct, 80.0, 90.0),
        );
        self.kv(
            c3,
            r(10),
            col_w,
            "Available",
            &format!("{:.2} GB ({pressure})", gb(s.sys_avail)),
            pcol,
        );
        self.kv(
            c3,
            r(11),
            col_w,
            "Commit left",
            &format!("{:.1} GB", gb(s.commit_left)),
            COL_DIM,
        );
    }

    /// The settings menu: a row for each setting (scrolling past
    /// `MENU_ROWS`), the selected one marked and described below, and how
    /// to use it in the footer.
    fn paint_menu(&self, m: &menu::Menu, saved: bool) {
        let wide = MENU_WIDE as i32;
        self.fill_px(
            RECT {
                left: 0,
                top: 0,
                right: self.w as i32,
                bottom: self.h as i32,
            },
            COL_BG,
        );
        self.text(self.font_head, 9, 6, 300, "Settings", COL_TEXT);
        let shown = m.rows().min(MENU_ROWS);
        let first = m.selected.saturating_sub(shown - 1).min(m.rows() - shown);
        let count = format!("{}/{}", m.selected + 1, m.rows());
        self.text(self.font_reg, wide - 80, 8, 70, &count, COL_DIM);
        let mut y = MENU_HEAD as i32;
        for i in first..first + shown {
            let chosen = i == m.selected;
            if i >= m.settings.len() {
                let action = if i == m.settings.len() {
                    menu::Action::Restart
                } else {
                    menu::Action::Quit
                };
                if chosen {
                    self.fill_rect(3, y - 1, wide - 3, y + 14, COL_TRACK);
                    self.text(self.font_bold, 6, y, 10, ">", COL_CYAN);
                }
                let col = if chosen { COL_AMBER } else { COL_DIM };
                self.text(self.font_bold, 18, y, 400, action.label(), col);
                y += MENU_ROW as i32;
                continue;
            }
            let (val, default) = m.effective(i);
            let (val, col) = match (val.is_empty(), default) {
                _ if m.attention_for(i).is_some() => ("! needs attention".to_owned(), COL_RED),
                (true, _) => ("not set".to_owned(), COL_DIM),
                (false, true) => (format!("{val} (default)"), COL_DIM),
                (false, false) => (val.to_owned(), if chosen { COL_CYAN } else { COL_GREEN }),
            };
            if chosen {
                self.fill_rect(3, y - 1, wide - 3, y + 14, COL_TRACK);
                self.text(self.font_bold, 6, y, 10, ">", COL_CYAN);
            }
            let label = if chosen { COL_TEXT } else { COL_DIM };
            self.text(self.font_reg, 18, y, 290, &m.settings[i].name, label);
            self.text(self.font_reg, 320, y, 330, &val, col);
            y += MENU_ROW as i32;
        }
        self.fill_rect(9, y + 3, wide - 9, y + 4, COL_RULE);
        let help = match (m.settings.get(m.selected), m.action()) {
            (Some(_), _) if m.attention_for(m.selected).is_some() => {
                m.attention_for(m.selected).unwrap_or_default()
            }
            (Some(s), _) => s.help.as_str(),
            (None, Some(a)) => a.help(),
            _ => "",
        };
        self.text(self.font_reg, 9, y + 8, wide - 18, help, COL_TEXT);
        let footer = if saved {
            "Up/Down select  Left/Right change  Del reset  Enter apply  F1 close"
        } else {
            "VICTORY_MENU_FILE is not set: changes are not saved"
        };
        self.text(self.font_reg, 9, y + 26, wide - 18, footer, COL_DIM);
        self.text(
            self.font_reg,
            9,
            y + 40,
            wide - 18,
            "Changes are saved at once; they apply when the game restarts.",
            COL_AMBER,
        );
    }

    fn copy_to_upload(&self, dst: *mut u8, pitch: usize) {
        let row_bytes = (self.w as usize) * 4;
        // SAFETY: `self.bits` is a top-down `w * h * 4` BGRA DIB and `dst` is `pitch * h`.
        unsafe {
            for y in 0..self.h as usize {
                std::ptr::copy_nonoverlapping(
                    self.bits.add(y * row_bytes),
                    dst.add(y * pitch),
                    row_bytes,
                );
            }
        }
    }
}

fn compile_shader(entry: PCSTR, target: PCSTR) -> windows::core::Result<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: static HLSL source and entry names.
    let status = unsafe {
        D3DCompile(
            SHADER_SRC.as_ptr().cast(),
            SHADER_SRC.len(),
            s!("victory-hud"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    // A shader that does not compile would just hide the panel: say why.
    if let Some(blob) = &errors {
        // SAFETY: the compiler's own message blob, alive while `blob` is.
        let text = unsafe {
            String::from_utf8_lossy(std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            ))
        };
        let text = text.trim();
        if !text.is_empty() {
            tracing::warn!(message = %text, "panel: shader message");
        }
    }
    status?;
    code.ok_or_else(windows::core::Error::empty)
}

/// What the HUD's pixels do to the title's: drawn over it, with a straight
/// alpha.
fn hud_blend() -> D3D12_RENDER_TARGET_BLEND_DESC {
    D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: true.into(),
        LogicOpEnable: false.into(),
        SrcBlend: D3D12_BLEND_SRC_ALPHA,
        DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
    }
}

/// A pipeline the HUD draws through: the panel's mesh and the cat's quad share
/// the root signature, so they only differ by their shaders.
fn hud_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    vs: &ID3DBlob,
    ps: &ID3DBlob,
    format: DXGI_FORMAT,
) -> Option<ID3D12PipelineState> {
    // SAFETY: plain D3D12 pipeline creation from live shader bytecode.
    unsafe {
        let code = |b: &ID3DBlob| D3D12_SHADER_BYTECODE {
            pShaderBytecode: b.GetBufferPointer(),
            BytecodeLength: b.GetBufferSize(),
        };
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            VS: code(vs),
            PS: code(ps),
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        desc.RTVFormats[0] = format;
        desc.BlendState.RenderTarget[0] = hud_blend();
        device.CreateGraphicsPipelineState(&desc).ok()
    }
}

/// A texture the HUD's shaders sample, with its own one-view heap: it waits in
/// `COPY_DEST` for its first copy.
fn hud_texture(
    device: &ID3D12Device,
    w: u32,
    h: u32,
) -> Option<(ID3D12Resource, ID3D12DescriptorHeap)> {
    // SAFETY: plain D3D12 texture and descriptor heap creation.
    unsafe {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(w),
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        let mut texture: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut texture,
            )
            .ok()?;
        let texture = texture?;
        let srv_heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .ok()?;
        device.CreateShaderResourceView(
            &texture,
            None,
            srv_heap.GetCPUDescriptorHandleForHeapStart(),
        );
        Some((texture, srv_heap))
    }
}

struct GpuHud {
    format: DXGI_FORMAT,
    mode: u8,
    advance: i32,
    w: u32,
    h: u32,
    pitch: u32,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    srv_heap: ID3D12DescriptorHeap,
    texture: ID3D12Resource,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    gdi: GdiSurface,
    turn: usize,
    fresh: bool,
    initialized: bool,
    /// oneko's cat, when its shaders and texture could be made.
    cat: Option<CatHud>,
}

// SAFETY: free-threaded D3D12 resources + GdiSurface accessed only under presenter lock.
unsafe impl Send for GpuHud {}

impl GpuHud {
    fn new(host: &Host, format: DXGI_FORMAT, mode: u8, advance: i32) -> Option<Self> {
        let (wide, tall) = match mode {
            MODE_COMPACT => COMPACT_SIZE,
            MODE_FPS => FPS_SIZE,
            MODE_MENU => menu_size(
                MENU.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .map_or(1, |m| m.rows()),
            ),
            _ => FULL_SIZE,
        };
        let gdi = GdiSurface::new(wide, tall, advance)?;
        let (w, h) = (gdi.w, gdi.h);
        let vs = compile_shader(s!("vs"), s!("vs_5_1")).ok()?;
        let ps = compile_shader(s!("ps"), s!("ps_5_1")).ok()?;
        let pitch = (w * 4).next_multiple_of(256);
        let upload_bytes = u64::from(pitch) * u64::from(h);
        let uploads = (0..UPLOADS)
            .map(|_| host.upload_buffer(upload_bytes))
            .collect::<Option<Vec<_>>>()?;
        // SAFETY: plain D3D12 pipeline, texture, and SRV heap creation.
        unsafe {
            let device = &host.device;
            let bytes = |b: &ID3DBlob| {
                std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
            };
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes(&vs)).ok()?;
            let pso = hud_pipeline(device, &root, &vs, &ps, format)?;

            let (texture, srv_heap) = hud_texture(device, w, h)?;
            let cat = CatHud::new(host, format, &root);

            Some(Self {
                format,
                mode,
                advance,
                w,
                h,
                pitch,
                root,
                pso,
                srv_heap,
                texture,
                uploads,
                gdi,
                turn: 0,
                fresh: false,
                initialized: false,
                cat,
            })
        }
    }

    fn update(&mut self, snapshot: Option<&Snapshot>) {
        if self.mode == MODE_MENU {
            let guard = MENU.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = guard.as_ref() {
                self.gdi.paint_menu(m, menu_file().is_some());
            }
        } else if let Some(snapshot) = snapshot {
            self.gdi.paint(snapshot, self.mode);
        }
        self.turn = (self.turn + 1) % UPLOADS;
        self.gdi
            .copy_to_upload(self.uploads[self.turn].1, self.pitch as usize);
        self.fresh = true;
    }
}

/// oneko's cat in edit mode: one 32 x 32 texture of the frame it is on, drawn
/// as a quad wherever in the window it has walked to.
struct CatHud {
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    texture: ID3D12Resource,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    turn: usize,
    /// The frame in the texture, or [`NO_FRAME`] before the first one.
    frame: u8,
    /// Whether the texture has been made the shader's already.
    ready: bool,
}

const NO_FRAME: u8 = u8::MAX;

impl CatHud {
    fn new(host: &Host, format: DXGI_FORMAT, root: &ID3D12RootSignature) -> Option<CatHud> {
        let vs = compile_shader(s!("cat_vs"), s!("vs_5_1")).ok()?;
        let ps = compile_shader(s!("cat_ps"), s!("ps_5_1")).ok()?;
        let pitch = (neko::SPRITE as u32 * 4).next_multiple_of(256);
        let bytes = u64::from(pitch) * neko::SPRITE as u64;
        let uploads = (0..UPLOADS)
            .map(|_| host.upload_buffer(bytes))
            .collect::<Option<Vec<_>>>()?;
        let pso = hud_pipeline(&host.device, root, &vs, &ps, format)?;
        let (texture, heap) = hud_texture(&host.device, neko::SPRITE as u32, neko::SPRITE as u32)?;
        Some(CatHud {
            pso,
            heap,
            texture,
            uploads,
            turn: 0,
            frame: NO_FRAME,
            ready: false,
        })
    }

    /// Draws the frame in `pose`, over the title and anything else on it.
    fn draw(&mut self, cmd: &ID3D12GraphicsCommandList, pose: neko::Pose, window: (u32, u32)) {
        // SAFETY: open command list, live backbuffer in RENDER_TARGET, and the
        // resources this HUD made.
        unsafe {
            if self.frame != pose.frame {
                self.upload(cmd, pose.frame);
            }
            cmd.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            cmd.SetPipelineState(&self.pso);
            // The shader's `panel` and `window` float4s: the cat's size, its
            // place, and the window it sits on.
            let mut dims = [0.0f32; 8];
            dims[0] = pose.size as f32;
            dims[1] = pose.size as f32;
            dims[3] = 1.0;
            dims[4] = pose.left as f32;
            dims[5] = pose.top as f32;
            dims[6] = window.0 as f32;
            dims[7] = window.1 as f32;
            cmd.SetGraphicsRoot32BitConstants(0, dims.len() as u32, dims.as_ptr().cast(), 0);
            cmd.SetGraphicsRootDescriptorTable(1, self.heap.GetGPUDescriptorHandleForHeapStart());
            cmd.DrawInstanced(6, 1, 0, 0);
        }
    }

    /// Copies one of oneko's frames into the texture, in its own colours.
    fn upload(&mut self, cmd: &ID3D12GraphicsCommandList, frame: u8) {
        let sprite = neko::sprite(frame);
        let side = neko::SPRITE as usize;
        let pitch = (side * 4).next_multiple_of(256);
        let turn = self.turn;
        self.turn = (self.turn + 1) % UPLOADS;
        let (source, bits) = &self.uploads[turn];
        // SAFETY: `bits` is `pitch * side` bytes of this HUD's upload buffer,
        // and `sprite` is one 32 x 32 frame.
        unsafe {
            for (k, index) in sprite.iter().enumerate() {
                let colour = if *index == neko::CLEAR {
                    [0; 4]
                } else {
                    neko::PALETTE[*index as usize]
                };
                let at = (k / side) * pitch + (k % side) * 4;
                std::ptr::copy_nonoverlapping(colour.as_ptr(), bits.add(at), 4);
            }
            if self.ready {
                cmd.ResourceBarrier(&[transition(
                    &self.texture,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
            }
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(source),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                            Width: side as u32,
                            Height: side as u32,
                            Depth: 1,
                            RowPitch: pitch as u32,
                        },
                    },
                },
            };
            cmd.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            cmd.ResourceBarrier(&[transition(
                &self.texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )]);
        }
        self.ready = true;
        self.frame = frame;
    }
}

/// The window the panel is drawn in: its client size, and its handle, for the
/// mouse.
pub(super) struct Window {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) hwnd: HWND,
}

pub(super) struct Panel {
    since: Instant,
    frames: u32,
    last: Instant,
    worst: f64,
    cost: Duration,
    before: Counters,
    cpu: CpuClock,
    frame_times_ms: VecDeque<f32>,
    hitches: VecDeque<Instant>,
    last_hitch: Option<(f64, Instant)>,
    adapter: Option<String>,
    output_size: [u32; 2],
    snapshot: Option<Snapshot>,
    changed: bool,
    gpu: Option<GpuHud>,
    /// Replaced HUDs and the presents since, released after `RETIRE_AFTER`.
    retired: Vec<(GpuHud, u32)>,
    /// The (format, mode, scale, edit) a HUD failed to build for; not retried.
    failed: Option<(DXGI_FORMAT, u8, i32, bool)>,
    keys: Hotkeys,
    menu_keys: MenuKeys,
    mouse: Mouse,
    /// Edit mode when the panel was last drawn, to ask for the cursor on a
    /// change only.
    editing: bool,
}

impl Panel {
    pub(super) fn new() -> Panel {
        let now = Instant::now();
        Panel {
            since: now,
            frames: 0,
            last: now,
            worst: 0.0,
            cost: Duration::ZERO,
            before: Counters::default(),
            cpu: CpuClock::default(),
            frame_times_ms: VecDeque::with_capacity(WINDOW_SAMPLES + 8),
            hitches: VecDeque::new(),
            last_hitch: None,
            adapter: None,
            output_size: [2560, 1440],
            snapshot: None,
            changed: false,
            gpu: None,
            retired: Vec::new(),
            failed: None,
            keys: Hotkeys::default(),
            menu_keys: MenuKeys::default(),
            mouse: Mouse::default(),
            editing: false,
        }
    }

    pub(super) fn frame(&mut self, line: bool) {
        self.keys.poll();
        self.menu_keys.poll();
        if menu_open() {
            self.frames = 0;
            return;
        }
        let mode = mode_cell().load(Ordering::Relaxed);
        if mode == MODE_HIDDEN {
            self.frames = 0;
            return;
        }
        let now = Instant::now();
        if self.frames == 0 && now.saturating_duration_since(self.last) > 2 * EVERY {
            self.since = now;
            self.last = now;
            self.worst = 0.0;
            self.before = Counters::now();
            self.cpu.sample(now);
            self.frames = 0;
        }
        let dt_ms = now.saturating_duration_since(self.last).as_secs_f64() * 1e3;
        self.last = now;
        if self.frames > 0 && dt_ms > 0.05 && dt_ms < 5000.0 {
            self.worst = self.worst.max(dt_ms);
            if self.frame_times_ms.len() >= WINDOW_SAMPLES {
                self.frame_times_ms.pop_front();
            }
            self.frame_times_ms.push_back(dt_ms as f32);
            if dt_ms >= HITCH_MS {
                self.hitches.push_back(now);
                self.last_hitch = Some((dt_ms, now));
            }
        }
        while self
            .hitches
            .front()
            .is_some_and(|t| now.saturating_duration_since(*t) > Duration::from_secs(10))
        {
            self.hitches.pop_front();
        }
        self.frames += 1;

        let elapsed = now.saturating_duration_since(self.since);
        if elapsed < EVERY && !(line && elapsed * 2 >= EVERY) {
            return;
        }
        let Some(host) = super::host() else { return };
        let frames = f64::from(self.frames.max(1));
        let secs = elapsed.as_secs_f64().max(1e-4);
        let ms = secs * 1e3 / frames;
        let fps = 1e3 / ms.max(0.001);

        let counters = Counters::now();
        let c = counters.since(self.before, frames);
        self.before = counters;

        self.cpu.sample(now);

        let low_1pct_fps = if !self.frame_times_ms.is_empty() {
            let mut sorted: Vec<f32> = self.frame_times_ms.iter().copied().collect();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let idx = ((sorted.len() as f64 * 0.99).floor() as usize).min(sorted.len() - 1);
            1e3 / f64::from(sorted[idx]).max(0.001)
        } else {
            fps
        };

        let (working_bytes, private_bytes) = process_memory();
        let [vram_budget, vram_used, _, shared_used] = host.video_memory().unwrap_or_default();
        let (sys_total, sys_avail, commit_left, mem_load_pct) = system_ram();
        let tex_alive_n = crate::resource::HOST_TEXTURES[0].load(Ordering::Relaxed);
        let all_tex = crate::resource::HOST_TEXTURES[1].load(Ordering::Relaxed);
        let filled_tex = crate::resource::KINDS[1].load(Ordering::Relaxed);
        let vram_rt = all_tex.saturating_sub(filled_tex);
        let pool_bytes = crate::pool::memory()[0] << 20;
        let vram_tex = filled_tex.max(pool_bytes);
        let [vram_buf, vram_bvh] = crate::shadow::vram_breakdown();
        let tex_q_due = crate::draw::HEAP_TEXTURES_QUEUE[1].load(Ordering::Relaxed);
        let tex_q_wait = crate::draw::HEAP_TEXTURES_QUEUE[2].load(Ordering::Relaxed);
        let tex_staging = crate::texture::live_staging_bytes();
        let host_lists_alive = super::ALIVE[0].load(Ordering::Relaxed);
        let (um_ram, um_vram, um_inplace, um_refused) = crate::um::panel_counts();
        let adapter = self.adapter.get_or_insert_with(|| gpu_name(host)).clone();

        let mode_tag = if crate::pipeline::builder_runs() {
            "xmem RT".to_owned()
        } else {
            "xmem".to_owned()
        };
        let upscaler = upscaler();

        let bars_start = self.frame_times_ms.len().saturating_sub(GRAPH_BARS);
        let bars_ms: Vec<f32> = self
            .frame_times_ms
            .iter()
            .skip(bars_start)
            .copied()
            .collect();
        let overlay_us = self.cost.as_secs_f64() * 1e6 / frames;

        self.snapshot = Some(Snapshot {
            fps,
            ms,
            low_1pct_fps,
            worst_ms: self.worst.max(ms),
            hitches_10s: self.hitches.len(),
            last_hitch: self
                .last_hitch
                .map(|(hms, at)| (hms, now.saturating_duration_since(at).as_secs())),
            output_size: self.output_size,
            render_size: upscaler.render_size(self.output_size),
            upscaler,
            mode_tag,
            proc_cpu_pct: self.cpu.proc_pct,
            proc_cores: self.cpu.proc_cores,
            sys_cpu_pct: self.cpu.sys_pct,
            c,
            dropped: crate::draw::dropped_now(),
            overlay_us,
            adapter,
            cpu: cpu_name(),
            vram_used,
            vram_budget,
            shared_used,
            vram_rt,
            vram_tex,
            vram_buf,
            vram_bvh,
            tex_alive_n,
            tex_q_due,
            tex_q_wait,
            tex_staging,
            host_lists_alive,
            um_ram,
            um_vram,
            um_inplace,
            um_refused,
            private_bytes,
            working_bytes,
            sys_total,
            sys_avail,
            commit_left,
            mem_load_pct,
            bars_ms,
        });
        self.changed = true;
        self.since = now;
        self.frames = 0;
        self.worst = 0.0;
        self.cost = now.elapsed();
    }

    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        window: Window,
        frame: (u32, u32),
        format: DXGI_FORMAT,
    ) {
        let (width, height, hwnd) = (window.width, window.height, window.hwnd);
        // The title's output, which its render size is a scale of; `width` x
        // `height` is only where the panel goes (the window with black bars).
        self.output_size = [frame.0, frame.1];
        for (_, presents) in &mut self.retired {
            *presents += 1;
        }
        self.retired
            .retain(|(_, presents)| *presents <= RETIRE_AFTER);
        let in_menu = menu_open();
        let mode = if in_menu {
            MODE_MENU
        } else {
            mode_cell().load(Ordering::Relaxed)
        };
        if mode == MODE_HIDDEN {
            // A hidden panel is not edited: the title gets the mouse back.
            if panel_edit::editing() {
                panel_edit::set_editing(false);
                self.editing = false;
                ask_for_cursor(hwnd);
            }
            return;
        }
        let snapshot = self.snapshot.as_ref();
        if snapshot.is_none() && !in_menu {
            return;
        }
        let began = Instant::now();
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();

        let advance = if in_menu {
            let rows = MENU
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map_or(1, |m| m.rows());
            menu_advance(width, height, rows)
        } else {
            advance_for(height)
        };
        // Edit mode is drawn into the HUD, so it is part of what it is built for.
        let editing = panel_edit::editing();
        if editing != self.editing {
            self.editing = editing;
            ask_for_cursor(hwnd);
            // The mouse is mapped from the client area onto the surface the
            // panel is drawn on; say the two once, so a handle that is still
            // off can be traced to the numbers.
            let mut client = RECT::default();
            // SAFETY: the window this panel is drawn in; `client` is ours.
            if unsafe { GetClientRect(hwnd, &mut client) }.is_ok() {
                tracing::info!(
                    surface = ?(width, height),
                    client = ?(client.right - client.left, client.bottom - client.top),
                    "panel: mouse mapped onto the surface the panel is drawn on"
                );
            }
        }
        let key = (format, mode, advance, editing);
        if self.failed == Some(key) {
            return;
        }
        if self
            .gpu
            .as_ref()
            .is_none_or(|g| (g.format, g.mode, g.advance) != (key.0, key.1, key.2))
        {
            if let Some(old) = self.gpu.take() {
                self.retired.push((old, 0));
            }
            self.gpu = GpuHud::new(host, format, mode, advance);
            self.failed = self.gpu.is_none().then_some(key);
            self.changed = true;
        }
        let Some(gpu) = &mut self.gpu else { return };
        let menu_changed = MENU_CHANGED.swap(false, Ordering::Relaxed);
        if std::mem::take(&mut self.changed) || menu_changed || !gpu.initialized {
            gpu.update(snapshot);
        }

        // The edge gap follows the resolution only, so it stays the same in
        // every corner and at every F3 +/- size.
        let margin = (MARGIN * base_advance(height) + 3) / 6;
        let draw_w = gpu.w.min(width.saturating_sub(margin as u32 * 2).max(1));
        let draw_h = gpu.h.min(height.saturating_sub(margin as u32 * 2).max(1));
        let corner = CORNER.load(Ordering::Relaxed);
        let place = |size: u32, room: u32, far: bool| {
            let slack = room.saturating_sub(size) as i32;
            if far {
                (slack - margin).max(0)
            } else {
                margin.min(slack)
            }
        };
        let at = |draw_w: u32, draw_h: u32| -> (i32, i32) {
            if in_menu {
                // Centred in the window.
                (
                    (width.saturating_sub(draw_w) / 2) as i32,
                    (height.saturating_sub(draw_h) / 2) as i32,
                )
            } else if FREE.load(Ordering::Relaxed) != 0 {
                // Where `F4` or a drag put it, kept inside the window. The
                // clamped place is written back, so a step over an edge need
                // not be undone.
                let settle = |at: &AtomicI32, size: u32, room: u32| {
                    let v = at
                        .load(Ordering::Relaxed)
                        .clamp(0, room.saturating_sub(size) as i32);
                    at.store(v, Ordering::Relaxed);
                    v
                };
                (
                    settle(&FREE_X, draw_w, width),
                    settle(&FREE_Y, draw_h, height),
                )
            } else {
                (
                    place(draw_w, width, corner & CORNER_RIGHT != 0),
                    place(draw_h, height, corner & CORNER_BOTTOM != 0),
                )
            }
        };
        let (mut x, mut y) = at(draw_w, draw_h);
        // A drag moves the panel in the frame it happens; a resize changes the
        // character width, and the next frame's size with it.
        if !in_menu
            && self
                .mouse
                .poll(hwnd, (width, height), (x, y), (draw_w, draw_h), advance, editing)
        {
            (x, y) = at(draw_w, draw_h);
        }
        // The drag bends the cloth and makes the panel a little see-through; in
        // the menu there is nothing to drag.
        let shape = (draw_w, draw_h);
        let (cloth, fade) = if in_menu {
            (Wobble::flat(shape), 1.0)
        } else {
            (self.mouse.wobble.points(shape), self.mouse.fade)
        };
        WINDOW[0].store(width as i32, Ordering::Relaxed);
        WINDOW[1].store(height as i32, Ordering::Relaxed);
        LAST_PLACE[0].store(x, Ordering::Relaxed);
        LAST_PLACE[1].store(y, Ordering::Relaxed);

        // oneko's cat is out in edit mode only: it runs the whole window after
        // the cursor, in its own frames, and settles when the cursor rests. It
        // has a quad of its own, so moving it does not draw the panel again.
        let cat = if editing && !in_menu {
            Some(neko::tick(
                Instant::now(),
                cursor_in(hwnd, (width, height)),
                (width, height),
                cat_scale(height),
            ))
        } else {
            None
        };

        let cmd = &list.list;
        // SAFETY: open command list, live backbuffer in COPY_DEST, live HUD resources.
        unsafe {
            if std::mem::take(&mut gpu.fresh) {
                if gpu.initialized {
                    cmd.ResourceBarrier(&[transition(
                        &gpu.texture,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&gpu.uploads[gpu.turn].0),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                                Width: gpu.w,
                                Height: gpu.h,
                                Depth: 1,
                                RowPitch: gpu.pitch,
                            },
                        },
                    },
                };
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&gpu.texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                };
                cmd.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                cmd.ResourceBarrier(&[transition(
                    &gpu.texture,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
                gpu.initialized = true;
            }

            cmd.ResourceBarrier(&[transition(
                back,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            let rtv = host.rtv(Some(back), None);
            cmd.OMSetRenderTargets(1, Some(&rtv), false, None);
            cmd.SetDescriptorHeaps(&[Some(gpu.srv_heap.clone())]);
            cmd.SetGraphicsRootSignature(&gpu.root);
            cmd.SetPipelineState(&gpu.pso);
            // The shader's `panel` and `window` float4s, then the cloth's
            // 4 x 4 points packed two to a float4.
            let mut dims = [0.0f32; 8 + POINTS * 2];
            dims[0] = draw_w as f32;
            dims[1] = draw_h as f32;
            dims[2] = gpu.gdi.ten_chars as f32 / 60.0;
            dims[3] = fade;
            dims[4] = x as f32;
            dims[5] = y as f32;
            dims[6] = width as f32;
            dims[7] = height as f32;
            for (k, point) in cloth.iter().enumerate() {
                dims[8 + k * 2] = point.0;
                dims[9 + k * 2] = point.1;
            }
            cmd.SetGraphicsRoot32BitConstants(0, dims.len() as u32, dims.as_ptr().cast(), 0);
            cmd.SetGraphicsRootDescriptorTable(
                1,
                gpu.srv_heap.GetGPUDescriptorHandleForHeapStart(),
            );
            // The whole window, not the panel's rect: the cloth may bend the
            // panel past it, and the clip volume would cut that off.
            cmd.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: width as f32,
                Height: height as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            cmd.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: width as i32,
                bottom: height as i32,
            }]);
            cmd.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            cmd.DrawInstanced(6 * MESH_X * MESH_Y, 1, 0, 0);
            // oneko's cat, over everything: its own quad and its own frame.
            if let (Some(pose), Some(cat)) = (cat, &mut gpu.cat) {
                cat.draw(cmd, pose, (width, height));
            }
            cmd.ResourceBarrier(&[transition(
                back,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
        }
        self.cost += began.elapsed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(stress: bool) -> Snapshot {
        let g = |v: f64| (v * (1u64 << 30) as f64) as u64;
        let mut c = [0.0; COUNTERS];
        c[0] = if stress { 88_400.0 } else { 28_000.0 };
        c[1] = if stress { 0.0 } else { 20_100.0 };
        c[3] = 3_400.0;
        c[4] = if stress { 41_700.0 } else { 9_300.0 };
        c[6] = 2_800.0;
        c[8] = if stress { 412.6 } else { 61.2 } * (1u64 << 20) as f64;
        c[9] = if stress { 31_877.0 } else { 10_599.0 };
        let bars = (0..GRAPH_BARS)
            .map(|i| {
                let base = if stress { 70.0 } else { 30.0 };
                base * (0.8 + ((i * 37) % 11) as f32 / 20.0) + if i % 17 == 0 { 90.0 } else { 0.0 }
            })
            .collect();
        Snapshot {
            fps: if stress { 9.4 } else { 7.8 },
            ms: if stress { 106.7 } else { 128.4 },
            low_1pct_fps: if stress { 4.1 } else { 8.3 },
            worst_ms: if stress { 1250.3 } else { 238.5 },
            hitches_10s: if stress { 120 } else { 15 },
            last_hitch: Some(if stress { (1250.0, 3) } else { (239.0, 0) }),
            output_size: if stress { [3840, 2160] } else { [2560, 1440] },
            render_size: if stress { [1920, 1080] } else { [2560, 1440] },
            upscaler: if stress {
                &Upscaler {
                    scale: 0.5,
                    name: "FSR 4 Performance",
                    short: "FSR4 P",
                }
            } else {
                &Upscaler {
                    scale: 1.0,
                    name: "Built in",
                    short: "Built in",
                }
            },
            mode_tag: "xmem RT".to_owned(),
            proc_cpu_pct: if stress { 97.0 } else { 52.0 },
            proc_cores: if stress { 15.6 } else { 4.1 },
            sys_cpu_pct: if stress { 99.0 } else { 80.0 },
            c,
            dropped: if stress { 1834 } else { 0 },
            overlay_us: if stress { 1210.0 } else { 433.0 },
            adapter: if stress {
                "AMD Radeon RX 7900 XTX (RADV NAVI31)"
            } else {
                "AMD Radeon RX 9070 XT (RADV GFX1201)"
            }
            .to_owned(),
            cpu: if stress {
                "AMD Ryzen 9 7950X3D 16-Core"
            } else {
                cpu_name()
            },
            vram_used: g(if stress { 23.41 } else { 11.58 }),
            vram_budget: g(if stress { 23.98 } else { 14.52 }),
            shared_used: g(if stress { 18.02 } else { 11.66 }),
            vram_rt: g(if stress { 3.12 } else { 1.68 }),
            vram_tex: g(if stress { 17.88 } else { 6.19 }),
            vram_buf: g(if stress { 1.21 } else { 0.09 }),
            vram_bvh: g(if stress { 0.98 } else { 0.14 }),
            tex_alive_n: if stress { 1_284_551 } else { 55_128 },
            tex_q_due: if stress { 12_045 } else { 1 },
            tex_q_wait: if stress { 99_231 } else { 22_713 },
            tex_staging: if stress { 2048 } else { 327 } << 20,
            host_lists_alive: if stress { 18_450 } else { 2961 },
            um_ram: g(if stress { 31.0 } else { 9.5 }),
            um_vram: g(if stress { 12.3 } else { 2.3 }),
            um_inplace: if stress { 148_211 } else { 21_914 },
            um_refused: if stress { 2390 } else { 37 },
            private_bytes: g(if stress { 22.6 } else { 3.23 }),
            working_bytes: g(if stress { 24.1 } else { 3.29 }),
            sys_total: g(if stress { 62.7 } else { 30.4 }),
            sys_avail: g(if stress { 1.52 } else { 9.71 }),
            commit_left: g(if stress { 3.4 } else { 16.9 }),
            mem_load_pct: if stress { 97 } else { 68 },
            bars_ms: bars,
        }
    }

    /// The cloth: a drag leaves the panel bent, the bend stays bounded, and
    /// letting go brings it flat again.
    #[test]
    fn wobble_bends_and_settles() {
        let size = (660, 216);
        let mut cloth = Wobble::default();
        cloth.press((0, 0), size, (100, 60), false);
        assert!(cloth.live);
        let mut most = 0.0f32;
        for _ in 0..20 {
            cloth.drive(40.0, 0.0, size, 0, 16.0);
            for (point, still) in cloth.pos.iter().zip(Wobble::flat(size)) {
                most = most
                    .max((point.0 - still.0).abs())
                    .max((point.1 - still.1).abs());
            }
        }
        assert!(most > 2.0 && most < 200.0, "trail {most}");
        // Let go, it eases home: the cloth must not swing past flat on the way.
        let centre = |cloth: &Wobble| {
            cloth
                .pos
                .iter()
                .zip(Wobble::flat(size))
                .map(|(point, still)| point.0 - still.0)
                .sum::<f32>()
                / POINTS as f32
        };
        let from = centre(&cloth);
        let mut past = 0.0f32;
        for _ in 0..60 {
            cloth.settle(size, 16.0);
            past = past.max(centre(&cloth) * -from.signum());
        }
        assert!(past < 0.5, "swung {past} past flat");
        assert!(!cloth.live, "still springing");
        assert_eq!(cloth.points(size), Wobble::flat(size));
    }

    /// A resize only bends the edge it moves: the opposite corner's edges stay
    /// where they were.
    #[test]
    fn wobble_pins_a_still_edge() {
        let mut cloth = Wobble::default();
        cloth.press((0, 0), (660, 216), (660, 216), true);
        let size = (700, 230);
        let frozen = FREEZE_TOP | FREEZE_LEFT;
        cloth.drive(0.0, 0.0, size, frozen, 16.0);
        let flat = Wobble::flat(size);
        for (k, point) in cloth.pos.iter().enumerate() {
            if k / GRID < GRID - 1 {
                assert_eq!(point.1, flat[k].1, "point {k} y");
            }
            if k % GRID < GRID - 1 {
                assert_eq!(point.0, flat[k].0, "point {k} x");
            }
        }
    }
    fn write_bmp(path: &std::path::Path, surf: &GdiSurface) {
        let (w, h) = (surf.w, surf.h);
        let size = (w * h * 4) as usize;
        let mut out = Vec::with_capacity(54 + size);
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&(54 + size as u32).to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&54u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&(w as i32).to_le_bytes());
        out.extend_from_slice(&(-(h as i32)).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(&[0; 24]);
        // SAFETY: the DIB is `w * h * 4` bytes.
        out.extend_from_slice(unsafe { std::slice::from_raw_parts(surf.bits, size) });
        std::fs::write(path, out).unwrap();
    }

    /// Renders the HUD with GDI into BMPs in the folder `VICTORY_PANEL_PREVIEW`
    /// names, for a look at the layout without the game:
    /// `cargo test -p victory-gpu panel::tests::preview -- --ignored`.
    #[test]
    #[ignore]
    fn preview() {
        let dir = std::path::PathBuf::from(
            std::env::var("VICTORY_PANEL_PREVIEW").unwrap_or_else(|_| ".".to_owned()),
        );
        for (name, height) in [("1080p", 1080u32), ("1440p", 1440), ("2160p", 2160)] {
            for step in [-2, 0, 2] {
                let advance = base_advance(height) + step;
                for (mode, (wide, tall), mode_name) in [
                    (MODE_FULL, FULL_SIZE, "full"),
                    (MODE_COMPACT, COMPACT_SIZE, "compact"),
                    (MODE_FPS, FPS_SIZE, "fps"),
                ] {
                    for stress in [false, true] {
                        let surf = GdiSurface::new(wide, tall, advance).unwrap();
                        surf.paint(&sample(stress), mode);
                        let tag = if stress { "stress" } else { "shot" };
                        write_bmp(
                            &dir.join(format!("{name}-{step:+}-{mode_name}-{tag}.bmp")),
                            &surf,
                        );
                    }
                }
            }
        }
    }
}
