//! Microsoft user32.dll overrides.
//!
//! Window, message and display APIs. The title imports many of these for
//! window creation and input. Where the host's own user32 is compatible,
//! we pass through via HostPolicy; here we implement the ones whose console
//! semantics differ or that are needed before host pass-through is active.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::os::raw::c_int;

use crate::{hle_export, registry};

type HWND = isize;
type HDC = isize;
type LPARAM = isize;
type LRESULT = isize;
type WPARAM = usize;

/// `RegisterClassExA`: registers a window class. We accept and return a
/// non-zero atom so the title thinks it succeeded.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn RegisterClassExA(_: *const c_void) -> u16 {
    1
}

/// `CreateWindowExA`: creates a window. We return a dummy HWND so the title
/// can proceed; the real window is managed by VIctory's display module.
#[allow(clippy::unnecessary_wraps, clippy::too_many_arguments)]
pub extern "system" fn CreateWindowExA(
    _ex_style: u32,
    _class: *const u8,
    _title: *const u8,
    _style: u32,
    _x: i32,
    _y: i32,
    _width: i32,
    _height: i32,
    _parent: HWND,
    _menu: *mut c_void,
    _instance: *mut c_void,
    _param: *mut c_void,
) -> HWND {
    1 // dummy non-NULL handle
}

/// `CreateWindowExW`: wide variant of CreateWindowExA.
#[allow(clippy::unnecessary_wraps, clippy::too_many_arguments)]
pub extern "system" fn CreateWindowExW(
    _ex_style: u32,
    _class: *const u16,
    _title: *const u16,
    _style: u32,
    _x: i32,
    _y: i32,
    _width: i32,
    _height: i32,
    _parent: HWND,
    _menu: *mut c_void,
    _instance: *mut c_void,
    _param: *mut c_void,
) -> HWND {
    1
}

/// `DefWindowProcA`: default window procedure.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn DefWindowProcA(
    _hwnd: HWND,
    _msg: u32,
    _wparam: WPARAM,
    _lparam: LPARAM,
) -> LRESULT {
    0
}

/// `DispatchMessageA`: dispatches a message to the window procedure.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn DispatchMessageA(_msg: *const c_void) -> c_int {
    0
}

/// `GetMessageA`: retrieves a message from the calling thread's queue.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn GetMessageA(
    _msg: *mut c_void,
    _hwnd: HWND,
    _filter_min: u32,
    _filter_max: u32,
) -> c_int {
    0 // no messages: title should exit message loop
}

/// `TranslateMessage`: translates virtual-key messages.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn TranslateMessage(_msg: *const c_void) -> i32 {
    0
}

/// `PostMessageA`: posts a message to a window's queue.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn PostMessageA(
    _hwnd: HWND,
    _msg: u32,
    _wparam: WPARAM,
    _lparam: LPARAM,
) -> i32 {
    1
}

/// `PostQuitMessage`: posts a quit message and sets the exit code.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn PostQuitMessage(_exit_code: c_int) {
    // The title's message loop will see WM_QUIT and exit.
}

/// `ShowWindow`: sets the show state of a window.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn ShowWindow(_hwnd: HWND, _cmd: c_int) -> i32 {
    1
}

/// `UpdateWindow`: updates the client area of a window.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn UpdateWindow(_hwnd: HWND) -> i32 {
    1
}

/// `GetClientRect`: retrieves the client coordinates of a window.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn GetClientRect(_hwnd: HWND, _rect: *mut c_void) -> i32 {
    1
}

/// `GetWindowLongW`: retrieves information about a window.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn GetWindowLongW(_hwnd: HWND, _index: i32) -> i32 {
    0
}

/// `GetWindowLongPtrA`: pointer variant.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn GetWindowLongPtrA(_hwnd: HWND, _index: i32) -> isize {
    0
}

/// `SetWindowLongPtrA`: sets information about a window.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn SetWindowLongPtrA(
    _hwnd: HWND,
    _index: i32,
    _value: isize,
) -> isize {
    0
}

/// `GetWindowPlacement`: retrieves the show state of a window.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn GetWindowPlacement(
    _hwnd: HWND,
    _placement: *mut c_void,
) -> i32 {
    1
}

/// `SetWindowPlacement`: sets the show state of a window.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn SetWindowPlacement(
    _hwnd: HWND,
    _placement: *const c_void,
) -> i32 {
    1
}

/// `GetWindowThreadProcessId`: retrieves the thread and process IDs.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn GetWindowThreadProcessId(
    _hwnd: HWND,
    _pid: *mut u32,
) -> u32 {
    0
}

/// `LoadCursorA`: loads a cursor resource.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn LoadCursorA(_instance: *mut c_void, _name: *const u8) -> *mut c_void {
    std::ptr::null_mut()
}

/// `AdjustWindowRect`: calculates window size for desired client size.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn AdjustWindowRect(
    _rect: *mut c_void,
    _style: u32,
    _menu: i32,
) -> i32 {
    1
}

/// `AdjustWindowRectEx`: extended variant.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn AdjustWindowRectEx(
    _rect: *mut c_void,
    _style: u32,
    _menu: i32,
    _ex_style: u32,
) -> i32 {
    1
}

/// `EnumDisplayMonitors`: enumerates display monitors.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn EnumDisplayMonitors(
    _hdc: HDC,
    _rect: *mut c_void,
    _fn: *mut c_void,
    _data: *mut c_void,
) -> i32 {
    1
}

/// `EnumDisplaySettingsW`: retrieves display settings.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn EnumDisplaySettingsW(
    _device: *const u16,
    _mode: u32,
    _dev_mode: *mut c_void,
) -> i32 {
    1
}

/// `GetAsyncKeyState`: retrieves the state of a virtual key.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn GetAsyncKeyState(_vkey: i32) -> i16 {
    0
}

/// `GetForegroundWindow`: retrieves the foreground window.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn GetForegroundWindow() -> HWND {
    1
}

/// `GetMonitorInfoA` / `GetMonitorInfoW`: retrieves monitor information.
#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn GetMonitorInfoA(
    _monitor: *mut c_void,
    _info: *mut c_void,
) -> i32 {
    1
}

#[allow(clippy::unnecessary_wraps)]
pub extern "system" fn GetMonitorInfoW(
    _monitor: *mut c_void,
    _info: *mut c_void,
) -> i32 {
    1
}

/// Module registration.
pub fn module() -> crate::HleModule {
    crate::HleModule {
        name: "user32",
        dlls: &["user32.dll"],
        exports: vec![
            hle_export!(RegisterClassExA),
            hle_export!(CreateWindowExA),
            hle_export!(CreateWindowExW),
            hle_export!(DefWindowProcA),
            hle_export!(DispatchMessageA),
            hle_export!(GetMessageA),
            hle_export!(TranslateMessage),
            hle_export!(PostMessageA),
            hle_export!(PostQuitMessage),
            hle_export!(ShowWindow),
            hle_export!(UpdateWindow),
            hle_export!(GetClientRect),
            hle_export!(GetWindowLongW),
            hle_export!(GetWindowLongPtrA),
            hle_export!(SetWindowLongPtrA),
            hle_export!(GetWindowPlacement),
            hle_export!(SetWindowPlacement),
            hle_export!(GetWindowThreadProcessId),
            hle_export!(LoadCursorA),
            hle_export!(AdjustWindowRect),
            hle_export!(AdjustWindowRectEx),
            hle_export!(EnumDisplayMonitors),
            hle_export!(EnumDisplaySettingsW),
            hle_export!(GetAsyncKeyState),
            hle_export!(GetForegroundWindow),
            hle_export!(GetMonitorInfoA),
            hle_export!(GetMonitorInfoW),
        ],
    }
}
