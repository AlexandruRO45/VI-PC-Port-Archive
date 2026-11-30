//! Sony PlayStation controllers as the title's gamepad.
//!
//! DualShock 4 and DualSense are HID devices, not XInput devices: without
//! Steam Input or DS4Windows the host's XInput slots stay empty under
//! Wine/Proton. This module reads their HID input reports directly, the way
//! the proven xcl and Vice-Tay forks do, and offers the controller as the
//! fallback pad when no XInput controller answers. Rumble goes over HID for a
//! USB DualSense (which XInput does not know), and over XInput otherwise.
//!
//! USB reports (0x01) and Bluetooth full reports (0x31) are both read. On
//! Bluetooth we ask the controller for full reports on connection. A
//! scan/read thread starts on the first call to [`pad`] and keeps the last
//! report while a controller is there.
//!
//! # Attribution
//!
//! Adapted from two GPL-3.0-or-later projects:
//!
//! - **xcl** <https://github.com/ivall/xcl>,
//!   `crates/xcl/src/hle/playstation.rs`, commit
//!   `0db1c5a1e0573655de694698d2e14f1849e7ae16` by CIS-C0
//!   <98189594+CIS-C0@users.noreply.github.com> (2026-11-23): HID interface
//!   discovery, Sony HID path/product matching, the blocking HID read thread
//!   and the fallback-when-no-XInput design.
//! - **Vice-Tay** <https://github.com/TaynanGT/Vice-Tay>,
//!   `crates/victory-hle/src/modules/gameinput/dualsense.rs`: DualSense input,
//!   feature report 0x05 ("full reports") and touchpad-click mapping by
//!   pawcijo <pawcijo@gmail.com> (commit
//!   `d35ea68030bd34fd88b918c953e319a92efff45d`, 2026-11-26, integrating
//!   TaynanGT/Vice-Tay#42 at `ab9927eb`); HID-collection-sized feature buffers
//!   by Taynan Piza <157688638+TaynanGT@users.noreply.github.com> (commit
//!   `0c858aca4a643874819abe453221c848a9dd4352`, 2026-11-26); Bluetooth
//!   full-report (0x31) layouts and DualShock 4 support by jdhirst
//!   <jdhirst@hirstgroup.net> (commit
//!   `fe8a7a26cdfdd05ff124f3cd5d2711b589e476b9`, 2026-11-27, co-authored by
//!   jdhirst <9157196+jdhirst@users.noreply.github.com>).
//!
//! Vice-Tay's file additionally credits rumble protocol work from commit
//! `e7bfd07a5010bcd7fbe1ea1c35a6ae909aea656d` by nullexxx
//! <8344590+nullexxx@users.noreply.github.com>, with Asem912
//! <Asem912@users.noreply.github.com> and aleksesipenko
//! <aleksesipenko@users.noreply.github.com> as co-authors, tracing back to
//! Asem912's Marvisak/VIctory#2337 as developed in aleksesipenko/VIctory-RTX.
//! That rumble protocol and its HID writer, from that commit, are ported here
//! as `feedback.rs` and `writer`, including their own attribution header.
//!
//! Both source projects license their code GPL-3.0-or-later, the same license
//! as this project; their `LICENSE` files carry the GNU GPL v3 text with no
//! additional per-file notices. Changes made here: adaptation to VIctory's
//! `PadState`/GameInput hub, one synchronous reader thread with a one-second
//! rescan, combined DS4/DS5 layouts in a single parse function, rumble driven
//! by the pad's slot in the GameInput hub, and unit tests.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::Duration;

use windows_sys::core::GUID;
use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
    CM_Get_Device_Interface_ListW, CM_Get_Device_Interface_List_SizeW,
};
use windows_sys::Win32::Devices::HumanInterfaceDevice::{
    HIDP_CAPS, HIDP_STATUS_SUCCESS, PHIDP_PREPARSED_DATA, HidD_FreePreparsedData, HidD_GetFeature,
    HidD_GetPreparsedData, HidP_GetCaps,
};
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_IO_PENDING, GENERIC_READ, GENERIC_WRITE, GetLastError, HANDLE,
    INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, ReadFile, WriteFile, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
};
use windows_sys::Win32::System::IO::{
    CancelIoEx, GetOverlappedResult, GetOverlappedResultEx, OVERLAPPED,
};
use windows_sys::Win32::System::Threading::CreateEventW;

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};

mod feedback;

use feedback::Motors;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    DualShock4,
    DualSense,
}

/// Sony's controllers by USB product id (vendor 054C).
const PADS: [(&str, Layout, &str); 5] = [
    ("05c4", Layout::DualShock4, "DualShock 4"),
    ("09cc", Layout::DualShock4, "DualShock 4"),
    ("0ba0", Layout::DualShock4, "DualShock 4 USB wireless adaptor"),
    ("0ce6", Layout::DualSense, "DualSense"),
    ("0df2", Layout::DualSense, "DualSense Edge"),
];

/// GUID_DEVINTERFACE_HID.
const HID: GUID = GUID::from_u128(0x4d1e_55b2_f16f_11cf_88cb_001111000030);

/// The controller's state now; `None` while no PlayStation controller is read.
static STATE: Mutex<Option<PadState>> = Mutex::new(None);

/// A PlayStation controller's state, when one is connected. The reading
/// thread starts on the first call.
pub(super) fn pad() -> Option<PadState> {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if !STARTED.swap(true, Ordering::Relaxed) {
        if let Err(error) = std::thread::Builder::new()
            .name("playstation pad".into())
            .spawn(reader)
        {
            tracing::warn!(%error, "GameInput: no thread for PlayStation controllers");
        }
    }
    *STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Looks for a controller every second; reads one until it is gone.
fn reader() {
    loop {
        if let Some((path, layout, bluetooth, name)) = find() {
            read_until_gone(&path, layout, bluetooth, name);
            *STATE.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// The first present HID interface of a PlayStation controller:
/// (path, layout, whether it is Bluetooth, name).
fn find() -> Option<(Vec<u16>, Layout, bool, &'static str)> {
    let mut len = 0u32;
    // CM_GET_DEVICE_INTERFACE_LIST_PRESENT = 0.
    if unsafe { CM_Get_Device_Interface_List_SizeW(&mut len, &HID, std::ptr::null(), 0) } != 0
        || len < 2
    {
        return None;
    }
    let mut buf = vec![0u16; len as usize];
    if unsafe { CM_Get_Device_Interface_ListW(&HID, std::ptr::null(), buf.as_mut_ptr(), len, 0) }
        != 0
    {
        return None;
    }
    buf.split(|&c| c == 0).filter(|p| !p.is_empty()).find_map(|p| {
        let (layout, bluetooth, name) = known(&String::from_utf16_lossy(p))?;
        Some((
            p.iter().copied().chain([0]).collect(),
            layout,
            bluetooth,
            name,
        ))
    })
}

/// The controller a HID interface path names, if it is one read here.
fn known(path: &str) -> Option<(Layout, bool, &'static str)> {
    let p = path.to_ascii_lowercase();
    // USB: vid_054c&pid_xxxx; Bluetooth: vid&0002054c_pid&xxxx.
    if !p.contains("vid_054c") && !p.contains("vid&0002054c") {
        return None;
    }
    // Bluetooth HID (service 1124). Both layouts have a Bluetooth report
    // (0x31) that we read; a DualSense on USB uses the 0x01 layout.
    let bluetooth = p.contains("00001124-0000-1000-8000-00805f9b34fb");
    PADS.iter()
        .find(|(pid, _, _)| p.contains(&format!("pid_{pid}")) || p.contains(&format!("pid&{pid}")))
        .map(|&(_, layout, name)| (layout, bluetooth, name))
}

/// The report lengths the HID collection declares.
fn caps(handle: HANDLE) -> Option<HIDP_CAPS> {
    let mut data: PHIDP_PREPARSED_DATA = 0;
    // SAFETY: an open device and an out parameter.
    if !unsafe { HidD_GetPreparsedData(handle, &mut data) } {
        return None;
    }
    let mut caps = HIDP_CAPS::default();
    // SAFETY: the preparsed data is released after the query.
    let status = unsafe { HidP_GetCaps(data, &mut caps) };
    unsafe { HidD_FreePreparsedData(data) };
    (status == HIDP_STATUS_SUCCESS).then_some(caps)
}

/// Asks a Bluetooth controller for full reports (feature report 0x05) using
/// the feature length the HID collection declares. Best effort: a controller
/// already in full-report mode answers, and one that does not still sends
/// readable short reports.
fn full_reports(handle: HANDLE) -> bool {
    let Some(caps) = caps(handle) else { return false };
    let len = usize::from(caps.FeatureReportByteLength);
    if len == 0 {
        return false;
    }
    let mut report = vec![0u8; len];
    report[0] = 0x05;
    // SAFETY: a buffer of the size the device declares.
    unsafe { HidD_GetFeature(handle, report.as_mut_ptr().cast(), report.len() as u32) }
}

/// The firmware update version in feature report 0x20, 0 when unknown.
fn firmware_version(handle: HANDLE, feature_len: usize) -> u16 {
    if feature_len < feedback::FEATURE_FIRMWARE_LEN {
        return 0;
    }
    let mut report = vec![0u8; feature_len];
    report[0] = feedback::FEATURE_FIRMWARE_ID;
    // SAFETY: a buffer of the size the device declares.
    if unsafe { HidD_GetFeature(handle, report.as_mut_ptr().cast(), report.len() as u32) } {
        feedback::firmware_version(&report).unwrap_or(0)
    } else {
        0
    }
}

/// A USB DualSense's rumble. The writer thread holds `handle`'s lock while it
/// writes; the reader sets it to `None` before closing the handle. The handle
/// is kept as an integer so the shared state is `Send`/`Sync`.
struct Output {
    handle: Mutex<Option<usize>>,
    len: usize,
    firmware: u16,
    want: Mutex<Motors>,
    sent: Mutex<Option<Motors>>,
}

/// The one controller we read (the first one found), and its rumble output.
static ACTIVE: Mutex<Option<Arc<Output>>> = Mutex::new(None);

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Asks the controller read now for these motor speeds (heavy, light; 0 to
/// 65535, as XInput has them). Only a USB DualSense takes them.
pub(super) fn set_motors(heavy: u16, light: u16) {
    static WRITER: LazyLock<()> = LazyLock::new(|| {
        if let Err(error) = std::thread::Builder::new()
            .name("playstation rumble".into())
            .spawn(writer)
        {
            tracing::warn!(%error, "GameInput: no thread for PlayStation rumble");
        }
    });
    if !feedback::rumble_on() {
        return;
    }
    let Some(out) = lock(&ACTIVE).clone() else { return };
    let byte = |speed: u16| (speed >> 8) as u8;
    *lock(&out.want) = Motors {
        heavy: byte(heavy),
        light: byte(light),
    };
    LazyLock::force(&WRITER);
}

/// Reports at most this often: rumble levels change every frame.
const WRITE_EVERY: Duration = Duration::from_millis(10);
/// A write that takes longer is cancelled (a pad going away).
const WRITE_WAIT_MS: u32 = 100;

/// Sends the current motors when they differ from what was last sent.
fn writer() {
    // SAFETY: an unnamed manual-reset event; no security attributes.
    let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    if event.is_null() {
        tracing::warn!("GameInput: PlayStation rumble: no event");
        return;
    }
    let (mut told_sent, mut told_failed) = (false, false);
    loop {
        std::thread::sleep(WRITE_EVERY);
        let Some(out) = lock(&ACTIVE).clone() else { continue };
        let want = *lock(&out.want);
        if *lock(&out.sent) == Some(want) {
            continue;
        }
        let report = feedback::usb(want, out.firmware, out.len);
        let handle = lock(&out.handle);
        let Some(raw) = *handle else { continue };
        let done = write(raw as HANDLE, event, &report);
        drop(handle);
        match done {
            Ok(written) if feedback::whole(written, report.len()) => {
                *lock(&out.sent) = Some(want);
                if !told_sent && want != Motors::default() {
                    told_sent = true;
                    tracing::info!(
                        heavy = want.heavy,
                        light = want.light,
                        bytes = report.len(),
                        written,
                        "GameInput: PlayStation rumble: first report sent"
                    );
                }
            }
            done if !told_failed => {
                told_failed = true;
                tracing::warn!(?done, bytes = report.len(), "GameInput: PlayStation rumble report failed");
            }
            _ => {}
        }
    }
}

/// One output report, waited for at most [`WRITE_WAIT_MS`]: the bytes written
/// as the driver counts them, or the error.
fn write(handle: HANDLE, event: HANDLE, report: &[u8]) -> Result<u32, u32> {
    // SAFETY: plain data; only the event is set.
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    overlapped.hEvent = event;
    let mut got = 0;
    // SAFETY: `report` and `overlapped` outlive the write: every way out below
    // waits for it to end first.
    let started = unsafe {
        WriteFile(
            handle,
            report.as_ptr(),
            report.len() as u32,
            std::ptr::null_mut(),
            &mut overlapped,
        )
    };
    if started == 0 && unsafe { GetLastError() } != ERROR_IO_PENDING {
        return Err(unsafe { GetLastError() });
    }
    // SAFETY: the write started above.
    if unsafe { GetOverlappedResultEx(handle, &overlapped, &mut got, WRITE_WAIT_MS, 0) } != 0 {
        return Ok(got);
    }
    // SAFETY: plain query.
    let error = unsafe { GetLastError() };
    // SAFETY: cancel and wait for the write to end before `report` goes.
    unsafe {
        CancelIoEx(handle, &overlapped);
        GetOverlappedResult(handle, &overlapped, &mut got, 1);
    }
    Err(error)
}

fn read_until_gone(path: &[u16], layout: Layout, bluetooth: bool, name: &str) {
    // A USB DualSense also takes rumble over this handle. A pad read only for
    // input is opened read-only.
    let rumble = layout == Layout::DualSense && !bluetooth;
    let access = if rumble {
        GENERIC_READ | GENERIC_WRITE
    } else {
        GENERIC_READ
    };
    // SAFETY: a path from the HID interface list; no security attributes.
    let handle = unsafe {
        CreateFileW(
            path.as_ptr(),
            access,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            std::ptr::null(),
            OPEN_EXISTING,
            0,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        static ONCE: AtomicBool = AtomicBool::new(false);
        if !ONCE.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                name,
                error = std::io::Error::last_os_error().to_string(),
                "GameInput: a PlayStation controller could not be opened"
            );
        }
        return;
    }
    if bluetooth && !full_reports(handle) {
        tracing::debug!(name, "GameInput: controller did not switch to full reports");
    }
    // Only a USB DualSense with a known output report takes rumble over HID.
    let output = rumble.then(|| caps(handle)).flatten().and_then(|info| {
        let len = usize::from(info.OutputReportByteLength);
        (feedback::USB_OUTPUT_LEN..=128).contains(&len).then(|| {
            Arc::new(Output {
                handle: Mutex::new(Some(handle as usize)),
                len,
                firmware: firmware_version(handle, usize::from(info.FeatureReportByteLength)),
                want: Mutex::new(Motors::default()),
                sent: Mutex::new(None),
            })
        })
    });
    let has_rumble = output.is_some();
    if let Some(output) = output {
        *lock(&ACTIVE) = Some(output);
    }
    tracing::info!(
        name,
        bluetooth,
        rumble = has_rumble,
        "GameInput: a PlayStation controller is read as the gamepad"
    );
    let mut buf = [0u8; 128];
    loop {
        let mut got = 0u32;
        // SAFETY: the buffer and count outlive the blocking read.
        if unsafe {
            ReadFile(
                handle,
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut got,
                std::ptr::null_mut(),
            )
        } == 0
        {
            break;
        }
        if let Some(state) = parse(layout, bluetooth, &buf[..got as usize]) {
            *STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(state);
        }
    }
    // No writer may touch the handle after this point.
    if let Some(out) = lock(&ACTIVE).take() {
        *lock(&out.handle) = None;
    }
    // SAFETY: ours, and the read has ended.
    unsafe { CloseHandle(handle) };
    tracing::info!(name, "GameInput: the PlayStation controller was disconnected");
}

/// An input report as a console pad: sticks centered at 128, hat in the low
/// nibble of the button byte, up positive on Y. `bluetooth` selects the
/// short-report layout a DualSense sends before it switches to 0x31.
fn parse(layout: Layout, bluetooth: bool, report: &[u8]) -> Option<PadState> {
    // (button byte, left trigger, right trigger, first stick byte).
    let (buttons, l2, r2, sticks) = match (report.first()?, layout, bluetooth) {
        (0x01, Layout::DualShock4, _) => (5usize, 8usize, 9usize, 1usize),
        (0x31, Layout::DualShock4, _) => (9, 6, 7, 2),
        (0x01, Layout::DualSense, false) => (8, 5, 6, 1),
        (0x01, Layout::DualSense, true) => (5, 8, 9, 1), // short Bluetooth report
        (0x31, Layout::DualSense, _) => (9, 6, 7, 2),
        _ => return None,
    };
    if report.len() <= buttons + 2 || report.len() <= r2 || report.len() <= sticks + 3 {
        return None;
    }
    const HAT: [u32; 8] = [
        UP,
        UP | RIGHT,
        RIGHT,
        RIGHT | DOWN,
        DOWN,
        DOWN | LEFT,
        LEFT,
        LEFT | UP,
    ];
    const BITS: [(usize, u8, u32); 11] = [
        (0, 0x10, X),  // square
        (0, 0x20, A),  // cross
        (0, 0x40, B),  // circle
        (0, 0x80, Y),  // triangle
        (1, 0x01, LEFT_SHOULDER),
        (1, 0x02, RIGHT_SHOULDER),
        (1, 0x10, VIEW), // share / create
        (1, 0x20, MENU), // options
        (1, 0x40, LEFT_STICK),
        (1, 0x80, RIGHT_STICK),
        (2, 0x02, VIEW), // touchpad click
    ];
    let hat = HAT.get((report[buttons] & 0xF) as usize).copied().unwrap_or(0);
    let pad_buttons = BITS
        .iter()
        .filter(|&&(offset, mask, _)| report[buttons + offset] & mask != 0)
        .fold(hat, |all, &(_, _, bit)| all | bit);
    let axis = |v: u8| ((f32::from(v) - 127.5) / 127.5).clamp(-1.0, 1.0);
    Some(PadState {
        buttons: pad_buttons,
        left_trigger: f32::from(report[l2]) / 255.0,
        right_trigger: f32::from(report[r2]) / 255.0,
        left_x: axis(report[sticks]),
        left_y: -axis(report[sticks + 1]),
        right_x: axis(report[sticks + 2]),
        right_y: -axis(report[sticks + 3]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dualshock4_usb_report_reads_as_a_pad() {
        let mut report = [0u8; 64];
        report[..10].copy_from_slice(&[0x01, 128, 128, 128, 128, 0x08, 0, 0, 0, 0]);
        assert_eq!(
            parse(Layout::DualShock4, false, &report).unwrap(),
            PadState::default()
        );

        report[1] = 0;
        report[2] = 255;
        report[5] = 0x40 | 2; // circle, D-pad right
        report[6] = 0x20 | 0x01; // options, L1
        report[7] = 0x02; // touchpad click
        report[8] = 255;
        let pad = parse(Layout::DualShock4, false, &report).unwrap();
        assert_eq!(pad.buttons, B | RIGHT | MENU | LEFT_SHOULDER | VIEW);
        assert_eq!((pad.left_x, pad.left_y, pad.left_trigger), (-1.0, -1.0, 1.0));
    }

    #[test]
    fn a_dualshock4_bluetooth_report_reads_as_a_pad() {
        let mut report = [0u8; 78];
        report[..10].copy_from_slice(&[0x31, 0x01, 128, 0, 255, 128, 0, 255, 0, 0x80 | 8]);
        let pad = parse(Layout::DualShock4, true, &report).unwrap();
        assert_eq!(
            (pad.left_y, pad.right_x, pad.right_trigger),
            (1.0, 1.0, 1.0)
        );
        assert_eq!(pad.buttons, Y);
    }

    #[test]
    fn a_dualsense_usb_report_reads_as_a_pad() {
        let mut report = [0u8; 64];
        report[..11].copy_from_slice(&[0x01, 128, 128, 128, 128, 255, 0, 0, 0x08, 0x20, 0]);
        let pad = parse(Layout::DualSense, false, &report).unwrap();
        assert_eq!(pad.buttons, MENU);
        assert_eq!(pad.left_trigger, 1.0);
        assert_eq!(pad.right_trigger, 0.0);
    }

    #[test]
    fn a_dualsense_bluetooth_report_reads_as_a_pad() {
        let mut report = [0u8; 78];
        report[..11].copy_from_slice(&[0x31, 0x01, 128, 255, 128, 128, 0, 255, 0, 0x20, 0, 0]);
        let pad = parse(Layout::DualSense, true, &report).unwrap();
        assert_eq!(pad.left_y, -1.0);
        assert_eq!(pad.right_trigger, 1.0);
        assert_eq!(pad.buttons, MENU);
    }

    #[test]
    fn sony_paths_are_recognized() {
        let ds4 = r"\\?\hid#vid_054c&pid_09cc#6&75b5218&4&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        assert_eq!(known(ds4), Some((Layout::DualShock4, false, "DualShock 4")));
        let ds5 = r"\\?\hid#vid_054c&pid_0ce6#6&75b5218&4&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        assert_eq!(known(ds5), Some((Layout::DualSense, false, "DualSense")));
        let bt = r"\\?\hid#{00001124-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0ce6";
        assert_eq!(known(bt).map(|k| (k.0, k.1)), Some((Layout::DualSense, true)));
        assert_eq!(known(r"\\?\hid#vid_045e&pid_02ea"), None);
    }
}
