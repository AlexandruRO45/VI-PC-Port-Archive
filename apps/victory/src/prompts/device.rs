//! Detects present Sony HID devices at title startup without opening them.

use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
    DIGCF_DEVICEINTERFACE, DIGCF_PRESENT, SP_DEVICE_INTERFACE_DATA, SP_DEVICE_INTERFACE_DETAIL_DATA_W,
    SetupDiDestroyDeviceInfoList, SetupDiEnumDeviceInterfaces, SetupDiGetClassDevsW, SetupDiGetDeviceInterfaceDetailW,
};
use windows_sys::Win32::Devices::HumanInterfaceDevice::GUID_DEVINTERFACE_HID;
use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;

/// Discover a known Sony controller at launch without starting an input reader.
pub(crate) fn playstation_pad_present() -> bool {
    each_hid_path(|path| {
        let path = path.to_ascii_lowercase();
        ["vid_054c&pid_", "vid&0002054c_pid&"].iter().any(|prefix| {
            path.split_once(prefix)
                .and_then(|(_, tail)| tail.get(..4))
                .and_then(|pid| u16::from_str_radix(pid, 16).ok())
                .is_some_and(|pid| matches!(pid, 0x05c4 | 0x09cc | 0x0ce6 | 0x0df2))
        })
    })
}

fn each_hid_path(mut visit: impl FnMut(String) -> bool) -> bool {
    // SAFETY: the HID interface class, present devices only.
    let set = unsafe { SetupDiGetClassDevsW(&GUID_DEVINTERFACE_HID, std::ptr::null(), std::ptr::null_mut(), DIGCF_PRESENT | DIGCF_DEVICEINTERFACE) };
    if set == INVALID_HANDLE_VALUE as isize {
        return false;
    }
    for index in 0.. {
        let mut iface = SP_DEVICE_INTERFACE_DATA { cbSize: std::mem::size_of::<SP_DEVICE_INTERFACE_DATA>() as u32, ..Default::default() };
        // SAFETY: the set and a sized interface datum.
        if unsafe { SetupDiEnumDeviceInterfaces(set, std::ptr::null(), &GUID_DEVINTERFACE_HID, index, &mut iface) } == 0 {
            break;
        }
        let Some(path) = path_of(set, &iface) else { continue };
        if visit(path) {
            // SAFETY: the set we made.
            unsafe { SetupDiDestroyDeviceInfoList(set) };
            return true;
        }
    }
    // SAFETY: the set we made.
    unsafe { SetupDiDestroyDeviceInfoList(set) };
        false
}

/// The device path of one interface, `None` when it cannot be read.
fn path_of(set: isize, iface: &SP_DEVICE_INTERFACE_DATA) -> Option<String> {
    let mut needed = 0u32;
    // SAFETY: sizing call with a null buffer.
    unsafe { SetupDiGetDeviceInterfaceDetailW(set, iface, std::ptr::null_mut(), 0, &mut needed, std::ptr::null_mut()) };
    if needed == 0 {
        return None;
    }
    // A u32 buffer: the detail starts with a u32 and must be aligned.
    let mut buf = vec![0u32; needed as usize / 4 + 2];
    // SAFETY: the buffer is sized for the detail the call writes.
    let detail = buf.as_mut_ptr().cast::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>();
    unsafe { (*detail).cbSize = std::mem::size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32 };
    // SAFETY: the sized buffer and detail.
    if unsafe { SetupDiGetDeviceInterfaceDetailW(set, iface, detail, needed, std::ptr::null_mut(), std::ptr::null_mut()) } == 0 {
        return None;
    }
    // SAFETY: the path the call wrote, a wide string at the detail's end.
    let path = unsafe { (*detail).DevicePath.as_ptr() };
    let len = (0..).take_while(|&i| unsafe { *path.add(i) } != 0).count();
    // SAFETY: the path's own bytes, just measured.
    Some(String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(path, len) }))
}

#[cfg(test)]
#[test]
#[ignore = "requires a connected Sony controller"]
fn detects_a_connected_sony_pad_for_prompt_selection() {
    assert!(playstation_pad_present());
}
