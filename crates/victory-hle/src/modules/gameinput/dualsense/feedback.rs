//! Rumble for a DualSense read over USB HID: output report 0x02 with the
//! title's two motor levels. `VICTORY_DUALSENSE_RUMBLE=0` leaves the motors
//! alone.
//!
//! The report layout and the firmware check are ported from Asem912's
//! Marvisak/VIctory#2337 as developed in aleksesipenko/VIctory-RTX
//! (`gameinput/dualsense/protocol.rs`, GPL-3.0-or-later); they follow Linux
//! `hid-playstation.c`. Only USB is driven: Bluetooth (0x31, with a CRC-32)
//! and the DualShock 4 have no hardware coverage yet.
//!
//! Via Vice-Tay: commit `e7bfd07a5010bcd7fbe1ea1c35a6ae909aea656d` by nullexxx
//! <8344590+nullexxx@users.noreply.github.com>, with Asem912
//! <Asem912@users.noreply.github.com> and aleksesipenko
//! <aleksesipenko@users.noreply.github.com> as co-authors. The DualShock 4
//! report and the Bluetooth CRC come from VIctory-ALFRED's
//! `victory/crates/victory-hle/src/modules/gameinput/playstation.rs`, commit
//! `68cf2d74c132b8cba8744ee66fb0c36e86706b01` by ZSlayerHQ
//! <ZSlayerHQ@users.noreply.github.com>, which credits
//! FrancescoGelosoEterea/VIscosity commit `d8db7a0` (`gameinput/hid.rs`, by
//! marquezini, GPL-3.0). See the parent `dualsense.rs` for full attribution.

// Only the Windows host writes reports; the tests run everywhere.
#![cfg_attr(not(windows), allow(dead_code))]

/// USB output report 0x02: 48 bytes, or what the device asks for.
pub(super) const USB_OUTPUT_LEN: usize = 48;
/// The DualShock 4's USB output report 0x05 is 79 bytes.
pub(super) const DS4_USB_OUTPUT_LEN: usize = 79;
/// Feature report 0x20: firmware. From update version 0x0224 on, the motors
/// take the second compatible vibration mode.
pub(super) const FEATURE_FIRMWARE_ID: u8 = 0x20;
pub(super) const FEATURE_FIRMWARE_LEN: usize = 64;
const FIRMWARE_VIBRATION2_MIN: u16 = 0x0224;

const USB_OUTPUT_ID: u8 = 0x02;
const FLAG0_COMPATIBLE_VIBRATION: u8 = 0x01;
const FLAG0_HAPTICS_SELECT: u8 = 0x02;
const FLAG2_COMPATIBLE_VIBRATION2: u8 = 0x04;

/// Heavy (left, low frequency) and light (right, high frequency) motors.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) struct Motors {
    pub(super) heavy: u8,
    pub(super) light: u8,
}

/// The firmware update version in feature report 0x20, `None` when it is
/// not there.
pub(super) fn firmware_version(report: &[u8]) -> Option<u16> {
    if report.len() < FEATURE_FIRMWARE_LEN || report[0] != FEATURE_FIRMWARE_ID {
        return None;
    }
    let version = u16::from_le_bytes([report[44], report[45]]);
    (version != 0).then_some(version)
}

/// A USB output report, `len` bytes (at least 48), that sets the motors and
/// leaves the triggers, lights and audio alone.
pub(super) fn usb(motors: Motors, firmware: u16, len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; len.max(USB_OUTPUT_LEN)];
    buf[0] = USB_OUTPUT_ID;
    // The 47 bytes after the id: flags at 0, 1 and 38; motors at 2 and 3.
    let common = &mut buf[1..USB_OUTPUT_LEN];
    common[0] = FLAG0_HAPTICS_SELECT;
    if firmware >= FIRMWARE_VIBRATION2_MIN {
        common[38] = FLAG2_COMPATIBLE_VIBRATION2;
    } else {
        common[0] |= FLAG0_COMPATIBLE_VIBRATION;
    }
    common[2] = motors.light;
    common[3] = motors.heavy;
    buf
}

/// Whether a write that completed with `written` bytes took the whole
/// report of `len`: all of it, or all but the id byte, which Wine's HID
/// stack leaves out of the count (48 bytes complete as 47 under Proton).
pub(super) fn whole(written: u32, len: usize) -> bool {
    let written = written as usize;
    written == len || written + 1 == len
}

/// CRC-32 (IEEE) as Sony's Bluetooth output reports carry it.
fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = !0u32;
    for byte in parts.iter().flat_map(|p| p.iter()) {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// The output report that sets the motors (`low` the left, heavy one; `high`
/// the right, light one); lights and the DualSense's adaptive triggers are
/// left as they are. Over Bluetooth the report is 78 bytes ending in its CRC
/// (seeded with 0xA2, the HID output header), padded to the device's longest
/// output report after the CRC, which stays at 74.
///
/// DualSense USB uses the older [`usb`] report instead, which carries the
/// firmware-dependent vibration flags.
pub(super) fn report(
    layout: super::Layout,
    bluetooth: bool,
    length: usize,
    low: u16,
    high: u16,
) -> Vec<u8> {
    let (low, high) = ((low >> 8) as u8, (high >> 8) as u8);
    let mut r = vec![0u8; if bluetooth { 78 } else { length.max(32) }];
    // Where the part both transports share (flags, then the motors) starts.
    let common = match (layout, bluetooth) {
        (super::Layout::DualSense, false) => {
            r[0] = 0x02;
            1
        }
        (super::Layout::DualSense, true) => {
            r[0] = 0x31;
            r[1] = 0x00; // sequence 0
            r[2] = 0x10; // the tag Sony's driver sends
            3
        }
        (super::Layout::DualShock4, false) => {
            r[0] = 0x05;
            1
        }
        (super::Layout::DualShock4, true) => {
            r[0] = 0x11;
            r[1] = 0xC0; // a HID report, with a CRC
            3
        }
    };
    r[common] = match layout {
        super::Layout::DualSense => 0x03, // compatible vibration and haptics select
        super::Layout::DualShock4 => 0x01, // motors only, not the light bar
    };
    let motors = match layout {
        super::Layout::DualSense => common + 2,
        super::Layout::DualShock4 => common + 3,
    };
    r[motors] = high;
    r[motors + 1] = low;
    if bluetooth {
        let crc = crc32(&[&[0xA2], &r[..74]]);
        r[74..].copy_from_slice(&crc.to_le_bytes());
        r.resize(length.max(78), 0);
    }
    r
}

/// Whether the motor bytes were in the part of a report the driver accepted.
/// Wine writes fewer bytes than the DS4's 79-byte report; the motors are at
/// bytes 4 and 5 (USB) or 6 and 7 (Bluetooth), so a short write can still
/// carry them.
pub(super) fn motors_written(written: u32, layout: super::Layout, bluetooth: bool) -> bool {
    let needed = match (layout, bluetooth) {
        (super::Layout::DualShock4, false) => 6,
        (super::Layout::DualShock4, true) => 8,
        (super::Layout::DualSense, false) => 5,
        (super::Layout::DualSense, true) => 7,
    };
    written as usize >= needed
}

/// Motor-level multiplier (`VICTORY_RUMBLE_GAIN`, default 2). Titles often
/// send well below the full range even with their rumble setting at max.
pub(super) fn gain() -> f32 {
    static GAIN: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| {
        std::env::var("VICTORY_RUMBLE_GAIN")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(2.0)
            .clamp(0.5, 8.0)
    });
    *GAIN
}

/// Whether the motors are driven (`VICTORY_DUALSENSE_RUMBLE=0`: not).
pub(super) fn rumble_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var_os("VICTORY_DUALSENSE_RUMBLE").is_none_or(|v| v != "0")
    });
    *ON
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usb_report_sets_the_motors_only() {
        let motors = Motors {
            heavy: 200,
            light: 50,
        };
        let new = usb(motors, 0x0630, 48);
        assert_eq!(new.len(), 48);
        assert_eq!(new[..5], [USB_OUTPUT_ID, FLAG0_HAPTICS_SELECT, 0, 50, 200]);
        assert_eq!(new[1 + 38], FLAG2_COMPATIBLE_VIBRATION2);
        // Trigger blocks and lights untouched.
        assert!(new[11..33].iter().all(|&b| b == 0));
        assert!(new[40..].iter().all(|&b| b == 0));
        let old = usb(motors, 0x0100, 64);
        assert_eq!(old.len(), 64);
        assert_eq!(old[1], FLAG0_HAPTICS_SELECT | FLAG0_COMPATIBLE_VIBRATION);
        assert_eq!(old[1 + 38], 0);
    }

    #[test]
    fn a_write_is_whole_with_or_without_the_id_byte() {
        assert!(whole(48, 48));
        assert!(whole(47, 48));
        assert!(!whole(0, 48));
        assert!(!whole(46, 48));
        assert!(!whole(49, 48));
    }

    #[test]
    fn firmware_version_is_read() {
        let mut report = [0u8; 64];
        assert_eq!(firmware_version(&report), None);
        report[0] = FEATURE_FIRMWARE_ID;
        assert_eq!(firmware_version(&report), None);
        report[44..46].copy_from_slice(&0x0630u16.to_le_bytes());
        assert_eq!(firmware_version(&report), Some(0x0630));
        assert_eq!(firmware_version(&report[..63]), None);
    }

    #[test]
    fn a_dualshock4_usb_report_sets_the_motors() {
        let report = report(super::super::Layout::DualShock4, false, 79, 0x4000, 0x8000);
        assert_eq!(report[0], 0x05);
        assert_eq!(report[1], 0x01);
        assert_eq!((report[4], report[5]), (0x80, 0x40));
    }

    #[test]
    fn a_dualshock4_bluetooth_report_ends_in_its_crc() {
        let report = report(super::super::Layout::DualShock4, true, 547, 0x4000, 0x8000);
        assert_eq!(report[0], 0x11);
        assert_eq!(report[1], 0xC0);
        assert_eq!((report[6], report[7]), (0x80, 0x40));
        assert_eq!(
            u32::from_le_bytes(report[74..78].try_into().unwrap()),
            crc32(&[&[0xA2], &report[..74]])
        );
        assert_eq!(report.len(), 547);
    }
}
