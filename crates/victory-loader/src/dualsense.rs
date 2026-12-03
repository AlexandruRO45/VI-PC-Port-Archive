//! DualSense output (`VICTORY_DUALSENSE=1`): the PS5 build's light bar colours
//! and adaptive trigger effects, written straight to the controller.
//!
//! Wine opens Linux paths through its `Z:` drive, so the controller's
//! `/dev/hidrawN` node is opened as a file and output reports are written to it
//! (USB report 0x02, or Bluetooth report 0x31 with its CRC). Only the trigger
//! and light bar fields are flagged as valid in our reports, so rumble keeps
//! coming through the usual XInput path.
//!
//! The trigger effect encodings are the controller's own (as documented by
//! Nielk1's TriggerEffectGenerator); the effects themselves are the ones the
//! PS5 build passes to `scePadSetTriggerEffect`.

use std::sync::{Condvar, Mutex};

/// A trigger effect, as the title describes it (the PS5 build's modes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trigger {
    Off,
    /// Resistance from `position` (0-9) on, `strength` 1-8.
    Feedback {
        position: u8,
        strength: u8,
    },
    /// Resistance between `start` (2-7) and `end` (start+1..=8) that gives way.
    Weapon {
        start: u8,
        end: u8,
        strength: u8,
    },
    /// Vibration from `position` (0-9) on.
    Vibration {
        position: u8,
        amplitude: u8,
        frequency: u8,
    },
    /// Resistance per zone, 0-8 each.
    MultiFeedback([u8; 10]),
    /// Resistance rising (or falling) from `start` to `end`.
    Slope {
        start: u8,
        end: u8,
        start_strength: u8,
        end_strength: u8,
    },
}

/// The controller's 11 bytes for `effect`.
pub fn encode(effect: Trigger) -> [u8; 11] {
    let mut out = [0u8; 11];
    let zones = |out: &mut [u8; 11], mode: u8, strengths: &[u8; 10]| {
        let (mut active, mut force) = (0u16, 0u32);
        for (i, &s) in strengths.iter().enumerate() {
            if s > 0 {
                active |= 1 << i;
                force |= u32::from((s.min(8) - 1) & 7) << (3 * i);
            }
        }
        if active == 0 {
            out[0] = 0x05;
            return;
        }
        out[0] = mode;
        out[1..3].copy_from_slice(&active.to_le_bytes());
        out[3..7].copy_from_slice(&force.to_le_bytes());
    };
    match effect {
        Trigger::Off => out[0] = 0x05,
        Trigger::Feedback { position, strength } => {
            let mut s = [0u8; 10];
            for z in s.iter_mut().skip(usize::from(position.min(9))) {
                *z = strength;
            }
            zones(&mut out, 0x21, &s);
        }
        Trigger::Weapon {
            start,
            end,
            strength,
        } => {
            let (start, end) = (start.clamp(2, 7), end.clamp(start.clamp(2, 7) + 1, 8));
            if strength == 0 {
                out[0] = 0x05;
            } else {
                let mask: u16 = (1 << start) | (1 << end);
                out[0] = 0x25;
                out[1..3].copy_from_slice(&mask.to_le_bytes());
                out[3] = (strength.min(8) - 1) & 7;
            }
        }
        Trigger::Vibration {
            position,
            amplitude,
            frequency,
        } => {
            let mut s = [0u8; 10];
            for z in s.iter_mut().skip(usize::from(position.min(9))) {
                *z = amplitude;
            }
            if frequency == 0 {
                out[0] = 0x05;
            } else {
                zones(&mut out, 0x26, &s);
                if out[0] == 0x26 {
                    out[9] = frequency;
                }
            }
        }
        Trigger::MultiFeedback(s) => zones(&mut out, 0x21, &s),
        Trigger::Slope {
            start,
            end,
            start_strength,
            end_strength,
        } => {
            let (start, end) = (start.min(8), end.clamp(start.min(8) + 1, 9));
            let slope =
                (f32::from(end_strength) - f32::from(start_strength)) / f32::from(end - start);
            let mut s = [0u8; 10];
            for (i, z) in s.iter_mut().enumerate() {
                let i = i as u8;
                if i >= start {
                    *z = if i <= end {
                        (f32::from(start_strength) + slope * f32::from(i - start)).round() as u8
                    } else {
                        end_strength
                    };
                }
            }
            zones(&mut out, 0x21, &s);
        }
    }
    out
}

/// What the controller should show; `None` where the title has not said.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Output {
    /// Left (L2) and right (R2).
    pub triggers: [Option<Trigger>; 2],
    pub light_bar: Option<[u8; 3]>,
}

/// The light bar's colour after a reset: the system's player one blue.
pub const LIGHT_BAR_DEFAULT: [u8; 3] = [0, 0, 64];

/// The common part of an output report (after the report id, and for
/// Bluetooth after its two tag bytes): 47 bytes.
fn common(out: &Output) -> [u8; 47] {
    let mut c = [0u8; 47];
    if let Some(r) = out.triggers[1] {
        c[0] |= 0x04;
        c[10..21].copy_from_slice(&encode(r));
    }
    if let Some(l) = out.triggers[0] {
        c[0] |= 0x08;
        c[21..32].copy_from_slice(&encode(l));
    }
    if let Some([r, g, b]) = out.light_bar {
        c[1] |= 0x04;
        c[44] = r;
        c[45] = g;
        c[46] = b;
    }
    c
}

/// USB output report 0x02 (63 bytes).
pub fn usb_report(out: &Output) -> [u8; 63] {
    let mut r = [0u8; 63];
    r[0] = 0x02;
    r[1..48].copy_from_slice(&common(out));
    r
}

/// Bluetooth output report 0x31 (78 bytes) with sequence number `seq` (0-15).
pub fn bluetooth_report(out: &Output, seq: u8) -> [u8; 78] {
    let mut r = [0u8; 78];
    r[0] = 0x31;
    r[1] = (seq & 0x0f) << 4;
    r[2] = 0x10;
    r[3..50].copy_from_slice(&common(out));
    let crc = crc32(&[&[0xa2], &r[..74]]);
    r[74..].copy_from_slice(&crc.to_le_bytes());
    r
}

/// CRC-32 (IEEE, as zlib) over the concatenation of `parts`.
fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = !0u32;
    for part in parts {
        for &b in *part {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
    }
    !crc
}

/// A DualSense found under `/sys/class/hidraw` (through Wine's `Z:` drive).
#[derive(Debug, Clone)]
pub struct Device {
    /// The Windows path of its `/dev/hidrawN`.
    pub path: String,
    pub bluetooth: bool,
}

/// The `HID_ID` of a DualSense (or DualSense Edge) in a `uevent` file:
/// whether it is one, and whether over Bluetooth.
fn dualsense_id(uevent: &str) -> Option<bool> {
    let id = uevent.lines().find_map(|l| l.strip_prefix("HID_ID="))?;
    let mut parts = id.split(':');
    let bus = u32::from_str_radix(parts.next()?, 16).ok()?;
    let vendor = u32::from_str_radix(parts.next()?, 16).ok()?;
    let product = u32::from_str_radix(parts.next()?, 16).ok()?;
    (vendor == 0x054c && matches!(product, 0x0ce6 | 0x0df2)).then_some(bus == 0x0005)
}

/// The first DualSense connected.
pub fn find() -> Option<Device> {
    let mut found: Vec<(String, bool)> = std::fs::read_dir(r"Z:\sys\class\hidraw")
        .ok()?
        .filter_map(|e| {
            let name = e.ok()?.file_name().into_string().ok()?;
            let uevent =
                std::fs::read_to_string(format!(r"Z:\sys\class\hidraw\{name}\device\uevent"))
                    .ok()?;
            Some((name, dualsense_id(&uevent)?))
        })
        .collect();
    found.sort();
    found.into_iter().next().map(|(name, bluetooth)| Device {
        path: format!(r"Z:\dev\{name}"),
        bluetooth,
    })
}

/// The latest output asked for, and whether it was written yet.
static WANTED: Mutex<(Output, bool)> = Mutex::new((
    Output {
        triggers: [None, None],
        light_bar: None,
    },
    true,
));
static CHANGED: Condvar = Condvar::new();

/// Asks for `out` to be shown; written by the output thread when it changed.
pub fn show(out: Output) {
    let mut wanted = WANTED.lock().unwrap_or_else(|e| e.into_inner());
    if wanted.0 != out {
        *wanted = (out, false);
        CHANGED.notify_one();
    }
}

/// Starts the thread that writes the controller's output reports. It finds
/// the controller again when it is plugged in later or a write fails.
pub fn start() {
    let spawned = std::thread::Builder::new().name("victory-dualsense".into()).spawn(|| {
        use std::io::Write;
        let mut device: Option<(Device, std::fs::File)> = None;
        let mut seq = 0u8;
        let mut announced = false;
        loop {
            let out = {
                let mut wanted = WANTED.lock().unwrap_or_else(|e| e.into_inner());
                while wanted.1 {
                    wanted = CHANGED.wait(wanted).unwrap_or_else(|e| e.into_inner());
                }
                wanted.1 = true;
                wanted.0
            };
            if device.is_none() {
                device = find().and_then(|d| {
                    let file = std::fs::OpenOptions::new().read(true).write(true).open(&d.path).ok()?;
                    tracing::info!(path = %d.path, bluetooth = d.bluetooth, "DualSense: writing light bar and trigger effects to it");
                    Some((d, file))
                });
                if device.is_none() && !announced {
                    tracing::warn!("DualSense: none found under /sys/class/hidraw; light bar and trigger effects are not shown");
                    announced = true;
                }
            }
            if let Some((d, file)) = device.as_mut() {
                let written = if d.bluetooth {
                    seq = (seq + 1) & 0x0f;
                    file.write_all(&bluetooth_report(&out, seq))
                } else {
                    file.write_all(&usb_report(&out))
                };
                if let Err(e) = written {
                    tracing::warn!(error = %e, "DualSense: write failed; looking for it again");
                    device = None;
                    // Retry with this output once it is found again.
                    WANTED.lock().unwrap_or_else(|e| e.into_inner()).1 = false;
                    std::thread::sleep(std::time::Duration::from_secs(2));
                }
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "DualSense: the output thread did not start");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trigger_encodings() {
        assert_eq!(encode(Trigger::Off), [5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        // Weapon from 2 to 6 at full strength: the bytes tested on a pad.
        assert_eq!(
            encode(Trigger::Weapon {
                start: 2,
                end: 6,
                strength: 8
            }),
            [0x25, 0x44, 0x00, 0x07, 0, 0, 0, 0, 0, 0, 0]
        );
        // Vibration from zone 4, amplitude 8, 30 Hz: zones 4-9, 7 in each.
        let v = encode(Trigger::Vibration {
            position: 4,
            amplitude: 8,
            frequency: 30,
        });
        let force: u32 = (4..10).map(|z| 7u32 << (3 * z)).sum();
        assert_eq!(v[..3], [0x26, 0xf0, 0x03]);
        assert_eq!(u32::from_le_bytes(v[3..7].try_into().unwrap()), force);
        assert_eq!(v[9], 30);
        // Feedback from zone 5 at strength 3.
        let f = encode(Trigger::Feedback {
            position: 5,
            strength: 3,
        });
        assert_eq!(f[0], 0x21);
        assert_eq!(u16::from_le_bytes([f[1], f[2]]), 0b11_1110_0000);
        assert_eq!(
            u32::from_le_bytes(f[3..7].try_into().unwrap()),
            (5..10).map(|z| 2u32 << (3 * z)).sum()
        );
        // Per zone, as the title's multi-position effects send it.
        let m = encode(Trigger::MultiFeedback([0, 0, 0, 0, 0, 0, 2, 3, 2, 2]));
        assert_eq!(u16::from_le_bytes([m[1], m[2]]), 0b11_1100_0000);
        assert_eq!(encode(Trigger::MultiFeedback([0; 10]))[0], 0x05);
        // A slope from 1 to 8 over zones 0-7.
        let s = encode(Trigger::Slope {
            start: 0,
            end: 7,
            start_strength: 1,
            end_strength: 8,
        });
        assert_eq!(u16::from_le_bytes([s[1], s[2]]), 0x3ff);
        assert_eq!(s[3] & 7, 0);
    }

    #[test]
    fn reports() {
        let out = Output {
            triggers: [
                None,
                Some(Trigger::Weapon {
                    start: 2,
                    end: 6,
                    strength: 8,
                }),
            ],
            light_bar: Some([255, 0, 255]),
        };
        let usb = usb_report(&out);
        assert_eq!((usb[0], usb[1], usb[2]), (0x02, 0x04, 0x04));
        assert_eq!(usb[11..15], [0x25, 0x44, 0x00, 0x07]);
        assert_eq!(usb[45..48], [255, 0, 255]);
        let bt = bluetooth_report(&out, 3);
        assert_eq!(bt[..5], [0x31, 0x30, 0x10, 0x04, 0x04]);
        assert_eq!(bt[3..50], usb[1..48]);
        assert_eq!(crc32(&[b"123456789"]), 0xcbf4_3926);
        let crc = u32::from_le_bytes(bt[74..].try_into().unwrap());
        assert_eq!(crc, crc32(&[&[0xa2], &bt[..74]]));
    }

    #[test]
    fn devices() {
        assert_eq!(
            dualsense_id("DRIVER=playstation\nHID_ID=0003:0000054C:00000CE6\n"),
            Some(false)
        );
        assert_eq!(dualsense_id("HID_ID=0005:0000054C:00000DF2"), Some(true));
        assert_eq!(dualsense_id("HID_ID=0003:0000046D:0000C08B"), None);
    }
}
