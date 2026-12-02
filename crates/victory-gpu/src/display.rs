//! Geometry shared by the console display, the presenter and title window input.
use std::sync::{Mutex, OnceLock};

pub const UHD: (u32, u32) = (3840, 2160);

/// A successfully applied native output profile. Only the scanout size is
/// used to plan scene, scanout and upscaler allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeOutput {
    pub scanout: (u32, u32),
    pub reported: (u32, u32),
}

impl NativeOutput {
    pub fn new(scanout: (u32, u32), reported: Option<(u32, u32)>) -> Self {
        Self {
            scanout,
            reported: reported.unwrap_or(scanout),
        }
    }

    pub fn split(self) -> bool {
        self.reported != self.scanout
    }
}

pub fn parse_mode(text: &str) -> Option<(u32, u32)> {
    let (w, h) = text.trim().split_once(['x', 'X'])?;
    let size = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    ((640..=7680).contains(&size.0) && (360..=4320).contains(&size.1)).then_some(size)
}

static NATIVE: OnceLock<NativeOutput> = OnceLock::new();

pub fn set_native(mode: NativeOutput) {
    NATIVE
        .set(mode)
        .expect("one native output per title process");
}

pub fn native() -> Option<NativeOutput> {
    NATIVE.get().copied()
}

/// Pixel edges in the swap chain, in the same order used for frame generation.
#[derive(Clone, Copy)]
struct Presented {
    hwnd: usize,
    buffer: (u32, u32),
    picture: [u32; 4],
}

static PRESENTED: Mutex<Option<Presented>> = Mutex::new(None);

#[cfg(windows)]
pub(crate) fn presented(hwnd: usize, buffer: (u32, u32), picture: Option<[u32; 4]>) {
    if native().is_some_and(NativeOutput::split) {
        let picture = picture.unwrap_or([0, 0, buffer.0, buffer.1]);
        *PRESENTED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Presented {
            hwnd,
            buffer,
            picture,
        });
    }
}

/// The picture in client units, including DPI virtualization and DXGI stretch.
/// Both Win32 queries must use the same window and DPI context. Coordinates
/// outside the picture stay outside, including captured drags over the bars.
#[derive(Clone, Copy, Debug)]
pub struct ClientViewport {
    origin: [i32; 2],
    extent: [i32; 2],
    pub logical: (u32, u32),
}

impl Presented {
    fn viewport(self, client: (i32, i32), logical: (u32, u32)) -> Option<ClientViewport> {
        let [top, left, w, h] = self.picture;
        if client.0 <= 0 || client.1 <= 0 || self.buffer.0 == 0 || self.buffer.1 == 0 {
            return None;
        }
        let edge = |p, c, b| (f64::from(p) * f64::from(c) / f64::from(b)).round() as i32;
        let x = edge(left, client.0, self.buffer.0);
        let y = edge(top, client.1, self.buffer.1);
        let width = edge(left + w, client.0, self.buffer.0) - x;
        let height = edge(top + h, client.1, self.buffer.1) - y;
        (width > 1 && height > 1).then_some(ClientViewport {
            origin: [x, y],
            extent: [width, height],
            logical,
        })
    }
}

pub fn client_viewport(hwnd: usize, client: (i32, i32)) -> Option<ClientViewport> {
    let mode = native().filter(|m| m.split())?;
    let shown = (*PRESENTED.lock().unwrap_or_else(|e| e.into_inner()))?;
    if shown.hwnd != hwnd {
        return None;
    }
    shown.viewport(client, mode.reported)
}

pub fn window_destroyed(hwnd: usize) {
    let mut shown = PRESENTED.lock().unwrap_or_else(|e| e.into_inner());
    if shown.is_some_and(|p| p.hwnd == hwnd) {
        *shown = None;
    }
}

impl ClientViewport {
    pub fn to_title(self, x: i32, y: i32) -> (i32, i32) {
        let axis = |p: i32, origin: i32, extent: i32, logical: u32| {
            ((f64::from(p) - f64::from(origin)) * f64::from(logical - 1) / f64::from(extent - 1))
                .round() as i32
        };
        (
            axis(x, self.origin[0], self.extent[0], self.logical.0),
            axis(y, self.origin[1], self.extent[1], self.logical.1),
        )
    }

    pub fn to_client(self, x: i32, y: i32) -> (i32, i32) {
        let axis = |p: i32, origin: i32, extent: i32, logical: u32| {
            (f64::from(origin) + f64::from(p) * f64::from(extent - 1) / f64::from(logical - 1))
                .round() as i32
        };
        (
            axis(x, self.origin[0], self.extent[0], self.logical.0),
            axis(y, self.origin[1], self.extent[1], self.logical.1),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_outputs_choose_the_advertised_mode_independently() {
        for size in [(2560, 1440), UHD, (3440, 1440), (1920, 1200)] {
            let mode = NativeOutput::new(size, None);
            assert_eq!(mode.reported, size);
            assert!(!mode.split());
        }
        let qhd = NativeOutput::new((2560, 1440), parse_mode(" 3840 X 2160 "));
        assert_eq!((qhd.scanout, qhd.reported), ((2560, 1440), UHD));
        assert_eq!(parse_mode("0x2160"), None);
    }

    fn assert_picture(v: ClientViewport, left: i32, top: i32, right: i32, bottom: i32) {
        let (w, h) = (v.logical.0 as i32, v.logical.1 as i32);
        for (x, y, tx, ty) in [
            (left, top, 0, 0),
            (right, top, w - 1, 0),
            (left, bottom, 0, h - 1),
            (right, bottom, w - 1, h - 1),
        ] {
            assert_eq!(v.to_title(x, y), (tx, ty));
            assert_eq!(v.to_client(tx, ty), (x, y));
        }
        let centre = (w / 2, h / 2);
        let point = v.to_client(centre.0, centre.1);
        assert_eq!(point, ((left + right + 1) / 2, (top + bottom + 1) / 2));
        for (x, y) in [point, (left + 2, bottom - 3), (right - 3, top + 2)] {
            let (tx, ty) = v.to_title(x, y);
            assert_eq!(v.to_client(tx, ty), (x, y));
        }
    }

    #[test]
    fn fullscreen_and_borderless_use_actual_client_units() {
        for buffer in [(1920, 1080), (2560, 1440), UHD] {
            let p = Presented {
                hwnd: 1,
                buffer,
                picture: [0, 0, buffer.0, buffer.1],
            };
            // Same physical 1080p monitor, PM-aware or DPI-virtualized
            // at 125% / 150%, and a smaller centred borderless window.
            for (w, h) in [(1920, 1080), (1536, 864), (1280, 720), (1600, 900)] {
                assert_picture(p.viewport((w, h), UHD).unwrap(), 0, 0, w - 1, h - 1);
            }
        }
    }

    #[test]
    fn letterbox_and_pillarbox_respect_the_presented_picture() {
        for (buffer, rect, client, bounds) in [
            (
                (3440, 1440),
                [0, 440, 2560, 1440],
                (2752, 1152),
                [352, 0, 2399, 1151],
            ),
            (
                (1920, 1200),
                [60, 0, 1920, 1080],
                (1920, 1200),
                [0, 60, 1919, 1139],
            ),
        ] {
            let p = Presented {
                hwnd: 1,
                buffer,
                picture: rect,
            };
            let v = p.viewport(client, UHD).unwrap();
            let [l, t, r, b] = bounds;
            assert_picture(v, l, t, r, b);
            assert!(v.to_title(l - 1, t - 1).0 < 0);
            assert!(v.to_title(r + 1, b + 1).1 >= UHD.1 as i32);
            assert!(p.viewport((0, 0), UHD).is_none());
        }
    }
}
