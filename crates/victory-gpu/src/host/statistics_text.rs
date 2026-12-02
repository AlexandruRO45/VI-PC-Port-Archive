//! Labels and cached Windows font bitmaps for the statistics overlays.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use windows::Win32::Graphics::Gdi::*;
use windows::core::{PCWSTR, w};

pub(super) struct Labels {
    pub frame: &'static str,
    pub longest: &'static str,
    pub draws: &'static str,
    pub dropped: &'static str,
    pub submit_busy: &'static str,
    pub waits_for_gpu: &'static str,
    pub gpu_busy: &'static str,
    pub idle_behind_us: &'static str,
    pub recording: &'static str,
    pub copy_back: &'static str,
    pub mb_up: &'static str,
    pub textures: &'static str,
    pub back: &'static str,
    pub ram: &'static str,
    pub in_memory: &'static str,
    pub vram: &'static str,
    pub shared: &'static str,
    pub this_panel: &'static str,
    pub us_a_frame: &'static str,
    pub native: &'static str,
    pub fg: &'static str,
}

impl Labels {
    fn new(mut label: impl FnMut(&'static str, &'static str) -> &'static str) -> Self {
        Self {
            frame: label("cli.panel.frame", "FRAME"),
            longest: label("cli.panel.longest", "LONGEST"),
            draws: label("cli.panel.draws", "DRAWS"),
            dropped: label("cli.panel.dropped", "DROPPED"),
            submit_busy: label("cli.panel.submit_busy", "SUBMIT BUSY"),
            waits_for_gpu: label("cli.panel.waits_for_gpu", "WAITS FOR GPU"),
            gpu_busy: label("cli.panel.gpu_busy", "GPU BUSY"),
            idle_behind_us: label("cli.panel.idle_behind_us", "IDLE BEHIND US"),
            recording: label("cli.panel.recording", "RECORDING"),
            copy_back: label("cli.panel.copy_back", "COPY BACK"),
            mb_up: label("cli.panel.mb_up", "MB UP"),
            textures: label("cli.panel.textures", "TEXTURES"),
            back: label("cli.panel.back", "BACK"),
            ram: label("cli.panel.ram", "RAM"),
            in_memory: label("cli.panel.in_memory", "IN MEMORY"),
            vram: label("cli.panel.vram", "VRAM"),
            shared: label("cli.panel.shared", "SHARED"),
            this_panel: label("cli.panel.this_panel", "THIS PANEL"),
            us_a_frame: label("cli.panel.us_a_frame", "US A FRAME"),
            native: label("cli.panel.native", "NATIVE"),
            fg: label("cli.panel.fg", "FG"),
        }
    }
}

pub(super) struct StatisticsText {
    pub labels: Labels,
    pub font: Option<Font>,
    pub panel_width: u32,
    pub fps_width: u32,
}

static TEXT: OnceLock<StatisticsText> = OnceLock::new();

pub(super) fn statistics() -> &'static StatisticsText {
    TEXT.get_or_init(|| StatisticsText {
        labels: Labels::new(|_, english| english),
        font: None,
        panel_width: 0,
        fps_width: 0,
    })
}

/// Prepares translated labels and their font before the presenter starts.
pub fn localize_statistics(translate: fn(&'static str) -> &'static str) {
    let mut characters: BTreeSet<char> = "0123456789.-/ FPSMSGBNaNinf".chars().collect();
    let labels = Labels::new(|key, english| {
        let translated = translate(key);
        let label = if translated == key {
            english
        } else {
            translated
        };
        characters.extend(label.chars());
        label
    });
    let font = if characters.iter().any(|c| !c.is_ascii()) {
        let Some(font) = Font::new(&characters) else {
            tracing::warn!("No system font covers the statistics labels; showing English");
            return;
        };
        Some(font)
    } else {
        None
    };
    let (panel_width, fps_width) = font.as_ref().map_or((0, 0), |font| {
        let digits = ('0'..='9').map(|c| font.width(c)).max().unwrap_or(0);
        // Use roomy numeric widths so the box can keep the same size as the numbers change.
        let panel = super::panel::width_sample(&labels)
            .iter()
            .map(|line| font.measure(line))
            .max()
            .unwrap_or(0)
            + 3 * digits;
        let fps = font.measure(labels.native).max(font.measure(labels.fg))
            + 3 * digits
            + font.measure("  FPS");
        (panel, fps)
    });
    let _ = TEXT.set(StatisticsText {
        labels,
        font,
        panel_width,
        fps_width,
    });
}

struct Glyph {
    metrics: GLYPHMETRICS,
    dots: Vec<u8>,
}

pub(super) struct Font {
    glyphs: BTreeMap<char, Glyph>,
    ascent: i32,
    pub line_height: u32,
}

impl Font {
    fn new(characters: &BTreeSet<char>) -> Option<Self> {
        // SAFETY: the DC and fonts are used on this thread and released before returning.
        unsafe {
            let dc = CreateCompatibleDC(None);
            if dc.is_invalid() {
                return None;
            }
            let font = [
                (w!("Microsoft YaHei UI"), GB2312_CHARSET),
                (w!("Microsoft YaHei"), GB2312_CHARSET),
                (w!("SimSun"), GB2312_CHARSET),
                (w!("Segoe UI"), DEFAULT_CHARSET),
                (w!("Yu Gothic UI"), DEFAULT_CHARSET),
            ]
            .into_iter()
            .find_map(|(face, charset)| {
                let handle = CreateFontW(
                    -14,
                    0,
                    0,
                    0,
                    FW_NORMAL.0 as i32,
                    0,
                    0,
                    0,
                    charset,
                    OUT_TT_PRECIS,
                    CLIP_DEFAULT_PRECIS,
                    DEFAULT_QUALITY,
                    0,
                    face,
                );
                if handle.is_invalid() {
                    return None;
                }
                let previous = SelectObject(dc, handle.into());
                let font = if previous.is_invalid() {
                    None
                } else {
                    let font = Self::read(dc, characters);
                    let _ = SelectObject(dc, previous);
                    font
                };
                let _ = DeleteObject(handle.into());
                font
            });
            let _ = DeleteDC(dc);
            font
        }
    }

    fn read(dc: HDC, characters: &BTreeSet<char>) -> Option<Self> {
        let one = FIXED { value: 1, fract: 0 };
        let identity = MAT2 {
            eM11: one,
            eM22: one,
            ..Default::default()
        };
        let mut text_metrics = TEXTMETRICW::default();
        // SAFETY: the selected font and output structure are valid.
        if !unsafe { GetTextMetricsW(dc, &mut text_metrics) }.as_bool() {
            return None;
        }
        let mut glyphs = BTreeMap::new();
        for &character in characters {
            let code = u16::try_from(u32::from(character)).ok()?;
            let mut index = 0u16;
            let mut metrics = GLYPHMETRICS::default();
            let flags = GET_GLYPH_OUTLINE_FORMAT(GGO_BITMAP.0 | GGO_GLYPH_INDEX.0);
            // SAFETY: each text input and glyph index points to one UTF-16 unit.
            let count = unsafe {
                GetGlyphIndicesW(
                    dc,
                    PCWSTR(&code),
                    1,
                    &mut index,
                    GGI_MARK_NONEXISTING_GLYPHS,
                )
            };
            if count != 1 || index == u16::MAX {
                return None;
            }
            // SAFETY: query the DWORD-aligned size first, then provide a buffer of that size.
            let bytes = unsafe {
                GetGlyphOutlineW(dc, index.into(), flags, &mut metrics, 0, None, &identity)
            };
            if bytes == GDI_ERROR as u32 {
                return None;
            }
            let mut dots = vec![0; bytes as usize];
            if bytes != 0
                && unsafe {
                    GetGlyphOutlineW(
                        dc,
                        index.into(),
                        flags,
                        &mut metrics,
                        bytes,
                        Some(dots.as_mut_ptr().cast()),
                        &identity,
                    )
                } != bytes
            {
                return None;
            }
            glyphs.insert(character, Glyph { metrics, dots });
        }
        Some(Self {
            glyphs,
            ascent: text_metrics.tmAscent,
            line_height: text_metrics.tmHeight as u32 + 2,
        })
    }

    fn width(&self, c: char) -> u32 {
        self.glyphs
            .get(&c)
            .map_or(0, |glyph| glyph.metrics.gmCellIncX as u32)
    }

    fn measure(&self, text: &str) -> u32 {
        text.chars().map(|c| self.width(c)).sum()
    }

    /// Paints the same black and white pixels and pitch as the ASCII overlays.
    pub(super) fn painted(
        &self,
        lines: &[String],
        (width, height): (u32, u32),
        scale: u32,
        rim: u32,
        [black, white]: [&[u8]; 2],
        pitch: usize,
    ) -> Vec<u8> {
        let mut out = vec![0; pitch * height as usize];
        let bytes = black.len();
        for row in out.chunks_exact_mut(pitch).step_by(scale as usize) {
            for pixel in row[..width as usize * bytes].chunks_exact_mut(bytes) {
                pixel.copy_from_slice(black);
            }
        }
        let (width, height) = ((width / scale) as i32, (height / scale) as i32);
        let rim = rim as i32;
        let mut put = |x: i32, y: i32| {
            let at = (y as u32 * scale) as usize * pitch + (x as u32 * scale) as usize * bytes;
            for pixel in out[at..at + scale as usize * bytes].chunks_exact_mut(bytes) {
                pixel.copy_from_slice(white);
            }
        };
        for (line_number, line) in lines.iter().enumerate() {
            let mut pen = rim;
            let baseline = rim + line_number as i32 * self.line_height as i32 + self.ascent;
            for glyph in line.chars().filter_map(|c| self.glyphs.get(&c)) {
                let metrics = &glyph.metrics;
                let left = pen + metrics.gmptGlyphOrigin.x;
                let top = baseline - metrics.gmptGlyphOrigin.y;
                let stride = metrics.gmBlackBoxX.div_ceil(32) as usize * 4;
                if stride != 0 {
                    for (y, row) in glyph.dots.chunks_exact(stride).enumerate() {
                        let y = top + y as i32;
                        if !(rim..height - rim).contains(&y) {
                            continue;
                        }
                        for x in 0..metrics.gmBlackBoxX as usize {
                            let pixel_x = left + x as i32;
                            if row[x / 8] & (0x80 >> (x % 8)) != 0
                                && (rim..width - rim).contains(&pixel_x)
                            {
                                put(pixel_x, y);
                            }
                        }
                    }
                }
                pen += i32::from(metrics.gmCellIncX);
            }
        }
        for y in 0..height as usize {
            let top = y * scale as usize * pitch;
            for dy in 1..scale as usize {
                out.copy_within(top..top + pitch, top + dy * pitch);
            }
        }
        out
    }
}
