//! Frame times as a distribution, not only a mean, so that stalls show: every
//! presented frame's time goes in, and with the frame-rate line, every five
//! seconds, one line gives the median, the 95th and 99th percentiles, the
//! longest frame and how many took over 100 ms and over a second, beside what
//! stalls frames: host pipelines queued and made a second, waits for new
//! memory to be resident, and the commit the system has left. The panel (F3)
//! shows the last one.

use std::time::Instant;

/// Frame times kept for the percentiles of one line (about 13 s at 300 fps);
/// past it the counts and the longest frame stay exact.
const KEPT: usize = 4096;

/// The times of the frames since the last [`FrameTimes::take`], in ms.
#[derive(Default)]
pub(super) struct FrameTimes {
    ms: Vec<f32>,
    frames: u32,
    longest: f32,
    over_100: u32,
    over_1s: u32,
}

/// What [`FrameTimes::take`] gives back, in ms. The percentiles are nearest
/// rank: a value some frame took, such that that share of frames took as
/// long or less.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Summary {
    pub(super) frames: u32,
    pub(super) p50: f32,
    pub(super) p95: f32,
    pub(super) p99: f32,
    pub(super) longest: f32,
    pub(super) over_100: u32,
    pub(super) over_1s: u32,
}

impl FrameTimes {
    pub(super) fn push(&mut self, ms: f32) {
        self.frames += 1;
        self.longest = self.longest.max(ms);
        self.over_100 += u32::from(ms > 100.0);
        self.over_1s += u32::from(ms > 1000.0);
        if self.ms.len() < KEPT {
            self.ms.push(ms);
        }
    }

    /// The frames since the last call (none: `None`), and a fresh start.
    pub(super) fn take(&mut self) -> Option<Summary> {
        if self.frames == 0 {
            return None;
        }
        self.ms.sort_unstable_by(f32::total_cmp);
        let n = self.ms.len();
        // Nearest rank, in whole numbers: the ceil(p * n / 100)-th time.
        let at = |percent: usize| self.ms[(percent * n).div_ceil(100).clamp(1, n) - 1];
        let summary = Summary {
            frames: self.frames,
            p50: at(50),
            p95: at(95),
            p99: at(99),
            longest: self.longest,
            over_100: self.over_100,
            over_1s: self.over_1s,
        };
        self.ms.clear();
        (self.frames, self.longest, self.over_100, self.over_1s) = (0, 0.0, 0, 0);
        Some(summary)
    }
}

/// One line's numbers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Stalls {
    pub(super) times: Summary,
    /// Host pipelines queued or being made.
    pub(super) queued: u64,
    pub(super) made_per_s: f64,
    /// Waits for new memory to be resident, ms a frame.
    pub(super) resident_ms: f64,
    pub(super) commit_left_gb: f64,
}

/// The last line's numbers, for the panel.
#[cfg(feature = "diagnostics")]
pub(super) static LAST: std::sync::Mutex<Option<Stalls>> = std::sync::Mutex::new(None);

/// The frame-rate meter's part: frame times, and the totals the next line
/// counts from.
pub(super) struct Meter {
    times: FrameTimes,
    last: Option<Instant>,
    since: Instant,
    made: u64,
    resident_us: u64,
}

impl Meter {
    pub(super) fn new() -> Meter {
        Meter {
            times: FrameTimes::default(),
            last: None,
            since: Instant::now(),
            made: 0,
            resident_us: 0,
        }
    }

    /// A frame was presented at `now`.
    pub(super) fn presented(&mut self, now: Instant) {
        if let Some(last) = self.last.replace(now) {
            self.times.push((now - last).as_secs_f32() * 1000.0);
        }
    }

    /// Logs the line, from the totals since the start: `made` host pipelines,
    /// `resident_us` waited for new memory; `queued` and `commit` (bytes) now.
    pub(super) fn line(&mut self, queued: u64, made: u64, resident_us: u64, commit: u64) {
        let Some(times) = self.times.take() else {
            return;
        };
        let now = Instant::now();
        let seconds = (now - self.since).as_secs_f64().max(1e-3);
        let stalls = Stalls {
            times,
            queued,
            made_per_s: made.saturating_sub(self.made) as f64 / seconds,
            resident_ms: resident_us.saturating_sub(self.resident_us) as f64
                / 1e3
                / f64::from(times.frames),
            commit_left_gb: commit as f64 / f64::from(1u32 << 30),
        };
        (self.since, self.made, self.resident_us) = (now, made, resident_us);
        tracing::info!(
            "frame times over {seconds:.1} s, {} frames: median {:.1} ms, 95th percentile {:.1}, 99th {:.1}, longest {:.1}; \
             {} over 100 ms, {} over 1 s; host pipelines {queued} queued, {:.1} made a second; waits for new memory to be \
             resident {:.2} ms a frame; commit left {:.1} GB",
            times.frames,
            times.p50,
            times.p95,
            times.p99,
            times.longest,
            times.over_100,
            times.over_1s,
            stalls.made_per_s,
            stalls.resident_ms,
            stalls.commit_left_gb
        );
        #[cfg(feature = "diagnostics")]
        if let Ok(mut last) = LAST.lock() {
            *last = Some(stalls);
        }
    }
}

/// The panel's lines for `s`, with `pipeline_wait_ms` a frame (summed over
/// threads), each at most 40 characters of the panel's font.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(super) fn panel_lines(s: &Stalls, pipeline_wait_ms: f64) -> [String; 5] {
    let t = &s.times;
    [
        format!(
            "P50 {:.0}  P95 {:.0}  P99 {:.0}  MAX {:.0}",
            t.p50, t.p95, t.p99, t.longest
        ),
        format!("OVER 100 MS {}  OVER 1 S {}", t.over_100, t.over_1s),
        format!("PIPES QUEUED {}  MADE/S {:.1}", s.queued, s.made_per_s),
        format!(
            "WAITS PIPES {pipeline_wait_ms:.1}  RESIDENT {:.1} MS",
            s.resident_ms
        ),
        format!("COMMIT LEFT {:.1} GB", s.commit_left_gb),
    ]
}

#[cfg(test)]
mod tests {
    use super::{FrameTimes, Stalls, Summary, panel_lines};

    #[test]
    fn frame_times_give_percentiles_counts_and_the_longest() {
        let mut t = FrameTimes::default();
        assert_eq!(t.take(), None, "no frame, no line");
        // 98 smooth frames, one hitch and one stall.
        for _ in 0..98 {
            t.push(10.0);
        }
        t.push(150.0);
        t.push(2000.0);
        let s = t.take().unwrap();
        assert_eq!(
            (s.frames, s.p50, s.p95, s.longest),
            (100, 10.0, 10.0, 2000.0)
        );
        assert_eq!(s.p99, 150.0, "the 99th of 100 frames is the second longest");
        assert_eq!((s.over_100, s.over_1s), (2, 1));
        assert_eq!(t.take(), None, "taking starts afresh");
    }

    #[test]
    fn percentiles_are_nearest_rank_without_float_rounding() {
        let mut t = FrameTimes::default();
        for ms in 1..=20 {
            t.push(ms as f32);
        }
        let s = t.take().unwrap();
        // ceil(0.95 * 20) = 19, ceil(0.99 * 20) = 20, ceil(0.5 * 20) = 10.
        assert_eq!((s.p50, s.p95, s.p99), (10.0, 19.0, 20.0));
    }

    #[test]
    fn past_the_kept_times_the_counts_stay_exact() {
        let mut t = FrameTimes::default();
        for _ in 0..super::KEPT {
            t.push(16.0);
        }
        for _ in 0..10 {
            t.push(1500.0);
        }
        let s = t.take().unwrap();
        assert_eq!(s.frames as usize, super::KEPT + 10);
        assert_eq!((s.over_100, s.over_1s, s.longest), (10, 10, 1500.0));
    }

    #[test]
    fn the_panel_lines_fit_its_box_and_font() {
        let s = Stalls {
            times: Summary {
                frames: 9999,
                p50: 9999.0,
                p95: 9999.0,
                p99: 9999.0,
                longest: 99999.0,
                over_100: 9999,
                over_1s: 999,
            },
            queued: 99999,
            made_per_s: 999.9,
            resident_ms: 999.9,
            commit_left_gb: 99.9,
        };
        for line in panel_lines(&s, 9999.9) {
            assert!(
                line.len() <= 40,
                "{line:?} is longer than the panel's 40 columns"
            );
            assert!(
                line.bytes()
                    .all(|c| c == b' '
                        || crate::host::font::glyph(c) != crate::host::font::glyph(b'#')),
                "{line:?} has a character the panel cannot draw"
            );
        }
    }
}
