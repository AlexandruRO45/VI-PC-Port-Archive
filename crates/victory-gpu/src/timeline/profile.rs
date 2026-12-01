//! One-shot timeline at host base Present boundaries, bounded after it starts.

use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::{record, report};

pub(super) const MAX_FRAMES: u64 = 20;
pub(super) const WALL_LIMIT: Duration = Duration::from_secs(3);

struct Options {
    dir: PathBuf,
    frames: u64,
    warm: Duration,
    min_draws: u64,
    manual: bool,
    auto: Option<Duration>,
    fallback: Duration,
}

fn options() -> Option<&'static Options> {
    static OPTIONS: OnceLock<Option<Options>> = OnceLock::new();
    OPTIONS
        .get_or_init(|| {
            let dir =
                PathBuf::from(std::env::var_os("VICTORY_FRAME_TRACE").filter(|s| !s.is_empty())?);
            if !dir.is_absolute() {
                tracing::warn!("VICTORY_FRAME_TRACE requires an absolute output directory");
                return None;
            }
            if let Err(error) = victory_core::ensure_outside_repo(&dir) {
                tracing::warn!(%error, "invalid frame trace directory");
                return None;
            }
            let number = |name| std::env::var(name).ok()?.trim().parse::<u64>().ok();
            let manual = crate::switch::on("VICTORY_FRAME_TRACE_ARM");
            let auto = if manual {
                number("VICTORY_FRAME_TRACE_AUTO_S").map(Duration::from_secs)
            } else {
                Some(Duration::ZERO)
            };
            Some(Options {
                dir,
                frames: number("VICTORY_FRAME_TRACE_FRAMES")
                    .unwrap_or(12)
                    .clamp(1, MAX_FRAMES),
                warm: Duration::from_secs(number("VICTORY_FRAME_TRACE_WARM_S").unwrap_or(30)),
                min_draws: number("VICTORY_FRAME_TRACE_MIN_DRAWS").unwrap_or(0),
                manual,
                auto,
                fallback: Duration::from_secs(
                    number("VICTORY_FRAME_TRACE_FALLBACK_S").unwrap_or(60),
                ),
            })
        })
        .as_ref()
}

pub(crate) fn enabled() -> bool {
    options().is_some()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Trigger {
    Draws,
    ManualFallback,
}

impl Trigger {
    fn label(self) -> &'static str {
        match self {
            Self::Draws => "draw_threshold",
            Self::ManualFallback => "manual_fallback",
        }
    }
}

#[derive(Default)]
struct Gate {
    last_draws: Option<u64>,
    qualifying: u8,
}

impl Gate {
    fn observe(
        &mut self,
        options: &Options,
        elapsed: Duration,
        armed: Option<Duration>,
        ready: bool,
        shown: bool,
        total_draws: u64,
    ) -> (u64, Option<Trigger>) {
        let delta = self
            .last_draws
            .replace(total_draws)
            .map_or(0, |old| total_draws.saturating_sub(old));
        let eligible = ready && shown && elapsed >= options.warm;
        let can_start = armed.is_some() || options.auto.is_some_and(|auto| elapsed >= auto);
        self.qualifying = if eligible && can_start && delta >= options.min_draws {
            self.qualifying.saturating_add(1)
        } else {
            0
        };
        let trigger = if self.qualifying >= 2 {
            Some(Trigger::Draws)
        } else if eligible && armed.is_some_and(|since| since >= options.fallback) {
            Some(Trigger::ManualFallback)
        } else {
            None
        };
        (delta, trigger)
    }
}

#[derive(Default)]
enum Stage {
    #[default]
    Waiting,
    Recording {
        began: Instant,
        frames: u64,
    },
    Done,
}

enum Message {
    Started(Instant, Trigger),
    FrameLimit,
}

struct Capture {
    started: Instant,
    ready: AtomicBool,
    done: AtomicBool,
    armed: OnceLock<Instant>,
    state: Mutex<(Gate, Stage)>,
    send: mpsc::Sender<Message>,
}

static CAPTURE: OnceLock<Option<Arc<Capture>>> = OnceLock::new();

impl Capture {
    fn stop(&self) -> u64 {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let frames = match std::mem::replace(&mut state.1, Stage::Done) {
            Stage::Recording { frames, .. } => {
                record::stop();
                frames
            }
            _ => 0,
        };
        self.done.store(true, Ordering::Release);
        frames
    }

    fn observe(&self, options: &Options, id: u64, total_draws: u64, shown: bool) {
        if self.done.load(Ordering::Acquire) {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (delta, trigger) = state.0.observe(
            options,
            self.started.elapsed(),
            self.armed.get().map(Instant::elapsed),
            self.ready.load(Ordering::Acquire),
            shown,
            total_draws,
        );
        match (&mut state.1, trigger) {
            (stage @ Stage::Waiting, Some(trigger)) => {
                let began = Instant::now();
                record::begin();
                record::base_frame(id, delta, shown);
                *stage = Stage::Recording { began, frames: 0 };
                let _ = self.send.send(Message::Started(began, trigger));
            }
            (Stage::Recording { began, frames }, _)
                if *frames < options.frames && began.elapsed() < WALL_LIMIT =>
            {
                record::base_frame(id, delta, shown);
                *frames += 1;
                if *frames == options.frames {
                    record::stop();
                    let _ = self.send.send(Message::FrameLimit);
                }
            }
            _ => {}
        }
    }
}

fn worker(
    capture: &Capture,
    options: &Options,
    receive: mpsc::Receiver<Message>,
) -> io::Result<()> {
    let epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let dir = options
        .dir
        .join(format!("run-{}-{epoch}", std::process::id()));
    victory_core::ensure_outside_repo(&dir).map_err(io::Error::other)?;
    std::fs::create_dir_all(&options.dir)?;
    std::fs::create_dir(&dir)?;
    let status = |text: &str| std::fs::write(dir.join("status.txt"), text);
    status("preparing\n")?;
    record::make_room();
    crate::host::timeline_ready();
    status("waiting_for_base_presents\n")?;
    capture.ready.store(true, Ordering::Release);
    let (began, trigger) = loop {
        let message = if options.manual && capture.armed.get().is_none() {
            if options.dir.join("arm.flag").is_file() {
                status("manually_armed\n")?;
                let _ = capture.armed.set(Instant::now());
            }
            match receive.recv_timeout(Duration::from_millis(250)) {
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                result => result.ok(),
            }
        } else {
            receive.recv().ok()
        };
        match message {
            Some(Message::Started(began, trigger)) => break (began, trigger),
            _ => return Ok(()),
        }
    };

    let before = report::Threads::now();
    let reached_frames = matches!(
        receive.recv_timeout(WALL_LIMIT.saturating_sub(began.elapsed())),
        Ok(Message::FrameLimit)
    );
    let observed = capture.stop();
    let data = record::end();
    let after = report::Threads::now();
    let clock = crate::host::timeline_clock();
    let stamps = crate::host::timeline_stamps(clock);
    let stamp_count = stamps.len();
    let stamp_ready = stamps.iter().filter(|&&pair| pair != (0, 0)).count();
    let stamp_attempted = crate::host::timeline_stamps_attempted();
    let boundaries = || {
        data.events
            .iter()
            .filter(|e| e.kind == record::Kind::Frame)
            .map(|e| e.t0)
    };
    let samples = match (boundaries().min().zip(boundaries().max()), clock) {
        (Some((lo, hi)), Some(clock)) if lo < hi => {
            match crate::host::gpu_samples::write(&dir.join("gpu-samples.tsv"), (lo, hi), clock) {
                Ok(true) => "written",
                Ok(false) => "probe_not_enabled",
                Err(error) => {
                    tracing::warn!(%error, "in-list GPU timestamp export failed");
                    "export_failed"
                }
            }
        }
        (_, None) => "clock_unavailable",
        _ => "no_complete_interval",
    };
    let stop = if reached_frames || observed == options.frames {
        "frame_limit"
    } else {
        "wall_limit"
    };
    let summary = format!(
        "stop={stop}; intervals={observed}/{}; trigger={}; min_draw_delta={}; event_count={}; event_overflow={}; \
         timestamp_slots_readable={stamp_ready}/{stamp_count}; timestamp_attempts={stamp_attempted}; \
         writers_busy={}; gpu_samples={samples}\n",
        options.frames,
        trigger.label(),
        options.min_draws,
        data.events.len(),
        data.lost,
        data.writers_busy,
    );
    if let Err(error) = report::write(&dir.join("timeline.json"), data, &before, &after, stamps) {
        let _ = status(&format!("export_failed: {error}\n{summary}"));
        return Err(error);
    }
    status(&summary)
}

/// A base present on the host swap chain, after its result is known.
pub(crate) fn base_frame(id: u64, shown: bool) {
    let Some(options) = options() else { return };
    let capture = CAPTURE.get_or_init(|| {
        let (send, receive) = mpsc::channel();
        let capture = Arc::new(Capture {
            started: Instant::now(),
            ready: AtomicBool::new(false),
            done: AtomicBool::new(false),
            armed: OnceLock::new(),
            state: Mutex::default(),
            send,
        });
        let owned = capture.clone();
        std::thread::Builder::new()
            .name("victory-frame-trace".into())
            .spawn(move || {
                if let Err(error) = worker(&owned, options, receive) {
                    owned.stop();
                    tracing::warn!(%error, "frame trace failed");
                }
            })
            .map_err(|error| tracing::warn!(%error, "could not start frame trace worker"))
            .ok()?;
        Some(capture)
    });
    if let Some(capture) = capture {
        capture.observe(options, id, crate::draw::drawn(), shown);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eligibility_survives_late_manual_arming_and_checks_present_status() {
        let options = Options {
            dir: PathBuf::new(),
            frames: 12,
            warm: Duration::from_secs(30),
            min_draws: 100,
            manual: true,
            auto: None,
            fallback: Duration::from_secs(60),
        };
        let mut gate = Gate::default();
        let elapsed = Duration::from_secs(2 * 3600);
        let mut observe = |draws, shown, armed: Option<u64>| {
            gate.observe(
                &options,
                elapsed,
                armed.map(Duration::from_secs),
                true,
                shown,
                draws,
            )
        };
        assert_eq!(observe(10_000, true, None), (0, None));
        assert_eq!(observe(10_200, true, None), (200, None));
        assert_eq!(observe(10_400, true, Some(1)), (200, None));
        assert_eq!(observe(10_600, false, Some(2)), (200, None));
        assert_eq!(observe(10_800, true, Some(3)), (200, None));
        assert_eq!(observe(11_000, true, Some(4)), (200, Some(Trigger::Draws)));
        assert_eq!(observe(11_001, true, Some(59)), (1, None));
        assert_eq!(
            observe(11_002, true, Some(60)),
            (1, Some(Trigger::ManualFallback))
        );
    }

    fn run_fixture(finish: bool) {
        let options = options().expect("point VICTORY_FRAME_TRACE at an empty temporary directory");
        assert_eq!(options.frames, 2);
        assert_eq!(options.warm, Duration::ZERO);
        assert!(!options.manual);
        base_frame(1, true);
        let deadline = Instant::now() + Duration::from_secs(30);
        let capture = CAPTURE
            .get()
            .and_then(Option::as_ref)
            .expect("profile worker");
        while !capture.ready.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "profile setup timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
        base_frame(2, true);
        base_frame(3, true);
        assert!(record::on());
        record::fill_fixture_events();
        if finish {
            base_frame(4, false);
            base_frame(5, true);
        }
        let dir = std::fs::read_dir(&options.dir)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let status = loop {
            let status = std::fs::read_to_string(dir.join("status.txt")).unwrap();
            if status.starts_with("stop=") {
                break status;
            }
            assert!(
                Instant::now() < deadline,
                "profile export timed out: {status}"
            );
            std::thread::sleep(Duration::from_millis(5));
        };
        assert!(!record::on());
        assert!(status.contains("event_overflow=1;"), "{status}");
        let trace = std::fs::read_to_string(dir.join("timeline.json")).unwrap();
        let boundaries = if finish { 3 } else { 1 };
        assert_eq!(
            trace.matches("\"name\":\"a frame ends\"").count(),
            boundaries
        );
        assert_eq!(
            trace.matches("\"name\":\"base present status\"").count(),
            boundaries
        );
        if finish {
            assert!(
                status.contains("stop=frame_limit; intervals=2/2;"),
                "{status}"
            );
            assert!(trace.contains("\"args\":{\"a\":0,\"b\":4}"));
            assert!(trace.contains("\"args\":{\"a\":1,\"b\":5}"));
        } else {
            assert!(
                status.contains("stop=wall_limit; intervals=0/2;"),
                "{status}"
            );
        }
    }

    #[test]
    #[ignore = "requires an empty external VICTORY_FRAME_TRACE directory, two frames and zero warmup"]
    fn overflowed_capture_exports_all_frame_and_status_markers() {
        run_fixture(true);
    }

    #[test]
    #[ignore = "requires an empty external VICTORY_FRAME_TRACE directory, two frames and zero warmup"]
    fn stalled_presents_stop_at_the_wall_limit() {
        run_fixture(false);
    }
}
