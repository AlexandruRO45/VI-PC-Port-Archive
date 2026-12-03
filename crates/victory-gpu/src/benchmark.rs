//! 3D phase clock for input benchmarks, adapted from Vesper a8fd1d4.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("VICTORY_INPUT_RECORD").is_some() || std::env::var_os("VICTORY_INPUT_PLAY").is_some()
    })
}

/// Minimum per-frame draws sustained across `GAMEPLAY_STREAK_MIN` consecutive
/// presented frames to treat the session as active 3D gameplay rather than
/// boot logos, loading screens, or menus (which typically submit 3–40 draws).
const GAMEPLAY_DRAWS_MIN: u64 = 200;
const GAMEPLAY_STREAK_MIN: u32 = 20;

static LAST_DRAWS_TOTAL: AtomicU64 = AtomicU64::new(u64::MAX);
static GAMEPLAY_STREAK: AtomicU32 = AtomicU32::new(0);
static IN_GAMEPLAY: AtomicBool = AtomicBool::new(false);
static GAMEPLAY_START: OnceLock<Instant> = OnceLock::new();

#[inline]
fn step_gameplay_detector(
    draws_total: u64,
    now: Instant,
    last_total: &AtomicU64,
    streak: &AtomicU32,
    in_gameplay: &AtomicBool,
    started_at: &OnceLock<Instant>,
) -> bool {
    if in_gameplay.load(Ordering::Acquire) {
        return false;
    }
    let prev = last_total.swap(draws_total, Ordering::AcqRel);
    if prev == u64::MAX {
        return false;
    }
    let delta = draws_total.saturating_sub(prev);
    if delta >= GAMEPLAY_DRAWS_MIN {
        if streak.fetch_add(1, Ordering::AcqRel) + 1 >= GAMEPLAY_STREAK_MIN {
            started_at.get_or_init(|| now);
            return !in_gameplay.swap(true, Ordering::AcqRel);
        }
    } else {
        streak.store(0, Ordering::Release);
    }
    false
}

#[inline]
pub(crate) fn observe_gameplay_draws(draws_total: u64) {
    if !enabled() || IN_GAMEPLAY.load(Ordering::Acquire) {
        return;
    }
    let now = Instant::now();
    if step_gameplay_detector(
        draws_total,
        now,
        &LAST_DRAWS_TOTAL,
        &GAMEPLAY_STREAK,
        &IN_GAMEPLAY,
        &GAMEPLAY_START,
    ) {
        tracing::info!(
            streak = GAMEPLAY_STREAK_MIN,
            min_draws = GAMEPLAY_DRAWS_MIN,
            "benchmark gameplay phase started"
        );
    }
}

/// Whether the title has sustained 3D gameplay draws past menus/loading.
#[inline]
fn in_gameplay() -> bool {
    IN_GAMEPLAY.load(Ordering::Acquire)
}

/// Milliseconds elapsed since 3D gameplay began, or `None` while still in boot/menus.
#[inline]
pub fn gameplay_elapsed_ms() -> Option<u64> {
    if !in_gameplay() {
        return None;
    }
    GAMEPLAY_START
        .get()
        .map(|t| t.elapsed().as_millis() as u64)
}
