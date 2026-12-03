//! A shared CPU time limit for foreground texture passes, adapted from Mandy #3291.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Default)]
struct Budget {
    frame: u64,
    spent: Duration,
}

impl Budget {
    fn reserve(&mut self, frame: u64, cap: Duration) -> Option<Duration> {
        if frame < self.frame {
            return None;
        }
        if frame != self.frame {
            self.frame = frame;
            self.spent = Duration::ZERO;
        }
        let grant = cap.saturating_sub(self.spent);
        if grant.is_zero() {
            return None;
        }
        self.spent += grant;
        Some(grant)
    }

    fn settle(&mut self, frame: u64, grant: Duration, used: Duration) {
        if frame == self.frame {
            self.spent = self.spent.saturating_sub(grant).saturating_add(used);
        }
    }
}

static BUDGET: Mutex<Budget> = Mutex::new(Budget { frame: 0, spent: Duration::ZERO });

pub(super) struct Grant {
    frame: u64,
    began: Instant,
    allowed: Duration,
}

impl Grant {
    pub(super) fn expired(&self) -> bool {
        self.began.elapsed() >= self.allowed
    }
}

impl Drop for Grant {
    fn drop(&mut self) {
        let used = self.began.elapsed();
        BUDGET.lock().unwrap_or_else(|e| e.into_inner()).settle(self.frame, self.allowed, used);
    }
}

pub(super) fn reserve(frame: u64, due: u64) -> Result<Option<Grant>, ()> {
    static MS: OnceLock<u64> = OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_FRAME_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(1_000)
    });
    if ms == 0 {
        return Ok(None);
    }
    static CATCHUP: OnceLock<bool> = OnceLock::new();
    let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
    let cap = Duration::from_millis(if catchup && due >= 1024 { ms * 3 } else { ms });
    let started = Instant::now();
    if let Some(allowed) = BUDGET.lock().unwrap_or_else(|e| e.into_inner()).reserve(frame, cap) {
        return Ok(Some(Grant { frame, began: started, allowed }));
    }

    static DEFERRED: AtomicU64 = AtomicU64::new(0);
    let count = DEFERRED.fetch_add(1, Ordering::Relaxed) + 1;
    if count.is_power_of_two() {
        tracing::info!(count, "texture passes deferred by VICTORY_TEXTURE_FRAME_MS");
    }
    Err(())
}

#[cfg(test)]
#[test]
fn foreground_texture_budget_is_shared_and_old_frames_cannot_change_it() {
    let ms = Duration::from_millis;
    let mut budget = Budget::default();
    let first = budget.reserve(7, ms(8)).unwrap();
    assert_eq!(budget.reserve(7, ms(8)), None);
    budget.settle(7, first, ms(3));
    let second = budget.reserve(7, ms(8)).unwrap();
    assert_eq!(second, ms(5));
    assert_eq!(budget.reserve(8, ms(8)), Some(ms(8)));
    budget.settle(7, second, ms(1));
    assert_eq!(budget.reserve(7, ms(8)), None);
    assert_eq!(budget.reserve(8, ms(8)), None);
}
