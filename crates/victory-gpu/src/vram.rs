//! The card's memory as both of its users see it. Host copies of textures
//! are let go by the process's whole use of the card
//! ([`crate::host::vram_keep`]), and title memory on the card counts in
//! that use: given 3.5 GB more of it (`VICTORY_UM_VRAM_MB`, issue #119),
//! the title ran 10 % faster and copies idle for a second went, so textures
//! came back blurred or not at all. The texture side says here what it
//! compares; the title's paging reads it; both are counted for the `vram`
//! line.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// What the texture side compares with [`crate::host::keep_line`], in
/// bytes: the budget, the process's use of the card, what of it is coming
/// back (texture blocks being emptied) and what is kept for render targets
/// ([`crate::resource::targets_room_kept`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Side {
    pub(crate) budget: u64,
    pub(crate) used: u64,
    pub(crate) coming_back: u64,
    pub(crate) kept: u64,
}

impl Side {
    /// As [`crate::host::vram_plan`] compares it: what is in use and stays,
    /// with what is kept for render targets.
    pub(crate) fn value(&self) -> u64 {
        self.used.saturating_sub(self.coming_back) + self.kept
    }
}

/// Which band of [`crate::host::vram_keep`] `value` falls in: 0 keeps idle
/// copies for ten minutes; 1, 2 and 3 let them go after 4, 2 and 1.2 s.
/// Without a budget, 0.
pub(crate) fn band(budget: u64, value: u64) -> u8 {
    if budget == 0 {
        return 0;
    }
    match crate::host::vram_keep(budget, value).0 {
        600_000 => 0,
        4_000 => 1,
        2_000 => 2,
        _ => 3,
    }
}

/// [`Side`] at the texture side's last look (before every submission, in
/// `resource::let_go_idle`) and when, by [`crate::host::now_ms`] (at least
/// 1). Its fields are stored one by one: a reader may get two looks mixed,
/// a few MB apart.
static SIDE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A look older than this is none: the texture side does not look while
/// nothing is submitted (menus, loading).
const FRESH_MS: u64 = 2_000;

pub(crate) fn seen(side: Side) {
    SIDE[0].store(side.budget, Relaxed);
    SIDE[1].store(side.used, Relaxed);
    SIDE[2].store(side.coming_back, Relaxed);
    SIDE[3].store(side.kept, Relaxed);
    SIDE[4].store(crate::host::now_ms().max(1), Relaxed);
}

/// The texture side's last look, if it is recent.
pub(crate) fn side() -> Option<Side> {
    fresh(SIDE[4].load(Relaxed), crate::host::now_ms()).then(|| Side {
        budget: SIDE[0].load(Relaxed),
        used: SIDE[1].load(Relaxed),
        coming_back: SIDE[2].load(Relaxed),
        kept: SIDE[3].load(Relaxed),
    })
}

fn fresh(at_ms: u64, now_ms: u64) -> bool {
    at_ms != 0 && now_ms.saturating_sub(at_ms) <= FRESH_MS
}

/// A host copy made again this soon after it was let go was let go for
/// nothing: the camera turned back, or the texture never left the scene.
pub(crate) const REMADE_WITHIN_MS: u64 = 5_000;

/// Whether a copy made at `now_ms` comes [`REMADE_WITHIN_MS`] or less after
/// it was let go at `let_go_ms` (0: never let go).
pub(crate) fn remade_soon(let_go_ms: u64, now_ms: u64) -> bool {
    let_go_ms != 0 && now_ms.saturating_sub(let_go_ms) <= REMADE_WITHIN_MS
}

/// Host copies made again [`REMADE_WITHIN_MS`] or less after they were let
/// go, and their bytes, since the start.
pub(crate) static REMADE_SOON: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Descriptor slots written with a view of a texture whose host copy was
/// let go: null until the copy is made again.
pub(crate) static SLOTS_AFTER_LET_GO: AtomicU64 = AtomicU64::new(0);

/// Textures whose host copy was let go at least once.
pub(crate) static TEXTURES_LET_GO: AtomicU64 = AtomicU64::new(0);

/// The card's room for title memory at the last paging pass.
pub(crate) static ROOM_NOW: AtomicU64 = AtomicU64::new(0);

/// Whether the last paging pass found the card pressed (too little free, or
/// title memory past its room).
pub(crate) static PRESSED: AtomicBool = AtomicBool::new(false);

/// Bytes of title memory on the card above its room, on their way down:
/// not counted by the texture side while they leave.
pub(crate) static LEAVING: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;

    const M: u64 = 1 << 20;
    const G: u64 = 1 << 30;

    #[test]
    fn side_value_is_what_vram_plan_compares() {
        let side = Side {
            budget: 11_452 * M,
            used: 8_000 * M,
            coming_back: 300 * M,
            kept: 500 * M,
        };
        assert_eq!(side.value(), 8_200 * M);
        assert_eq!(
            Side {
                coming_back: 9_000 * M,
                ..side
            }
            .value(),
            500 * M
        );
    }

    #[test]
    fn bands_follow_vram_keep() {
        assert_eq!(band(100 * G, 79 * G), 0);
        assert_eq!(band(100 * G, 82 * G), 1);
        assert_eq!(band(100 * G, 88 * G), 2);
        assert_eq!(band(100 * G, 95 * G), 3);
        assert_eq!(band(0, 7), 0);
    }

    #[test]
    fn an_old_look_is_no_look() {
        assert!(!fresh(0, 5));
        assert!(fresh(1_000, 3_000));
        assert!(!fresh(1_000, 3_001));
    }

    #[test]
    fn remade_soon_is_within_five_seconds() {
        assert!(!remade_soon(0, 10_000));
        assert!(remade_soon(1_000, 6_000));
        assert!(!remade_soon(1_000, 6_001));
    }
}
