//! The performance panel's edit mode (`F4`): while it is on, the title's mouse
//! look leaves the cursor to the panel — moved freely, shown, its buttons not
//! fed to the title — so a drag can reach it. The panel lives in
//! `victory-gpu` and the mouse capture in `victory-hle`, so the flag is here.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

static EDITING: AtomicBool = AtomicBool::new(false);
static CURSOR: AtomicU8 = AtomicU8::new(0);

/// Whether the panel is being edited.
pub fn editing() -> bool {
    EDITING.load(Ordering::Relaxed)
}

/// Turns the panel's edit mode on or off.
pub fn set_editing(on: bool) {
    EDITING.store(on, Ordering::Relaxed);
}

/// The cursor shape the panel wants: 0 the arrow, 1 move, 2 the top-left and
/// bottom-right diagonal's resize, 3 the other diagonal's. The title's window
/// sets it, on the thread that owns the cursor.
pub fn cursor_shape() -> u8 {
    CURSOR.load(Ordering::Relaxed)
}

/// Names the shape the panel wants while it is edited.
pub fn set_cursor_shape(shape: u8) {
    CURSOR.store(shape, Ordering::Relaxed);
}
