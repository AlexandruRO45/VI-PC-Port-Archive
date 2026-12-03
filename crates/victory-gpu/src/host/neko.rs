//! oneko's cat: the original public-domain sprites, and the walk that chases
//! the cursor with them.
//!
//! `assets/oneko/sprites.bin` is the 32 frames of
//! <https://github.com/glreno/oneko> (Unlicense), one byte a pixel: a
//! [`PALETTE`] index, or [`CLEAR`]. The distances, the frame rates and the
//! poses are the original's `neko.properties` and `NekoController`, so the cat
//! runs the window down at the same speed, sits to wash and scratch when the
//! cursor rests, and falls asleep.
//!
//! It is out in edit mode (`F4`) only, and it walks the whole window rather
//! than the panel: the point it chases is the cursor, and its frame is drawn
//! over the title at [`Pose::left`], [`Pose::top`].

use std::time::{Duration, Instant};

/// A frame is 32 x 32 pixels.
pub(super) const SPRITE: i32 = 32;
/// The frames, one byte a pixel: 32 x 32 a frame, frames 1 to 32 in order.
static FRAMES: &[u8] = include_bytes!("../../assets/oneko/sprites.bin");
/// The four colours the cat is drawn in, as BGRA.
pub(super) const PALETTE: [[u8; 4]; 4] = [
    [0, 0, 0, 255],
    [32, 0, 0, 255],
    [60, 0, 0, 255],
    [255, 255, 255, 255],
];
/// A pixel the cat is not on.
pub(super) const CLEAR: u8 = 0xff;

/// A step of each animation: the frame rates in `neko.properties`, and the
/// delays it gives sleeping, yawning and being woken.
const RUN: Duration = Duration::from_millis(1000 / 8);
const SIT: Duration = Duration::from_millis(1000 / 3);
const SHARPEN: Duration = Duration::from_millis(1000 / 3);
const SCRATCH: Duration = Duration::from_millis(1000 / 10);
const SLEEP: Duration = Duration::from_millis(1200);
const YAWN: Duration = Duration::from_millis(1500);
const SURPRISE: Duration = Duration::from_millis(1000);

/// Distances in `neko.properties`, in pixels at one times the sprite: how far
/// away the cursor wakes the cat, how close it has to get, and how far it
/// runs a step.
const TRIGGER: f32 = 64.0;
const CATCH: f32 = 2.0;
const RUN_DIST: f32 = 16.0;
/// Where the point it chases sits on the sprite: the mouse is under its chin.
const ORIGIN: (f32, f32) = (-16.0, -30.0);
/// The cursor is chased this far off, so the cat does not sit on it.
const OFFSET: (f32, f32) = (-2.0, -3.0);

/// Which edge of the window the cursor is past, for the poses that dig for it.
const NONE: u8 = 0;
const OVER: u8 = 1;
const UNDER: u8 = 2;
const LEFT: u8 = 3;
const RIGHT: u8 = 4;

/// A frame to draw: which one, where, and how many pixels a sprite pixel is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Pose {
    /// 1 to 32; 0 is the same frame as 25.
    pub(super) frame: u8,
    /// Its top-left corner, in window pixels.
    pub(super) left: i32,
    pub(super) top: i32,
    /// Its width and height in pixels.
    pub(super) size: i32,
}

/// The frame `frame` (1 to 32, 0 being 25), one byte a pixel.
pub(super) fn sprite(frame: u8) -> &'static [u8] {
    let n = if frame == 0 { 25 } else { frame.clamp(1, 32) };
    let at = (n as usize - 1) * (SPRITE as usize * SPRITE as usize);
    &FRAMES[at..at + (SPRITE as usize * SPRITE as usize)]
}

/// The cat's state between frames: where it is, what it is doing, and when it
/// does the next thing.
pub(super) struct Neko {
    /// The point it chases, in window pixels: [`ORIGIN`] puts the sprite
    /// around it.
    at: (f32, f32),
    /// Where the cursor is taking it, kept inside the window.
    goal: (f32, f32),
    scale: i32,
    placed: bool,
    /// 1 chasing the cursor, 2 sitting about.
    state: u8,
    frame: u8,
    /// Steps of the wash (and the digging) and of the scratch done so far.
    ilc1: u32,
    ilc2: u32,
    /// How long the frame just chosen is shown.
    hold: Duration,
    /// When the next step is due.
    next: Option<Instant>,
    /// The cursor has moved since the cat last chased it.
    moved: bool,
    /// Which edge the cursor is past.
    edge: u8,
}

impl Neko {
    const fn new() -> Neko {
        Neko {
            at: (0.0, 0.0),
            goal: (0.0, 0.0),
            scale: 1,
            placed: false,
            state: 2,
            frame: 31,
            ilc1: 0,
            ilc2: 0,
            hold: SIT,
            next: None,
            moved: false,
            edge: NONE,
        }
    }

    /// A fresh edit mode has the cat start over, in the middle of the window.
    fn wake(&mut self) {
        *self = Neko::new();
    }

    /// Moves the cat for this frame, and says what to draw: `pointer` is the
    /// cursor in window pixels and `window` the surface it walks on (`scale`
    /// pixels a sprite pixel). It steps at oneko's own frame rates, so most
    /// frames change nothing.
    fn tick(
        &mut self,
        now: Instant,
        pointer: Option<(i32, i32)>,
        window: (u32, u32),
        scale: i32,
    ) -> Pose {
        self.scale = scale.max(1);
        if !self.placed {
            self.placed = true;
            self.at = self.centre(window);
            self.goal = self.at;
            self.next = Some(now);
        }
        let (min, max) = self.bounds(window);
        if let Some((px, py)) = pointer {
            let s = self.scale as f32;
            let (mx, my) = (px as f32 + OFFSET.0 * s, py as f32 + OFFSET.1 * s);
            // Which side of the window the cursor is past, if it is: the cat
            // digs for it there, and waits for it just inside.
            self.edge = NONE;
            if mx < min.0 || mx > max.0 || my < min.1 || my > max.1 {
                if my < min.1 {
                    self.edge = OVER;
                }
                if my > max.1 {
                    self.edge = UNDER;
                }
                if mx < min.0 {
                    self.edge = LEFT;
                }
                if mx > max.0 {
                    self.edge = RIGHT;
                }
            }
            self.goal = (mx.clamp(min.0, max.0), my.clamp(min.1, max.1));
            if self.distance() > TRIGGER * s {
                self.moved = true;
            }
        }
        if self.next.is_none_or(|due| now >= due) {
            self.step();
            self.next = Some(now + self.hold);
        }
        self.pose(window)
    }

    /// One step of the animation: the chase moves the cat, and the rest of the
    /// time it washes, scratches, yawns and sleeps.
    fn step(&mut self) {
        let s = self.scale as f32;
        let (dx, dy) = (self.goal.0 - self.at.0, self.at.1 - self.goal.1);
        let dist = (dx * dx + dy * dy).sqrt();
        let theta = dy.atan2(dx);
        if self.state == 1 {
            self.hold = RUN;
            let run = (RUN_DIST * s).min(dist);
            self.at.0 += theta.cos() * run;
            self.at.1 -= theta.sin() * run;
            if dist - run < CATCH * s {
                self.state = 2;
            }
            self.frame = chase(self.frame, theta);
            self.moved = false;
            return;
        }
        self.idle();
        if self.moved {
            // Woken: a startled frame, then after it, the chase.
            self.hold = SURPRISE;
            self.frame = 32;
            self.ilc1 = 0;
            self.ilc2 = 0;
            self.state = 1;
        }
    }

    /// The frames drawn while the cursor rests: sit, lick, scratch, yawn, and
    /// curl up, with the digging frames when the cursor is past an edge.
    fn idle(&mut self) {
        match self.frame {
            0 => {
                let (frame, hold) = match self.edge {
                    OVER => (17, SHARPEN),
                    UNDER => (21, SHARPEN),
                    LEFT => (23, SHARPEN),
                    RIGHT => (19, SHARPEN),
                    _ => (31, SIT),
                };
                self.frame = frame;
                self.hold = hold;
            }
            17 | 19 | 21 | 23 => {
                self.frame += 1;
                self.hold = SHARPEN;
                self.ilc1 += 1;
                if self.ilc1 == 6 {
                    self.frame = 27;
                    self.ilc1 = 0;
                }
            }
            18 | 20 | 22 | 24 => {
                self.frame -= 1;
                self.hold = SHARPEN;
            }
            31 => {
                self.frame = 25;
                self.hold = SIT;
                self.ilc1 += 1;
                if self.ilc1 == 6 {
                    self.frame = 27;
                    self.hold = SCRATCH;
                    self.ilc1 = 0;
                }
            }
            25 => {
                self.frame = 31;
                self.hold = SIT;
            }
            27 => {
                self.frame = 28;
                self.hold = SCRATCH;
            }
            28 => {
                self.frame = 27;
                self.hold = SCRATCH;
                self.ilc2 += 1;
                if self.ilc2 == 4 {
                    self.frame = 26;
                    self.hold = YAWN;
                    self.ilc2 = 0;
                }
            }
            26 => {
                self.frame = 29;
                self.hold = SLEEP;
            }
            29 => {
                self.frame = 30;
                self.hold = SLEEP;
            }
            30 => {
                self.frame = 29;
                self.hold = SLEEP;
            }
            _ => self.frame = 0,
        }
    }

    /// How far the cat still is from what it chases, in window pixels.
    fn distance(&self) -> f32 {
        let (dx, dy) = (self.goal.0 - self.at.0, self.at.1 - self.goal.1);
        (dx * dx + dy * dy).sqrt()
    }

    /// Where the point it chases may be: the whole sprite stays in the window.
    fn bounds(&self, window: (u32, u32)) -> ((f32, f32), (f32, f32)) {
        let s = self.scale as f32;
        let (w, h) = (window.0 as f32, window.1 as f32);
        let min = (-ORIGIN.0 * s, -ORIGIN.1 * s);
        let max = (
            (w - (SPRITE as f32 + ORIGIN.0) * s).max(min.0),
            (h - (SPRITE as f32 + ORIGIN.1) * s).max(min.1),
        );
        (min, max)
    }

    fn centre(&self, window: (u32, u32)) -> (f32, f32) {
        let (min, max) = self.bounds(window);
        ((min.0 + max.0) / 2.0, (min.1 + max.1) / 2.0)
    }

    fn pose(&self, window: (u32, u32)) -> Pose {
        let s = self.scale;
        let size = SPRITE * s;
        let left = (self.at.0 + ORIGIN.0 * s as f32).round() as i32;
        let top = (self.at.1 + ORIGIN.1 * s as f32).round() as i32;
        Pose {
            frame: self.frame,
            left: left.clamp(0, (window.0 as i32 - size).max(0)),
            top: top.clamp(0, (window.1 as i32 - size).max(0)),
            size,
        }
    }
}

/// The walking frame to show for an angle: two frames for each of the eight
/// directions, alternating as the cat runs.
fn chase(frame: u8, theta: f32) -> u8 {
    use std::f32::consts::PI;
    let pair = if (-PI / 8.0..=PI / 8.0).contains(&theta) {
        (5, 6)
    } else if theta > PI / 8.0 && theta < 3.0 * PI / 8.0 {
        (3, 4)
    } else if (3.0 * PI / 8.0..=5.0 * PI / 8.0).contains(&theta) {
        (1, 2)
    } else if theta > 5.0 * PI / 8.0 && theta < 7.0 * PI / 8.0 {
        (15, 16)
    } else if theta >= 7.0 * PI / 8.0 || theta <= -7.0 * PI / 8.0 {
        (13, 14)
    } else if theta > -7.0 * PI / 8.0 && theta < -5.0 * PI / 8.0 {
        (11, 12)
    } else if (-5.0 * PI / 8.0..=-3.0 * PI / 8.0).contains(&theta) {
        (9, 10)
    } else {
        (7, 8)
    };
    if frame == pair.0 { pair.1 } else { pair.0 }
}

/// The cat's state between frames; it is only out in edit mode.
static NEKO: std::sync::Mutex<Neko> = std::sync::Mutex::new(Neko::new());

/// Starts the cat over: edit mode was just turned on.
pub(super) fn wake() {
    NEKO.lock().unwrap_or_else(|e| e.into_inner()).wake();
}

/// Steps the cat for this frame and says what to draw.
pub(super) fn tick(
    now: Instant,
    pointer: Option<(i32, i32)>,
    window: (u32, u32),
    scale: i32,
) -> Pose {
    NEKO.lock()
        .unwrap_or_else(|e| e.into_inner())
        .tick(now, pointer, window, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pixels of each frame that are the cat, as the source GIFs have
    /// them: a frame that decodes short or shifted would not match.
    const INK: [u16; 32] = [
        408, 490, 486, 466, 457, 433, 472, 436, 402, 452, 472, 436, 462, 431, 486, 466, 451, 455,
        428, 445, 406, 404, 428, 446, 361, 361, 448, 420, 346, 351, 392, 393,
    ];

    /// Every frame is a whole 32 x 32 sprite, in the cat's four colours, with
    /// the cat on it.
    #[test]
    fn sprites_are_the_cat() {
        assert_eq!(FRAMES.len(), 32 * SPRITE as usize * SPRITE as usize);
        for (k, ink) in INK.iter().enumerate() {
            let frame = sprite(k as u8 + 1);
            assert_eq!(frame.len(), 1024);
            let lit = frame.iter().filter(|p| **p != CLEAR).count();
            assert_eq!(lit, *ink as usize, "frame {}", k + 1);
            assert!(frame.iter().all(|p| *p as usize <= 3 || *p == CLEAR));
        }
        // Frame 0 is the same image as frame 25.
        assert_eq!(sprite(0), sprite(25));
    }

    /// A step of time at 50 ms, as the cat's own timer.
    fn run(
        cat: &mut Neko,
        now: &mut Instant,
        pointer: Option<(i32, i32)>,
        window: (u32, u32),
        scale: i32,
        span: Duration,
    ) {
        let end = *now + span;
        while *now < end {
            *now += Duration::from_millis(50);
            cat.tick(*now, pointer, window, scale);
        }
    }

    /// The cat chases the cursor across the window, sits when it has caught it,
    /// falls asleep, and wakes when the cursor moves again.
    #[test]
    fn neko_chases_and_sleeps() {
        let window = (2000, 1200);
        let (scale, at) = (2, Some((1900, 600)));
        let mut cat = Neko::new();
        let mut now = Instant::now();
        run(
            &mut cat,
            &mut now,
            at,
            window,
            scale,
            Duration::from_secs(3),
        );
        assert!(cat.at.0 > 1300.0, "it did not chase: {}", cat.at.0);
        assert!((1..=16).contains(&cat.frame), "not a walk: {}", cat.frame);
        run(
            &mut cat,
            &mut now,
            at,
            window,
            scale,
            Duration::from_secs(12),
        );
        assert_eq!(cat.state, 2, "still chasing");
        assert!(matches!(cat.frame, 29 | 30), "not asleep: {}", cat.frame);
        // Back comes the cursor: surprised, then after it again.
        now += Duration::from_millis(1300);
        let pose = cat.tick(now, Some((100, 600)), window, scale);
        assert_eq!(pose.frame, 32, "not surprised");
        assert_eq!(cat.state, 1);
        now += Duration::from_millis(1300);
        cat.tick(now, Some((100, 600)), window, scale);
        assert!(cat.at.0 < 1900.0, "it did not turn around");
    }

    /// It walks on the whole window and never off it, however far past the
    /// edge the cursor is.
    #[test]
    fn neko_stays_in_the_window() {
        let window = (1280, 720);
        let mut cat = Neko::new();
        let mut now = Instant::now();
        for pointer in [(5000, 5000), (-900, 400), (400, -900), (1270, 719)] {
            run(
                &mut cat,
                &mut now,
                Some(pointer),
                window,
                2,
                Duration::from_secs(4),
            );
            let pose = cat.pose(window);
            assert!(pose.left >= 0 && pose.top >= 0, "{pointer:?} {pose:?}");
            assert!(
                pose.left + pose.size <= window.0 as i32 && pose.top + pose.size <= window.1 as i32,
                "{pointer:?} {pose:?}"
            );
        }
    }
}
