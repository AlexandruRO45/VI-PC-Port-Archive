//! How a refresh organises its copies (`VICTORY_COPY_POLICY`).
//!
//! A refresh copies the runs [`crate::watch::Tracked::take_split`] found
//! changed from title memory into a host copy. `fixed` copies each run with
//! one kernel copy on the calling thread ([`super::refresh_run`]), as before.
//! `adaptive` (the default) copies as `fixed`
//! does ([`Kind::Fixed`]) unless another organisation is clearly cheaper,
//! by what it measured for refreshes of the same size class or, before
//! that, by a cost model whose parameters it measures while it runs:
//!
//! - [`Kind::Fixed`]: as `fixed`, run by run;
//! - [`Kind::Run`]: one kernel copy per run, on this thread;
//! - [`Kind::Merged`]: runs whose gap costs less to read than a kernel call
//!   are read with one kernel copy into a scratch buffer, and only the runs'
//!   bytes go on into the copy;
//! - [`Kind::Whole`]: every 2 MiB piece of the span holding runs is read on
//!   the pool (into a scratch buffer where it holds more than one run), the
//!   runs' bytes going on into the copy;
//! - [`Kind::Parallel`]: the runs, cut into 2 MiB pieces, on the pool.
//!
//! Every organisation writes exactly the runs' bytes of the copy, each read
//! from title memory after the take. Bytes between runs are never written:
//! a copy may hold what shaders wrote and the frame withheld from title
//! memory ([`crate::memory::drop_withheld`]), so reading the title over
//! them would undo it. The caller brings saved and snapshot bytes up to
//! date per run after all the copies, as the fixed path does inside a
//! parallel run. Taking (guarding before copying), the fallback for
//! unmapped pages ([`crate::host::copy_mapped`]) and everything after the
//! copies are the same for both policies.
//!
//! A refresh of a single run never comes here: the shadow copies it as
//! `fixed` by the same code (on hardware no organisation gained reliably
//! there, and the policy's bookkeeping cost a few µs), and so are refreshes
//! of under [`FEW_PAGES`] pages ([`fixed_only`]).
//!
//! Leaving the fixed copy needs evidence. Per size class (log2 of the
//! bytes, log2 of the runs) the policy keeps what each organisation took
//! per page there, measuring `fixed` first and again every [`RECHECK`]
//! refreshes; another organisation is chosen only when it took at least
//! [`GAIN`] less there or, not measured there recently, when the model
//! predicts at least [`TRY_GAIN`] less than `fixed` and every organisation
//! measured there took. One that turns out not clearly cheaper than
//! `fixed`, or slower than another measured there, is not chosen again
//! until its measurement is [`STALE`] refreshes old, a time doubled each
//! time in a row this happens. A wrong model therefore costs one slower
//! refresh per organisation and class, then ever rarer ones, never a run of
//! them.
//!
//! The model, in microseconds: a kernel copy of `p` pages costs
//! `call + p * read` on one thread; moving `p` pages out of a scratch
//! buffer costs `p * mv`; work `w` spread over `k` pool threads costs
//! `join + w / min(k, speedup)`. `call` and `read` come from a least squares
//! fit (of relative errors) of serial copies, `join` and `speedup` from one
//! of pooled copies,
//! `mv` and the guard cost from running averages, all with exponential
//! forgetting, a pull toward the defaults, each sample clamped to a
//! quarter to four times its prediction, and every parameter bounded.
//! Guarding again costs the same pages for every organisation: it is
//! measured for reports, not choices.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::watch::PAGE;

/// Pieces the pool copies, and the most a scratch buffer reads at once.
pub(super) const PIECE: usize = 2 << 20;

/// Below this many pages per pool thread, spreading is not considered.
const MIN_GROUP_PAGES: f64 = 4.0;

/// Which policy organises refresh copies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Policy {
    /// As before: a kernel copy per run, big runs in pieces on the pool.
    Fixed,
    /// The cheapest organisation under the measured cost model.
    Adaptive,
}

/// `VICTORY_COPY_POLICY`: `adaptive` (or unset) or `fixed`, read once. An
/// unknown value warns and copies as `fixed`, the policy that was there
/// before.
pub(crate) fn policy() -> Policy {
    static POLICY: OnceLock<Policy> = OnceLock::new();
    *POLICY.get_or_init(|| parse(std::env::var("VICTORY_COPY_POLICY").ok().as_deref()))
}

fn parse(value: Option<&str>) -> Policy {
    match value.map(str::trim) {
        None | Some("") => Policy::Adaptive,
        Some(v) if v.eq_ignore_ascii_case("fixed") => Policy::Fixed,
        Some(v) if v.eq_ignore_ascii_case("adaptive") => Policy::Adaptive,
        Some(v) => {
            tracing::warn!(value = v, "VICTORY_COPY_POLICY is fixed or adaptive; copying as fixed");
            Policy::Fixed
        }
    }
}

/// An organisation of a refresh's copies.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum Kind {
    #[default]
    Run = 0,
    Merged = 1,
    Whole = 2,
    Parallel = 3,
    /// As the fixed policy: each run by [`super::refresh_run`].
    Fixed = 4,
}

#[cfg(test)]
const KINDS: [Kind; 5] = [Kind::Run, Kind::Merged, Kind::Whole, Kind::Parallel, Kind::Fixed];
/// The organisations the policy may leave the fixed copy for.
const OTHERS: [Kind; 4] = [Kind::Run, Kind::Merged, Kind::Whole, Kind::Parallel];

/// Whether the fixed copy spreads a run of `len` bytes over the pool
/// ([`super::refresh_run`]): it never does here, so every refresh's fixed
/// copy is one kernel copy per run, and spreading is the policy's to choose.
fn spreads(len: usize) -> bool {
    let _ = len;
    false
}

/// The cost model's parameters, microseconds (pages are 64 KiB).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Params {
    /// The fixed cost of one kernel copy.
    pub(crate) call: f64,
    /// One thread's kernel copy of a page.
    pub(crate) read: f64,
    /// One thread's copy of a page out of a scratch buffer.
    pub(crate) mv: f64,
    /// Handing work to the pool and joining it.
    pub(crate) join: f64,
    /// The pool's speedup over one thread, at most its width.
    pub(crate) speedup: f64,
    /// Guarding a page again at a take.
    pub(crate) guard: f64,
}

/// Defaults from the CPU micro measurements of round 2 (one thread ~13 GB/s
/// in the kernel, ~2.4x on eight threads), with the pool's cost set so that
/// spreading starts near 4 MiB until measured.
pub(crate) const DEFAULTS: Params = Params {
    call: 1.5,
    read: 5.0,
    mv: 2.5,
    join: 150.0,
    speedup: 2.0,
    guard: 1.0,
};
const LOW: Params = Params {
    call: 0.1,
    read: 0.65,
    mv: 0.3,
    // A pool handoff and join is never free: a floor against spreading
    // copies of a few pages on a fit that found it so.
    join: 5.0,
    speedup: 1.0,
    guard: 0.01,
};
const HIGH: Params = Params {
    call: 100.0,
    read: 130.0,
    mv: 65.0,
    join: 2000.0,
    speedup: 16.0,
    guard: 100.0,
};

impl Params {
    fn bounded(self, width: usize) -> Self {
        let b = |v: f64, lo: f64, hi: f64, default: f64| if v.is_finite() { v.clamp(lo, hi) } else { default };
        Params {
            call: b(self.call, LOW.call, HIGH.call, DEFAULTS.call),
            read: b(self.read, LOW.read, HIGH.read, DEFAULTS.read),
            mv: b(self.mv, LOW.mv, HIGH.mv, DEFAULTS.mv),
            join: b(self.join, LOW.join, HIGH.join, DEFAULTS.join),
            speedup: b(self.speedup, LOW.speedup, HIGH.speedup.min(width.max(1) as f64), DEFAULTS.speedup.min(width.max(1) as f64)),
            guard: b(self.guard, LOW.guard, HIGH.guard, DEFAULTS.guard),
        }
    }

    #[cfg(test)]
    fn within_bounds(&self, width: usize) -> bool {
        *self == self.bounded(width)
    }

    /// Effective threads for `k` pieces of pooled work.
    fn threads(&self, k: usize) -> f64 {
        (k as f64).min(self.speedup).max(1.0)
    }
}

/// `y ~ a x0 + b x1`, least squares of relative errors (each sample weighted
/// by its prediction's inverse square, so small copies, where the choices
/// are made, count as much as big ones) over exponentially forgotten
/// samples.
#[derive(Clone, Copy, Default, Debug)]
struct Fit {
    s00: f64,
    s01: f64,
    s11: f64,
    s0y: f64,
    s1y: f64,
}

/// Each sample's weight decays by this per later sample (~64 samples).
const KEEP: f64 = 1.0 - 1.0 / 64.0;
/// Samples beyond these (calls or pages, microseconds of work) are not of
/// this machine's copies.
const MOST: f64 = 1e9;

impl Fit {
    fn add(&mut self, x0: f64, x1: f64, y: f64, predicted: f64) {
        for s in [&mut self.s00, &mut self.s01, &mut self.s11, &mut self.s0y, &mut self.s1y] {
            *s *= KEEP;
        }
        let w = 1.0 / (predicted * predicted);
        self.s00 += w * x0 * x0;
        self.s01 += w * x0 * x1;
        self.s11 += w * x1 * x1;
        self.s0y += w * x0 * y;
        self.s1y += w * x1 * y;
        if ![self.s00, self.s01, self.s11, self.s0y, self.s1y].iter().all(|s| s.is_finite()) {
            *self = Fit::default();
        }
    }

    /// Adds a sample of weight `weight` without forgetting the others.
    fn add_weighted(&mut self, x0: f64, x1: f64, y: f64, weight: f64) {
        self.s00 += weight * x0 * x0;
        self.s01 += weight * x0 * x1;
        self.s11 += weight * x1 * x1;
        self.s0y += weight * x0 * y;
        self.s1y += weight * x1 * y;
    }

    /// The fit, pulled toward `prior` by a ridge of a thousandth of each
    /// feature's own weight: collinear samples (all runs one page) still
    /// solve, keeping the prior's split.
    fn solve(&self, prior: (f64, f64)) -> (f64, f64) {
        const RIDGE: f64 = 1e-3;
        let (r0, r1) = (RIDGE * self.s00 + 1e-300, RIDGE * self.s11 + 1e-300);
        let (a00, a01, a11) = (self.s00 + r0, self.s01, self.s11 + r1);
        let (b0, b1) = (self.s0y + r0 * prior.0, self.s1y + r1 * prior.1);
        let det = a00 * a11 - a01 * a01;
        if !(det.is_finite() && det > 0.0) {
            return prior;
        }
        ((b0 * a11 - b1 * a01) / det, (a00 * b1 - a01 * b0) / det)
    }
}

/// A sample `y` against its prediction: at most four times off, so one
/// preempted copy moves the model a bounded step. None if unusable.
fn clamped(y: f64, predicted: f64) -> Option<f64> {
    (y.is_finite() && predicted.is_finite() && predicted > 0.0).then(|| y.clamp(predicted / 4.0, predicted * 4.0))
}

/// A running average's step toward `sample` (clamped as above).
fn average(value: f64, sample: f64) -> f64 {
    match clamped(sample, value) {
        Some(s) => value + (s - value) / 32.0,
        None => value,
    }
}

/// The model and its choices.
pub(super) struct Model {
    p: Params,
    width: usize,
    serial: Fit,
    pool: Fit,
    /// What each kind took per size class ([`bucket`]).
    classes: Vec<Class>,
}

/// What a kind took per page in one size class, smoothed.
#[derive(Clone, Copy, Default, Debug)]
struct Seen {
    /// Microseconds per page.
    per_page: f64,
    /// Samples taken (saturating).
    count: u32,
    /// The class's refresh count at the last sample.
    at: u32,
    /// Samples in a row not clearly cheaper than the fixed copy, or slower
    /// than another kind measured in the class: each doubles how long the
    /// measurement counts (up to 64 times).
    strikes: u32,
}

impl Seen {
    /// Whether the measurement still counts at the class's refresh `now`.
    fn fresh(&self, now: u32) -> bool {
        self.count > 0 && now.wrapping_sub(self.at) <= STALE << self.strikes.min(6)
    }
}

/// One size class: its refreshes, the kind last chosen and what each kind
/// took there.
#[derive(Clone, Copy, Default, Debug)]
struct Class {
    refreshes: u32,
    last: Option<Kind>,
    seen: [Seen; 5],
}

/// Size classes: log2 of the bytes (64) by log2 of the runs (16).
const CLASSES: usize = 64 * 16;
/// The fixed copy is measured this many times in a class before another
/// kind may be chosen there.
const FIXED_FIRST: u32 = 2;
/// The fixed copy is measured again when its measurement is this many of
/// the class's refreshes old.
const RECHECK: u32 = 32;
/// A measurement this many of the class's refreshes old no longer counts:
/// the kind is judged by the model again (and so, if the model still
/// favours it, tried again). Doubled for each time in a row the kind was
/// not clearly cheaper than the fixed copy or slower than another kind.
const STALE: u32 = 64;
/// Another kind measured in the class replaces the fixed copy only when it
/// took at least this much less.
const GAIN: f64 = 0.15;
/// A kind not measured in the class is tried only when the model predicts
/// at least this much less than the fixed copy, and any other kind, took.
const TRY_GAIN: f64 = 0.30;
/// Between the other kinds, the one chosen last stays unless another is
/// this much cheaper.
const MARGIN: f64 = 0.15;
/// The weight of each of the two default pseudo-samples in the pool fit
/// (a real sample weighs one).
const POOL_PRIOR: f64 = 0.1;

/// The shape of a refresh's runs, as each organisation would copy them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Shape {
    runs: usize,
    pages: f64,
    /// Pool items for [`Kind::Parallel`] (runs cut into pieces).
    items: usize,
    /// [`Kind::Merged`]: kernel copies, pages read, pages moved.
    merged: (usize, f64, f64),
    /// [`Kind::Whole`]: pieces, pages read, pages moved.
    whole: (usize, f64, f64),
    /// Runs the fixed copy spreads over the pool, and its kernel copies.
    spread: usize,
    fixed_calls: usize,
}

fn pages_of(bytes: usize) -> f64 {
    bytes as f64 / PAGE as f64
}

/// Runs merged into spans: whether run `(a, b)` joins the span from
/// `span_start` to `end` holding `count` runs (the first `first` bytes
/// long): reading the gap and moving the runs out of a scratch buffer cost
/// less than a kernel call, and the span stays within a piece.
fn bridges(p: &Params, span_start: usize, end: usize, count: usize, first: usize, (a, b): (usize, usize)) -> bool {
    if b - span_start > PIECE {
        return false;
    }
    let moved = (b - a) + if count == 1 { first } else { 0 };
    pages_of(a - end) * p.read + pages_of(moved) * p.mv < p.call
}

/// Calls `span(start, end, first_run, last_run)` for each span of merged
/// runs in order.
fn merged_spans(p: &Params, runs: &[(usize, usize)], mut span: impl FnMut(usize, usize, usize, usize)) {
    let Some(&(a0, b0)) = runs.first() else { return };
    let (mut start, mut end, mut first, mut from) = (a0, b0, b0 - a0, 0);
    for (i, &(a, b)) in runs.iter().enumerate().skip(1) {
        if bridges(p, start, end, i - from, first, (a, b)) {
            end = b;
        } else {
            span(start, end, from, i);
            (start, end, first, from) = (a, b, b - a, i);
        }
    }
    span(start, end, from, runs.len());
}

/// A piece of [`Kind::Whole`]: title bytes `[lo, hi)` holding runs
/// `first..last` (cut to it).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Piece {
    lo: usize,
    hi: usize,
    first: usize,
    last: usize,
}

/// Calls `piece` for each piece of the span holding runs, in order, and
/// `inner(run, from, to)` for the pieces `from..to` (piece numbers) a run
/// covers whole between its first and its last: O(runs).
fn whole_pieces(runs: &[(usize, usize)], mut piece: impl FnMut(Piece), mut inner: impl FnMut(usize, usize, usize)) {
    let mut open: Option<Piece> = None;
    for (i, &(a, b)) in runs.iter().enumerate() {
        let (pa, pb) = (a / PIECE, (b - 1) / PIECE);
        match &mut open {
            Some(o) if o.lo / PIECE == pa => {
                o.hi = b.min((pa + 1) * PIECE);
                o.last = i + 1;
            }
            _ => {
                if let Some(o) = open.take() {
                    piece(o);
                }
                open = Some(Piece { lo: a, hi: b.min((pa + 1) * PIECE), first: i, last: i + 1 });
            }
        }
        if pb > pa {
            if let Some(o) = open.take() {
                piece(o);
            }
            if pb > pa + 1 {
                inner(i, pa + 1, pb);
            }
            open = Some(Piece { lo: pb * PIECE, hi: b, first: i, last: i + 1 });
        }
    }
    if let Some(o) = open {
        piece(o);
    }
}

/// Bytes of `runs` inside `[lo, hi)`.
fn held(runs: &[(usize, usize)], lo: usize, hi: usize) -> usize {
    runs.iter().map(|&(a, b)| b.min(hi).saturating_sub(a.max(lo))).sum()
}

impl Shape {
    /// The shape of `runs` (in order, disjoint), with `p` deciding which
    /// gaps merge. O(runs).
    pub(super) fn of(p: &Params, runs: &[(usize, usize)]) -> Shape {
        let mut s = Shape { runs: runs.len(), ..Shape::default() };
        let mut bytes = 0;
        for &(a, b) in runs {
            bytes += b - a;
            s.items += (b - a).div_ceil(PIECE);
            if spreads(b - a) {
                s.spread += 1;
                s.fixed_calls += (b - a).div_ceil(PIECE);
            } else {
                s.fixed_calls += 1;
            }
        }
        s.pages = pages_of(bytes);
        merged_spans(p, runs, |start, end, first, last| {
            s.merged.0 += 1;
            s.merged.1 += pages_of(end - start);
            if last - first > 1 {
                s.merged.2 += pages_of(held(&runs[first..last], start, end));
            }
        });
        // Whole: a piece over one run reads it straight into the copy.
        let (mut pieces, mut read, mut moved) = (0, 0, 0);
        let mut inner = 0;
        whole_pieces(
            runs,
            |pc| {
                pieces += 1;
                read += pc.hi - pc.lo;
                if pc.last - pc.first > 1 {
                    moved += held(&runs[pc.first..pc.last], pc.lo, pc.hi);
                }
            },
            |_, from, to| inner += to - from,
        );
        s.whole = (pieces + inner, pages_of(read + inner * PIECE), pages_of(moved));
        s
    }
}

impl Model {
    pub(super) fn new(width: usize) -> Model {
        Model {
            p: DEFAULTS.bounded(width),
            width,
            serial: Fit::default(),
            pool: Fit::default(),
            classes: vec![Class::default(); CLASSES],
        }
    }

    pub(super) fn params(&self) -> Params {
        self.p
    }

    /// Predicted microseconds of the other kinds for `s` (None where a
    /// kind would copy as the fixed copy does, or as another kind).
    fn costs(&self, s: &Shape) -> [Option<f64>; 4] {
        let p = &self.p;
        // Without spread runs the fixed copy is one kernel copy per run.
        let run = (s.spread > 0).then_some(s.runs as f64 * p.call + s.pages * p.read);
        let merged = (s.merged.0 < s.runs).then_some(s.merged.0 as f64 * p.call + s.merged.1 * p.read + s.merged.2 * p.mv);
        let width = self.width.max(1);
        let pooled = |items: usize, work: f64| {
            let k = items.min(width);
            if k > 1 { p.join + work / p.threads(k) } else { work }
        };
        let whole = (s.runs > 1 && s.whole.2 > 0.0)
            .then(|| pooled(s.whole.0, s.whole.0 as f64 * p.call + s.whole.1 * p.read + s.whole.2 * p.mv));
        // One spread run is copied by the fixed copy exactly so.
        let spread = width > 1 && s.items > 1 && s.pages >= 2.0 * MIN_GROUP_PAGES && !(s.runs == 1 && s.spread == 1);
        let parallel = spread.then(|| pooled(s.items, s.items as f64 * p.call + s.pages * p.read));
        [run, merged, whole, parallel]
    }

    /// The kind to copy `s` with, None where no other kind could copy it
    /// (then it is copied as fixed, and not timed). O(1) given the shape.
    pub(super) fn choose(&mut self, s: &Shape) -> Option<Kind> {
        let costs = self.costs(s);
        if costs.iter().all(Option::is_none) {
            return None;
        }
        let (b, r) = bucket(s.pages, s.runs);
        let class = &mut self.classes[b * 16 + r];
        class.refreshes = class.refreshes.wrapping_add(1);
        let now = class.refreshes;
        let fixed = class.seen[Kind::Fixed as usize];
        // The fixed copy first, and again now and then: what every other
        // kind is held against.
        if fixed.count < FIXED_FIRST || now.wrapping_sub(fixed.at) > RECHECK {
            return Some(Kind::Fixed);
        }
        let fixed_us = fixed.per_page * s.pages;
        // Each other kind: what it took here lately, else the model's
        // prediction.
        let expect = |k: Kind| {
            let seen = class.seen[k as usize];
            let cost = costs[k as usize]?;
            Some(if seen.fresh(now) { (seen.per_page * s.pages, true) } else { (cost, false) })
        };
        // The cheapest measured: what an untried kind must clearly beat.
        let measured_us = OTHERS
            .into_iter()
            .filter_map(|k| expect(k).filter(|e| e.1).map(|e| e.0))
            .fold(fixed_us, f64::min);
        // Kinds clearly cheaper than the fixed copy by measurement, or than
        // everything measured by prediction.
        let wins = |k: Kind| {
            expect(k).filter(|&(us, measured)| {
                if measured { us <= fixed_us * (1.0 - GAIN) } else { us <= measured_us * (1.0 - TRY_GAIN) }
            })
        };
        let mut best: Option<(Kind, f64)> = None;
        for k in OTHERS {
            if let Some((us, _)) = wins(k)
                && best.is_none_or(|b| us < b.1)
            {
                best = Some((k, us));
            }
        }
        // Between the other kinds, the last one stays unless clearly beaten.
        if let (Some(last), Some(b)) = (class.last, best)
            && last != b.0
            && last != Kind::Fixed
            && let Some((us, _)) = wins(last)
            && b.1 > us * (1.0 - MARGIN)
        {
            best = Some((last, us));
        }
        let pick = best.map_or(Kind::Fixed, |b| b.0);
        class.last = Some(pick);
        Some(pick)
    }

    /// A serial kernel copy sample: `calls` copies of `pages` took `us`.
    fn serial_sample(&mut self, calls: f64, pages: f64, us: f64) {
        let p = self.p;
        if !(calls > 0.0 && calls <= MOST && (0.0..=MOST).contains(&pages)) {
            return;
        }
        let predicted = calls * p.call + pages * p.read;
        let Some(y) = clamped(us, predicted) else { return };
        self.serial.add(calls, pages, y, predicted);
        let (call, read) = self.serial.solve((DEFAULTS.call, DEFAULTS.read));
        self.p = Params { call, read, ..p }.bounded(self.width);
    }

    /// A pooled sample: serial work `work` (µs at the current parameters)
    /// over `k` threads took `us`.
    fn pool_sample(&mut self, work: f64, k: usize, us: f64) {
        let p = self.p;
        // Only spreads at least as wide as the speedup say anything of it.
        if k < 2 || (k as f64) < p.speedup.ceil() || !(work > 0.0 && work <= MOST) {
            return;
        }
        let predicted = p.join + work / p.speedup;
        let Some(y) = clamped(us, predicted) else { return };
        self.pool.add(1.0, work, y, predicted);
        let (join, speedup) = self.pool_fit();
        self.p = Params { join, speedup, ..p }.bounded(self.width);
    }

    /// `join` and `speedup` from the pool samples and two pseudo-samples on
    /// the defaults' line (100 µs and 10 ms of work). Pooled copies tend to
    /// come in one size (a refresh shape repeating); samples of one size
    /// fix the line at that size only, and on their own let the pair run to
    /// any two bounds (seen on hardware: `join` 2000 µs with speedup 8,
    /// then no spread predicted cheap again). The pseudo-samples give such
    /// a line the defaults' slope. A speedup beyond its bounds is bounded
    /// and `join` refitted for it.
    fn pool_fit(&self) -> (f64, f64) {
        let mut f = self.pool;
        for work in [100.0, 10_000.0] {
            let y = DEFAULTS.join + work / DEFAULTS.speedup;
            f.add_weighted(1.0, work, y, POOL_PRIOR / (y * y));
        }
        let (join, inverse) = f.solve((DEFAULTS.join, 1.0 / DEFAULTS.speedup));
        let most = HIGH.speedup.min(self.width.max(1) as f64);
        let bounded = inverse.clamp(1.0 / most, 1.0 / LOW.speedup);
        if !bounded.is_finite() {
            return (DEFAULTS.join, DEFAULTS.speedup);
        }
        if bounded == inverse {
            return (join, 1.0 / inverse);
        }
        // Least squares of `join` alone at this speedup.
        let join = if f.s00 > 0.0 { (f.s0y - f.s01 * bounded) / f.s00 } else { DEFAULTS.join };
        (join, 1.0 / bounded)
    }

    fn move_sample(&mut self, pages: f64, us: f64) {
        if pages >= 1.0 {
            self.p = Params { mv: average(self.p.mv, us / pages), ..self.p }.bounded(self.width);
        }
    }

    fn guard_sample(&mut self, pages: f64, us: f64) {
        if pages >= 1.0 {
            self.p = Params { guard: average(self.p.guard, us / pages), ..self.p }.bounded(self.width);
        }
    }

    /// What `m.kind` took per page in its class.
    fn seen_sample(&mut self, m: &Measured) {
        if !(m.pages > 0.0 && m.us.is_finite() && m.us >= 0.0) {
            return;
        }
        let (b, r) = bucket(m.pages, m.runs);
        let class = &mut self.classes[b * 16 + r];
        let seen = &mut class.seen[m.kind as usize];
        let sample = m.us / m.pages;
        let fresh = seen.fresh(class.refreshes);
        seen.per_page = match clamped(sample, seen.per_page) {
            // A quarter of the way: a preempted copy moves it a bounded step.
            Some(s) if fresh => seen.per_page + (s - seen.per_page) / 4.0,
            _ => sample,
        };
        seen.count = seen.count.saturating_add(1);
        seen.at = class.refreshes;
        let fixed = class.seen[Kind::Fixed as usize];
        if m.kind != Kind::Fixed && fixed.count > 0 {
            let now = class.refreshes;
            let bar = OTHERS
                .into_iter()
                .filter(|&k| k != m.kind && class.seen[k as usize].fresh(now))
                .map(|k| class.seen[k as usize].per_page)
                .fold(fixed.per_page * (1.0 - GAIN), f64::min);
            let seen = &mut class.seen[m.kind as usize];
            seen.strikes = if seen.per_page <= bar { 0 } else { seen.strikes.saturating_add(1) };
        }
    }

    /// What one copy measured.
    fn learn(&mut self, m: &Measured) {
        self.seen_sample(m);
        let p = self.p;
        match m.kind {
            Kind::Run => self.serial_sample(m.calls as f64, m.read, m.us),
            Kind::Merged => {
                self.move_sample(m.moved, m.move_us);
                self.serial_sample(m.calls as f64, m.read, m.us - m.move_us);
            }
            Kind::Whole | Kind::Parallel => {
                self.move_sample(m.moved, m.move_us);
                let work = m.calls as f64 * p.call + m.read * p.read + m.moved * p.mv;
                if m.threads > 1 {
                    self.pool_sample(work, m.threads, m.us);
                } else {
                    self.serial_sample(m.calls as f64, m.read, m.us - m.move_us);
                }
            }
            // As `Run` without spread runs, as `Parallel` for one spread
            // run; a mix of both says nothing clean of either.
            Kind::Fixed if m.spread == 0 => self.serial_sample(m.calls as f64, m.read, m.us),
            Kind::Fixed if m.runs == 1 && m.threads > 1 => {
                self.pool_sample(m.calls as f64 * p.call + m.read * p.read, m.threads, m.us);
            }
            Kind::Fixed => {}
        }
    }
}

/// The shape class of a refresh of `pages` pages in `runs` runs, for
/// hysteresis: log2 of the bytes, log2 of the runs (at most 15).
fn bucket(pages: f64, runs: usize) -> (usize, usize) {
    let bytes = (pages * PAGE as f64).max(1.0).min(u64::MAX as f64) as u64;
    let runs = runs.max(1) as u64;
    ((63 - bytes.leading_zeros()) as usize, ((63 - runs.leading_zeros()) as usize).min(15))
}

/// What a copy did and took.
#[derive(Clone, Copy, Debug, Default)]
struct Measured {
    kind: Kind,
    /// The refresh: its runs, pages, and runs the fixed copy spreads.
    runs: usize,
    pages: f64,
    spread: usize,
    calls: usize,
    read: f64,
    moved: f64,
    move_us: f64,
    threads: usize,
    us: f64,
}

/// Threads a pooled copy uses: the caller and the pool's workers.
fn width() -> usize {
    super::pool_width()
}

static MODEL: Mutex<Option<Model>> = Mutex::new(None);

fn model<R>(f: impl FnOnce(&mut Model) -> R) -> R {
    let mut m = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    f(m.get_or_insert_with(|| Model::new(width())))
}

/// How often each kind was chosen (Run, Merged, Whole, Parallel, Fixed),
/// since the process started; all zero under the fixed policy.
pub(crate) fn chosen() -> [u64; 5] {
    std::array::from_fn(|i| CHOSEN[i].load(Relaxed))
}

static CHOSEN: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The model's parameters now.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn params() -> Params {
    model(|m| m.params())
}

thread_local! {
    /// Each thread's scratch buffer (at most a piece), kept for reuse.
    static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// One destination: the copy's bytes for title address `start` are at
/// `data`.
#[derive(Clone, Copy)]
pub(super) struct Dest {
    pub(super) data: *mut u8,
    pub(super) start: usize,
}

// SAFETY: the callers hand disjoint runs of one mapping to the pool
// threads and join them before returning.
unsafe impl Sync for Dest {}
// SAFETY: as for `Sync`: the pointer is to a mapping outliving the copies.
unsafe impl Send for Dest {}

impl Dest {
    fn at(&self, address: usize) -> *mut u8 {
        self.data.wrapping_add(address - self.start)
    }

    /// Kernel copy of title `[a, b)` into the copy.
    fn copy(&self, a: usize, b: usize) {
        crate::host::copy_mapped(self.at(a), a as *const u8, b - a, false);
    }

    /// Reads title `[lo, hi)` with one kernel copy into this thread's
    /// scratch buffer and moves `runs` (cut to it) from there into the
    /// copy; returns the microseconds moving.
    fn through_scratch(&self, lo: usize, hi: usize, runs: &[(usize, usize)]) -> f64 {
        SCRATCH.with_borrow_mut(|scratch| {
            if scratch.len() < hi - lo {
                scratch.resize(PIECE.max(hi - lo), 0);
            }
            crate::host::copy_mapped(scratch.as_mut_ptr(), lo as *const u8, hi - lo, false);
            let moving = Instant::now();
            for &(a, b) in runs {
                let (a, b) = (a.max(lo), b.min(hi));
                if a < b {
                    // SAFETY: `[a, b)` is inside the scratch read and inside
                    // the copy's mapping; no other thread writes these bytes.
                    unsafe { std::ptr::copy_nonoverlapping(scratch.as_ptr().add(a - lo), self.at(a), b - a) };
                }
            }
            moving.elapsed().as_secs_f64() * 1e6
        })
    }
}

/// Copies `runs` (title byte runs in order, disjoint, inside the copy) of
/// title memory into the copy at `to`, organised as `kind` with `p`.
fn copy_as(kind: Kind, p: &Params, to: Dest, runs: &[(usize, usize)]) -> Measured {
    let started = Instant::now();
    let mut m = Measured { kind, threads: 1, runs: runs.len(), ..Measured::default() };
    for &(a, b) in runs {
        m.pages += pages_of(b - a);
        m.spread += usize::from(spreads(b - a));
    }
    match kind {
        Kind::Fixed => {
            for &(a, b) in runs {
                super::refresh_run(to.at(a), a, b - a);
                m.read += pages_of(b - a);
                m.calls += if spreads(b - a) { (b - a).div_ceil(PIECE) } else { 1 };
                if spreads(b - a) {
                    m.threads = m.threads.max((b - a).div_ceil(PIECE).min(width()));
                }
            }
        }
        Kind::Run => {
            for &(a, b) in runs {
                to.copy(a, b);
                m.read += pages_of(b - a);
            }
            m.calls = runs.len();
        }
        Kind::Merged => {
            merged_spans(p, runs, |start, end, first, last| {
                m.calls += 1;
                m.read += pages_of(end - start);
                if last - first == 1 {
                    to.copy(start, end);
                } else {
                    m.move_us += to.through_scratch(start, end, &runs[first..last]);
                    m.moved += pages_of(held(&runs[first..last], start, end));
                }
            });
        }
        Kind::Whole => {
            // In any order: the pieces are disjoint.
            let (mut pieces, mut inner) = (Vec::new(), Vec::new());
            whole_pieces(
                runs,
                |pc| pieces.push(pc),
                |run, from, to| {
                    inner.extend((from..to).map(|q| Piece { lo: q * PIECE, hi: (q + 1) * PIECE, first: run, last: run + 1 }));
                },
            );
            pieces.append(&mut inner);
            let moved_ns = AtomicU64::new(0);
            super::parallel_items(pieces.len(), |i| {
                let pc = pieces[i];
                if pc.last - pc.first == 1 {
                    to.copy(pc.lo, pc.hi);
                } else {
                    let us = to.through_scratch(pc.lo, pc.hi, &runs[pc.first..pc.last]);
                    moved_ns.fetch_add((us * 1e3) as u64, Relaxed);
                }
            });
            for pc in &pieces {
                m.read += pages_of(pc.hi - pc.lo);
                if pc.last - pc.first > 1 {
                    m.moved += pages_of(held(&runs[pc.first..pc.last], pc.lo, pc.hi));
                }
            }
            m.calls = pieces.len();
            m.threads = pieces.len().min(width());
            // Summed over the threads: one thread's time per page moved.
            m.move_us = moved_ns.into_inner() as f64 / 1e3;
        }
        Kind::Parallel => {
            let mut items = Vec::new();
            for &(a, b) in runs {
                items.extend((a..b).step_by(PIECE).map(|at| (at, (at + PIECE).min(b))));
                m.read += pages_of(b - a);
            }
            super::parallel_items(items.len(), |i| to.copy(items[i].0, items[i].1));
            m.calls = items.len();
            m.threads = items.len().min(width());
        }
    }
    m.us = started.elapsed().as_secs_f64() * 1e6;
    m
}

/// Refreshes the policy leaves to the fixed copy without looking at the
/// model: under [`FEW_PAGES`] pages in all, or one run within a piece
/// (where no other organisation fits). On hardware the model's lock, data
/// and code, cold after a frame's other work, added about 1 µs to such
/// refreshes of ~25 µs; no organisation could save as much there.
fn fixed_only(runs: &[(usize, usize)], pages: usize) -> bool {
    pages < FEW_PAGES || matches!(runs, [(a, b)] if b - a <= PIECE)
}

/// Below this many pages a refresh is copied as fixed.
const FEW_PAGES: usize = 8;

/// The fixed copy, untimed.
fn copy_fixed(to: Dest, runs: &[(usize, usize)]) {
    if runs.is_empty() {
        return;
    }
    CHOSEN[Kind::Fixed as usize].fetch_add(1, Relaxed);
    for &(a, b) in runs {
        super::refresh_run(to.at(a), a, b - a);
    }
}

/// Adaptive policy: copies `runs` of title memory (in order, disjoint,
/// inside the copy) into the copy, `data` holding title address `start`,
/// as the model finds cheapest, and learns from the time it took. All the
/// copies are done on return. `guard_us`: the take that found the runs
/// (guarding their pages), for the report; 0 if none.
pub(super) fn copy_runs(data: *mut u8, start: usize, runs: &[(usize, usize)], guard_us: f64) {
    let pages: usize = runs.iter().map(|&(a, b)| b.div_ceil(PAGE) - a / PAGE).sum();
    if fixed_only(runs, pages) {
        copy_fixed(Dest { data, start }, runs);
        return;
    }
    let (kind, p) = model(|m| {
        if guard_us > 0.0 {
            m.guard_sample(pages as f64, guard_us);
        }
        let p = m.params();
        let shape = Shape::of(&p, runs);
        (m.choose(&shape), p)
    });
    let Some(kind) = kind else {
        // Nothing but the fixed copy fits this shape: no timing.
        copy_fixed(Dest { data, start }, runs);
        return;
    };
    CHOSEN[kind as usize].fetch_add(1, Relaxed);
    let measured = copy_as(kind, &p, Dest { data, start }, runs);
    model(|m| m.learn(&measured));
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// `pages` pages of title-like memory (write-watched, as the runtime's
    /// pools), on a page boundary; `holes` left reserved only (unmapped).
    pub(crate) fn pool(pages: usize, holes: &[usize]) -> usize {
        // SAFETY: a fresh reservation, freed by the test.
        let p = unsafe { VirtualAlloc(std::ptr::null(), pages * PAGE, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) }
            as usize;
        assert!(p != 0 && p.is_multiple_of(PAGE));
        for page in (0..pages).filter(|q| !holes.contains(q)) {
            // SAFETY: inside the reservation.
            let c = unsafe { VirtualAlloc((p + page * PAGE) as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(c as usize, p + page * PAGE);
        }
        p
    }

    pub(crate) fn free(p: usize) {
        // SAFETY: an allocation of ours.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Fills the committed pages of `[p, p + pages * PAGE)` from `seed`.
    pub(crate) fn fill(p: usize, pages: usize, holes: &[usize], seed: u64) {
        for page in (0..pages).filter(|q| !holes.contains(q)) {
            // SAFETY: a committed page of ours.
            let bytes = unsafe { std::slice::from_raw_parts_mut((p + page * PAGE) as *mut u8, PAGE) };
            let mut x = seed ^ (page as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            for chunk in bytes.as_chunks_mut::<8>().0 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                chunk.copy_from_slice(&x.to_le_bytes());
            }
        }
    }

    /// xorshift for shapes.
    pub(crate) struct Rng(pub(crate) u64);
    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// Runs over `pages` pages at `p`: `density` percent of pages changed,
    /// `dist` cluster (one span), scatter (single pages), runs8 (8-page
    /// spans), or edges (scatter, cut by sub-page bounds at both ends of
    /// the range, as a request's partial pages).
    pub(crate) fn runs(p: usize, pages: usize, density: usize, dist: &str, seed: u64) -> Vec<(usize, usize)> {
        let want = (pages * density).div_ceil(100).max(1).min(pages);
        let mut on = vec![false; pages];
        let mut rng = Rng(seed | 1);
        match dist {
            "cluster" => {
                let at = (rng.next() as usize) % (pages - want + 1);
                on[at..at + want].fill(true);
            }
            "runs8" => {
                let mut n = 0;
                while n < want {
                    let at = (rng.next() as usize) % pages;
                    for page in on.iter_mut().take((at + 8).min(pages)).skip(at) {
                        if !*page && n < want {
                            *page = true;
                            n += 1;
                        }
                    }
                }
            }
            _ => {
                let mut n = 0;
                while n < want {
                    let q = (rng.next() as usize) % pages;
                    if !on[q] {
                        on[q] = true;
                        n += 1;
                    }
                }
            }
        }
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (q, &set) in on.iter().enumerate() {
            if !set {
                continue;
            }
            let (a, b) = (p + q * PAGE, p + (q + 1) * PAGE);
            match out.last_mut() {
                Some((_, end)) if *end == a => *end = b,
                _ => out.push((a, b)),
            }
        }
        if dist == "edges" {
            let (lo, hi) = (p + 100, p + pages * PAGE - 300);
            out = out
                .into_iter()
                .map(|(a, b)| (a.max(lo), b.min(hi)))
                .filter(|&(a, b)| a < b)
                .collect();
        }
        out
    }

    /// Parameters that make every gap within a piece merge.
    const MERGE_ALL: Params = Params {
        call: 100.0,
        read: 0.65,
        mv: 0.3,
        ..DEFAULTS
    };

    #[test]
    fn policy_values() {
        assert_eq!(parse(None), Policy::Adaptive);
        assert_eq!(parse(Some("")), Policy::Adaptive);
        assert_eq!(parse(Some(" FIXED ")), Policy::Fixed);
        assert_eq!(parse(Some("fixed")), Policy::Fixed);
        assert_eq!(parse(Some(" Adaptive ")), Policy::Adaptive);
        assert_eq!(parse(Some("adaptive")), Policy::Adaptive);
        assert_eq!(parse(Some("fast")), Policy::Fixed);
    }

    /// Every kind writes exactly the runs' bytes, the same as the fixed
    /// copy, over densities and distributions, with unmapped pages inside
    /// runs and inside gaps; bytes between runs keep what the copy held
    /// (shader results the title has not got).
    #[test]
    fn every_kind_matches_the_fixed_copy_byte_for_byte() {
        let pages = 96;
        let holes = [5, 6, 40, 77];
        let p = pool(pages, &holes);
        fill(p, pages, &holes, 7);
        for density in [1, 10, 30, 50, 90, 100] {
            for dist in ["cluster", "scatter", "runs8", "edges"] {
                let runs = runs(p, pages, density, dist, density as u64 * 31 + dist.len() as u64);
                let held: Vec<u8> = (0..pages * PAGE).map(|i| (i * 13 + 5) as u8).collect();
                let mut fixed = held.clone();
                for &(a, b) in &runs {
                    super::super::refresh_run(fixed.as_mut_ptr().wrapping_add(a - p), a, b - a);
                }
                for kind in KINDS {
                    for params in [DEFAULTS, MERGE_ALL] {
                        let mut out = held.clone();
                        copy_as(kind, &params, Dest { data: out.as_mut_ptr(), start: p }, &runs);
                        assert!(out == fixed, "{kind:?} {density}% {dist} {params:?}");
                    }
                }
                // Outside the runs nothing changed.
                let mut at = p;
                for &(a, b) in runs.iter().chain([&(p + pages * PAGE, p + pages * PAGE)]) {
                    assert_eq!(fixed[at - p..a - p], held[at - p..a - p], "{density}% {dist}");
                    at = b;
                }
            }
        }
        free(p);
    }

    /// The merged and whole kinds really read through scratch buffers in
    /// these shapes (the test above covers what they do).
    #[test]
    fn shapes_count_what_the_copies_do() {
        let p = 1 << 40;
        let runs = [(p, p + PAGE), (p + 2 * PAGE, p + 3 * PAGE), (p + 40 * PAGE, p + 41 * PAGE)];
        let s = Shape::of(&MERGE_ALL, &runs);
        assert_eq!(s.runs, 3);
        assert_eq!(s.items, 3);
        // The first two merge (gap one page); the third is past a piece.
        assert_eq!(s.merged.0, 2);
        assert!((s.merged.1 - 4.0).abs() < 1e-9 && (s.merged.2 - 2.0).abs() < 1e-9, "{s:?}");
        // Pieces: [p, p + 3 pages) holds two runs, the third alone.
        assert_eq!(s.whole.0, 2);
        assert!((s.whole.1 - 4.0).abs() < 1e-9 && (s.whole.2 - 2.0).abs() < 1e-9, "{s:?}");
        let s = Shape::of(&DEFAULTS, &runs);
        assert_eq!(s.merged.0, 3, "the defaults merge no page gap");
        // A run over many pieces: inner pieces are whole, read directly.
        let long = [(p + PAGE, p + 5 * PIECE + PAGE)];
        let s = Shape::of(&DEFAULTS, &long);
        assert_eq!((s.items, s.whole.0), (5, 6));
        assert!((s.whole.1 - pages_of(5 * PIECE)).abs() < 1e-9 && s.whole.2 == 0.0, "{s:?}");
        let (mut seen, mut whole) = (Vec::new(), 0);
        whole_pieces(&long, |pc| seen.push((pc.lo - p, pc.hi - p)), |_, from, to| whole += to - from);
        assert_eq!((seen.len(), whole), (2, 4));
        assert_eq!(seen.iter().map(|(a, b)| b - a).sum::<usize>() + whole * PIECE, 5 * PIECE);
    }

    /// Title threads write while adaptive copies run: once they stop, a
    /// last take finds every page they wrote after the take that copied it,
    /// and the copy ends equal to the title.
    #[test]
    fn concurrent_cpu_writes_are_not_lost() {
        let pages = 128;
        let p = pool(pages, &[]);
        fill(p, pages, &[], 3);
        let t = crate::watch::track_copy(p, pages * PAGE, false).expect("write-watched pool");
        let mut copy = vec![0u8; pages * PAGE];
        let stop = std::sync::atomic::AtomicBool::new(false);
        let kinds = KINDS;
        std::thread::scope(|s| {
            for w in 0..4u64 {
                let stop = &stop;
                s.spawn(move || {
                    let mut rng = Rng(w * 977 + 1);
                    let mut n = 0u64;
                    while !stop.load(Relaxed) {
                        let page = (rng.next() as usize) % pages;
                        let off = (rng.next() as usize % (PAGE / 8)) * 8;
                        n += 1;
                        // SAFETY: a committed page of the pool; guards
                        // fault and are opened by the tracker's handler.
                        unsafe { ((p + page * PAGE + off) as *mut u64).write_volatile(n << 8 | w) };
                    }
                });
            }
            for round in 0..400 {
                let (runs, unmapped) = t.take_split(p, p + pages * PAGE);
                assert!(unmapped.is_empty());
                let kind = kinds[round % kinds.len()];
                copy_as(kind, &MERGE_ALL, Dest { data: copy.as_mut_ptr(), start: p }, &runs);
            }
            stop.store(true, Relaxed);
        });
        let (runs, _) = t.take_split(p, p + pages * PAGE);
        copy_as(Kind::Whole, &MERGE_ALL, Dest { data: copy.as_mut_ptr(), start: p }, &runs);
        // SAFETY: the pool, readable.
        let title = unsafe { std::slice::from_raw_parts(p as *const u8, pages * PAGE) };
        assert!(copy == title, "a title write was lost");
        drop(t);
        free(p);
    }

    /// Extreme and broken samples leave every parameter finite and bounded.
    #[test]
    fn calibration_stays_bounded() {
        let mut m = Model::new(8);
        let mut rng = Rng(99);
        let wild = [0.0, -1.0, 1e-300, 1e300, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 3.0];
        for i in 0..200_000 {
            let r = rng.next();
            let pick = |k: u64| wild[((r >> k) % wild.len() as u64) as usize];
            let kind = KINDS[i % KINDS.len()];
            m.learn(&Measured {
                kind,
                runs: (r >> 56) as usize % 3,
                pages: pick(56),
                spread: (r >> 60) as usize % 2,
                calls: (r % 100_000) as usize,
                read: pick(8).abs(),
                moved: pick(16),
                move_us: pick(24),
                threads: (r >> 32) as usize % 20,
                us: pick(40),
            });
            m.guarded_sample_for_test(pick(48), pick(52));
            assert!(m.p.within_bounds(8), "{:?}", m.p);
        }
        // Huge but valid samples one way, then the other: still bounded.
        for _ in 0..10_000 {
            m.serial_sample(1.0, 1.0, 1e12);
            assert!(m.p.within_bounds(8));
        }
        for _ in 0..10_000 {
            m.serial_sample(1e6, 1e6, 1e-12);
            assert!(m.p.within_bounds(8));
        }
    }

    /// Samples from a known machine move the fit there.
    #[test]
    fn calibration_converges() {
        let mut m = Model::new(8);
        let mut rng = Rng(5);
        let (call, read) = (8.0, 2.0);
        for _ in 0..2_000 {
            let calls = 1 + rng.next() % 200;
            let pages = calls as f64 * (1.0 + (rng.next() % 16) as f64);
            m.serial_sample(calls as f64, pages, calls as f64 * call + pages * read);
        }
        assert!((m.p.call - call).abs() < 0.8 && (m.p.read - read).abs() < 0.2, "{:?}", m.p);
        let (join, speedup) = (40.0, 3.0);
        for _ in 0..2_000 {
            let work = 100.0 + (rng.next() % 50_000) as f64;
            m.pool_sample(work, 8, join + work / speedup);
        }
        // The defaults' pseudo-samples pull `join` up a little (they weigh a
        // tenth of a sample each, at the small end where `join` shows).
        assert!((m.p.join - join).abs() < 20.0 && (m.p.speedup - speedup).abs() < 0.3, "{:?}", m.p);
    }

    /// One refresh of shape `s` on a machine where kind `k` takes
    /// `time(k)` µs: the model chooses, learns what the copy took, and the
    /// kind is returned.
    fn step(m: &mut Model, s: &Shape, time: &impl Fn(Kind) -> f64) -> Kind {
        let k = m.choose(s).expect("a shape with other kinds");
        let (calls, read, moved, threads) = match k {
            Kind::Run => (s.runs, s.pages, 0.0, 1),
            Kind::Merged => (s.merged.0, s.merged.1, s.merged.2, 1),
            Kind::Whole => (s.whole.0, s.whole.1, s.whole.2, s.whole.0.min(m.width)),
            Kind::Parallel => (s.items, s.pages, 0.0, s.items.min(m.width)),
            Kind::Fixed => (s.fixed_calls, s.pages, 0.0, if s.spread > 0 { s.fixed_calls.min(m.width) } else { 1 }),
        };
        m.learn(&Measured {
            kind: k,
            runs: s.runs,
            pages: s.pages,
            spread: s.spread,
            calls,
            read,
            moved,
            move_us: 0.0,
            threads,
            us: time(k),
        });
        k
    }

    fn count(kinds: &[Kind], k: Kind) -> usize {
        kinds.iter().filter(|&&x| x == k).count()
    }

    /// `n` runs of one page, every other page from `p`.
    fn single_pages(p: usize, n: usize) -> Vec<(usize, usize)> {
        (0..n).map(|i| (p + 2 * i * PAGE, p + (2 * i + 1) * PAGE)).collect()
    }

    /// A model that stays wrong (its parameters put back before every
    /// choice) still costs at most one slower refresh per [`STALE`]
    /// refreshes of the class: what the kind took here rules it out.
    #[test]
    fn a_kind_slower_than_fixed_is_tried_rarely() {
        let p = 1usize << 40;
        let wrong = Params { call: LOW.call, read: LOW.read, join: LOW.join, speedup: 8.0, ..DEFAULTS };
        let mut m = Model::new(8);
        let s = Shape::of(&wrong, &single_pages(p, 26));
        let time = |k: Kind| if k == Kind::Fixed { 130.0 } else { 400.0 };
        let mut kinds = Vec::new();
        for _ in 0..640 {
            m.p = wrong;
            kinds.push(step(&mut m, &s, &time));
        }
        // Each kind the model favours is tried at 0, 64, 192 and 448.
        let slower = kinds.len() - count(&kinds, Kind::Fixed);
        assert!(slower <= 8 && count(&kinds[..64], Kind::Fixed) >= 62, "{slower}: {kinds:?}");
    }

    /// Hardware, 256 MiB copy, 10% scattered pages: fixed ~4378 µs, spread
    /// ~2340 µs. After the fixed copy's first measurements the spread copy
    /// is kept, the fixed copy coming back once every [`RECHECK`].
    #[test]
    fn measured_gains_are_kept() {
        let p = 1usize << 40;
        let mut m = Model::new(8);
        let s = Shape::of(&m.p, &single_pages(p, 410));
        let time = |k: Kind| match k {
            Kind::Fixed | Kind::Run => 4378.0,
            Kind::Parallel => 2340.0,
            _ => 3000.0,
        };
        let kinds: Vec<Kind> = (0..640).map(|_| step(&mut m, &s, &time)).collect();
        assert!(kinds[..FIXED_FIRST as usize].iter().all(|&k| k == Kind::Fixed), "{kinds:?}");
        assert!(count(&kinds[..32], Kind::Parallel) >= 29, "{:?}", &kinds[..32]);
        let fixed = count(&kinds, Kind::Fixed);
        assert!(fixed <= FIXED_FIRST as usize + 640 / RECHECK as usize + 1, "{fixed}");
        assert_eq!(count(&kinds, Kind::Parallel), 640 - fixed);
    }

    /// Hardware, 4 GiB in 1 GiB copies, 10% scattered: some rounds took
    /// whole pieces (~60 ms) where spreading the runs took ~37 ms (fixed
    /// ~71 ms), and the p99 rose. A kind measured slower than another kind
    /// the model now predicts gives way to it.
    #[test]
    fn a_measured_kind_gives_way_to_a_faster_one() {
        let p = 1usize << 40;
        let mut m = Model::new(8);
        let runs = runs(p, 16384, 10, "scatter", 4);
        // Calls costly: whole pieces predicted cheapest.
        let costly = Params { call: 60.0, ..DEFAULTS };
        m.p = costly;
        let s = Shape::of(&costly, &runs);
        let time = |k: Kind| match k {
            Kind::Fixed | Kind::Run => 71_000.0,
            Kind::Parallel => 37_000.0,
            Kind::Whole => 60_000.0,
            Kind::Merged => 80_000.0,
        };
        let mut kinds = Vec::new();
        for _ in 0..8 {
            m.p = costly;
            kinds.push(step(&mut m, &s, &time));
        }
        assert!(kinds.contains(&Kind::Whole), "{kinds:?}");
        // The model learns calls are cheap: the spread copy is tried, and kept.
        for _ in 0..200 {
            m.p = DEFAULTS;
            let s = Shape::of(&DEFAULTS, &runs);
            kinds.push(step(&mut m, &s, &time));
        }
        // The model still favouring whole pieces tries them again ever
        // more rarely (once at 64 refreshes, then 128 later).
        let late = &kinds[8..];
        assert!(count(late, Kind::Whole) <= 2, "{late:?}");
        assert!(count(late, Kind::Parallel) >= late.len() - 2 - late.len() / RECHECK as usize - 1, "{late:?}");
    }

    /// Pool samples of one size (as a repeating refresh gives) fix the pool
    /// line there and keep a sane slope: on hardware the fit went to `join`
    /// 1460–2000 µs with speedup 8, or 5 µs with speedup 1.
    #[test]
    fn a_pool_fit_from_one_size_stays_sane() {
        for (work, us) in [(1280.0, 550.0), (1280.0, 900.0), (160.0, 60.0)] {
            let mut m = Model::new(8);
            for _ in 0..300 {
                m.pool_sample(work, 8, us);
            }
            let predict = |w: f64| m.p.join + w / m.p.speedup;
            assert!((predict(work) / us - 1.0).abs() < 0.1, "{work} {us}: {:?}", m.p);
            assert!(m.p.join < 500.0 && m.p.speedup > 1.2 && m.p.speedup <= 8.0, "{work} {us}: {:?}", m.p);
            // Half the size: no dearer, not free; four times: dearer, but
            // not beyond one thread's pace from the samples.
            assert!(predict(work / 2.0) <= us && predict(work / 2.0) >= LOW.join, "{:?}", m.p);
            assert!(predict(4.0 * work) > us && predict(4.0 * work) <= us + 3.0 * work, "{:?}", m.p);
        }
    }

    /// Where no other kind is clearly cheaper, the fixed copy is kept: no
    /// choice of another kind for a gain under [`GAIN`].
    #[test]
    fn small_gains_keep_the_fixed_copy() {
        let p = 1usize << 40;
        let mut m = Model::new(8);
        let s = Shape::of(&m.p, &single_pages(p, 410));
        let time = |k: Kind| if k == Kind::Fixed { 4378.0 } else { 4378.0 * 0.9 };
        let kinds: Vec<Kind> = (0..640).map(|_| step(&mut m, &s, &time)).collect();
        // Tried (predicted far cheaper), then measured not enough cheaper:
        // tried again ever more rarely.
        assert!(kinds.len() - count(&kinds, Kind::Fixed) <= 8 && count(&kinds[..64], Kind::Fixed) >= 62, "{kinds:?}");
    }

    /// A shape only the fixed copy fits (a few pages in one run) is copied
    /// as fixed without being timed or counted in a class.
    #[test]
    fn a_refresh_with_no_other_kind_is_left_alone() {
        let p = 1usize << 40;
        let mut m = Model::new(8);
        let s = Shape::of(&m.p, &[(p, p + 3 * PAGE)]);
        assert_eq!(m.choose(&s), None);
        assert!(m.classes.iter().all(|c| c.refreshes == 0));
        // One run within a piece has none either; two runs of 8 pages have.
        assert_eq!(m.choose(&Shape::of(&m.p, &[(p, p + 16 * PAGE)])), None);
        let two = [(p, p + 8 * PAGE), (p + 9 * PAGE, p + 17 * PAGE)];
        assert!(m.choose(&Shape::of(&m.p, &two)).is_some());
        // Such refreshes, and any of under 8 pages, skip the model.
        let three = [(p, p + PAGE), (p + 4 * PAGE, p + 5 * PAGE), (p + 9 * PAGE, p + 10 * PAGE)];
        assert!(fixed_only(&three, 3) && fixed_only(&[(p, p + 32 * PAGE)], 32));
        assert!(!fixed_only(&two, 16) && !fixed_only(&[(p, p + 33 * PAGE)], 33));
        let pages = 8;
        let q = pool(pages, &[]);
        fill(q, pages, &[], 9);
        let mut copy = vec![0u8; pages * PAGE];
        copy_runs(copy.as_mut_ptr(), q, &[(q + PAGE, q + 3 * PAGE)], 1.0);
        // SAFETY: the pool, readable.
        let title = unsafe { std::slice::from_raw_parts(q as *const u8, pages * PAGE) };
        assert!(copy[PAGE..3 * PAGE] == title[PAGE..3 * PAGE] && copy[..PAGE].iter().all(|&b| b == 0));
        copy_runs(copy.as_mut_ptr(), q, &[(q + 4 * PAGE, q + 5 * PAGE), (q + 6 * PAGE + 8, q + 7 * PAGE)], 1.0);
        assert!(copy[4 * PAGE..5 * PAGE] == title[4 * PAGE..5 * PAGE] && copy[6 * PAGE + 8..7 * PAGE] == title[6 * PAGE + 8..7 * PAGE]);
        assert!(copy[3 * PAGE..4 * PAGE].iter().chain(&copy[5 * PAGE..6 * PAGE + 8]).all(|&b| b == 0));
        free(q);
    }

    /// What the adaptive policy adds to a refresh the fixed copy keeps:
    /// `copy_runs` against `refresh_run` per run, for a 3-page run and 26
    /// single pages (16 MiB at 1% and 10%). Run alone, release.
    #[test]
    #[ignore = "timing, run alone with --nocapture"]
    fn policy_overhead_timing() {
        let pages = 256;
        let q = pool(pages, &[]);
        fill(q, pages, &[], 5);
        let mut copy = vec![0u8; pages * PAGE];
        for (name, runs) in [("one_run_3_pages", vec![(q, q + 3 * PAGE)]), ("26_single_pages", single_pages(q, 26))] {
            let reps = 20_000;
            for round in 0..3 {
                let started = Instant::now();
                for _ in 0..reps {
                    for &(a, b) in &runs {
                        super::super::refresh_run(copy.as_mut_ptr().wrapping_add(a - q), a, b - a);
                    }
                }
                let fixed = started.elapsed().as_secs_f64() * 1e6 / reps as f64;
                let started = Instant::now();
                for _ in 0..reps {
                    copy_runs(copy.as_mut_ptr(), q, &runs, 1.0);
                }
                let adaptive = started.elapsed().as_secs_f64() * 1e6 / reps as f64;
                println!("BENCH overhead_{name}_r{round} fixed_us={fixed:.3} adaptive_us={adaptive:.3} added_us={:.3}", adaptive - fixed);
            }
        }
        free(q);
    }

    impl Model {
        fn guarded_sample_for_test(&mut self, pages: f64, us: f64) {
            self.guard_sample(pages, us);
        }
    }

    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    }

    /// CPU micro measurement (no GPU): the time of the fixed copies and of
    /// the adaptive ones over a density × distribution × size grid, and
    /// what choosing costs. Directional only: plain memory stands in for
    /// the host copies, and the reprotect at each take (the same for both)
    /// is left out. `VICTORY_BENCH_POLICY_MIB` sizes (comma separated,
    /// default 16,256,1024), `VICTORY_BENCH_POLICY_ORDER=reverse` runs the
    /// adaptive arm first in each cell.
    #[test]
    #[ignore = "timing, run alone with --nocapture"]
    fn adaptive_copy_timing() {
        let sizes: Vec<usize> = std::env::var("VICTORY_BENCH_POLICY_MIB")
            .unwrap_or_else(|_| "16,256,1024".into())
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        let reverse = std::env::var("VICTORY_BENCH_POLICY_ORDER").is_ok_and(|v| v == "reverse");
        // Choosing: shape and choice for n runs.
        for n in [1usize, 16, 256, 4096, 65536] {
            let p = 1usize << 40;
            let runs: Vec<_> = (0..n).map(|i| (p + 2 * i * PAGE, p + (2 * i + 1) * PAGE)).collect();
            let mut m = Model::new(width());
            let reps = (2_000_000 / n).clamp(10, 100_000);
            let started = Instant::now();
            for _ in 0..reps {
                let s = Shape::of(&m.p, std::hint::black_box(&runs));
                std::hint::black_box(m.choose(&s));
            }
            let ns = started.elapsed().as_secs_f64() * 1e9 / reps as f64;
            println!("BENCH policy_decide_n{n}_ns={ns:.0} per_run_ns={:.1}", ns / n as f64);
        }
        for mib in sizes {
            let pages = mib * (1 << 20) / PAGE;
            let p = pool(pages, &[]);
            fill(p, pages, &[], 11);
            let mut copy = vec![0u8; pages * PAGE];
            copy.iter_mut().step_by(4096).for_each(|b| *b = 1);
            let reps = if mib >= 1024 { 7 } else { 15 };
            // Warm the model on this machine first (as a running process has).
            for density in [1, 10, 50] {
                let r = runs(p, pages, density, "scatter", 1);
                for _ in 0..80 {
                    copy_runs(copy.as_mut_ptr(), p, &r, 0.0);
                }
            }
            for density in [1, 10, 50, 100] {
                for dist in ["cluster", "scatter", "runs8"] {
                    if density == 100 && dist != "cluster" {
                        continue;
                    }
                    let r = runs(p, pages, density, dist, (mib * 7 + density) as u64);
                    let before = chosen();
                    let arm = |adaptive: bool, copy: &mut Vec<u8>| {
                        let mut t = Vec::new();
                        for _ in 0..reps {
                            let started = Instant::now();
                            if adaptive {
                                copy_runs(copy.as_mut_ptr(), p, &r, 0.0);
                            } else {
                                for &(a, b) in &r {
                                    super::super::refresh_run(copy.as_mut_ptr().wrapping_add(a - p), a, b - a);
                                }
                            }
                            t.push(started.elapsed().as_secs_f64() * 1e3);
                        }
                        median(&mut t)
                    };
                    let (fixed, adaptive) = if reverse {
                        let a = arm(true, &mut copy);
                        (arm(false, &mut copy), a)
                    } else {
                        let f = arm(false, &mut copy);
                        (f, arm(true, &mut copy))
                    };
                    let after = chosen();
                    let picks: Vec<String> = KINDS
                        .iter()
                        .map(|&k| format!("{:?}{}", k, after[k as usize] - before[k as usize]))
                        .collect();
                    println!(
                        "BENCH policy_{mib}mib_d{density}_{dist} runs={} fixed_ms={fixed:.3} adaptive_ms={adaptive:.3} \
                         change={:+.1}% order={} chosen={}",
                        r.len(),
                        (adaptive / fixed - 1.0) * 100.0,
                        if reverse { "reverse" } else { "forward" },
                        picks.join(",")
                    );
                }
            }
            println!("BENCH policy_{mib}mib_params {:?}", params());
            free(p);
        }
    }
}
