//! Which title memory changed since a host copy took it (decision 0007,
//! "Copies of title memory" and "Change tracking"). Each host copy of title
//! memory (`crate::shadow`) and each texture's staging (`crate::texture`)
//! tracks its memory ([`Tracked`]): the 64 KiB pages it has not taken since
//! they last changed. Taking pages makes their blocks read-only (guards);
//! the first write to a guarded block faults into our vectored handler,
//! which gives write access back and marks the block changed in every copy
//! holding it. Writers that do not fault say so: our own and the kernel's
//! writes into title memory ([`writing`], before they write), and the
//! runtime mapping or unmapping memory ([`title_memory_remapped`]). So
//! bringing a copy up to date costs what changed since, not how much memory
//! it covers: no system call for memory nobody wrote.
//!
//! Only the runtime's GPU memory is tracked: its write-watched pools, its
//! physical-page views and their placeholders. Other memory a copy takes
//! (the C heap, where the kernel writes system call results into buffers a
//! guard would make fail) is copied whole every time.
//!
//! Blocks that cannot be made read-only (placeholders, nothing mapped)
//! read as zeros and count as taken: only a mapping changes them, which the
//! runtime reports.
//!
//! Physical pages may be mapped at several addresses (the title fills
//! pages through a pool view and maps them into its heaps), so a write at
//! one is a change at all of them: the runtime says where else memory is
//! mapped whenever it maps it ([`title_memory_aliased`]); taking a page
//! guards every address showing it, and a write at any of them marks the
//! trackers at all. (Asking the runtime at each take instead waited for
//! its lock, which the title's page mappings hold: 4 s per world frame.)
//! DirectStorage writing pages through views of the runtime's own reports
//! the addresses showing them as written.
//!
//! With `VICTORY_WATCH_ADAPTIVE=1` a page that takes keep finding written
//! alone is guarded in 4 KiB blocks instead of whole (see [`Adaptive`]):
//! scattered writers then cost a fault and a copy per block written, not
//! per 64 KiB page, and a page written in four blocks or more goes whole
//! again. Off by default; the unit tracked and the interfaces stay 64 KiB
//! pages, and a tracker's changed page lists the blocks written.
//!
//! shortcut: a system call writing into a guarded block fails; the known
//! ones (file reads, DirectStorage) open their blocks first. Memory freed
//! and allocated again while a tracker holds it is not seen.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// The unit tracked and copied: 64 KiB, the console's page. Finer units
/// made the checks of the world's big buffers cost more than the copies
/// they saved.
pub(crate) const PAGE: usize = 64 << 10;

/// How a page's guard is kept (`VICTORY_WATCH_ADAPTIVE`, see [`adaptive`]).
///
/// A page is guarded whole (64 KiB: one fault per page written, and the copy
/// of all of it) or, once its writes proved sparse, in [`SUBS`] blocks of
/// [`SUB`] bytes (a fault per block written, and the copy of those blocks):
/// 4 KiB guards faulted more often but copied a quarter of the bytes under
/// scattered writes, 64 KiB the reverse under sequential ones, and neither
/// won everywhere (`tests/watch_page_bench.rs`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Adaptive {
    /// Whole pages always.
    Off,
    /// Per page, from what it was written like.
    On,
    /// Blocks always (`VICTORY_WATCH_ADAPTIVE=fine`, for the benchmark's
    /// fixed 4 KiB baseline).
    Fine,
}

fn adaptive() -> Adaptive {
    static MODE: std::sync::OnceLock<Adaptive> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_WATCH_ADAPTIVE").as_deref().map(str::trim) {
        Ok("fine") => Adaptive::Fine,
        Ok("") | Ok("0") | Err(_) => Adaptive::Off,
        Ok(_) => Adaptive::On,
    })
}

/// The unit of a finely guarded page: the system's.
const SUB: usize = 4096;
/// Blocks in a page.
const SUBS: usize = PAGE / SUB;
/// A page with every block marked.
const FULL: u16 = u16::MAX;
/// Pages in a row changed at one take that make a bulk or sequential writer
/// (a streamed buffer, a file read): they stay whole without a try at blocks.
/// Scattered writers touch most pages of a big buffer too, but rarely 16 in
/// a row.
const LONG_RUN: usize = 16;
/// Takes (by any tracker of the page) that found a page changed before it is
/// guarded in blocks to see how much of it a writer changes: a page written
/// once is not known yet.
const SPLIT_AFTER: u8 = 2;
/// Blocks written in one interval at which a finely guarded page goes back
/// to whole: a fault costs ~4 us and copying the rest of the page ~8 us, so
/// from the fourth block on one fault and one copy cost less.
const COARSEN_AT: u32 = 4;
/// Intervals in a row that wrote [`COARSEN_AT`] blocks before a page goes
/// whole: a sparse writer's page now and then gets that many by chance.
const COARSEN_STREAK: u8 = 2;
/// Takes that found a page written before it may be tried in blocks again
/// after it went back to whole; doubled at each time it did (up to
/// `COOLDOWN << MAX_LEVEL`), so a dense writer pays for few tries.
const COOLDOWN: u16 = 8;
const MAX_LEVEL: u8 = 5;
/// Pages the adaptive state names at most (bounded memory: ~1 GiB of title
/// memory); beyond it pages stay whole.
const MAX_ADAPT: usize = 1 << 14;

/// What the adaptive guard knows of a page (`Guards::adapt`).
#[derive(Clone, Copy, Default)]
struct Adapt {
    /// Guarded in blocks.
    fine: bool,
    /// While fine and guarded: the blocks that are open (written since the
    /// page was guarded last), a bit each.
    open: u16,
    /// Whole: takes that found it changed since it was last tried in blocks.
    strikes: u8,
    /// Whole: takes that found it changed before it may be tried in blocks.
    cool: u16,
    /// Times in a row a try in blocks found it dense (the backoff).
    level: u8,
    /// Fine: intervals in a row that wrote [`COARSEN_AT`] blocks or more.
    hot: u8,
}

/// The pages a tracker has not taken since they changed: whole, or in the
/// blocks `partial` lists (only finely guarded pages are partial).
#[derive(Default)]
struct Pages {
    set: BTreeSet<usize>,
    /// For pages of `set` changed in some blocks only: the blocks, a bit each.
    partial: BTreeMap<usize, u16>,
}

impl Pages {
    fn whole(pages: impl IntoIterator<Item = usize>) -> Pages {
        Pages { set: pages.into_iter().collect(), partial: BTreeMap::new() }
    }

    /// Blocks `mask` of `page` changed; true if the page was not changed yet.
    fn mark(&mut self, page: usize, mask: u16) -> bool {
        if self.set.insert(page) {
            if mask != FULL {
                self.partial.insert(page, mask);
            }
            return true;
        }
        if mask == FULL {
            self.partial.remove(&page);
        } else if let Some(m) = self.partial.get_mut(&page) {
            *m |= mask;
        }
        false
    }

    fn remove(&mut self, page: &usize) -> bool {
        self.partial.remove(page);
        self.set.remove(page)
    }

    fn contains(&self, page: &usize) -> bool {
        self.set.contains(page)
    }

    fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    fn range(&self, pages: std::ops::Range<usize>) -> impl Iterator<Item = usize> + '_ {
        self.set.range(pages).copied()
    }

    /// The blocks of `page` that changed (all if it is not partial).
    fn mask(&self, page: usize) -> u16 {
        if self.partial.is_empty() { FULL } else { self.partial.get(&page).copied().unwrap_or(FULL) }
    }
}

/// The pages a tracker has not taken since they changed, what it saves of
/// pages it armed, its bit in [`DIRTY`] (none: always taken as dirty), and
/// whether it is a host buffer copy's (the only trackers [`retake`] marks).
struct Changed(Mutex<Pages>, Mutex<Saved>, Option<u32>, bool);

/// A bit per tracker, set while it holds changed pages: set and cleared
/// under the tracker's lock, read without one ([`Tracked::clean`]). Dense,
/// so that a submission asking about every copy its heaps reach (~14,000)
/// reads a few KB instead of a cache line per copy.
static DIRTY: [AtomicU64; DIRTY_WORDS] = [const { AtomicU64::new(0) }; DIRTY_WORDS];
const DIRTY_WORDS: usize = 1 << 14;

/// Bits of [`DIRTY`] given back, and the first never handed out.
static FREE_BITS: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));

fn dirty_bit() -> Option<u32> {
    let mut free = FREE_BITS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(bit) = free.0.pop() {
        return Some(bit);
    }
    let bit = free.1;
    (bit < (DIRTY_WORDS * 64) as u32).then(|| {
        free.1 += 1;
        bit
    })
}

fn set_dirty(bit: Option<u32>, dirty: bool) {
    if let Some(bit) = bit {
        let (word, mask) = (&DIRTY[bit as usize / 64], 1u64 << (bit % 64));
        if dirty {
            word.fetch_or(mask, Ordering::Release);
        } else {
            word.fetch_and(!mask, Ordering::Release);
        }
    }
}

/// Whether the tracker with bit `bit` holds no changed page (see
/// [`Tracked::clean`]).
pub(crate) fn clean_bit(bit: Option<u32>) -> bool {
    bit.is_some_and(|bit| DIRTY[bit as usize / 64].load(Ordering::Acquire) & 1 << (bit % 64) == 0)
}

impl Drop for Changed {
    fn drop(&mut self) {
        if let Some(bit) = self.2 {
            set_dirty(Some(bit), false);
            FREE_BITS.lock().unwrap_or_else(|e| e.into_inner()).0.push(bit);
        }
    }
}

/// Pages (page numbers) whose bytes a tracker keeps when they are first
/// written after it took them, and those bytes: while shaders may be
/// writing its copy of them, what it held before (`crate::shadow`'s
/// copy-back of marked pages), with what the copy took of the page since
/// laid over them ([`Tracked::refreshed`]).
#[derive(Default)]
struct Saved {
    /// The armed pages as runs `[first, last)`, sorted, apart and not
    /// touching (runs armed that meet merge): a root view declares its
    /// copy from its address to the end, the world's 174 MB heap many
    /// times a submission, and a set entry per page cost 30 microseconds a
    /// declaration; descriptor tables arm many sub-ranges end to end, and
    /// the write handler checks a page under the guards' lock.
    armed: Vec<(usize, usize)>,
    /// Pages of those runs that are not armed any more.
    unarmed: BTreeSet<usize>,
    bytes: std::collections::HashMap<usize, Box<[u8]>>,
}

impl Saved {
    /// Whether page `page` is armed.
    fn armed(&self, page: usize) -> bool {
        // The first run ending after `page` is the only one that can hold it.
        let i = self.armed.partition_point(|&(_, last)| last <= page);
        self.armed.get(i).is_some_and(|&(first, _)| first <= page) && !self.unarmed.contains(&page)
    }

    /// Arms pages `[first, last)`.
    fn arm(&mut self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        if !self.unarmed.is_empty() {
            let pages: Vec<usize> = self.unarmed.range(first..last).copied().collect();
            for page in pages {
                self.unarmed.remove(&page);
            }
        }
        // Runs `[lo, hi)` overlap or touch the new one: it replaces them.
        let lo = self.armed.partition_point(|&(_, b)| b < first);
        let hi = self.armed.partition_point(|&(a, _)| a <= last);
        if lo + 1 == hi && self.armed[lo].0 <= first && last <= self.armed[lo].1 {
            return;
        }
        let run = if lo < hi {
            (self.armed[lo].0.min(first), self.armed[hi - 1].1.max(last))
        } else {
            (first, last)
        };
        self.armed.splice(lo..hi, [run]);
    }
}

impl Changed {
    /// Page `page` was taken: what it saved of it is stale.
    fn taken(&self, page: usize) {
        self.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.remove(&page);
    }

    /// Page `page` is about to change for the first time since it was
    /// taken: its bytes now, if armed for it.
    fn save(&self, page: usize) {
        let mut saved = self.1.lock().unwrap_or_else(|e| e.into_inner());
        if !saved.armed(page) || saved.bytes.contains_key(&page) {
            return;
        }
        let mut bytes = vec![0u8; PAGE].into_boxed_slice();
        if crate::host::read_into((page * PAGE) as *const u8, &mut bytes) {
            saved.bytes.insert(page, bytes);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SavedPages, 1);
        }
    }
}

/// Byte runs `[start, end)` in order.
pub(crate) type Runs = Vec<(usize, usize)>;

/// Title memory a host copy or texture staging takes: bytes `[start, end)`.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    changed: Arc<Changed>,
    /// Parts of the range on pages that are not the runtime's memory (in
    /// order): not tracked, copied whole at each use ([`Tracked::untracked`]).
    untracked: Vec<(usize, usize)>,
}

struct Guards {
    /// Blocks (pages) we made read-only.
    protected: BTreeSet<usize>,
    /// The trackers holding each page.
    holders: BTreeMap<usize, Vec<Arc<Changed>>>,
    /// Pages `[first, last)` of writes the guards do not see that are under
    /// way ([`Writing`]): not guarded until they end, or the write fails.
    busy: Vec<(usize, usize)>,
    /// Pages showing the same physical pages elsewhere, both ways, as the
    /// runtime told when it mapped them: a write at one marks the others,
    /// with no question to the runtime (whose lock its page mappings hold
    /// for long).
    alias_of: BTreeMap<usize, Vec<usize>>,
    /// What the adaptive guard knows of pages (empty with it off, and so the
    /// fault handler's check for a finely guarded page is one comparison).
    /// A page showing memory elsewhere is never in blocks.
    adapt: BTreeMap<usize, Adapt>,
    /// Tracked pages written this frame and the frame before (diagnostics).
    #[cfg(feature = "diagnostics")]
    written: BTreeSet<usize>,
    #[cfg(feature = "diagnostics")]
    written_before: BTreeSet<usize>,
}

impl Guards {
    const fn new() -> Guards {
        Guards {
            protected: BTreeSet::new(),
            holders: BTreeMap::new(),
            busy: Vec::new(),
            alias_of: BTreeMap::new(),
            adapt: BTreeMap::new(),
            #[cfg(feature = "diagnostics")]
            written: BTreeSet::new(),
            #[cfg(feature = "diagnostics")]
            written_before: BTreeSet::new(),
        }
    }

    /// Whether every block of page `page` is read-only now.
    fn guarded(&self, page: usize) -> bool {
        self.protected.contains(&page) && self.adapt.get(&page).is_none_or(|a| !a.fine || a.open == 0)
    }
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards::new());

#[cfg(not(feature = "diagnostics"))]
fn guards() -> std::sync::MutexGuard<'static, Guards> {
    GUARDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The guard lock, timed while held by the line that took it
/// (diagnostics: [`held_times`]).
#[cfg(feature = "diagnostics")]
#[track_caller]
fn guards() -> Held {
    let line = std::panic::Location::caller().line();
    let guard = GUARDS.lock().unwrap_or_else(|e| e.into_inner());
    Held(Some(guard), std::time::Instant::now(), line)
}

#[cfg(feature = "diagnostics")]
struct Held(Option<std::sync::MutexGuard<'static, Guards>>, std::time::Instant, u32);

#[cfg(feature = "diagnostics")]
impl std::ops::Deref for Held {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        self.0.as_ref().expect("held until dropped")
    }
}

#[cfg(feature = "diagnostics")]
impl std::ops::DerefMut for Held {
    fn deref_mut(&mut self) -> &mut Guards {
        self.0.as_mut().expect("held until dropped")
    }
}

/// Per line taking the guard lock: the line, microseconds held in all, the
/// longest hold (no allocation: the fault handler takes the lock).
#[cfg(feature = "diagnostics")]
static HELD: [[std::sync::atomic::AtomicU64; 3]; 16] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 16];

#[cfg(feature = "diagnostics")]
impl Drop for Held {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        let us = self.1.elapsed().as_micros() as u64;
        drop(self.0.take());
        let line = u64::from(self.2);
        if let Some(slot) = HELD
            .iter()
            .find(|s| s[0].load(Relaxed) == line || s[0].compare_exchange(0, line, Relaxed, Relaxed).is_ok())
        {
            slot[1].fetch_add(us, Relaxed);
            slot[2].fetch_max(us, Relaxed);
        }
    }
}

/// Since the last call, per line of this file taking the guard lock: (line,
/// milliseconds held, longest hold in milliseconds), most held first.
#[cfg(feature = "diagnostics")]
pub(crate) fn held_times() -> Vec<(u64, f64, f64)> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut out: Vec<(u64, f64, f64)> = HELD
        .iter()
        .filter(|s| s[0].load(Relaxed) != 0)
        .map(|s| (s[0].load(Relaxed), s[1].swap(0, Relaxed) as f64 / 1e3, s[2].swap(0, Relaxed) as f64 / 1e3))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

/// (page, other page) for the pages (page numbers) showing the same memory
/// as `pages` elsewhere.
fn aliases(g: &Guards, pages: &[usize]) -> Vec<(usize, usize)> {
    pages
        .iter()
        .flat_map(|&p| g.alias_of.get(&p).into_iter().flatten().map(move |&a| (p, a)))
        .collect()
}

/// Guards the other mappings of taken pages, returning those that still
/// have an unguarded mapping (cannot be taken yet).
fn guard_aliases(g: &mut Guards, pairs: &[(usize, usize)]) -> BTreeSet<usize> {
    if pairs.is_empty() {
        return BTreeSet::new();
    }
    let others: Vec<usize> = pairs.iter().map(|&(_, a)| a).collect();
    let guarded: BTreeSet<usize> = protect(g, &others).into_iter().collect();
    pairs
        .iter()
        .filter(|(_, a)| !guarded.contains(a))
        .map(|&(p, _)| p)
        .collect()
}

/// Tracks `[start, start + len)` if it is the runtime's GPU memory (every
/// page changed at first); `None` for other memory, and with `views` false
/// for anything but its write-watched pools (physical-page views are
/// written through other views showing the same pages: the title fills
/// streamed textures and video planes through a pool view and maps the
/// pages into its tiled heap, where a guard sees none of it).
///
/// Only the pages of the range that are such memory are tracked; the rest is
/// never guarded and is copied whole at each use, as memory with no tracker.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, false)
}

/// [`track`] for a host buffer copy: what shaders write lands in it, so a
/// [`retake`] of its memory marks it.
pub(crate) fn track_copy(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, true)
}

fn track_as(start: usize, len: usize, views: bool, copy: bool) -> Option<Tracked> {
    if len == 0 {
        return None;
    }
    let end = start + len;
    let pages = runtime_pages(start, end, views);
    if pages.is_empty() {
        return None;
    }
    install();
    // The rest of the range, as byte runs.
    let mut untracked: Vec<(usize, usize)> = Vec::new();
    let mut at = start;
    for &page in pages.iter().chain([&usize::MAX]) {
        let (a, b) = ((page.saturating_mul(PAGE)).max(start).min(end), (page.saturating_add(1).saturating_mul(PAGE)).min(end));
        if at < a {
            untracked.push((at, a));
        }
        at = at.max(b);
    }
    // A tracker with untracked parts is never clean: no bit.
    let bit = if untracked.is_empty() { dirty_bit() } else { None };
    set_dirty(bit, true);
    let changed = Arc::new(Changed(Mutex::new(Pages::whole(pages.iter().copied())), Mutex::default(), bit, copy));
    let mut g = guards();
    for &page in &pages {
        g.holders.entry(page).or_default().push(changed.clone());
    }
    drop(g);
    Some(Tracked {
        start,
        end,
        changed,
        untracked,
    })
}

/// The pages of `[start, end)` that are the runtime's GPU memory: a
/// write-watched pool, or (with `views`) anything but plain committed memory
/// and images (views, placeholders, nothing mapped yet). Decided for every
/// region the range covers, and a page touching any other memory is left
/// out: a range can run past its allocation (a 4 MiB window of memory
/// outside buffers, `crate::shadow`), and when the first page alone decided,
/// a window starting in free memory had the process heap's pages after it
/// guarded; the heap's own code then faulted while holding its lock, and the
/// guard handler waited for the guard lock, whose holder waited for the heap
/// lock (the crate's tests hung).
///
/// shortcut: memory free or reserved when the range is tracked counts as the
/// runtime's; another allocator committing it before the first take would
/// have it guarded.
fn runtime_pages(start: usize, end: usize, views: bool) -> Vec<usize> {
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEM_COMMIT, MEM_IMAGE, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let watched = |at: usize, len: usize| {
        let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
        // SAFETY: room for one answer; no reset, so nothing changes.
        unsafe { GetWriteWatch(0, at as *const _, len, (&raw mut found).cast(), &mut count, &mut granularity) == 0 }
    };
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // One pool holds it all (the common case; asking `VirtualQuery` costs
    // milliseconds in the runtime's big pools).
    if watched(start & !(4096 - 1), end - (start & !(4096 - 1))) {
        return (first..last).collect();
    }
    let (mut runtime, mut other) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    let mut at = start & !(4096 - 1);
    while at < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
            break;
        }
        let next = (info.BaseAddress as usize + info.RegionSize).max(at + 1).min(end);
        let ours = watched(at, next - at)
            || views && info.Type != MEM_IMAGE && !(info.State == MEM_COMMIT && info.Type == MEM_PRIVATE);
        (if ours { &mut runtime } else { &mut other }).extend(at / PAGE..next.div_ceil(PAGE));
        at = next;
    }
    runtime.difference(&other).copied().collect()
}

impl Drop for Tracked {
    /// Pages no tracker holds any more get write access back, so that the
    /// guard set never names memory freed and allocated again; unless another
    /// mapping of the page is held: the guard here is that tracker's too (it
    /// was set when that tracker took its page), and with it opened a write
    /// here went unseen there.
    fn drop(&mut self) {
        let mut g = guards();
        let mut free = Vec::new();
        for page in self.start / PAGE..self.end.div_ceil(PAGE) {
            if let Some(holders) = g.holders.get_mut(&page) {
                holders.retain(|c| !Arc::ptr_eq(c, &self.changed));
                if holders.is_empty() {
                    g.holders.remove(&page);
                    free.push(page);
                }
            }
        }
        for page in free {
            let watched_elsewhere = g.alias_of.get(&page).is_some_and(|o| o.iter().any(|p| g.holders.contains_key(p)));
            if !watched_elsewhere {
                open(&mut g, page);
            }
            g.adapt.remove(&page);
        }
    }
}

/// Gives write access back to page `page` if we guarded it.
fn open(g: &mut Guards, page: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if !g.protected.remove(&page) {
        return false;
    }
    let mut old = 0;
    // SAFETY: a block we made read-only (failing harmlessly if it is gone).
    unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) };
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::OpenPages, 1);
    true
}

impl Tracked {
    /// Takes the changed pages of `[from, to)`: guards them (writes from
    /// now on mark them again) and returns the byte ranges to copy, cut to
    /// `[from, to)`, in order. A page whose part in the tracked memory lies
    /// only partly in `[from, to)` is copied in part and stays changed.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (copy, zero) = self.take_split(from, to);
        let mut runs: Vec<(usize, usize)> = copy.into_iter().chain(zero).collect();
        runs.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
        for (a, b) in runs {
            match merged.last_mut() {
                Some((_, end)) if *end == a => *end = b,
                _ => merged.push((a, b)),
            }
        }
        merged
    }

    /// [`Tracked::take`], the runs on pages with nothing mapped apart: they
    /// read as zeros, with no copy to try (each such page cost a dozen
    /// failing kernel reads, 7-30 ms a frame in run perf4).
    pub(crate) fn take_split(&self, from: usize, to: usize) -> (Runs, Runs) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return (Vec::new(), Vec::new());
        }
        let pages: Vec<usize> = {
            #[cfg(feature = "diagnostics")]
            let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
            let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            drop(waited);
            changed.range(from / PAGE..to.div_ceil(PAGE)).collect()
        };
        if pages.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut whole: Vec<usize> = pages
            .iter()
            .copied()
            .filter(|&p| (p * PAGE).max(self.start) >= from && ((p + 1) * PAGE).min(self.end) <= to)
            .collect();
        // Every address showing the same pages is guarded too. A write in
        // between marks them changed again; the copy, made after, has it.
        #[cfg(feature = "diagnostics")]
        let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
        let mut g = guards();
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        drop(waited);
        // The blocks written, read with the guards held and before any block
        // is guarded again: one written after is found by the next take (its
        // write faults), one written before is in the mask, and the copy
        // below, made after the guard, has the bytes of both.
        let masks: Vec<u16> = pages.iter().map(|&p| changed.mask(p)).collect();
        #[cfg(feature = "diagnostics")]
        let asked = Timed(std::time::Instant::now(), crate::copystat::C::AliasUs);
        let others = aliases(&g, &whole);
        let unguarded = guard_aliases(&mut g, &others);
        #[cfg(feature = "diagnostics")]
        drop(asked);
        whole.retain(|p| !unguarded.contains(p));
        let mut unmapped = Vec::new();
        let taken = protect_noting(&mut g, &whole, &mut unmapped);
        let mode = adaptive();
        if mode != Adaptive::Off {
            adapt_taken(&mut g, &pages, &masks, &taken, &unmapped, mode);
        }
        for page in taken {
            changed.remove(&page);
            self.changed.taken(page);
        }
        set_dirty(self.changed.2, !changed.is_empty());
        drop(changed);
        drop(g);
        let (mut copy, mut zero): (Runs, Runs) = (Vec::new(), Vec::new());
        for (&p, &mask) in pages.iter().zip(&masks) {
            if unmapped.contains(&p) {
                push_blocks(&mut zero, p, FULL, from, to);
            } else {
                push_blocks(&mut copy, p, mask, from, to);
            }
        }
        (copy, zero)
    }

    /// Whether page `page` (a page number) changed since it was taken.
    pub(crate) fn changed(&self, page: usize) -> bool {
        self.changed
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&page)
    }

    /// The caller made pages (page numbers) of its copy equal to title
    /// memory itself (what shaders wrote went back): taken and guarded.
    pub(crate) fn taken(&self, pages: &[usize]) {
        let mut g = guards();
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        let others = aliases(&g, pages);
        let unguarded = guard_aliases(&mut g, &others);
        let pages: Vec<usize> = pages
            .iter()
            .copied()
            .filter(|p| !unguarded.contains(p))
            .collect();
        for page in protect(&mut g, &pages) {
            changed.remove(&page);
            self.changed.taken(page);
        }
        set_dirty(self.changed.2, !changed.is_empty());
    }

    /// Whether no page changed since it was taken: then [`Tracked::take`]
    /// finds nothing, and asking costs no lock. A write racing this answer
    /// is found by the next asking, as one racing a take.
    pub(crate) fn clean(&self) -> bool {
        clean_bit(self.changed.2)
    }

    /// The tracker's bit for [`clean_bit`], for callers that ask about
    /// many trackers at once without touching each (none: never clean).
    pub(crate) fn bit(&self) -> Option<u32> {
        self.changed.2
    }

    /// The parts of `[from, to)` that are not tracked (see
    /// [`Tracked::untracked`] field): to be copied whole at each use.
    pub(crate) fn untracked(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.untracked
            .iter()
            .map(|&(a, b)| (a.max(from), b.min(to)))
            .filter(|&(a, b)| a < b)
            .collect()
    }

    /// Shaders may write the copy's bytes `[from, to)` until [`Tracked::disarm`]:
    /// pages there written next after they were taken have their bytes kept
    /// first ([`Tracked::saved`]).
    pub(crate) fn arm(&self, from: usize, to: usize) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from < to {
            self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).arm(from / PAGE, to.div_ceil(PAGE));
        }
    }

    /// Page `page` (a page number) needs no saving any more: its copy-back
    /// is under way.
    pub(crate) fn unarm(&self, page: usize) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        if saved.armed(page) {
            saved.unarmed.insert(page);
        }
    }

    /// No shader writes the copy any more: nothing is armed or kept.
    pub(crate) fn disarm(&self) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        saved.armed.clear();
        saved.unarmed.clear();
        saved.bytes.clear();
    }

    /// The bytes page `page` (a page number) held when it was first written
    /// since it was taken, if it was armed then (and so changed), with what
    /// the copy took of it since: the copy's bytes before the submission.
    pub(crate) fn saved(&self, page: usize) -> Option<Box<[u8]>> {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.remove(&page)
    }

    /// The copy took `bytes` at title address `from`: any saved bytes of pages
    /// it covers take them too, so marked copy-back neither takes a partial
    /// refresh for the GPU's nor drops a shader write back to the pre-fault byte.
    pub(crate) fn refreshed(&self, from: usize, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        if saved.bytes.is_empty() {
            return;
        }
        let to = from + bytes.len();
        for page in from / PAGE..to.div_ceil(PAGE) {
            if let Some(before) = saved.bytes.get_mut(&page) {
                let (a, b) = (from.max(page * PAGE), to.min((page + 1) * PAGE));
                before[a - page * PAGE..b - page * PAGE]
                    .copy_from_slice(&bytes[a - from..b - from]);
            }
        }
    }
}

/// Makes `pages` read-only where not already (in runs), and returns those
/// now guarded or with nothing mapped (taken either way); a page that is
/// mapped but cannot be guarded is left out (it stays changed).
fn protect(g: &mut Guards, pages: &[usize]) -> Vec<usize> {
    protect_noting(g, pages, &mut Vec::new())
}

/// [`protect`], also listing in `unmapped` the pages taken because nothing
/// is mapped there.
fn protect_noting(g: &mut Guards, pages: &[usize], unmapped_pages: &mut Vec<usize>) -> Vec<usize> {
    #[cfg(feature = "diagnostics")]
    let counted = |calls: u64, pages: u64| {
        crate::copystat::add(crate::copystat::C::ProtectCalls, calls);
        crate::copystat::add(crate::copystat::C::ProtectPages, pages);
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualProtect, VirtualQuery,
    };
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), crate::copystat::C::ProtectUs);
    let set = |from: usize, to: usize| {
        let mut old = 0;
        // SAFETY: title memory; only its protection changes.
        unsafe { VirtualProtect((from * PAGE) as *const _, (to - from) * PAGE, PAGE_READONLY, &mut old) != 0 }
    };
    let unmapped = |page: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of_val(&info)) };
        n == 0 || info.State != MEM_COMMIT
    };
    let mut taken = Vec::with_capacity(pages.len());
    let busy = |page: usize| g.busy.iter().any(|&(a, b)| (a..b).contains(&page));
    let pages: Vec<usize> = pages.iter().copied().filter(|&p| !busy(p)).collect();
    let mut i = 0;
    while i < pages.len() {
        if g.guarded(pages[i]) {
            taken.push(pages[i]);
            i += 1;
            continue;
        }
        // A run of consecutive pages not guarded yet.
        let first = i;
        while i + 1 < pages.len() && pages[i + 1] == pages[i] + 1 && !g.guarded(pages[i + 1]) {
            i += 1;
        }
        let run = &pages[first..=i];
        i += 1;
        #[cfg(feature = "diagnostics")]
        counted(1, run.len() as u64);
        if set(run[0], run[run.len() - 1] + 1) {
            g.protected.extend(run);
            close_blocks(g, run);
            taken.extend(run);
            continue;
        }
        for &page in run {
            if set(page, page + 1) {
                g.protected.insert(page);
                close_blocks(g, &[page]);
                taken.push(page);
            } else if unmapped(page) {
                taken.push(page);
                unmapped_pages.push(page);
            }
        }
    }
    taken
}

/// Pages `[first, last)` changed, and so the pages showing the same memory
/// elsewhere: gives write access back where we guarded them and marks them
/// in every tracker holding them. True if one of `[first, last)` was
/// guarded.
fn changed(g: &mut Guards, first: usize, last: usize, save: bool) -> bool {
    let guarded = g.protected.range(first..last).next().is_some();
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    #[cfg(feature = "diagnostics")]
    {
        let held = others.iter().filter(|p| g.holders.contains_key(p)).count();
        crate::copystat::add(crate::copystat::C::AliasMarks, held as u64);
    }
    // Every page's bytes are saved before any is opened: once a page is
    // open, a write by another thread lands without a fault, and a save
    // after it would keep that write as the page's old bytes.
    mark_changed(g, first, last, save, FULL);
    for &page in &others {
        mark_changed(g, page, page + 1, save, FULL);
    }
    open_guarded(g, first, last);
    for page in others {
        open_guarded(g, page, page + 1);
    }
    guarded
}

/// Gives write access back to the pages of `[first, last)` we guarded.
fn open_guarded(g: &mut Guards, first: usize, last: usize) {
    let guarded: Vec<usize> = g.protected.range(first..last).copied().collect();
    for page in guarded {
        open(g, page);
    }
}

/// Marks `[first, last)` changed in the trackers holding its pages. With
/// `save`, before the write lands: trackers armed for a page they had taken
/// keep its bytes.
fn mark_changed(g: &mut Guards, first: usize, last: usize, save: bool, mask: u16) {
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders {
            let first_write = {
                let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
                set_dirty(c.2, true);
                set.mark(page, mask)
            };
            if first_write && save {
                c.save(page);
            }
        }
        #[cfg(feature = "diagnostics")]
        g.written.insert(page);
    }
}

/// At each presented frame (diagnostics): counts the tracked pages written
/// in it, and those written the frame before too.
#[cfg(feature = "diagnostics")]
pub(crate) fn frame_done() {
    let mut g = guards();
    let written = std::mem::take(&mut g.written);
    let again = written.intersection(&g.written_before).count();
    crate::copystat::add(crate::copystat::C::WrittenPages, written.len() as u64);
    crate::copystat::add(crate::copystat::C::WrittenAgain, again as u64);
    g.written_before = written;
}

/// A write into title memory the guards do not see, under way: its pages
/// stay open (a tracker taking them meanwhile would guard them, and the
/// kernel's write would fail) until it is dropped, which marks them changed
/// once more.
#[must_use = "the write must happen while this lives"]
pub struct Writing {
    first: usize,
    last: usize,
}

impl Drop for Writing {
    fn drop(&mut self) {
        let mut g = guards();
        if let Some(i) = g.busy.iter().position(|&r| r == (self.first, self.last)) {
            g.busy.swap_remove(i);
        }
        changed(&mut g, self.first, self.last, false);
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler) or another write the
/// guards do not see: opens its guarded blocks, marks them changed and
/// keeps them open while the result lives. The runtime calls it (as
/// `kernel_will_write`) around the title's kernel reads into its own
/// memory and DirectStorage's writes to addresses.
pub fn writing(at: usize, len: usize) -> Writing {
    // The length is the title's (`fread`'s size times count, saturated).
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mut g = guards();
    g.busy.push((first, last));
    changed(&mut g, first, last, true);
    Writing { first, last }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new, and read-write.
pub fn title_memory_remapped(at: usize, len: usize) {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mut g = guards();
    // What it showed is gone already: nothing to keep.
    changed(&mut g, first, last, false);
    // What it showed is not what it shows now: its links go, both ways.
    let stale: Vec<usize> = g.alias_of.range(first..last).map(|(&p, _)| p).collect();
    for page in stale {
        for other in g.alias_of.remove(&page).unwrap_or_default() {
            if let Some(links) = g.alias_of.get_mut(&other) {
                links.retain(|&p| p != page);
                if links.is_empty() {
                    g.alias_of.remove(&other);
                }
            }
        }
    }
}

/// What shaders wrote into host copies of `[at, at + len)` is dropped:
/// every host buffer copy holding the memory takes it from title memory
/// again at its next refresh (the pages count as changed in each, aliases
/// too). Title memory itself did not change, so its guards stay (opened page
/// by page, they cost ~15 % of the submitting thread at each frame end, run
/// perf15), and other trackers (textures' staging, heaps) are left alone:
/// shaders' writes never reach them (marked, textures over withheld ranges
/// were uploaded again for nothing: 19 % of the uploads, run evict3).
pub(crate) fn retake(at: usize, len: usize) {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let g = guards();
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    mark(&g, first, last);
    for page in others {
        mark(&g, page, page + 1);
    }
}

/// Pages `[first, last)` count as changed in every host buffer copy's
/// tracker holding them.
fn mark(g: &Guards, first: usize, last: usize) {
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders.iter().filter(|c| c.3) {
            let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
            set_dirty(c.2, true);
            set.mark(page, FULL);
        }
    }
}

/// The runtime mapped the page at `at` where `others` show it already: the
/// pages are linked both ways, and if we guard it there, it is guarded here
/// too (a write through the new mapping must not go unseen by the trackers
/// there).
pub fn title_memory_aliased(at: usize, others: &[usize]) {
    let mut g = guards();
    let page = at / PAGE;
    // A page showing memory elsewhere is guarded whole: a write at one
    // mapping opens the others entirely.
    for p in std::iter::once(page).chain(others.iter().map(|&o| o / PAGE)) {
        to_whole(&mut g, p);
    }
    for &other in others {
        for (x, y) in [(other / PAGE, page), (page, other / PAGE)] {
            let links = g.alias_of.entry(x).or_default();
            if !links.contains(&y) {
                links.push(y);
            }
        }
    }
    // If the new mapping cannot be guarded (a write the guards do not see is
    // under way through it), the page is changed; its bytes now may hold that
    // write already, so nothing is saved of them.
    if others.iter().any(|&o| g.protected.contains(&(o / PAGE)))
        && protect(&mut g, &[page]).is_empty()
    {
        changed(&mut g, page, page + 1, false);
    }
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        #[cfg(feature = "diagnostics")]
        let _timed = Timed(std::time::Instant::now(), crate::copystat::C::HandlerUs);
        // Held across both checks: another thread may have opened the block
        // since this one faulted, and a copy may have guarded it again since
        // (then it is ours again, not read-only for some other reason).
        let mut g = guards();
        match block_fault(&mut g, at) {
            Fault::Opened => {
                FAULTS.fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            Fault::Stale => {
                return if writable(at) { EXCEPTION_CONTINUE_EXECUTION } else { EXCEPTION_CONTINUE_SEARCH };
            }
            Fault::Whole => {}
        }
        if changed(&mut g, at / PAGE, at / PAGE + 1, true) {
            FAULTS.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if writable(at) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// Writes into guarded blocks or pages the handler took, over the process's
/// life (the benchmark's fault count).
static FAULTS: AtomicU64 = AtomicU64::new(0);

/// What a write to a guarded address was, to the page's guard.
enum Fault {
    /// A block of a finely guarded page: marked in the trackers and opened
    /// alone.
    Opened,
    /// A block of a finely guarded page that is open already (another thread
    /// took the fault first).
    Stale,
    /// Not in a finely guarded page: the page is guarded whole.
    Whole,
}

/// The fault handler's part for a finely guarded page: no allocation (the
/// state is looked up and bits set in place; a tracker's saved bytes aside,
/// as for a whole page), and the other blocks of the page stay guarded.
fn block_fault(g: &mut Guards, at: usize) -> Fault {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if g.adapt.is_empty() {
        return Fault::Whole;
    }
    let page = at / PAGE;
    let Some(a) = g.adapt.get(&page).copied() else {
        return Fault::Whole;
    };
    if !a.fine || !g.protected.contains(&page) {
        return Fault::Whole;
    }
    let bit = 1u16 << ((at % PAGE) / SUB);
    if a.open & bit != 0 {
        return Fault::Stale;
    }
    // Saved before the block opens, as `changed` does.
    mark_changed(g, page, page + 1, true, bit);
    let mut old = 0;
    // SAFETY: a block of a page we made read-only (failing harmlessly if gone).
    unsafe { VirtualProtect((at & !(SUB - 1)) as *const _, SUB, PAGE_READWRITE, &mut old) };
    if let Some(a) = g.adapt.get_mut(&page) {
        a.open |= bit;
    }
    Fault::Opened
}

/// Pages `pages` were just guarded whole: no block of a finely guarded one is
/// open.
fn close_blocks(g: &mut Guards, pages: &[usize]) {
    if g.adapt.is_empty() {
        return;
    }
    for page in pages {
        if let Some(a) = g.adapt.get_mut(page) {
            a.open = 0;
        }
    }
}

/// Page `page` is guarded whole from now on: if some of its blocks are open
/// they are guarded again (the writes that opened them are marked already).
fn to_whole(g: &mut Guards, page: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let Some(a) = g.adapt.remove(&page) else {
        return;
    };
    if a.fine && a.open != 0 && g.protected.contains(&page) {
        let mut old = 0;
        // SAFETY: a page we guarded; only its protection changes.
        if unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READONLY, &mut old) } == 0 {
            // Cannot be guarded now: changed, and no longer guarded.
            changed(g, page, page + 1, false);
        }
    }
}

/// Pushes the byte runs of the blocks `mask` of `page`, cut to `[from, to)`,
/// onto `runs` (in order, joined where they meet).
fn push_blocks(runs: &mut Runs, page: usize, mask: u16, from: usize, to: usize) {
    let mut push = |a: usize, b: usize| {
        let (a, b) = (a.max(from), b.min(to));
        if a >= b {
            return;
        }
        match runs.last_mut() {
            Some((_, end)) if *end == a => *end = b,
            _ => runs.push((a, b)),
        }
    };
    if mask == FULL {
        push(page * PAGE, (page + 1) * PAGE);
        return;
    }
    let mut block = 0;
    while block < SUBS {
        if mask >> block & 1 == 0 {
            block += 1;
            continue;
        }
        let first = block;
        while block < SUBS && mask >> block & 1 == 1 {
            block += 1;
        }
        push(page * PAGE + first * SUB, page * PAGE + block * SUB);
    }
}

/// Pages `taken` (of the sorted `pages` a take found changed, with the
/// blocks `masks` of each written) are guarded again: decides how each is
/// guarded from now on.
///
/// A page that takes keep finding changed ([`SPLIT_AFTER`] of them, and not
/// in a run of [`LONG_RUN`] pages) is guarded in blocks for one interval,
/// which shows exactly how many blocks the writer changes: [`COARSEN_AT`] or
/// more in [`COARSEN_STREAK`] intervals in a row and the page goes whole again
/// (not to be tried for [`COOLDOWN`] takes, doubling at each time); fewer and
/// it stays in blocks. The state is
/// bounded ([`MAX_ADAPT`] pages).
fn adapt_taken(g: &mut Guards, pages: &[usize], masks: &[u16], taken: &[usize], unmapped: &[usize], mode: Adaptive) {
    // Whether each page is in a run long enough to be a bulk writer's.
    let mut bulk = vec![false; pages.len()];
    let mut i = 0;
    while i < pages.len() {
        let first = i;
        while i + 1 < pages.len() && pages[i + 1] == pages[i] + 1 {
            i += 1;
        }
        i += 1;
        bulk[first..i].fill(i - first >= LONG_RUN);
    }
    for &page in taken {
        if !g.protected.contains(&page) || unmapped.contains(&page) {
            continue;
        }
        let Ok(k) = pages.binary_search(&page) else {
            continue;
        };
        if g.alias_of.contains_key(&page) {
            g.adapt.remove(&page);
            continue;
        }
        let known = g.adapt.get(&page).copied();
        let mut a = known.unwrap_or_default();
        if mode == Adaptive::Fine {
            a.fine = true;
        } else if a.fine {
            if masks[k].count_ones() < COARSEN_AT {
                (a.hot, a.level) = (0, 0);
            } else if a.hot + 1 < COARSEN_STREAK {
                a.hot += 1;
            } else {
                let level = a.level.saturating_add(1).min(MAX_LEVEL);
                a = Adapt { cool: COOLDOWN << (level - 1), level, ..Adapt::default() };
            }
        } else if a.cool > 0 {
            a.cool -= 1;
        } else if bulk[k] {
            a.strikes = 0;
        } else {
            a.strikes += 1;
            if a.strikes >= SPLIT_AFTER {
                a = Adapt { fine: true, level: a.level, ..Adapt::default() };
            }
        }
        let keep = a.fine || a.strikes > 0 || a.cool > 0 || a.level > 0;
        if keep && known.is_none() && g.adapt.len() >= MAX_ADAPT {
            // Pages only on their way to being tried give way first.
            g.adapt.retain(|_, a| a.fine || a.cool > 0 || a.level > 0);
            if g.adapt.len() >= MAX_ADAPT {
                continue;
            }
        }
        if keep {
            g.adapt.insert(page, a);
        } else {
            g.adapt.remove(&page);
        }
    }
}

/// Guarded-unit writes taken so far (the benchmark's fault count).
pub(crate) fn faults() -> u64 {
    FAULTS.load(Ordering::Relaxed)
}

/// What `tests/watch_page_bench.rs` needs of the tracker (not a runtime
/// interface).
#[doc(hidden)]
pub mod probe {
    /// Guarded writes the fault handler has taken in this process.
    pub fn faults() -> u64 {
        super::faults()
    }

    /// A tracker over `[start, start + len)` of write-watched memory.
    pub struct Probe(super::Tracked);

    impl Probe {
        /// Tracks the range; `None` if it is not the runtime's memory.
        pub fn new(start: usize, len: usize) -> Option<Probe> {
            super::track(start, len, true).map(Probe)
        }

        /// Takes the changed parts of `[from, to)`: the byte runs to copy.
        pub fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
            self.0.take(from, to)
        }
    }
}

/// Adds the time since it was made to a counter when dropped (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) struct Timed(pub(crate) std::time::Instant, pub(crate) crate::copystat::C);

#[cfg(feature = "diagnostics")]
impl Drop for Timed {
    fn drop(&mut self) {
        let c = std::mem::replace(&mut self.1, crate::copystat::C::Submissions);
        crate::copystat::add(c, self.0.elapsed().as_micros() as u64);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    pub(crate) const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// A write-watched allocation of `pages` pages (as the runtime's pools),
    /// on a 64 KiB boundary (the allocation granularity).
    pub(crate) fn pool(pages: usize) -> usize {
        // SAFETY: a fresh allocation, freed by the test.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(p != 0 && p.is_multiple_of(PAGE));
        p
    }

    pub(crate) fn free(p: usize) {
        // SAFETY: an allocation of ours.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Everything is changed at first; after taking, only what is written
    /// (by faults, or reported) is, and every tracker of a page sees it.
    #[test]
    fn writes_mark_every_tracker_of_their_page() {
        let p = pool(4);
        let a = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("tracked");
        assert!(!a.clean() && !b.clean(), "changed at first");
        assert_eq!(a.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)]);
        assert!(a.clean() && !b.clean());
        assert_eq!(b.take(p, p + 4 * PAGE), [(p + PAGE, p + 3 * PAGE)]);
        assert!(a.take(p, p + 4 * PAGE).is_empty() && b.take(p, p + 4 * PAGE).is_empty());
        assert!(a.clean() && b.clean());
        // SAFETY: committed pages of ours, now read-only: the handler opens
        // the block; the second write needs no fault.
        unsafe {
            ((p + PAGE + 8) as *mut u8).write_volatile(1);
            ((p + PAGE + 9) as *mut u8).write_volatile(2);
        }
        assert!(!a.clean() && !b.clean(), "a write is seen by every tracker");
        // The page, or the blocks of it written (a page the adaptive guard
        // found sparse is guarded in blocks): the guard decides.
        let in_page = |runs: Vec<(usize, usize)>, written: &[usize]| {
            if adaptive() == Adaptive::Off {
                assert_eq!(runs, [(p + PAGE, p + 2 * PAGE)]);
                return;
            }
            assert!(runs.iter().all(|&(a, b)| p + PAGE <= a && a < b && b <= p + 2 * PAGE), "{runs:x?}");
            assert!(written.iter().all(|&w| runs.iter().any(|&(a, b)| a <= w && w < b)), "{runs:x?}");
        };
        in_page(a.take(p, p + 4 * PAGE), &[p + PAGE + 8, p + PAGE + 9]);
        assert!(a.clean());
        // `a` guarded it again; `b` still has it changed.
        assert!(b.changed(p / PAGE + 1));
        in_page(b.take(p, p + 4 * PAGE), &[p + PAGE + 8, p + PAGE + 9]);
        // SAFETY: as above: a fault again, for both.
        unsafe { ((p + PAGE + 10) as *mut u8).write_volatile(3) };
        assert!(a.changed(p / PAGE + 1) && b.changed(p / PAGE + 1));
        in_page(a.take(p, p + 4 * PAGE), &[p + PAGE + 10]);
        drop(writing(p + 3 * PAGE + 5, 1));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + 3 * PAGE, p + 4 * PAGE)]);
        title_memory_remapped(p, PAGE);
        assert!(a.changed(p / PAGE) && !a.changed(p / PAGE + 1));
        drop((a, b));
        free(p);
    }

    /// A range running from free memory over another allocation into a pool
    /// (a 4 MiB window of memory outside buffers) tracks the pool's pages
    /// and leaves the other allocation alone: taking guards the pool only.
    #[test]
    fn a_range_over_foreign_memory_guards_only_the_runtimes() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
        const WINDOW: usize = 4 << 20;
        // In a free 4 MiB-aligned window: plain committed memory (as the
        // process heap's) 1 MiB in, a pool 2 MiB in. Other tests allocate
        // meanwhile, so a window taken under our feet is tried again.
        let (base, foreign, pool) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations in the window it left free, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * WINDOW, MEM_RESERVE, PAGE_READWRITE) as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let base = p.next_multiple_of(WINDOW);
                    let at = |offset: usize, kind: u32| {
                        VirtualAlloc((base + offset) as *const _, PAGE, MEM_RESERVE | MEM_COMMIT | kind, PAGE_READWRITE) as usize
                    };
                    let (foreign, pool) = (at(1 << 20, 0), at(2 << 20, MEM_WRITE_WATCH));
                    if p != 0 && foreign == base + (1 << 20) && pool == base + (2 << 20) {
                        return Some((base, foreign, pool));
                    }
                    [foreign, pool].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("a free window");
        let t = track(base, WINDOW, true).expect("the pool is tracked");
        let taken = t.take(base, base + WINDOW);
        assert!(taken.iter().any(|&(a, b)| a <= pool && pool + PAGE <= b), "{taken:x?}");
        assert!(!taken.iter().any(|&(a, b)| a < foreign + PAGE && foreign < b), "{taken:x?}");
        let protection = |p: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        assert_eq!(protection(pool), PAGE_READONLY, "the pool is guarded");
        assert_eq!(protection(foreign), PAGE_READWRITE, "the other allocation is not");
        drop(t);
        free(foreign);
        free(pool);
    }

    /// A tracker's dirty bit goes back when it goes, and the next tracker
    /// starts dirty on it (everything changed at first).
    #[test]
    fn a_new_tracker_starts_dirty_on_a_bit_given_back() {
        let p = pool(1);
        let a = track(p, PAGE, true).expect("tracked");
        assert_eq!(a.take(p, p + PAGE).len(), 1);
        assert!(a.clean() && clean_bit(a.bit()));
        drop(a);
        let b = track(p, PAGE, true).expect("tracked");
        assert!(!b.clean() && !clean_bit(b.bit()));
        assert!(!clean_bit(None), "no bit: never clean");
        drop(b);
        free(p);
    }

    /// A page with nothing mapped is taken as zeros: `take_split` lists it
    /// apart from the pages to copy.
    #[test]
    fn unmapped_pages_are_taken_apart() {
        // SAFETY: a fresh write-watched reservation of two pages, the first
        // committed; freed below.
        let p = unsafe {
            let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert_ne!(p, 0);
            assert_ne!(VirtualAlloc(p as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, 0);
            p
        };
        let t = track(p, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take_split(p, p + 2 * PAGE), (vec![(p, p + PAGE)], vec![(p + PAGE, p + 2 * PAGE)]));
        assert!(t.take(p, p + 2 * PAGE).is_empty(), "both taken");
        drop(t);
        free(p);
    }

    /// A page only partly in the range asked is copied in part and stays
    /// changed; edge pages count whole when the tracked part is covered.
    #[test]
    fn partial_pages_stay_changed() {
        let p = pool(3);
        let t = track(p + 100, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take(p + 100, p + PAGE + 10), [(p + 100, p + PAGE + 10)]);
        assert!(!t.changed(p / PAGE) && t.changed(p / PAGE + 1));
        assert!(!t.clean(), "a page taken in part stays changed");
        assert_eq!(t.take(p, p + 3 * PAGE), [(p + PAGE, p + 2 * PAGE + 100)]);
        assert!(t.take(p, p + 3 * PAGE).is_empty());
        assert!(t.clean());
        drop(t);
        free(p);
    }

    /// Pages of the ranges armed keep their bytes from before the first
    /// write after they were taken, whichever overlapping ranges armed
    /// them; a page unarmed keeps none until it is armed again, and none
    /// does once the tracker is disarmed.
    #[test]
    fn armed_ranges_keep_their_pages_bytes_from_before_the_first_write() {
        let p = pool(4);
        let t = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let all = || t.take(p, p + 4 * PAGE);
        // SAFETY: (every write below) a byte of our pool; a guarded page
        // faults into the handler, which saves it first where it is armed.
        let write = |page: usize, value: u8| unsafe { ((p + page * PAGE + 8) as *mut u8).write_volatile(value) };
        let saved = |page: usize| t.saved(p / PAGE + page).map(|bytes| bytes[8]);
        all();
        write(0, 1);
        assert_eq!(saved(0), None, "nothing armed yet");
        all();
        // Bytes 100 of page 0 to 1 of page 2: pages 0 to 2, page 3 not.
        t.arm(p + 100, p + 2 * PAGE + 1);
        t.arm(p + PAGE, p + 2 * PAGE);
        t.arm(p + PAGE + 5, p + 2 * PAGE + 1);
        t.unarm(p / PAGE + 1);
        for page in 0..4 {
            write(page, 2);
        }
        assert_eq!([saved(0), saved(1), saved(2), saved(3)], [Some(1), None, Some(0), None]);
        assert_eq!(saved(0), None, "handed out once");
        all();
        // Armed again by a range holding it.
        t.arm(p + PAGE, p + 2 * PAGE);
        write(1, 3);
        write(1, 4);
        assert_eq!(saved(1), Some(2), "from before the first write");
        t.disarm();
        all();
        write(2, 5);
        assert_eq!(saved(2), None, "disarmed");
        drop(t);
        free(p);
    }

    /// Runs armed that touch or overlap merge into one, so a page's check
    /// stays a search however many sub-ranges are armed; pages unarmed in
    /// them stay unarmed until a range holding them is armed again.
    #[test]
    fn adjacent_and_overlapping_armed_runs_coalesce() {
        let mut s = Saved::default();
        // Adjacent: [2k, 2k + 2) end to end, in order and out of it.
        for k in 0..200 {
            s.arm(2 * k, 2 * k + 2);
        }
        assert_eq!(s.armed, [(0, 400)]);
        let mut s = Saved::default();
        for k in (0..200).rev() {
            s.arm(2 * k, 2 * k + 2);
        }
        assert_eq!(s.armed, [(0, 400)]);
        // Overlapping, nested and disjoint.
        let mut s = Saved::default();
        s.arm(10, 20);
        s.arm(15, 25);
        assert_eq!(s.armed, [(10, 25)]);
        s.arm(12, 14);
        assert_eq!(s.armed, [(10, 25)], "nested");
        s.arm(40, 50);
        s.arm(0, 5);
        assert_eq!(s.armed, [(0, 5), (10, 25), (40, 50)], "disjoint, sorted");
        s.arm(5, 10);
        assert_eq!(s.armed, [(0, 25), (40, 50)], "touching both sides");
        s.arm(30, 35);
        s.arm(20, 45);
        assert_eq!(s.armed, [(0, 50)], "spanning several");
        s.arm(60, 70);
        s.arm(55, 55);
        assert_eq!(s.armed, [(0, 50), (60, 70)], "an empty run arms nothing");
        assert!(s.armed(0) && s.armed(49) && !s.armed(50) && !s.armed(59));
        assert!(s.armed(60) && s.armed(69) && !s.armed(70) && !s.armed(1000));
        // Unarmed pages stay out of a merged run until armed again.
        s.unarmed.insert(45);
        s.unarmed.insert(65);
        s.arm(50, 60);
        assert_eq!(s.armed, [(0, 70)]);
        assert!(!s.armed(45) && !s.armed(65) && s.armed(55));
        s.arm(44, 46);
        assert!(s.armed(45) && !s.armed(65));
        s.arm(0, 70);
        assert!(s.armed(65) && s.unarmed.is_empty());
    }

    /// Plain committed memory (the C heap) is not tracked; reserved memory
    /// is, reads as taken, and changes when the runtime maps it.
    #[test]
    fn heap_memory_is_not_tracked_and_placeholders_wait_for_mappings() {
        let plain = vec![0u8; 2 * PAGE];
        assert!(track(plain.as_ptr() as usize, plain.len(), true).is_none());
        // SAFETY: a reservation of ours, freed below.
        let r = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(r, 0);
        let t = track(r, 2 * PAGE, true).expect("reserved memory is tracked");
        assert_eq!(t.take(r, r + 2 * PAGE).len(), 1, "copied once (as zeros)");
        assert!(t.take(r, r + 2 * PAGE).is_empty());
        title_memory_remapped(r, PAGE);
        assert_eq!(t.take(r, r + 2 * PAGE), [(r, r + PAGE)]);
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(r as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as changed.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * PAGE) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        assert_ne!(view, 0);
        assert!(track(view, 2 * PAGE, false).is_none(), "views only where asked");
        let t = track(view, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + 2 * PAGE)]); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(!read(&mut file), "the kernel does not fault into our handler");
        let write = writing(view + 100, 13);
        // A tracker taking the page meanwhile leaves it open.
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        assert!(read(&mut file));
        drop(write);
        // SAFETY: the bytes just read.
        assert_eq!(unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) }, b"from the disk");
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        drop(t);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
    }

    /// `pages` pages of a fresh pagefile section mapped twice (as the
    /// title's pool view and tiled heap show the same physical pages),
    /// reported as the runtime does when it maps them.
    pub(crate) fn twin_views(pages: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
        let len = pages * PAGE;
        // SAFETY: a pagefile section mapped read-write twice; the test
        // keeps both views.
        let (a, b) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
            )
        };
        assert!(a != 0 && b != 0);
        for k in (0..len).step_by(PAGE) {
            title_memory_aliased(b + k, &[a + k]);
        }
        (a, b)
    }

    /// A write through another mapping of the same pages marks the tracker
    /// (the guard there faults, the runtime says where else it is mapped);
    /// so does a write the runtime reports at the other mapping.
    #[test]
    fn writes_through_another_mapping_mark_the_tracker() {
        let (a, b) = twin_views(2);
        let t = track(a, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        // SAFETY: the second view of the pages, guarded by the take.
        unsafe { ((b + PAGE + 4) as *mut u32).write_volatile(7) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        // SAFETY: the tracked view, which shows the write.
        assert_eq!(unsafe { ((a + PAGE + 4) as *const u32).read_volatile() }, 7);
        drop(writing(b, 8));
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
        assert!(t.take(a, a + 2 * PAGE).is_empty());
        // A third mapping made later starts guarded, so its writes count.
        let (c, _) = twin_views(1);
        title_memory_aliased(c, &[a]);
        // SAFETY: a view of ours (another section: only the tracking
        // takes it for `a`'s pages here).
        unsafe { (c as *mut u32).write_volatile(1) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
    }

    /// A tracker of one mapping going away leaves the guard its page shares
    /// with a tracker of another mapping, so a write there still counts (it
    /// was opened, and the pages it went unseen in stayed clean).
    #[test]
    fn a_tracker_dropped_on_one_mapping_leaves_the_other_guarded() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        let u = track(b, PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert_eq!(u.take(b, b + PAGE), [(b, b + PAGE)]);
        drop(u);
        // SAFETY: the second view, guarded for `t`'s page too.
        unsafe { ((b + 4) as *mut u32).write_volatile(7) };
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
    }

    /// A retake has every copy of the memory, and of its other mappings,
    /// take it again, and leaves it guarded: a later write still counts.
    #[test]
    fn a_retake_marks_the_copies_and_keeps_the_guard() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
        let protection = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        let (a, b) = twin_views(2);
        let t = track_copy(a, 2 * PAGE, true).expect("views are tracked");
        let u = track_copy(b, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        retake(a + PAGE + 16, 32);
        // Marked in both copies, the second mapping's too, still guarded.
        assert!(!t.clean() && !u.clean());
        assert!(t.changed((a + PAGE) / PAGE) && u.changed((b + PAGE) / PAGE));
        assert!(!t.changed(a / PAGE));
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        assert_eq!(protection(b + PAGE), PAGE_READONLY);
        // Taken again (the copies re-copy that page), then guarded and clean.
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        // SAFETY: the second view, guarded all along.
        unsafe { ((b + PAGE + 8) as *mut u32).write_volatile(3) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        // A retake while marked and guarded, then a drop: nothing breaks.
        retake(a, 2 * PAGE);
        drop(u);
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert!(t.clean());
    }

    /// A retake marks host buffer copies holding the memory, not other
    /// trackers of it (a texture's staging): shaders' writes reach only the
    /// copies. A title write still marks both.
    #[test]
    fn a_retake_marks_buffer_copies_alone() {
        let p = pool(2);
        let copy = track_copy(p, 2 * PAGE, true).expect("pool memory is tracked");
        let texture = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert_eq!(texture.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        retake(p + PAGE, 16);
        assert!(copy.changed(p / PAGE + 1), "the copy takes it again");
        assert!(!texture.changed(p / PAGE + 1) && texture.clean(), "the texture's tracker is left alone");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        // SAFETY: a page of our pool, guarded: the handler opens it.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(1) };
        assert!(copy.changed(p / PAGE + 1) && texture.changed(p / PAGE + 1), "a title write marks both");
    }

    /// A write under way on another mapping of a page keeps the page open
    /// there, so taking the page (or marking it taken) through its tracked
    /// mapping must leave it changed and keep what was saved of it; aliasing
    /// a busy mapping to a guarded one must mark the guarded page changed.
    #[test]
    fn a_busy_alias_leaves_the_page_changed_and_keeps_saved_bytes() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        t.arm(a, a + PAGE);
        let write = writing(b, 16);
        assert!(t.changed(a / PAGE));
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(t.changed(a / PAGE), "take must leave the page changed");
        t.taken(&[a / PAGE]);
        assert!(t.changed(a / PAGE), "taken must leave the page changed");
        // SAFETY: the second view of the page, kept open by `write`.
        unsafe { (b as *mut u32).write_volatile(0x1234) };
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        drop(write);
        let saved = t.saved(a / PAGE).expect("saved bytes survive");
        assert_eq!(&saved[..4], &[0, 0, 0, 0]);
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(t.take(a, a + PAGE).is_empty(), "taken once the write ended");
        let (c, _) = twin_views(1);
        let busy_c = writing(c, 16);
        title_memory_aliased(c, &[a]);
        assert!(
            t.changed(a / PAGE),
            "aliasing a busy page marks the tracked one"
        );
        drop(busy_c);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        drop(writing(top, PAGE));
        title_memory_remapped(top, usize::MAX);
    }

    fn protection(p: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        info.Protect
    }

    /// Guards the pages of `[p, p + pages * PAGE)` in blocks, as the adaptive
    /// guard does once it has seen sparse writes (the pages are guarded
    /// already: all blocks read-only).
    fn split(p: usize, pages: usize) {
        let mut g = guards();
        for k in 0..pages {
            assert!(g.protected.contains(&(p / PAGE + k)), "guard the pages first");
            g.adapt.insert(p / PAGE + k, Adapt { fine: true, ..Adapt::default() });
        }
    }

    /// A finely guarded page opens the block written alone, the take copies
    /// the blocks written and guards the page again, and every tracker of the
    /// page sees the same blocks.
    #[test]
    fn a_finely_guarded_page_opens_and_copies_one_block_at_a_time() {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
        let p = pool(2);
        let a = track(p, 2 * PAGE, true).expect("tracked");
        let b = track(p, PAGE, true).expect("tracked");
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert_eq!(b.take(p, p + PAGE), [(p, p + PAGE)]);
        split(p, 2);
        // SAFETY: committed pages of ours, read-only: the handler opens one block.
        unsafe { ((p + 5 * SUB + 7) as *mut u8).write_volatile(1) };
        assert_eq!((protection(p + 5 * SUB), protection(p + 4 * SUB), protection(p + 6 * SUB)), (PAGE_READWRITE, PAGE_READONLY, PAGE_READONLY));
        // SAFETY: as above; a second block, in the same page.
        unsafe { ((p + 9 * SUB) as *mut u8).write_volatile(2) };
        assert!(a.changed(p / PAGE) && b.changed(p / PAGE) && !a.changed(p / PAGE + 1));
        let blocks = [(p + 5 * SUB, p + 6 * SUB), (p + 9 * SUB, p + 10 * SUB)];
        assert_eq!(b.take(p, p + PAGE), blocks);
        // `b` guarded the page again, whole; `a` still has the blocks.
        assert!((0..SUBS).all(|k| protection(p + k * SUB) == PAGE_READONLY));
        assert_eq!(a.take(p, p + 2 * PAGE), blocks);
        assert!(a.clean() && b.clean());
        // The page is still in blocks, and the second page is untouched.
        // SAFETY: as above.
        unsafe { ((p + 5 * SUB) as *mut u8).write_volatile(3) };
        assert_eq!(a.take(p, p + 2 * PAGE), [(p + 5 * SUB, p + 6 * SUB)]);
        assert!(guards().adapt.get(&(p / PAGE)).is_some_and(|x| x.fine && x.open == 0));
        // A write the guards do not see opens the whole page and marks all of it.
        drop(writing(p + 3, 1));
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        // A range cut inside a page copies the blocks written there, and the
        // page stays changed for the rest. (A whole-page change makes a page
        // whole again under the adaptive policy: in blocks again.)
        split(p, 1);
        // SAFETY: as above.
        unsafe {
            ((p + 2 * SUB) as *mut u8).write_volatile(4);
            ((p + 12 * SUB) as *mut u8).write_volatile(5);
        }
        assert_eq!(a.take(p, p + 8 * SUB), [(p + 2 * SUB, p + 3 * SUB)]);
        assert!(a.changed(p / PAGE));
        assert_eq!(a.take(p + 8 * SUB, p + 2 * PAGE), [(p + 12 * SUB, p + 13 * SUB)]);
        drop((a, b));
        assert!(!guards().adapt.contains_key(&(p / PAGE)), "a page nobody holds is forgotten");
        free(p);
    }

    /// Whichever way pages are guarded, a copy that takes what changed holds
    /// what title memory holds: random writes (and writes the guards do not
    /// see), partial takes, and two trackers over overlapping memory.
    #[test]
    fn copies_stay_equal_to_memory_through_blocks_and_partial_takes() {
        const PAGES: usize = 8;
        let p = pool(PAGES);
        let memory = |from: usize, to: usize| {
            // SAFETY: committed memory of ours (reads are allowed when guarded).
            unsafe { std::slice::from_raw_parts(from as *const u8, to - from) }
        };
        let trackers = [(0, PAGES), (2, 4)].map(|(first, n)| {
            (p + first * PAGE, p + (first + n) * PAGE, track(p + first * PAGE, n * PAGE, true).expect("tracked"))
        });
        let mut copies: Vec<Vec<u8>> = trackers.iter().map(|&(a, b, _)| vec![0u8; b - a]).collect();
        let take = |k: usize, copies: &mut Vec<Vec<u8>>, from: usize, to: usize| {
            let (start, _, t) = &trackers[k];
            for (a, b) in t.take(from, to) {
                copies[k][a - start..b - start].copy_from_slice(memory(a, b));
            }
            let (from, to) = (from.max(*start), to.min(trackers[k].1));
            if from < to {
                assert!(memory(from, to) == &copies[k][from - start..to - start], "tracker {k} lost a write in {from:#x}..{to:#x}");
            }
        };
        for k in 0..2 {
            take(k, &mut copies, p, p + PAGES * PAGE);
        }
        // Every page in blocks from here, whatever the adaptive state says.
        split(p, PAGES);
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for round in 0..400 {
            for _ in 0..1 + next() % 6 {
                let at = p + next() as usize % (PAGES * PAGE);
                if next() % 16 == 0 {
                    let n = 1 + next() as usize % (2 * PAGE);
                    let n = n.min(p + PAGES * PAGE - at);
                    let _writing = writing(at, n);
                    // SAFETY: the pages are open while it lives.
                    unsafe { std::ptr::write_bytes(at as *mut u8, round as u8 | 1, n) };
                } else {
                    // SAFETY: committed pages of ours; the handler opens the block.
                    unsafe { (at as *mut u8).write_volatile(round as u8 | 1) };
                }
            }
            let (x, y) = (next() as usize % (PAGES * PAGE), next() as usize % (PAGES * PAGE));
            let k = (next() % 2) as usize;
            take(k, &mut copies, p + x.min(y), p + x.max(y) + 1);
        }
        for (k, (_, _, tracker)) in trackers.iter().enumerate() {
            take(k, &mut copies, p, p + PAGES * PAGE);
            assert!(tracker.clean(), "tracker {k} holds nothing changed after a full take");
        }
        drop(trackers);
        free(p);
    }

    /// The runs of the blocks of a page, cut to the range taken.
    #[test]
    fn blocks_are_listed_as_runs_cut_to_the_range() {
        let page = 3;
        let at = |k: usize| page * PAGE + k * SUB;
        let runs = |mask: u16, from: usize, to: usize| {
            let mut runs = Vec::new();
            push_blocks(&mut runs, page, mask, from, to);
            runs
        };
        assert_eq!(runs(FULL, 0, usize::MAX), [(at(0), at(SUBS))]);
        assert_eq!(runs(0b0000_0000_0010_0101, 0, usize::MAX), [(at(0), at(1)), (at(2), at(3)), (at(5), at(6))]);
        assert_eq!(runs(0b0001_1100_0000_0001, 0, usize::MAX), [(at(0), at(1)), (at(10), at(13))]);
        assert_eq!(runs(0b1000_0000_0000_0001, 0, usize::MAX), [(at(0), at(1)), (at(15), at(16))]);
        // Cut inside the blocks, and past them.
        assert_eq!(runs(0b0110, at(1) + 100, at(2) + 100), [(at(1) + 100, at(2) + 100)]);
        assert_eq!(runs(0b0110, at(3), at(8)), []);
        assert_eq!(runs(FULL, at(2), at(4)), [(at(2), at(4))]);
        // Joined with what precedes.
        let mut joined = vec![(at(0) - SUB, at(0))];
        push_blocks(&mut joined, page, 0b11, 0, usize::MAX);
        assert_eq!(joined, [(at(0) - SUB, at(2))]);
    }

    /// A tracker's pages are whole until blocks are marked; a whole mark
    /// covers earlier blocks, blocks add up, and taking forgets them.
    #[test]
    fn a_trackers_pages_keep_which_blocks_changed() {
        let mut pages = Pages::whole([1, 2]);
        assert_eq!((pages.mask(1), pages.mask(7)), (FULL, FULL));
        assert!(pages.mark(5, 0b100), "a first mark says so");
        assert!(!pages.mark(5, 0b001));
        assert_eq!(pages.mask(5), 0b101);
        assert!(!pages.mark(1, 0b10), "a whole page stays whole");
        assert_eq!(pages.mask(1), FULL);
        assert!(!pages.mark(5, FULL));
        assert_eq!(pages.mask(5), FULL);
        assert!(pages.mark(6, 0b1));
        assert!(pages.remove(&6) && !pages.contains(&6) && pages.mask(6) == FULL, "a taken page's blocks are forgotten");
        assert!(pages.mark(6, 0b10) && pages.mask(6) == 0b10);
        assert_eq!(pages.range(0..6).collect::<Vec<_>>(), [1, 2, 5]);
    }

    /// The adaptive policy: pages found changed twice and not in a long run
    /// are tried in blocks, go whole when a try finds four blocks written
    /// (and are left alone for longer each time), and stay in blocks when it
    /// finds fewer. Pages showing memory elsewhere are never in blocks.
    #[test]
    fn the_adaptive_policy_tries_blocks_and_backs_off() {
        let mut g = Guards::new();
        let take = |g: &mut Guards, pages: &[usize], masks: &[u16]| {
            g.protected.extend(pages);
            adapt_taken(g, pages, masks, pages, &[], Adaptive::On);
        };
        let fine = |g: &Guards, page: usize| g.adapt.get(&page).is_some_and(|a| a.fine);
        // One take is not enough; the second tries blocks.
        take(&mut g, &[10], &[FULL]);
        assert!(!fine(&g, 10));
        take(&mut g, &[10], &[FULL]);
        assert!(fine(&g, 10));
        // Three blocks: sparse enough to stay; four: dense, whole for 8 takes.
        take(&mut g, &[10], &[0b111]);
        assert!(fine(&g, 10));
        take(&mut g, &[10], &[0b1111]);
        assert!(fine(&g, 10), "once by chance");
        take(&mut g, &[10], &[0b1]);
        take(&mut g, &[10], &[0b1111]);
        assert!(fine(&g, 10), "not in a row");
        take(&mut g, &[10], &[0b1111]);
        assert!(!fine(&g, 10) && g.adapt[&10].cool == COOLDOWN && g.adapt[&10].level == 1);
        for _ in 0..COOLDOWN {
            take(&mut g, &[10], &[FULL]);
            assert!(!fine(&g, 10));
        }
        assert_eq!(g.adapt[&10].cool, 0);
        take(&mut g, &[10], &[FULL]);
        take(&mut g, &[10], &[FULL]);
        assert!(fine(&g, 10), "tried again");
        take(&mut g, &[10], &[FULL]);
        take(&mut g, &[10], &[FULL]);
        assert!(g.adapt[&10].cool == 2 * COOLDOWN && g.adapt[&10].level == 2, "twice the wait");
        // A sparse try resets the backoff.
        for _ in 0..2 * COOLDOWN + 2 {
            take(&mut g, &[10], &[FULL]);
        }
        assert!(fine(&g, 10));
        take(&mut g, &[10], &[0b1]);
        assert!(fine(&g, 10) && g.adapt[&10].level == 0);
        // A long run of changed pages is a bulk writer's: never tried.
        let run: Vec<usize> = (100..100 + LONG_RUN).collect();
        for _ in 0..4 {
            take(&mut g, &run, &vec![FULL; run.len()]);
        }
        assert!(run.iter().all(|p| !g.adapt.contains_key(p)));
        let short: Vec<usize> = (200..200 + LONG_RUN - 1).collect();
        for _ in 0..2 {
            take(&mut g, &short, &vec![FULL; short.len()]);
        }
        assert!(short.iter().all(|&p| fine(&g, p)));
        // Aliased pages stay whole.
        g.alias_of.insert(300, vec![400]);
        for _ in 0..4 {
            take(&mut g, &[300], &[FULL]);
        }
        assert!(!g.adapt.contains_key(&300));
        // Pages with nothing mapped are not tried.
        g.protected.insert(500);
        for _ in 0..4 {
            adapt_taken(&mut g, &[500], &[FULL], &[500], &[500], Adaptive::On);
        }
        assert!(!g.adapt.contains_key(&500));
        // `fine` is blocks always, with no policy.
        let mut g = Guards::new();
        g.protected.insert(1);
        adapt_taken(&mut g, &[1], &[FULL], &[1], &[], Adaptive::Fine);
        assert!(g.adapt[&1].fine);
        adapt_taken(&mut g, &[1], &[FULL], &[1], &[], Adaptive::Fine);
        assert!(g.adapt[&1].fine);
    }

    /// The adaptive state is bounded: pages on their way to a try give way,
    /// and pages in blocks keep their place.
    #[test]
    fn the_adaptive_state_is_bounded() {
        let mut g = Guards::new();
        let pages: Vec<usize> = (0..MAX_ADAPT + 10).map(|k| 2 * k).collect();
        g.protected.extend(&pages);
        let masks = vec![FULL; pages.len()];
        for _ in 0..3 {
            adapt_taken(&mut g, &pages, &masks, &pages, &[], Adaptive::On);
            assert!(g.adapt.len() <= MAX_ADAPT);
        }
        let mut g = Guards::new();
        g.protected.extend(&pages);
        adapt_taken(&mut g, &pages, &masks, &pages, &[], Adaptive::Fine);
        assert_eq!(g.adapt.len(), MAX_ADAPT);
        assert!(g.adapt.values().all(|a| a.fine));
        assert!(!g.adapt.contains_key(&(2 * (MAX_ADAPT + 5))), "no room: whole");
    }

    /// A page in blocks goes whole when the runtime maps it elsewhere: its
    /// open blocks are guarded again, and the mapping is guarded with it.
    #[test]
    fn a_page_shown_elsewhere_is_guarded_whole() {
        use windows_sys::Win32::System::Memory::PAGE_READONLY;
        let p = pool(2);
        let t = track(p, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        split(p, 1);
        // SAFETY: committed pages of ours, read-only: the handler opens one block.
        unsafe { ((p + 3 * SUB) as *mut u8).write_volatile(1) };
        title_memory_aliased(p, &[p + PAGE]);
        assert!(!guards().adapt.contains_key(&(p / PAGE)));
        assert!((0..SUBS).all(|k| protection(p + k * SUB) == PAGE_READONLY));
        assert!(t.changed(p / PAGE));
        drop(t);
        title_memory_remapped(p, 2 * PAGE);
        free(p);
    }
}
