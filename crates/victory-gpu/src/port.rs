use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(windows)]
use windows_sys::Win32::System::SystemInformation as sysinfo;

const K64: u64 = 64 << 10;
const LOW: u64 = 1 << 40;
/// One raw buffer view can name at most 512 MiB (`raw_pair_at`), and that is
/// also the whole in-place budget.
const TOTAL: u64 = 512 << 20;

#[cfg(test)]
std::thread_local! {
    static PORT_CONSTANTS_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn low_for(ram: Option<u64>, vram_mb: Option<f64>) -> bool {
    ram.is_none_or(|bytes| bytes <= 16 << 30) || vram_mb.is_none_or(|mb| mb <= 8.0 * 1024.0)
}

fn low_host() -> bool {
    #[cfg(windows)]
    {
        // SAFETY: `status` is a POD structure; `dwLength` is set before use.
        let mut status: sysinfo::MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = size_of_val(&status) as u32;
        // SAFETY: `status` is initialized with the length the API requires.
        let ram =
            (unsafe { sysinfo::GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.ullTotalPhys);
        let vram = crate::host::video_memory().map(|memory| memory[0].1);
        low_for(ram, vram)
    }
    #[cfg(not(windows))]
    {
        low_for(None, None)
    }
}

pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = PORT_CONSTANTS_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1") && !low_host()
    })
}

pub(crate) fn wanted(at: u64, len: u64) -> bool {
    on() && len > 0 && at.checked_add(len).is_some_and(|end| end <= LOW)
}

static RESERVED: AtomicU64 = AtomicU64::new(0);

/// Reserves room in the in-place budget for a section the title is about to
/// commit whole. Off, or on a low-memory host, this leaves the host's page
/// commit policy untouched.
pub fn reserve_section(bytes: u64) -> bool {
    if !on() || bytes == 0 || bytes > TOTAL || !bytes.is_multiple_of(K64) {
        return false;
    }
    loop {
        let used = RESERVED.load(Ordering::Relaxed);
        if used.checked_add(bytes).is_none_or(|next| next > TOTAL) {
            return false;
        }
        if RESERVED
            .compare_exchange(used, used + bytes, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            return true;
        }
    }
}

/// Gives back a reservation when section creation fails.
pub fn release_section(bytes: u64) {
    let _ = RESERVED.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |used| {
        Some(used.saturating_sub(bytes))
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub(crate) at: usize,
    pub(crate) len: usize,
    pub(crate) section: usize,
    /// Distinct even if the runtime closes one section and reuses its handle.
    pub(crate) section_id: u64,
    pub(crate) section_size: u64,
    pub(crate) offset: u64,
}

struct Section {
    id: u64,
    bytes: u64,
    committed: bool,
    reserved: bool,
}

#[derive(Default)]
struct Views {
    sections: BTreeMap<usize, Section>,
    views: BTreeMap<usize, (usize, usize, u64)>,
}

static VIEWS: RwLock<Views> = RwLock::new(Views {
    sections: BTreeMap::new(),
    views: BTreeMap::new(),
});
static GENERATION: AtomicU64 = AtomicU64::new(0);
static SECTION_ID: AtomicU64 = AtomicU64::new(1);

fn changed() {
    GENERATION.fetch_add(1, Ordering::Release);
}

/// A bump whenever a section or a mapped view came or went, so the page
/// tables know to rewrite even when no host copy changed.
pub fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

pub fn title_memory_section(section: usize, bytes: u64, committed: bool, reserved: bool) {
    if !on() {
        return;
    }
    let id = SECTION_ID.fetch_add(1, Ordering::Relaxed);
    let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    views.sections.insert(section, Section { id, bytes, committed, reserved });
    changed();
}

pub fn title_memory_section_gone(section: usize) {
    if !on() {
        return;
    }
    let gone = {
        let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
        let Some(s) = views.sections.remove(&section) else {
            return;
        };
        let before = views.views.len();
        views.views.retain(|_, (_, s, _)| *s != section);
        if s.reserved {
            let _ = RESERVED.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |used| {
                Some(used.saturating_sub(s.bytes))
            });
        }
        before != views.views.len()
    };
    crate::memory::section_gone(section);
    if gone {
        changed();
    }
}

pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    if !wanted(at as u64, len as u64) {
        return;
    }
    let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    views.views.insert(at, (len, section, offset));
    changed();
}

/// A remap can return only a subrange of a view. Keep the parts outside it
/// rather than dropping whole views: losing them would make their pages read
/// as missing (black materials) after an otherwise harmless remap.
pub fn title_memory_freeing(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    let hit: Vec<usize> = views
        .views
        .iter()
        .filter(|&(&base, &(bytes, _, _))| base < end && base.saturating_add(bytes) > at)
        .map(|(&base, _)| base)
        .collect();
    for base in &hit {
        let Some((bytes, section, offset)) = views.views.remove(base) else {
            continue;
        };
        let view_end = base.saturating_add(bytes);
        if *base < at {
            views.views.insert(*base, (at - *base, section, offset));
        }
        if view_end > end {
            views.views.insert(
                end,
                (view_end - end, section, offset.saturating_add((end - *base) as u64)),
            );
        }
    }
    if !hit.is_empty() {
        changed();
    }
}

/// Committed views the page table can name in place. Sections that were not
/// committed for this purpose, or views past the page table's address space,
/// keep using host copies.
pub fn views() -> Vec<View> {
    let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
    views
        .views
        .iter()
        .filter_map(|(&at, &(len, section, offset))| {
            let s = views.sections.get(&section)?;
            let end = (at as u64).checked_add(len as u64)?;
            // The page table names 64 KiB pages, and the heap is opened from
            // a whole-page mapped view; partial pages have no safe offset.
            if !s.committed
                || len == 0
                || at % K64 as usize != 0
                || len % K64 as usize != 0
                || offset % K64 != 0
                || end > LOW
                || offset.checked_add(len as u64)? > s.bytes
            {
                return None;
            }
            Some(View {
                at,
                len,
                section,
                section_id: s.id,
                section_size: s.bytes,
                offset,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reset() -> std::sync::MutexGuard<'static, ()> {
        let guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        PORT_CONSTANTS_IN_TEST.set(Some(true));
        RESERVED.store(0, Ordering::Relaxed);
        let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
        views.sections.clear();
        views.views.clear();
        drop(views);
        guard
    }

    #[test]
    fn caps_disable_low_hosts() {
        assert!(low_for(Some(8 << 30), Some(16.0 * 1024.0)));
        assert!(low_for(Some(64 << 30), Some(8.0 * 1024.0)));
        assert!(low_for(None, Some(16.0 * 1024.0)));
        assert!(!low_for(Some(64 << 30), Some(16.0 * 1024.0)));
        assert!(!low_for(Some((16 << 30) + 1), Some(8.0 * 1024.0 + 1.0)));
    }

    #[test]
    fn a_reservation_is_bounded_and_given_back() {
        let _guard = reset();
        assert!(reserve_section(TOTAL));
        assert!(!reserve_section(K64));
        release_section(TOTAL);
        assert!(reserve_section(K64));
        assert!(!reserve_section(TOTAL));
        release_section(K64);
        PORT_CONSTANTS_IN_TEST.set(Some(false));
        assert!(!reserve_section(K64));
        PORT_CONSTANTS_IN_TEST.set(None);
    }

    #[test]
    fn only_supported_graphics_memory_is_wanted_with_the_switch() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        PORT_CONSTANTS_IN_TEST.set(Some(false));
        assert!(!wanted(0x3431_0000, 0x1000));
        PORT_CONSTANTS_IN_TEST.set(Some(true));
        assert!(wanted(0x3431_0000, 0x1000));
        assert!(wanted(0xd_1234_0000, 0x1000));
        assert!(!wanted(LOW - 1, 2));
        assert!(!wanted(LOW, 0x1000));
        assert!(!wanted(0x3431_0000, 0));
        assert!(!wanted(u64::MAX, 2));
        PORT_CONSTANTS_IN_TEST.set(None);
    }

    #[test]
    fn views_survive_a_subrange_remap() {
        let _guard = reset();
        assert!(reserve_section(8 * K64));
        title_memory_section(77, 8 * K64, true, true);
        title_memory_view(0x1000_0000, 8 * K64 as usize, 77, 0);
        let id = views()[0].section_id;
        title_memory_freeing(0x1000_0000 + 2 * K64 as usize, 2 * K64 as usize);
        assert_eq!(
            views(),
            vec![
                View { at: 0x1000_0000, len: 2 * K64 as usize, section: 77, section_id: id, section_size: 8 * K64, offset: 0 },
                View { at: 0x1000_0000 + 4 * K64 as usize, len: 4 * K64 as usize, section: 77, section_id: id, section_size: 8 * K64, offset: 4 * K64 },
            ]
        );
        title_memory_section_gone(77);
        assert!(views().is_empty());
        assert_eq!(RESERVED.load(Ordering::Relaxed), 0, "closing a section gives its budget back");
        PORT_CONSTANTS_IN_TEST.set(None);
    }

    #[test]
    fn a_recycled_handle_and_partial_pages_are_not_reused() {
        let _guard = reset();
        title_memory_section(77, 8 * K64, true, false);
        title_memory_view(0x1000_0000, K64 as usize, 77, 0);
        let first = views()[0].section_id;
        title_memory_section_gone(77);

        title_memory_section(77, 8 * K64, true, false);
        title_memory_view(0x1000_0000, K64 as usize, 77, 0);
        assert_ne!(views()[0].section_id, first, "the old pair must not be reused");
        title_memory_section_gone(77);

        title_memory_section(78, 8 * K64, true, false);
        title_memory_view(0x1000_0010, K64 as usize, 78, 0);
        assert!(views().is_empty(), "partial pages have no safe section offset");
        title_memory_section_gone(78);
        PORT_CONSTANTS_IN_TEST.set(None);
    }

    #[test]
    fn hooks_are_inert_without_the_switch() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        PORT_CONSTANTS_IN_TEST.set(Some(false));
        RESERVED.store(K64, Ordering::Relaxed);
        {
            let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
            views.sections.clear();
            views.views.clear();
        }
        title_memory_section(77, 8 * K64, true, true);
        title_memory_view(0x1000_0000, 8 * K64 as usize, 77, 0);
        title_memory_freeing(0x1000_0000, K64 as usize);
        title_memory_section_gone(77);
        assert!(views().is_empty());
        assert_eq!(RESERVED.load(Ordering::Relaxed), K64);
        PORT_CONSTANTS_IN_TEST.set(None);
    }
}
