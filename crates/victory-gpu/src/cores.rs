//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// A processor set of group 0: its id, efficiency class and last-level cache
/// (the CCD on AMD Ryzen, the tile on Intel).
struct CpuSet {
    id: u32,
    efficiency: u8,
    cache: u8,
}

/// The system's processor sets of group 0.
fn cpu_sets() -> Vec<CpuSet> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push(CpuSet { id: set.Id, efficiency: set.EfficiencyClass, cache: set.LastLevelCacheIndex });
        }
        at += info.Size as usize;
    }
    sets
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[CpuSet]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.efficiency).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.efficiency == best).map(|c| c.id).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// Whether the calling thread is pinned to one last-level cache group
/// (`VICTORY_CCD_PIN=1`): on a dual-CCD Ryzen, the submitting thread and
/// those that work for it share one L3 instead of bouncing lines between two.
fn ccd_pin() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CCD_PIN").is_some_and(|v| v != "0"))
}

/// The CPU set ids of each last-level cache group, if there are at least two.
fn ccd_groups(sets: &[CpuSet]) -> Vec<Vec<u32>> {
    let mut caches: std::collections::BTreeMap<u8, Vec<u32>> = std::collections::BTreeMap::new();
    for s in sets {
        caches.entry(s.cache).or_default().push(s.id);
    }
    let groups: Vec<Vec<u32>> = caches.into_values().collect();
    if groups.len() < 2 { Vec::new() } else { groups }
}

/// Pins the calling thread to the last-level cache group (CCD) of the core
/// it is running on now.
pub(crate) fn pin_to_ccd(what: &str) {
    if !ccd_pin() {
        return;
    }
    static GROUPS: std::sync::OnceLock<Vec<Vec<u32>>> = std::sync::OnceLock::new();
    let groups = GROUPS.get_or_init(|| ccd_groups(&cpu_sets()));
    if groups.is_empty() {
        return;
    }
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    // SAFETY: queries which processor the calling thread last ran on.
    let current = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessorNumber() };
    // The CPU set id the system assigns is typically 256 + processor index.
    let current_id = 256 + current;
    let group = groups.iter().find(|g| g.contains(&current_id)).unwrap_or(&groups[0]);
    // SAFETY: our own thread and the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), group.as_ptr(), group.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be pinned to its CCD");
    } else {
        tracing::info!(what, ccd_cores = group.len(), ccds = groups.len(), "the thread is pinned to its CCD (VICTORY_CCD_PIN)");
    }
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

/// The priority our own threads that a frame waits for, and those they share
/// their work with, run at (`VICTORY_HELPER_PRIORITY=<n>`, a thread priority
/// from -2 to 2; not given: as made, normal, the submitting thread above
/// normal). A frame's timeline in the first gameplay area (run timeline,
/// 2026-11-26) had such threads woken and not running yet for 4-11 ms of its
/// chain: the listing threads up to 5.4 ms at a time, while the title's own
/// workers held every processor.
fn helper_priority() -> Option<i32> {
    static PRIORITY: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *PRIORITY.get_or_init(|| {
        std::env::var("VICTORY_HELPER_PRIORITY").ok().and_then(|v| v.trim().parse::<i32>().ok()).map(|p| p.clamp(-2, 2))
    })
}

/// `VICTORY_PRIORITY_TIERS=<submit>,<helpers>,<many>` (local tuning; each -2 to 2): the submitting
/// thread, the threads that work for it or that a frame waits for one by one (`from` 1 and 2), and
/// those whose work is ahead of the frame (`from` 3: lists translated, some landing threads). With
/// `VICTORY_HELPER_PRIORITY` all of them ran at one priority, the eight list translators beside the
/// submitting thread and its helpers, and those were woken and not running yet while holding the
/// write watch's journal. Takes the place of `VICTORY_HELPER_PRIORITY` where given.
fn priority_tiers() -> Option<[i32; 3]> {
    static TIERS: std::sync::OnceLock<Option<[i32; 3]>> = std::sync::OnceLock::new();
    *TIERS.get_or_init(|| {
        let v = std::env::var("VICTORY_PRIORITY_TIERS").ok()?;
        let p: Vec<i32> = v.split(',').filter_map(|s| s.trim().parse::<i32>().ok()).map(|p| p.clamp(-2, 2)).collect();
        (p.len() == 3).then(|| [p[0], p[1], p[2]])
    })
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, SetThreadSelectedCpuSets};
    if let Some(tiers) = priority_tiers() {
        let priority = if what == "victory-submit" { tiers[0] } else if from <= 2 { tiers[1] } else { tiers[2] };
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::info!(what, priority, set, "the thread's priority (VICTORY_PRIORITY_TIERS)");
    } else if let Some(priority) = helper_priority() {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (VICTORY_HELPER_PRIORITY)");
    }
    if stage() < from {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (fast, of) = FAST.get_or_init(|| {
        let sets = cpu_sets();
        let n = sets.len();
        (fast_of(&sets), n)
    });
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else {
        tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(id: u32, efficiency: u8, cache: u8) -> CpuSet {
        CpuSet { id, efficiency, cache }
    }

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[set(256, 1, 0), set(257, 1, 0), set(258, 0, 0)]), [256, 257]);
        assert!(fast_of(&[set(256, 0, 0), set(257, 0, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    #[test]
    fn ccd_groups_need_two_or_more_caches() {
        let one_ccd = [set(256, 1, 0), set(257, 1, 0)];
        assert!(ccd_groups(&one_ccd).is_empty());
        let two_ccds = [set(256, 1, 0), set(257, 1, 0), set(258, 1, 1), set(259, 1, 1)];
        let groups = ccd_groups(&two_ccds);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0], [256, 257]);
        assert_eq!(groups[1], [258, 259]);
    }
}
