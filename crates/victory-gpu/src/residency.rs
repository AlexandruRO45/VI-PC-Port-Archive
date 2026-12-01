//! Host-memory admission for speculative texture work and reusable upload storage.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

/// What is left to commit, as the layer's decisions count it: what is left
/// under the system's commit limit now, plus what its pagefiles may still
/// grow by ([`commit_growth`]).
fn available_commit(status: &MEMORYSTATUSEX) -> u64 {
    commit_left(status.ullAvailPageFile, commit_growth(status))
}

/// The growth is not counted in the last 512 MiB under the limit of the
/// moment: those are for the title's own allocations until Windows has grown
/// a pagefile.
fn commit_left(now: u64, growth: u64) -> u64 {
    if now < 512 * MIB { now } else { now.saturating_add(growth) }
}

/// How much more the system's commit limit can grow: Windows grows a
/// system-managed pagefile (the default) when commit nears the limit, up to
/// three times the RAM (at least 4 GB) and an eighth of its volume, and a
/// custom one up to its maximum. Counting only the limit of the moment, the
/// layer declared "host memory pressure" with 0.9 GB left to commit while 23
/// GB of RAM was free (RTX 5070 Ti PC, 61.6 GB RAM, a 7.9 GB system-managed
/// pagefile that Windows grew to 13 GB in the same run), and then held
/// texture prefetch to 16 MB a frame (textures late). What a pagefile can
/// still grow by is also held to the free space of its volume, less 8 GB.
/// The pagefiles in use and their sizes are the system's word, their largest
/// sizes the registry's (`HKLM\SYSTEM\CurrentControlSet\Control\Session
/// Manager\Memory Management\PagingFiles`); all but the latter is looked at
/// again every 5 s.
/// `VICTORY_COMMIT_GROWTH=0`: the limit of the moment alone, as before.
fn commit_growth(status: &MEMORYSTATUSEX) -> u64 {
    static OFF: OnceLock<bool> = OnceLock::new();
    if *OFF.get_or_init(|| std::env::var_os("VICTORY_COMMIT_GROWTH").is_some_and(|v| v == "0")) {
        return 0;
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    static GROWTH: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::coarse_ms();
    let next = NEXT.load(Ordering::Relaxed);
    if now >= next && NEXT.compare_exchange(next, now.saturating_add(5000), Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        static SET: OnceLock<Vec<String>> = OnceLock::new();
        let set = SET.get_or_init(|| memory_management("PagingFiles"));
        let files: Vec<(String, u64, u64)> = pagefiles_in_use()
            .into_iter()
            .filter_map(|(path, size)| {
                let root = format!(r"{}\", path.get(..2)?);
                let (total, free) = volume_space(&root)?;
                let managed = (3 * status.ullTotalPhys).max(4 * GIB).min(total / 8);
                let most = match set.iter().find_map(|entry| largest(entry, &path)) {
                    Some(Largest::Managed) => managed,
                    Some(Largest::Bytes(bytes)) => bytes,
                    // In use, but set up no more: it goes with the next start.
                    None => 0,
                };
                Some((root, most.saturating_sub(size), free))
            })
            .collect();
        static SAID: OnceLock<()> = OnceLock::new();
        SAID.get_or_init(|| {
            tracing::info!(
                volumes_growth_free = ?files,
                commit_limit_mib = status.ullTotalPageFile >> 20,
                "pagefiles: commit can grow beyond the limit of the moment (VICTORY_COMMIT_GROWTH=0: not counted)"
            );
        });
        GROWTH.store(room_to_grow(&files), Ordering::Relaxed);
    }
    GROWTH.load(Ordering::Relaxed)
}

/// What pagefiles can grow by together, from each one's volume, what it alone
/// could grow by and the volume's free space: on each volume no more than
/// that space less 8 GB.
fn room_to_grow(files: &[(String, u64, u64)]) -> u64 {
    let mut volumes: Vec<(&str, u64, u64)> = Vec::new();
    for (root, more, free) in files {
        match volumes.iter_mut().find(|v| v.0.eq_ignore_ascii_case(root)) {
            Some(v) => v.1 = v.1.saturating_add(*more),
            None => volumes.push((root, *more, *free)),
        }
    }
    volumes.iter().fold(0, |sum, v| sum.saturating_add(v.1.min(v.2.saturating_sub(8 * GIB))))
}

/// The pagefiles in use now: path (`D:\pagefile.sys`) and size in bytes (none
/// if the system does not say).
fn pagefiles_in_use() -> Vec<(String, u64)> {
    use windows_sys::Win32::System::ProcessStatus::{ENUM_PAGE_FILE_INFORMATION, K32EnumPageFilesW};
    const PAGE: u64 = 4096;
    unsafe extern "system" fn note(out: *mut std::ffi::c_void, file: *mut ENUM_PAGE_FILE_INFORMATION, path: *const u16) -> i32 {
        // SAFETY: the list given with the call, which waits for the last of
        // these, and what the system describes one file with.
        unsafe {
            let len = (0..).take_while(|&i| *path.add(i) != 0).count();
            let path = String::from_utf16_lossy(std::slice::from_raw_parts(path, len));
            (*out.cast::<Vec<(String, u64)>>()).push((path, (*file).TotalSize as u64 * PAGE));
        }
        1
    }
    let mut files: Vec<(String, u64)> = Vec::new();
    // SAFETY: a function of the kind asked for, and the list it fills.
    unsafe { K32EnumPageFilesW(Some(note), (&raw mut files).cast()) };
    files
}

/// The strings of a value of the memory manager's registry key (none if it
/// cannot be read).
fn memory_management(value: &str) -> Vec<String> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_MULTI_SZ, RegGetValueW};
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let key = wide(r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management");
    let value = wide(value);
    let mut bytes = 0u32;
    // SAFETY: a size query, then the read into a buffer of that size.
    let sized = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_MULTI_SZ,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut bytes,
        )
    };
    if sized != 0 || bytes == 0 {
        return Vec::new();
    }
    let mut buffer = vec![0u16; (bytes as usize).div_ceil(2)];
    // SAFETY: as above; the buffer holds `bytes` bytes.
    let read = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_MULTI_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if read != 0 {
        return Vec::new();
    }
    let len = (bytes as usize / 2).min(buffer.len());
    String::from_utf16_lossy(&buffer[..len]).split('\0').map(str::to_string).collect()
}

/// How large a pagefile may become.
#[derive(Debug, PartialEq)]
enum Largest {
    Managed,
    Bytes(u64),
}

/// What a `PagingFiles` entry, `<path> [<initial MB> <max MB>]`, says of the
/// pagefile at `path` (`None`: it is of another). No sizes, or zeros:
/// system-managed; `?:\pagefile.sys`: on the drive Windows chose.
fn largest(entry: &str, path: &str) -> Option<Largest> {
    let mut parts = entry.split_whitespace();
    let named = parts.next()?;
    let same = match named.strip_prefix('?') {
        Some(tail) => path.get(1..).is_some_and(|p| p.eq_ignore_ascii_case(tail)),
        None => path.eq_ignore_ascii_case(named),
    };
    let sizes: Vec<Option<u64>> = parts.map(|p| p.parse().ok()).collect();
    same.then(|| match sizes.as_slice() {
        [] | [Some(0), Some(0)] => Largest::Managed,
        [_, Some(max)] => Largest::Bytes(max.saturating_mul(MIB)),
        _ => Largest::Bytes(0),
    })
}

/// A volume's size and its free space, in bytes.
fn volume_space(root: &str) -> Option<(u64, u64)> {
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let wide: Vec<u16> = root.encode_utf16().chain([0]).collect();
    let (mut free, mut total, mut total_free) = (0u64, 0u64, 0u64);
    // SAFETY: a path and three out-values of ours.
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, &mut total, &mut total_free) } != 0;
    ok.then_some((total, free))
}

/// The PC's memory in bytes: physical memory in all and free, what all programs may commit
/// (physical memory and page file) and what of that is left.
pub(crate) fn system_memory() -> Option<[u64; 4]> {
    let m = memory_status()?;
    Some([m.ullTotalPhys, m.ullAvailPhys, m.ullTotalPageFile, m.ullAvailPageFile])
}

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_UPLOAD_AT.fetch_max(crate::host::coarse_ms().saturating_add(500), Ordering::Relaxed);
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(available_commit(&status), Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_upload_reserve(sample_commit(now), bake)
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_growth_reserve(sample_commit(now), bake)
}

/// The budgets of a smaller PC: with 32 GiB of RAM or less, or forced with
/// `VICTORY_RESIDENCY_LIMITED=1` (`=0` forces them off). On a 48 GiB PC with
/// a 12 GB RDNA2 card the driver still lost the device as the world streamed
/// in until these were forced on (Belobug fix loop, iterations 17-18).
pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| {
        let forced = std::env::var("VICTORY_RESIDENCY_LIMITED").ok();
        let limited = match forced.as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB),
        };
        if forced.is_some() {
            tracing::info!(limited, "host-memory budgets of a smaller PC (VICTORY_RESIDENCY_LIMITED)");
        }
        limited
    })
}

fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    if was {
        physical < 5 * GIB || commit < 6 * GIB
    } else {
        physical <= 3 * GIB || commit <= 4 * GIB
    }
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh() {
    let Some(status) = memory_status() else { return };
    let (physical, commit) = (status.ullAvailPhys, available_commit(&status));
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let was = pressured();
    // (Entered in the last 512 MiB, where the growth is not counted, it is not over right above them.)
    let pressure = next_pressure(was, physical, commit) || was && status.ullAvailPageFile < 768 * MIB;
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                under_commit_limit_mib = status.ullAvailPageFile >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                read_back_pool_mib = crate::texback::pool_bytes() >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(physical_free_mib = physical >> 20, available_commit_mib = commit >> 20, "host memory pressure cleared");
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, pressure: bool, critical: bool, limited: bool, staging: u64) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pagefile_entries_say_how_large_their_file_may_become() {
        let of = |entry, path| largest(entry, path);
        assert_eq!(of(r"?:\pagefile.sys", r"D:\pagefile.sys"), Some(Largest::Managed));
        assert_eq!(of(r"d:\pagefile.sys 0 0", r"D:\pagefile.sys"), Some(Largest::Managed));
        assert_eq!(of(r"C:\pagefile.sys", r"C:\pagefile.sys"), Some(Largest::Managed));
        assert_eq!(of(r"C:\pagefile.sys 16384 49152", r"C:\pagefile.sys"), Some(Largest::Bytes(48 * GIB)));
        // Another's, and entries that say nothing to grow by.
        assert_eq!(of(r"C:\pagefile.sys 16384 49152", r"D:\pagefile.sys"), None);
        assert_eq!(of(r"?:\pagefile.sys", r"C:\swapfile.sys"), None);
        assert_eq!(of("", r"C:\pagefile.sys"), None);
        assert_eq!(of(r"C:\pagefile.sys 16384", r"C:\pagefile.sys"), Some(Largest::Bytes(0)));
        assert_eq!(of(r"C:\pagefile.sys much more", r"C:\pagefile.sys"), Some(Largest::Bytes(0)));
    }

    #[test]
    fn pagefiles_grow_no_further_than_their_volumes_let_them() {
        let room = |files: &[(&str, u64, u64)]| room_to_grow(&files.iter().map(|f| (f.0.to_string(), f.1 * GIB, f.2 * GIB)).collect::<Vec<_>>()) / GIB;
        assert_eq!(room(&[("C:\\", 24, 100)]), 24);
        assert_eq!(room(&[("C:\\", 24, 18)]), 10);
        assert_eq!(room(&[("C:\\", 24, 5)]), 0);
        // Two on one volume share its space.
        assert_eq!(room(&[("C:\\", 24, 40), ("c:\\", 24, 40)]), 32);
        // A full file or a full volume is not made up for by another's.
        assert_eq!(room(&[("C:\\", 0, 500), ("D:\\", 91, 8)]), 0);
        assert_eq!(room(&[("C:\\", 92, 8), ("D:\\", 4, 500)]), 4);
        assert_eq!(room(&[]), 0);
    }

    /// (A PC without a pagefile lists none.)
    #[test]
    fn pagefiles_in_use_are_listed_with_their_sizes() {
        let files = pagefiles_in_use();
        assert!(files.iter().all(|(path, size)| !path.is_empty() && *size > 0), "{files:?}");
    }

    #[test]
    fn growth_is_counted_but_not_at_the_very_limit() {
        assert_eq!(commit_left(GIB, 20 * GIB), 21 * GIB);
        assert_eq!(commit_left(GIB, 0), GIB);
        assert_eq!(commit_left(511 * MIB, 20 * GIB), 511 * MIB);
        assert_eq!(commit_left(u64::MAX, GIB), u64::MAX);
    }

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 4 * GIB));
        assert!(next_pressure(false, 3 * GIB, 16 * GIB));
        assert!(next_pressure(true, 4 * GIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 5 * GIB));
        assert!(!next_pressure(true, 5 * GIB, 6 * GIB));
        assert!(!next_pressure(false, 4 * GIB, 5 * GIB));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }
}
