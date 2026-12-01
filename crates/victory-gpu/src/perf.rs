//! High-performance subsystems and hardware-adaptive tuning for `victory-gpu`.
//!
//! Houses the core concurrency and memory-sync primitives shared across the
//! GPU hot paths:
//! - [`tuning`]: hardware-resolved [`victory_core::PerfTuning`] singleton;
//! - [`ShardedGuardEpochs`]: 64-way address-striped lock/epoch sharding to
//!   eliminate global `GUARDS` mutex contention;
//! - [`HotRingTracker`]: temporal hot-page promotion (`VICTORY_HOT_RING_PROMOTE`)
//!   that keeps repeatedly faulting dynamic rings writable without kernel
//!   `VirtualProtect` / TLB-shootdown churn;
//! - [`AtomicJournal`]: two-level lock-free atomic page-epoch table mirroring
//!   `watch::Landed` for zero-lock reads during parallel refreshes;
//! - [`coalesce_watch_ranges`]: merges nearby `GetWriteWatch` spans across
//!   small gaps to cut kernel transitions;
//! - [`sort_lpt_refreshes`]: Longest-Processing-Time-First scheduling for
//!   parallel shadow buffer refreshes;
//! - [`fused_diff_copy_dwords`]: single-pass AVX2 diff-compare + staging copy +
//!   dirty word-pair emission;
//! - [`TextureSizeClass`] & [`PcTextureHeat`]: segregated VRAM size classes and
//!   LRU heat scoring for PC-to-VRAM texture promotion.

use std::collections::HashMap;
use std::sync::atomic::{AtomicPtr, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub use victory_core::{GpuVendor, HardwareSpec, PerfProfile, PerfTuning};

static HARDWARE: OnceLock<HardwareSpec> = OnceLock::new();
static TUNING: OnceLock<PerfTuning> = OnceLock::new();

/// Publishes the detected host hardware specification before [`tuning`] is
/// first read. Safe to call multiple times (first caller wins).
pub fn init_hardware(spec: HardwareSpec) {
    let _ = HARDWARE.set(spec);
}

/// Returns the resolved [`PerfTuning`] snapshot for this process.
pub fn tuning() -> &'static PerfTuning {
    TUNING.get_or_init(|| {
        let hw = HARDWARE.get_or_init(detect_hardware);
        let resolved = PerfTuning::from_env(hw);
        tracing::info!(
            gpu_vendor = %hw.gpu_vendor,
            vram_mb = hw.vram_mb,
            ram_mb = hw.ram_mb,
            logical_cpus = hw.logical_cpus,
            fast_cpus = hw.fast_cpus,
            hybrid_cpu = hw.hybrid_cpu,
            tuning = %resolved.summary(),
            "performance profile resolved (VICTORY_PERF_PROFILE)"
        );
        resolved
    })
}

fn detect_hardware() -> HardwareSpec {
    #[cfg(windows)]
    {
        let (logical_cpus, fast_cpus, hybrid_cpu) = crate::cores::topology();
        let ram_mb = probe_ram_mb();
        let (gpu_vendor, gpu_name, vram_mb) = probe_dxgi_adapter();
        HardwareSpec {
            gpu_vendor,
            gpu_name,
            vram_mb,
            ram_mb,
            logical_cpus,
            fast_cpus,
            hybrid_cpu,
            rebar_capable: vram_mb >= 8 * 1024 && matches!(gpu_vendor, GpuVendor::Nvidia | GpuVendor::Amd | GpuVendor::Intel),
        }
    }
    #[cfg(not(windows))]
    {
        HardwareSpec::default()
    }
}

#[cfg(windows)]
fn probe_ram_mb() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: zero-initialized Win32 struct with dwLength set to its size.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: valid pointer to initialized MEMORYSTATUSEX.
    if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
        status.ullTotalPhys >> 20
    } else {
        32 * 1024
    }
}

#[cfg(windows)]
fn probe_dxgi_adapter() -> (GpuVendor, String, u64) {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};
    // SAFETY: read-only DXGI adapter enumeration.
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
            return (GpuVendor::Unknown, String::new(), 12 * 1024);
        };
        let mut best: Option<(u64, GpuVendor, String)> = None;
        let mut i = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(i) {
            i += 1;
            let Ok(desc) = adapter.GetDesc1() else {
                continue;
            };
            if desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                continue;
            }
            let vram_mb = (desc.DedicatedVideoMemory as u64) >> 20;
            let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..end]);
            let vendor = GpuVendor::from_pci_id(desc.VendorId);
            if best.as_ref().is_none_or(|(b, ..)| vram_mb > *b) {
                best = Some((vram_mb, vendor, name));
            }
        }
        match best {
            Some((vram_mb, vendor, name)) => (vendor, name, vram_mb.max(1024)),
            None => (GpuVendor::Unknown, String::new(), 12 * 1024),
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 1A: 64-Way Address-Striped Guard Shards (Deadlock-Free)
// ---------------------------------------------------------------------------

/// Number of address-striped guard shards (each stripe covers 16 contiguous
/// 64 KiB blocks = 1 MiB, minimizing cross-shard splits on normal buffers).
pub const GUARD_SHARDS: usize = 64;

/// Cache-line padded shard to eliminate false sharing between threads.
#[repr(align(64))]
struct GuardShard {
    epoch: AtomicU64,
    lock: Mutex<()>,
}

impl GuardShard {
    const fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            lock: Mutex::new(()),
        }
    }
}

/// 64-way address-striped epoch & synchronization table for memory guards.
pub struct ShardedGuardEpochs {
    shards: [GuardShard; GUARD_SHARDS],
}

impl Default for ShardedGuardEpochs {
    fn default() -> Self {
        Self::new()
    }
}

impl ShardedGuardEpochs {
    pub const fn new() -> Self {
        Self {
            shards: [const { GuardShard::new() }; GUARD_SHARDS],
        }
    }

    /// Maps a 64 KiB block index to its shard (16 blocks = 1 MiB per stripe).
    #[inline]
    pub const fn shard_for_block(block: usize) -> usize {
        (block >> 4) & (GUARD_SHARDS - 1)
    }

    /// Bumps the dirty epoch for `block` without taking a global lock.
    #[inline]
    pub fn bump(&self, block: usize) -> u64 {
        self.shards[Self::shard_for_block(block)]
            .epoch
            .fetch_add(1, Ordering::AcqRel)
            + 1
    }

    /// Lock-free epoch read for fast clean-range verification.
    #[inline]
    pub fn epoch(&self, block: usize) -> u64 {
        self.shards[Self::shard_for_block(block)]
            .epoch
            .load(Ordering::Acquire)
    }

    /// Acquires all shards touched by `[first_block, last_block)` strictly in
    /// ascending shard index order (`0..GUARD_SHARDS`), guaranteeing deadlock
    /// freedom across concurrent multi-block operations.
    pub fn lock_range(&self, first_block: usize, last_block: usize) -> Vec<std::sync::MutexGuard<'_, ()>> {
        if first_block >= last_block {
            return Vec::new();
        }
        let mut mask = 0u64;
        let first_stripe = first_block >> 4;
        let last_stripe = (last_block - 1) >> 4;
        if last_stripe.saturating_sub(first_stripe) >= GUARD_SHARDS {
            mask = u64::MAX;
        } else {
            for stripe in first_stripe..=last_stripe {
                mask |= 1u64 << (stripe & (GUARD_SHARDS - 1));
            }
        }
        let mut guards = Vec::with_capacity(mask.count_ones() as usize);
        let mut bits = mask;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            guards.push(self.shards[idx].lock.lock().unwrap_or_else(|e| e.into_inner()));
        }
        guards
    }
}

/// Global 64-way sharded guard epoch table.
pub static GUARD_EPOCHS: ShardedGuardEpochs = ShardedGuardEpochs::new();

// ---------------------------------------------------------------------------
// Phase 1B: Temporal Hot-Page Promotion (VICTORY_HOT_RING_PROMOTE)
// ---------------------------------------------------------------------------

/// Consecutive frames a 64 KiB block must fault before automatic promotion to
/// the lock-free always-writable hot ring.
const HOT_PROMOTE_STREAK: u8 = 3;
/// Quiet frames before a promoted hot block demotes back to guarded mode.
const HOT_DEMOTE_QUIET_FRAMES: u64 = 60;
/// Cap entries per shard to keep memory bounded.
const HOT_SHARD_CAP: usize = 256;

#[derive(Clone, Copy, Debug)]
struct HotEntry {
    last_fault_frame: u64,
    streak: u8,
    promoted: bool,
}

/// Sharded temporal tracker that promotes repeatedly faulting 64 KiB blocks
/// into a lock-free writable tier, eliminating `VirtualProtect` TLB shootdowns
/// on dynamic vertex/constant ring buffers.
pub struct HotRingTracker {
    shards: [Mutex<Option<HashMap<usize, HotEntry>>>; GUARD_SHARDS],
    promoted_count: AtomicU64,
}

impl Default for HotRingTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl HotRingTracker {
    pub const fn new() -> Self {
        Self {
            shards: [const { Mutex::new(None) }; GUARD_SHARDS],
            promoted_count: AtomicU64::new(0),
        }
    }

    /// Records a write fault on `block` during `frame`. Returns `true` if the
    /// block is now promoted to the always-hot writable tier.
    pub fn record_fault(&self, block: usize, frame: u64) -> bool {
        let shard = ShardedGuardEpochs::shard_for_block(block);
        let mut guard = self.shards[shard].lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(|| HashMap::with_capacity(32));
        if map.len() >= HOT_SHARD_CAP && !map.contains_key(&block) {
            map.retain(|_, e| frame.saturating_sub(e.last_fault_frame) < HOT_DEMOTE_QUIET_FRAMES);
            if map.len() >= HOT_SHARD_CAP {
                return false;
            }
        }
        let entry = map.entry(block).or_insert(HotEntry {
            last_fault_frame: frame,
            streak: 0,
            promoted: false,
        });
        let delta = frame.saturating_sub(entry.last_fault_frame);
        if delta <= 2 {
            if delta > 0 || entry.streak == 0 {
                entry.streak = entry.streak.saturating_add(1);
            }
        } else {
            entry.streak = 1;
            entry.promoted = false;
        }
        entry.last_fault_frame = frame;
        if !entry.promoted && entry.streak >= HOT_PROMOTE_STREAK {
            entry.promoted = true;
            self.promoted_count.fetch_add(1, Ordering::Relaxed);
        }
        entry.promoted
    }

    /// Returns `true` if `block` should remain writable (skipping `VirtualProtect`
    /// re-arming) at `frame`. Automatically demotes blocks quiet for
    /// [`HOT_DEMOTE_QUIET_FRAMES`] frames.
    pub fn is_hot(&self, block: usize, frame: u64) -> bool {
        let shard = ShardedGuardEpochs::shard_for_block(block);
        let mut guard = self.shards[shard].lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = guard.as_mut() else {
            return false;
        };
        let Some(entry) = map.get_mut(&block) else {
            return false;
        };
        if !entry.promoted {
            return false;
        }
        if frame.saturating_sub(entry.last_fault_frame) >= HOT_DEMOTE_QUIET_FRAMES {
            entry.promoted = false;
            entry.streak = 0;
            return false;
        }
        true
    }

    /// Total promotion events recorded (for diagnostics).
    pub fn total_promotions(&self) -> u64 {
        self.promoted_count.load(Ordering::Relaxed)
    }
}

/// Global temporal hot-ring tracker (`VICTORY_HOT_RING_PROMOTE`).
pub static HOT_RINGS: HotRingTracker = HotRingTracker::new();

// ---------------------------------------------------------------------------
// Phase 1C: Lock-Free Two-Level Atomic Write-Watch Journal
// ---------------------------------------------------------------------------

const JOURNAL_PIECE_PAGES: usize = 1 << 12; // 4,096 pages of 64 KiB = 256 MiB per piece
const JOURNAL_PIECES: usize = 1 << 19; // Covers 128 TiB x64 user VA space

struct JournalSlot {
    /// Last write-watch asking number that saw this 64 KiB page dirty (0 = never).
    asking: AtomicU64,
    /// Bitmask of the 16 x 4 KiB sub-pages written at `asking` (`u16::MAX` = whole page).
    parts: AtomicU16,
}

impl JournalSlot {
    const fn new() -> Self {
        Self {
            asking: AtomicU64::new(0),
            parts: AtomicU16::new(u16::MAX),
        }
    }
}

type JournalPiece = [JournalSlot; JOURNAL_PIECE_PAGES];

/// Lock-free two-level atomic mirror of the write-watch journal.
///
/// Allows parallel `wide_refresh` threads to verify whether narrow 64 KiB page
/// ranges changed since their last copy without taking `JOURNAL`'s `RwLock` or
/// traversing `BTreeMap`/`HashMap`.
pub struct AtomicJournal {
    pieces: [AtomicPtr<JournalPiece>; JOURNAL_PIECES],
}

impl Default for AtomicJournal {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomicJournal {
    pub const fn new() -> Self {
        Self {
            pieces: [const { AtomicPtr::new(std::ptr::null_mut()) }; JOURNAL_PIECES],
        }
    }

    /// Records that 64 KiB `page` had `parts` written at asking `now`.
    pub fn note(&self, page: usize, parts: u16, now: u64) {
        let Some(slot_ptr) = self.pieces.get(page / JOURNAL_PIECE_PAGES) else {
            return;
        };
        let mut piece = slot_ptr.load(Ordering::Acquire);
        if piece.is_null() {
            let made: Box<JournalPiece> = Box::new([const { JournalSlot::new() }; JOURNAL_PIECE_PAGES]);
            let raw = Box::into_raw(made);
            piece = match slot_ptr.compare_exchange(std::ptr::null_mut(), raw, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => raw,
                Err(existing) => {
                    // SAFETY: `raw` was just allocated by us and was not published.
                    drop(unsafe { Box::from_raw(raw) });
                    existing
                }
            };
        }
        // SAFETY: once published, pieces live for the process lifetime.
        let slot = unsafe { &(&*piece)[page % JOURNAL_PIECE_PAGES] };
        let prev = slot.asking.load(Ordering::Relaxed);
        if now > prev {
            // Merge parts if multiple notes happen close together; store `parts`
            // before publishing the newer `asking` with Release ordering.
            let combined = if prev == 0 || parts == u16::MAX {
                u16::MAX
            } else {
                parts
            };
            slot.parts.store(combined, Ordering::Relaxed);
            slot.asking.fetch_max(now, Ordering::Release);
        } else if now == prev && parts != 0 {
            slot.parts.fetch_or(parts, Ordering::Release);
        }
    }

    /// Lock-free lookup of the last asking that saw `page` written (`0` = never).
    #[inline]
    pub fn last_written(&self, page: usize) -> u64 {
        let Some(slot_ptr) = self.pieces.get(page / JOURNAL_PIECE_PAGES) else {
            return 0;
        };
        let piece = slot_ptr.load(Ordering::Acquire);
        if piece.is_null() {
            return 0;
        }
        // SAFETY: once published, pieces live for the process lifetime.
        unsafe { (&*piece)[page % JOURNAL_PIECE_PAGES].asking.load(Ordering::Acquire) }
    }

    /// Lock-free fast check: returns `true` when NO page in `[first, last)` was
    /// written after `since`.
    #[inline]
    pub fn none_written_since(&self, first: usize, last: usize, since: u64) -> bool {
        let mut p = first;
        while p < last {
            let piece_idx = p / JOURNAL_PIECE_PAGES;
            let piece_end = ((piece_idx + 1) * JOURNAL_PIECE_PAGES).min(last);
            let Some(slot_ptr) = self.pieces.get(piece_idx) else {
                break;
            };
            let piece = slot_ptr.load(Ordering::Acquire);
            if piece.is_null() {
                p = piece_end;
                continue;
            }
            // SAFETY: published piece lives for the process lifetime.
            let slice = unsafe { &*piece };
            for page in p..piece_end {
                if slice[page % JOURNAL_PIECE_PAGES].asking.load(Ordering::Acquire) > since {
                    return false;
                }
            }
            p = piece_end;
        }
        true
    }
}

/// Global lock-free atomic mirror of write-watch page epochs.
pub static ATOMIC_JOURNAL: AtomicJournal = AtomicJournal::new();

/// Coalesces sorted `(start, end)` page ranges across small gaps up to
/// `max_gap_pages`, reducing the number of Windows `GetWriteWatch` kernel calls.
pub fn coalesce_watch_ranges(ranges: &mut Vec<(usize, usize)>, max_gap_pages: usize) {
    if ranges.len() < 2 {
        return;
    }
    ranges.sort_unstable();
    let mut out = 0usize;
    for i in 1..ranges.len() {
        let (a, b) = ranges[i];
        if a <= ranges[out].1.saturating_add(max_gap_pages) {
            ranges[out].1 = ranges[out].1.max(b);
        } else {
            out += 1;
            ranges[out] = (a, b);
        }
    }
    ranges.truncate(out + 1);
}

// ---------------------------------------------------------------------------
// Phase 1D: LPT Work Scheduling & Fused Single-Pass AVX2 Diff + Copy
// ---------------------------------------------------------------------------

/// Sorts parallel refresh tasks `(shadow, from, to)` in descending byte-span
/// order (Longest-Processing-Time-First) so large multi-megabyte buffers start
/// immediately instead of tail-stalling the worker pool.
pub fn sort_lpt_refreshes<T>(items: &mut [(T, usize, usize)]) {
    if items.len() >= 4 && tuning().wide_lpt_schedule {
        items.sort_unstable_by(|a, b| b.2.saturating_sub(b.1).cmp(&a.2.saturating_sub(a.1)));
    }
}

/// Single-pass fused diff-compare and copy over 4-byte aligned slices.
///
/// Compares `src` against `staging` in 32-byte AVX2 vectors (when available on
/// `x86_64`), updates `staging` in-place, and appends `(byte_offset, new_word)`
/// pairs to `out_pairs` for every changed dword in a single DRAM read pass.
/// Returns the number of changed dwords found.
pub fn fused_diff_copy_dwords(
    src: &[u8],
    staging: &mut [u8],
    base_offset: usize,
    out_pairs: &mut Vec<(u32, u32)>,
) -> usize {
    let len = src.len().min(staging.len()) & !3;
    if len == 0 {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        static HAS_AVX2: OnceLock<bool> = OnceLock::new();
        if *HAS_AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2")) {
            // SAFETY: AVX2 confirmed at runtime; `len <= src.len().min(staging.len())` and 4-byte aligned.
            return unsafe { fused_diff_copy_avx2(src.as_ptr(), staging.as_mut_ptr(), len, base_offset, out_pairs) };
        }
    }
    fused_diff_copy_scalar(&src[..len], &mut staging[..len], base_offset, out_pairs)
}

fn fused_diff_copy_scalar(
    src: &[u8],
    staging: &mut [u8],
    base_offset: usize,
    out_pairs: &mut Vec<(u32, u32)>,
) -> usize {
    let mut changed = 0usize;
    let mut off = 0usize;
    while off + 4 <= src.len() {
        let s = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
        let d = u32::from_le_bytes([staging[off], staging[off + 1], staging[off + 2], staging[off + 3]]);
        if s != d {
            staging[off..off + 4].copy_from_slice(&src[off..off + 4]);
            out_pairs.push(((base_offset + off) as u32, s));
            changed += 1;
        }
        off += 4;
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fused_diff_copy_avx2(
    src: *const u8,
    staging: *mut u8,
    len: usize,
    base_offset: usize,
    out_pairs: &mut Vec<(u32, u32)>,
) -> usize {
    use std::arch::x86_64::*;
    let mut changed = 0usize;
    let mut off = 0usize;
    while off + 32 <= len {
        // SAFETY: `off + 32 <= len`, valid unaligned loads/stores within caller slices.
        let diff_mask = unsafe {
            let sv = _mm256_loadu_si256(src.add(off).cast());
            let dv = _mm256_loadu_si256(staging.add(off).cast());
            let eq = _mm256_cmpeq_epi32(sv, dv);
            let mask = !_mm256_movemask_ps(_mm256_castsi256_ps(eq)) & 0xFF;
            if mask != 0 {
                _mm256_storeu_si256(staging.add(off).cast(), sv);
            }
            mask as u32
        };
        if diff_mask != 0 {
            let mut m = diff_mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                let byte_off = off + lane * 4;
                // SAFETY: `byte_off + 4 <= len`.
                let word = unsafe { src.add(byte_off).cast::<u32>().read_unaligned() };
                out_pairs.push(((base_offset + byte_off) as u32, word));
                changed += 1;
            }
        }
        off += 32;
    }
    if off < len {
        // SAFETY: tail `off..len` lies within valid caller slices.
        let s_tail = unsafe { std::slice::from_raw_parts(src.add(off), len - off) };
        let d_tail = unsafe { std::slice::from_raw_parts_mut(staging.add(off), len - off) };
        changed += fused_diff_copy_scalar(s_tail, d_tail, base_offset + off, out_pairs);
    }
    changed
}

// ---------------------------------------------------------------------------
// Phase 2: Segregated VRAM Size Classes & PC-Texture LRU Heat Tracker
// ---------------------------------------------------------------------------

/// Segregated size class for VRAM texture pool blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureSizeClass {
    /// Textures <= 512 KiB (packed tightly in 16 MiB blocks so empty blocks drain fast).
    Small = 0,
    /// Textures 512 KiB..=4 MiB (32 MiB blocks).
    Medium = 1,
    /// Textures > 4 MiB (uses configured `texture_block_mb`, default 64 MiB).
    Large = 2,
}

impl TextureSizeClass {
    pub const SMALL_MAX: u64 = 512 << 10;
    pub const MEDIUM_MAX: u64 = 4 << 20;

    #[inline]
    pub const fn classify(bytes: u64) -> Self {
        if bytes <= Self::SMALL_MAX {
            Self::Small
        } else if bytes <= Self::MEDIUM_MAX {
            Self::Medium
        } else {
            Self::Large
        }
    }

    #[inline]
    pub const fn block_bytes(self, large_block_bytes: u64) -> u64 {
        match self {
            Self::Small => 16 << 20,
            Self::Medium => 32 << 20,
            Self::Large => large_block_bytes,
        }
    }
}

/// Lightweight heat counter table for textures spilled to PC memory so
/// `VICTORY_TEXTURES_BACK` promotes actively rendered textures back to VRAM first.
pub struct PcTextureHeat {
    buckets: [AtomicU32; 1024],
}

impl Default for PcTextureHeat {
    fn default() -> Self {
        Self::new()
    }
}

impl PcTextureHeat {
    pub const fn new() -> Self {
        Self {
            buckets: [const { AtomicU32::new(0) }; 1024],
        }
    }

    #[inline]
    fn bucket(id: u64) -> usize {
        ((id.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 54) as usize
    }

    /// Marks texture `id` as sampled during a draw call.
    #[inline]
    pub fn touch(&self, id: u64) {
        let b = &self.buckets[Self::bucket(id)];
        let cur = b.load(Ordering::Relaxed);
        if cur < 255 {
            b.store(cur + 1, Ordering::Relaxed);
        }
    }

    /// Current heat score (0..=255) for `id`.
    #[inline]
    pub fn score(&self, id: u64) -> u32 {
        self.buckets[Self::bucket(id)].load(Ordering::Relaxed)
    }

    /// Halves all heat scores once per second for exponential decay.
    pub fn decay(&self) {
        for b in &self.buckets {
            let v = b.load(Ordering::Relaxed);
            if v > 0 {
                b.store(v >> 1, Ordering::Relaxed);
            }
        }
    }
}

/// Global PC-spilled texture heat tracker (`VICTORY_TEXTURES_BACK_LRU`).
pub static PC_TEXTURE_HEAT: PcTextureHeat = PcTextureHeat::new();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharded_guard_epochs_lock_ranges_without_deadlock() {
        let epochs = ShardedGuardEpochs::new();
        assert_eq!(epochs.epoch(0), 0);
        assert_eq!(epochs.bump(15), 1);
        assert_eq!(epochs.epoch(0), 1); // same 1 MiB stripe
        assert_eq!(epochs.epoch(16), 0); // next stripe
        let locks = epochs.lock_range(0, 48);
        assert_eq!(locks.len(), 3);
        drop(locks);
        let all = epochs.lock_range(0, GUARD_SHARDS * 16 + 32);
        assert_eq!(all.len(), GUARD_SHARDS);
    }

    #[test]
    fn hot_ring_promotes_after_streak_and_demotes_when_quiet() {
        let tracker = HotRingTracker::new();
        assert!(!tracker.record_fault(100, 10));
        assert!(!tracker.record_fault(100, 11));
        assert!(tracker.record_fault(100, 12));
        assert!(tracker.is_hot(100, 20));
        assert!(!tracker.is_hot(100, 12 + HOT_DEMOTE_QUIET_FRAMES));
    }

    #[test]
    fn atomic_journal_tracks_epochs_lock_free() {
        let j = AtomicJournal::new();
        assert!(j.none_written_since(10, 20, 0));
        j.note(14, 0x000F, 5);
        assert_eq!(j.last_written(14), 5);
        assert!(!j.none_written_since(10, 20, 4));
        assert!(j.none_written_since(10, 20, 5));
        assert!(j.none_written_since(15, 20, 0));
    }

    #[test]
    fn watch_range_coalescing_merges_within_gap() {
        let mut ranges = vec![(10, 12), (15, 18), (40, 45), (12, 14)];
        coalesce_watch_ranges(&mut ranges, 4);
        assert_eq!(ranges, vec![(10, 18), (40, 45)]);
    }

    #[test]
    fn fused_diff_copy_matches_scalar_reference_exactly() {
        let mut src = vec![0u8; 4096 + 12];
        let mut staging_fast = vec![0u8; src.len()];
        let mut staging_ref = vec![0u8; src.len()];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xFF) as u8;
        }
        // Keep half the dwords identical so sparse and dense lanes are both exercised.
        for chunk in (0..src.len()).step_by(8) {
            staging_fast[chunk..chunk + 4].copy_from_slice(&src[chunk..chunk + 4]);
            staging_ref[chunk..chunk + 4].copy_from_slice(&src[chunk..chunk + 4]);
        }
        let mut pairs_fast = Vec::new();
        let mut pairs_ref = Vec::new();
        let n_fast = fused_diff_copy_dwords(&src, &mut staging_fast, 0x1000, &mut pairs_fast);
        let n_ref = fused_diff_copy_scalar(&src, &mut staging_ref, 0x1000, &mut pairs_ref);
        assert_eq!(n_fast, n_ref);
        assert_eq!(pairs_fast, pairs_ref);
        assert_eq!(staging_fast, staging_ref);
        assert_eq!(staging_fast, src);
    }

    #[test]
    fn texture_size_classes_and_heat_decay() {
        assert_eq!(TextureSizeClass::classify(64 << 10), TextureSizeClass::Small);
        assert_eq!(TextureSizeClass::classify(2 << 20), TextureSizeClass::Medium);
        assert_eq!(TextureSizeClass::classify(16 << 20), TextureSizeClass::Large);
        assert_eq!(TextureSizeClass::Small.block_bytes(64 << 20), 16 << 20);
        assert_eq!(TextureSizeClass::Medium.block_bytes(64 << 20), 32 << 20);

        let heat = PcTextureHeat::new();
        heat.touch(42);
        heat.touch(42);
        heat.touch(42);
        heat.touch(42);
        assert_eq!(heat.score(42), 4);
        heat.decay();
        assert_eq!(heat.score(42), 2);
    }
}
