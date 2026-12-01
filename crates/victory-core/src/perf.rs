//! Hardware-adaptive performance profiles and tuning parameters.
//!
//! Resolves `VICTORY_PERF_PROFILE` (or `[performance].profile` in `victory.toml`)
//! together with detected GPU/CPU/RAM hardware capabilities into a concrete
//! [`PerfTuning`] snapshot. Explicit `VICTORY_*` environment variables always
//! take precedence over profile defaults so every knob remains customizable.

use std::ffi::OsStr;
use std::fmt;

/// GPU vendor identified via PCI Vendor ID (DXGI `VendorId`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    #[default]
    Unknown,
}

impl GpuVendor {
    /// Classifies a PCI vendor ID (`0x10DE` NVIDIA, `0x1002` AMD, `0x8086` Intel).
    pub const fn from_pci_id(vendor_id: u32) -> Self {
        match vendor_id {
            0x10DE => Self::Nvidia,
            0x1002 | 0x1022 => Self::Amd,
            0x8086 => Self::Intel,
            _ => Self::Unknown,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nvidia => "nvidia",
            Self::Amd => "amd",
            Self::Intel => "intel",
            Self::Unknown => "unknown",
        }
    }
}

impl fmt::Display for GpuVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Hardware capabilities detected at startup (or supplied by tests).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareSpec {
    pub gpu_vendor: GpuVendor,
    pub gpu_name: String,
    /// Local VRAM budget or dedicated video memory, in MiB.
    pub vram_mb: u64,
    /// Total system RAM, in MiB.
    pub ram_mb: u64,
    /// Total logical CPU threads.
    pub logical_cpus: usize,
    /// Count of fastest efficiency-class CPU threads (equals `logical_cpus` on uniform CPUs).
    pub fast_cpus: usize,
    /// True when the CPU has multiple efficiency classes (e.g. Intel P/E cores).
    pub hybrid_cpu: bool,
    /// True when GPU upload-to-VRAM BAR mapping (ReBAR / SAM) is available.
    pub rebar_capable: bool,
}

impl Default for HardwareSpec {
    fn default() -> Self {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        Self {
            gpu_vendor: GpuVendor::Unknown,
            gpu_name: String::new(),
            vram_mb: 12 * 1024,
            ram_mb: 32 * 1024,
            logical_cpus: logical,
            fast_cpus: logical,
            hybrid_cpu: false,
            rebar_capable: false,
        }
    }
}

/// Named optimization preset (`VICTORY_PERF_PROFILE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PerfProfile {
    /// Inspect GPU vendor, VRAM, RAM, and CPU topology and choose the best baseline.
    #[default]
    Auto,
    /// Proven balanced defaults for 12 GB GPUs and 8+ thread CPUs.
    Balanced,
    /// Tighter VRAM packing and smaller texture blocks for 6-10 GB cards.
    LowVram,
    /// Generous card-resident shadow buffers and pools for 16-24+ GB cards.
    HighVram,
    /// Tuned for AMD RDNA2/RDNA3 (native wave64, split-submit headroom, RDNA residency).
    AmdRdna,
    /// Tuned for NVIDIA RTX (wave32 host-float, WIDE vector loads, DLSS-friendly pacing).
    NvidiaRtx,
    /// Enthusiast preset enabling experimental high-upside paths alongside proven defaults.
    MaxFps,
    /// Conservative baseline disabling experimental paths for troubleshooting and A/B tests.
    Safe,
}

impl PerfProfile {
    /// Parses a case-insensitive profile name (`auto`, `balanced`, `low-vram`,
    /// `high-vram`, `amd-rdna`, `nvidia-rtx`, `max-fps`, `safe`).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Some(Self::Auto),
            "balanced" | "default" => Some(Self::Balanced),
            "low-vram" | "low_vram" | "lowvram" | "8gb" => Some(Self::LowVram),
            "high-vram" | "high_vram" | "highvram" | "16gb" | "24gb" => Some(Self::HighVram),
            "amd-rdna" | "amd_rdna" | "amd" | "rdna" => Some(Self::AmdRdna),
            "nvidia-rtx" | "nvidia_rtx" | "nvidia" | "rtx" => Some(Self::NvidiaRtx),
            "max-fps" | "max_fps" | "maxfps" | "experimental" | "turbo" => Some(Self::MaxFps),
            "safe" | "conservative" | "compat" => Some(Self::Safe),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Balanced => "balanced",
            Self::LowVram => "low-vram",
            Self::HighVram => "high-vram",
            Self::AmdRdna => "amd-rdna",
            Self::NvidiaRtx => "nvidia-rtx",
            Self::MaxFps => "max-fps",
            Self::Safe => "safe",
        }
    }

    /// Reads `VICTORY_PERF_PROFILE` from the environment, falling back to `Auto`.
    pub fn from_env() -> Self {
        std::env::var("VICTORY_PERF_PROFILE")
            .ok()
            .and_then(|v| Self::parse(&v))
            .unwrap_or(Self::Auto)
    }
}

impl fmt::Display for PerfProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Shader optimization preset (`VICTORY_SHADER_OPT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderOptMode {
    /// Standard proven passes (`DEAD | FOLD | REUSE | FACTS | LOADS | FIRST`).
    Standard,
    /// Standard passes plus `WIDE` (`x4` vector buffer load coalescing).
    Wide,
}

/// Concrete tuning knobs resolved from [`PerfProfile`], [`HardwareSpec`], and
/// explicit `VICTORY_*` overrides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerfTuning {
    /// Requested profile.
    pub requested_profile: PerfProfile,
    /// Concrete non-`Auto` baseline selected.
    pub effective_profile: PerfProfile,

    // --- Phase 1: CPU submitting thread, watch & guards ---
    /// Use 64-way address-striped guard epoch tracking (`VICTORY_GUARD_SHARDS`).
    pub guard_shards: bool,
    /// Use lock-free two-level atomic write-watch journal fast path (`VICTORY_WATCH_FAST`).
    pub watch_fast_journal: bool,
    /// Gap threshold (KiB) when coalescing adjacent `GetWriteWatch` ranges (`VICTORY_WATCH_COALESCE_KB`).
    pub watch_coalesce_kb: usize,
    /// Short spin-wait (µs) before parking helper refresh workers (`VICTORY_WIDE_SPIN_US`).
    pub wide_spin_us: u32,
    /// Sort parallel buffer refreshes by descending byte size (`VICTORY_WIDE_LPT`).
    pub wide_lpt_schedule: bool,
    /// Single-pass fused AVX2 diff-compare + staging update (`VICTORY_FUSED_DIFF_COPY`).
    pub fused_diff_copy: bool,
    /// Experimental: auto-promote repeatedly faulting 64 KiB blocks to lock-free hot ring (`VICTORY_HOT_RING_PROMOTE`).
    pub hot_ring_promote: bool,
    /// Experimental: double-buffered 2-stage submission pipeline (`VICTORY_SUBMIT_PIPELINE`).
    pub submit_pipeline: bool,

    // --- Phase 2: VRAM pool packing, residency & commit trimming ---
    /// Use size-class segregated VRAM texture pools (`VICTORY_POOL_SEGREGATED`).
    pub pool_segregated: bool,
    /// Cut texture pieces from the fullest fitting block (`VICTORY_POOL_PACK`).
    pub pool_pack: bool,
    /// Default large VRAM texture block size in MiB (`VICTORY_TEXTURE_BLOCK_MB`).
    pub texture_block_mb: u64,
    /// Seconds of inactivity before trimming excess idle pool/send buffers (`VICTORY_ALLOCATOR_TRIM_S`).
    pub allocator_trim_s: u64,
    /// Prioritize frequently sampled PC-memory textures when promoting back to VRAM (`VICTORY_TEXTURES_BACK_LRU`).
    pub textures_back_lru: bool,
    /// Target VRAM headroom reserve in MiB (`VICTORY_VRAM_HEADROOM_MB`).
    pub vram_headroom_mb: u64,

    // --- Phase 3: Streaming, BCPack & pipeline warming ---
    /// Fast scratch-reusing decoupled BCPack rANS decoder (`VICTORY_BCPACK_FAST`).
    pub bcpack_fast: bool,
    /// Pin DirectStorage decompression workers to efficiency cores on hybrid CPUs (`VICTORY_DSTORAGE_PIN_ECORES`).
    pub dstorage_pin_ecores: bool,
    /// Adaptive frame-time yield threshold (ms) for DirectStorage workers (`VICTORY_DSTORAGE_YIELD_MS`).
    pub dstorage_yield_ms: u32,
    /// Warm pipelines sorted by draw frequency (`VICTORY_WARM_PRIORITY`).
    pub warm_priority: bool,

    // --- Phase 4: GPU execution, async compute & shaders ---
    /// Experimental: enable real D3D12 async compute queue for eligible compute lists (`VICTORY_ASYNC_QUEUE`).
    pub async_compute_queue: bool,
    /// Experimental: forward reads behind placed copies on the card (`VICTORY_PLACED_READS`).
    pub placed_reads: bool,
    /// Coalesce per-submission scatter dispatches (`VICTORY_SCATTER_MEGA`).
    pub scatter_mega: bool,
    /// Experimental: parallel multi-threaded ReBAR ring for hot uploads <= 16 MiB (`VICTORY_SEND_REBAR_FAST`).
    pub send_rebar_fast: bool,
    /// Shader optimizer pass mode (`VICTORY_SHADER_OPT`).
    pub shader_opt: ShaderOptMode,
    /// Experimental: opt-in fast-math relaxation for non-precision-critical passes (`VICTORY_SHADER_FAST_MATH`).
    pub shader_fast_math: bool,
}

impl PerfTuning {
    /// Resolves a concrete [`PerfTuning`] from a profile and hardware spec without
    /// reading process environment variables.
    pub fn resolve(requested: PerfProfile, hw: &HardwareSpec) -> Self {
        let effective = match requested {
            PerfProfile::Auto => choose_auto_profile(hw),
            other => other,
        };

        // Proven balanced baseline (zero-risk defaults across all hardware).
        let mut t = Self {
            requested_profile: requested,
            effective_profile: effective,
            guard_shards: true,
            watch_fast_journal: true,
            watch_coalesce_kb: 256,
            wide_spin_us: if hw.logical_cpus >= 6 { 50 } else { 0 },
            wide_lpt_schedule: true,
            fused_diff_copy: true,
            hot_ring_promote: false,
            submit_pipeline: false,
            pool_segregated: true,
            pool_pack: hw.vram_mb <= 16 * 1024,
            texture_block_mb: if hw.vram_mb <= 10 * 1024 { 32 } else { 64 },
            allocator_trim_s: 15,
            textures_back_lru: true,
            vram_headroom_mb: 256,
            bcpack_fast: true,
            dstorage_pin_ecores: hw.hybrid_cpu,
            dstorage_yield_ms: 28,
            warm_priority: true,
            async_compute_queue: false,
            placed_reads: false,
            scatter_mega: true,
            send_rebar_fast: false,
            shader_opt: match hw.gpu_vendor {
                GpuVendor::Nvidia | GpuVendor::Intel => ShaderOptMode::Wide,
                GpuVendor::Amd | GpuVendor::Unknown => ShaderOptMode::Standard,
            },
            shader_fast_math: false,
        };

        match effective {
            PerfProfile::Auto | PerfProfile::Balanced => {}
            PerfProfile::LowVram => {
                t.pool_segregated = true;
                t.pool_pack = true;
                t.texture_block_mb = 16;
                t.allocator_trim_s = 10;
                t.vram_headroom_mb = 384;
                t.textures_back_lru = true;
            }
            PerfProfile::HighVram => {
                t.pool_segregated = true;
                t.pool_pack = false;
                t.texture_block_mb = 64;
                t.allocator_trim_s = 30;
                t.vram_headroom_mb = 256;
                t.wide_spin_us = if hw.logical_cpus >= 8 { 75 } else { t.wide_spin_us };
            }
            PerfProfile::AmdRdna => {
                t.shader_opt = ShaderOptMode::Standard;
                t.vram_headroom_mb = if hw.vram_mb <= 12 * 1024 { 384 } else { 256 };
                t.pool_pack = hw.vram_mb <= 16 * 1024;
            }
            PerfProfile::NvidiaRtx => {
                t.shader_opt = ShaderOptMode::Wide;
                t.pool_pack = hw.vram_mb <= 16 * 1024;
                t.texture_block_mb = if hw.vram_mb <= 10 * 1024 { 16 } else if hw.vram_mb <= 12 * 1024 { 32 } else { 64 };
            }
            PerfProfile::MaxFps => {
                t.wide_spin_us = if hw.logical_cpus >= 6 { 100 } else { 25 };
                t.hot_ring_promote = true;
                t.submit_pipeline = true;
                t.async_compute_queue = true;
                t.placed_reads = true;
                t.send_rebar_fast = hw.rebar_capable;
                t.shader_opt = ShaderOptMode::Wide;
            }
            PerfProfile::Safe => {
                t.guard_shards = false;
                t.watch_fast_journal = false;
                t.watch_coalesce_kb = 0;
                t.wide_spin_us = 0;
                t.wide_lpt_schedule = false;
                t.fused_diff_copy = false;
                t.hot_ring_promote = false;
                t.submit_pipeline = false;
                t.pool_segregated = false;
                t.pool_pack = false;
                t.texture_block_mb = 64;
                t.allocator_trim_s = 0;
                t.textures_back_lru = false;
                t.bcpack_fast = false;
                t.dstorage_pin_ecores = false;
                t.dstorage_yield_ms = 0;
                t.warm_priority = false;
                t.async_compute_queue = false;
                t.placed_reads = false;
                t.scatter_mega = false;
                t.send_rebar_fast = false;
                t.shader_opt = ShaderOptMode::Standard;
                t.shader_fast_math = false;
            }
        }

        t
    }

    /// Resolves from `requested` + `hw` and applies explicit `VICTORY_*` overrides
    /// via `env` (allowing deterministic testing without mutating global env vars).
    pub fn resolve_with_env(
        requested: PerfProfile,
        hw: &HardwareSpec,
        env: impl Fn(&str) -> Option<std::ffi::OsString>,
    ) -> Self {
        let profile = env("VICTORY_PERF_PROFILE")
            .and_then(|v| v.to_str().and_then(PerfProfile::parse))
            .unwrap_or(requested);
        let mut t = Self::resolve(profile, hw);

        apply_bool(&env, "VICTORY_GUARD_SHARDS", &mut t.guard_shards);
        apply_bool(&env, "VICTORY_WATCH_FAST", &mut t.watch_fast_journal);
        apply_usize(&env, "VICTORY_WATCH_COALESCE_KB", &mut t.watch_coalesce_kb, 0, 4096);
        apply_u32(&env, "VICTORY_WIDE_SPIN_US", &mut t.wide_spin_us, 0, 500);
        apply_bool(&env, "VICTORY_WIDE_LPT", &mut t.wide_lpt_schedule);
        apply_bool(&env, "VICTORY_FUSED_DIFF_COPY", &mut t.fused_diff_copy);
        apply_bool(&env, "VICTORY_HOT_RING_PROMOTE", &mut t.hot_ring_promote);
        apply_bool(&env, "VICTORY_SUBMIT_PIPELINE", &mut t.submit_pipeline);
        apply_bool(&env, "VICTORY_POOL_SEGREGATED", &mut t.pool_segregated);
        apply_bool(&env, "VICTORY_POOL_PACK", &mut t.pool_pack);
        if let Some(mb) = env("VICTORY_TEXTURE_BLOCK_MB")
            .and_then(|v| v.to_str()?.trim().parse::<u64>().ok())
            .filter(|mb| mb.is_power_of_two() && (8..=256).contains(mb))
        {
            t.texture_block_mb = mb;
        }
        apply_u64(&env, "VICTORY_ALLOCATOR_TRIM_S", &mut t.allocator_trim_s, 0, 600);
        apply_bool(&env, "VICTORY_TEXTURES_BACK_LRU", &mut t.textures_back_lru);
        apply_u64(&env, "VICTORY_VRAM_HEADROOM_MB", &mut t.vram_headroom_mb, 64, 2048);
        apply_bool(&env, "VICTORY_BCPACK_FAST", &mut t.bcpack_fast);
        apply_bool(&env, "VICTORY_DSTORAGE_PIN_ECORES", &mut t.dstorage_pin_ecores);
        apply_u32(&env, "VICTORY_DSTORAGE_YIELD_MS", &mut t.dstorage_yield_ms, 0, 200);
        apply_bool(&env, "VICTORY_WARM_PRIORITY", &mut t.warm_priority);
        if let Some(v) = env("VICTORY_ASYNC_QUEUE") {
            let s = v.to_string_lossy();
            if s == "1" {
                t.async_compute_queue = true;
            } else if s == "0" || s == "plan" {
                t.async_compute_queue = false;
            }
        }
        apply_bool(&env, "VICTORY_PLACED_READS", &mut t.placed_reads);
        apply_bool(&env, "VICTORY_SCATTER_MEGA", &mut t.scatter_mega);
        apply_bool(&env, "VICTORY_SEND_REBAR_FAST", &mut t.send_rebar_fast);
        apply_bool(&env, "VICTORY_SHADER_FAST_MATH", &mut t.shader_fast_math);
        if let Some(v) = env("VICTORY_SHADER_OPT") {
            let s = v.to_string_lossy();
            if let Ok(bits) = s.trim().parse::<u32>() {
                t.shader_opt = if bits & 64 != 0 {
                    ShaderOptMode::Wide
                } else {
                    ShaderOptMode::Standard
                };
            }
        }
        t
    }

    /// Resolves using live process environment variables.
    pub fn from_env(hw: &HardwareSpec) -> Self {
        Self::resolve_with_env(PerfProfile::Auto, hw, |k| std::env::var_os(k))
    }

    /// Concise human-readable summary for logs and `victory config`.
    pub fn summary(&self) -> String {
        format!(
            "profile={} (effective={}), guard_shards={}, watch_fast={} (coalesce={}KB), wide_spin={}us, \
             fused_diff_copy={}, pool_segregated={} (pack={}, block={}MB), trim={}s, bcpack_fast={}, \
             dstorage_ecores={}, async_queue={}, placed_reads={}, hot_ring={}, scatter_mega={}, rebar_fast={}",
            self.requested_profile,
            self.effective_profile,
            u8::from(self.guard_shards),
            u8::from(self.watch_fast_journal),
            self.watch_coalesce_kb,
            self.wide_spin_us,
            u8::from(self.fused_diff_copy),
            u8::from(self.pool_segregated),
            u8::from(self.pool_pack),
            self.texture_block_mb,
            self.allocator_trim_s,
            u8::from(self.bcpack_fast),
            u8::from(self.dstorage_pin_ecores),
            u8::from(self.async_compute_queue),
            u8::from(self.placed_reads),
            u8::from(self.hot_ring_promote),
            u8::from(self.scatter_mega),
            u8::from(self.send_rebar_fast),
        )
    }
}

fn choose_auto_profile(hw: &HardwareSpec) -> PerfProfile {
    if hw.vram_mb <= 10 * 1024 {
        PerfProfile::LowVram
    } else if hw.vram_mb >= 16 * 1024 {
        match hw.gpu_vendor {
            GpuVendor::Amd => PerfProfile::AmdRdna,
            _ => PerfProfile::HighVram,
        }
    } else {
        match hw.gpu_vendor {
            GpuVendor::Amd => PerfProfile::AmdRdna,
            GpuVendor::Nvidia => PerfProfile::NvidiaRtx,
            _ => PerfProfile::Balanced,
        }
    }
}

fn parse_bool(val: &OsStr) -> Option<bool> {
    match val.to_str()?.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn apply_bool(
    env: &impl Fn(&str) -> Option<std::ffi::OsString>,
    key: &str,
    dst: &mut bool,
) {
    if let Some(v) = env(key).and_then(|s| parse_bool(&s)) {
        *dst = v;
    }
}

fn apply_usize(
    env: &impl Fn(&str) -> Option<std::ffi::OsString>,
    key: &str,
    dst: &mut usize,
    min: usize,
    max: usize,
) {
    if let Some(v) = env(key).and_then(|s| s.to_str()?.trim().parse::<usize>().ok()) {
        *dst = v.clamp(min, max);
    }
}

fn apply_u32(
    env: &impl Fn(&str) -> Option<std::ffi::OsString>,
    key: &str,
    dst: &mut u32,
    min: u32,
    max: u32,
) {
    if let Some(v) = env(key).and_then(|s| s.to_str()?.trim().parse::<u32>().ok()) {
        *dst = v.clamp(min, max);
    }
}

fn apply_u64(
    env: &impl Fn(&str) -> Option<std::ffi::OsString>,
    key: &str,
    dst: &mut u64,
    min: u64,
    max: u64,
) {
    if let Some(v) = env(key).and_then(|s| s.to_str()?.trim().parse::<u64>().ok()) {
        *dst = v.clamp(min, max);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    #[test]
    fn auto_profile_adapts_to_vendor_and_vram() {
        let rtx_8gb = HardwareSpec {
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 8 * 1024,
            logical_cpus: 16,
            fast_cpus: 8,
            hybrid_cpu: true,
            ..Default::default()
        };
        let t = PerfTuning::resolve(PerfProfile::Auto, &rtx_8gb);
        assert_eq!(t.effective_profile, PerfProfile::LowVram);
        assert_eq!(t.texture_block_mb, 16);
        assert!(t.pool_pack);
        assert!(t.dstorage_pin_ecores);
        assert!(!t.async_compute_queue);

        let rtx_12gb = HardwareSpec {
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 12 * 1024,
            logical_cpus: 16,
            fast_cpus: 16,
            hybrid_cpu: false,
            ..Default::default()
        };
        let t = PerfTuning::resolve(PerfProfile::Auto, &rtx_12gb);
        assert_eq!(t.effective_profile, PerfProfile::NvidiaRtx);
        assert_eq!(t.texture_block_mb, 32);
        assert_eq!(t.shader_opt, ShaderOptMode::Wide);
        assert!(!t.dstorage_pin_ecores);

        let amd_24gb = HardwareSpec {
            gpu_vendor: GpuVendor::Amd,
            vram_mb: 24 * 1024,
            logical_cpus: 24,
            fast_cpus: 8,
            hybrid_cpu: true,
            ..Default::default()
        };
        let t = PerfTuning::resolve(PerfProfile::Auto, &amd_24gb);
        assert_eq!(t.effective_profile, PerfProfile::AmdRdna);
        assert_eq!(t.shader_opt, ShaderOptMode::Standard);
        assert!(!t.pool_pack);
    }

    #[test]
    fn max_fps_and_safe_profiles_toggle_experimental_and_proven_paths() {
        let hw = HardwareSpec {
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 16 * 1024,
            logical_cpus: 16,
            fast_cpus: 16,
            rebar_capable: true,
            ..Default::default()
        };
        let max_fps = PerfTuning::resolve(PerfProfile::MaxFps, &hw);
        assert!(max_fps.async_compute_queue);
        assert!(max_fps.placed_reads);
        assert!(max_fps.hot_ring_promote);
        assert!(max_fps.submit_pipeline);
        assert!(max_fps.send_rebar_fast);

        let safe = PerfTuning::resolve(PerfProfile::Safe, &hw);
        assert!(!safe.guard_shards);
        assert!(!safe.watch_fast_journal);
        assert!(!safe.fused_diff_copy);
        assert!(!safe.pool_segregated);
        assert!(!safe.bcpack_fast);
        assert!(!safe.async_compute_queue);
    }

    #[test]
    fn explicit_env_vars_override_profile_defaults() {
        let hw = HardwareSpec::default();
        let env = |k: &str| match k {
            "VICTORY_PERF_PROFILE" => Some(OsString::from("low-vram")),
            "VICTORY_TEXTURE_BLOCK_MB" => Some(OsString::from("64")),
            "VICTORY_ASYNC_QUEUE" => Some(OsString::from("1")),
            "VICTORY_GUARD_SHARDS" => Some(OsString::from("0")),
            "VICTORY_WIDE_SPIN_US" => Some(OsString::from("120")),
            _ => None,
        };
        let t = PerfTuning::resolve_with_env(PerfProfile::Balanced, &hw, env);
        assert_eq!(t.effective_profile, PerfProfile::LowVram);
        assert_eq!(t.texture_block_mb, 64);
        assert!(t.async_compute_queue);
        assert!(!t.guard_shards);
        assert_eq!(t.wide_spin_us, 120);
    }

    #[test]
    fn pci_vendor_classification_and_profile_parsing() {
        assert_eq!(GpuVendor::from_pci_id(0x10DE), GpuVendor::Nvidia);
        assert_eq!(GpuVendor::from_pci_id(0x1002), GpuVendor::Amd);
        assert_eq!(GpuVendor::from_pci_id(0x8086), GpuVendor::Intel);
        assert_eq!(GpuVendor::from_pci_id(0x0000), GpuVendor::Unknown);
        assert_eq!(PerfProfile::parse("NVIDIA-RTX"), Some(PerfProfile::NvidiaRtx));
        assert_eq!(PerfProfile::parse("max_fps"), Some(PerfProfile::MaxFps));
        assert_eq!(PerfProfile::parse("bogus"), None);
    }
}
