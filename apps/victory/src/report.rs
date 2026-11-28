//! A shareable, read-only snapshot for comparing runs. Missing fields are
//! unknown or unset. Never serialize the config or the environment wholesale.

use anyhow::Result;
use serde::Serialize;

use crate::Console;

#[derive(Serialize)]
struct Report {
    schema_version: u32,
    victory_version: &'static str,
    target_os: &'static str,
    target_arch: &'static str,
    available_parallelism: Option<usize>,
    #[cfg(target_arch = "x86_64")]
    cpu_model: Option<String>,
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
    settings: Settings,
    #[cfg(windows)]
    memory: Option<Memory>,
    #[cfg(windows)]
    gpu: Option<Gpu>,
}

#[derive(Serialize)]
struct Settings {
    console: Console,
    diagnostics_build: bool,
    fidelityfx_dir_configured: bool,
    #[cfg(windows)]
    window_max_pixels: Option<(i32, i32)>,
}

#[cfg(windows)]
#[derive(Serialize)]
struct Memory {
    physical_total_bytes: u64,
    physical_available_bytes: u64,
    process_commit_available_bytes: u64,
}

#[cfg(windows)]
#[derive(Serialize)]
struct Gpu {
    name: String,
    software: bool,
    dxgi_umd_version: Option<String>,
    dedicated_video_bytes: usize,
    shared_system_bytes: usize,
    local_budget_bytes: Option<u64>,
    local_process_usage_bytes: Option<u64>,
    nonlocal_budget_bytes: Option<u64>,
    nonlocal_process_usage_bytes: Option<u64>,
    uma: Option<bool>,
    wave_lane_range: Option<[u32; 2]>,
}

pub(super) fn run(console: Console) -> Result<()> {
    let cfg = victory_core::Config::load().map_err(|_| {
        anyhow::anyhow!("could not load configuration; run victory config for details")
    })?;
    let report = Report {
        schema_version: 1,
        victory_version: env!("CARGO_PKG_VERSION"),
        target_os: std::env::consts::OS,
        target_arch: std::env::consts::ARCH,
        available_parallelism: std::thread::available_parallelism()
            .ok()
            .map(|n| n.get()),
        #[cfg(target_arch = "x86_64")]
        cpu_model: cpu_model(),
        #[cfg(target_arch = "x86_64")]
        avx2: std::arch::is_x86_feature_detected!("avx2"),
        settings: Settings {
            console,
            diagnostics_build: cfg!(feature = "diagnostics"),
            fidelityfx_dir_configured: cfg.fidelityfx_dir.is_some(),
            #[cfg(windows)]
            window_max_pixels: std::env::var("VICTORY_WINDOW_MAX")
                .ok()
                .and_then(|v| victory_hle::modules::lifecycle::parse_window_limit(&v)),
        },
        #[cfg(windows)]
        memory: memory(),
        #[cfg(windows)]
        gpu: gpu(),
    };
    print!("{}", toml::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(target_arch = "x86_64")]
fn cpu_model() -> Option<String> {
    // SAFETY: CPUID is available on x86-64. Rust 1.88 requires an unsafe
    // call, while the pinned toolchain declares this intrinsic safe.
    #[allow(unused_unsafe)]
    let cpuid = |leaf| unsafe { std::arch::x86_64::__cpuid(leaf) };

    // These three optional leaves hold the 48-byte processor brand string.
    if cpuid(0x8000_0000).eax < 0x8000_0004 {
        return None;
    }
    let mut bytes = Vec::with_capacity(48);
    for leaf in 0x8000_0002..=0x8000_0004 {
        let r = cpuid(leaf);
        for word in [r.eax, r.ebx, r.ecx, r.edx] {
            bytes.extend(word.to_le_bytes());
        }
    }
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let model = std::str::from_utf8(&bytes[..end]).ok()?.trim();
    (!model.is_empty()).then(|| model.to_owned())
}

#[cfg(windows)]
fn memory() -> Option<Memory> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: status is writable and initialized with its size.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(Memory {
        physical_total_bytes: status.ullTotalPhys,
        physical_available_bytes: status.ullAvailPhys,
        process_commit_available_bytes: status.ullAvailPageFile,
    })
}

/// A Windows file version consists of four unsigned 16-bit fields.
#[cfg(windows)]
fn umd_version(packed: i64) -> Option<String> {
    let words = packed as u64;
    if words == 0 {
        return None;
    }
    Some(format!(
        "{}.{}.{}.{}",
        (words >> 48) as u16,
        (words >> 32) as u16,
        (words >> 16) as u16,
        words as u16
    ))
}

#[cfg(windows)]
fn gpu() -> Option<Gpu> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_D3D12_OPTIONS1,
        D3D12_FEATURE_DATA_ARCHITECTURE, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    let device = victory_gpu::open_run_device().ok()?;
    // SAFETY: read-only DXGI queries. The LUID is from this device.
    let adapter: IDXGIAdapter1 = unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        factory.EnumAdapterByLuid(device.GetAdapterLuid()).ok()?
    };
    // SAFETY: queries a live adapter for its description.
    let desc = unsafe { adapter.GetDesc1() }.ok()?;
    let name = desc
        .Description
        .split(|&c| c == 0)
        .next()
        .unwrap_or_default();
    // SAFETY: DXGI accepts IDXGIDevice's IID to query this adapter's UMD version.
    let dxgi_umd_version = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
        .ok()
        .and_then(umd_version);
    let budget_adapter = adapter.cast::<IDXGIAdapter3>().ok();
    let segment_info = |segment| {
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: the query fills this output structure for node zero.
        unsafe {
            budget_adapter
                .as_ref()?
                .QueryVideoMemoryInfo(0, segment, &mut info)
        }
        .ok()?;
        Some(info)
    };
    let local = segment_info(DXGI_MEMORY_SEGMENT_GROUP_LOCAL);
    let nonlocal = segment_info(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL);
    let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE::default();
    let mut wave = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: each query takes the matching initialized structure and byte size.
    let (arch_known, wave_known) = unsafe {
        (
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_ARCHITECTURE,
                    (&raw mut arch).cast(),
                    size_of_val(&arch) as u32,
                )
                .is_ok(),
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS1,
                    (&raw mut wave).cast(),
                    size_of_val(&wave) as u32,
                )
                .is_ok(),
        )
    };
    Some(Gpu {
        name: String::from_utf16_lossy(name),
        software: desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        dxgi_umd_version,
        dedicated_video_bytes: desc.DedicatedVideoMemory,
        shared_system_bytes: desc.SharedSystemMemory,
        local_budget_bytes: local.map(|m| m.Budget),
        local_process_usage_bytes: local.map(|m| m.CurrentUsage),
        nonlocal_budget_bytes: nonlocal.map(|m| m.Budget),
        nonlocal_process_usage_bytes: nonlocal.map(|m| m.CurrentUsage),
        uma: arch_known.then_some(arch.UMA.as_bool()),
        wave_lane_range: (wave_known && wave.WaveOps.as_bool())
            .then_some([wave.WaveLaneCountMin, wave.WaveLaneCountMax]),
    })
}

#[cfg(all(test, windows))]
mod tests {
    use super::umd_version;

    #[test]
    fn version_preserves_all_four_unsigned_words_and_omits_unknown() {
        assert_eq!(
            umd_version(0x0020_0000_0010_084c).as_deref(),
            Some("32.0.16.2124")
        );
        assert_eq!(umd_version(-1).as_deref(), Some("65535.65535.65535.65535"));
        assert_eq!(umd_version(0), None);
    }
}
