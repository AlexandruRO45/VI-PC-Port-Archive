//! gpuprobe: what D3D12 can this PC really do, and which DLLs provide it?
//!
//! Prints hardware and driver facts only (adapters, feature levels, shader
//! model, wave sizes, mesh-shader and raytracing tiers, loaded DLL paths).
//!
//! Usage: gpuprobe [--warp-dll <path to d3d10warp.dll>]
//!
//! `--warp-dll` loads that WARP build into the process before DXGI is used,
//! so a name-only load of d3d10warp.dll finds it already loaded. Whether
//! DXGI then really uses it is what the module list at the end shows.

use windows::core::{w, Interface, PCWSTR};
use windows::Win32::Graphics::Direct3D::{
    D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_12_0,
    D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_2, D3D_SHADER_MODEL,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW, LoadLibraryW};

#[cfg(agility)]
const fn parse_u32(s: &str) -> u32 {
    let b = s.as_bytes();
    let mut i = 0;
    let mut v = 0u32;
    while i < b.len() {
        v = v * 10 + (b[i] - b'0') as u32;
        i += 1;
    }
    v
}

#[cfg(agility)]
#[no_mangle]
pub static D3D12SDKVersion: u32 = parse_u32(env!("GPUPROBE_SDK_VERSION"));

#[cfg(agility)]
#[repr(transparent)]
pub struct CStrPtr(pub *const u8);
#[cfg(agility)]
unsafe impl Sync for CStrPtr {}

#[cfg(agility)]
#[no_mangle]
pub static D3D12SDKPath: CStrPtr = CStrPtr(b".\\D3D12\\\0".as_ptr());

fn hr(e: &windows::core::Error) -> String {
    format!("{:#010x}", e.code().0 as u32)
}

fn utf16(buf: &[u16]) -> String {
    let n = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..n])
}

fn report_device(device: &ID3D12Device) {
    // Highest shader model: ask for 6.9 downward until the runtime accepts.
    let mut found = None;
    for v in (0x60..=0x69).rev() {
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL(v),
        };
        let ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut model).cast(),
                size_of_val(&model) as u32,
            )
        };
        if ok.is_ok() {
            found = Some(model.HighestShaderModel.0);
            break;
        }
    }
    match found {
        Some(v) => println!("    highest shader model : {}.{}", v >> 4, v & 15),
        None => println!("    highest shader model : query failed"),
    }

    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    if unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut o).cast(),
            size_of_val(&o) as u32,
        )
    }
    .is_ok()
    {
        println!(
            "    resource binding tier: {}   tiled resources tier: {}   heap tier: {}",
            o.ResourceBindingTier.0, o.TiledResourcesTier.0, o.ResourceHeapTier.0
        );
    }
    let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    if unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1,
            (&raw mut o1).cast(),
            size_of_val(&o1) as u32,
        )
    }
    .is_ok()
    {
        println!(
            "    wave ops: {}   wave lanes: {}..{}",
            o1.WaveOps.as_bool(),
            o1.WaveLaneCountMin,
            o1.WaveLaneCountMax
        );
    }
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    if unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut o5).cast(),
            size_of_val(&o5) as u32,
        )
    }
    .is_ok()
    {
        println!("    raytracing tier      : {}", o5.RaytracingTier.0);
    }
    let mut o7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    if unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS7,
            (&raw mut o7).cast(),
            size_of_val(&o7) as u32,
        )
    }
    .is_ok()
    {
        println!("    mesh shader tier     : {}", o7.MeshShaderTier.0);
    }
    let mut o16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    if unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS16,
            (&raw mut o16).cast(),
            size_of_val(&o16) as u32,
        )
    }
    .is_ok()
    {
        println!(
            "    GPU upload heap      : {}",
            o16.GPUUploadHeapSupported.as_bool()
        );
    }
}

fn probe_adapter(label: &str, adapter: &IDXGIAdapter) {
    println!("\n[{label}]");
    if let Ok(a1) = adapter.cast::<IDXGIAdapter1>() {
        if let Ok(d) = unsafe { a1.GetDesc1() } {
            println!("  name        : {}", utf16(&d.Description));
            println!(
                "  vendor/dev  : {:#06x}/{:#06x}   software: {}",
                d.VendorId,
                d.DeviceId,
                d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0
            );
            println!(
                "  memory      : dedicated {} MiB, shared {} MiB",
                d.DedicatedVideoMemory >> 20,
                d.SharedSystemMemory >> 20
            );
        }
    }
    let levels: [(D3D_FEATURE_LEVEL, &str); 5] = [
        (D3D_FEATURE_LEVEL_12_2, "12_2"),
        (D3D_FEATURE_LEVEL_12_1, "12_1"),
        (D3D_FEATURE_LEVEL_12_0, "12_0"),
        (D3D_FEATURE_LEVEL_11_1, "11_1"),
        (D3D_FEATURE_LEVEL_11_0, "11_0"),
    ];
    let mut kept: Option<ID3D12Device> = None;
    for (level, name) in levels {
        let mut device: Option<ID3D12Device> = None;
        match unsafe { D3D12CreateDevice(adapter, level, &mut device) } {
            Ok(()) => {
                println!("  D3D12 device at feature level {name}: OK");
                kept = device;
                break;
            }
            Err(e) => println!(
                "  D3D12 device at feature level {name}: failed ({})",
                hr(&e)
            ),
        }
    }
    match kept {
        Some(device) => report_device(&device),
        None => println!("  no D3D12 device could be created on this adapter"),
    }
}

fn main() {
    println!("== gpuprobe ==");
    #[cfg(agility)]
    println!("Agility SDK exports: present, D3D12SDKVersion = {D3D12SDKVersion}");
    #[cfg(not(agility))]
    println!("Agility SDK exports: none (using the D3D12 that ships with Windows)");

    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--warp-dll") {
        match args.get(i + 1) {
            Some(path) => {
                let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
                match unsafe { LoadLibraryW(PCWSTR(wide.as_ptr())) } {
                    Ok(_) => println!("preloaded WARP DLL: {path}"),
                    Err(e) => println!("could not preload {path}: {}", hr(&e)),
                }
            }
            None => println!("--warp-dll needs a path"),
        }
    }

    let factory: IDXGIFactory4 = match unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) } {
        Ok(f) => f,
        Err(e) => {
            println!("CreateDXGIFactory2 failed ({})", hr(&e));
            return;
        }
    };

    let mut i = 0;
    while let Ok(adapter) = unsafe { factory.EnumAdapters(i) } {
        probe_adapter(&format!("adapter {i}"), &adapter);
        i += 1;
    }
    if i == 0 {
        println!("\nno hardware adapters were enumerated");
    }

    match unsafe { factory.EnumWarpAdapter::<IDXGIAdapter>() } {
        Ok(warp) => probe_adapter("WARP (software) adapter", &warp),
        Err(e) => println!("\nEnumWarpAdapter failed ({})", hr(&e)),
    }

    println!("\n== loaded DLLs (path and size show which copy was used) ==");
    for (name, wide) in [
        ("d3d12.dll", w!("d3d12.dll")),
        ("d3d12core.dll", w!("d3d12core.dll")),
        ("d3d10warp.dll", w!("d3d10warp.dll")),
        ("d3d12sdklayers.dll", w!("d3d12sdklayers.dll")),
        ("dxgi.dll", w!("dxgi.dll")),
    ] {
        match unsafe { GetModuleHandleW(wide) } {
            Ok(h) => {
                let mut buf = [0u16; 520];
                let n = unsafe { GetModuleFileNameW(Some(h), &mut buf) } as usize;
                let path = String::from_utf16_lossy(&buf[..n.min(buf.len())]);
                let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                println!("  {name:<20} {path}  ({size} bytes)");
            }
            Err(_) => println!("  {name:<20} not loaded"),
        }
    }
}
