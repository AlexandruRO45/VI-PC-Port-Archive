//! Exports the D3D12 Agility SDK opt-in symbols (`D3D12SDKVersion`,
//! `D3D12SDKPath`, defined in `src/main.rs`) from `victory.exe`, so the
//! system D3D12 loader picks up a newer `D3D12Core.dll` on Windows 10.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    if windows && msvc {
        println!("cargo:rustc-link-arg-bin=victory=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bin=victory=/EXPORT:D3D12SDKPath,DATA");
    }
}
