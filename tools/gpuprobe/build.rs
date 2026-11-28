// Optional Agility SDK exports.
//
// Build with the SDK version you downloaded to make this program export the
// two symbols D3D12 looks for in the .exe (see tools/README.md):
//
//     $env:GPUPROBE_SDK_VERSION = "614"
//     cargo build --release
//
// Without the variable the program is built as a plain app, which uses the
// D3D12 that ships with Windows.
fn main() {
    println!("cargo:rustc-check-cfg=cfg(agility)");
    println!("cargo:rerun-if-env-changed=GPUPROBE_SDK_VERSION");
    if std::env::var("GPUPROBE_SDK_VERSION").is_ok() {
        println!("cargo:rustc-cfg=agility");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
    }
}
