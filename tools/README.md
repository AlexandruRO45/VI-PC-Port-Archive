# tools: data-gathering helpers for the low-end-warp work

Three small standalone programs. Each is its own Cargo project (not part of the
main workspace, so the main build and its `--locked` setup are unaffected).
None of them writes files, and none prints game bytes, addresses or
disassembly. They print totals and hardware facts only, in line with
[docs/asset-policy.md](../docs/asset-policy.md).

Build any of them from its folder with `cargo build --release`. The first build
creates a `Cargo.lock` and needs network access to fetch crates.

| Tool | Question it answers |
| --- | --- |
| `cpuscan` | Which CPU extensions does the title's code use, and how many sites are there? |
| `gpuprobe` | Which D3D12 adapters, feature levels and shader models does this PC offer, and which D3D12 / WARP DLLs get loaded? |
| `vehtest` | Can an exception handler edit 256-bit YMM registers? (Decides how AVX2 emulation can work.) |

## cpuscan

```powershell
cd tools\cpuscan
cargo build --release
.\target\release\cpuscan.exe "C:\High_Important_Stuff\xbox_build\xbox_build.exe"
```

## gpuprobe

Plain run (uses the D3D12 that ships with Windows):

```powershell
cd tools\gpuprobe
cargo build --release
.\target\release\gpuprobe.exe
```

With the Agility SDK and a packaged WARP (the Windows 10 route):

1. Download the NuGet packages `Microsoft.Direct3D.D3D12` and
   `Microsoft.Direct3D.WARP` (a `.nupkg` is a zip file; rename and extract it).
2. Copy `D3D12Core.dll` (and `d3d12SDKLayers.dll`) from the D3D12 package's
   `build\native\bin\x64` folder into `target\release\D3D12\`.
3. Copy `d3d10warp.dll` from the WARP package's `build\native\bin\x64` folder
   next to `gpuprobe.exe`.
4. Build with the SDK version number (the middle part of the package version:
   `1.614.1` is `614`):

```powershell
$env:GPUPROBE_SDK_VERSION = "614"
cargo build --release
.\target\release\gpuprobe.exe --warp-dll "$PWD\target\release\d3d10warp.dll"
```

The last section of the output lists which `d3d12.dll`, `d3d12core.dll` and
`d3d10warp.dll` were really loaded, and from where.

## vehtest

```powershell
cd tools\vehtest
cargo build --release
.\target\release\vehtest.exe
```

Run it on the i7-3770: the test instruction is an AVX2 one, so on a CPU with
AVX2 it simply runs and the handler is never exercised.
