# Linux and Proton (experimental)

Notes from running this fork under Proton on one Linux PC on 2026-11-28.
Windows remains what the project is written for. The runs reached the City
and played its opening scene, but at well under 1 FPS: the title is not
playable this way yet.

## Tested on

| | |
|---|---|
| System | CachyOS, kernel 7.3.6, Hyprland (Wayland) |
| GPU and driver | Radeon RX 7800 XT, Mesa 26.3.1 (RADV) |
| CPU and memory | Ryzen 9 7950X, 32 GB |
| Proton | Proton Experimental (bleeding edge of 2026-11-28), run outside Steam |
| Settings | Series X, `--no-rt`, no FSR |

## Building

The pinned toolchain targets MSVC. On Linux,
[cargo-xwin](https://github.com/rust-cross/cargo-xwin) supplies Microsoft's C
runtime and Windows SDK (under Microsoft's licence terms):

```sh
# The BCPack tables, as Initialize-FormatTables.ps1 fetches them.
curl -L -o crates/victory-formats/src/bcpack-tables.bin \
  https://raw.githubusercontent.com/Marvisak/VIctory/2849477415a46f5a079c85cf3e64a3dff32f713c/crates/victory-formats/src/bcpack-tables.bin
sha256sum crates/victory-formats/src/bcpack-tables.bin
# 1f1d4760419202bb5672f0c428ce51e456b5d08fbaec8f371d043fd94e01c36b

cargo xwin build --locked --release -p victory --features diagnostics --bins \
  --target x86_64-pc-windows-msvc
```

Copy `victory.exe`, `victory-play.exe` and `victory-warm.exe` from
`target/x86_64-pc-windows-msvc/release` into a folder outside the checkout.

## What Proton needs

1. **Proton Experimental, not GE-Proton 11-6.** The vkd3d-proton in GE-Proton
   11-6 translated two of the title's shaders (pixel `c0a7fe77b1862e10`,
   compute `4e296b1885c37b29`) into invalid SPIR-V (`spirv-val`: a loop left
   other than by a structured exit; a block that is the merge of two
   headers). RADV crashed in `vkCreateGraphicsPipelines`
   (`Exception 0xc0000005 in Unix call`) with both its ACO and LLVM back
   ends, and the runtime ended with exit code 3. Current dxil-spirv translates
   both into valid SPIR-V, and Proton Experimental created both pipelines.
2. **Microsoft's `d3dcompiler_47.dll`.** The runtime compiles a few HLSL
   helpers at run time with `D3DCompile`. Wine's own compiler rejects
   `InterlockedMax` on `RWByteAddressBuffer` (`E5005`), so the argument clamp
   for indirect execution is not built and **every indirect draw and dispatch
   is dropped**: the picture stays black with only subtitles drawn. Put
   Microsoft's DLL (winetricks keeps a copy in
   `~/.cache/winetricks/d3dcompiler_47/` after `winetricks d3dcompiler_47`)
   beside `victory.exe` and set `WINEDLLOVERRIDES="d3dcompiler_47=n,b"`.
3. **A larger Mesa shader cache.** The first load fills Mesa's default 1 GB
   cache and evicts compiled pipelines again. `MESA_SHADER_CACHE_MAX_SIZE=20G`
   keeps them for the next start.

Without Steam, a launch looks like this (paths are yours):

```sh
export STEAM_COMPAT_DATA_PATH="$PWD/prefix"
export STEAM_COMPAT_CLIENT_INSTALL_PATH="$HOME/.steam/steam"
export PROTON_ENABLE_WAYLAND=1                 # optional: Wine's Wayland driver
export VKD3D_FILTER_DEVICE_NAME="RX 7800"      # with an integrated GPU beside it
export WINEDLLOVERRIDES="d3dcompiler_47=n,b"
export MESA_SHADER_CACHE_MAX_SIZE=20G
export VICTORY_AMBIENT_FALLBACK=1
"/path/to/Proton - Experimental/proton" run ./victory-play.exe \
  --no-rt --console series-x --local-gpu-memory --sparse-textures --no-upload-ahead \
  'Z:\path\to\your\dump\title.exe'
```

Logs are in the `logs` folder beside the launcher. Proton does not pass a
console program's standard output to the terminal: read the log files.

## What was seen

- vkd3d-proton refuses `CreatePipelineLibrary`, so the log says
  `no host pipeline library: pipelines are not kept`. The list of pipelines to
  start early is kept regardless (see the commit that does so), and the
  second start made 1,445 pipelines while the world loaded: waits for
  pipelines fell from about 12.6 s to 0.2 s a frame.
- In the City, frames took 2–5 s. The CPU was mostly idle: the frame waited.
  Stack samples (`VICTORY_STACKS`) showed DirectStorage workers, the write
  fault handler and the late helper waiting for the guards' lock in
  `victory_gpu::watch` while its holder changed page protections. Under Wine a
  protection change is a system call behind Wine's own address-space lock.
  Opening neighbouring guarded blocks with one `VirtualProtect` instead of
  one per 64 KiB block did not shorten frames (medians of 2.7–4.9 s a frame
  over four alternating runs, the same with and without), so that lock is
  not what bounds the frame.
- `GetWriteWatch` itself is cheap under Wine: about 0.6 ms for 2 GiB and
  2 µs for a small range, measured alone. The time the frame line counts as
  "watches" includes the guards of view memory.
- `VICTORY_WIDE_REFRESH=1` did not change the frame time.
- `VICTORY_STACKS` can crash the run under Wine: its unwinder once read an
  unmapped address in another suspended thread's stack
  (`victory_loader::crash::unwind_into`).

## Running the tests under Wine

The Windows test binaries run under Proton's `wine` with the prefix Proton
made (it holds vkd3d-proton) and Microsoft's `d3dcompiler_47.dll` beside them:

```sh
cargo xwin test --locked --release -p victory-gpu --target x86_64-pc-windows-msvc --no-run
WINEPREFIX="$PWD/prefix/pfx" WINEDLLOVERRIDES="d3dcompiler_47=n" \
  "/path/to/Proton - Experimental/files/bin/wine" target/x86_64-pc-windows-msvc/release/deps/victory_gpu-<hash>.exe
```

Two tests that make a D3D12 device fail this way (`D3D12 test device`), with
or without this fork's Linux changes.

## Not tested

Ray tracing, FSR, other GPUs, NVIDIA, and play past the opening scene.
