# Direct gfx1013 compute TG_SIZE_EN

The [group-clear recognizer](../../src/gfx1013_compute_clear.cpp) identifies
the GFX10.13 sequence that masks `TG_SIZE` with `0xfc0` and adds the low
and high lane prefix counts. For wave64 this gives a group index of
`64 * wave_id + lane`. Direct DXIL puts the guest wave ID in bits 11:6,
the rounded-up wave count in bits 5:0, and the first-wave flag in bit 31.

The [source-built fixture](../../tests/native_compute_tg_size_check.py)
checks the emitted DXIL and compares all 320 UAV words per dispatch,
including the untouched tail. It addresses each record through the local
thread ID so lost wave-base bits cannot make multiple threads race on one
address. The inputs are a 256-thread wave64 container, a 32-thread narrow
wave64 raw request and a 128-thread wave32 container. The expected wave
counts are 4, 1 and 4. Clearing the wave-ID field gives 192 mismatches
in the 256-thread group and 96 in the 128-thread group, starting at word
64 and word 32 respectively.

```powershell
$env:XBOX2WINDOWS_ADAPTER = 'NVIDIA GeForce RTX 5080'
ctest --preset dev --no-tests=error -R '^native_compute_tg_size_' -V
ctest --preset release --no-tests=error -R '^native_compute_tg_size_' -V
```

Both GPU tests require host wave32 support. The local WARP run uses the
x64 `d3d10warp.dll` from the Microsoft WARP 1.0.22 package beside
`offscreen_check.exe`, as described in the [WARP experiment](native-compute-warp.md).

## HLSL wave requests

On `a44d1967`, the HLSL frontend and the two-wave request fixture both used
bit 20 for the wave index. Changing the fixture alone gave wave index zero
at lane 32 on the RTX 5080 and WARP 1.0.22, where the reference expects one.
The HLSL frontend now writes the wave index to bits 11:6 and the fixture
extracts it from those bits. The fixture keeps the old extraction as a
negative readback control.

```powershell
ctest --preset dev --no-tests=error -j 1 -R '^native_wave_request_' -V
ctest --preset release --no-tests=error -j 1 -R '^native_wave_request_' -V
```

The WARP run uses wave32-capable app-local WARP beside `native_wave_request_gpu.exe`.
Debug and Release both read back the correct wave index in all 64 lanes on the RTX 5080
(driver 32.0.16.2140) and app-local WARP 1.0.22.0. The old extraction mismatched first at
lane 32 on both. Windows 11 build 26200.9974 and DXC 1.9.2602.17 (`21d28f727`), with zero
capability skips and the debug layer disabled for the HLSL request runner.
