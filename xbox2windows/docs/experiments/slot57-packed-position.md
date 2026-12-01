# Fixed slot 57 packed screen position

The startup replay in [#3560](https://github.com/R0Y00/Xbox2Windows/issues/3560)
found a fullscreen layer that stayed stale when its native pixel shader was
refused. The captured fixed `PSI1` record had `SPI_PS_INPUT_ADDR=0x8080` and
`NUM_INTERP=0`. Bit 7 reserves the first VGPR, so the packed screen X and Y
from `POS_FIXED_PT` occupy `v1`. The existing `0x8002` layout puts packed XY in
`v2`.

The fixed-entry compiler now accepts the `0x8080` record with zero
interpolants through the existing packed-position lowering. The lowered
pixel input must be the floating-point `SV_Position` row with X and Y in use.
The raw shader determines the consumed inputs when a reviewed catalog
variant has different code or unused `PARAM` attributes. The broader fixed
entry rules in [#3527](https://github.com/R0Y00/Xbox2Windows/pull/3527) are
separate work on the same validation function.

The source-built runtime fixture submits the fixed state words to slot 57
with native shaders enabled. For both a raw pair and a non-exact catalog
pair, it checks 16 pixels whose red and green channels encode their screen
coordinates, and another 16 pixels that remain clear outside the scissor.
The wrong-address control must refuse the pipeline and leave all 32 pixels
clear. The compiler fixture also checks cold and warm cache paths, a shader
that reads the wrong VGPR, and a shader that leaves screen position unused.

## Reproduce

Initialize the Windows toolchain and install the Python test dependencies
as described in the [build guide](../../README.md#first-build).

```powershell
cmake --preset release
cmake --build --preset release --target compile_dxil startup_stream_consumer
$filter = '^(native_(fixed_graphics_psi1|direct_container|graphics_interface_library)|startup_native_slot57_packed_position_(warp|hardware))$'
ctest --preset release --no-tests=error -j 1 -R $filter -V
cmake --preset dev
cmake --build --preset dev --target compile_dxil startup_stream_consumer
ctest --preset dev --no-tests=error -j 1 -R $filter -V
```

The baseline compiler at `077bff3a` refused the source-built fixed entry with
`unsupported fixed pixel entry layout`, and the corresponding baseline WARP
draw refused the pipeline. The patch on that base passed all five selected
checks in both Release and Debug on Windows 11 build 26200, MSVC 19.44.35230
and DXC from Windows SDK 10.0.26100.0. The adapters were an RTX 5080 with driver
32.0.16.2140 and in-box WARP 10.0.26100.9818. The D3D12 debug layer was
unavailable. Swapping the two coordinate exports in a temporary source-built
shader caused both adapters to fail the pixel check as expected.

The captured title pass still needs a matched startup replay.
