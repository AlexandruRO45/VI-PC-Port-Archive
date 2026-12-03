# Read-only operations in native pixel CMPX if/else arms

W7 in #3814 extends the wave64 pixel CMPX split introduced in #3815. The
first `s_cbranch_execz` reaches an ELSE mask of `parent & ~EXEC`. The
lowered shader uses each invocation's compare bit to select its arm and
merges the VGPRs at the restore. The ELSE arm can fall through to the join
without an EXECZ skip. The join accepts `s_mov_b64 exec, sP` or
`s_or_b64 exec, exec, sP`.

Each arm can use ordinary 32-bit scalar arithmetic and comparisons, descriptor
loads, scalar buffer loads, vector raw and formatted buffer loads, and
the image load, explicit LOD, explicit gradient, resource dimensions and
base-level gather forms admitted by the direct image frontend. A straight-line
inner `s_and_saveexec_b64` can narrow on VCC. A straight-line inner CMPX
can narrow after an adjacent save of its enclosing EXEC. Each inner mask must
restore its own intact pair inside the same arm. Inactive invocations carry
their prior VGPR values to that restore.

The ELSE boundary expires THEN scalar writes and SCC. The final restore expires
writes from both arms and SCC. These rules cover VCC writes and descriptor
identities as well as numeric SGPRs. The refusal fixtures exercise escaped
scalar and descriptor values, jumps into or across arms, writes to saved EXEC
pairs, unclosed masks, implicit derivatives, DPP, LDS, stores, atomics and
non-uniform readfirstlane.

## Reproduce

Use a Visual Studio x64 developer shell and a Python environment with
`requirements-dev.txt` installed. Set `$python` to that environment's
interpreter.

```powershell
cmake --preset dev -DINTAKE_PYTHON="$python"
cmake --preset release -DINTAKE_PYTHON="$python"
cmake --build --preset dev --target compile_dxil offscreen_check native_pixel_ir_dump
cmake --build --preset release --target compile_dxil offscreen_check native_pixel_ir_dump
ctest --preset pr --no-tests=error --output-on-failure -R '^native_pixel_w7_cmpx_ifelse_controls$'
ctest --preset dev --no-tests=error --output-on-failure -R 'native_pixel_w7_cmpx_ifelse|native_pixel_cmpx|native_pixel_compare_mask|native_graphics_wqm|native_direct_container'
ctest --preset release --no-tests=error --output-on-failure -R 'native_pixel_w7_cmpx_ifelse|native_pixel_cmpx|native_pixel_compare_mask|native_graphics_wqm|native_direct_container'
```

The controls run the direct IR dump and validate assembled DXIL through DXC.
The draw fixtures compare all four words at every pixel of an 8×2 target.
Each incorrect arm reference must fail at the expected first coordinate and
with the expected number of differing pixels. The texture fixture checks
distinct red-channel values read from mip 1 on either side of the split.
The fixtures measure the listed synthetic instruction shapes and readbacks.

## Results

The W7 build on base commit `f365f125` used MSVC 19.44.35230 and Windows
SDK 10.0.26100. Both C++20 `/W4` builds reported zero warnings on changed
lines. The PR preset passed 1 test. Debug and Release each passed 14 tests.
All three runs had zero failures and zero capability skips. The controls
validated 21 DXIL modules and checked 53 strict refusals per run.

Both backends passed 10 exact draws and 26 mismatch controls per
configuration on Windows 11 build 26200.9974. WARP used Microsoft Basic
Render Driver 10.0.26100.9818. Hardware used an NVIDIA GeForce RTX 5080
with driver 32.0.16.2140. The D3D12 debug layer was unavailable on both.
