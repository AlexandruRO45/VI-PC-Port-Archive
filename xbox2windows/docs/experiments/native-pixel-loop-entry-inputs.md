# Entry interpolation in native pixel loops

The direct gfx1013 pixel compiler can load a flat attribute before, inside or
after a loop with `v_interp_mov_f32` when its selector and attribute satisfy the
existing flat-fetch rules. Smooth `v_interp_p1_f32` and `v_interp_p2_f32` must
share a basic block. Each source must be an entry barycentric and every path to
its read must preserve that VGPR.

The compiler records VGPR writes during lowering, including implicit
destinations, and propagates them through the control-flow graph. A write after
a read can invalidate it on the next iteration. P1 can overwrite its own
source after consuming it if no path returns to the read. If P1 overwrites
P2's source, the pair is refused.

The source-built fixture checks the placement of DXIL input loads after a
CMPX if/else, inside a counted loop and at its exit. Each raster backend checks
four 8×2 draws against independent pixel references, with a wrong loop count
as the mismatch control for each draw. Nine translation controls cover
clobbers, a split pair, a non-barycentric source and an invalid flat selector.

```powershell
cmake --build --preset dev --target compile_dxil offscreen_check native_pixel_ir_dump
ctest --preset dev --no-tests=error -V -R '^native_pixel_loop_entry_inputs_'
```

Repeat with the release preset. Debug and Release both passed all four draws
per backend. Each two-trip reference differed at all 16 pixels. The builds
used MSVC 19.44.35230 and DXC 1.9.2602.17 on Windows 11 build 26200.9974.
The adapters were WARP (1414:008c, driver 10.0.26100.9818) and an RTX 5080
(10de:2c02, driver 32.0.16.2140). The D3D12 debug layer was unavailable.
The fixture measures these synthetic shader shapes. Refs #3814.
