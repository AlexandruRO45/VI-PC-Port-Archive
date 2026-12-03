# Direct pixel EXEC masks and scalar lane spills

The pixel lowerer can save entry coverage or whole-quad EXEC after a proven
forward scalar branch. A lane-mask consumer can use a saved or live EXEC bit.
Wave64 AND, OR, XOR and ANDN2 can combine EXEC with a proven lane mask. VCC
self-masking with EXEC accepts both AND operand orders and leaves SCC undefined.
Ordinary numeric reads of these mask words still require the full guest wave
mask. Branching on a varying VCC still requires a wave-wide reduction.

Dedicated VGPR lane slots forward wave-uniform numeric scalars within one
unpartitioned block. Selectors must be compile-time constants in 0–31.
The lowering refuses mixed vector uses, unwritten slots, and symbolic masks
or descriptors as spill payloads.

Build `compile_dxil`, `offscreen_check` and `native_pixel_ir_dump` in the
configured `dev` and `release` trees. Select the physical adapter with
`XBOX2WINDOWS_ADAPTER` when needed.

```powershell
ctest --preset pr --no-tests=error --output-on-failure -R '^native_pixel_exec_writelane_vcc_controls$'
$filter = 'native_pixel_exec_writelane_vcc|native_pixel_cmpx|native_pixel_compare_mask|native_pixel_dxil|native_graphics_wqm|native_direct_container'
ctest --test-dir out/build/dev --no-tests=error --output-on-failure -R $filter
ctest --test-dir out/build/release --no-tests=error --output-on-failure -R $filter
```

On Windows 11 build 26200.9974, the fixture checked all 16 pixels per draw
on WARP 10.0.26100.9818 and NVIDIA GeForce RTX 5080 driver 32.0.16.2140 with
the D3D12 debug layer unavailable. The mismatch controls first differ at
(4, 0) for the WQM reference substituted for exact coverage and at (0, 0)
for swapped spill slots. The exact-to-WQM fixture compares X against 3.0,
so the quad read observes both a covered peer at (3, 1) and a helper at
(4, 1). With a threshold of 2.0, WARP also differed at (2, 0) and (2, 1).
An independent HLSL shader with
`QuadReadAcrossY(uint(p.x > 2 && !IsHelperLane()))` reproduced those two
differences on the same WARP build.

This evidence covers the source-built stages in the fixture. The stage counts
in #3814 remain estimates until a corpus is translated and checked.
