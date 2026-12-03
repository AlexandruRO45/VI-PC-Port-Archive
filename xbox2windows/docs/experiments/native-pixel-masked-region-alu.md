# Lane-local operations in masked pixel regions

The native pixel translator can flatten a proven EXEC partition and merge each VGPR write with its incoming bits. The supported additions cover `s_clause`, the three `v_fma_mix*` forms, and texture loads and samples with explicit LOD or gradients through fixed bindings. Fixed table buffer loads redirect inactive addresses to the start of the bound view. The binding records the minimum size for that read.

An arm can use a VCC comparison as the lane bit for `v_cndmask_b32`, and can use numeric scalar arithmetic or fixed-offset scalar buffer reads. The translator expires the arm's SGPR, VCC and SCC results at the corresponding complement or restore. It rejects saved EXEC clobbers. Implicit derivatives, cross-lane operations and new memory writes are outside the supported set. `image_sample_d_cl`, `image_sample_c_l` and graphics MTBUF forms have no lowering in this path.

```powershell
cmake --build out/build/dev --target compile_dxil offscreen_check native_pixel_ir_dump -- -j 6
ctest --preset pr --no-tests=error --output-on-failure -R '^native_pixel_masked_region_alu_controls$'
ctest --test-dir out/build/dev --no-tests=error --output-on-failure -R '^native_pixel_masked_region_alu_(warp|hardware)$'
```

Repeat with `out/build/release` for Release. The controls validate the generated DXIL and check refusals for implicit sampling, stores, wave operations, escaped scalar results and saved EXEC clobbers. The GPU fixture checks every pixel of an 8×2 draw. Its wrong reference uses the THEN result in the six inactive pixels and must first differ at pixel `(0,0)`. The fixture also gives inactive lanes a deliberately out-of-view raw buffer address.
