# Native gfx1013 pixel descriptor waterfalls

The direct pixel frontend can project a single-block descriptor waterfall
onto individual lanes. The pass reads a lane key, selects lanes with that key,
loads an eight-DWORD SRV descriptor and executes one read-only image operation.
`s_andn2_wrexec` removes the sampled lanes, and a separate saved EXEC restores
coverage on exit. A pass can select lanes with `v_cmpx_eq` or with `v_cmp_eq`
followed immediately by `s_and_saveexec` at the guest mask width. It can also
contain `s_clause` and shift the key into a separate SGPR.

The aligned SMEM immediate shifts the proven slot range before checking the
root table or declaring a logical heap span. The image still has to satisfy
the direct texture-view and sampler checks. The added image operations are
`image_load_mip`, `image_get_resinfo`, `image_sample_d`, `image_sample_l`,
`image_gather4_l` and `image_gather4_lz`. Biased samples and implicit gathers
would need a per-quad derivative proof. Comparison samples need a nonuniform
comparison-view path.

```powershell
cmake --build --preset dev --target compile_dxil native_sampled_pixel_gpu
ctest --preset pr --no-tests=error -R '^native_pixel_waterfall_w6_controls$' -V
$env:XBOX2WINDOWS_ADAPTER = 'RTX 5080'
ctest --preset dev --no-tests=error -R '^native_pixel_waterfall_w6_(warp|hardware)$' -V
```

The controls check ten bound-table translations and one heap translation. They
check the table manifest offsets, nonuniform handles, and expected DXIL image
calls. Refusal controls cover scalar values that escape the pass, incorrect
compare inputs, overlapping destinations, and misaligned, wrapping or
out-of-range table spans.

The draw fixture compares 28 covered pixels and four scissored pixels for each
of four shaders. It checks alternating slots, an aligned immediate that shifts
selection from slots 0 and 1 to slots 1 and 2, and mip 1 selection through a
varying-key explicit-LOD sample, explicit gradients, and an integer texel load.
The fixture was checked in Debug and Release on WARP and on an RTX 5080
(driver 32.0.16.2140, Windows 11 build 26200.9974, D3D12 debug layer off).
These measurements cover source-built shaders. The effect on a package's
shader census remains unmeasured.
