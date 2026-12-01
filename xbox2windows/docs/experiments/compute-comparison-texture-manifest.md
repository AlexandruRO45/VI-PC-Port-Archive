# Comparison texture SRVs in the compute runtime manifest (#3224)

In the refreshed `#3224` census after `#3386` and `#3397` landed, `SRV kind
comparison_texture_srv 2d` was the largest remaining unclaimed `compiled, no
runtime manifest` item (33 shaders / 52,008 dispatches). The dispatch reader
(`src/startup_stubs/d3d12_compute_dispatch.inl`) and the graphics manifest
already supported comparison textures and `smpc` lines; only the compute
manifest publisher refused both.

## Contract

`format_compute_runtime_manifest` (`src/direct_compute_cache.cpp`) publishes
a `comparison_texture_srv` view exactly like a `texture_srv` view of the same
dimension (2D or 2D array only), and a comparison sampler as `smpc`:

```text
srv <register> <tex2d|tex2da> table <parameter> <byte_offset>
smpc <register> <w0> <w1> <w2> <w3>
```

The comparison view is published only as a single view (`array_count == 1`)
of dimension 2D or 2D array. Only those two can reach the publisher: the
translator refuses a compare op unless the dimension is 1, 3 or 5
(`src/gfx1013_direct_compute.inl`), and dimension 3 is the cube kind. A cube
comparison is a different kind (`cube_comparison_srv`) and stays refused by
name as `SRV kind cube_comparison_srv cube`, as does a
`comparison_texture_srv` of dimension 1D, 3D or cube, or of an array
(`SRV kind comparison_texture_srv 1d`, `SRV kind comparison_texture_srv 3d`,
`SRV kind comparison_texture_srv cube`,
`SRV kind comparison_texture_srv 2d array`). A plain `texture_srv` still
publishes all four dimensions (1D, 2D, 3D, 2D array).

A comparison sampler is always `smpc`, never `smpl`: the comparison wins over
the LOD limits, as in `format_graphics_runtime_manifest` and the dispatch
reader. The direct translator binds one descriptor used by both plain and
comparison samples twice (a `texture_srv` binding and a
`comparison_texture_srv` binding, one register each), so a program that mixes
both carries two `srv N tex2d` lines for the same descriptor and its sampler
lines in register order (`smp`, `smpl`, `smpc`).

## Tests

- `tests/native_compute_manifest_reasons.cpp` publishes `comparison_texture_srv`
  for 2D and 2D array, keeps the 1D/3D comparison refusals alongside the
  cube-comparison and array refusals, and publishes a mixed
  `smp 0, smpl 1, smpc 2` sampler order plus a lone `smpc 0`.
- `tests/startup_compute_comparison_srv_check.py` (no arguments: pure-Python
  controls) checks the sampled program's encoding, the cube-dimension patch and
  the expected sampler lines. Its `compile` mode publishes the sampled program
  through `compile_dxil --requests` and checks the manifest lines, and publishes
  the cube program to check it translates to DXIL but gets no manifest. Its
  warp/hardware modes dispatch the published program through the stand-in
  without `X2W_NATIVE_SHADERS` and match every volume word against the CPU
  model of the four samplers, with a wrong-view control (the comparison binding
  rewritten as `tex3d` is refused as `an input texture view is not 3D`) and the
  cube control (no manifest, no translation).

## Verification

Linux (this change, `origin/main` `77d63db8`): `form_coverage_check.py`,
`docs_links_check.py` and `bidi_controls_check.py` pass, `py_compile` passes,
`git diff --check` is clean, the new check's pure-Python controls pass, and the
manifest-reasons unit test passes `0 of 45 manifest reasons wrong` against a
verbatim extract of the formatter (the full C++ build needs Windows). Five
spot-mutations on throwaway copies are all killed: reverting the
`comparison_texture_srv` branch (4 publish cases fail), emitting `smp` instead
of `smpc` (both sampler blocks fail), admitting dimension 3 (both cube refusals
fail), letting `smpl` win over `smpc` (the mixed-order block fails), and
dropping the `array_count == 1` guard (both array refusals fail).

Follow-up (restrict the published comparison view to 2D/2D array): the
manifest-reasons unit test again passes `0 of 45 manifest reasons wrong`
against a verbatim extract of the formatter, and 5/5 new spot-mutations on
throwaway copies are killed: admitting 1D/3D (both new refusals fail),
admitting dimension 3 (the cube refusal fails), dropping 2D array (the tex2da
publish fails), dropping the `array_count == 1` guard (the array refusal
fails), and emitting `smp` instead of `smpc` (both sampler blocks fail).

Windows verification of `native_compute_manifest_reasons`,
`native_compute_manifest_reasons_requests` and
`startup_compute_comparison_srv_(controls|warp|hardware)` on `d473b572`
(NVIDIA GeForce RTX 4050 Laptop GPU 10de:28e1, driver 32.0.15.9186,
`XBOX2WINDOWS_ADAPTER=NVIDIA`): `dev` 5 passed / 2 skipped (5.53s),
`release` 5 passed / 2 skipped (6.16s); the skips are 77 on Win11 WARP
`range=4..4` (`native_comparison_pso_warp`,
`startup_compute_comparison_srv_warp`). `native_compute_manifest_reasons`
reports 0/45 wrong; `startup_compute_comparison_srv_hardware` matches
6144/6144 volume words and its tex3d/cube controls pass;
`startup_compute_dispatch_native_hardware` passes (dev 7.97s, release 8.21s).
The first run on `c9213503` had failed `startup_compute_comparison_srv_controls`
1/7 at `tests/startup_compute_comparison_srv_check.py:178` (the cube shader
compiles to `.cs.cso`, so the check wrongly expected `compiled=0 refused=1`);
`d473b572` fixed that expectation to `compiled=1 refused=0`.

Follow-up cleanup (this change, restricting the published comparison view to
2D/2D array per the review on `d473b572`): Windows verification on `d99425fb`
passed `dev` and `release` (5 passed / 2 skipped each; the skips are 77 on
Win11 WARP `range=4..4`) prior to the merge with `upstream/main` below. The
merge commit itself has not been Windows-verified yet.
