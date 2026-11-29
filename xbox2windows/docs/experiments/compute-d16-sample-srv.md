# D16 sample SRVs in a published compute manifest (#3224)

`src/gfx1013_direct_compute.inl` lowers D16 sample operations to
`ComputeViewKind::d16_sample_srv`, packing each extracted `f32` channel into an `f16` half with
`packed_half_rne`, and `src/native_compute_pipeline.cpp` already binds that kind as a normal SRV table
entry. `format_compute_runtime_manifest` (`src/direct_compute_cache.cpp`) only handled
`ComputeViewKind::texture_srv`, so a D16 program failed with
`unsupported startup runtime manifest bindings: SRV kind d16_sample_srv 2d`.

## Scope

Since #3449, default launcher runs set `X2W_NATIVE_SHADERS_ONLY=1` (skipping `<key>.txt` manifests),
and in-process `translate_compute_natively` (`src/startup_stubs/d3d12_compute_dispatch.inl`) does not
yet accept `d16_sample_srv` (tracked for follow-up), so the #3224 `64,499` dispatches apply to the
published `-Translate` route, where the runtime reads the manifest this change publishes.

## What this covers

- `format_compute_runtime_manifest` now publishes `d16_sample_srv` exactly like `texture_srv`: with
  `array_count == 1` and `image_dimension` in `{0, 1, 2, 5}` it writes
  `srv <i> <tex1d|tex2d|tex3d|tex2da> table <param> <byte>`, the line the runtime's dispatch reader
  already binds (`src/startup_stubs/d3d12_compute_dispatch.inl`). The runtime binding is unchanged.
- Unsupported shapes still refuse with `view_shape("SRV", b)`: a cube dimension, an array
  (`array_count > 1`), and a comparison sampler still refuses with `"comparison sampler"`.
- The Python translator is unchanged: it still refuses a compute D16 image load
  (`compute d16 image load requires validated SRV formats`), so the fixtures below publish through
  `compile_dxil --requests`, the native translator.

## Fixture

[`tests/startup_compute_d16_sample_srv_check.py`](../../tests/startup_compute_d16_sample_srv_check.py)
is case A of
[`startup_gfx2hlsl_compute_check.py`](../../tests/startup_gfx2hlsl_compute_check.py) (group size
8x4x1, 3x3x1 groups, one word stored per thread) with one D16 image operation spliced before the store,
XORing the packed half into the stored word:

```text
image_sample_lz v12, v8, s[24:31], s[20:23] dmask:0x1 dim:SQ_RSRC_IMG_1D d16        # 1D, centre (5.5/8) -> texel 5 (1.5)
image_sample_lz v12, v[8:9], s[24:31], s[20:23] dmask:0x1 dim:SQ_RSRC_IMG_2D d16   # 2D, centre (0.75, 0.5) -> texel (1, 0) (2.5)
image_sample_lz v12, v[8:10], s[24:31], s[20:23] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY d16  # 2D array, centre (0.375, 0.625, 2.0) -> texel (1, 2, 2) (14.5)
image_sample_lz v12, v[8:10], s[24:31], s[20:23] dmask:0x1 dim:SQ_RSRC_IMG_3D d16  # 3D, centre (0.875, 0.375, 0.625) -> texel (3, 1, 2) (10.0)
image_sample_lz v12, v[8:9], s[24:31], s[20:23] dmask:0x3 dim:SQ_RSRC_IMG_2D d16   # 2D, centre (0.75, 0.5) -> right texel of the 2x1 RGBA8_UNORM texture (R 1.0, G 64/255)
```

The operation is a level-zero sample in every dimension, under the all-zero (wrap, point) sampler:
the native decoder admits D16 only on sample opcodes (`image_sample*`, not `image_load`), so a D16
load is refused with `unsupported image dimension or D16`. The coordinates are the texel centres in
normalized form; the 2D-array slice is an unnormalized float index, as the translator only scales the
spatial axes.

Every dmask:0x1 texel value is exact in binary16, so the expected word is case A's word XORed with the packed
half from an independent `struct` binary16 reference. The dmask:0x3 case packs two halves: RNE(1.0) = 0x3c00
in the low half and RNE(64/255) = 0x3404 shifted into the high half, for a packed word of 0x34043c00,
pinning the two-channel pack and the `<< 16` second-half shift. Note: truncating 64/255 to binary16 also
gives 0x3404, so that case pins the packing, not RNE against truncation for G. Case A's `s_load_dwordx8` puts the output UAV at
table byte 16, which the native compiler refuses (`unaligned descriptor table entry`), so the fixture
loads its descriptors with two dwordx4 loads (input SRV at byte 0, output UAV at byte 32) and the
dispatches set `X2W_TEST_RECORDS32=1`, which moves the consumer's output descriptor to byte 32
alongside `dispatch-texdim-*` / `dispatch-sampled-*`; the published manifest must name
`uav 0 table 1 32`. The dispatches also set `X2W_TEST_FULL_WAVE=1`, so the consumer dispatches
3x3x1 groups: case A's (2, 3, 4) group is 24 threads, a partial wave under `WaveSize(32)` that fails
`WaveActiveBallot(true)` on WARP 1.0.22 (#3160), so no store reaches the UAV. The full-wave index is
`(tgid_x + 3 * tgid_y) * 32 + (v0 + 8 * v1)`, so 9 groups x 32 threads cover the same 288 words with
the same 32 trailing sentinels. The controls publish each dimension's manifest
line with no `.cs.hlsl` fallback and refuse a cube D16 sample, a 2D D16 load and an a16 D16 sample by name. The
dispatches run through the existing `dispatch-texdim-*`, `dispatch-sampled-depth` and (for the dmask:0x3
case) `dispatch-sampled-2x1` consumer modes
with a wrong-dimension, undescribed and out-of-fit view refused and the output untouched, plus manifest
lines rewritten to another dimension. Run
`ctest --preset release --no-tests=error -R '^startup_compute_d16_sample_srv_' -V` and
`ctest --preset release --no-tests=error -R '^native_compute_manifest_reasons' -V`.
