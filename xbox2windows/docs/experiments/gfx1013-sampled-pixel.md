# Refusal and mutation tests for gfx1013_sampled_pixel

`x2w::translate_gfx1013_sampled_pixel(code)` in
[`src/gfx1013_sampled_pixel.cpp`](../../src/gfx1013_sampled_pixel.cpp)
translates a straight-line gfx1013 pixel program into HLSL plus a
bindings manifest. Entry scalars are s8/s9 (descriptor tables 0/1)
and s10 (primitive mask); perspective-center IJ live in v0/v1,
attr0 feeds `PARAM0`, and the two render targets are
R11G11B10_FLOAT (MRT0, float3) and R16_FLOAT (MRT1, float). The
source itself is unchanged by this change; only tests are added.

[`tests/gfx1013_sampled_pixel_check.cpp`](../../tests/gfx1013_sampled_pixel_check.cpp)
calls `translate_gfx1013_sampled_pixel()` directly on synthetic
programs built after the `packet()` program in
[`tests/native_sampled_pixel_gpu.cpp`](../../tests/native_sampled_pixel_gpu.cpp).
No GPU, no device and no dxc.exe is needed: the check is portable
C++17 and links only `src/gfx1013_sampled_pixel.cpp`. Every
mismatch prints `FAIL: <case>: ...` to stderr and exits non-zero,
a valid case pins the exact `hlsl` and `bindings` strings, and a
refusal case pins the exact `std::runtime_error` substring
`"<reason> at pixel byte <addr>"`.
[`tests/gfx1013_sampled_pixel_meta_check.py`](../../tests/gfx1013_sampled_pixel_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux, and compiles each of the five CMake
mutation copies the same way.

## Word layout

- Descriptor loads: `s_load_dwordx4` (`0xf408`), `s_load_dwordx16`
  (`0xf410`) and `s_load_dwordx2` (`0xf424`) take
  `base = (op & 63) * 2`, `dst = (op >> 6) & 127` and a second word
  `0xfa000000 | byte offset`. The x4/x16 forms load descriptor
  words from a descriptor table (the first SGPR of the pair holds
  the table, the second must be constant 0); the x2 form loads two
  `uint`s from a `ByteAddressBuffer` descriptor.
- Scalar moves: `s_mov_b32` is `0xbe800300 | dst << 16 | src`,
  `s_mov_b64` is `0xbe800400 | dst << 16 | src` (a 255 source reads
  the trailing literal dword), `s_movk_i32` is
  `0xb0000000 | dst << 16 | imm`, and `s_bfm_b32`/`s_bfm_b64` are
  `0x92000000`/`0x92800000 | dst << 16 | src1 << 8 | src0`. m0 is
  s124; writing it from s10 (the primitive mask) enables
  interpolation.
- Interpolation: `v_interp_p1/p2` is
  `0xc8000000 | d << 18 | phase << 16 | component << 8 | phase`;
  phase 0 records the component for VGPR `d`, phase 1 emits
  `param0.<xyzw[component]>`.
- Sampling: `image_sample_lz` is `0xf0800008` (implicit `Sample`)
  or `0xf09c0008` (explicit `SampleLevel`) `| mask << 8`, with a
  second word `addr | dst << 8 | (tex / 4) << 16 |
  (sampler / 4) << 21`. The sampler is four SGPRs; word 2 holds
  the s6.8 bias in bits 0-13 and the mip filter in bits 26-27.
  The bias field is cleared from the sampler word before dedup
  (`bits[2] &= ~0x3fffu`), so two samples that differ only in
  bias share one `SamplerState`.
- ALU: VOP3 FMA (`0xd54b`) is `0xd54b0000 | dst` with a second word
  `src0 | src1 << 9 | src2 << 18` (a 255 source reads the trailing
  literal dword); `v_pk_fmac_f16` is `0xcc214000` (low half) /
  `0xcc224000` (high half) `| dst` with a second word
  `0x82000000 | src1 << 9 | src0`, the `0x82000000` being the
  negated-zero half addend. VOP2 op 3 is add, 5 is sub and 43 is
  mad, as `(op << 25) | dst << 17 | src1 << 9 | src0`.
- Exports: MRT0 is `0xf800040f`, MRT1 is `0xf8001c13`, each with
  a second word `0x80800000 | ...` holding the VGPRs whose f16
  halves feed the targets; `s_endpgm` is `0xbf810000`. Both
  exports must precede `s_endpgm`, and nothing may follow the
  MRT1 export except `s_endpgm`.

## Valid cases

- `valid_sample_level`: the base `packet()` program, explicit
  `SampleLevel` from two textures (table 0 offsets 32 and 64),
  a `ByteAddressBuffer` at table 0 offset 96, sampler
  `0 0 12582912 0 0`, VOP2 adds, a VOP3 FMA with the shared
  trailing literal `0x3f800000`, four `pk_fmac_f16` mixes and
  the MRT0/MRT1 exports. Exact `hlsl` and `bindings`.
- `valid_sample_implicit_mip1`: implicit `Sample` with mip
  filter 1 (sampler word 2 `0x04000000`); the calls become
  `Sample` and the sampler line reads `67108864`.
- `valid_sample_implicit_mip2`: implicit `Sample` with mip
  filter 2 (sampler word 2 `0x08000000`); the sampler line
  reads `134217728`.
- `valid_sample_bias_neg128`: implicit `SampleBias` with bias
  -128 (sampler word 2 `0x04003f80`); the calls read
  `-128.0/256.0` and the sampler line still reads `67108864`
  because the bias field is deduped away.
- `valid_sample_bias_neg_min`: implicit `SampleBias` with bias
  -4096, the lower end of the accepted range (sampler word 2
  `0x04003000`).
- `valid_sample_bias_pos_max`: implicit `SampleBias` with bias
  4093, the upper end of the accepted range (sampler word 2
  `0x04000ffd`).
- `valid_sample_bias_pos256`: implicit `SampleBias` with bias
  256 (sampler word 2 `0x04000100`).
- `valid_sample_mask15`: the first sample uses mask 15 instead
  of 7; the fourth channel is written to v35 and unused, so the
  `hlsl` and `bindings` are the base ones.
- `valid_sample_reuse`: the second sample reuses texture r1 and
  sampler q0 instead of texture r2, so no `srv 2` is declared
  and the bindings end after the sampler line.
- `valid_scalar_moves`: dead scalar moves that emit no HLSL, so
  the output is the base one: `s_movk_i32` s56, -1;
  `s_bfm_b32` s54, 2, 22; `s_mov_b64` s48:49 from the 32-bit
  literal `0x12345678` (high half 0, since the literal's top
  bit is clear); `s_mov_b64` s50:51 from s200 (bits
  `0xfffffff8`, high half `0xffffffff`, the 193..208
  sign-extension branch); `s_mov_b64` s52:53 from s128 (bits 0,
  high half 0).
- `valid_noop_instructions`: `s_prefetch`, `s_clause` and
  `s_waitcnt` words at the start are no-ops; the output is the
  base one.
- `valid_interp_xyzw`: interpolation phase 0 + 1 for every
  component: v4/v5 keep `param0.x`/`param0.y`, v6/v7 take
  `param0.z`/`param0.w` (the VOP2 adds then overwrite v6/v7, so
  the z/w lines are dead but still emitted in order, shifting
  the `p` numbering).
- `valid_vop2_sub_mad`: VOP2 op 5 (sub) into v6 and op 43 (mad)
  into v7, whose third operand is v7 itself as set by
  interpolation (`param0.w`): `mad(asfloat(p1), p3, p4)`.

## Refusals

Each refusal pins its exact error substring, including the byte
offset of the faulting instruction:

- `refuse_truncated_instruction`: a 6-byte program throws
  `truncated instruction at pixel byte 4`.
- `refuse_unsupported_scalar_operand`: `s_mov_b32` s20, s209
  throws `unsupported scalar operand at pixel byte 0`.
- `refuse_undefined_float_vgpr`: the base program with sample
  mask 3 leaves v34 undefined, so the third mix throws
  `undefined float VGPR at pixel byte 116`.
- `refuse_expected_float_operand`: a VOP2 add whose first
  operand is s8 (a descriptor table) throws
  `expected float operand at pixel byte 0`.
- `refuse_invalid_descriptor_sgpr_range`: a sample whose
  texture descriptor starts at SGPR 124 throws
  `invalid descriptor SGPR range at pixel byte 72`.
- `refuse_unresolved_descriptor_base`: a sample whose texture
  descriptor starts at SGPR 0 throws
  `unresolved descriptor base at pixel byte 72`.
- `refuse_incomplete_descriptor`: s20 is overwritten with a
  constant after the x16 load, so the texture descriptor at
  s16:23 is no longer eight consecutive descriptor words:
  `incomplete descriptor at pixel byte 76`.
- `refuse_conflicting_descriptor_type`: the x2 buffer load is
  retargeted at s16:19, so the texture at s16:23 reuses the
  buffer's table/offset as a texture:
  `conflicting descriptor type at pixel byte 72`.
- `refuse_invalid_sampler_sgpr_range`: a sample whose sampler
  starts at SGPR 124 throws
  `invalid sampler SGPR range at pixel byte 72`.
- `refuse_unresolved_sampler`: a sample whose sampler starts
  at s16 (descriptor words, not constants) throws
  `unresolved sampler at pixel byte 72`.
- `refuse_unsupported_scalar_byte_offset`: an x4 load whose
  second word is `0xfb000060` throws
  `unsupported scalar byte offset at pixel byte 8`.
- `refuse_invalid_buffer_load`: an x2 load with byte offset 57
  (not a multiple of 4) throws `invalid buffer load at pixel
  byte 24`.
- `refuse_invalid_descriptor_load`: an x4 load with dst 100
  (100 + 4 overflows the SGPR file) throws
  `invalid descriptor load at pixel byte 8`.
- `refuse_expected_descriptor_table`: the first move is changed
  to `s_mov_b32` s20, s128, so the x4 load's pair is not a
  descriptor table: `expected a descriptor table at pixel
  byte 8`.
- `refuse_invalid_image_sample_lz`: a sample with mask 0 throws
  `invalid image_sample_lz at pixel byte 72`.
- `refuse_unsupported_secondary_sampler_bias`: sampler word 2
  `0x04004000` has secondary-bias bits set:
  `unsupported secondary sampler bias at pixel byte 72`.
- `refuse_unsupported_implicit_mip_filter`: an implicit sample
  with mip filter 0 throws
  `unsupported implicit mip filter at pixel byte 72`.
- `refuse_unsupported_primary_bias_neg4097`: bias -4097
  (sampler word 2 `0x04002fff`) throws
  `unsupported primary sampler bias at pixel byte 72`.
- `refuse_unsupported_primary_bias_pos4094`: bias 4094
  (sampler word 2 `0x04000ffe`) throws
  `unsupported primary sampler bias at pixel byte 72`.
- `refuse_unsupported_primary_bias_nonimplicit`: an explicit
  `SampleLevel` with bias -128 throws
  `unsupported primary sampler bias at pixel byte 72`.
- `refuse_inverted_sampler_lod_limits`: the `s_bfm_b64`
  operands are changed to 12 and 32, so sampler word 1 is
  `0x00000fff`, whose low LOD limit exceeds its high one:
  `inverted sampler LOD limits at pixel byte 72`.
- `refuse_sample_dst_overflow`: a sample with dst 254 and mask
  7 throws `sample destination overflows VGPR file at pixel
  byte 72`.
- `refuse_unexpected_render_target_export`: the MRT1 export is
  replaced by a second MRT0 export:
  `unexpected render target export at pixel byte 140`.
- `refuse_unsupported_compressed_export_mask`: the MRT0 export's
  second word is changed to `0x00005150`, so its top half is
  not `0x8080`: `unsupported compressed export mask at pixel
  byte 132`. (The export opcode itself is matched exactly, so
  only the argument word can trigger this refusal.)
- `refuse_undefined_live_rt_channel`: the high-half mix for v80
  is retargeted at v81, so MRT0's second channel has no live
  half: `undefined live render target channel at pixel byte
  132`.
- `refuse_unsupported_m0_write`: `m0 = s8` (a descriptor table,
  not the primitive mask) throws `unsupported m0 write at pixel
  byte 44`.
- `refuse_invalid_scalar_move`: `s_mov_b32` s20, s0 (undefined)
  throws `invalid scalar move at pixel byte 0`.
- `refuse_invalid_movk_destination`: `s_movk_i32` s102, 0 throws
  `invalid movk destination at pixel byte 0`.
- `refuse_unresolved_bfm_operands`: `s_bfm_b32` s20 with a
  descriptor-table operand throws `unresolved bfm operands at
  pixel byte 0`.
- `refuse_invalid_bfm_scalar_pair`: `s_bfm_b64` s45 (odd
  destination) throws `invalid bfm scalar pair at pixel byte
  0`.
- `refuse_unsupported_interpolation_interface`: an interp word
  before `m0 = s10` throws
  `unsupported interpolation interface at pixel byte 0`.
- `refuse_overwritten_ij_input`: `v_interp_p1/p2` for v0 twice
  throws `overwritten IJ input at pixel byte 12` (the second
  phase 0 finds v0's interpolation already set).
- `refuse_interpolation_phase_mismatch`: phase 0 records
  component 0 for v4 and phase 1 uses component 1:
  `interpolation phase mismatch at pixel byte 12`.
- `refuse_unsupported_fma_modifiers`: the VOP3 FMA arguments
  gain bit 28, throwing `unsupported FMA modifiers at pixel
  byte 88`.
- `refuse_expected_negated_zero_half_addend`: a `pk_fmac_f16`
  whose second word is `0x02000000 | ...` instead of
  `0x82000000 | ...` throws
  `expected negated zero half addend at pixel byte 100`.
- `refuse_instruction_after_final_export`: a move inserted
  between the MRT1 export and `s_endpgm` throws
  `instruction after final export at pixel byte 148`.
- `refuse_incomplete_pixel_exports`: `s_endpgm` right after the
  MRT0 export throws
  `incomplete pixel exports or trailing instructions at pixel
  byte 140`.
- `refuse_trailing_after_endpgm`: a word after `s_endpgm`
  throws `incomplete pixel exports or trailing instructions at
  pixel byte 148`.
- `refuse_unsupported_sampled_pixel_instruction`: the word
  `0xdeadbeef` throws `unsupported sampled pixel instruction
  at pixel byte 0`.
- `refuse_missing_endpgm`: the base program without `s_endpgm`
  throws `missing endpgm at pixel byte 140` (the start of the
  last instruction, the MRT1 export).
- `refuse_invalid_scalar_pair_destination`: `s_mov_b64` s101
  throws `invalid scalar pair destination at pixel byte 0`.
- `refuse_undefined_scalar_pair_source`: s50 is defined and
  s51 is not, so `s_mov_b64` s20, s50 throws
  `undefined scalar pair source at pixel byte 4`.
- `refuse_unsupported_64bit_scalar_constant`: `s_mov_b64` s20
  from the literal `0x80000000` (top bit set, so neither the
  `!(num >> 31)` branch nor the 128..208 branch applies) throws
  `unsupported 64-bit scalar constant at pixel byte 0`.
- `refuse_truncated_sample_args`: a lone sample opcode with no
  argument word throws `truncated instruction at pixel byte 0`.

## Mutation controls

[`tests/cmake/gfx1013_sampled_pixel.cmake`](../../tests/cmake/gfx1013_sampled_pixel.cmake)
registers one CTest test per case plus
`gfx1013_sampled_pixel_all`, and five `WILL_FAIL TRUE`
controls, mirroring `era_gpu_alias_open_base_control` in
`CMakeLists.txt`. Each control builds the same check against a
configure-time copy of `src/gfx1013_sampled_pixel.cpp` with one
guard dropped (the fragment fails configure if the anchor is
gone), and runs the case that guard must catch. The edits keep
the translator compiling, so a control fails because the
translation is wrong, not because the build fails.

- `gfx1013_sampled_pixel_bias_range_mut`: drops the
  `bias <= 4093` bound;
  `refuse_unsupported_primary_bias_pos4094` then accepts bias
  4094 instead of refusing.
- `gfx1013_sampled_pixel_secondary_bias_mut`: drops the
  `bits[2] & 0xfc000` require;
  `refuse_unsupported_secondary_sampler_bias` then accepts the
  sampler instead of refusing.
- `gfx1013_sampled_pixel_incomplete_descriptor_mut`: drops the
  `incomplete descriptor` require;
  `refuse_incomplete_descriptor` then accepts the descriptor
  instead of refusing.
- `gfx1013_sampled_pixel_inverted_lod_mut`: drops the
  `inverted sampler LOD limits` require;
  `refuse_inverted_sampler_lod_limits` then accepts the sampler
  instead of refusing.
- `gfx1013_sampled_pixel_after_final_export_mut`: drops the
  `instruction after final export` require;
  `refuse_instruction_after_final_export` then accepts the move
  after the MRT1 export and reaches `s_endpgm` cleanly.

The meta check adds three model-only mutations that the CMake
fragment does not mutate: dropping the sampler dedup
(`bits[2] &= ~0x3fffu;`, killed by
`valid_sample_bias_neg128`, whose sampler line would keep the
bias field), dropping the implicit mip-filter require (killed
by `refuse_unsupported_implicit_mip_filter`), and dropping the
sample-destination overflow require (killed by
`refuse_sample_dst_overflow`).

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/gfx1013_sampled_pixel_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^gfx1013_sampled_pixel' -V
```
