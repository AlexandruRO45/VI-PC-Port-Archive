# Unit, refusal, and mutation tests for gfx1013_pixel

`x2w::translate_gfx1013_constant_pixel(code)` and
`x2w::direct_gfx1013_constant_pixel(code)` in
[`src/gfx1013_pixel.cpp`](../../src/gfx1013_pixel.cpp) decode a
headerless, little-endian gfx1013 pixel program with one full,
uncompressed float MRT0 export into an HLSL string and a DXIL 1.0
module. The source itself is unchanged by this change; only tests
are added.

[`tests/gfx1013_pixel_check.cpp`](../../tests/gfx1013_pixel_check.cpp)
calls both entry points directly on synthetic programs built with
the helpers below. No GPU, no device and no dxc.exe is needed:
the check is portable C++17 and links only
`src/gfx1013_pixel.cpp`. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, a valid case
pins the exact HLSL string and the exact DXIL 1.0 module, and a
refusal case pins the exact `std::runtime_error` substring
`"<reason> at <pc>"` (except the missing-final-export refusal,
which carries no byte offset).
[`tests/gfx1013_pixel_meta_check.py`](../../tests/gfx1013_pixel_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux, and compiles each of the five CMake
mutation copies the same way.

## Word layout

- `v_mov_b32` is `0x7e000200 | dst << 17 | src`, where `src` is
  the 9-bit operand in bits 0..8 and `dst` is the VGPR in bits
  17..24. `src` 128..192 is the inline integer `src - 128`
  (0..64), `src` 193..208 is the negative inline integer
  `192 - src` (-1..-16, as a `uint32_t`), `src` 240..247 is an
  inline float (0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0),
  `src` 255 reads the trailing 32-bit literal dword, and `src`
  256..511 copies VGPR `src - 256`. Every other `src` is
  unresolved.
- MRT0 export is `0xf800180f` with a second word holding the
  VGPR for each channel in bytes 0..3 (channel 0 in the low
  byte); `s_endpgm` is `0xbf810000` and must be the final word.
  A second `v_mov_b32` to the same VGPR overwrites it, and a
  copy reads the value the source VGPR holds at that point, so
  copies chain.
- HLSL output is exactly
  `float4 main() : SV_Target0 { return asfloat(uint4(...)); }`
  with the four decoded words as `Nu` values. The DXIL 1.0
  module is exactly `target triple = "dxil-ms-dx"` with four
  `call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 <c>,
  float bitcast (i32 <v> to float))` lines and
  `!dx.shaderModel = !{!"ps", i32 6, i32 0}`.

## Valid cases

136 cases in total: 108 valid and 28 refusals.

- `valid_inline_int_128` .. `valid_inline_int_192`: every inline
  integer 128..192, each written to v0..v3 and exported; the
  value is `src - 128` (0..64). The endpoints are
  `valid_inline_int_128` (value 0) and `valid_inline_int_192`
  (value 64).
- `valid_inline_neg_193` .. `valid_inline_neg_208`: every
  negative inline integer 193..208, each written to v0..v3 and
  exported; the value is `192 - src` as a `uint32_t` (-1..-16).
  The endpoints are `valid_inline_neg_193` (value 4294967295)
  and `valid_inline_neg_208` (value 4294967280).
- `valid_inline_float_240` .. `valid_inline_float_247`: every
  inline float 240..247, each written to v0..v3 and exported.
  The endpoints are `valid_inline_float_240` (0.5,
  `0x3f000000`) and `valid_inline_float_247` (-4.0,
  `0xc0800000`).
- 32-bit literals (`src == 255`, one literal dword per
  destination): `valid_literal_00000000`,
  `valid_literal_00000001`, `valid_literal_12345678`,
  `valid_literal_3f800000`, `valid_literal_bf800000`,
  `valid_literal_7f800000` (+inf), `valid_literal_ff800000`
  (-inf), `valid_literal_7fc00000` (quiet NaN),
  `valid_literal_7f800001` (signalling NaN),
  `valid_literal_80000000` (-0.0), `valid_literal_deadbeef`,
  `valid_literal_ffffffff`.
- `valid_base_distinct`: v0 = 0 (inline int), v1 = 1 (inline
  int), v2 = 2.0 (inline float 244), v3 = 1.0 (literal
  `0x3f800000`), exported as v0..v3. The HLSL and DXIL are
  pinned literally as well as through the computed helpers:
  `float4 main() : SV_Target0 { return asfloat(uint4(0u,1u,1073741824u,1065353216u)); }`.
- `valid_vgpr_copy_chain`: v1 copies v0, v2 copies v1, v3
  copies v0; all channels are 0.
- `valid_vgpr_overwrite`: v0 is written twice (0, then 2) and
  v1 copies the new v0; v3 copies v2 (1). The channels are
  (2, 2, 1, 1).
- `valid_export_repeated`: the export selects v2 for every
  channel; the channels are (2, 2, 2, 2).
- `valid_export_swizzle`: the export selects the VGPRs in
  reverse order (v3, v2, v1, v0); the channels are (3, 2, 1, 0).
- `valid_export_high_vgpr`: destinations v200..v203 with the
  export bytes 200, 201, 202, 203; the channels are
  (0, 1, 1073741824, 1065353216), as in the base program.
- `valid_mixed_sources`: one program mixing an inline int (2),
  a negative inline int (-8, 4294967288), an inline float (-2.0,
  3221225472) and a literal (42).

## Refusals

Each refusal pins its exact error substring, including the byte
offset of the faulting instruction, except the missing-final
refusal, which carries no offset:

- `refuse_truncated_single_byte`: a 1-byte program throws
  `truncated pixel program at 0`.
- `refuse_truncated_tail_1byte`, `refuse_truncated_tail_2byte`,
  `refuse_truncated_tail_3byte`: a `v_mov_b32` followed by 1, 2
  or 3 trailing bytes throws `truncated pixel program at 4`.
- `refuse_truncated_missing_literal`: a `v_mov_b32` with
  `src == 255` and no trailing literal dword throws
  `truncated pixel program at 4`.
- `refuse_truncated_missing_export_sources`: an `0xf800180f`
  export with no sources dword throws
  `truncated pixel program at 8`.
- `refuse_unsupported_bad_opcode`: the word `0xdeadbeef`
  throws `unsupported pixel instruction at 0`.
- `refuse_unsupported_endpgm_before_export`: `s_endpgm` before
  any export throws `unsupported pixel instruction at 0`
  (the end-of-program branch only returns once an export has
  been seen).
- `refuse_unsupported_bad_opcode_after_mov`: a zero word after
  a `v_mov_b32` throws `unsupported pixel instruction at 4`.
- `refuse_expected_final_bad_opcode_after_export`: a bad opcode
  after the export throws `expected final s_endpgm at 12`.
- `refuse_expected_final_mov_after_export`: a `v_mov_b32`
  after the export throws `expected final s_endpgm at 12`.
- `refuse_expected_final_trailing_after_endpgm`: a `v_mov_b32`
  after `s_endpgm` throws `expected final s_endpgm at 12`
  (the `s_endpgm` branch only returns when it is the final
  word).
- Unresolved `v_mov` sources, one representative per gap in the
  operand map (0..105, 106..127, 209..239, 248..254):
  `refuse_unresolved_src_0`, `refuse_unresolved_src_105`,
  `refuse_unresolved_src_106`, `refuse_unresolved_src_127`,
  `refuse_unresolved_src_209`, `refuse_unresolved_src_239`,
  `refuse_unresolved_src_248`, `refuse_unresolved_src_254`,
  each throwing `unresolved v_mov source at 0`.
- `refuse_unresolved_src_at_4`: a `v_mov_b32` with `src` 0
  after a valid move throws `unresolved v_mov source at 4`.
- `refuse_unresolved_uninitialized_vgpr`: copying v5, which
  was never written, throws `unresolved v_mov source at 4`.
- `refuse_uninitialized_export_v0`: an export with no VGPR
  written throws `uninitialized export VGPR at 0`.
- `refuse_uninitialized_export_v1`: an export after only v0
  is written throws `uninitialized export VGPR at 4`.
- `refuse_uninitialized_export_v3`: an export after only
  v0..v2 are written throws `uninitialized export VGPR at 12`.
- `refuse_missing_empty`: an empty program throws
  `missing final MRT0 export or s_endpgm`. The decoder only
  reads a word when at least one byte remains, so the empty
  program never reaches the truncated-program throw.
- `refuse_missing_mov_only`: a lone `v_mov_b32` throws
  `missing final MRT0 export or s_endpgm`.
- `refuse_missing_export_only`: four moves and an export with
  no `s_endpgm` throws `missing final MRT0 export or s_endpgm`.

## Mutation controls

[`tests/cmake/gfx1013_pixel.cmake`](../../tests/cmake/gfx1013_pixel.cmake)
registers one CTest test per case plus `gfx1013_pixel_all`,
and five `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each
control builds the same check against a configure-time copy of
`src/gfx1013_pixel.cpp` with one guard dropped (the fragment
fails configure if the anchor is gone), and runs the case that
guard must catch. The edits keep the translator compiling, so a
control fails because the translation is wrong, not because the
build fails.

- `gfx1013_pixel_inline_int_mut`: drops the inline-integer
  offset by one (`dst = src - 128;` becomes
  `dst = src - 127;`); `valid_inline_int_128` then decodes
  src 128 to 1 instead of 0.
- `gfx1013_pixel_inline_neg_mut`: drops the negative
  inline-integer offset by one (`dst = 192u - src;` becomes
  `dst = 193u - src;`); `valid_inline_neg_193` then decodes
  src 193 to 0 instead of -1.
- `gfx1013_pixel_inline_float_mut`: replaces the inline-float
  table entry for 1.0 with 0.5; `valid_inline_float_242`
  then decodes src 242 to `0x3f000000` instead of
  `0x3f800000`.
- `gfx1013_pixel_vgpr_copy_mut`: raises the VGPR-copy lower
  bound by one (`src >= 256` becomes `src > 256`);
  `valid_vgpr_copy_chain` then refuses its copy of v0 as an
  unresolved source.
- `gfx1013_pixel_endpgm_trailing_mut`: drops the
  `pc == code.size()` check on `s_endpgm`;
  `refuse_expected_final_trailing_after_endpgm` then returns
  its color instead of refusing the trailing word.

The meta check adds three model-only mutations that the CMake
fragment does not mutate: dropping the `src == 255` literal
branch (killed by `valid_base_distinct`, the only valid case
using a literal), changing the export opcode `0xf800180f`
(killed by `valid_base_distinct`, the only valid case
exercising the export as a valid program), and dropping the
uninitialized-export-VGPR throw (killed by
`refuse_uninitialized_export_v0`, whose export would otherwise
read an unset VGPR as 0).

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/gfx1013_pixel_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^gfx1013_pixel' -V
```
