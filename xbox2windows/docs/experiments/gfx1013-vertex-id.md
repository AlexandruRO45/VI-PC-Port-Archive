# Refusal and mutation tests for gfx1013_vertex_id

`x2w::translate_gfx1013_vertex_id` and
`x2w::translate_gfx1013_buffered_vertex` in
[`src/gfx1013_vertex_id.cpp`](../../src/gfx1013_vertex_id.cpp)
translate a straight-line gfx1013 vertex program to HLSL. The
unbuffered form takes `SV_VertexID` in `v0` and exports `POS0`
and `PARAM0`; the buffered form adds a vertex-buffer table in
`s[0:1]`, a base vertex in `s2`, root tables in `s8`/`s9`, scalar
loads, vertex loads and a `PARAM1` export. The source itself is
unchanged by this change; only tests are added.

[`tests/gfx1013_vertex_id_check.cpp`](../../tests/gfx1013_vertex_id_check.cpp)
calls both functions directly, with no GPU, no device, no dxc.exe
and no Windows header: the check is portable C++17 and links only
`src/gfx1013_vertex_id.cpp`. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, and a refusal
case pins the exact `std::runtime_error` text,
`"<reason> at vertex byte <addr>"`, where `<addr>` is the byte
offset of the failing instruction. There are 54 cases.

## Entry state

`v0` is `vid`, `s0` is the vertex-buffer table, `s1` is its
tagged high word, `s2` is the value `ud1`, `s8` is root table 0
and `s9` is root table 1. The `s_or_b32` with the `0x80000`
literal turns the tagged high word in `s1` into the plain high
word a vertex-stream load requires, and copying table 1 to `s10`
before zeroing `s9` lets both root tables be loaded (table 0
into `s20:23`, table 1 with offset 32 into `s24:27`).

## Cases

### Valid unbuffered programs

- `valid_unbuffered_minimal`: `v_mov v1, v0`, three `v_mov`
  of `0u`, then `pos` and `param0` exports. The HLSL declares
  `uint ud0; uint ud1; uint ud2; ` with no `ud3`, starts with
  `uint r0 = vid;` and wraps the vertex function in the
  rectangle-list `main` guarded by `if (!ud0)`.
- `valid_inline_ints`: inline ints 128 (`0u`) and 192 (`64u`),
  literal `255` with the following word `0x3f800000`
  (`1065353216u`), and float constant 240 (`1056964608u`).
- `valid_negative_ints`: inline ints 193, 208 and 200 map to
  `192u - selector`, which wraps to `4294967295u`,
  `4294967280u` and `4294967288u` (the two's-complement bit
  patterns of -1, -16 and -8).
- `valid_float_constants`: float constants 240..247, the raw
  binary32 words of 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0 and
  -4.0 (`1056964608u`, `3204448256u`, `1065353216u`,
  `3212836864u`, `1073741824u`, `3221225472u`,
  `1082130432u`, `3229614080u`).
- `valid_v_mov_cvt`: `v_mov v1, v0` then `v_cvt_f32_i32 v2, v1`
  gives `asuint(float(asint(r0)))`.
- `valid_v_lshl_and`: `v_lshlrev` (opcode 26) gives
  `r1 << (r0 & 31u)` and `v_and` (opcode 27) gives `r0 & r1`.
- `valid_fma_unbuffered`: `d54b` FMA with no negation bits and
  no modifiers gives
  `asuint(mad(asfloat(0u), asfloat(1u), asfloat(2u)))`.
- `valid_export_disabled_lanes`: `param0` mask 5, with lanes 1
  and 3 naming the disabled register 128, gives
  `o.param0 = float4(asfloat(r0), 0.0, asfloat(r2), 0.0);`.
- `valid_prefetch_priority`: a prefetch word (`0xbfa00000`)
  and a priority word (`0xbf8f0001`) before the minimal
  program are skipped.
- `valid_param1_absent`: the minimal program declares no
  `PARAM1` and mentions no `param1`.
- `valid_export_param0_mask1`: `param0` mask 1 gives
  `o.param0 = float4(asfloat(r0), 0.0, 0.0, 0.0);`.

### Valid buffered programs

- `valid_buffered_ud3_cbuffer`: the vertex load address is
  `vid * ud3 + 8u`, the cbuffer declares `uint ud3; ` and the
  bindings are `srv 0 buf vb 0`.
- `valid_s_mov_b32_ud1`: copying `s2` (`ud1`) to `s10` makes
  selector 10 read `ud1`, and copying 128 to `s11` makes the
  zero high word read `0u`.
- `valid_s_mov_b64_pair`: two `s_mov_b64` copies rebuild the
  four-word table 0 descriptor at `s30:33`, which a buffer
  load then reads as `b0.Load(0u)` with bindings
  `srv 0 buf table 0 0`.
- `valid_s_or_vertex_high`: the `s_or_b32` high-word step
  followed by a vertex load gives bindings `srv 0 buf vb 0`.
- `valid_s_load_table0`: a buffer load from the table 0
  descriptor at offset 16 gives `b0.Load(16u)` through
  `b0.Load(28u)` with bindings `srv 0 buf table 0 0`.
- `valid_s_load_table1_offset32`: a buffer load from the
  table 1 descriptor at offset 32 gives bindings
  `srv 0 buf table 1 32`.
- `valid_s_load_dwordx16`: `s_load_dwordx16` (`0xf4300000`)
  from table 0 loads 16 scalars, `b0.Load(0u)` through
  `b0.Load(60u)`, and the last one is read as `r15`.
- `valid_vertex_tbuffer_2dword`: the `0xe0342000` vertex load
  with imm 8 gives `b0.Load(r0+0u)` and `b0.Load(r0+4u)`
  at address `vid * ud3 + 8u`.
- `valid_vertex_buffer_3dword`: the `0xe03c2000` vertex load
  with imm 12 adds the third dword, `b0.Load(r0+8u)`.
- `valid_v_rsqrt`: `v_rsqrt_f32` gives
  `asuint(rsqrt(asfloat(r0)))`.
- `valid_d503_add_neg`: `d503` add with both negation bits
  set gives `asuint(-asfloat(0u) + -asfloat(1u))`.
- `valid_vop2_all`: VOP2 opcodes 3, 4, 5, 8, 37 and 43 on
  `0u` and `1u` give float add, float subtract, float reverse
  subtract, float multiply, integer add (`r0 + r1`) and
  `mad(asfloat(r0),asfloat(r1),asfloat(r7))`; opcode 43 reads
  the destination's old value, so `v8` is defined first.
- `valid_param1_present`: a buffered `param1` export declares
  `float4 param1 : PARAM1; `, writes `o.param1` and adds the
  `o.param1 = a.param1 + c.param1 - b.param1;` line to the
  rectangle-list `main`.
- `valid_buffered_fma_neg`: buffered FMA with negation bits
  29..31 set gives
  `asuint(mad(-asfloat(0u), -asfloat(1u), -asfloat(2u)))`.
- `valid_clause_waitcnt`: a clause word (`0xbfa10000`) and a
  waitcnt word (`0xbf8c0000`) in a buffered program are
  skipped.

### Refusals

Each pins its exact error text, `"<reason> at vertex byte
<addr>"`:

- `refuse_truncated_instruction`: `v_mov` with src0 255 and
  no literal word following it, at byte 0.
- `refuse_undefined_vgpr`: `v_mov v1, v5` with `v5` never
  defined, at byte 0.
- `refuse_unresolved_scalar_input`: buffered `v_mov v1, s3`
  with `s3` never defined, at byte 0.
- `refuse_unsupported_input_selector_248`,
  `refuse_unsupported_input_selector_254`: selectors 248 and
  254 in an unbuffered `v_mov`, at byte 0.
- `refuse_invalid_buffer_descriptor_range`: a vertex load
  with resource index 31 names scalar base 124, past the
  102 scalars, at byte 16.
- `refuse_unexpected_buffer_descriptor`: a vertex load with
  resource index 5 names the table 0 descriptor, not a
  vertex-buffer descriptor, at byte 32.
- `refuse_overwritten_buffer_descriptor`: overwriting `s21`,
  the second word of the table 0 descriptor, with `ud1`
  breaks a buffer load from it, at byte 36.
- `refuse_unsupported_scalar_load_offset`: a scalar-load
  offset word `0xfa000001`, whose low two bits are not zero,
  at byte 0.
- `refuse_scalar_load_register_range`: a scalar load with
  dest 100 and count 4, past the 102 scalars, at byte 0.
- `refuse_expected_vertex_stream_zero`: a vertex-stream load
  with offset 32, at byte 16.
- `refuse_unresolved_root_table`: a root-table load with
  offset 16 (`16 % 32 != 0`), at byte 4.
- `refuse_unsupported_vertex_load_operands`: a vertex-load
  args word with bit 31 clear, at byte 16.
- `refuse_vertex_load_destination_range`: a vertex load with
  dest 255 and count 2, past the 256 VGPRs, at byte 16.
- `refuse_invalid_scalar_destination`: `s_mov_b32` with dest
  102, at byte 0.
- `refuse_unsupported_scalar_pair`: `s_mov_b64` from `s50:51`,
  which were never defined, at byte 0.
- `refuse_unsupported_scalar_move`: `s_mov_b32` from `s50`,
  which was never defined, at byte 0.
- `refuse_unsupported_vertex_address_high_word`: the word
  after `s_or_b32` is `0x0`, not `0x80000`, at byte 0.
- `refuse_unsupported_add_modifiers`: `d503` args with
  reserved bit 18 set, at byte 0.
- `refuse_unsupported_fma_modifiers_buffered`: buffered FMA
  args with bit 27 set, at byte 0.
- `refuse_unsupported_fma_modifiers_unbuffered`: unbuffered
  FMA args with negation bit 29 set, which the buffered
  `0x18000000` mask allows but the unbuffered `0xf8000000`
  mask forbids, at byte 0.
- `refuse_duplicate_vertex_export`: a second `pos` export,
  at byte 24.
- `refuse_unexpected_disabled_export_operand`: a `param0`
  export with mask 5 whose disabled lane 1 names `v1`
  instead of 128, at byte 24.
- `refuse_incomplete_exports`: `s_endpgm` with `pos` but no
  `param0`, at byte 24.
- `refuse_trailing_instructions`: a word after `s_endpgm`,
  refused at the `s_endpgm` itself, at byte 32.
- `refuse_unsupported_vertex_instruction`: a VOP2 word in an
  unbuffered program, at byte 0.
- `refuse_missing_endpgm`: no `s_endpgm`; the failure address
  is the last instruction's, at byte 24.
- `refuse_param1_unbuffered`: a `param1` export in an
  unbuffered program, at byte 32.

## Mutation controls

[`tests/cmake/gfx1013_vertex_id.cmake`](../../tests/cmake/gfx1013_vertex_id.cmake)
registers the check (C++17, no Windows library) with one CTest
entry per case plus `gfx1013_vertex_id_all`, and five
`WILL_FAIL TRUE` configure-time copy mutations of
`src/gfx1013_vertex_id.cpp`, mirroring
`era_gpu_alias_open_base_control`:

- `gfx1013_vertex_id_overwritten_buffer_descriptor_mut`: the
  overwritten-descriptor check becomes `if (false)`, so
  `refuse_overwritten_buffer_descriptor` fails on acceptance.
- `gfx1013_vertex_id_unresolved_root_table_mut`: the
  `|| offset % 32` clause is dropped, so
  `refuse_unresolved_root_table` fails on acceptance.
- `gfx1013_vertex_id_fma_modifiers_mut`: the unbuffered FMA
  mask widens from `0xf8000000u` to `0x18000000u`, so
  `refuse_unsupported_fma_modifiers_unbuffered` fails on
  acceptance.
- `gfx1013_vertex_id_disabled_export_mut`: the disabled-export
  check becomes `if (false)`, so
  `refuse_unexpected_disabled_export_operand` fails on
  acceptance.
- `gfx1013_vertex_id_trailing_instructions_mut`: the
  `pc != code.size()` clause is dropped, so
  `refuse_trailing_instructions` fails on acceptance.

## Linux audit

[`tests/gfx1013_vertex_id_meta_check.py`](../../tests/gfx1013_vertex_id_meta_check.py)
(no-arg, listed in
[`tests/checks/python-linux/gfx1013_vertex_id.txt`](../../tests/checks/python-linux/gfx1013_vertex_id.txt))
audits the contract, the C++ check, the CMake fragment, this note
and the Linux list entry; runs a Python transliteration of the
translator over all 54 cases; compiles and runs the real C++
check with `g++ -std=c++17`; compiles each of the five CMake
mutation copies the same way and runs its control case, which
must fail; and runs a model mutation audit over 7 mutations
(the 5 CMake controls plus the vertex-stream-zero and
scalar-pair guards the fragment does not mutate).

Run the Linux checks with:

```bash
/tmp/pe-env/bin/python -B tests/gfx1013_vertex_id_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Windows execution (MSVC) awaits Windows verification:

```powershell
ctest --preset dev --no-tests=error -R '^gfx1013_vertex_id' -V
```
