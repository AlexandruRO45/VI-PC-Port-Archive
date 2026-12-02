# Unit and mutation tests for gfx1013_isa

`x2w::gfx1013::instruction(code, pc)` in
[`src/gfx1013_isa.cpp`](../../src/gfx1013_isa.cpp) decodes one
gfx1013 instruction at byte `pc` in a code buffer: it classifies
the form, works out the opcode, the word count and the name from
[`src/gfx1013_isa_tables.inl`](../../src/gfx1013_isa_tables.inl),
and refuses a misaligned or truncated instruction, a reserved
FLAT segment, an unknown 6-bit format or an unknown opcode.

[`tests/gfx1013_isa_check.cpp`](../../tests/gfx1013_isa_check.cpp)
calls `instruction()` directly on synthetic words. No GPU, no
device and no dxc.exe is needed: the check is portable C++17 and
links only `src/gfx1013_isa.cpp`. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero. A refusal case
checks the `UnsupportedComputeShader` reason code and diagnostic,
including the byte offset. [`tests/gfx1013_isa_meta_check.py`](../../tests/gfx1013_isa_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux, and compiles each of the five CMake
mutation copies the same way.

## Word layout

- VOP1/VOP2/VOPC have bit 31 clear. VOP1 is major 63 with the
  opcode in bits 9-16, VOPC is major 62 with the opcode in bits
  17-24, and VOP2 takes its opcode from the major field itself.
  The source is the low 9 bits.
- SOP1/SOPC/SOPP have `(a >> 23) == 0x17d/0x17e/0x17f`; SOPK has
  `(a >> 28) == 11` and its opcode in the low 5 bits of
  `(a >> 23)`; anything else with `(a >> 30) == 2` is SOP2, with
  the opcode in the low 7 bits of `(a >> 23)`.
- Every other form has bit 31 set and `(a >> 30) == 3`, with the
  6-bit format in `(a >> 26)`: `0x32` vintrp, `0x33` vop3p,
  `0x35` vop3, `0x36` ds, `0x37` flat/scratch/global, `0x38`
  mubuf, `0x3a` mtbuf, `0x3c` mimg, `0x3d` smem, `0x3e` exp.
  Those forms are at least two words (8 bytes) unless vintrp,
  which is one word (4 bytes).
- MTBUF takes opcode bit 3 from `(word(1) >> 18) & 8`, MIMG takes
  opcode bit 7 from `(a & 1) << 7` and its NSA word count from
  `(a >> 1) & 3`, and FLAT takes its segment from `(a >> 14) & 3`,
  where segment 3 is reserved.

## Cases

All 20 forms, each with exact opcode, size and name:

- `valid_vop1_mov`: VOP1 opcode 1, 4 bytes, `v_mov_b32`.
- `valid_vop2_add`: VOP2 opcode 3, 4 bytes, `v_add_f32`.
- `valid_vopc_cmp`: VOPC opcode 0, 4 bytes, `v_cmp_f_f32`.
- `valid_sop1_mov`: SOP1 opcode 3, 4 bytes, `s_mov_b32`.
- `valid_sop2_add`: SOP2 opcode 0, 4 bytes, `s_add_u32`.
- `valid_sopc_cmp`: SOPC opcode 0, 4 bytes, `s_cmp_eq_i32`.
- `valid_sopp_endpgm`: SOPP opcode 1, 4 bytes, `s_endpgm`.
- `valid_sopk_movk`: SOPK opcode 0, 4 bytes, `s_movk_i32`.
- `valid_vintrp_p1`: VINTRP opcode 0, 4 bytes, `v_interp_p1_f32`
  (the one-word form: the two-word count is reset to one).
- `valid_vop3p_pk_add`: VOP3P opcode 15, 8 bytes, `v_pk_add_f16`.
- `valid_vop3_native`: VOP3 opcode `0x202`, 8 bytes,
  `v_interp_mov_f32` (a native opcode at or above `0x200`).
- `valid_vop3_fallback_vopc`: VOP3 opcode 1, 8 bytes,
  `v_cmp_lt_f32` (opcode below `0x100` falls back to VOPC).
- `valid_vop3_fallback_vop2`: VOP3 opcode `0x103`, 8 bytes,
  `v_add_f32` (opcode `0x100..0x13f` falls back to VOP2).
- `valid_vop3_fallback_vop1`: VOP3 opcode `0x181`, 8 bytes,
  `v_mov_b32` (opcode `0x180..0x1ff` falls back to VOP1).
- `valid_ds_add`: DS opcode 0, 8 bytes, `ds_add_u32`.
- `valid_flat_load`: FLAT segment 0, opcode 12, 8 bytes,
  `flat_load_dword`.
- `valid_scratch_load`: FLAT segment 1, opcode 12, 8 bytes,
  `scratch_load_dword`.
- `valid_global_load`: FLAT segment 2, opcode 12, 8 bytes,
  `global_load_dword`.
- `valid_mubuf_load`: MUBUF opcode 12, 8 bytes,
  `buffer_load_dword`.
- `valid_mtbuf_load`: MTBUF opcode 0, 8 bytes,
  `tbuffer_load_format_x` (second word 0, so bit 3 is clear).
- `valid_mtbuf_bit3`: MTBUF opcode 8, 8 bytes,
  `tbuffer_load_format_d16_x` (second word has bit 21 set, so
  `(word(1) >> 18) & 8` supplies bit 3).
- `valid_mimg_load`: MIMG opcode 0, 8 bytes, `image_load`
  (bit 0 clear, NSA 0).
- `valid_mimg_bit7`: MIMG opcode 128, 8 bytes,
  `image_msaa_load` (bit 0 set supplies opcode bit 7).
- `valid_mimg_nsa1`: MIMG opcode 0, 12 bytes, `image_load`
  (NSA 1 adds one word).
- `valid_mimg_nsa2`: MIMG opcode 0, 16 bytes, `image_load`
  (NSA 2 adds two words).
- `valid_mimg_nsa3`: MIMG opcode 0, 20 bytes, `image_load`
  (NSA 3 adds three words).
- `valid_smem_load`: SMEM opcode 0, 8 bytes, `s_load_dword`.
- `valid_exp`: EXP opcode 0, 8 bytes, `exp`.

Word-count extensions, each 8 bytes unless noted:

- `valid_vop1_ext_233`, `valid_vop1_ext_234`,
  `valid_vop1_ext_249`, `valid_vop1_ext_250`,
  `valid_vop1_ext_255`: VOP1 `v_mov_b32` with src 233, 234,
  249, 250 and 255.
- `valid_vop2_ext_233`, `valid_vop2_ext_234`,
  `valid_vop2_ext_249`, `valid_vop2_ext_250`,
  `valid_vop2_ext_255`: VOP2 `v_add_f32` with src 233, 234,
  249, 250 and 255.
- `valid_vopc_ext_233`, `valid_vopc_ext_234`,
  `valid_vopc_ext_249`, `valid_vopc_ext_250`,
  `valid_vopc_ext_255`: VOPC `v_cmp_f_f32` with src 233, 234,
  249, 250 and 255.
- `valid_vop2_madmk`, `valid_vop2_madak`, `valid_vop2_fmamk`,
  `valid_vop2_fmaak`: VOP2 opcodes 32, 33, 44 and 45 extend to
  8 bytes even with src 0, because the name contains `madmk`,
  `madak`, `fmamk` or `fmaak`.
- `valid_sop1_src255`: SOP1 `s_mov_b32` with src 255.
- `valid_sop2_src0_255`: SOP2 `s_add_u32` with src0 255.
- `valid_sop2_src1_255`: SOP2 `s_add_u32` with src1 255.
- `valid_sopc_src0_255`: SOPC `s_cmp_eq_i32` with src0 255.
- `valid_sopc_src1_255`: SOPC `s_cmp_eq_i32` with src1 255.
- `valid_sopk_setreg_imm32`: SOPK opcode 21, 8 bytes,
  `s_setreg_imm32_b32` (the only SOPK opcode that extends).
- `valid_vop3_literal_src0`, `valid_vop3_literal_src1`,
  `valid_vop3_literal_src2`: VOP3 opcode `0x202`, 12 bytes,
  `v_interp_mov_f32`, with literal 255 in src0, src1 and src2
  of the second word.
- `valid_vop3p_literal_src0`, `valid_vop3p_literal_src1`,
  `valid_vop3p_literal_src2`: VOP3P opcode 15, 12 bytes,
  `v_pk_add_f16`, with literal 255 in src0, src1 and src2.

Non-zero `pc` slicing:

- `valid_pc_offset_vop1`: an `s_endpgm` word at byte 0, then a
  VOP1 `v_mov_b32` decoded at `pc` 4.
- `valid_pc_offset_mimg_nsa2`: an `s_endpgm` word at byte 0,
  then an MIMG NSA 2 `image_load` decoded at `pc` 4, 16 bytes.
- `valid_pc_offset_vop3_literal`: an `s_endpgm` word at byte 0,
  then a VOP3 literal `v_interp_mov_f32` decoded at `pc` 4,
  12 bytes.

Refusals, each pinning its exact error substring:

- `refuse_unknown_vop3` and `refuse_unknown_vopc_sdwa` check
  the `unknown_isa_opcode` code for VOP3 opcode `0x200` and
  VOPC opcode `0x40` with an SDWA extension. They also check
  that a structural probe returns the form, opcode and size with
  an empty mnemonic. The other refusals check the `invalid_isa` code.
- `refuse_pc_misaligned_1`, `refuse_pc_misaligned_2`,
  `refuse_pc_misaligned_6`: `pc` 1, 2 and 6 throw
  `truncated or misaligned gfx1013 instruction at byte 1`,
  `... at byte 2` and `... at byte 6`.
- `refuse_empty_code`: an empty code buffer throws
  `truncated or misaligned gfx1013 instruction at byte 0`.
- `refuse_short_code`: a 3-byte code buffer throws the same
  message at byte 0.
- `refuse_truncated_vop3`: a 4-byte VOP3 (its second word is
  missing) throws the truncated message at byte 0.
- `refuse_truncated_vop2_src255`: a 4-byte VOP2 with src 255
  throws the truncated message at byte 0.
- `refuse_truncated_vop1_src255`: a 4-byte VOP1 with src 255
  throws the truncated message at byte 0.
- `refuse_truncated_sop1_src255`: a 4-byte SOP1 with src 255
  throws the truncated message at byte 0.
- `refuse_truncated_mimg_nsa1`: an 8-byte MIMG with NSA 1
  (its third word is missing) throws the truncated message at
  byte 0.
- `refuse_truncated_mtbuf`: a 4-byte MTBUF (its second word,
  which supplies opcode bit 3, is missing) throws the truncated
  message at byte 0.
- `refuse_flat_reserved_segment`: a FLAT word with segment 3
  throws `reserved FLAT segment at byte 0`.
- `refuse_flat_reserved_segment_pc8`: the same word at `pc` 8
  throws `reserved FLAT segment at byte 8`.
- `refuse_unknown_format_39`, `refuse_unknown_format_3b`,
  `refuse_unknown_format_3f`: 6-bit formats `0x39`, `0x3b`
  and `0x3f` throw
  `unknown gfx1013 instruction format at byte 0`.
- `refuse_unknown_format_30_pc4`: format `0x30` at `pc` 4
  throws `unknown gfx1013 instruction format at byte 4`.

## Mutation controls

[`tests/cmake/gfx1013_isa.cmake`](../../tests/cmake/gfx1013_isa.cmake)
registers one CTest test per case plus `gfx1013_isa_all`, and
five `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each
control builds the same check against a configure-time copy of
`src/gfx1013_isa.cpp` with one guard dropped (the fragment fails
configure if the anchor is gone), and runs the case that guard
must catch. The edits keep the decoder compiling, so a control
fails because the decode is wrong, not because the build fails.

- `gfx1013_isa_mtbuf_bit3_mut`: drops `| ((word(1) >> 18) & 8)`;
  `valid_mtbuf_bit3` then decodes as opcode 0 instead of 8.
- `gfx1013_isa_mimg_nsa_mut`: drops the NSA count
  (`count += (a >> 1) & 3;` becomes `count += 0;`);
  `valid_mimg_nsa3` then decodes as 8 bytes instead of 20.
- `gfx1013_isa_vop3_fallback_mut`: drops the VOP3 fallback
  guard (`if (form == Form::vop3 && name.empty()) {` becomes
  `if (false) {`); `valid_vop3_fallback_vop2` then reports an
  unknown opcode.
- `gfx1013_isa_vop2_madmk_mut`: drops the `madmk` name check;
  `valid_vop2_madmk` then decodes as 4 bytes instead of 8.
- `gfx1013_isa_flat_segment_mut`: drops the segment 3 throw
  (`if (segment == 3)` becomes `if (false)`);
  `refuse_flat_reserved_segment` then decodes as a global load
  instead of refusing.

The meta check adds three model-only mutations that the CMake
fragment does not mutate: dropping src 255 from the VOP
extension set (killed by `valid_vop1_ext_255`), dropping the
SOPK `s_setreg_imm32_b32` extension (killed by
`valid_sopk_setreg_imm32`), and dropping the VOP3/VOP3P
literal 255 check (killed by `valid_vop3_literal_src0`).

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/gfx1013_isa_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^gfx1013_isa' -V
```
