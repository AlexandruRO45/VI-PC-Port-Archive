# Mesh small ALU forms and v_pack_b32_f16 constant sources (part of #3703)

Two mesh refusal groups in the direct C++ DXIL path are now lowered. Both are fail-closed: every form
outside the ones listed below keeps a named refusal.

## v_pack_b32_f16 constant sources

`src/gfx1013_direct_compute.inl` (`v_pack_b32_f16`) used to refuse every source in `128..255` with
`unsupported v_pack_b32_f16 constant source`. A constant source is now a binary16 operand, as in the existing
f16 conversions (`v_cvt_norm_*_f16`):

- An inline float (`240..248`) reads its binary16 encoding (`1.0` is `0x3c00`, not the low half `0x0000` of
  `0x3f800000`).
- An inline integer (`128..208`, `0..64` and `-1..-16`) reads its value truncated to 16 bits (`1` is `0x0001`,
  `-1` is `0xffff`).
- A literal (`255`) reads its low 16 bits.
- `abs` clears bit 15 and then `neg` toggles it, as for a register half.

Still refused: a high-half `op_sel` on any constant source (the high half of a constant is not modelled), the
non-constant special operands (`209..239`, `249..254`, for example SCC, VCCZ, EXECZ and LDS direct), clamp, omod,
destination or third-source `op_sel`, third-source `abs`/`neg`, SDWA and DPP.

In mesh programs a `v_pack_b32_f16` result now counts as wave-uniform when both sources are uniform, so a
following `v_readfirstlane_b32` needs no group-shared broadcast.

## Mesh small ALU forms

`src/gfx1013_direct_mesh.inl` now routes these forms to the shared lowering:

| Form | Lowering | Kept refusals |
|---|---|---|
| `v_cmpx_<p>_f32`, 14 predicates (`lt eq le gt lg ge o u nge nlg ngt nle neq nlt`) | EXEC narrows to `fcmp`. Ordered predicates drop a NaN lane, unordered ones keep it | `f`, `tru`, `class`, `abs`/`neg`, clamp, DPP, SDWA |
| `s_cmpk_<op>_{i32,u32}` (12 forms) | SCC = `icmp`; SIMM16 sign-extended for i32, zero-extended for u32 | compared operand VCC, EXEC, M0 or another special register |
| `s_bcnt0_i32_b32`, `s_bcnt1_i32_b32` | `dx.op.unaryBits.i32(31)` (of `~S0` for bcnt0); SCC = `D != 0` | a VCC, EXEC or M0 source; a VCC or EXEC destination |
| `v_min_f32` | `dx.op.binary.f32(36)` (FMin); `abs`/`neg` as sign-bit operations | clamp, omod, `op_sel`, DPP, SDWA |
| `v_bfi_b32` | `(S0 & S1) \| (~S0 & S2)` | `abs`/`neg`, clamp, omod, `op_sel`, DPP |

## Fixture

[`tests/native_mesh_small_alu_pack_check.py`](../../tests/native_mesh_small_alu_pack_check.py) via
[`tests/cmake/native_mesh_small_alu_pack.cmake`](../../tests/cmake/native_mesh_small_alu_pack.cmake)
(`native_mesh_small_alu_pack_ir`, no GPU). It compiles source-built mesh programs with `compile_dxil` and inspects the
`dxc -dumpbin` IR:

- 14 `v_pack_b32_f16` constant cases evaluated bit for bit from the emitted integer IR (with a neg-before-abs
  control), plus a VGPR high half beside a constant.
- 30 `v_cmpx_*_f32` cases (each predicate with a `0.5` and a NaN input, plus e64 `eq` and `neq`).
- 36 `s_cmpk_*` cases (each of the 12 forms with SIMM16 `7`, `0x8000` and `0xffff`). The opposite extension is
  absent from the IR.
- 4 `s_bcnt*_i32_b32`, 3 `v_min_f32` (including a merge under a narrowed EXEC) and 5 `v_bfi_b32` cases (4 evaluated
  bit for bit).
- 8 uniformity cases: uniform sources give no `v_readfirstlane_b32` broadcast, and one varying source gives one.
- 48 refusals, including undefined entry registers, unbound SGPRs and a VGPR read after it was written only under
  a narrowed EXEC.

[`tests/native_pack_b32_f16_check.py`](../../tests/native_pack_b32_f16_check.py) (`native_pack_b32_f16_ir`) used
to assert refusal of `1.0`, the integer `1` and a literal. Those three forms are now evaluated positive cases (8 constant
cases). Its refusal list now covers a high-half `op_sel` on an inline constant and on a literal, SCC (`253`) and the
reserved operand `209`.

Measured on 2.12.2026, `main` `f365f125` plus this change, Windows 10.0.26200, `dev` (Debug) and `release` presets:
`ctest --no-tests=error -R 'native_direct_container|native_direct_mesh|native_mesh_small_alu_pack_ir|v_pack_b32_f16|^native_pack_b32_f16_ir$'`
gave 4/4 passed in both presets.
