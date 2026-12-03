# Mesh frontend vector bit-select and binary16 narrowing

The direct C++ mesh frontend behind `gfx1013-raw-ms` now lowers two more forms
that the forced slot 86 mesh path refused. After the scalar bit operations, the census of the
2 873 title requests ordered the next refusals `v_cvt_f16_f32` (357) and
`v_and_or_b32` (331), followed by the control-flow, heap-provenance and pixel
blocks.

## Lowering

Both names join the vector list in
[gfx1013_direct_mesh.inl](../../src/gfx1013_direct_mesh.inl) that already handles
`v_or3_b32`, `v_add3_u32` and the other three-source forms, so they share
`arithmetic()` with the compute frontend.

- `v_and_or_b32` (VOP3 `0x371`) takes its arity of three from the
  `alu_rules` entry and lowers to `(S0 & S1) | S2`. The shared operand gate
  still refuses `abs`, `neg`, `clamp` and `omod`.
- `v_cvt_f16_f32` (VOP1 `0x0A`) narrows S0 with the same integer
  round-to-nearest-even conversion the compute frontend uses, so desktop
  conversion and denormal handling cannot change the encoding: the sign comes
  from bit 31, binary32 subnormals become signed zeros, a binary16 subnormal is
  kept, the 65520 tie and everything above it give `0x7c00`, and a NaN keeps
  its quiet bit (`0x7e00`). The low half of the destination receives the
  encoding and the high half keeps the reaching destination value, as the
  compute frontend and the RDNA 2 high-half-preservation rule do. Because the
  merged word reads the destination, an unproven destination still refuses
  (`unproven mesh entry register`); the conversion is not treated as a
  uniform result for `v_readfirstlane`.

## Observed IR

With `s20 = 0x0000ffff` and `s21 = 0x00ff0000`, the source-built
`v_and_or_b32 v1, v0, s20, s21` emits `and i32 %v0, 65535` then
`or i32 %and, 16711680`, and POS0.x exports that word.

`v_cvt_f16_f32 v1, v3` with v3 holding 1.0f, 0.0f or -2.0f emits
`lshr i32 <bits>, 16` with `and ... 32768` for the sign,
`and i32 <bits>, 2147483647`, `lshr ... 23` and `and ... 8388607` for the
magnitude, exponent and fraction, the nearest-even narrowing with
`icmp ugt i32 %exp, 142` giving `31744`, `icmp ugt i32 %mag, 2139095040`
selecting `32256` plus the quiet bits, then `or i32 %narrow, %sign`,
`and i32 %destination, -65536` and the final `or`. POS0.x exports the whole
word.

## Controls

An unbound third source keeps `unbound numeric SGPR s24`. A conversion from an
unproven VGPR 24 or into an unproven VGPR 5 keeps `unproven mesh entry
register`.

**Reproduce** with
`ctest --preset release --no-tests=error -R '^native_direct'`.

## Small ALU follow-up: `v_xad_u32` and `v_log_f32`

The next census row was the small ALU group: `v_xad_u32` (66 first refusals),
`v_log_f32` (37) and `ds_swizzle_b32` (17). The first two join the same vector
list; `ds_swizzle_b32` still needs a lane-swizzle exchange and stays refused.

- `v_xad_u32` (VOP3 `0x345`) takes three sources and lowers to
  `(S0 ^ S1) + S2` modulo 2^32, the same expression the compute frontend
  uses. The plain VOP3 spelling is required; `abs`, `neg`, `clamp`, `omod`,
  `op_sel`, SDWA and DPP stay refused by the shared operand gate.
- `v_log_f32` (VOP1 `0x27`) evaluates DXIL Log
  (`dx.op.unary.f32`, opcode 23) through the shared float ALU. Source
  modifiers, `clamp`, `omod`, `op_sel`, SDWA and DPP keep their existing
  refusals.

With `s20 = 0x0000ffff` and `s21 = 0x00ff0000`, the source-built
`v_xad_u32 v1, v0, s20, s21` emits `xor i32 %v0, 65535` then
`add i32 %xor, 16711680`, and POS0.x exports that word. The unbound-source
control keeps `unbound numeric SGPR s24`.

`v_log_f32 v1, v0` emits `call float @dx.op.unary.f32(i32 23, float ...)`
and exports the bitcast result through POS0.x.

**Reproduce** with
`python -B tests/native_direct_mesh_check.py <compile_dxil.exe> <dxc dir>`
or `ctest --preset release --no-tests=error -R '^native_direct'`.


## Mesh median and base-2 exponentiation

The mesh vector ALU admits VOP3 `v_med3_f32` and VOP1 or VOP3
`v_exp_f32` through the shared direct float ALU. The median path tests
all three inputs for NaN and selects the folded FMin result in that case.
When all operands are numeric it uses the median expression. The
exponent uses DXIL Exp (opcode 21), which evaluates a base-2 power. Both
operations accept source abs and neg in their valid encoded positions.

Clamp, omod, op_sel, SDWA and DPP stay refused. The wide exponent also
refuses nonzero unused source fields and modifiers on unused operands.
The fixture evaluates the DXIL feeding the position export. It covers a
NaN in each median operand, multiple NaNs, infinities, and positive and
negative exponents.

```powershell
ctest --preset pr --no-tests=error -R '^native_mesh_med3_exp_ir$'
```

The [mesh census](https://github.com/R0Y00/Xbox2Windows/issues/3703#issuecomment-7368154618)
reports 67 first refusals at the median and 23 at the exponent.
