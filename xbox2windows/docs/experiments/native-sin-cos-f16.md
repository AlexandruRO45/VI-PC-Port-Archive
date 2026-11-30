# Binary16 VOP1/VOP3/SDWA `v_sin_f16` and `v_cos_f16` in direct Compute DXIL

Issue #3298 (Refs #2935) lowers `v_sin_f16` (`0x60` / `0x1e0`) and `v_cos_f16`
(`0x61` / `0x1e1`) in the direct Compute DXIL translator via
`binary16_unary()` (`src/gfx1013_compute_native.cpp`) and `DirectCompute::trig_turns()`
/ `float_alu()` (`src/gfx1013_direct_compute.inl`).

## Lowering & Semantics

- Both instructions share `trig_turns()` with `v_sin_f32` and `v_cos_f32`. It reduces the widened binary32 angle
  in revolutions with round-to-nearest-even (`part = a - Round_ne(a)`, DXIL op 26, so `|part| <= 0.5`), keeps a
  signed zero angle, multiplies by `2 * pi` and selects an exact `+0.0` at `|part| == 0.5` for sin and
  `|part| == 0.25` for cos, before `packed_half_rne()`. An angle of +0.75 turns reduces to -0.25.
- Special values on the modified binary16 source:
  - `±Inf` and `NaN` (`|source| >= 0x7c00`) give the quiet NaN `0x7e00`, whatever NaN the host Sin/Cos returns.
  - `v_sin_f16(-0.0)` (`0x8000`) gives `-0.0` (`0x8000`) even on a host whose Sin loses the sign of zero; `v_cos_f16(±0.0)`
    returns `+1.0` (`0x3c00`).
- Preserves destination high bits `D[31:16]` on VOP1/VOP3 and supports SDWA
  subword selection/padding/preservation, `abs`/`neg`, SGPR/VGPR/literal, and
  inline float/integer constants under the default binary16 RNE + keep-denormals
  `MODE` contract.
- Refuses `clamp`, `omod`, high-half VOP3 `op_sel`, DPP16/DPP8 encodings,
  non-default binary16 `MODE`, and SDWA high-half selection on inline constants.

## Verification

- [native_sin_cos_f16_check.py](../../tests/native_sin_cos_f16_check.py) checks 37 cases (`VOP1`, `VOP3`, `SDWA`,
  `abs`/`neg` including sin on negative halves, inline/literal/SGPR/overlap, `±0`, `±0.25`, `±0.5`, `±0.75`,
  `-1.75`, `2048.0`, `65504.0`, `±Inf`, `qNaN`, `sNaN`, subnormals, general angles) and 8 refusals in `ir`,
  `controls` and `hardware` (`tests/cmake/native_sin_cos_f16.cmake`).
- `ir` evaluates the IR on a model host and compares every bit, NaN payloads too. The model keeps NaN payloads
  (also through `legacyF16ToF32`), answers an invalid operation with the negative quiet NaN `0xffc00000` (as x86
  SSE does) and has Sin return `+0` for a zero angle. D3D fixes none of these, so the NaN select and the `-0.0`
  select of `v_sin_f16` are each needed on that host: removing either, or changing the NaN test from `uge` to
  `ugt`, fails `ir`. The `a == 0` select inside `trig_turns()` belongs to the shared `v_sin_f32` path; for binary16
  the `-0.0` select covers the same case.
- `hardware` compares NaN, `±0` and `±1` results exactly. Other results accept `2^-20` absolute plus two binary16
  ulp of the expected value.

## Accuracy

No documented error bound for DXIL `Sin` and `Cos` was found. The parts of the Direct3D 11.3 functional
specification read for this note (section 3.1, floating-point rules) list none, and the instruction reference rows
were not reachable. The `hardware` tolerance is therefore an assumption, not a host contract: a binary32 error of
at most `2^-20` absolute for an argument in [-pi, pi]. Near a zero crossing only that absolute part applies, so the
check cannot tell a tiny result such as `sin_subnormal` (about 3.7e-7) from zero. The RDNA2 accuracy of
`V_SIN_F16`/`V_COS_F16` was not compared. The readback is not measured on this machine (capability skip 77).
