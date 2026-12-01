# v_fract_f64 in the direct C++ compute path (#3518 follow-up)

The direct compute frontend refused the binary64 fract instruction with
`direct DXIL lowering for v_fract_f64`. It now lowers it with 32-bit integer operations only,
following the `v_fract_f16` clamp and the `v_ldexp_f64` subnormal normalizer. The module needs
neither double-precision nor 64-bit integer shader operations, so this lowering does not depend on
the binary64 approach chosen in #3518.

- `v_fract_f64` (VOP1 `0x3e`, VOP3 `0x1be`) writes a 64-bit VGPR pair (`v255` refused) with
  `fract(x) = x - floor(x)`, always in `[0, 1)`. NaN is quieted (`hi | 0x80000`), `±Inf` gives
  `+qNaN` (`0, 0x7FF80000`), `±0.0` and `|x| >= 2^52` give `+0.0` (`-0.0` becomes `+0.0`, matching
  `v_fract_f16`), and a positive `|x| < 1` passes unchanged (including subnormals).
- A negative `|x| < 1` gives `RNE(1 - |x|)` clamped strictly below `1.0`
  (`0x3FEFFFFFFFFFFFFF`). For `|x| <= 2^-54` `RNE(1 - |x|)` rounds to `1.0` and clamps to
  `0x3FEFFFFFFFFFFFFF`, and for `2^-54 < |x| < 2^-53` `RNE(1 - |x|)` is already
  `0x3FEFFFFFFFFFFFFF`, so all `exp < 970` return `0x3FEFFFFFFFFFFFFF`.
  For `970 <= exp <= 1021` the 53-bit significand is shifted right by `r = 1022 - exp` (`[1, 52]`,
  split `wide = r >= 32` like `v_ldexp_f64`), rounded to nearest `2^-53`, then subtracted from
  `2^53` (since `2^53` is even, `RNE(1 - |x|) == 2^53 - RNE(|x|)`); the biased exponent is always
  `1022`. For `exp == 1022` the exact diff `(0x00100000, 0) - (field, lo)` is normalized left
  (`x = -0.5` gives diff `0x00100000`, `steps = 0`, result `0.5`).
- For `1023 <= exp <= 1074` the bottom `1075 - exp` fractional bits are extracted across `hi`
  (`1023..1042`), `lo` (`1043`) and masked `lo` (`1044..1074`): an exact integer gives `+0.0`, a
  positive fraction is normalized directly, and a negative fraction first takes the exact 64-bit
  `unit - frac` (the unit is `2^(1075 - exp)` as a `(hi, lo)` pair) and then shares the same
  6-step `{32, 16, 8, 4, 2, 1}` normalizer as `exp == 1022`, with biased exponent `exp - steps`.
  Every DXIL shift amount is clamped to `[0, 31]` in every lane.
- Abs then neg act on bit 63 before the split. Sources are VGPR pairs, aligned even SGPR pairs,
  integer `0` (`128` -> `+0.0`) and the inline binary64 constants `240..247` (`lo = 0`).
- The op is accepted only under the default MODE for the fields that gfx10 shares between binary16
  and binary64 (denormals kept). The binary16 MODE tracking now also covers this op. Clamp, omod,
  op_sel, modifiers on S1/S2, a src1/src2 field, SDWA, a literal or constant S0 outside
  `128`/`240..247`, an odd SGPR pair, a VCC/EXEC pair, `v255` as source, `v255` as destination,
  and a destination outside the VGPRs are refused. An SDWA-encoded form refuses in the decoder,
  which has no SDWA profile for this op. An SGPR destination is not encodable for VOP1/VOP3 (the
  decoder always maps VDST to `256 + vdst`), so the destination guard's SGPR half is defense in
  depth; the encodable half is pinned by the `v255` destination refusal.
- Writing `v[d:d+1]` invalidates lane spills on both `d` and `d+1` (`clear_vector_spills`), so a
  symbolic lane spilled into either half refuses the pair write.

## Fixture

`tests/native_fract_f64_check.py model|ir|controls|hardware`
(`ctest --preset dev --no-tests=error -R '^native_fract_f64_' -V`). The VOP1 words were assembled with
LLVM 15.0.7 (`clang -cc1as -triple amdgcn -target-cpu gfx1013 -filetype asm -show-encoding`); the VOP3
opcode is `0x180` plus the VOP1 opcode. The references do not transcribe the lowering: the model
cross-checks the bit-level `fract_f64` against an exact `Fraction` reference
(`min(round_exact(Fraction(x) - floor(Fraction(x))), 0x3FEFFFFFFFFFFFFF)`, `+0.0` if the diff is
`0`, `+qNaN` for `±Inf`, NaN preserved) over the boundary values (including `±0.0`, `±MIN_SUB`,
`±2^-55`, `±2^-54`, `±(2^-54 + 1ulp)`, `±2^-53`, `±(2^-53 + 2^-54)`, `±(2^-53 + 1ulp)`,
`±(0.5 - 2^-54)`, `±(0.5 - 2^-53)`, `±0.5`, `±(0.5 + 1ulp)`, `±0.75`, `±(1 - 1ulp)`, `±1.0`,
`±1.25`, `±1.5`, `±(1 + 2^-52)`, the cross-word `exp = 1042/1043/1044` cases, `±(2^52 - 1)`,
`±(2^52 - 0.5)`, `±2^52`, `±DBL_MAX`, `±Inf`, `±sNaN`, `±qNaN` with payloads, and the RNE
tie-even case `±(2^-52 + 2^-54)`) times plain/abs/neg/abs+neg, and 12 self-mutations of the model
each differ from the canonical table. The two spot checks in the task hold:
`-(0.5 - 2^-54)` gives `0.5` and `-(2^-53 + 2^-54)` gives `1.0 - 2^-52`.

- `model` runs on Linux CI (`tests/checks/python-linux/native_fract_f64.txt`).
- `ir` runs the boundary values plus a seeded sweep of 100 random doubles through the IR interpreter
  of `native_f16_alu_check.py` (lane 0) in one e32 dump of at most 1024 stores, the e64 forms (SGPR
  pairs, inline `128`/`240..247`, abs/neg and combined abs+neg) in a second dump, and the boundary
  values as a wave64 container with the `s4`/`0x8a` layout, checking the dump text only (pure
  per-lane VALU ops never emit `@waveExchange`, and the wave64 EXEC setup uses
  `@dx.op.waveActiveOp.i32`, which the interpreter does not implement). The `F.store` 12-bit
  offset wrap is why the dumps are split. The IR needles are the exact immediates (`1072693247`
  for `0x3FEFFFFF`, `1071644672` for `0x3FE00000`, `2146959360` for `0x7FF80000`, `2097152`,
  `1048575`, `2147483648`); `dxc -dumpbin` prints the high-bit constants in signed decimal
  (`-2147483648`).
- `controls` compiles the four hardware programs (`_e32` and `_e64`) and checks that `@main()` has
  no `double`, no `i64 ` and no `fcmp`. It checks that 20 forms are refused with exact error
  substrings and non-zero exit codes, including symbolic lane spills in `v10` and `v11`, and that
  the truncating (`x - trunc(x)`), flushing-subnormal and uncapped-`1.0` references each differ
  from the canonical one.
- `hardware` runs the four programs (four cases each, two words per case on a 32-byte case stride,
  so no two stores in a lane overlap) and compares NaN pairs by class, returning 77 when the
  hardware capabilities are missing.
