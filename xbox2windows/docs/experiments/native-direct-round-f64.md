# v_ceil_f64, v_floor_f64, v_trunc_f64 and v_rndne_f64 in the direct C++ compute path (#3518 follow-up)

The direct compute frontend refused the four binary64 rounding instructions with
`direct DXIL lowering for v_ceil_f64` (and the other three names). It now lowers them with 32-bit integer
operations only, following the `v_*_f16` rounding shape and the `v_cmp_*_f64` pair rules. The module needs
neither double-precision nor 64-bit integer shader operations, so this lowering does not depend on the
binary64 approach chosen in #3518.

- The result is selected by the biased exponent: `exp >= 1075` (`|x| >= 2^52`, Inf, NaN) passes the pair
  unchanged, NaN payload included; `exp < 1023` (`|x| < 1`, including `±0.0` and subnormals) rounds to a
  signed zero or one; in between, the fractional bits sit in `lo` (`exp` 1044..1074), straddle the word
  boundary (`exp` 1043, where the fraction is all of `lo` and the half point is `0x80000000`), or split
  across `hi` and `lo` (`exp` 1023..1042). A rounding carry into the high word is plain integer addition,
  which also carries a mantissa into the exponent (`1.9999...` rounds to `2.0`).
- `rndne` rounds to nearest even: a tie rounds up only when the integer part is odd (the bit at the unit
  position in `lo` or `hi`). Below one, `|x| == 0.5` exactly rounds to even (`±0.0`) while `|x| > 0.5`
  rounds to `±1.0`, including `0x3fe00000_00000001`, where only `lo != 0` exceeds one half.
- The nonzero test below one looks at `lo` too, so a tiny subnormal is not mistaken for zero. The sign of
  a zero result is the input sign (`-0.0` stays `-0.0`).
- Abs then neg act on bit 63 before rounding. Sources are VGPR pairs, aligned even SGPR pairs, integer `0`
  (`128` -> `+0.0`) and the inline binary64 constants `240..247` (`lo = 0`).
- The op is accepted only under the default MODE for the fields that gfx10 shares between binary16 and
  binary64 (denormals kept). The binary16 MODE tracking now also covers it. Clamp, omod, op_sel,
  modifiers on S1/S2, a src1/src2 field, SDWA, a literal or constant S0 outside `128`/`240..247`, an odd
  SGPR pair, a VCC/EXEC pair, `v255` as source or destination, and a destination outside the VGPR pairs
  are refused (like the binary64 conversions, a VGPR pair is not required to start at an even register).
  An SDWA-encoded form refuses in the decoder, which has no SDWA profile for these ops.
- Writing `v[d:d+1]` invalidates lane spills on both `d` and `d+1` (`clear_vector_spills`).

## Fixture

`tests/native_round_f64_check.py model|ir|controls|hardware`
(`ctest --preset dev --no-tests=error -R '^native_round_f64_' -V`). The VOP1 words were assembled with
LLVM 15.0.7 (`clang -cc1as -triple amdgcn -target-cpu gfx1013 -filetype asm -show-encoding`); the VOP3
opcode is `0x180` plus the VOP1 opcode. The references do not transcribe the lowering: the model
cross-checks the bit-level `round_f64` against `math.ceil`/`floor`/`trunc` and an exact `Fraction`
round-to-nearest-even over 112 boundary values (including `±0.0`, `±MIN_SUB`, `±MAX_SUB`, `±(0.5 ± 1ulp)`,
`±1.0`, odd/even integers, the `exp = 1042, 1043, 1044` word-boundary ties and carries into `hi`,
`1.9999... -> 2.0`, `2^52 - 1 -> 2^52`, `±2^52`, `DBL_MAX`, `±Inf`, `sNaN`, `qNaN`) times four ops times
abs/neg, and 18 self-mutations of the model each differ from the canonical table.

- `model` runs on Linux CI (`tests/checks/python-linux/native_round_f64.txt`).
- `ir` runs the boundary values plus a seeded sweep of 100 random doubles through the IR interpreter of
  `native_f16_alu_check.py` (lane 0) in two e32 dumps of at most 1024 stores each, the e64 forms (SGPR
  pairs, inline `128`/`240..247`, abs/neg and combined abs+neg) in a third dump, and the boundary values
  as a wave64 container with the `s4`/`0x8a` layout, checking the dump text only (pure per-lane VALU ops
  never emit `@waveExchange`, and the wave64 EXEC setup uses `@dx.op.waveActiveOp.i32`, which the
  interpreter does not implement). The `F.store` 12-bit offset wrap is why the dumps are split.
- `controls` compiles the four hardware programs (`_e32` and `_e64` across all four ops) and checks that
  `@main()` has no `double`, no `i64 ` and no `fcmp`. It checks that 26 forms are refused with exact
  error substrings and non-zero exit codes, and that the ties-away and flushing references each differ.
- `hardware` stores both words of each op for four programs (`main`, `boundary`, `special`, `e64`) in
  every lane of two groups. It compares NaN results by class, in case hardware quiets sNaNs.

## Mutation audit

Every branch, guard and constant added in `src/gfx1013_direct_compute.inl` is pinned by a test that
kills its mutation: the modifier and MODE gates by the `controls` refusals; the `half_binary` MODE-loop
addition by the conditional `s_denorm_mode` refusal (without it the op would be accepted); the destination
and source pair acceptance by the `controls` refusals and the `ir` e64 chunk; `abs`/`neg` by the `ir` modifier
cases and the `hardware` e64 program; the `1075` passthrough, `1023` sub-one bound and the `lo`-aware
nonzero test by the `ir` boundary values and the model `big`/`small`/`nz_lo` mutations; the lo-range
unit, half, evenness and carry by the `exp = 1044`/`1074` values and the model `lo_unit`/`lo_half`/
`lo_even`/`lo_carry` mutations; the word-boundary half and evenness by the `exp = 1043` ties and the
model `mid_half`/`mid_even` mutations; the hi-range unit, half, sticky `lo` and evenness by the
`exp = 1023..1042` values and the model `hi_unit`/`hi_half`/`hi_sticky`/`hi_even` mutations; the
sub-one `±1.0`/`±0.0` results and the sign by the `±0.5 ± 1ulp` and subnormal values and the model
`rndne_half`/`trunc_sub`/`floor_sign`/`ceil_sign`/`sign_lose` mutations. The `clear_vector_spills`
addition in `src/gfx1013_compute_native.cpp` joins the pair list for parity with `v_cvt_f64_*`; it is
not what lets a pair write succeed over a symbolic lane spill. `write()` checks `has_spill(r)` on the
state before `clear_vector_spills` runs, so any numeric vector write to a VGPR holding symbolic lanes
intentionally refuses, and the `controls` spill refusals pin that both `vector_write(i.dst)` and
`vector_write(i.dst + 1)` execute `write()`: a lane spilled into `v10` refuses with `write to a VGPR
holding symbolic lanes: v10`, and one spilled into `v11` refuses with `...: v11`, for each of the four
ops. (The C++ executions run in the WIN-VERIFY round, since this host cannot compile the translation
unit.)

## Measurement

Linux model passed (112 values x 4 ops x abs/neg, 18 self-mutations killed). Windows `ir`,
`controls` and `hardware` verification is pending.
