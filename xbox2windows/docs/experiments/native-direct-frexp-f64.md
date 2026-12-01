# v_frexp_exp_i32_f64 and v_frexp_mant_f64 in the direct C++ compute path (#3518 follow-up)

The direct compute frontend refused the two binary64 frexp instructions with
`direct DXIL lowering for v_frexp_exp_i32_f64` (and the mantissa name). It now lowers them with
32-bit integer operations only, following the `v_frexp_*_f32` shape and the `v_ldexp_f64` subnormal
normalizer. The module needs neither double-precision nor 64-bit integer shader operations, so this
lowering does not depend on the binary64 approach chosen in #3518.

- `v_frexp_exp_i32_f64` (VOP1 `0x3c`, VOP3 `0x1bc`) writes one 32-bit VGPR (`v255` allowed) with the
  signed exponent `e` where `x = m * 2^e` and `|m|` is in `[0.5, 1)`. `v_frexp_mant_f64` (VOP1 `0x3d`,
  VOP3 `0x1bd`) writes a 64-bit VGPR pair (`v255` refused) with the normalized significand `m` in
  `(-1, -0.5] U [0.5, 1)`, keeping the input sign after `abs`/`neg`.
- Normal inputs give `exp - 1022` and a mantissa with biased exponent `1022` (`0x3FE00000`). A
  subnormal is normalized by the same 6-step shift search as `v_ldexp_f64` (`{32, 16, 8, 4, 2, 1}`,
  every shift amount a constant in `[0, 31]`), giving `1 - steps - 1022` and the normalized field.
  The `k == 32` step tests `mh == 0 && ml < 2097152`: `2097151` takes the 32-shift and `2097152`
  does not, which the boundary values pin.
- Zero, Inf and NaN keep the exponent `0` and pass the mantissa unchanged after `abs`/`neg`, so NaN
  payloads survive (the mantissa is compared bit-for-bit in IR and by class on hardware).
- Abs then neg act on bit 63 before the split. Sources are VGPR pairs, aligned even SGPR pairs,
  integer `0` (`128` -> `+0.0`) and the inline binary64 constants `240..247` (`lo = 0`).
- The op is accepted only under the default MODE for the fields that gfx10 shares between binary16
  and binary64 (denormals kept). The binary16 MODE tracking now also covers both ops. Clamp, omod,
  op_sel, modifiers on S1/S2, a src1/src2 field, SDWA, a literal or constant S0 outside
  `128`/`240..247`, an odd SGPR pair, a VCC/EXEC pair, `v255` as source, `v255` as the mantissa
  destination, and a destination outside the VGPRs are refused. An SDWA-encoded form refuses in the
  decoder, which has no SDWA profile for these ops. An SGPR destination is not encodable for
  VOP1/VOP3 (the decoder always maps VDST to `256 + vdst`), so the destination guard's SGPR half is
  defense in depth; the encodable half is pinned by the `v255` mantissa refusal and the `v255`
  exponent acceptance in `ir`.
- Writing `v[d:d+1]` invalidates lane spills on both `d` and `d+1` (`clear_vector_spills`, mantissa
  op only). The exponent op writes only `v[d]`, so it succeeds over a symbolic lane spill in
  `v[d+1]`; the mantissa op refuses over a spill in either half.

## Fixture

`tests/native_frexp_f64_check.py model|ir|controls|hardware`
(`ctest --preset dev --no-tests=error -R '^native_frexp_f64_' -V`). The VOP1 words were assembled with
LLVM 15.0.7 (`clang -cc1as -triple amdgcn -target-cpu gfx1013 -filetype asm -show-encoding`); the VOP3
opcode is `0x180` plus the VOP1 opcode. The references do not transcribe the lowering: the model
cross-checks the bit-level `frexp_f64` against `math.frexp` over the boundary values (including
`±0.0`, `±MIN_SUB` (`exp -1073`), lo-only subnormals `2^-1073..2^-1043`, the cross-word boundary
`0x00000000_00200000` (`2097151` vs `2097152`), `±MAX_SUB`, `±MIN_NORM`, `±0.5`, `±(1 - 1ulp)`,
`±1.0`, `±1.5`, `±2.0`, `±DBL_MAX`, `±Inf`, `sNaN`, `qNaN`) times two ops times abs/neg/abs+neg, and
11 self-mutations of the model each differ from the canonical table.

- `model` runs on Linux CI (`tests/checks/python-linux/native_frexp_f64.txt`).
- `ir` runs the boundary values plus a seeded sweep of 100 random doubles through the IR interpreter
  of `native_f16_alu_check.py` (lane 0) in one e32 dump of at most 1024 stores, the e64 forms (SGPR
  pairs, inline `128`/`240..247`, abs/neg and combined abs+neg, and a `v255` exponent destination) in
  a second dump, and the boundary values as a wave64 container with the `s4`/`0x8a` layout, checking
  the dump text only (pure per-lane VALU ops never emit `@waveExchange`, and the wave64 EXEC setup
  uses `@dx.op.waveActiveOp.i32`, which the interpreter does not implement). The `F.store` 12-bit
  offset wrap is why the dumps are split. It also checks that the exponent op succeeds over a
  symbolic lane spill in `v11`. The IR needles are the exact immediates (`1071644672` for
  `0x3FE00000`, `-1022`, `-1074`, `2097152`, `2147483648`); `dxc -dumpbin` prints the high-bit
  constants in signed decimal (`-2147483648`).
- `controls` compiles the four hardware programs (`_e32` and `_e64` across both ops) and checks that
  `@main()` has no `double`, no `i64 ` and no `fcmp`. It checks that 23 forms are refused with exact
  error substrings and non-zero exit codes, that the exponent op over a spill in `v11` compiles, and
  that the flushing reference differs.
- `hardware` stores the exponent word and both mantissa words of each op for four programs (`main`,
  `boundary`, `special`, `e64`) in every lane of two groups, 12 words per lane inside the 32-word
  lane stride. It compares mantissa NaN pairs by class, in case hardware quiets sNaNs, and exponent
  words exactly.

## Mutation audit

Every branch, guard and constant added in `src/gfx1013_direct_compute.inl` is pinned by a test that
kills its mutation: the modifier and MODE gates by the `controls` refusals; the `half_binary` MODE-loop
addition by the conditional `s_denorm_mode` refusal (without it the op would be accepted); the
destination and source pair acceptance by the `controls` refusals and the `ir` e64 chunk (including the
`v255` exponent acceptance and the `v255` mantissa refusal); `abs`/`neg` by the `ir` modifier cases
and the `hardware` e64 program; the `1022` normal bias and the `1022`/`1074` subnormal base by the
`ir` boundary values and the model `bias1023`/`sub1` mutations; the `k == 32` threshold by the
`2097151`/`2097152` values and the model `k32` mutation; the `k == 1` step by the `3 * 2^-1074`
value (51 steps) and the model `k1` mutation; the low-word normalizer path by the lo-only subnormals
and the model `lo_drop` mutation; the 20-bit field mask by the subnormal mantissas and the model
`mask` mutation; the `1022` mantissa bias by every mantissa value and the model `mant1023` mutation;
the sign by the negative values and the model `sign` mutation; the keep rule by the zero/Inf/NaN
values and the model `no_keep`/`nan_canon` mutations; the abs-before-neg order by the abs+neg cases
and the model `absneg` mutation. The `clear_vector_spills` addition in
`src/gfx1013_compute_native.cpp` joins the pair list for the mantissa op only; it is not what lets a
pair write succeed over a symbolic lane spill. `write()` checks `has_spill(r)` on the state before
`clear_vector_spills` runs, so any numeric vector write to a VGPR holding symbolic lanes
intentionally refuses, and the `controls` spill refusals pin that both `vector_write(i.dst)` and
`vector_write(i.dst + 1)` execute `write()` for the mantissa op, while the `ir` spill dump and the
`controls` positive control pin that the exponent op writes only `v[d]`. (The C++ executions run in
the WIN-VERIFY round, since this host cannot compile the translation unit.)

## Measurement

Linux model passed (see the PR body for the counts). Windows `ir`, `controls` and `hardware`
verification is pending.
