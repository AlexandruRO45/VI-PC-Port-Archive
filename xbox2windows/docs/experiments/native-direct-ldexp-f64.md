# v_ldexp_f64 in the direct C++ compute path (#3518 follow-up)

The direct compute frontend refused `v_ldexp_f64` with `direct DXIL lowering for v_ldexp_f64`. It now lowers it with
`tools/pixel_aot.py`'s `ldexp32` rules carried over to binary64, using 32-bit integer operations only. The module needs
neither double-precision nor 64-bit integer shader operations, so this lowering does not depend on the binary64
approach chosen in #3518.

- The result is S0 scaled exactly by 2^S1. Zero, Inf and NaN pass unchanged, NaN payload included.
- A subnormal S0 is normalized by six conditional left shifts of the two-word mantissa (32, 16, 8, 4, 2, 1).
- S1 is a signed integer clamped to [-4096, 4096]. Every larger magnitude overflows or underflows exactly as 4096
  does, so the clamp changes no result. It only keeps the exponent sum from wrapping.
- A result above the range is a signed Inf. A result below the normal range shifts the 53-bit significand right by
  `1 - e` (1 to 53) and rounds to nearest even from the round bit and the sticky bits, with the carry into the high
  word. Results at or below half of the smallest subnormal give a signed zero.
- Abs and neg on S0 act on bit 63.

The op is accepted only under the default MODE for the fields that gfx10 shares between binary16 and binary64
(denormals kept). The binary16 MODE tracking now also covers it. Clamp, omod, op_sel, modifiers on S1, a src2 field,
a literal or constant S0, an S0 that is an odd SGPR, and a destination outside the VGPRs are refused (like the
binary64 conversions, a VGPR pair is not required to start at an even register).

## Fixture

`tests/native_ldexp_f64_check.py ir|controls|hardware` (`ctest --preset dev --no-tests=error -R '^native_ldexp_f64_'
-V`). The VOP3 words were assembled with LLVM 15.0.7 (`clang -cc1as -triple amdgcn -target-cpu gfx1013 -filetype asm
-show-encoding`). The references do not transcribe the lowering. Each is the exact value `S0 * 2^S1` rounded once to
binary64 by Python's correctly rounded integer division, which keeps subnormals and overflows to Inf.

- `ir` runs 243 cases through the IR interpreter of `native_f16_alu_check.py` (lane 0) and compares every stored word.
  The cases are the eight readback cases, three carry cases (one rounds a subnormal up to the smallest normal) and a seeded sweep of 232 subnormal, tiny and huge values
  with S1 near both exponent edges. Removing the sticky bits, the carry into the high word or the subnormal
  normalization each fails this mode.
- `controls` compiles the eight readback cases and checks that the module has no double, no 64-bit integer and no
  float operation. It checks that clamp, omod, neg on S1, a literal S0 and a flushing `s_denorm_mode` are refused. It
  also checks that flushing, truncating, half-away-from-zero and wrapping-exponent references each differ.
- `hardware` stores both words of `v_ldexp_f64 S0, S1` and `v_ldexp_f64 -|S0|, S1` for the eight cases in every lane
  of two groups. It compares NaN results by class.

Measured on 30.11.2026, `main` `2ff74a6a` plus this change, Windows 10.0.26100. `ir` and `controls` passed. The readback
reported a skip (77): the only D3D12 feature level 12_0 adapter of this machine does not report shader model 6.6 with
wave32. The readback is not measured.
