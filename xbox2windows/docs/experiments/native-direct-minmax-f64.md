# v_min_f64 and v_max_f64 in the direct C++ compute path (#3518 follow-up)

The direct compute frontend refused `v_min_f64` and `v_max_f64` with `direct DXIL lowering for <name>`. It now lowers
them with 32-bit integer operations only, so the module needs neither double-precision nor 64-bit integer shader
operations. This does not depend on the binary64 approach chosen in #3518.

For a NaN and a number and for signed zeros, the rules are the ones the f32 forms are checked against in
`tests/shader_signed_zero_minmax_check.py` (`reference_word`):

- a NaN operand is ignored in favour of the number;
- -0 orders below +0;
- two NaNs give a NaN. The f32 reference has no such case, so returning the first operand with the quiet bit set is
  this lowering's assumption, not a measured rule.

Each operand is mapped to an unsigned two-word key: a negative value has all its bits inverted, and a positive one gets
its sign bit set. The keys compare in numeric order with -0 below +0. Abs and neg act on bit 63. The ops are accepted
only under the default MODE for the fields that gfx10 shares between binary16 and binary64 (denormals kept). Clamp,
omod, op_sel, constants, literals and an odd SGPR source are refused.

Not established here: whether gfx1013 returns a signalling NaN operand quieted, or the number, when the other operand
is a number. The f32 reference ignores any NaN, and this lowering does the same.

## Fixture

`tests/native_minmax_f64_check.py ir|controls|hardware` (`ctest --preset dev --no-tests=error -R
'^native_minmax_f64_' -V`). The VOP3 words were assembled with LLVM 15.0.7. The references sort the numeric operands
by value and then by sign of zero, as the f32 check does.

- `ir` runs 161 cases through the IR interpreter of `native_f16_alu_check.py` (lane 0) and compares every word, NaN
  included. The cases are the five readback cases, six edge cases and a seeded sweep of 150. Comparing only the high
  words, letting a NaN win, or comparing the keys as signed values each fails this mode.
- `controls` checks that the module has no double, no 64-bit integer and no float comparison. It checks that clamp,
  omod, a literal source and a flushing `s_denorm_mode` are refused. It also checks that zero-equal, NaN-preferring
  and high-word-only references each differ.
- `hardware` stores `v_min_f64`, `v_max_f64` and `v_min_f64 -S0, |S1|` for the five cases in every lane of two groups.
  One case has two NaN operands, and its NaN results are compared by class.

Measured on 30.11.2026, `main` `2ff74a6a` plus this change, Windows 10.0.26100. `ir` and `controls` passed. The readback
reported a skip (77): the only D3D12 feature level 12_0 adapter of this machine does not report shader model 6.6 with
wave32. The readback is not measured.
