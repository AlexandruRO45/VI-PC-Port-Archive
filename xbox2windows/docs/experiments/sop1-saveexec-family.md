# Boolean SOP1 saveexec regions in `pixel_aot`

`tools/pixel_aot.py` now opens its structured EXEC region from the nine
remaining boolean SOP1 saveexec spellings, in both wave64 and wave32 widths:

- `s_andn1_saveexec_b{32,64}`
- `s_andn2_saveexec_b{32,64}`
- `s_nand_saveexec_b{32,64}`
- `s_nor_saveexec_b{32,64}`
- `s_or_saveexec_b{32,64}`
- `s_orn1_saveexec_b{32,64}`
- `s_orn2_saveexec_b{32,64}`
- `s_xnor_saveexec_b{32,64}`
- `s_xor_saveexec_b{32,64}`

`s_and_saveexec_b32/b64` keeps its previous path and HLSL byte for byte.  The
wave32 spellings still require the validated `wave_size=32` profile; the wave64
spellings do not.  `s_*_wrexec_*`, `s_getpc_b64`, `s_rfe_b64` and
`s_swappc_b64` remain refused with `Unsupported instruction`.

## Semantics checked before coding

The AMD "RDNA 2" Instruction Set Architecture, section 12.3, defines every
form as `D = old EXEC; EXEC = op(S0, old EXEC); SCC = (EXEC != 0)`, with the
source and old EXEC read before the destination is written.  LLVM 15's
`SOPInstructions.td` (`SOP1_Real_gfx10`) gives the exact gfx10 opcodes and the
spellings above: 0x24-0x2b and 0x37/0x38 for b64, 0x3c-0x45 for b32.  Both
widths are independent: the b32 forms write `EXEC_LO` and the b64 forms write
both EXEC halves.  Every form writes SCC and leaves VCC alone.

A structured region opens only from the known entry mask.  In that context an
abstract invocation's old EXEC bit is one, so the new bit is the equation
reduced at `old EXEC = 1`:

| Form | ISA equation | New bit at entry EXEC |
|---|---|---|
| `s_and_saveexec` | `S0 & EXEC` | `cond` |
| `s_or_saveexec` | `S0 \| EXEC` | `1` |
| `s_xor_saveexec` | `S0 ^ EXEC` | `!cond` |
| `s_andn2_saveexec` | `S0 & ~EXEC` | `0` |
| `s_orn2_saveexec` | `S0 \| ~EXEC` | `cond` |
| `s_nand_saveexec` | `~(S0 & EXEC)` | `!cond` |
| `s_nor_saveexec` | `~(S0 \| EXEC)` | `0` |
| `s_xnor_saveexec` | `~(S0 ^ EXEC)` | `cond` |
| `s_andn1_saveexec` | `~S0 & EXEC` | `!cond` |
| `s_orn1_saveexec` | `~S0 \| EXEC` | `1` |

The complemented forms negate the old EXEC, not the source.  This is the same
reading as `tests/native_saveexec_wrexec_check.py::combine_bits` and the
existing mesh reference implementation; it is not the plain SOP2
`s_andn2_b64`/`s_orn2_b64` operand order.  In particular `s_orn2_saveexec` is
`S0 | ~EXEC`, which is `S0` at the entry mask, and `s_nor_saveexec` is
`~(S0 | EXEC)`, which is zero at the entry mask.

The `old EXEC = 0` row is different: there `s_orn2_saveexec` is all ones and
`s_nor_saveexec` is `~S0`.  A structured region only opens from the entry mask,
so that row does not describe this opener; using it would invert two operators.

## Region mechanics

The opener still requires a tracked lane comparison in `vcc`/`vcc_lo` or one
aligned SGPR pair (b64) or one SGPR (b32), an entry mask, a free save register
and no pending scalar load overlapping the save.  A save into the condition
register is refused for b32, as before.  The save pair receives `exec_saved`.

The region records a `lane` kind together with its predicate.  A variable
predicate keeps the existing `cond ? inner : outer` merge.  A constant-true
region (`or`, `orn1`) keeps the inner value without a select and makes a
register first defined inside it available afterwards; a constant-false
region (`andn2`, `nor`) restores the outer value and leaves such a register
undefined.  Scalar instructions still run under a constant exec mask; their
conditional state follows the skip path, not the lane kind.  An empty-mask
skip (`s_cbranch_execz`) on an always-active region is a never-taken branch,
so it does not restore the pre-arm pending load state.

The copy close (`s_mov_b64 exec, s[a:b]` / `s_mov_b32 exec_lo, sN`) and the OR
close (`s_or_b64 exec, exec, s[a:b]` / `s_or_b32 exec_lo, exec_lo, sN`) both
restore the entry mask for every form.  The else transition
(`s_andn2_b64 exec, s[a:b], exec` / `s_andn2_b32 exec_lo, sN, exec_lo`) selects
the complement of the new predicate.  The region still refuses memory,
samples, exports, waits it cannot resolve, nested EXEC writes and any scalar
write that would escape the tracked effects.

## Fixtures and controls

`tests/pixel_aot_check.py::check_saveexec_family_controls` proves the reduction
against the explicit bitwise equation for both source bits, checks b32/b64
HLSL equality and the four equivalence classes, both closes, the if/else
shape, the skip, SCC/VCC observables and the exact refusals.  The source-built
programs use a comparison mask over the 8x8 ramp, so the mixed, full and empty
cases are non-trivial.  A translation mutation swaps OR and XOR and must change
the emitted predicate.

`check_saveexec_family_draw` draws every new operator at both widths with
thresholds 0.5, 10 and -1, both closes on the conditional forms, an if/else on
one representative of each reduced class, and one dual-operator mutant per
operator.  `pixel_aot_saveexec_family_{warp,hardware}` are registered with a
120-second limit; the hardware test may skip with code 77.

```powershell
python -B tests/pixel_aot_check.py
python -B tests/form_coverage_check.py
python -B tests/rdna2_tools_check.py
ctest --preset dev --no-tests=error -R '^pixel_aot_saveexec_family_' -V
```

`tests/form_coverage_check.py` pins all 18 new lines in both reference lists.
Both `gfx1013.tsv` and `rdna2.tsv` contain all 18 spellings.  Re-running the
control set with and without the 18 names gives 1,163 versus 1,145 covered
forms in gfx1013 and 1,154 versus 1,136 in rdna2, a measured +18 in each.  The
30 November snapshot therefore projects to 1,498 and 1,489.  The local Debug run passed the Python
controls, `form_coverage_check.py` and `rdna2_tools_check.py` (161 tests, 19
LLVM-dependent skips), then `pixel_aot_saveexec_family_warp` in 9.93 s and
`pixel_aot_saveexec_family_hardware` in 15.90 s on Windows 10.0.26300 with an
AMD Radeon RX 9060 XT (`1002:7590`, driver 32.0.32029.2010).  The D3D12 debug
layer was not enabled for these runs.  These are adapter-specific results, not
a full-game or title measurement.

## Limits

The region still assumes the entry mask, so a source outside a tracked lane
comparison is refused rather than guessed from an arbitrary SGPR word.  The
translation covers the boolean saveexec family only; the wrexec family remains
outside this change.  A passing fixture supports the translator behavior and
the pixel equation on the tested adapter, not full-game execution.
