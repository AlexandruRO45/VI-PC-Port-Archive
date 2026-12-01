# Binary64 comparisons and class tests in direct compute

(#3518 follow-up; Refs #2935, #3518)

## What changed

`v_cmp_*_f64`, `v_cmpx_*_f64` (all 16 predicates: `f`, `lt`, `eq`, `le`, `gt`, `lg`, `ge`, `o`, `u`,
`nge`, `nlg`, `ngt`, `nle`, `neq`, `nlt`, `tru`) and `v_cmp_class_f64` / `v_cmpx_class_f64`, in both
`_e32` and `_e64` encodings, are now lowered in the direct C++ compute path
(`src/gfx1013_direct_compute.inl`). The lowering uses 32-bit integer operations only and needs
neither double-precision nor 64-bit integer shader ops, matching `v_min_f64` / `v_max_f64` /
`v_ldexp_f64` and the `cmp_f64` / `f64_comparison` reference in `tools/pixel_aot.py`.

Rules:

- Each operand is mapped to an unsigned two-word key: negative values invert both words,
  non-negative values set the sign bit, and both signed zeros share the key `(0, 0x80000000)`.
  The 16 predicates reduce to unsigned 32-bit comparisons of the keys, so `-0.0 == +0.0` and the
  low word breaks ties when the high words are equal.
- A predicate is false when either operand is NaN, except `u` (unordered) and the negated forms
  (`nge`, `nlg`, `ngt`, `nle`, `neq`, `nlt`), which return true for NaN inputs; `f` and `tru`
  return constant false and true (active lanes still set their mask bit for `tru`).
- The class test returns a 10-bit mask: sNaN `0x001`, qNaN `0x002` (quiet bit `hi & 0x00080000`),
  -Inf `0x004`, -normal `0x008`, -subnormal `0x010`, -0 `0x020`, +0 `0x040`, +subnormal `0x080`,
  +normal `0x100`, +Inf `0x200`; the result is `(class & mask) != 0`. `-0` stays distinct from `+0`,
  and `abs` / `neg` on `src[0]` flips the sign bit before the class check. Inf and NaN share the
  all-ones exponent, so the test is `magnitude >= 0x7FF00000`, not `==`: a quiet NaN whose
  high-word payload bits make the magnitude larger than `0x7FF00000` is still a NaN.
- Accepted only under the default MODE (denormals kept, round-to-nearest-even); a flushing or
  unknown MODE is refused. An unconditional mode write refuses at the write itself (with the
  binary16 message); a conditional MODE reaches the `v_cmp` and refuses with
  `unsupported binary64 rounding or denormal mode`.
- Accepted sources are VGPR pairs, aligned even SGPR pairs, integer `0` (`+0.0`) and the inline
  binary64 constants `240..247`; `248` (`1/(2*pi)`), integer inline constants `129..208`, odd SGPR
  pairs, `v255` and 32-bit literals are refused. `clamp`, `omod`, `op_sel`, `subword`, `dpp_control`
  and `neg` / `abs` on the class mask source are refused, as are the pixel stage and graphics input.
- The predicate result is written through `write_ballot`, so `v_cmp_*` writes VCC (or an SGPR) and
  `v_cmpx_*` writes EXEC, in wave32 and wave64.

Not established here: whether the hardware quietens a signalling NaN operand anywhere in the
pipeline before the comparison (the model treats sNaN and qNaN by their quiet bit only), and
whether a real GPU reports the same mask for a wave64 `v_cmpx` whose lanes are split across the
exchange (the wave64 dispatch uses uniform cases: an all-zeros and an all-ones mask).

## Fixture

`tests/native_cmp_f64_check.py model|ir|controls|hardware`, registered in
`tests/cmake/native_cmp_f64.cmake` and `tests/checks/python-linux/native_cmp_f64.txt`:

```sh
ctest --preset dev --no-tests=error -R '^native_cmp_f64_' -V
```

The VOPC words were assembled by hand from the GFX10 encoding (`v_cmp_*_f64 = 0x20 + predicate`,
`v_cmpx_*_f64 = 0x30 + predicate`, `v_cmp_class_f64 = 0xA8`, `v_cmpx_class_f64 = 0xB8`); the
prologue and store words follow `tests/native_minmax_f64_check.py`, the EXEC dance follows
`tests/native_vopc_cmp64_check.py` and the wave64 request follows
`tests/native_smem_vcc_wave64_check.py`.

- `model` (Linux): 10,842 predicate/class rows cross-checked against Python float semantics over
  boundary values, `abs` / `neg` modifiers checked against float `abs` / negation, the word
  builders round-tripped through decoders, and ten self-mutations of the reference helpers
  (no-zero-canonicalisation, inverted sign handling, NaN-includes-Inf, low-word-first comparison,
  inverted quiet-bit test, swapped zero class bits, missing key sign bit, high-word-only equality,
  wrong Inf bound, wrong subnormal bound) each differing from the canonical table.
- `ir`: 82 cases through all 16 e32 predicates, 22 cases through all 16 e64 predicates, both class
  forms, three cmpx forms, SGPR pairs, inline constants (all of `240..247` plus `128`) and
  modifiers (1,812 ballot stores at contiguous addresses, checked by the IR interpreter).
  `F.store` masks offsets to 12 bits, so the wave32 program is dumped in three chunks of at most
  1,024 stores each (the e32 sweep in two chunks of 64 and 18 cases, Parts 2+3 in their own dump),
  and the same program without the sweep (852 stores) is dumped once as a wave64 container (the
  exchange is present). The wave64 container binds the descriptor table at `s4` with 5 user SGPRs
  (`group.x` at `s5`), matching the `.c67` preamble, with 64 threads and the wave32 flag clear,
  and EXEC is set with the 64-bit form `sop1(4, 126, 193)` so all 64 lanes are active (`sop1(3,
  126, 193)` is `s_mov_b32` and only sets `EXEC_LO`); the layout is pinned by decoding the DXBC
  on Linux, so reverting it fails before Windows. The module contains no `double`, no `i64` and
  no `fcmp` in the `@main()` body (the module metadata carries the DXIL shader-flags bitmask as
  `i64 524304`, with the DoublePrecision and Int64 bits clear, so the `i64` / `fcmp` checks are
  scoped to the body). The
  class path must compare the magnitude with `>= 0x7FF00000`: `ir()` and `controls()` both assert
  the exact line `icmp uge i32 <ssa>, 2146435072` is present, so mutating that `uge` back to `eq`
  fails even before hardware. The IR interpreter cannot value-check a ballot (it models
  `waveActiveBallot` as all-ones), so values are verified by the `model` and `hardware` modes,
  not here.
- `controls`: all 34 forms compile, and 17 refusals are checked with an exact error substring and a
  non-zero exit code (clamp, omod, op_sel, neg/abs on the class mask source, abs on the nonexistent
  third source, 32-bit literal source, inline integer `129`, inline constant `239`, `1/(2*pi)` `248`,
  odd SGPR pair, VCC pair source, `v255`, flushing MODE (matched on `rounding or denormal mode`,
  since the unconditional mode write refuses with the binary16 message), conditional MODE for both
  `cmp` and `cmpx`, SDWA subword). The compiled module contains no `double`, no `i64` and no `fcmp`,
  and contains the ballot and integer key-comparison idioms, including the `icmp uge i32` NaN/Inf
  line above.
- `hardware`: 15 dispatches (four e32 predicate groups, four e64 groups with VGPR/SGPR/inline/modifier
  sources, class, three cmpx groups, one lane-varying `lt`, one wave64 dispatch, one e64 dispatch
  covering all eight inline constants `240..247`) compared word for word against the reference,
  including `v_cmpx` EXEC predication and restore, `-0 == +0`, low-word tie-breaking, subnormals,
  sNaN vs qNaN (including a sNaN with high-word payload bits and a qNaN with a zero low word), and
  both halves of the wave64 mask. The wave64 dispatch saves EXEC to `s[14:15]` and restores it to
  all ones before storing the `v_cmpx` masks (a `v_cmpx` that returns false would otherwise
  predicate its own stores off), with two cmpx cases: `lt` (all-zeros mask) and `eq` (all-ones
  mask). The wave64 request binds 5 user SGPRs, like the wave32 request, because the wave64
  prologue reads `group.x` from `s5`.

## Measurement

Measured on 30.11.2026, `main` `7f13a4cd` plus this change, on this Linux host: the `model` mode
passes (10,842 rows, ten mutations killed); full `run_checks_parallel.py --from-dir
tests/checks/python-linux` 71/71; `form_coverage_check.py`, `docs_links_check.py` (189 files /
740 links), `bidi_controls_check.py` (2,738 files) pass; `diff --check` clean; `git merge-tree
--write-tree origin/main HEAD` exits 0. The `ir`, `controls` and `hardware` modes need a Windows
build (`native_compute_ir_dump`, `compile_dxil`, `native_store_replay`) and are not measured here;
on the previous head (`930bdf16`) controls, all 15 hardware dispatches and the three wave32 ir
chunks passed on Windows, and only the wave64 container dump remained — Windows verification of
this fix is pending.
