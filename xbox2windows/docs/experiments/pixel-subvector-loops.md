# Subvector loop markers in the pixel AOT translator

Issue #1786 left `s_subvector_loop_begin` and `s_subvector_loop_end` refused because the sources
reachable at the time described only an SGPR operand and a branch target. The RDNA 2 ISA defines
both completely, and LLVM 15 has an incomplete model: it knows the branch and the `EXEC` def-use but
does not name the SGPR write. The pair is therefore not a no-op, but it is reducible for a restricted
body that this note makes explicit.

## Sources

- AMD, *RDNA 2 Instruction Set Architecture*, 30 November 2020, SHA-256
  `22aec03f2706dba2e148ffde1f3a25d5cdd42c71a96f95240aeb48d995d44795`, sections 2.1 (wave32 ignores
  the upper half of `EXEC`), 4.2 and 4.2.1 (subvector execution and its loop shape), and 12.2, SOPK
  opcodes 27 and 28 (PDF pages 118, 35-37 and 16).
- LLVM 15.0.7 `llvm/lib/Target/AMDGPU/SOPInstructions.td`: `SOPK_32_BR` at lines 790-800 has
  `Defs = [EXEC]`, `Uses = [EXEC]`, `isBranch = 1` and `isTerminator = 1`; `S_SUBVECTOR_LOOP_BEGIN`
  and `_END` at lines 965-966 have no selection pattern, and the gfx10 encodings at lines 1872-1873
  are `SOPK_Real32_gfx10<0x1b>` and `<0x1c>`. The SGPR is an input in the TableGen record, so LLVM
  does not describe the ISA's `D0` write; the ISA pseudocode is the authority here.
- LLVM 15.0.7 `SOPInstructions.td` also gives the format: bits 31:28 `1011`, opcode bits 27:23,
  SDST bits 22:16, SIMM16 bits 15:0. For gfx10 the resulting high bytes are `0xbd` (begin) and
  `0xbe` (end).

## Semantics

The pair is a wave64 loop over two disjoint halves of `EXEC`:

- `begin`: if `EXEC[63:0] == 0`, jump to the instruction after `end`. Otherwise, if `EXEC_LO == 0`,
  write `D0 = 0` and run the high pass only. Otherwise write `D0 = EXEC_HI`, clear `EXEC_HI`, and run
  the low pass first.
- `end`: if `EXEC_HI != 0`, restore `EXEC_LO = D0`. Otherwise, if `S0 == 0`, the loop is done.
  Otherwise write `EXEC_HI = D0`, `D0 = EXEC_LO`, clear `EXEC_LO`, and jump back to the instruction
  after `begin` for the second pass.

The loop runs zero, one or two passes and restores `EXEC` at the end. The ISA requires the body not
to let the working half of `EXEC` reach zero. `begin`'s SIMM16 points to the instruction after
`end`; `end`'s points to the instruction after `begin`; both are signed 16-bit dword displacements.
The named SGPR is shared scratch, not loop state. Nesting is not modelled in this slice, and a pair
whose scratch SGPR is live outside it is refused.

In wave32 the upper half of `EXEC` is ignored. With a nonempty entry mask, `begin` therefore writes
`D0 = 0`, the body runs once under the entry mask, and `end` does nothing. That is the exact single
pass result. In wave64 the two passes touch disjoint lanes; for a body made of per-lane vector ALU
with no `EXEC`, `VCC`, SCC, memory or cross-lane effects, one pass under the entry mask has the same
register effects as the two half-mask passes. The translator emits no state for either marker and
runs the body once. This is a proof for the restricted body, not a claim that every possible
subvector body is equivalent.

## Translator contract

`plan_subvector_loops()` in `tools/pixel_aot.py` accepts the pair only when all of the following hold:

- the caller declares `wave_size` 32 or 64 and supplies `(offset, text)` instruction pairs;
- both markers name the same `s0`-`s105` SGPR, which is not an entry register and is named nowhere
  else in the program;
- `begin` targets the instruction after its `end`, `end` targets the instruction after its `begin`,
  and both displacements fit signed 16 bits;
- the body is nonempty and contains only per-lane `v_` operations, plus `s_nop`, `s_version`, waits,
  prefetch, priority, sleep, clause and delay hints. `v_cmp`/`v_cmpx`, carry/borrow writers, DPP,
  cross-lane reads and writes, division helpers that touch `VCC`, and any memory or export form are
  refused;
- no branch or call crosses either boundary, no pair is nested, the pair is at top level with the
  entry mask, and it precedes the color export and `s_endpgm`.

The markers are a control placement, so a program with an unpaired or mis-targeted marker is refused
with the exact reason; a marker in a masked region, after the export, or with a non-entry mask is
refused by the main lowering loop.

## Fixtures and results

The controls in `tests/pixel_aot_check.py subvector-controls` cover a valid pair at both wave sizes,
the same body without markers, a dropped/doubled body, empty and unbalanced pairs, nesting, a shared
scratch vs a different SGPR, bad displacements and operands, a live scratch, scalar/memory/branch/
cross-lane bodies, a crossed branch, a call, a pair after the export and a pair inside a masked
region. The binary check assembles the same program with LLVM for gfx1013 and gfx1030 and pins the
two gfx10 SOPK words; the draw check renders the pair and the inline body through `offscreen_check`
on WARP and hardware, with skipped and doubled bodies as wrong references.

`pixel_aot_subvector_loops_controls`, `pixel_aot_subvector_loops_warp` and
`pixel_aot_subvector_loops_hardware` passed on Windows 11 build 26300. The hardware adapter was an AMD
Radeon RX 9060 XT (driver 32.0.32029.2010), which is RDNA 4: this run validates the desktop DXIL
result, not RDNA 2 guest execution. WARP was the Microsoft Basic Render Driver of the same Windows
build. `tests/form_coverage_check.py` counts the two forms in both `gfx1013` and `gfx1030` (rdna2)
references. On the controls-only record the covered form count moved from 1145 to 1147 in gfx1013
and from 1136 to 1138 in gfx1030; the two additions in each table are exactly these markers.
`tests/rdna2_tools_check.py` passed 161 tests with 19 capability skips, reported separately.

## Limits

The measurement is a source-built fixture and desktop DXIL execution. It does not run on console
silicon. The two-pass wave64 body is reduced only under the per-lane/no-side-effect contract above;
a body with scalar counters, memory ordering, wave-wide ops or cross-lane communication remains
refused. No claim is made about a body that lets the working half of `EXEC` become zero, which the
ISA forbids.
