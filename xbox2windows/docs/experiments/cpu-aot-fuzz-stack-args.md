# Stack-argument differential fuzz area

`--area stack_args` in [fuzz_cpu.py](../../tools/fuzz_cpu.py) (seed `0x57A6`, 24 callers)
exercises [cpu_switch_aot.py](../../tools/cpu_switch_aot.py) internal callees that take
fifth-to-eighth stack arguments at `[rsp+20h]`..`[rsp+38h]`, against a Python
reference and the `/O2` build. It mirrors the hand-written
[stack_args.asm](../../tests/cpu/stack_args.asm) fixture with generated variety: five
caller recipes, six leaf callees plus forwarding and recursive callees, and a
stack-slot-swapping mutant.

## Generator

Eight shared unexported callees, each with a fixed demand (the low bytes of each
stack slot some read reaches, which the caller must write before the call):

| Callee | Demand | Reads |
| --- | --- | --- |
| `sum64` | `(8, 8)` | `e`, `f` as qwords |
| `mix32` | `(8, 4)` | `e` qword, `f` dword |
| `narrow` | `(4, 0, 1, 2)` | `e` dword, `g` byte, `h` word; slot 6 never read |
| `eight` | `(8, 8, 8, 8)` | all four slots as qwords |
| `branch` | `(8, 8)` | `e` or `f` by unsigned comparison |
| `scratch` | `(8,)` | `e`, added in place |
| `fwd` | `(4, 8, 1)` | forwards through its own frame to `mix32` |
| `rec` | `(8,)` | recursive, step tripled per level |

Callers take `(x, y, out)` and write the stack arguments in 8/16/32/64-bit widths
before each call. Recipes cycle `single`, `pair`, `cond`, `fwd`, `rec`: `pair`
calls two callees with distinct inputs and xors the results, the second call may
use the first result (`prev`); `cond` defines the stack arguments on both arms of
a `test esi, 1` branch with the same widths; `fwd` and `rec` call the forwarding
and recursive callees. Every pool callee is directly used by at least two callers.

Caller frames push `rbx`/`rsi`/`rdi` and subtract `40h` (88 bytes, so RSP stays
8 mod 16 at a call). Pair callers additionally push `r12` and subtract `48h`
(104 bytes): the pair spill at `[rsp+40h]` is the saved-RDI slot in the plain
frame, so the pair frame keeps that slot free, above the stack arguments and
below the saved registers, outside the home space and stack arguments a call
zeroes. That collision was caught by the scratch translation below, not by the
emulation: the frame proof refuses the plain-frame pair caller as
`nonvolatile register rdi is not restored on every path to the RET`.

Two negative controls are assembled and exported but never translated with the
others: `fuzz_stack_refused_tail_jump_stack_args` (a tail jump to `sum64`,
refused as `tail jump to a function with stack arguments`) and
`fuzz_stack_refused_uninit_stack_arg` (a call whose sixth stack argument is never
written, refused as `stack argument 6 of the call`).

The `swap_stack_args` mutant swaps the fifth and sixth arguments at every call
site with at least two stack arguments, leaving definitions untouched.

## Checks

`tests/fuzz_cpu_stack_args_check.py` (10 tests) replays each plan as a Python
reference, pins every callee's reads against its demand, pins the controls by
their exact refusal substrings, and replays `fuzz_cpu.py check` against mocked
DLLs for the happy path and for five failure modes (bad lifted result, undetected
mutant, wrong refusal reason, wrong refusal slot, accepted control). Its
`verify_compiled_dlls` path (Windows) translates the built DLLs, checks the
`arg5`/`arg8` call-site spellings and the demands, and compares the native DLL
against the reference over all 313 inputs x 24 callers with a full 288-byte
buffer comparison.

```bash
/tmp/pe-env/bin/python -B tests/fuzz_cpu_stack_args_check.py
```

## Verification

Linux, Python 3.12.3 in `/tmp/pe-env` (`iced-x86` 1.21.0, `pefile` 2024.8.26):

- `tests/fuzz_cpu_stack_args_check.py`: 10 tests, OK (3.3 s).
- All 11 pre-existing `AREAS` seed streams (seed `0xA902`, count 4) are
  byte-identical to the baseline taken before this change.
- `tests/form_coverage_check.py`, `tests/docs_links_check.py` (193 files,
  749 links), `tests/bidi_controls_check.py` (2762 files): all pass.
- Scratch translation and emulation (keystone 0.9.2, unicorn 2.1.4, in
  `/tmp`, not committed): the 34 generated functions assemble to a 2868-byte
  blob that tiles exactly by per-function length; a minimal PE64 DLL built from
  it exports the 24 callers; `cpu_switch_aot` translates all 24 with no
  refusals, all six demand tuples present, both controls refuse with their
  exact substrings, and the planted mutant changes the translation. Unicorn
  runs every caller over all 313 inputs (7512 runs) and matches the Python
  reference's return value and full 288-byte output buffer every time.
- Mutation audit, 8/8 killed on `/tmp` copies only: a dword write of sum64's
  slot 6, a cond arm omitting the slot-7 write, a recursive call omitting the
  slot-5 write (each refused by the translator with the matching `stack
  argument N ... is undefined`); an altered control refusal substring (mocked
  check reports `refused for another reason`); `prove_frame` run without the
  per-call stack widths (the uninit control is accepted); the plant made a
  silent no-op (no `SystemExit`); the plant swapping args 5/6 instead of 4/5
  (exact-string mismatch); the check file's sum64 model coefficient 5 changed
  to 6 (Unicorn return mismatch).

Windows execution with ML64 and `cl` (the `cpu_fuzz_stack_args`,
`cpu_fuzz_stack_args_lifted` and `cpu_fuzz_stack_args_o2` targets in
[cpu_fuzz_stack_args.cmake](../../tests/cmake/cpu_fuzz_stack_args.cmake), test
`cpu_aot_fuzz_stack_args`) awaits Windows verification.

## Commands

```bash
/tmp/pe-env/bin/python -B tools/fuzz_cpu.py emit 0x57A6 24 out.asm out.def --area stack_args
/tmp/pe-env/bin/python -B tests/fuzz_cpu_stack_args_check.py
```
