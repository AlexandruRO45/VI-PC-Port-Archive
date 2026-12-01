# Unit and mutation tests for ffx_recurrent generation

[`tools/ffx_recurrent.py`](../../tools/ffx_recurrent.py) lowers the
default-provider first recurrent resource to C++: it checks the
`FSR4UPSCALER_Recurrent` UTF-16LE name at `0x4d928` and the UUID
`696442be-a72e-4059-bc79-5b5c98040fad` at `0x48310`, resolves the
format/state enum-switch edges from the image's own jump tables
(`format_code = 10`, `state_code = 2`), checks the two RGBA8 view
format conversions, and emits `recurrent_format()`,
`recurrent_srv_format()`, `first_descriptor()` and `run_recurrent()`
through `tools/ffx_version_query.py` (`region`/`lower`). The module
has no command line of its own; its only caller with a CLI is
`tools/ffx_device_init.py`, whose CLI paths are covered by
`tests/ffx_device_init_check.py`. The source itself is unchanged by
this change; only tests are added.

[`tests/ffx_recurrent_py_check.py`](../../tests/ffx_recurrent_py_check.py)
builds a minimal synthetic AMD64 PE32+ image in memory (zero
external binaries or DLLs): a NOP-filled `.text` section holding the
code ranges `generate_recurrent()` lowers, with a `CALL rax` at every
bound call site, a RET at the end of each format leaf, and a jump at
the end of the state block, plus a `.rdata` section holding the
recurrent name, UUID and jump tables. Two fixture facts are worth
recording for the next reader: the format leaf (`fmt`, `fmt + 6`)
and the SRV leaf (`0x1f87`, `0x1f8a`) must end in RET, because
`lower()` refuses an unbound fallthrough there; and the state block
(`state`, `state + 7`) is the one path range whose end is not an
exits key, so it must end in a jump to the next range at `0x329d`.

## Cases

- `positive_structure`: deterministic output, exact includes,
  `no_callback`, exact `resource_iid` bytes, both format leaves with
  their RETs, `first_descriptor()`/`run_recurrent()` scaffolding and
  frame sizes, and the output ending at `block_38a0: return;`.
- `positive_tables`: `format_code = 10` guards the format call,
  `state_code = 2` guards the state edge to `0x4100`, the state block
  jumps to `0x329d`, relocated leaves (`fmt = 0x4200`,
  `state = 0x4300`) move the emitted labels, and selector index 1
  still resolves state `0x4100` while the unselected slot (`0x4400`)
  is never emitted.
- `positive_calls`: all 16 bound call sites lower to their exact
  bindings (working-set stub, format guard, `binding.create`,
  creation check, `SetName`, descriptor store, SRV/UAV creation,
  heap-start handles, increment sizes).
- `positive_edges`: all 3 builder exits and all 20 backend exits
  (15 unsupported throws plus the five guarded edges), and the
  fallthrough gotos between ranges.
- `identity_refusals`: a wrong, long, or empty name, a zero UUID, a
  byte-swapped UUID, and two swapped UUID bytes each raise the exact
  `ValueError("unexpected recurrent resource identity")`.
- `truncated_pe_refusals`: empty and non-PE inputs raise
  `PEFormatError` naming the DOS header, headers cut at `0x100`
  raise `PEFormatError` naming the corrupt header, and images cut
  before or inside `.text` raise the identity `ValueError`.
- `range_refusals`: format/state tables pointing at RVA 0 or outside
  the image raise `ValueError("invalid file-backed range at RVA
  ...")`; a builder range ending mid-instruction raises
  `ValueError("query interval does not end on an instruction
  boundary")`; RET-less leaves and a jump-less state block raise
  `ValueError("unbound fallthrough at ...")`.
- `view_refusals`: a wrong or zero view table target raises
  `ValueError("unexpected RGBA8 view format conversion")`.
- `unbound_refusals`: a CALL with no binding raises `KeyError`, and
  a JMP outside the body raises `ValueError("unbound branch at
  0x2e5d")`.

## Mutations

Each `--mutate <name>` control runs the positive cases against a
single-fault copy of `tools/ffx_recurrent.py` in a temp dir (removed
in `finally`); the control must exit non-zero (killed) for CTest
`WILL_FAIL TRUE`.

- `identity_name`: the expected name becomes
  `FSR4UPSCALER_Recurrenx`.
- `identity_uuid`: the expected UUID ends in `...fae`.
- `format_code`: `format_code, state_code = 10, 2` becomes `11, 2`,
  so the format table reads the zero neighbouring slot.
- `state_code`: `format_code, state_code = 10, 2` becomes `10, 3`,
  so the state table reads the zero neighbouring slot.
- `view_format`: the first view check expects `0x34ce` instead of
  `0x34cf`.

## Verification

```text
/tmp/pe-env/bin/python -B tests/ffx_recurrent_py_check.py
ffx_recurrent_py: 130 cases, 5/5 mutations killed PASS

/tmp/pe-env/bin/python -B tests/ffx_recurrent_py_meta_check.py
PASS: ffx_recurrent_py: 9 cases, 5/5 mutations killed (subprocess --mutate)

/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^ffx_recurrent_py' -V
```
