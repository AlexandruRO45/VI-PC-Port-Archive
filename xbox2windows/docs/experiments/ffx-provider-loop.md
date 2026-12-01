# Provider loop generation and refusal paths

[`tools/ffx_provider_loop.py`](../../tools/ffx_provider_loop.py)
exposes `generate_loop(pe)`, which lowers the default-provider create
path of the pinned upscaler image to C++ through
[`tools/ffx_version_query.py`](../../tools/ffx_version_query.py)
(`region`/`leaf`/`lower`/`export_body`). It has no command line of
its own; its only caller with a CLI is
[`tools/ffx_device_init.py`](../../tools/ffx_device_init.py), whose
`main()` runs the SHA check (`checked_image`) and then
`generate_loop(pe)` inside `generate()`.

[`tests/ffx_provider_loop_check.py`](../../tests/ffx_provider_loop_check.py)
covers it with a synthetic AMD64 PE32+ image built in memory: no
external binary or DLL is needed, and every temporary directory is
removed in a `finally` block. The source itself is unchanged by this
change; only tests are added.

## Synthetic image

The builder in the check constructs a minimal PE32+ image
(`IMAGE_BASE` `0x180000000`) with two sections:

| Section | RVA | Size | Contents |
| --- | --- | --- | --- |
| `.text` | `0x1000` | `0xD000` | NOP-filled code regions with the exact instructions `generate_loop()` reads |
| `.rdata` | `0x48000` | `0x70000` | uint32 tables, UTF-16 names, export directory, `.pdata`, heap GUID |

Code regions: `mov eax, 0x12345678` at `0x1049` (helper
immediate), `ret` at `0x7900` (the `scratch_size` leaf), the
device-init slice at `0x27f8` (`call [rax+8]`, `call [rax+0x70]`,
`lea rdx, [rip+heap_iid]`), the upload region at `0x38a8` (`xor
eax,eax`, `je` to `0x39a0`, `call rax` at `0x3912`), the build body
at `0xbf95` (five `lea` rip-relative globals, `call rax` at
`0xc4ff`), the run-loop region at `0xd117` (`lea rax,
[rip+loop_callback]`, calls at `0xd207`/`0xd20e`, `jmp` to the
`0xcf52` tail), and the `ffxCreateContext` slices at `0x11f0`,
`0x1338` (call at `0x1349`) and `0x1388` (`jmp` to `0x12bc`). The
export directory names `ffxCreateContext` at `0x1000`, and the
`.pdata` records own `0x1000-0x1400` and `0x2720-0x2b00`.

Data: `0x486f0` holds `{286331153, 572662306}`, `0x48838` holds
`{858993459, 1145324612}`, `0xb79d0` holds `{1431655765,
1717986918, 2004318071, 2290649224}`, and the UTF-16 names are
`FSR4UPSCALER_Recurrent` at `0x49000` and `FSR4UPSCALER_History`
at `0x49100`.

## Positive coverage

`generate_loop()` is deterministic (two runs are identical) and
emits, in sorted RVA order, the three `uint32_t` tables and the two
`wchar_t` names above, then `scratch_size` (`rdx = tier;`,
`block_7900: return rax;`), `build` (192-byte local frame, helper
array `{0, 0, 305419896}`, the five LEA bindings, `rax =
scratch_size(rdx);` at `0xc4ff`, and the `goto block_cfe0` /
`block_d061` / `block_d07c` / `block_d094` / `block_d0f5` setup
jumps with the `r14 = r8; ... goto block_bf95;` exit),
`reserve_resource` (`block_2f1f: return;`), `schedule_upload`
(`if (zero) goto block_39a0;`, `return ctx.make_upload(desc,
load<LoopDesc>(rdx));` at `0x3912`, `return 0;` at both `0x39a0`
and `0x3915`), `run_loop` (`loop_callback` load, `ctx.create` at
`0xd207`, the `Unsupported provider callback` throw at `0xd20e`,
`goto block_cf52;`, `return static_cast<uint32_t>(rax);` at
`0xcf54`), and `create_loop_context` (`run_loop` call at `0x1349`,
`goto block_12bc;`, the `Unsupported provider fallback` throw at
`0x1359`).

Boundaries: helper immediates `0` and `0xffffffff` lower to `{0, 0,
0}` and `{0, 0, 4294967295}`; the tables accept `0xffffffff`/`0`
and all-zero values exactly; names `A1_2`, `123` and single
character `a` are accepted.

The device-init CLI positive path (patched `UPSCALER` digest,
stubbed `generate_recurrent`/`dispatch_slices`) returns 0 and
writes a `.cpp` file containing the generated loop, the heap GUID,
`rax = probe.retain(rcx);`, `rax = probe.create(rcx, rdx, r8,
r9);`, `run_device_slice` and `run_backend_slots`.

## Refusals

Every refusal pins the exact exception type and message:

| Input | Exception | Message |
| --- | --- | --- |
| name `Bad-Name`, `Bad Name`, `_`, or empty | `ValueError` | `unexpected provider resource name` |
| name `Café` | `UnicodeDecodeError` | `'ascii' codec can't decode` |
| non-PE or empty input | `pefile.PEFormatError` | `Unable to read the DOS Header, possibly a truncated file.` |
| image truncated to `0x400` bytes | `ValueError` | `truncated range at RVA 0xbf95` |
| invalid instruction in the body, helper or upload region | `ValueError` | `query interval does not end on an instruction boundary` |
| `scratch_size` leaf without a `RET` | `ValueError` | `unsupported provider predicate` |
| uint32 table or name RVA `0x999000` | `pefile.PEFormatError` | `data at RVA can't be fetched. Corrupt header?` |
| `.pdata` end `0x1200` | `ValueError` | `slice outside exported function ffxCreateContext` |
| export renamed to `ffxCreateContextX` | `ValueError` | `expected one local export for ffxCreateContext` |

The device-init CLI refuses with exit code 1 and no traceback on
a mismatched upscaler SHA (in-process and as a subprocess, error
containing `version-query profile`), a missing PE, a non-PE input
whose SHA was patched to match, and a non-`.cpp` output suffix
(`choose a distinct .cpp output`); no output file is written in
any of those cases.

## Mutation controls

[`tests/cmake/ffx_provider_loop.cmake`](../../tests/cmake/ffx_provider_loop.cmake)
registers `ffx_provider_loop` (CTest `^ffx_provider_loop`) plus
five `WILL_FAIL TRUE` controls, each running
`tests/ffx_provider_loop_check.py --mutate <id>` against a copy of
`tools/ffx_provider_loop.py` with one guard dropped:

| Mutation | Dropped guard | Control case |
| --- | --- | --- |
| `b79d0_count_2` | `count = 4 if addr == 0xb79d0 else 2` becomes `count = 2` | the `0xb79d0` table must hold four values |
| `resource_name_validation_dropped` | the resource-name `if` becomes `if False:` | `Bad-Name` must raise `unexpected provider resource name` |
| `helper_size_zeroed` | the helper array entry becomes `0` | the helper array must carry `305419896` |
| `scratch_size_call_replaced` | `rax = scratch_size(rdx);` becomes `rax = 0;` | the `0xc4ff` block must call `scratch_size` |
| `loop_callback_binding_zeroed` | the `0x2e30` binding becomes `"0"` | the `0xd117` block must load `loop_callback` |

Each mutation is also runnable alone:

```bash
/tmp/pe-env/bin/python -B tests/ffx_provider_loop_check.py --mutate b79d0_count_2
```

## Linux audit

[`tests/ffx_provider_loop_meta_check.py`](../../tests/ffx_provider_loop_meta_check.py)
(no-arg, listed in
[`tests/checks/python-linux/ffx_provider_loop.txt`](../../tests/checks/python-linux/ffx_provider_loop.txt))
runs every case individually and together, then executes the exact
1:1 set of five CMake mutations against real copies of
`tools/ffx_provider_loop.py`, verifying 5/5 killed. Run the Linux
checks with:

```bash
/tmp/pe-env/bin/python -B tests/ffx_provider_loop_check.py
/tmp/pe-env/bin/python -B tests/ffx_provider_loop_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Observed on Linux at this head: `ffx_provider_loop: 135 cases
PASS`, and the meta check reports `ffx_provider_loop: 135 cases,
5/5 mutations killed PASS`; the form, docs-links and bidi checks
pass.

Windows execution (MSVC) awaits Windows verification:

```powershell
ctest --preset dev --no-tests=error -R '^ffx_provider_loop' -V
```
