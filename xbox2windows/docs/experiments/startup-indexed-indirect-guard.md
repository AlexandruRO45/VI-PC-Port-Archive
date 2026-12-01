# D3D12 guard and mutation tests for indexed_indirect_guard.h

`x2w_startup::indexed_indirect_guard` in
[`src/startup_stubs/indexed_indirect_guard.h`](../../src/startup_stubs/indexed_indirect_guard.h)
validates the desktop GPU buffers behind an indexed indirect draw before
`ExecuteIndirect`: the `Bounds` cbuffer (`arg_offset`, `arg_size`,
`index_offset`, `index_size`, `index_backing_size`, `index_element_size`,
`vertices`), the `guest_args` buffer holding one
`D3D12_DRAW_INDEXED_ARGUMENTS` plus the start instance, and the
`guest_indices` buffer. It was untested directly in `tests/`. This
change also fixes the header itself (see below); it is not tests-only.

## Windows findings

Two real Windows bugs surfaced during WARP+NVIDIA verification:

- **FXC `cs_5_0` drops `Store(24, start_instance)`.** With
  `D3DCompile(..., "cs_5_0", flags=0)` (as in `d3d12_draw.inl`), the
  separate `verified.Store(4, args.w); verified.Store4(8, args);
  verified.Store(24, start_instance); verified.Store(0, 1);` sequence
  hit an FXC optimizer bug: `store_raw` emitted only offsets 0 and 8,
  never writing word 6, so `verified[6]` stayed `0xDEADBEEF` on the
  valid draws. The guard now writes
  `verified.Store3(4, uint3(args.w, args.x, args.y));` and
  `verified.Store3(16, uint3(args.z, args.w, start_instance));`
  followed by `verified.Store(0, 1);`, which emits all seven words
  (verified under `D3DDisassemble` `cs_5_0` flags=0:
  `store_raw u0.xyz, l(16)` + `store_raw u0.xyzw, l(0)`).
- **`Load4` ignores bits `[1:0]`.** In D3D12,
  `ByteAddressBuffer::Load4(arg_offset)` reads at
  `arg_offset & ~3`, so `Load4(2)` reads at 0. The C++ dispatch
  therefore uploads the draw arguments and the start instance at
  `arg_offset & ~3` (0 for `refuse_arg_align`), so the aligned-down
  load reads the valid `{3, 1, 0, 0}` and dropping the alignment clause
  makes the guard accept the draw, killing `arg_align_mut`. Uploading
  only at offset 2 instead read `{0x00030000, ...}` (count > 4096),
  so the mutant still refused and survived. The Python model mirrors
  this with `offset & ~3` in `load()` and the same aligned upload in
  its fixture.

[`tests/startup_indexed_indirect_guard_check.cpp`](../../tests/startup_indexed_indirect_guard_check.cpp)
compiles the guard with `D3DCompile(..., "guard", "cs_5_0", ...)` and
dispatches it once per case on WARP or hardware (`<warp|hardware> [<case>]`,
hardware honoring `XBOX2WINDOWS_ADAPTER` and exiting 77 when no hardware
adapter is available; WARP never skips). The guard binds `b0` (Bounds),
`t0` (`guest_args`), `t1` (`guest_indices`) and `u0` (`verified`) as root
descriptors, so no descriptor heap is needed. `verified` is cleared to the
`0xDEADBEEF` sentinel before each dispatch, and words `0..6` are read back:
`[valid, base, count, instances, start, base, start_instance]`. A valid
draw must write all seven words exactly; a refused draw writes only word 0
(`0`), and words `1..6` must stay at the sentinel, which pins that the
guard returned early instead of writing arguments. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero.

- `valid_u16_high_low`: 2-byte indices with `index_offset = 2`, so the
  first index comes from the high half of word 0 (`(at & 2) * 8 == 16`)
  and the next two from the low and high halves of word 1. The low half
  of word 0 holds `0xBEEF` (>= vertices), which only the shifted read
  avoids, so the case pins the shift as well as the acceptance.
- `valid_u32_neg_base`: 4-byte indices `2, 3, 4` with `base = -2`, so the
  adjusted indices `0, 1, 2` stay in range and the draw is accepted.
- `refuse_arg_align`: `arg_offset = 2` (with `arg_size = 24`, so no other
  argument clause fires). The draw arguments are uploaded at
  `arg_offset & ~3` (0), where the guard's aligned-down `Load4(2)`
  reads them, so dropping the alignment clause makes the guard accept
  the draw instead of failing to compile.
- `refuse_arg_oob`: `arg_size = 16`, below the 20-byte minimum.
- `refuse_elem_size`: `index_element_size = 1`, neither 2 nor 4.
- `refuse_index_align`: `index_offset = 2` with 4-byte elements.
- `refuse_count_bounds`: three dispatches from one fixture with 4098 u32
  indices, so only the count bound (not the start-index bound) refuses
  count 4098: count `2` is below the minimum of 3, count `4` is not a
  multiple of 3, count `4098` is above the maximum of 4096.
- `refuse_instance_nonone`: `args.y = 2` instead of 1.
- `refuse_start_instance`: `start_instance = 1`.
- `refuse_neg_base_underflow`: `base = -5` with first index `2`, so the
  adjusted index wraps to `0xFFFFFFFD`. `vertices` is `UINT_MAX`, so only
  the negative-base underflow clause refuses it: the trailing indices are
  0, whose wrapped adjusteds `0xFFFFFFFB` stay below `UINT_MAX` too
  (indices `2, 3, 4` would not, since the last adjusted is exactly
  `UINT_MAX` and the vertices clause would refuse it instead).
- `refuse_pos_base_overflow`: `base = 0x7FFFFFFF` with first index
  `0x80000001`, so the adjusted index wraps to `0` and the positive-base
  overflow clause refuses it.
- `refuse_vertex_oob`: indices `2, 3, 4` with `vertices = 3`, so the
  second adjusted index is out of bounds.

## Mutation controls

[`tests/cmake/startup_indexed_indirect_guard.cmake`](../../tests/cmake/startup_indexed_indirect_guard.cmake)
registers the `_warp` and `_hardware` tests (`TIMEOUT 60`,
`SKIP_RETURN_CODE 77`) and five `WILL_FAIL TRUE` controls, mirroring
`era_physical_owns_last_page_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`indexed_indirect_guard.h` with one targeted edit (the fragment fails
configure if the anchor is gone), and runs the case that edit must flip.
Every edit keeps the shader compiling, so a control fails because the
guard accepts the bad draw, not because `D3DCompile` fails.

| Control | Targeted edit | Control case |
| --- | --- | --- |
| `startup_indexed_indirect_guard_arg_align_mut` | drops `(arg_offset & 3) \|\| ` | `refuse_arg_align` |
| `startup_indexed_indirect_guard_start_inst_mut` | drops `\|\| start_instance` | `refuse_start_instance` |
| `startup_indexed_indirect_guard_neg_underflow_mut` | drops `(base < 0 && adjusted > idx) \|\| ` | `refuse_neg_base_underflow` |
| `startup_indexed_indirect_guard_u16_shift_mut` | `(idx >> ((at & 2) * 8)) & 65535` becomes `(idx & 65535)` | `valid_u16_high_low` |
| `startup_indexed_indirect_guard_vertex_oob_mut` | drops `\|\| adjusted >= vertices` | `refuse_vertex_oob` |

## Checks

[`tests/startup_indexed_indirect_guard_meta_check.py`](../../tests/startup_indexed_indirect_guard_meta_check.py)
audits the contract on Linux with no device: the C++ cases and their
loud failures, the fragment wiring (both adapters, all five controls, the
`d3d12` / `dxgi` / `d3dcompiler` links, the configure-time anchors), this
note, and the Linux list entry
([`tests/checks/python-linux/startup_indexed_indirect_guard.txt`](../../tests/checks/python-linux/startup_indexed_indirect_guard.txt)).
It also runs the case matrix against a Python `uint32` transliteration of
`guard()` and kills all 5 targeted mutations, each with its designated
control case.

Run the Linux checks with:

```text
/tmp/pe-env/bin/python -B tests/startup_indexed_indirect_guard_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Windows execution (MSVC, D3D12) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^startup_indexed_indirect_guard' -V
```
