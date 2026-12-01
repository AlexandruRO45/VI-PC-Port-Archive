# Unit and mutation tests for x2w_api_trace

`x2w_api_trace` in
[`src/startup_stubs/api_trace.h`](../../src/startup_stubs/api_trace.h)
declares, for each provider/slot pair, which arguments hold the
outputs a provider call writes, decides what a comparison of those
outputs observed, and renders that decision as text. Only declared
outputs are ever read: arguments are not probed as pointers, because
a handle or a size that happens to look like an address would be
read as if it were one. A width of 0 means the caller supplies the
capacity in `size_argument`, so the comparison is bounded by that
capacity. The source itself is unchanged by this change; only tests
are added. The existing `tests/api_trace_check.cpp` coverage is
untouched, and the new check uses the disjoint `api_trace_unit`
prefix so test names do not collide.

[`tests/api_trace_unit_check.cpp`](../../tests/api_trace_unit_check.cpp)
includes only `startup_stubs/api_trace.h` and exercises the header
directly. No GPU, no device, no loader and no title data is needed:
the check is portable C++17 and header-only against `src`. Every
case builds its buffers directly in memory (no temporary files) and
every mismatch prints `FAIL: <case>: ...` to stderr and exits
non-zero, so a `WILL_FAIL` mutation control fails loudly instead of
passing silently.
[`tests/api_trace_unit_meta_check.py`](../../tests/api_trace_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux, and compiles each of the six CMake
mutation copies the same way.

## declared

The table holds 15 contracts. `first` is the argument index of the
first output, `first_bytes` its width (0 when the caller supplies
the capacity in `size_argument`), `second` the second output's
argument index (`no_argument`, 0xff, when there is none) and
`second_bytes` its width.

| provider | slot | first | first_bytes | size_argument | second | second_bytes |
| --- | --- | --- | --- | --- | --- | --- |
| 0x01acd177 | 3 | 1 | 8 | no_argument | no_argument | 0 |
| 0x01acd177 | 8 | 1 | 8 | no_argument | no_argument | 0 |
| 0x01acd177 | 9 | 1 | 8 | no_argument | no_argument | 0 |
| 0x01acd177 | 10 | 1 | 8 | no_argument | no_argument | 0 |
| 0x01acd177 | 11 | 1 | 8 | no_argument | no_argument | 0 |
| 0x01acd177 | 12 | 1 | 8 | no_argument | no_argument | 0 |
| 0x01acd177 | 13 | 1 | 1 | no_argument | no_argument | 0 |
| 0x01acd177 | 14 | 1 | 4 | no_argument | no_argument | 0 |
| 0x01acd177 | 15 | 3 | 0 | 2 | 4 | 8 |
| 0x01acd177 | 19 | 1 | 4 | no_argument | no_argument | 0 |
| 0x01acd177 | 20 | 3 | 1 | no_argument | 4 | 4 |
| 0x01acd177 | 40 | 1 | 8 | no_argument | no_argument | 0 |
| 0xcef4fac0 | 3 | 3 | 0 | 2 | 4 | 8 |
| 0x37e56907 | 15 | 0 | 16 | no_argument | no_argument | 0 |
| 0x0dd112ac | 3 | 1 | 8 | no_argument | no_argument | 0 |

- `declared_all_15`: every contract above is looked up and checked
  field by field (exact arg indices, `first_bytes`,
  `size_argument`, `second`, `second_bytes`).
- `declared_unknown_provider`: providers `0xdeadbeef`, `0`,
  `0x01acd178` (one off), `0xffffffff` and `0x12345678` have no
  contract, for slots 3 and 15.
- `declared_unknown_slot`: provider `0x01acd177` has no contract
  for slots 0, 1, 2, 4, 33, 99 and -1, and the other providers have
  none for their undeclared slots (gamertag-interface 0 and 4,
  connectivity 0, store 0 and 4).
- `declared_cross_provider_mismatch`: a slot declared for one
  provider has no contract for another (`0xcef4fac0` slot 15,
  `0x0dd112ac` slot 20, `0x37e56907` slot 3, `0xcef4fac0` slot 40,
  `0x0dd112ac` slot 15, `0x37e56907` slot 8). A lookup keyed on the
  slot alone would answer with the first provider in table order
  that declares that slot.

## decide

- `decide_null_contract`: a null contract decides
  `Outcome::Unknown`, changes nothing, is not partial, and formats
  as `"?"`.
- `decide_all_unreadable`: all outputs `compared=false` or
  `bytes=0` decides `Outcome::Unreadable` with `partial=true` and
  no changes: one output uncompared, one output compared with zero
  bytes, two outputs uncompared, and two outputs compared with zero
  bytes.
- `decide_one_output_same`: one compared output with identical
  bytes (a non-zero pattern, so the comparison runs) decides Same,
  changes nothing, and is not partial.
- `decide_one_output_changed`: one compared output decides Changed
  with `changed[0] == 0`, for a difference in the first byte and
  for a difference in the last byte of its 8-byte width.
- `decide_two_output_same`: two compared outputs with identical
  bytes decide Same, change nothing, and are not partial.
- `decide_two_output_first_changed`: only the first output changed
  decides Changed with `changed == {0}`.
- `decide_two_output_second_changed`: only the second output
  changed (a difference in the last byte of its 4-byte width)
  decides Changed with `changed == {1}`.
- `decide_two_output_both_changed`: both outputs changed decides
  Changed with `changed == {0, 1}` in order.
- `decide_partial_same`: Same with `partial=true` when only the
  first output could be compared, and when only the second could
  be compared; both format as `"same,partial"`.
- `decide_partial_changed`: Changed with `partial=true` when only
  the second output could be compared and it changed
  (`"changed:4,partial"`), and when only the first could be
  compared and it changed (`"changed:3,partial"`).
- `decide_zero_bytes_skipped`: a `bytes[i] = 0` output is skipped
  even when its buffer bytes differ: a single output with zero
  bytes is Unreadable, a two-output decision with a zero-byte
  first output and differing first bytes is Same and partial, the
  same holds with the roles reversed, and two zero-byte outputs
  with differing bytes are Unreadable.
- `decide_diff_at_last_byte`: a difference at byte 63, the last
  byte of `max_snapshot` (64), decides Changed when the comparison
  width is 64, and the same byte is outside a 63-byte comparison,
  so that decision is Same.

## format

- `format_unknown`: an Unknown report formats as `"?"`, with and
  without a contract.
- `format_unreadable`: an Unreadable report formats as
  `"unreadable"`.
- `format_same`: a Same report formats as `"same"`.
- `format_same_partial`: a partial Same report formats as
  `"same,partial"`.
- `format_changed_arg`: a changed output formats as
  `"changed:<arg>"` for its own argument index, including argument
  index 0 for the connectivity hint (`{0x37e56907, 15}`), argument
  1 for a single-output contract, argument 3 for the first output
  of the privilege contract, and argument 4 for its second output.
  Index 0 is listed like any other and must not double as
  "nothing changed".
- `format_changed_arg_partial`: a partial changed output formats
  as `"changed:<arg>,partial"` (`"changed:4,partial"` through
  `decide()`, and `"changed:0,partial"` for argument 0).
- `format_changed_two_args`: two changed outputs format as
  `"changed:<a0>,<a1>"` (`"changed:3,4"` for the privilege
  contract and for the gamertag contract).
- `format_changed_two_args_partial`: two changed outputs with the
  partial flag set format as `"changed:<a0>,<a1>,partial"`
  (`"changed:3,4,partial"`). `decide()` can never produce this
  (two changed outputs means both were compared, so partial is
  false); the report is built directly to pin `format()`'s
  rendering of the flag.
- `format_slot_argument_mapping`: the exact slot-to-argument
  mapping for every contract in the table: for each of the 15
  contracts, a change of the first output formats as
  `"changed:<first>"` and, where a second output is declared, a
  change of the second output formats as
  `"changed:<second>"`, including 0 for the connectivity hint and
  3/4 for the two-output contracts.
- `format_null_contract_fallback`: with a null contract,
  `format()` falls back to argument 0 for the first output
  (`"changed:0"`) and to -1 for a second output that does not
  exist (`"changed:-1"`).
- `format_small_buffer_truncation`: a small output buffer
  truncates the text: `"changed:0"` (9 characters) in a 6-byte
  buffer is `"chang"`, in a 1-byte buffer is `""`, in an exact-fit
  10-byte buffer is `"changed:0"` in full, and in a 9-byte buffer
  is `"changed:"`; `"same,partial"` (12 characters) in an 8-byte
  buffer is `"same,pa"`. The buffers are 48 bytes with a smaller
  size passed to `format()` (held in a volatile variable, so the
  size is not known at compile time), because a buffer whose known
  size is the small size would make `-Wformat-truncation` reject
  the header's own `snprintf` call at the call site.

## Mutation controls

[`tests/cmake/api_trace_unit.cmake`](../../tests/cmake/api_trace_unit.cmake)
registers one CTest test per case plus `api_trace_unit_all`, and
six `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`src/startup_stubs/api_trace.h` with one guard dropped (the
fragment fails configure if the anchor is gone), and runs the case
that guard must catch. The edits keep the header compiling, so a
control fails because the result is wrong, not because the build
fails.

- `api_trace_unit_unreadable_same_mut`: an unreadable decision is
  reported as Same instead; `decide_all_unreadable` then reports
  Same.
- `api_trace_unit_partial_flag_mut`: the partial flag is never
  set; `decide_partial_same` then reports a Same decision that is
  not partial.
- `api_trace_unit_zero_bytes_skip_mut`: a zero-byte output is no
  longer skipped; `decide_zero_bytes_skipped` then counts the
  zero-width comparison as checked (a single zero-byte output
  becomes Same instead of Unreadable, a two-output decision
  becomes not partial).
- `api_trace_unit_second_arg_map_mut`: the second output formats
  as the first argument; `format_slot_argument_mapping` then lists
  the first argument for a changed second output.
- `api_trace_unit_slot_lookup_mut`: the contract lookup keys on
  the slot alone; `declared_cross_provider_mismatch` then finds a
  contract for another provider's slot.
- `api_trace_unit_format_partial_suffix_mut`: the `",partial"`
  suffix is dropped from `"same"`;
  `format_same_partial` then formats as `"same"`.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/api_trace_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^api_trace_unit' -V
```
