# Unit and mutation tests for ClearCensus size classes, overflow, and delta reports

`x2w_startup::clear_size_class`, `ClearKey`, and `ClearCensus`
in
[`src/startup_stubs/clear_census.h`](../../src/startup_stubs/clear_census.h)
are the per-frame clear census behind the render clear log:
size classes round a dimension up to a power of two,
`ClearKey` identifies a clear shape (kind, format, dimension,
three size classes, and four value-bits words), and the census
dedups clears by shape, counts repeats, keeps the first-seen
frame, caps at 128 shapes with an overflow counter, and reports
either the periodic delta (`only_if_changed`) or the full
report. The source itself is unchanged by this change; only
tests are added. The existing
`tests/startup_clear_census_check.cpp` coverage is untouched,
and the new check uses the disjoint `clear_census_unit` prefix
so test names do not collide.

This suite re-pins the same contract at finer granularity: one
CTest test per boundary instead of four combined cases, direct
`ClearKey` `operator==` assertions for every field, exact
literal report lines (not only lines rebuilt from a copy of the
format string), size classes at the 2^32 boundary, and a
re-note of an overflowed shape, which the combined check does
not pin (it re-notes only a stored shape).

[`tests/clear_census_unit_check.cpp`](../../tests/clear_census_unit_check.cpp)
includes only `startup_stubs/clear_census.h` and exercises the
header directly. No GPU, no device, no loader and no title
data is needed: the check is portable C++17 and header-only
against `src`. Every case builds its census directly in memory
(no temporary files), reports through a `Sink` functor, and
uses `static constexpr` shared constants, so no lambda-capture
constant rule can bite under MSVC. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, so a
`WILL_FAIL` mutation control fails loudly instead of passing
silently.
[`tests/clear_census_unit_meta_check.py`](../../tests/clear_census_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror` on Linux (or
`cl` with `/W4` on a host without `g++`), and compiles each of
the six CMake mutation copies the same way.

## Cases

- `size_class_zero_one`: 0 and 1 are both class 0, because the
  loop counts the bits of `size - 1` and `1 - 1 == 0` has no
  bits.
- `size_class_small`: class `n` covers `(2^(n-1), 2^n]`: 2 is
  class 1, 3 and 4 are class 2, and 5, 6 and 7 are class 3.
- `size_class_pow2`: an exact power of two is its own class:
  8 is class 3, 16 is class 4, `2^32` is class 32, and `2^63`
  is class 63.
- `size_class_pow2_plus1`: one past a power of two rounds up
  to the next class: 9 is class 4, 17 is class 5, `2^32 + 1`
  is class 33, and `2^63 + 1` is class 64.
- `size_class_max`: `UINT64_MAX` is class 64, because
  `UINT64_MAX - 1` has 64 bits.
- `key_equality`: a key equals itself and its copy, symmetrically;
  varying exactly one field at a time makes it unequal in both
  directions: `kind`, `format`, `dimension`, `width_class`,
  `height_class`, `depth_class`, and each of `bits[0]` through
  `bits[3]` (including a single low-bit difference).
- `note_merge_first_frame`: a key noted at frames 10, 20 and 30
  reports `calls=3` with `first_seen_frame=10`; a second shape
  noted at frames 40 and 50 keeps its own first frame of 40.
- `note_cap_overflow`: 128 distinct shapes (one per format
  value) fill the census exactly (`total 128; shapes 128
  (overflow calls 0)`); shapes 129 and 130 count as overflow
  (`overflow calls 1`, then `2`) and are stored nowhere, so no
  earlier shape is lost and no `fmt=128` or `fmt=129` line
  leaks into the report; re-noting the overflowed shape 129
  counts overflow again (`overflow calls 3`), because it was
  never stored; repeating a stored shape counts calls
  (`calls=2`, still `first_seen_frame=0`) without touching
  overflow.
- `report_empty`: an empty census emits nothing, periodic or
  forced, not even a header line.
- `report_delta_only_if_changed`: the first periodic report
  emits the header and both entries; a second unchanged
  periodic report emits nothing at all; incrementing one entry
  makes the next periodic report emit the header plus only
  that changed entry; incrementing the other entry twice then
  yields a delta of only that entry, with `calls=3`.
- `report_always`: a forced report emits everything, and
  re-emits everything on the next forced report too; a forced
  report does not consume the delta, so the next periodic
  report still emits the same two entries; that periodic
  report does consume the delta, so the following unchanged
  periodic report emits nothing.
- `report_kind_names_formats`: all four `ClearKind` names
  (`rtv`, `dsv`, `uav_uint`, `uav_float`) with exact literal
  lines pinning the header wording, the entry wording and field
  order, and the `%08x` zero padding of the value bits
  (`00000001`, `0000000a`, `ffffffff`, `deadbeef`).

## Mutation controls

[`tests/cmake/clear_census_unit.cmake`](../../tests/cmake/clear_census_unit.cmake)
registers one CTest test per case plus
`clear_census_unit_all`, and six `WILL_FAIL TRUE` controls,
mirroring `era_gpu_alias_open_base_control` in
`CMakeLists.txt`. Each control builds the same check against a
configure-time copy of `src/startup_stubs/clear_census.h`
with one guard dropped or weakened (the fragment fails
configure if the anchor is gone), and runs the case that guard
must catch. The edits keep the header compiling, so a control
fails because the result is wrong, not because the build fails.

- `clear_census_unit_size_class_mut`: the size-class loop
  counts the bits of `size` instead of `size - 1`, so every
  non-zero size lands one class too high;
  `size_class_zero_one` then puts 1 in class 1 instead of
  class 0.
- `clear_census_unit_key_bits_mut`: `ClearKey` equality drops
  the value-bits comparison, so keys differing only in `bits`
  compare equal; `key_equality` then accepts a key differing
  only in `bits[0]`.
- `clear_census_unit_note_merge_mut`: `note()` resets the call
  count to 1 instead of incrementing it on a merge, so a key
  noted three times still reports `calls=1`;
  `note_merge_first_frame` then expects `calls=3` and fails.
- `clear_census_unit_overflow_mut`: `note()` stops counting
  overflow, so a 129th distinct shape leaves `overflow_` at 0;
  `note_cap_overflow` then expects `overflow calls 1` in the
  header and fails.
- `clear_census_unit_report_watermark_mut`: the periodic
  report's total watermark is updated on forced reports instead
  of periodic ones, so the first periodic report never
  advances `reported_`; `report_delta_only_if_changed` then
  sees the second periodic report still emit its header
  instead of nothing.
- `clear_census_unit_report_entry_skip_mut`: the periodic
  report's per-entry delta test is dropped, so every entry is
  skipped on a periodic report; `report_delta_only_if_changed`
  then sees the first periodic report emit the header only,
  with neither entry.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/clear_census_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^clear_census_unit' -V
```
