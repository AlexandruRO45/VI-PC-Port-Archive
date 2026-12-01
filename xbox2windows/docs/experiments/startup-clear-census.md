# Portable tests for clear_census.h

`x2w_startup::clear_size_class` and `x2w_startup::ClearCensus` in
[`src/startup_stubs/clear_census.h`](../../src/startup_stubs/clear_census.h)
are the per-frame clear census behind the render clear log
(`src/startup_stubs/d3d12_xs_device.cpp` notes each clear with the size
classes of its dimensions and reports the census periodically with
`only_if_changed=true` and once more, forced, at shutdown). The header
was untested at the unit, boundary, and overflow level in `tests/`. The
header itself is unchanged by this change; only tests are added.

[`tests/startup_clear_census_check.cpp`](../../tests/startup_clear_census_check.cpp)
tests it with standard C++17 only (`<cstdint>`, `<cstdio>`,
`<cstring>`, `<string>`, and `<vector>`; no device, no graphics API), so
it compiles and runs with any C++17 compiler, including `g++` on Linux
and MSVC on Windows. Every mismatch prints `FAIL: <case>: ...` to stderr
and exits non-zero:

- `size_class_bounds`: `clear_size_class` exact boundaries (`0->0`,
  `1->0`, `2->1`, `3->2`, `4->2`, `5->3`, `8->3`, `9->4`, `65536->16`,
  `UINT64_MAX->64`), plus the neighbouring powers (`6`, `7`, `16`, `17`,
  `65535`, `65537`, `2^63`, `2^63 + 1`). A class `n` covers
  `(2^(n-1), 2^n]`.
- `dedup_and_fields`: all four `ClearKind` values (`rtv`, `dsv`,
  `uav_uint`, `uav_float`) are distinct shapes; a repeated key keeps its
  `first_seen_frame` and increments `calls` (3 notes at frames 10, 20,
  30 report `calls=3 first_seen_frame=10`); any single differing
  `ClearKey` field (kind, format, dimension, width/height/depth class,
  any word of `bits`) creates a distinct entry (11 shapes from a base
  key plus 10 one-field variants). Entry lines are compared exactly,
  for example `x2w-render clear rtv fmt=28 dim=2 size_log2=10x9x0
  value_bits=11223344,55667788,99aabbcc,ddeeff00 calls=3
  first_seen_frame=10`.
- `capacity_overflow`: 128 distinct shapes fill the census exactly
  (`shapes 128 (overflow calls 0)`); shapes 129 and 130 stay capped at
  `shapes 128 (overflow calls 2)` without overwriting any existing
  shape (the overflow shapes never appear in the report, and shape 127
  keeps its frame); repeating shape 0 then increments its `calls` to 2
  while keeping `first_seen_frame=0` and leaving overflow at 2.
- `periodic_vs_forced`: an empty census emits nothing, periodic or
  forced; the first `only_if_changed=true` report emits the header plus
  both entries; a second unchanged periodic report emits nothing at all,
  not even a header; incrementing one entry makes the next periodic
  report emit the header plus ONLY that changed entry; a forced report
  (`only_if_changed=false`) emits ALL entries even when unchanged; and
  the forced report does not consume the delta — the next unchanged
  periodic report still emits nothing, and a later increment still
  yields a delta of only that entry.

## Mutation controls

[`tests/cmake/startup_clear_census.cmake`](../../tests/cmake/startup_clear_census.cmake)
registers one CTest test per case plus `startup_clear_census_all`, and
six `WILL_FAIL TRUE` controls, mirroring
`era_physical_owns_last_page_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of `clear_census.h`
with one guard dropped (the fragment fails configure if the anchor is
gone), and runs the case that guard must catch:

| Control | Dropped guard | Control case |
| --- | --- | --- |
| `startup_clear_census_size_class_mut` | size-class loop counts the bits of `size` instead of `size - 1`: every non-zero size lands one class too high | `size_class_bounds` |
| `startup_clear_census_dedup_bits_mut` | `ClearKey` equality drops the `bits` comparison: keys differing only in value bits dedup into one entry | `dedup_and_fields` |
| `startup_clear_census_capacity_no_advance_mut` | `note` stores a new shape without advancing `used_`: every shape overwrites slot 0 | `capacity_overflow` |
| `startup_clear_census_overflow_count_mut` | an overflow shape increments `total_` instead of `overflow_`: the header reports the wrong totals | `capacity_overflow` |
| `startup_clear_census_periodic_gate_mut` | the periodic unchanged gate is inverted: the first periodic report returns without emitting | `periodic_vs_forced` |
| `startup_clear_census_entry_delta_mut` | the per-entry delta test is inverted: the changed entry is skipped and the unchanged ones are emitted | `periodic_vs_forced` |

## Checks

[`tests/startup_clear_census_meta_check.py`](../../tests/startup_clear_census_meta_check.py)
audits the contract on Linux and then executes it natively with
`g++ -std=c++17`: it compiles and runs the real C++ test (all 4 cases,
each also run singly) and compiles and runs every CMake-anchored header
mutation against its pinned control case, expecting each mutant to fail
loudly. All 6 mutations are killed natively on Linux.

Run the Linux checks with:

```text
/tmp/pe-env/bin/python -B tests/startup_clear_census_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^startup_clear_census' -V
```
