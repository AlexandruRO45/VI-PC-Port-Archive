# Portable tests for native_copy_ranges.h

`x2w_startup::NativeCopyRanges` in
[`src/startup_stubs/native_copy_ranges.h`](../../src/startup_stubs/native_copy_ranges.h)
is a union of disjoint half-open `std::uint64_t` offsets in one placement:
`add` inserts a range (coalescing overlapping and touching spans),
`cpu_write` clears a range (splitting and trimming spans), and `coverage`
reports whether a query is `none`, `partial`, or `full`. It is the range
bookkeeping behind the native recording path
(`src/startup_stubs/native_recording.h`), and it was untested directly
in `tests/`. The header itself is unchanged by this change; only the
existing `startup_native_copy_ranges` suite is extended. A duplicate
`native_copy_ranges_unit` suite that re-covered the same ground was
removed after review on PR #3866 (it overlapped #3654, the reason
#3700 was closed); only its non-overlapping assertions and uniquely
distinguishing controls were folded in here.

[`tests/startup_native_copy_ranges_check.cpp`](../../tests/startup_native_copy_ranges_check.cpp)
tests it with standard C++17 only (`<cstdint>`, `<vector>`, `<cstdio>`,
and the like; no device, no graphics API), so it compiles and runs with
any C++17 compiler, including `g++` on Linux and MSVC on Windows. Every
mismatch prints `FAIL: <case>: ...` to stderr and exits non-zero:

- `empty_and_inverted`: `add` / `cpu_write` / `coverage` with
  `begin >= end` are no-ops / `CopyCoverage::none`, on a fresh range set
  and after `add(0, 10)`.
- `adjacent_coalesce`: `[0, 10) + [10, 20) -> [0, 20)` (1 span), in
  both orders, plus a three-span chain closed by the middle span and an
  empty touch that stays a no-op.
- `bridge_multi_spans`: `[0, 5), [10, 15), [20, 25)` bridged by
  `[5, 20) -> [0, 25)`, in both orders, plus a bridge that overlaps the
  second span and one that overshoots the last span.
- `split_middle`: `[10, 40)` cleared by `[20, 30) -> [10, 20), [30, 40)`;
  a multi-span partial clear `[0, 10), [20, 30)` minus `[5, 25)`;
  exact, left-trim, right-trim, outside, multi-span-covering, and
  double-split clears. New: a left-overhang trim `[10, 20)` minus
  `[5, 15) -> [15, 20)`, with touching no-ops `[0, 15)` and `[20, 30)`
  on the trimmed span; a multi-span early stop `[0, 10), [20, 30),
  [40, 50)` minus `[0, 35)` leaving `[40, 50)` untouched; and
  near-`UINT64_MAX` coalescing `[kMax - 32, kMax - 16) + [kMax - 16,
  kMax) -> [kMax - 32, kMax)` in both insertion orders, a middle split
  by `[kMax - 24, kMax - 8)`, and empty/inverted adds at `kMax` as
  no-ops.
- `boundary_coverage`: `none` / `partial` / `full` across exact left and
  right edges, inter-span gaps, a query starting right at a prior span's
  `end`, and the `[UINT64_MAX - 16, UINT64_MAX)` endpoints (including a
  query starting one byte before the span, which is partial). New: the
  near-top partial edge `(kMax - 17, kMax - 15)` and the one-byte full
  suffix `(kMax - 1, kMax)`; the `(0, 11)` partial pin on `[0, 10)`
  already existed here and is what catches the new `coverage_full`
  control below.
- `diff_fuzz`: a deterministic splitmix64 PRNG (fixed seed, no host
  entropy) runs 1500 steps over bounded coordinates and extreme
  `uint64_t` shifts, asserting the strict span invariants
  (`begin < end`, non-touching `prev.end < next.begin`) and an exact
  match against an independent reference model (naive sort-and-merge
  for `add`, rebuild-by-subtraction for `cpu_write`, direct overlap
  test for `coverage`) at every step, with sampled coverage queries
  after every mutating step.

## Mutation controls

[`tests/cmake/startup_native_copy_ranges.cmake`](../../tests/cmake/startup_native_copy_ranges.cmake)
registers one CTest test per case plus `startup_native_copy_ranges_all`,
and nine `WILL_FAIL TRUE` controls, mirroring
`era_physical_owns_last_page_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`native_copy_ranges.h` with one guard dropped (the fragment fails
configure if the anchor is gone), and runs the case that guard must
catch:

| Control | Dropped guard | Control case |
| --- | --- | --- |
| `startup_native_copy_ranges_add_left_mut` | `add` lower bound `row.end < start` becomes `<=`: an adjacent left span is skipped | `adjacent_coalesce` |
| `startup_native_copy_ranges_add_right_mut` | `add` merge loop `last->begin <= end` becomes `<`: a span beginning exactly at the new end is not merged | `bridge_multi_spans` |
| `startup_native_copy_ranges_cpu_write_split_mut` | the `spans.insert` split in `cpu_write` is dropped: only the left half survives | `split_middle` |
| `startup_native_copy_ranges_coverage_gap_mut` | `coverage` lower bound `s.end <= start` becomes `<`: a query starting in the gap reports partial | `boundary_coverage` |
| `startup_native_copy_ranges_coverage_left_mut` | `coverage` full test `row->begin <= begin` becomes `<`: an exactly aligned query reports partial | `boundary_coverage` |
| `startup_native_copy_ranges_coverage_empty_mut` | `coverage` empty guard `begin >= end` becomes `>`: an empty query inside a span reports full | `empty_and_inverted` |
| `startup_native_copy_ranges_cpu_write_left_trim_mut` | `cpu_write` suffix trim `it->begin = end` becomes `= begin`: the left-overhang trim `[10, 20)` minus `[5, 15)` comes back `[5, 20)` | `split_middle` |
| `startup_native_copy_ranges_cpu_write_split_begin_mut` | `cpu_write` split insert `{end, old.end}` becomes `{begin, old.end}`: the halves overlap, and touch at `UINT64_MAX` | `split_middle` |
| `startup_native_copy_ranges_coverage_full_mut` | `coverage` full test drops `&& end <= row->end`: a query starting inside a span reports full (`(0, 11)` on `[0, 10)` catches it) | `boundary_coverage` |

## Checks

[`tests/startup_native_copy_ranges_meta_check.py`](../../tests/startup_native_copy_ranges_meta_check.py)
audits the contract on Linux and then executes it natively with
`g++ -std=c++17 -Wall -Wextra -Werror` (or `cl` on a host without
`g++`): it compiles and runs the real C++ test (all 6 cases,
each also run singly) and compiles and runs every CMake-anchored header
mutation against its pinned control case, expecting each mutant to fail
loudly. All 9 mutations are killed natively on Linux.

Run the Linux checks with:

```text
/tmp/pe-env/bin/python -B tests/startup_native_copy_ranges_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^startup_native_copy_ranges' -V
```
