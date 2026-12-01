# Unit and mutation tests for IndirectCrossListCopy

`x2w_startup::IndirectCrossListCopy` in
[`src/startup_stubs/indirect_cross_list_copy.h`](../../src/startup_stubs/indirect_cross_list_copy.h)
tracks byte ranges recorded per (list, resource) and publishes them
on submit: `record()` files a range, `insert()` coalesces
overlapping and adjacent intervals, `reset()` drops one list's
pending ranges, `submit()` merges a list's pending ranges into the
committed set, `recording_covers()` sweeps the pending and committed
ranges together, `covers()` reads only the committed set, and
`forget_resource()` erases one resource from both stores. The source
itself is unchanged by this change; only tests are added. The
existing `tests/startup_indirect_cross_list_copy_check.cpp` coverage
is untouched, and the new check uses the disjoint
`indirect_cross_list_unit` prefix so test names do not collide.

[`tests/indirect_cross_list_unit_check.cpp`](../../tests/indirect_cross_list_unit_check.cpp)
includes only `startup_stubs/indirect_cross_list_copy.h` and
exercises a fresh `IndirectCrossListCopy<int, int>` per case. No GPU,
no device and no title data is needed: the check is portable C++17
and header-only against `src`. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, and a valid case
pins the exact coverage result of the range it records.
[`tests/indirect_cross_list_unit_meta_check.py`](../../tests/indirect_cross_list_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux, and compiles each of the six CMake
mutation copies the same way.

## record

`record(list, resource, offset, bytes)` ignores a zero resource, a
zero byte count, and a range whose end would overflow
`UINT64_MAX`; otherwise it inserts `[offset, offset + bytes)` into
the list's pending ranges for that resource, coalescing with any
interval it overlaps or touches.

- `record_ignored_zero_resource`: a record for resource 0 is kept
  neither in pending nor, after submit, in the committed set, while
  a record for resource 1 in the same list is committed.
- `record_ignored_zero_bytes`: a zero-byte record covers nothing,
  and a zero-byte record before or after a valid record leaves the
  valid record intact.
- `record_overflow_refused`: records at `UINT64_MAX` with 2 bytes,
  at `UINT64_MAX - 7` with 8 bytes, and at offset 1 with
  `UINT64_MAX` bytes are all refused, and later valid records still
  work.
- `record_exact_fit_max`: a record of `[UINT64_MAX - 8, UINT64_MAX)`
  is accepted and committed, its tail is covered, and a query at the
  top with no headroom or one byte past the top is refused.
- `record_adjacent_coalesce`: touching intervals `[0,4)` + `[4,8)`
  coalesce into `[0,8)`; `[0,9)` stays uncovered.
- `record_overlap_coalesce`: `[0,8)` + `[4,12)` coalesce into
  `[0,12)`; `[0,13)` stays uncovered.
- `record_contained_coalesce`: an inner `[4,8)` recorded before the
  outer `[0,16)`, and the same pair recorded the other way round,
  both coalesce into `[0,16)`; `[0,17)` stays uncovered.
- `record_reverse_order_coalesce`: `[8,12)`, `[0,8)`, `[4,6)`
  recorded in that order coalesce into `[0,12)`, while disjoint
  intervals recorded in reverse order stay separate.
- `record_separated_gap`: `[0,4)` + `[5,8)` do not span gap byte 4,
  which stays uncovered in both the pending sweep and the committed
  set.
- `record_bridging_coalesce`: `[0,4)` and `[8,12)` stay separate
  until a `[4,8)` record bridges them into `[0,12)`.
- `record_duplicate`: the same `[0,8)` recorded twice is covered
  once; `[0,9)` stays uncovered.

## reset

`reset(list)` erases only that list's pending ranges; other lists'
pending ranges and the committed set are untouched.

- `reset_drops_only_list`: after submitting `[0,8)` for resource 1
  and recording more pending ranges in lists 1 and 2, `reset(2)`
  drops list 2's pending ranges while list 1's pending `[16,24)`
  and the committed `[0,8)` survive, and resetting an unknown list
  is a no-op.

## submit

`submit(list)` merges every pending range of that list into the
committed set, leaving the pending ranges in place and other lists
untouched; submitting an unknown or already-reset list is a no-op.

- `submit_merges_pending`: ranges for two resources, including a
  coalesced `[0,8)`, are committed, and the pending ranges are
  still visible to `recording_covers()`.
- `submit_leaves_other_pending`: submitting list 1 commits only
  list 1's ranges; list 2's ranges stay pending and uncommitted.
- `submit_unknown_list_noop`: submitting list 99 commits nothing,
  and submitting the same list twice keeps its ranges.
- `submit_after_reset_noop`: a list that was reset submits nothing.

## recording_covers

`recording_covers(list, resource, offset, bytes)` refuses a zero
byte count and an overflowing query, then sweeps the list's pending
ranges and the committed ranges for that resource together in
begin order: a range starting past the uncovered offset ends the
sweep, otherwise the offset advances to the range end.

- `recording_covers_pending_committed_sweep`: pending `[0,4)` +
  committed `[4,8)` + pending `[8,12)` cover `[0,12)` but not
  `[0,13)`, and a mid-range query over the sweep is covered.
- `recording_covers_gap_and_short_end`: a gap between the pending
  prefix and the committed suffix is not covered, and a query whose
  end runs past the covered ranges is not covered while a query
  ending exactly at the covered end is.
- `recording_covers_zero_bytes_and_overflow`: a zero-byte query, an
  overflowing query, and an uncovered query at the top are all
  refused.
- `recording_covers_wrong_resource_or_list`: a pending range covers
  neither a different resource nor a different list, while a
  committed range covers any list.
- `recording_covers_committed_only`: a committed range covers a
  list that never recorded, a pending-only range is covered without
  a submit, and pending and committed ranges do not span an
  unrecorded gap.
- `recording_covers_overlap_across_stores`: pending `[0,10)` over
  committed `[5,8)` + `[9,12)` covers `[0,12)` but not `[0,15)`,
  and overlapping pending and committed ranges cover `[0,15)` but
  not `[0,16)`.

## covers

`covers(resource, offset, bytes)` refuses a zero byte count and an
overflowing query and reads only the committed set: a single
committed interval must contain the whole query.

- `covers_committed_only`: an unsubmitted range is not covered, a
  submitted range is, a query starting before it or ending past it
  is refused, and a different resource is not covered.
- `covers_span_needs_coalescing`: two separated committed intervals
  do not jointly cover a query spanning them, and the gap byte stays
  uncovered until a bridging record joins them.
- `covers_zero_bytes_overflow_and_short_end`: a zero-byte query, an
  overflowing query and a wrapping query are refused, while the
  tail of a submitted range is covered and a query ending past it
  is not.

## forget_resource

`forget_resource(resource)` erases the resource from the committed
set and from every pending list, so a reused key starts clean and an
older recording cannot repopulate the committed set on submit.

- `forget_resource_both_stores`: the forgotten resource leaves both
  stores while another resource survives in both.
- `forget_resource_reuse_clean`: after forgetting, a new record for
  the same key covers only the new range.
- `forget_resource_pending_not_resubmitted`: submitting the same
  list after forgetting does not restore the old range.

## enabled and concurrency

`indirect_cross_list_enabled(copy_ranges, cross_list)` returns
`copy_ranges && cross_list`. All six operations run under one mutex,
so concurrent use is exercised directly.

- `enabled_truth_table`: the full four-entry truth table.
- `concurrency_contention`: eight threads record disjoint ranges
  for per-thread lists and resources plus a shared resource, read
  `covers()` and `recording_covers()` on a pre-committed range, and
  call `reset()` and `forget_resource()` on scratch keys; after the
  join every per-thread range is submitted and covered, then
  forgotten, while the shared committed range survives.

## Mutation controls

[`tests/cmake/indirect_cross_list_unit.cmake`](../../tests/cmake/indirect_cross_list_unit.cmake)
registers one CTest test per case plus `indirect_cross_list_unit_all`,
and six `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`src/startup_stubs/indirect_cross_list_copy.h` with one guard
dropped (the fragment fails configure if the anchor is gone), and
runs the case that guard must catch. The edits keep the header
compiling, so a control fails because the coverage result is wrong,
not because the build fails.

- `indirect_cross_list_unit_record_zero_resource_mut`: `record()`
  no longer ignores a zero resource;
  `record_ignored_zero_resource` then finds resource 0 covered.
- `indirect_cross_list_unit_insert_adjacent_mut`: `insert()` skips
  an interval ending exactly where the new one begins;
  `record_adjacent_coalesce` then finds `[0,8)` uncovered.
- `indirect_cross_list_unit_insert_min_begin_mut`: `insert()` keeps
  the existing interval's begin instead of the merged minimum;
  `record_contained_coalesce` then covers `[4,16)` instead of
  `[0,16)`.
- `indirect_cross_list_unit_reset_clears_all_mut`: `reset()` clears
  every list's pending ranges instead of one list's;
  `reset_drops_only_list` then finds another list's pending
  intervals gone.
- `indirect_cross_list_unit_submit_no_merge_mut`: `submit()` no
  longer merges pending ranges into the committed set;
  `submit_merges_pending` then finds nothing covered.
- `indirect_cross_list_unit_covers_exact_end_mut`: `covers()` needs
  a range ending strictly past the query instead of at its end;
  `covers_committed_only` then finds an exact-fit range uncovered.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/indirect_cross_list_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^indirect_cross_list_unit' -V
```
