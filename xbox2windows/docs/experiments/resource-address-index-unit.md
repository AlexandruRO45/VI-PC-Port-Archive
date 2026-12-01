# Unit, boundary, exception-safety, and mutation tests for AddressIndex

`x2w_startup::AddressIndex` in
[`src/startup_stubs/resource_address_index.h`](../../src/startup_stubs/resource_address_index.h)
indexes resources by the title memory they start at, so a lookup by
address visits the few resources near it instead of every resource
ever noted. `address_span_touches` decides whether
`[address, address + span)` meets a resource; `AddressIndex` keeps
two groups split at 64 KiB extents, with a per-group `max_extent`
cutoff for the backward scan; `store_indexed` stores a record and
indexes it as one step, rolling the index back when the record
insert throws. The source itself is unchanged by this change; only
tests are added. The existing
`tests/startup_resource_address_index_check.cpp` coverage (the
directed span-end cases, the injected allocation-failure run, and
the 30,000-step randomized scan) is untouched, and the new check
uses the disjoint `resource_address_index_unit` prefix so test names
do not collide.

[`tests/resource_address_index_unit_check.cpp`](../../tests/resource_address_index_unit_check.cpp)
includes only `startup_stubs/resource_address_index.h` and exercises
the header directly. No GPU, no device and no title data is needed:
the check is portable C++17 and header-only against `src`. Every
mismatch prints `FAIL: <case>: ...` to stderr and exits non-zero.
[`tests/resource_address_index_unit_meta_check.py`](../../tests/resource_address_index_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux, and compiles each of the six CMake
mutation copies the same way.

## address_span_touches

- `touches_null_base_rejected`: a null base never touches, even
  when the span covers 0 or a huge range (`span == UINT64_MAX`).
- `touches_unknown_size_zero_bytes`: a resource of unknown size
  (`bytes == 0`) is touched only at its base — `address == base`
  with `span == 1` touches, a span reaching the base from below
  touches, `base - address == span` misses, `span == 0` misses even
  at the base, and any `address > base` misses.
- `touches_span_end_edges`: for base 1000, bytes 100,
  `address + span == base` misses while `+ 1` touches, and
  `address == base + bytes` misses while `- 1` touches.
- `touches_inside_before_after`: an address inside the range
  touches, a span reaching the base from below touches, a span
  stopping short misses, an address past the end misses, and a huge
  span from 0 touches.

## AddressIndex insert and erase

- `insert_duplicate_noop`: inserting the same `(base, key, extent)`
  twice leaves `size() == 1`, even after another key is added.
- `insert_upgrade_across_bucket_boundary`: upgrading `(base, key)`
  from extent `65536` (`64 * 1024`, the last small extent) to
  `65537` migrates groups without duplicating (`size() == 1`), and
  downgrading back migrates again; the reachability edge moves with
  the extent in both directions.
- `insert_replace_same_group_extent`: re-noting the same `(base,
  key)` from extent 10 to 5 to 12 replaces in place (`size() == 1`)
  and the reachable offsets follow the new extent each time.
- `erase_exact_pair`: erasing `(base, key)` removes exactly that
  pair, leaving the same key at a different base and other keys at
  the same base intact.
- `erase_missing_noop`: erasing a missing base, a missing key, or
  from an empty index changes nothing.

## for_each_reaching

- `reaching_forward_range_edges`: for `[from, from + span) =
  [1000, 1100)`, bases 1000 and 1099 match and base 1100 does not.
- `reaching_entry_before_from_spanning`: an entry before `from`
  spanning `from` matches; an entry ending exactly at `from`
  (`from - base == extent`) misses, even when a second, larger entry
  lifts the group's `max_extent` past that end; a shorter entry
  misses too.
- `reaching_backward_over_shorter_to_older_larger_small_group`:
  in the small group, the older larger entry (base 500, extent
  2000) is found behind the shorter newer one (base 1000, extent
  100) at `from == 1500`; both match where both span `from`, and
  only the larger one spans the short one's end. The larger entry
  goes in first, so a `max_extent` that only kept the latest extent
  would stop the scan at the short one.
- `reaching_backward_over_shorter_to_older_larger_large_group`:
  the same shape in the large group (extents above 64 KiB): base
  10000, extent 200000 is found behind base 100000, extent 66000 at
  `from == 170000`, and both match where both span `from`.
- `reaching_max_extent_cutoff`: entries at bases 0 and 1000 with
  extent 10 are cut off for `from == 100000`; `from` at an entry's
  exact end misses while its last byte matches.
- `reaching_overflow_span_clamps`: `span > UINT64_MAX - from`
  clamps the end to `UINT64_MAX` instead of wrapping, so entries at
  `UINT64_MAX - 10`, `- 5`, and `- 1` all match a span of 100 from
  `UINT64_MAX - 10`, and a span of `UINT64_MAX` from 1 reaches the
  top entry.
- `reaching_early_stop`: a callback returning `true` stops the scan
  after exactly one call.
- `reaching_multiple_keys_same_base`: keys 1, 2, and 3 at one base
  all match at the base; only the longest spans offset 25, and the
  two longer ones span offset 15.
- `reaching_empty_index`: an empty index visits nothing, including
  with `span == 0`.

## store_indexed

A `ThrowingRecords` table whose `insert_or_assign` throws a
`std::runtime_error("injected insert failure")` on demand exercises
the rollback without allocation-failure injection.

- `store_indexed_base_zero_not_indexed`: `base == 0` writes the
  record without indexing it.
- `store_indexed_success_and_replace`: a stored key is indexed and
  recorded; replacing it at the same base updates the info with one
  index entry; re-noting it to another base adds an entry there
  while the old base stays indexed, since `insert()` only replaces
  the entry the key already has at that base.
- `store_indexed_throw_new_key_rolls_back`: a throwing insert for a
  new key propagates, the index entry is rolled back
  (`!contains`), the records hold no trace of the key, and the
  pre-existing entry and record survive; the retry then succeeds.
- `store_indexed_throw_known_key_keeps_index`: a throwing replace
  of a known key propagates but keeps the index entry and the old
  info; the retry then updates the info.
- `store_indexed_throw_base_zero_records_unchanged`: a throwing
  insert with `base == 0` propagates and leaves the records and the
  index unchanged.

## Mutation controls

[`tests/cmake/resource_address_index_unit.cmake`](../../tests/cmake/resource_address_index_unit.cmake)
registers one CTest test per case plus
`resource_address_index_unit_all`, and six `WILL_FAIL TRUE`
controls, mirroring `era_gpu_alias_open_base_control` in
`CMakeLists.txt`. Each control builds the same check against a
configure-time copy of
`src/startup_stubs/resource_address_index.h` with one guard dropped
(the fragment fails configure if the anchor is gone), and runs the
case that guard must catch. The edits keep the header compiling, so
a control fails because the result is wrong, not because the build
fails.

- `resource_address_index_unit_null_base_mut`: a null base touches
  again; `touches_null_base_rejected` then accepts base 0.
- `resource_address_index_unit_span_end_mut`: the span end is
  inclusive (`base - address <= span`);
  `touches_span_end_edges` then touches at `address + span == base`.
- `resource_address_index_unit_max_extent_mut`: `max_extent` keeps
  only the latest insert's extent;
  `reaching_backward_over_shorter_to_older_larger_small_group`
  then stops at the shorter entry and misses the older larger one.
- `resource_address_index_unit_backward_extent_mut`: the backward
  scan no longer checks the entry's own extent;
  `reaching_entry_before_from_spanning` then returns the entry
  ending exactly at `from`.
- `resource_address_index_unit_overflow_clamp_mut`: the overflow
  clamp is gone, so `from + span` wraps;
  `reaching_overflow_span_clamps` then misses the top entries.
- `resource_address_index_unit_rollback_mut`: the rollback erases
  the index entry only for a known key;
  `store_indexed_throw_new_key_rolls_back` then finds the failed
  key still indexed.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/resource_address_index_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^resource_address_index_unit' -V
```
