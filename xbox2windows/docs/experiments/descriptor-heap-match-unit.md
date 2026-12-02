# Unit and mutation tests for descriptor heap handle matching and boundary fallback

`x2w_startup::match_descriptor_heap` in
[`src/startup_stubs/descriptor_heap_match.h`](../../src/startup_stubs/descriptor_heap_match.h)
says which noted descriptor heap a desktop CPU handle belongs
to. Handles need not be addresses: a driver may hand out
small tagged values whose heaps interleave (one heap at
`0x3`, the next at `0x4`, both with a `0x20` increment), so a
handle inside one heap's span can belong to another, and the
lookup prefers a heap the handle sits on a descriptor boundary
of. Heaps are searched newest first; a released heap keeps its
entry, so a new heap at the same handle range is the one the
handle names. When no heap has the handle on a boundary, the
newest heap whose span holds it is taken with the index
rounded down and `off_boundary` set; when several heaps have
it on a boundary, the newest is taken and `boundary_matches`
reports how many matched. The source itself is unchanged by
this change; only tests are added. The existing
`tests/startup_descriptor_heap_match_check.cpp` coverage is
untouched, and the new check uses the disjoint
`descriptor_heap_match_unit` prefix so test names do not
collide.

[`tests/descriptor_heap_match_unit_check.cpp`](../../tests/descriptor_heap_match_unit_check.cpp)
includes only `startup_stubs/descriptor_heap_match.h` and
exercises the header directly. No GPU, no device, no loader
and no title data is needed: the check is portable C++17 and
header-only against `src`. Every case builds its heaps
directly in memory (a functor span callback, not a lambda,
with every shared constant `static constexpr`, so no
lambda-capture constant rule can bite under MSVC). A heap
whose span callback returns `false` writes a span that would
match and returns `false`, so a lookup that ignored the
return value would be caught. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, so a
`WILL_FAIL` mutation control fails loudly instead of passing
silently, except for the increment-guard control, which dies
dividing by zero.
[`tests/descriptor_heap_match_unit_meta_check.py`](../../tests/descriptor_heap_match_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror` on Linux (or
`cl` with `/W4` on a host without `g++`), and compiles each of
the five CMake mutation copies the same way.

## Cases

- `empty_count`: an empty heap list matches nothing and never
  invokes the span callback; `heap_count == 0` matches nothing
  even when a matching heap is supplied, and never invokes the
  callback; `heap_count` truncates the search (count 1 skips
  heap 1, count 2 matches it).
- `span_false`: a heap whose span callback returns `false`
  matches nothing at its start or off its boundary, even
  though the span it would have reported sits exactly on the
  handle; a span-less newest heap defers to the older heap,
  and a span-less oldest heap adds no second boundary match.
- `zero_increment`: an increment of 0 never matches (and never
  divides), at its start or inside its span; a zero-increment
  heap is skipped and a valid heap at the same start still
  matches; increment 1 matches every handle on a boundary.
- `handle_below_start`: a handle below a heap start matches
  nothing, including one below it and zero; a handle below the
  newest heap still matches an older heap whose span holds it,
  and a handle below the newest heap and past the older heap
  matches nothing.
- `count_boundary`: `offset / increment == count - 1` is the
  last descriptor and matches, while `== count` (and
  `count + 1`) is past the heap and does not; a one-descriptor
  heap matches only its start, and a zero-count heap matches
  nothing, not even its start.
- `exact_newest_boundary`: tagged handles at `0x3`, `0x4` and
  `0x5` with increment `0x20` name their own heap at slot 0
  and slot 1; a fourth heap at `0x23` shares heap 0's slot 1
  boundary, so the newest heap is taken with
  `boundary_matches == 2`; a reused tag and a reused address
  take the newest heap with `boundary_matches == 2`.
- `off_boundary_newest`: a handle off every boundary takes the
  newest heap whose span holds it with `off_boundary == true`
  and the index rounded down (tagged `0x26`, an address inside
  a descriptor, two overlapping spans, and a handle held only
  by the older heap); an exact address hit is not a fallback.
- `boundary_beats_fallback`: the newest heap holds the handle
  off a boundary but an older heap has it exactly on a
  boundary, so the boundary wins with `off_boundary == false`;
  the same heaps off every boundary take the newest fallback.
- `large_uint64`: a heap at `0xfffffffffffffF00` with increment
  `0x40` and count 3 matches its start and last descriptor,
  refuses one increment past the last descriptor, rounds an
  off-boundary handle down, and refuses a handle one below
  its start and `UINT64_MAX`; a `0x10000000` increment at a
  large start behaves the same; a heap starting at
  `UINT64_MAX` matches only that exact handle.
- `found_none`: the default match has heap `none`
  (`SIZE_MAX`), `found() == false`, and zero index,
  `boundary_matches` and `off_boundary`; a lookup that
  matches nothing reports none the same way, and a heap 0 hit
  reports `found() == true`.

## Mutation controls

[`tests/cmake/descriptor_heap_match_unit.cmake`](../../tests/cmake/descriptor_heap_match_unit.cmake)
registers one CTest test per case plus
`descriptor_heap_match_unit_all`, and five `WILL_FAIL TRUE`
controls, mirroring `era_gpu_alias_open_base_control` in
`CMakeLists.txt`. Each control builds the same check against a
configure-time copy of `src/startup_stubs/descriptor_heap_match.h`
with one guard dropped or weakened (the fragment fails
configure if the anchor is gone), and runs the case that guard
must catch. The edits keep the header compiling, so a control
fails because the result is wrong, not because the build fails.
There is no control for the `increment == 0` guard: dropping
it divides by zero, which CTest reports as a crash rather than
an expected failure, so it has no clean `WILL_FAIL` control;
`zero_increment` still exercises that guard directly.

- `descriptor_heap_match_unit_span_guard_mut`: the span guard
  is weakened so a `false` return never skips the heap, so a
  heap whose span callback returns `false` is matched anyway;
  `span_false` then returns heap 0 index 0 for the handle at
  its start instead of no match.
- `descriptor_heap_match_unit_count_guard_mut`: the count guard
  is off by one (`offset / increment >= count` becomes
  `> count`), so a handle one increment past the last
  descriptor is admitted; `count_boundary` then returns heap 0
  index `count` instead of no match.
- `descriptor_heap_match_unit_boundary_mod_mut`: the boundary
  test is dropped (`offset % increment == 0` becomes `true`),
  so the first off-boundary heap is reported as an exact hit;
  `off_boundary_newest` then returns `boundary_matches == 1`
  and `off_boundary == false` instead of the fallback.
- `descriptor_heap_match_unit_search_order_mut`: the search
  runs oldest first instead of newest first, so the oldest
  heap on a shared boundary is taken;
  `exact_newest_boundary` then returns heap 0 for the handle
  at `0x23` instead of the newest heap.
- `descriptor_heap_match_unit_fallback_override_mut`: the
  fallback is applied even when a boundary matched, so it
  overwrites the exact hit; `boundary_beats_fallback` then
  returns the fallback heap with `off_boundary == true`
  instead of the older exact boundary.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
./out/pe-env/bin/python -B tests/descriptor_heap_match_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^descriptor_heap_match_unit' -V
```
