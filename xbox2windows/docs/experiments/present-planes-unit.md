# Unit, boundary, and mutation tests for present_planes helpers

`x2w_startup` presented-plane helpers in
[`src/startup_stubs/present_planes.h`](../../src/startup_stubs/present_planes.h)
are three pure functions over a console present's planes.
`present_plane_resource()` reads the first resource of one plane
record (`present_plane_stride == 0x48` bytes by default: `+0x08`
the resource count, `+0x10` a pointer to the resource array) only
when the caller's readability check allows the `0x18`-byte record
and the 8-byte resource array. `select_presented_planes()`
keeps plane 0 alone by default, every plane when composite is
opted in, and a single diagnostic plane (`wanted >= 0`) over
composite, falling back to plane 0 when `wanted` is past the
count. `composite_steps()` walks the planes bottom to top,
skipping null surfaces and repeats of a surface already drawn,
making the first drawn plane opaque and every later one blended,
up to `max_steps`. The source itself is unchanged by this change;
only tests are added. The existing
`tests/startup_present_planes_check.cpp` and
`tests/startup_present_composite_warp.cpp` coverage is untouched,
and the new check uses the disjoint `present_planes_unit` prefix
so test names do not collide with `startup_present_planes`.

[`tests/present_planes_unit_check.cpp`](../../tests/present_planes_unit_check.cpp)
includes only `startup_stubs/present_planes.h` and exercises the
header directly. No GPU, no device and no title data is needed:
the check is portable C++17 and header-only against `src`, pure
in-memory, with no temp files. Plane records and resource arrays
are local byte buffers built with `std::memcpy` (no aliasing UB),
and the readability callbacks are small functors holding pointers
to buffers that stay alive for the whole call, so a resource array
cannot dangle during a callback. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, and a valid case
pins the exact returned resource, selection, or step list.
[`tests/present_planes_unit_meta_check.py`](../../tests/present_planes_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux (or `cl` where `g++` is absent; it fails
naming both compilers when neither is present), and compiles each
of the seven CMake mutation copies the same way.

## present_plane_resource()

A plane record is 0x48 bytes by default, with `+0x00` a frame
token, `+0x08` the resource count, and `+0x10` a pointer to the
resource array. The first resource is returned only when the
plane, its record, and its resource array are all readable and
the count is non-zero.

- `resource_null_planes`: a null plane array has no resource,
  with count 2 or count 0.
- `resource_index_zero_count`: index 0 of 0 planes has no
  resource (`0 == 0` fires the bounds check before any read).
- `resource_index_at_count`: index 2 of 2 planes, and index 3
  of 2 planes, have no resource.
- `resource_unreadable_record`: a record whose readability check
  always returns false has no resource.
- `resource_zero_resource_count`: a plane with
  `resource_count == 0` has no resource even when its resource
  array is live and readable.
- `resource_null_resources`: a plane with a null resource array
  has no resource.
- `resource_unreadable_resource_array`: a record readable only
  inside the records buffer has no resource when its resource
  array lies outside that readable range.
- `resource_first_of_many`: a plane with `resource_count == 3`
  returns its first entry (`0x1111`), not `0x2222` or `0x3333`.
- `resource_multi_plane_default_stride`: with the default `0x48`
  stride, plane 0 returns `0x1111` and plane 1 (at `+0x48`, with
  two resources) returns its first entry `0x2222`.
- `resource_multi_plane_custom_stride`: with a custom `0x30`
  stride, plane 0 returns `0x1111` and plane 1 (at `+0x30`)
  returns `0x2222`.
- `resource_readable_sizes`: a readable plane returns `0x1111`,
  the record readability check asks for exactly `0x18` bytes,
  and the resource-array check asks for exactly 8 bytes.

## select_presented_planes()

A diagnostic choice (`wanted >= 0`) keeps one plane alone and
wins over the composite switch; `wanted` past the count falls
back to plane 0. Otherwise plane 0 alone is kept, unless
`composite` keeps every plane.

- `select_default_plane0`: `wanted == -1` without composite keeps
  plane 0 alone (`all == false, only == 0`) for 2, 4, 0, and 1
  planes.
- `select_composite_opt_in`: `wanted == -1` with composite keeps
  every plane (`all == true`) for 2 and 4 planes.
- `select_composite_single_plane`: composite opt-in keeps the
  only plane of a one-plane present (`all == true`).
- `select_composite_zero_planes`: composite opt-in keeps every
  plane even when there are 0 planes (`all == true`).
- `select_wanted_overrides_composite`: `wanted == 1` with
  composite keeps plane 1 alone (`all == false, only == 1`),
  with or without composite.
- `select_wanted_zero_overrides_composite`: `wanted == 0` with
  composite keeps plane 0 alone (`all == false`), not every plane.
- `select_wanted_last_plane`: `wanted == planes - 1` (3 of 4)
  with composite keeps the last plane alone (`only == 3`),
  with or without composite.
- `select_wanted_at_count_fallback`: `wanted == planes` (2 of 2)
  falls back to plane 0 alone (`only == 0, all == false`), even
  with composite on.
- `select_wanted_past_count_fallback`: `wanted == 9` of 2 planes,
  and `wanted == 1` of 1 plane, fall back to plane 0 alone.
- `select_wanted_zero_planes_fallback`: `wanted == 0` with 0
  planes falls back to plane 0 alone (`only == 0, all == false`),
  even with composite on, because `wanted >= planes` there.

## composite_steps()

The window composite runs bottom to top: plane 0 first, each
later plane over it. A plane whose surface is 0, and a repeat of
a surface already drawn, are left out. The lowest drawn plane is
opaque (nothing is below it); every later one is blended.

- `composite_null_resources`: a null resource list gives no steps,
  with count 2 or count 0.
- `composite_zero_count`: count 0 gives no steps even with live
  resources.
- `composite_zero_max_steps`: `max_steps == 0` gives no steps and
  leaves the steps buffer untouched (a sentinel step survives).
- `composite_first_opaque_rest_blended`: three distinct planes
  give three steps: `(0, opaque)`, `(1, blended)`, `(2, blended)`.
- `composite_skip_null_first_plane_opaque`: `{0, 0x2222, 0x3333}`
  gives two steps, `(1, opaque)` and `(2, blended)`: the FIRST
  drawn non-zero plane is opaque, not the plane at index 0.
- `composite_skip_null_middle`: `{0x1111, 0, 0x3333}` gives two
  steps, `(0, opaque)` and `(2, blended)`.
- `composite_dedup_adjacent`: `{0x1111, 0x1111, 0x2222}` gives
  two steps, `(0, opaque)` and `(2, blended)`.
- `composite_dedup_nonadjacent`: `{0x1111, 0x2222, 0x1111, 0x3333}`
  gives three steps, `(0, opaque)`, `(1, blended)`, and
  `(3, blended)`: the repeat at plane 2 is dropped and the
  earliest plane index (0) is kept for that surface.
- `composite_max_steps_truncation`: four distinct planes with
  `max_steps == 2` give two steps, `(0, opaque)` and `(1, blended)`.
- `composite_max_steps_after_nulls_duplicates`:
  `{0, 0x1111, 0x1111, 0x2222, 0x3333}` with `max_steps == 2`
  gives two steps, `(1, opaque)` and `(3, blended)`: truncation
  happens mid-list, after a null and a duplicate have been skipped,
  and plane 4 never gets a step.
- `composite_single_plane`: one plane gives one opaque step.
- `composite_all_null`: `{0, 0, 0}` gives no steps.

## Mutation controls

[`tests/cmake/present_planes_unit.cmake`](../../tests/cmake/present_planes_unit.cmake)
registers one CTest test per case plus `present_planes_unit_all`,
and seven `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`src/startup_stubs/present_planes.h` with one guard dropped (the
fragment fails configure if the anchor is gone), and runs the case
that guard must catch. The edits keep the header compiling, so a
control fails because the result is wrong, not because the build
fails. The step buffers in the composite cases are sized 8, so a
mutant that writes past `max_steps` still stays inside the buffer.

- `present_planes_unit_index_bounds_mut`: the index bound admits
  `index == count`; `resource_index_at_count` then reads the
  record past the count instead of returning 0.
- `present_planes_unit_zero_res_count_mut`: a plane with
  `resource_count == 0` returns its first resource;
  `resource_zero_resource_count` then sees `0x1111` instead of 0.
- `present_planes_unit_select_composite_override_mut`: composite
  becomes an independent `if` instead of `else if`;
  `select_wanted_overrides_composite` then sees `all == true`
  alongside `only == 1`.
- `present_planes_unit_select_wanted_upper_mut`: the wanted-plane
  bound admits `wanted == planes`;
  `select_wanted_at_count_fallback` then sees `only == 2`
  instead of 0.
- `present_planes_unit_composite_first_opaque_mut`: opacity follows
  the plane index (`i != 0`) instead of the first drawn plane;
  `composite_skip_null_first_plane_opaque` then sees plane 1
  blended instead of opaque.
- `present_planes_unit_composite_dedup_mut`: the repeat check is
  dropped; `composite_dedup_nonadjacent` then draws the repeat
  at plane 2 a second time.
- `present_planes_unit_composite_max_steps_mut`: the
  `written < max_steps` bound is dropped;
  `composite_max_steps_truncation` then writes all four steps
  instead of two. The replacement keeps `max_steps` referenced
  via `(void)max_steps`, so the mutant still compiles under
  `-Werror=unused-parameter`.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/present_planes_unit_meta_check.py
PASS: present_planes_unit: 33 cases, 7/7 mutations killed (g++)
```

Scratch CMake + CTest (standalone configure of the fragment,
via symlinked `src`/`tests`; the full configure needs DXC,
unavailable on Linux):

```text
ctest --test-dir /tmp/pp-scratch/build --no-tests=error -R '^present_planes_unit'
100% tests passed, 0 tests failed out of 41
```

That is 33 per-case tests, `present_planes_unit_all`, and the
7 `WILL_FAIL TRUE` mutation controls. `form_coverage_check.py`
passes, `docs_links_check.py` passes (208 files, 802 links),
`bidi_controls_check.py` passes (2827 files), and
`git diff --check` is clean. The full `python-linux` suite
(`tools/run_checks_parallel.py`, from the CI workflow) passes:

```text
all 299 checks passed
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^present_planes_unit' -V
```
