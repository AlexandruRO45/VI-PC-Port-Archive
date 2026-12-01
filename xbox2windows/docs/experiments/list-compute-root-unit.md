# Unit, boundary, and mutation tests for ViewHeapSelection and ComputeTables

`x2w_startup::ViewHeapSelection` and `x2w_startup::ComputeTables` in
[`src/startup_stubs/list_compute_root.h`](../../src/startup_stubs/list_compute_root.h)
are the descriptor tables of the compute root of one command list
(slot 35, `SetComputeRootDescriptorTable`). `ViewHeapSelection`
records one wrapper for the compute tables when the heap is
shader-visible, and for the graphics lookup when the logical heap
is larger than the desktop heap. `ComputeTables` keeps up to 16
descriptor tables (`max_parameters`, the same range as the graphics
tables) under one root signature and one view heap: setting the
same signature or heap keeps the tables, setting a different
signature (or none) or a different heap clears all 16 slots, a
parameter past the range is refused and counted, and `table()` past
the range returns an empty table. The source itself is unchanged by
this change; only tests are added. The existing
`tests/startup_compute_root.cpp` coverage is untouched, and the new
check uses the disjoint `list_compute_root_unit` prefix so test
names do not collide with `startup_compute_root`.

[`tests/list_compute_root_unit_check.cpp`](../../tests/list_compute_root_unit_check.cpp)
includes only `startup_stubs/list_compute_root.h` and exercises the
header directly. No GPU, no device and no title data is needed:
the check is portable C++17 and header-only against `src`, pure
in-memory, with no temp files. Signatures are the addresses of two
static ints, tables are small `ViewTable` literals, and every
mismatch prints `FAIL: <case>: ...` to stderr and exits non-zero,
so a valid case pins the exact selection, signature, slot contents,
or refusal count.
[`tests/list_compute_root_unit_meta_check.py`](../../tests/list_compute_root_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux (or `cl` where `g++` is absent; it fails
naming both compilers when neither is present), and compiles each
of the six CMake mutation copies the same way.

## ViewHeapSelection::note()

A fresh selection selects no heap. The two selections are
independent: a note updates `compute` exactly when the heap is
shader-visible, and `graphics` exactly when the logical heap is
larger than the desktop heap, and updating one side never
clobbers the other.

- `selection_defaults`: a fresh selection has `graphics == 0` and
  `compute == 0`.
- `selection_equal_counts`: `note(0x1111, false, 5, 5)` selects
  nothing, `note(0x2222, false, 0, 0)` selects nothing, and
  `note(0x3333, false, 4, 5)` (logical below desktop) selects
  nothing: `logical == desktop` is not oversized.
- `selection_logical_plus_one`: `note(0x1111, false, 6, 5)` selects
  `graphics == 0x1111` and `compute == 0`; a later equal-count
  note keeps `graphics == 0x1111`, and a later `note(0x3333, false,
  100, 5)` replaces it with `0x3333`.
- `selection_shader_visible_updates_compute`: `note(0x1111, true, 5,
  5)` selects `compute == 0x1111` and `graphics == 0`, and a later
  `note(0x2222, true, 0, 0)` replaces the compute heap with
  `0x2222`.
- `selection_shader_visible_false_keeps_compute`: after
  `note(0x1111, true, 5, 5)` selects `compute == 0x1111`, a
  `shader_visible == false` note with a different wrapper keeps
  `compute == 0x1111`, and an oversized CPU-only note
  (`note(0x3333, false, 6, 5)`) updates `graphics == 0x3333` while
  `compute` stays `0x1111`.
- `selection_shader_visible_keeps_graphics`: after
  `note(0x1111, false, 6, 5)` selects `graphics == 0x1111`, a
  shader-visible note (`note(0x2222, true, 5, 5)`) sets
  `compute == 0x2222` without clobbering `graphics`.
- `selection_graphics_keeps_compute`: after `note(0x1111, true, 5,
  5)` selects `compute == 0x1111`, an oversized note
  (`note(0x2222, false, 6, 5)`) sets `graphics == 0x2222` without
  clobbering `compute`.
- `selection_both_flags_one_call`: one `note(0x1111, true, 6, 5)`
  selects both `graphics == 0x1111` and `compute == 0x1111`.
- `selection_later_note_replaces`: `note(0x1111, true, 6, 5)` then
  `note(0x2222, true, 7, 5)` replaces both heaps with `0x2222`; a
  note selecting neither side (`note(0x3333, false, 5, 5)`) keeps
  both, and an oversized CPU-only note (`note(0x4444, false, 8, 5)`)
  replaces `graphics` only.

## ComputeTables

A fresh object has `signature() == nullptr`, empty slots `0..15`,
and `out_of_range_count() == 0`. Valid sets keep their tables; a
refused set leaves the valid slots alone and is counted.

- `tables_initial_empty`: a fresh object has no signature, all 16
  slots empty, a refusal count of 0, and `max_parameters == 16`.
- `tables_set_table_ends`: `set_table(0, {0x1000, 0x40})` and
  `set_table(15, {0xf000, 0xf0})` succeed and keep their tables,
  while slots 1 and 14 stay empty and the refusal count stays 0.
- `tables_set_table_middle_overwrite`: `set_table(7, {0x7000,
  0x70})` keeps its table, and a second `set_table(7, {0x7777,
  0x77})` replaces it, leaving slots 0 and 15 empty.
- `tables_same_signature_keeps_tables`: with signature `kSigA` and
  tables at slots 0, 7 and 15, `set_signature(kSigA)` again keeps
  every table, the signature, and a refusal count of 0.
- `tables_null_signature_when_unset_keeps_tables`: with no
  signature set and tables at slots 0 and 15,
  `set_signature(nullptr)` keeps both tables and the null
  signature.
- `tables_signature_change_clears`: with signature `kSigA`, tables
  at 0, 7 and 15, and one refused `set_table(16)` (count 1),
  `set_signature(kSigB)` clears all 16 slots, the active signature
  becomes `kSigB`, and the refusal count stays 1.
- `tables_null_signature_from_set_clears`: with signature `kSigA`
  and tables filled, `set_signature(nullptr)` clears all 16 slots
  and the signature becomes `nullptr`.
- `tables_same_heap_keeps_tables`: with view heap `0x5000` and
  tables filled, `set_view_heap(0x5000)` again keeps every table
  and the signature `kSigA`.
- `tables_heap_change_clears`: with view heap `0x5000`, tables
  filled, and one refused `set_table(16)` (count 1),
  `set_view_heap(0x6000)` clears all 16 slots, keeps the active
  signature `kSigA`, and keeps the refusal count at 1.
- `tables_set_table_bounds`: `set_table(16, ...)` and
  `set_table(UINT_MAX, ...)` both return false and raise
  `out_of_range_count()` to 2; `table(16)` and `table(UINT_MAX)`
  return `{0, 0}`; slot 0 stays empty; and `set_table(15, ...)`
  still succeeds afterwards without changing the count.
- `tables_out_of_range_count_preserved`: with tables filled,
  refused sets at 16 and 17 raise the count to 2, a signature
  change to `kSigB` clears the tables but keeps the count at 2,
  and a later refused `set_table(UINT_MAX)` raises it to 3.

## Mutation controls

[`tests/cmake/list_compute_root_unit.cmake`](../../tests/cmake/list_compute_root_unit.cmake)
registers one CTest test per case plus `list_compute_root_unit_all`,
and six `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`src/startup_stubs/list_compute_root.h` with one guard dropped (the
fragment fails configure if the anchor is gone), and runs the case
that guard must catch. The edits keep the header compiling, so a
control fails because the result is wrong, not because the build
fails.

- `list_compute_root_unit_heap_strict_gt_mut`: the graphics bound
  admits `logical == desktop`; `selection_equal_counts` then sees
  the wrapper taken for graphics at `5 == 5`.
- `list_compute_root_unit_compute_shader_visible_mut`: the compute
  heap is selected unconditionally;
  `selection_shader_visible_false_keeps_compute` then sees a
  CPU-only note overwrite the compute heap. The replacement keeps
  `shader_visible` referenced via `(void)shader_visible`, so the
  mutant still compiles under `-Werror=unused-parameter`.
- `list_compute_root_unit_sig_change_clear_mut`: a different
  signature no longer clears the tables;
  `tables_signature_change_clears` then sees the old tables survive
  the change. The replacement keeps `signature_` referenced via
  `(void)signature_`, so the mutant still compiles.
- `list_compute_root_unit_heap_change_clear_mut`: a different view
  heap no longer clears the tables; `tables_heap_change_clears`
  then sees the old tables survive the change. The replacement
  keeps `view_heap_` referenced via `(void)view_heap_`, so the
  mutant still compiles.
- `list_compute_root_unit_param_upper_bound_mut`: the parameter
  bound is tightened by one, so the last valid parameter is
  refused; `tables_set_table_ends` then sees `set_table(15)` fail.
  Loosening the bound instead would let `set_table(16)` write one
  table past the 16-entry array, tripping the stack protector and
  aborting the control instead of failing it by value (CTest does
  not invert a subprocess abort for `WILL_FAIL`), so the bound is
  mutated from the valid side.
- `list_compute_root_unit_out_of_range_counter_mut`: out-of-range
  sets are no longer counted;
  `tables_out_of_range_count_preserved` then sees the count stay 0
  instead of reaching 2 and then 3. The replacement keeps
  `out_of_range_` referenced via `(void)out_of_range_`, so the
  mutant still compiles under `-Werror=unused-variable`.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/list_compute_root_unit_meta_check.py
PASS: list_compute_root_unit: 20 cases, 6/6 mutations killed (g++)
```

Scratch CMake + CTest (standalone configure of the fragment,
via symlinked `src`/`tests`; the full configure needs DXC,
unavailable on Linux):

```text
ctest --test-dir /tmp/lcr-scratch/build --no-tests=error -R '^list_compute_root_unit'
100% tests passed, 0 tests failed out of 27
```

That is 20 per-case tests, `list_compute_root_unit_all`, and the
6 `WILL_FAIL TRUE` mutation controls. `form_coverage_check.py`
passes, `docs_links_check.py` passes (208 files, 802 links),
`bidi_controls_check.py` passes (2827 files), and
`git diff --check` is clean. The full `python-linux` suite
(`tools/run_checks_parallel.py`, from the CI workflow) passes:

```text
all 299 checks passed
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^list_compute_root_unit' -V
```
