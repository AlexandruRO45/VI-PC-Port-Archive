# Compute builder gate: reuse the fixture for the mutation controls

`x2w_startup::is_compute_builder_module` and
`x2w_startup::BuilderGateState` in
[`src/startup_stubs/compute_builder_gate.h`](../../src/startup_stubs/compute_builder_gate.h)
are the opt-in all-or-none gate for the console BVH
builder's compute pipeline set: a builder pipeline is a
compute pipeline created through device slot 62 whose
caller module is `XboxBvhBuilder.dll`, and a builder
Dispatch is allowed only while every tracked builder
pipeline has a real desktop pipeline state. The runtime
behaviour of the gate is described in
[`startup-compute-builder-gate.md`](startup-compute-builder-gate.md);
this note covers only the fixture reuse and the mutation
controls. The source itself is unchanged by this change;
only tests are added.

## Reuse instead of a duplicate suite

PR #3871 first added a second suite as the
`compute_builder_gate_unit` files. Review pointed out that
[`tests/startup_compute_builder_gate_check.cpp`](../../tests/startup_compute_builder_gate_check.cpp)
already checks the bare module name, case-insensitivity,
both slashes, prefix/suffix rejection, the disabled gate,
the all-real allow, one missing pipeline refusing until
`note_pso` fills it, a repeated creation, the
`note_failed` latch, and the full-table capacity latch,
and its assertions already catch four of the six
mutations below, so the duplicate suite is removed in full
(the five `compute_builder_gate_unit` files are gone) and
the fixture carries the mutation controls instead. That
keeps one suite for future gate changes.

No change to the fixture's shape was needed to make it
usable as the mutation runner: it already includes the
header through the `src` include directory
(`startup_stubs/compute_builder_gate.h`), so a mutated
copy placed earlier on the include path replaces the real
header, and every mismatch already prints a `FAIL` line
and exits non-zero, so each control runs the whole check
with no arguments and fails loudly without a `--case`
filter. The fixture only gained the assertions the
duplicate suite had and it lacked, listed below.

One assertion the duplicate suite planned cannot be added
as specified: `is_compute_builder_module(nullptr)` does
not compile, let alone return false. The module takes its
path by `std::wstring_view`, whose pointer constructor is
nonnull, so passing `nullptr` is undefined behaviour;
`g++ -std=c++17 -O2 -Werror` rejects the call with
`-Werror=nonnull`, and at runtime it would read through a
null pointer in `wcslen`. The fixture instead pins the
closest well-defined equivalent, the default-constructed
empty view, which has no basename; the empty path itself
was already covered.

## Added assertions

- Module names: a mixed-slash path
  (`C:\Games/Sub\XboxBvhBuilder.dll`) and a UNC path
  (`\\server\share\XboxBvhBuilder.dll`) match, a too-short
  name (`bvh.dll`) is rejected, and a default-constructed
  `std::wstring_view` has no basename.
- Repeated toggle: repeating a tracked pipeline as missing
  drops `with_pso()` back down (`else --with_pso_;`) and
  the set refuses again, repeating it as real restores
  `with_pso()` and the set allows again, and a repeated
  `note_pso` of an already-real pipeline leaves
  `with_pso()` unchanged.
- `missing_at`: on a partial set (one missing, one real,
  one missing entry), a missing entry yields its pointer,
  a real entry yields `nullptr`, index `== tracked` yields
  `nullptr`, and a runtime-derived out-of-range index
  (`tracked() + 1`) yields `nullptr`; after `note_pso`
  fills the first entry it stops being reported, while the
  other missing entry stays. No constant far index is
  asserted: it trips `-Werror=array-bounds` at `-O2` when
  the call is inlined, even though `missing_at`
  short-circuits before indexing.
- `builder_gate_reason`: the four decisions map exactly to
  `unchanged`, `allow`,
  `not every builder pipeline has a desktop pipeline` and
  `the builder is off for the rest of the run`, and an
  invalid cast value maps to the default `"unknown"`.

The rest of the fixture is unchanged: the module
prefix/suffix rejections, the disabled gate, the all-real
allow, the non-builder pipeline ignored, one missing
pipeline refusing until `note_pso` fills it, the repeated
creation, the `note_failed` latch with its first reason
kept, and the full-table capacity latch.

## Mutation controls

[`tests/cmake/startup_compute_builder_gate.cmake`](../../tests/cmake/startup_compute_builder_gate.cmake)
keeps the existing targets and tests intact
(`startup_compute_builder_gate`,
`startup_builder_module`,
`startup_compute_builder_gate_runtime`,
`startup_compute_builder_gate_request_warp`) and registers
six `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`.
Each control builds the same fixture `.cpp` against a
configure-time copy of
`src/startup_stubs/compute_builder_gate.h` with one guard
dropped or weakened (the fragment fails configure if the
anchor is gone), and runs the whole fixture with no
arguments, which that guard must catch. The edits keep the
header compiling, so a control fails because the result is
wrong, not because the build fails.

- `startup_compute_builder_gate_module_size_guard_mut`: the
  module size guard only rejects shorter basenames
  (`base.size() != expected_size` becomes
  `base.size() < expected_size`), so a longer basename
  starting with the builder name is admitted; the fixture
  then accepts `XboxBvhBuilder.dll.bak`.
- `startup_compute_builder_gate_module_case_fold_mut`: the
  case fold of the input letter is dropped, so an
  upper-case module name no longer matches the folded
  expected name; the fixture then rejects the bare
  `XboxBvhBuilder.dll` and every cased variant.
- `startup_compute_builder_gate_toggle_decrement_mut`: the
  `with_pso` decrement on toggling a repeated pipeline
  back to missing is dropped; the fixture then keeps
  `with_pso` at 3 after the toggle back to missing and the
  set allows instead of refusing.
- `startup_compute_builder_gate_capacity_latch_mut`: the
  capacity latch no longer latches the gate off, so the
  65th pipeline is refused but the gate reports itself
  as still on with no reason; the fixture then sees
  `off() == false` and a null reason.
- `startup_compute_builder_gate_note_pso_real_mut`:
  `note_pso` no longer marks the entry real, so the
  pipeline stays missing while `with_pso` still counts it;
  the fixture then sees `missing_at(0)` still return the
  pipeline after filling it.
- `startup_compute_builder_gate_decide_allow_mut`: `decide`
  allows any non-empty tracked set, so a set with a
  missing pipeline is allowed; the fixture then sees
  `allow` for one missing pipeline instead of
  `refuse_missing`.

## Verification

[`tests/startup_compute_builder_gate_meta_check.py`](../../tests/startup_compute_builder_gate_meta_check.py)
audits the contract, compiles and runs the real fixture with
`g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror` on Linux (or
`cl` with `/W4` on a host without `g++`), and compiles each of
the six CMake mutation copies the same way, expecting 6/6
mutations killed.

Linux (this host, `g++ -std=c++17`):

```text
./out/pe-env/bin/python -B tests/startup_compute_builder_gate_meta_check.py
PASS: startup_compute_builder_gate: 132 cases, 6/6 mutations killed (g++)
./out/pe-env/bin/python -B tests/form_coverage_check.py
form coverage checks passed
./out/pe-env/bin/python -B tests/docs_links_check.py
Checked 251 Markdown files and 954 links.
./out/pe-env/bin/python -B tests/bidi_controls_check.py
Checked 2988 tracked source, script and build/CI files: no bidirectional controls.
```

CMake fragment smoke test in a scratch layout
(configure + build + CTest): 7/7
(`startup_compute_builder_gate` + 6 `WILL_FAIL` controls).
`git diff --check` clean; `git merge-tree` against
`origin/main` exits 0.

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^startup_compute_builder_gate' -V
```
