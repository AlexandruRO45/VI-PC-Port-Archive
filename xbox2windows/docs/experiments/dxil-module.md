# Unit and mutation tests for DxilModule

`x2w::DxilModule` in [`src/dxil_module.h`](../../src/dxil_module.h)
builds DXIL text: resource handles, descriptor-heap and sampler-heap
handles, loop-dependency propagation, compute entry properties and
graphics signatures with the ViewID bit matrix. The source itself is
unchanged by this change; only tests are added. The existing
`tests/dxil_module_invoke_*` coverage of `DxilModule::invoke()` is
untouched.

[`tests/dxil_module_check.cpp`](../../tests/dxil_module_check.cpp)
includes only `dxil_module.h` and exercises a fresh `DxilModule` per
case. No GPU, no device and no dxc.exe is needed: the check is
portable C++17 and header-only against `src`. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, a valid case pins
the exact handle name or the exact substring the header emits, and a
refusal case pins the exact exception message.
[`tests/dxil_module_meta_check.py`](../../tests/dxil_module_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux, and compiles each of the five CMake
mutation copies the same way.

## Resource handles

`handle(Resource r, offset)` names a static handle `%h<cls>_<reg>`
with `_s<space>` appended for a non-zero space, deduplicates it in
`static_handles` when `offset` is empty, and emits the
`createHandleFromBinding` (opcode 217) and `annotateHandle`
(opcode 216) calls into `setup` for a static handle or into `body`
for an indexed one. The ResBind upper register is
`reg + count - 1`, and the resource properties word is
`bytes` for `cls == 2` (a cbuffer) and
`component + width * 256` otherwise; the kind word adds `4096`
for `cls == 1` (a UAV) and `32768` for a comparison resource. A
second declaration of the same `(cls, reg, space)` with a different
`kind`, `width`, `component`, `bytes`, `count` or `comparison`
throws `std::logic_error("incompatible DXIL binding declarations")`.

- `handle_sorting`: five resources added out of order finish with
  their `%res<cls>_<reg>` type lines sorted by `(cls, space, reg)`.
- `handle_dedup_static`: the same resource handled twice returns
  `%h0_3` both times and `createHandleFromBinding` appears once
  in `setup`.
- `handle_distinct_spaces`: the same `(cls, reg)` in spaces 0
  and 2 returns `%h0_3` and `%h0_3_s2`.
- `handle_offset_reg_nonzero`: `reg` 3 with offset `%t0` emits
  `%t0 = add i32 3, %t0` into `body` and returns `%indexed1`
  with `i1 true` in the binding call.
- `handle_offset_reg_zero`: `reg` 0 with offset `%t0` uses the
  offset directly as the index (no `add i32` in `body`) and
  returns `%indexed0`.
- `handle_offset_track_inputs`: with `track_inputs` and
  `loop_dependencies` set, the indexed handle inherits the index
  mask bit 3 and `consumers[%t1]` lists it.
- `handle_cbuffer_props`: a cbuffer (`cls` 2, `bytes` 64) is
  annotated `ResourceProperties { i32 5, i32 64 }`.
- `handle_component_width_props`: `component` 3, `width` 2 gives
  props `3 + 2 * 256 = 515`, annotated
  `ResourceProperties { i32 7, i32 515 }`.
- `handle_uav_4096`: a UAV (`cls` 1, kind 11) is annotated
  `ResourceProperties { i32 4107, i32 256 }` (11 + 4096).
- `handle_comparison_32768`: a comparison resource (kind 2) is
  annotated `ResourceProperties { i32 32770, i32 256 }`
  (2 + 32768).
- `handle_mismatch_kind`, `handle_mismatch_width`,
  `handle_mismatch_component`, `handle_mismatch_bytes`,
  `handle_mismatch_count`, `handle_mismatch_comparison`: each
  changes exactly one field of a repeated declaration and
  expects the exact `incompatible DXIL binding declarations`
  `std::logic_error`.
- `handle_same_reg_diff_cls`: the same register in classes 0
  and 1 returns `%h0_3` and `%h1_3` without throwing.
- `handle_count_range`: a resource with `reg` 5 and `count` 3
  binds `ResBind { i32 5, i32 7, i32 0, i8 0 }`.

## Heap handles

`heap_handle()` sets `heap_used = true` and emits
`createHandleFromHeap` (opcode 218, `i1 false`) plus
`annotateHandle`, adding `4096` to the kind for a UAV.
`sampler_heap_handle()` emits the same opcode with
`i1 true, i1 false` and annotates kind 14 with props 0.

- `heap_handle_basic`: `heap_handle("3", 11, 0)` returns
  `%heap0`, sets `heap_used`, and emits
  `createHandleFromHeap(i32 218, i32 3, i1 false, i1 true)` with
  `ResourceProperties { i32 11, i32 0 }`.
- `heap_handle_uav_nonuniform_false`: a UAV heap handle with
  `nonuniform` false emits `i1 false, i1 false` and annotates
  `ResourceProperties { i32 4098, i32 7 }` (2 + 4096).
- `heap_handle_track_inputs`: with `track_inputs` and
  `loop_dependencies` set, the heap handle inherits the index
  mask bit 7 and `consumers[%idx]` lists it.
- `heap_handle_annotate_even_empty_resources`: with no
  resources declared, `finish_compute()` still emits the
  `createHandleFromHeap` and `annotateHandle` declarations and
  no `!dx.resources` metadata.
- `sampler_heap_handle`: `sampler_heap_handle("5")` returns
  `%heap0` and emits
  `createHandleFromHeap(i32 218, i32 5, i1 true, i1 false)` with
  `ResourceProperties { i32 14, i32 0 }`.

## Loop dependencies

`value()` records, when `track_inputs` is set, which input-mask
bits each `%t` value depends on and, when `loop_dependencies` is
also set, a `consumers` edge from each `%t`/`%p`/`%indexed`
operand to the new value. `finish_loop_dependencies()` drains a
worklist until `(mask & ~dest).none()` for every edge, so a
cyclic graph converges instead of looping, and then folds each
`output_values` entry into `output_dependencies`, including the
rasterizer bit 128.

- `loop_dependencies_cyclic_multihop`: `%t0` (bit 0) feeds
  `%t1` feeds `%t2` feeds `%t0`; after finishing, all three
  hold bit 0, and a second finish leaves them converged.
- `loop_dependencies_rasterizer_bit`: a value depending on input
  bit 128 listed in `output_values[2]` lands bit 128, and only
  bit 128, in `output_dependencies[2]`.
- `loop_dependencies_merge_two_sources`: `%a` (bit 0) and `%b`
  (bit 1) both feed `%c`, which ends holding both bits.
- `loop_dependencies_value_consumers`: `%t1` built from `%t0`
  inherits bit 4 and `consumers[%t0]` lists `%t1`.

## finish_compute

`finish_compute(x, y, z, stage)` sorts the resources, emits the
`%res` types and `!dx.resources` metadata, and always emits
`!llvm.ident = !{!0}` with `!0 = !{!"x2w"}` (the identifier DXC's
validator dereferences without a null check). The shader-flags
word is `features | (uses_wave ? 524288 : 0) |
(uav_slots > 8 ? 0x8000 : 0)`, where each UAV resource contributes
`(min)(count, 9u)` slots. The validator minor defaults to 6
(`validator_minor`); the compute properties carry the
`i32 4` entry with the `(x, y, z)` size and the `i32 32` wave
size, the mesh properties carry `mesh_vertices` and
`mesh_primitives`, and the geometry properties carry
`i32 3, i32 6, i32 1, i32 5, i32 1`.

- `finish_uav_8_clear`: eight single-slot UAVs leave the
  `0x8000` flag clear (no `i64 32768` in the module).
- `finish_uav_9_set`: nine single-slot UAVs set the flag
  (`i32 0, i64 32768, i32 4, `).
- `finish_uav_single_range_count9`: one UAV range with
  `count` 9 sets the flag.
- `finish_uav_count_clamped`: one UAV range with `count` 12
  still sets the flag, pinning the `(min)(count, 9u)` clamp.
- `finish_uses_wave`: `uses_wave` sets flag bit 524288
  (`i32 0, i64 524288, i32 4, `).
- `finish_features`: `features` 7 lands as
  `i32 0, i64 7, i32 4, `.
- `finish_validator_minor`: `validator_minor` 8 emits
  `i32 1, i32 8` while the version stays `i32 1, i32 6`.
- `finish_llvm_ident`: the module contains
  `!llvm.ident = !{!0}` and `!0 = !{!"x2w"}`.
- `finish_compute_properties`: `finish_compute(2, 3, 4)`
  emits `!3 = !{i32 2, i32 3, i32 4}` and `!4 = !{i32 32}`.
- `finish_mesh_properties`: stage `ms` with
  `mesh_vertices` 7 and `mesh_primitives` 3 emits
  `i32 7, i32 3, i32 2, i32 0`, `!5 = !{i32 9, !4}` and the
  trailing-zero ViewID matrix `[3 x i32] [i32 0, i32 0, i32 0]`.
- `finish_gs_properties`: stage `gs` emits
  `i32 3, i32 6, i32 1, i32 5, i32 1`.

## Graphics signatures and the ViewID matrix

For a non-compute stage, each signature row is validated and the
ViewID matrix is `[in_count, out_count]` followed by one word
per input per stride word, where the stride is
`(out_count + 31) / 32` and bit `output % 32` of word
`2 + i * stride + output / 32` is set when input `i` feeds
output `output`. A row of `UINT_MAX` is emitted as `-1` for
both row and first and does not increment the scalar count;
`used == 0` emits `null` where a non-zero `used` emits
`i32 3, i32 <used>`. Stage `gs` appends 3 trailing zeros and
stage `ms` appends 1 trailing zero. Every invalid row throws
`std::runtime_error("invalid graphics signature")`: an empty
name, an invalid identifier character, `row >= 32` except
`UINT_MAX`, `width == 0`, or `first + width > 4`.

- `signature_row_uint_max`: a `UINT_MAX` row emits
  `i32 -1, i8 -1` and the matrix stays
  `[2 x i32] [i32 0, i32 0]`.
- `signature_used_zero_vs_nonzero`: `used` 0 emits `i8 0, null`
  and `used` 3 emits `i32 3, i32 3`.
- `signature_multiword_stride`: one input and one output with
  `out_count` 40 gives stride 2, and outputs 0 and 33 set bits
  in words 2 and 3: `[4 x i32] [i32 1, i32 40, i32 1, i32 2]`.
- `signature_gs_trailing`: stage `gs` gives
  `[6 x i32] [i32 1, i32 1, i32 0, i32 0, i32 0, i32 0]`.
- `signature_ms_trailing`: stage `ms` gives
  `[4 x i32] [i32 1, i32 1, i32 0, i32 0]`.
- `signature_viewid_bit`: output 0 fed by input 0 gives
  `[3 x i32] [i32 1, i32 1, i32 1]`.
- `refuse_signature_empty_name`: an empty name throws
  `invalid graphics signature`.
- `refuse_signature_invalid_char`: the name `a-b` throws
  `invalid graphics signature`.
- `refuse_signature_row_32`: `row` 32 throws
  `invalid graphics signature`.
- `refuse_signature_width_zero`: `width` 0 throws
  `invalid graphics signature`.
- `refuse_signature_first_width_overflow`: `first` 3 with
  `width` 2 throws `invalid graphics signature`.

## Mutation controls

[`tests/cmake/dxil_module.cmake`](../../tests/cmake/dxil_module.cmake)
registers one CTest test per case plus `dxil_module_all`,
and five `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each
control builds the same check against a configure-time copy of
`src/dxil_module.h` with one guard dropped (the fragment
fails configure if the anchor is gone), and runs the case that
guard must catch. The edits keep the header compiling, so a
control fails because the emitted text is wrong, not because
the build fails.

- `dxil_module_props_cbuffer_mut`: a cbuffer takes its props
  from `component + width * 256` instead of `bytes`;
  `handle_cbuffer_props` then expects 64 and gets 257.
- `dxil_module_uav_4096_mut`: a UAV handle no longer adds 4096
  to the kind; `handle_uav_4096` then expects 4107 and gets 11.
- `dxil_module_loop_merge_mut`: loop-dependency propagation
  overwrites the destination mask instead of merging into it;
  `loop_dependencies_merge_two_sources` then expects `%c` to
  hold bits 0 and 1 and finds only bit 1.
- `dxil_module_uav_min_mut`: the UAV slot count clamps at 8
  instead of 9; `finish_uav_single_range_count9` then expects
  the `0x8000` flag and finds it clear.
- `dxil_module_signature_row_mut`: a signature row of exactly
  32 is accepted instead of refused;
  `refuse_signature_row_32` then expects
  `invalid graphics signature` and gets a module.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/dxil_module_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^dxil_module' -V
```
