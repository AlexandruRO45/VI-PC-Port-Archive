# Refusal and mutation tests for gfx1013_rect_geometry

`x2w::native_rectangle_geometry(outputs, pixel_inputs)` in
[`src/gfx1013_rect_geometry.cpp`](../../src/gfx1013_rect_geometry.cpp)
expands a three-vertex rectangle into a geometry stage. It
loads the position and the other stage outputs for three
vertices, guards the draw on a positive `w`, finite
coordinates and a rectangle corner, derives the fourth corner
as `(a + b) - p0`, and emits two triangles with
`emitStream`/`cutStream` through
`finish_compute(0, 0, 0, "gs")`. The source itself is unchanged
by this change; only tests are added.

[`tests/gfx1013_rect_geometry_check.cpp`](../../tests/gfx1013_rect_geometry_check.cpp)
calls `native_rectangle_geometry()` directly on synthetic
stage linkages. No GPU, no device and no dxc.exe is needed:
the check is portable C++17 and links only
`src/gfx1013_rect_geometry.cpp` (plus the header-only
`DxilModule` in `src/dxil_module.h`). Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, a valid case
pins structural invariants of the emitted DXIL text, and a
refusal case pins the exact `UnsupportedComputeShader` message.
[`tests/gfx1013_rect_geometry_meta_check.py`](../../tests/gfx1013_rect_geometry_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux, and compiles each of the five CMake
mutation copies the same way.

## Stage linkage

A `GraphicsLinkage` is `name, index, row, first, width,
component, used, kind, interpolation` (see
`src/gfx1013_compute_native.h`). Kind 3 is the position and
must be a complete `float4`: component 9, first 0, used 15,
width 4, exactly once. Kinds 0, 6 and 7 are the other accepted
stage interfaces. A channel is flat when it is not the
position and either its component is not 9 or the matching
pixel input (same name and index) has interpolation 1; a flat
channel loads only vertex 0 and is never rotated into a
fourth corner. Channels load per `used` bit, so a sparse
`used` mask skips columns and a nonzero `first` shifts the
scalar (`row * 4 + first + column`) the dependency matrix
names.

The position loads are `%t0`..`%t11` (4 columns x 3
vertices) when the position is the first output, so the
`w` guard reads `fcmp ogt float %t9, 0.000000e+00` and the
`w` equalities read `fcmp oeq float %t9, %t10` and
`fcmp oeq float %t9, %t11`. The `viewIdState` matrix in the
finished module names the output dependencies: every output
depends on the four position scalars (the guard) plus its own
scalar.

## Valid cases

- `valid_position_only`: the position alone. 12
  `loadInput.f32` calls, 16 `isSpecialFloat.f32` calls (12
  position coordinates plus one fourth-corner guard per
  channel), 24 `storeOutput.f32` calls, 24 `select i1`
  (the fourth-corner rotation), 14 `fcmp oeq float`, 6
  `fcmp one float`, 7 `fcmp ogt float`, 3 `fcmp ole float`,
  3 occurrences of `0x3EB0C6F7A0000000`, 3 `xor i1`, and
  the dependency matrix
  `[9 x i32] [i32 4, i32 4, i32 15, i32 15, i32 15, i32 15,
  i32 0, i32 0, i32 0]`.
- `valid_position_and_color`: position plus a `float4`
  colour (kind 0). 24 loads, 48 stores, 48 selects, and the
  matrix
  `[13 x i32] [i32 8, i32 8, i32 255, i32 255, i32 255,
  i32 255, i32 16, i32 32, i32 64, i32 128, i32 0, i32 0,
  i32 0]`. The `isSpecialFloat` count stays 16: the colour
  fourth corners are computed but only the position fourth
  corners are finiteness-guarded, so a guard applied to every
  channel would read 20.
- `valid_axis_corners`: position plus colour, pinning the
  axis corner test: 14 `fcmp oeq float` and 6
  `fcmp one float` (4 axis equalities and 2 distinctness
  tests per corner, 3 corners), plus the `w` guard and the
  two `w` equalities.
- `valid_rotated_corners`: position plus colour, pinning the
  right-angle corner test: 7 `fcmp ogt float` (the `w`
  guard plus the diagonal-longer-than-both-sides test per
  corner), 3 `fcmp ole float`, 3 occurrences of the
  `0x3EB0C6F7A0000000` limit (the binary32 spelling of
  1e-6 of `|p - a|^2 |p - b|^2`), and 3 `xor i1` (the
  geometric corner only applies when no axis corner
  matched).
- `valid_flat_interpolation`: position plus colour whose
  matching pixel input has interpolation 1. The colour is
  flat: 16 loads in total (12 position plus 4 colour, one
  vertex), no `v=1`/`v=2` load for input 1, the output
  signature row carries interpolation 1 (exactly one
  signature line holds both `"COLOR"` and `, i8 1, `), and
  every one of the 6 stores reuses the vertex-0 value
  (`%t12` for column 0, `%t15` for column 3, 6 stores
  each). Flat channels are never rotated, so only the
  position channels select (24).
- `valid_flat_integer_component`: position plus a kind 6
  `TEXCOORD` with component 0 and width 2. Component 0 is
  flat with no matching pixel input at all: 2
  `loadInput.i32` calls (vertex 0 only), 12
  `storeOutput.i32` calls, 24 `storeOutput.f32` calls,
  and the matrix
  `[11 x i32] [i32 6, i32 6, i32 63, i32 63, i32 63,
  i32 63, i32 16, i32 32, i32 0, i32 0, i32 0]`.
- `valid_sparse_used_first_offset`: position plus a kind 7
  `TEXCOORD` with first 1, width 3 and used `0b101`. Only
  columns 0 and 2 load (`i8 0` and `i8 2`, three vertices
  each; `i8 1` and `i8 3` never load), at scalars 5 and 7
  (`row * 4 + first + column`), 18 loads, 36 stores, 36
  selects, and the matrix
  `[13 x i32] [i32 8, i32 8, i32 175, i32 175, i32 175,
  i32 175, i32 0, i32 32, i32 0, i32 128, i32 0, i32 0,
  i32 0]` (inputs 0..3 see outputs 0..3, 5 and 7, 175;
  input 5 sees output 5, 32; input 7 sees output 7, 128).
- `valid_stream_and_finish`: the position alone, pinning
  the stream markers and the finish: 6 `emitStream` calls,
  2 `cutStream` calls (after the third and sixth
  `emitStream`), `br i1`, `label %draw`, `label %done`,
  `ret void`, the gs shader model `"gs", i32 6, i32 6`,
  the gs entry properties
  `i32 3, i32 6, i32 1, i32 5, i32 1`, and the
  `dxil-ms-dx` target triple.

Every valid case also checks the `gs` tail (the target
triple, the gs shader model and entry properties, the
draw/done branch, 6 `emitStream` and 2 `cutStream` calls).

## Refusals

Each refusal pins its exact error message:

- `refuse_numeric_barycentrics`: a pixel input with kind 28
  throws `numeric barycentrics on an expanded rectangle`.
- `refuse_interface_bad_kind`: a non-position linkage with
  kind 1 throws `unsupported rectangle stage interface`.
- `refuse_interface_row`: a linkage with row 32 throws
  `unsupported rectangle stage interface`.
- `refuse_interface_zero_width`: a linkage with width 0
  throws `unsupported rectangle stage interface`.
- `refuse_interface_first_width`: a linkage with first 3
  and width 2 (first + width 5) throws
  `unsupported rectangle stage interface`.
- `refuse_position_duplicate`: a second complete position
  throws `rectangle requires a complete float4 position`.
- `refuse_position_component`: a position with component 0
  throws `rectangle requires a complete float4 position`.
- `refuse_position_first`: a position with first 1 and width
  3 throws `rectangle requires a complete float4 position`.
- `refuse_position_used`: a position with used 7 throws
  `rectangle requires a complete float4 position`.
- `refuse_position_width`: a position with width 3 throws
  `rectangle requires a complete float4 position`.
- `refuse_missing_position`: a colour-only stage (no kind 3
  linkage) throws `rectangle requires a position`.

## Mutation controls

[`tests/cmake/gfx1013_rect_geometry.cmake`](../../tests/cmake/gfx1013_rect_geometry.cmake)
registers one CTest test per case plus
`gfx1013_rect_geometry_all`, and five `WILL_FAIL TRUE`
controls, mirroring `era_gpu_alias_open_base_control` in
`CMakeLists.txt`. Each control builds the same check against a
configure-time copy of `src/gfx1013_rect_geometry.cpp` with one
guard dropped (the fragment fails configure if the anchor is
gone), and runs the case that guard must catch. The edits keep
the translator compiling, so a control fails because the
translation is wrong, not because the build fails.

- `gfx1013_rect_geometry_barycentrics_mut`: drops the
  `kind == 28` any-of test;
  `refuse_numeric_barycentrics` then accepts the pixel
  input instead of refusing.
- `gfx1013_rect_geometry_interface_mut`: drops the
  `row >= 32 || !width || first + width > 4 || (kind not in
  0, 6, 7)` test; `refuse_interface_bad_kind` then accepts
  the kind 1 linkage instead of refusing.
- `gfx1013_rect_geometry_position_mut`: drops the
  complete-position test; `refuse_position_used` then
  accepts a position with used 7 instead of refusing.
- `gfx1013_rect_geometry_missing_position_mut`: drops the
  `!has_position` test; `refuse_missing_position` then
  accepts a colour-only stage instead of refusing.
- `gfx1013_rect_geometry_flat_mut`: drops the flat-promotion
  test; `valid_flat_interpolation` then loads all three
  vertices for the colour channel (24 loads instead of 16)
  and fails on its load counts.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/gfx1013_rect_geometry_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^gfx1013_rect_geometry' -V
```
