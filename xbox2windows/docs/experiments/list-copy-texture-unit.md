# Unit, boundary, and mutation tests for list_copy_texture checks

`x2w_list_copy_texture` argument checks in
[`src/startup_stubs/list_copy_texture.h`](../../src/startup_stubs/list_copy_texture.h)
are the checks for command list slot 16, `CopyTextureRegion`.
`decode_subresource()` splits a subresource index by the
desktop's math (`index = mip + slice * mips + plane * mips *
array_size`) and refuses an index outside `mips * array_size *
planes` or a zero count. `checked_mul()` / `checked_add()`
report overflow instead of wrapping. `footprint_end()` gives
the bytes a footprint reaches for a `w x h x d` copy (the last
row is not padded; slices are as tall as the footprint, not the
copy) with every multiply and add checked. `check()` refuses a
copy the desktop runtime would reject with a named `Verdict`,
and `name()` spells each `Verdict`. The source itself is
unchanged by this change; only tests are added. The existing
`tests/startup_list_copy_texture_check.cpp` and `CMakeLists.txt`
are untouched, and the new check uses the disjoint
`list_copy_texture_unit` prefix so test names do not collide
with `startup_list_copy_texture`.

[`tests/list_copy_texture_unit_check.cpp`](../../tests/list_copy_texture_unit_check.cpp)
includes only `startup_stubs/list_copy_texture.h` and exercises
the header directly. No GPU, no device and no title data is
needed: the check is portable C++17 and header-only against
`src`, pure in-memory, with no temp files and no lambdas
capturing constants (the format values are namespace-scope
`constexpr`). Every mismatch prints `FAIL: <case>: ...` to
stderr and exits non-zero, and a valid case pins the exact
returned index, end byte, or verdict.
[`tests/list_copy_texture_unit_meta_check.py`](../../tests/list_copy_texture_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux (or `cl` where `g++` is absent; it
fails naming both compilers when neither is present), and
compiles each of the seven CMake mutation copies the same way.

## decode_subresource()

A subresource index names `mip + slice * mips + plane * mips *
array_size`. The split is by the desktop's math, so no mip,
slice or plane aliases another, and the first index past the
last subresource is refused rather than read as mip 0.

- `decode_zero_counts`: any zero count (`mips`, `array_size`,
  or `planes`) refuses even index 0, and all counts zero refuses
  index 5.
- `decode_index_at_total`: index 11 is the last index of
  `3 x 2 x 2` (mip 2, slice 1, plane 1); index 12 (equal to
  `per_plane * planes`), index 13, and a huge index are refused;
  index 11 is also the last index of `4 x 3 x 1`, and index 12
  is refused there.
- `decode_decomposition`: index 7 of `3 x 2 x 2` splits as mip 1,
  slice 0, plane 1; index 5 of `3 x 2 x 1` as mip 2, slice 1,
  plane 0; index 0 as (0, 0, 0); index 6 as (0, 0, 1); index 11
  as (2, 1, 1).

## checked_mul() / checked_add()

The overflow report is exact at the `UINT64_MAX` boundary: the
boundary value itself is representable, one more is not.

- `checked_mul_boundary`: `UINT64_MAX * 1` and `1 * UINT64_MAX`
  are exact; `0 * UINT64_MAX` is 0; `2 * (UINT64_MAX / 2)` is
  `UINT64_MAX - 1`; `2 * (UINT64_MAX / 2 + 1)`,
  `UINT64_MAX * UINT64_MAX`, and `UINT64_MAX * 2` overflow;
  `(2^32 - 1) * (2^32 - 1)` is `0xfffffffe00000001`.
- `checked_add_boundary`: `UINT64_MAX + 0`, `0 + UINT64_MAX`,
  and `(UINT64_MAX - 1) + 1` are exact;
  `UINT64_MAX + 1` and `1 + UINT64_MAX` overflow;
  `(UINT64_MAX / 2) + (UINT64_MAX / 2)` is `UINT64_MAX - 1`,
  and `(UINT64_MAX / 2 + 1) + (UINT64_MAX / 2 + 1)` overflows.

## footprint_end()

A footprint reach is measured from its offset: the last row is
not padded, a slice is as tall as the footprint, and every
multiply and add is checked, so no step wraps.

- `footprint_end_zero_dims`: any zero dimension (`w`, `h`, or
  `d`, or all three) is `End::ok` with the end equal to the
  offset (512).
- `footprint_end_last_row_unpadded`: a 16x16 RGBA8 copy on a
  256 pitch from offset 512 ends at 4416 (15 * 256 + 64 = 3904
  bytes); a 16x16x2 copy ends at 8512; a 1x1 copy at row 15 ends
  at 4356.
- `footprint_end_block_compressed`: a 6x6 block-compressed copy
  rounds up to 2x2 blocks of 8 bytes and ends at 272; a 2x2 or
  1x1 copy spans one 4x4 block and ends at 8; a 4x4 copy at
  `ox` 4 ends at 16.
- `footprint_end_slice_pitch`: a 1x1x2 copy of a 64-row
  footprint ends at 16388 (one 4-byte row plus one 64-row slice
  of 16384 bytes), as does a 1x1 copy at slice 1; a 1x1 copy at
  slice 0 ends at 4.
- `footprint_end_over_pitch`: a 128-texel row of 4 bytes is 512
  bytes on a 256 pitch (`End::over_pitch`, and the end is left
  untouched); a 16-texel row starting at x 60 is 240 + 64 = 304
  bytes (`End::over_pitch`); a row ending exactly at the pitch
  (192 + 64 = 256) is ok and ends at 256.
- `footprint_end_overflow`: a slice stride past `UINT64_MAX`
  (a `0xffffffff`-row footprint times `0xfffffffe` slices), an
  offset plus size past `UINT64_MAX` (offset `UINT64_MAX - 511`
  plus 516 bytes for a 1x3 copy), and a pitch times last row
  past `UINT64_MAX` (a `0xffffffff` pitch times a last row near
  2^33) are all `End::overflow`.

## name()

- `name_all_verdicts`: `name()` spells all 14 `Verdict` values
  exactly: `ok`, `buffer_to_buffer`, `bad_box`,
  `source_overflow`, `dest_overflow`, `bad_pitch`, `bad_offset`,
  `footprint_overflow`, `sample_mismatch`, `bad_alignment`,
  `bad_subresource`, `format_mismatch`, `partial_multisample`,
  `partial_depth_stencil`.

## check()

`check()` walks its refusals in a fixed order: both footprints
first, then a bad subresource on either side, then a sample
mismatch, then a format mismatch, then a bad box, then a source
overflow, then a block alignment (start, then end), then a
partial multisample / depth-stencil copy, then a destination
overflow, and finally each footprint side's pitch, offset, and
footprint reach. Each case below pins that order where it
matters.

- `check_ok`: a whole texture copy, a corner box, a 256-pitch
  footprint copy, the 2x2 / 1x1 / 6x6 block-compressed mip
  uploads, a footprint ending exactly at its size (512 + 3904
  = 4416), and a 1x1 copy at y 63 ending exactly at 16132.
- `check_buffer_to_buffer`: two footprints are
  `buffer_to_buffer`, even with a zero pitch (the verdict wins
  before any pitch or offset check).
- `check_bad_subresource`: subresource 11 of a 4-mip, 3-slice
  texture is ok; 12 is `bad_subresource` on the destination and
  on the source; `0xffffffff` is refused; a bad destination
  index wins over a sample mismatch; a zero plane count is
  refused.
- `check_sample_mismatch`: a 4x source against a 1x
  destination, 2x against 4x, and 4x to a buffer all mismatch,
  and a sample mismatch wins over a format mismatch.
- `check_format_mismatch`: R8G8B8A8 against B8G8R8A8, and a
  footprint naming BC1 against an RGBA8 texture, both mismatch,
  and a format mismatch wins over a bad box.
- `check_bad_box`: an empty box (`left == right`, `top ==
  bottom`, `front == back`), an inverted box, a zero-size
  texture with a null box, and an empty box winning over a
  source overflow.
- `check_source_overflow`: a box past the source width, height,
  or depth, and an 8-wide box on a 4x4 block-compressed source.
- `check_bad_alignment_start`: a block-compressed start of 6
  on x or y, and a box left or top of 2, all misalign; a
  whole-block inner box `{4, 8, 0, 12, 16, 1}` is ok.
- `check_bad_alignment_box_end`: a 2x2 box on a 2x2 mip and a
  6x6, 6x8, or 8x6 box on a 6x6 mip misalign at the end, while
  the same mips with a null box (the rounded 4x4 / 8x8 extent)
  and an 8x8 box on a 6x6 mip are ok.
- `check_partial_multisample`: a whole 4x subresource with a
  null box is ok, but an explicit full-size box, a non-zero x
  or z origin, a partial box, or an offset box are all
  `partial_multisample` (D3D12 requires a null source box even
  when an explicit box would cover the whole subresource).
- `check_partial_depth_stencil`: a whole depth subresource with
  a null box is ok, but an explicit full-size box, a non-zero x
  origin, or a partial box are all `partial_depth_stencil`; a
  multisampled depth side reports `partial_multisample`.
- `check_dest_overflow`: a destination origin past the width,
  height, or depth; a second block of a 2x2 mip; an 8x8
  footprint on a 1x1 mip; and a destination overflow winning
  over a bad pitch.
- `check_bad_pitch`: a 64-byte pitch, a zero pitch, a 255-byte
  pitch, and a 384-byte pitch are `bad_pitch`, while a 512-byte
  pitch is ok; a row wider than the pitch (a 128-texel row is
  512 bytes) and a source row starting at x 60 (240 + 64 = 304
  bytes) are `bad_pitch` through `End::over_pitch`.
- `check_bad_offset`: an offset of 256 or 1 is `bad_offset`,
  while 512 and 1536 are ok; a bad pitch wins over a bad offset.
- `check_footprint_overflow`: a buffer one byte short of the
  4416-byte end overflows while the exact fit is ok; a
  destination origin at y 63 overflows at 256 bytes and fits at
  16132; a source box origin at row 63 overflows; a 3D slice
  stride past the buffer overflows; a slice stride overflow
  past `UINT64_MAX` and an offset plus size wrap both overflow.

## Mutation controls

[`tests/cmake/list_copy_texture_unit.cmake`](../../tests/cmake/list_copy_texture_unit.cmake)
registers one CTest test per case plus `list_copy_texture_unit_all`,
and seven `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`src/startup_stubs/list_copy_texture.h` with one guard dropped (the
fragment fails configure if the anchor is gone), and runs the case
that guard must catch. The edits keep the header compiling, so a
control fails because the result is wrong, not because the build
fails. None of the replacements uses a literal constant condition,
so the mutants stay clean under MSVC `/W4` as well as
`-Werror` on `g++`.

- `list_copy_texture_unit_decode_bound_mut`: the subresource
  bound admits `index == per_plane * planes`;
  `decode_index_at_total` then decodes index 12 of `3 x 2 x 2`
  as mip 0, slice 0, plane 2 instead of refusing it.
- `list_copy_texture_unit_box_end_align_mut`: the box-end
  alignment needs both edges off-block (`&&` instead of `||`);
  `check_bad_alignment_box_end` then accepts a 6x8 box on a
  6x6 mip because only its right edge is off-block.
- `list_copy_texture_unit_partial_msaa_mut`: a partial
  multisample copy returns `ok` instead of
  `partial_multisample` (the depth-stencil verdict is untouched);
  `check_partial_multisample` then accepts an explicit full box
  on a 4x subresource.
- `list_copy_texture_unit_pitch_align_mut`: the row pitch only
  needs 64-byte alignment; `check_bad_pitch` then accepts a
  64-byte pitch (a 16-texel row of 4 bytes fits it exactly).
- `list_copy_texture_unit_offset_align_mut`: the footprint offset
  only needs 256-byte alignment; `check_bad_offset` then accepts
  an offset of 256 (the 4416-byte footprint fits the 1 MiB
  buffer).
- `list_copy_texture_unit_slice_rows_height_mut`: a slice is as
  tall as the copy, not the footprint;
  `footprint_end_slice_pitch` then ends a 1x1x2 copy at 260
  instead of 16388.
- `list_copy_texture_unit_footprint_bound_mut`: the footprint
  bound is off by one (`end > resource_bytes + 1`);
  `check_footprint_overflow` then accepts a buffer one byte
  short of the 4416-byte end.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/list_copy_texture_unit_meta_check.py
PASS: list_copy_texture_unit: 27 cases, 7/7 mutations killed (g++)
```

Scratch CMake + CTest (standalone configure of the fragment,
via symlinked `src`/`tests`; the full configure needs DXC,
unavailable on Linux):

```text
ctest --test-dir /tmp/lct-scratch/build --no-tests=error -R '^list_copy_texture_unit'
100% tests passed, 0 tests failed out of 35
```

That is 27 per-case tests, `list_copy_texture_unit_all`, and the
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
ctest --preset dev --no-tests=error -R '^list_copy_texture_unit' -V
```
