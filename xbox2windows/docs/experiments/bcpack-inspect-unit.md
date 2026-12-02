# Unit and mutation tests for BCPack inspection diagnostics, layouts, and failure classes

`x2w_bcpack::inspect_bcpack` in
[`src/startup_stubs/bcpack_inspect.h`](../../src/startup_stubs/bcpack_inspect.h)
names the class of a failed BCPack request and what the
lanes had done when it stopped, by running the same lane
decode on the cold path with a `LaneReport`. Every format
`decode_bcpack` decodes (BC1 through BC7) has a lane
layout here, with the same alphabets and symbols per
block; the class is a reading of lane state, not a proof
about the source data (a stream cut exactly at a fragment
boundary in every lane reads as
`request_longer_than_stream`, because it is a shorter
stream). The source itself is unchanged by this change;
only tests are added. The existing
`tests/bcpack_inspect_check.cpp` coverage is untouched,
and the new check uses the disjoint `bcpack_inspect_unit`
prefix so test names do not collide.

[`tests/bcpack_inspect_unit_check.cpp`](../../tests/bcpack_inspect_unit_check.cpp)
includes `startup_stubs/bcpack_inspect.h` plus the
test-only encoder (`tests/bcpack_encoder.h`) and fixtures
(`tests/bcpack_format_fixtures.h`) and exercises the
header directly. No GPU, no device, no loader and no
title data is needed: the check is portable C++17 and
header-only against `src`. The BC1 and BC7 streams are
the synthetic vectors already in the repository (the
515-byte BC1 vector and the one- and two-block BC7 mode 6
vectors from `tests/bcpack_inspect_check.cpp`); the
BC3/BC4/BC5 streams come from the test-only encoder and
the BC2/BC6/BC7 fixtures from the fixture encoder. Every
shared constant is `static constexpr`, so no
lambda-capture constant rule can bite under MSVC. Every
mismatch prints `FAIL: <case>: ...` to stderr and exits
non-zero, so a `WILL_FAIL` mutation control fails loudly
instead of passing silently. Every class the check
reports is also checked against `decode_bcpack`: it
decodes exactly when the class is `ok`.
[`tests/bcpack_inspect_unit_meta_check.py`](../../tests/bcpack_inspect_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check
with `g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror`
on Linux (or `cl` with `/W4` on a host without `g++`),
and compiles each of the six CMake mutation copies the
same way.

One Linux-only wrinkle: `bcpack_decoder.h` (included by
`bcpack_inspect.h`) includes MSVC-only `<intrin.h>`, so
`g++` cannot compile the header as-is. The meta check
therefore writes a minimal `intrin.h` shim into its own
temporary directory (never into the repository) for the
two scan intrinsics the non-AVX2 paths use,
`_BitScanReverse` and `_BitScanForward`, implemented
with `__builtin_clz` and `__builtin_ctz` with MSVC
semantics. On Windows, `cl` uses the real `<intrin.h>`
and no shim is involved; Windows CTest remains the
arbiter for the MSVC build.

`header_invalid` cannot arise through `inspect_bcpack`
itself: the BC1 through BC7 layouts never use an alphabet
index below 3, and a fragment header's top two bits are
at most 3, so the derived alphabet index never wraps
above 8. The check reaches it through `decode_lanes`
directly, with a one-lane decode at alphabet index 2, and
pins the `inspect_class` mapping from that report.

## Cases

- `layout_formats`: seven layouts, one per format BC1
  through BC7, each the table entry for its format, with
  the fixture lane count, block size, symbols per block
  and alphabet index per lane; formats 0, 8, 9 and 255
  have no layout.
- `class_and_names`: `inspect_class` maps all ten
  `LaneFailure` values to their `InspectClass`
  (`request_shorter` to `request_shorter_than_stream`,
  `request_longer` to `request_longer_than_stream`,
  `truncated` to `truncated_in_fragment`, `no_progress`
  to `cycle_limit`); `inspect_class_name` names all
  fourteen classes, and an out-of-range value reads as
  `unknown`.
- `bad_arguments`: null input, empty input, zero
  destination, and null or empty input with an
  unsupported format (the argument check runs first);
  the cap is the 16 MiB chunk window, and
  `inspect_max_output + 1` and `+ 8` (BC1) and
  `inspect_max_output + 16` and 256 MiB (BC7) are
  refused before anything is allocated, with no lane
  counts reported.
- `unsupported_format`: a BC1 stream read as format 0,
  8 or 9, and a BC7 stream read as format 8, are refused
  before the lanes run, with no lane counts reported.
- `destination_misaligned`: BC1 at 510, 12 and 1 bytes,
  BC7 at 15 and 24 bytes, and the BC1 bytes as BC2 (24
  bytes) and as BC6 (8 bytes), where the block size is
  the format's, not the stream's; refused before the
  lanes run, with no lane counts reported.
- `bc1_ok_counts`: the 64-block BC1 vector decodes
  (`ok`, 515 bytes read, 64 symbols per lane, target
  64), including with zero padding; a shorter request
  reads as `request_shorter_than_stream` (1, 16 and 63
  blocks, with the exact bytes read and symbol counts)
  and a longer one as `request_longer_than_stream` (65
  and 1000 blocks).
- `bc1_lane_failures`: a cut stream reads as
  `truncated_in_fragment` (cut at 514, 300, 100 and 1,
  with exact counts); one byte after the end reads as
  `trailing_input`; first byte 0 reads as
  `fragment_not_home`; byte 2 set to 11 reads as
  `cycle_limit`; byte 382 flipped reads as
  `end_state_invalid`; the BC1 stream read with the BC7
  layout reads as `fragment_not_home`.
- `bc7_ok_failures`: the one- and two-block BC7 vectors
  decode (`ok`, 104 and 132 bytes read, 2 and 4 symbols
  per lane), including with zero padding; a shorter
  request reads as `request_shorter_than_stream`, a
  longer one as `request_longer_than_stream`, a cut
  stream as `truncated_in_fragment`; first byte 1 reads
  as `end_state_invalid`, byte 8 zero as
  `fragment_not_home`; the two-block stream read as BC1
  reads as `fragment_not_home`; and the single mode 6
  block decodes to the block the vector was made from.
- `bc345_encoder_streams`: encoder streams for BC3, BC4
  and BC5 (40 blocks, unflushed fragments) decode
  exactly with the full symbol counts; half the blocks
  read as `request_shorter_than_stream`, one byte after
  the end as `trailing_input`, a misaligned size as
  `destination_misaligned`, twice the blocks as
  `request_longer_than_stream` or `truncated_in_fragment`,
  half the stream as `truncated_in_fragment` or
  `request_longer_than_stream`, and a stream read as
  another format is named by the lanes, not refused as
  a format.
- `bc2_bc6_bc7_fixtures`: the BC2 and BC6 fixture
  streams decode exactly; a BC6 fixture with mode 14
  reads as `bc6_mode_invalid`; a BC7 fixture whose
  control code is `0x07f` reads as
  `control_code_unmapped`.
- `lane_report`: `decode_lanes` with a report names
  `header_invalid` for a fragment header at alphabet
  index 2, `bad_arguments` for no lanes and for an
  alphabet index above 8, and the report's
  `header_invalid` maps to `InspectClass::header_invalid`;
  without a report the call still answers false.
- `inspection_cap_boundary`: a BC1 request at exactly
  `inspect_max_output` is inspected, not refused, and
  reads as `request_longer_than_stream` (515 bytes read,
  64 symbols per lane, target 2,097,152).

## Mutation controls

[`tests/cmake/bcpack_inspect_unit.cmake`](../../tests/cmake/bcpack_inspect_unit.cmake)
registers one CTest test per case plus
`bcpack_inspect_unit_all`, and six `WILL_FAIL TRUE`
controls, mirroring `era_gpu_alias_open_base_control` in
`CMakeLists.txt`. Each control builds the same check against a
configure-time copy of `src/startup_stubs/bcpack_inspect.h`
with one guard dropped or weakened (the fragment fails
configure if the anchor is gone), and runs the case that guard
must catch. The edits keep the header compiling, so a control
fails because the result is wrong, not because the build fails.
Each mutant target also adds `src/startup_stubs` to its
include path, mirroring `d3d12_teardown`: the mutated copy
lives outside `src`, so the header's sibling include of
`bcpack_decoder.h` would not resolve without it.
There is no control for dropping the
destination-misaligned guard outright, or for the BC7
control-code assignment: dropping the misaligned guard is
covered by weakening its remainder test instead, and the
BC7 assignment is the mirror of the BC6 one below.

- `bcpack_inspect_unit_layout_null_mut`: the layout lookup
  never reports a missing layout (it returns the BC1
  layout instead of null), so an unsupported format is
  decoded as BC1; `unsupported_format` then decodes
  format 8 as BC1 instead of refusing it.
- `bcpack_inspect_unit_class_map_mut`: the class mapping
  reports a bad fragment header as `ok`;
  `class_and_names` then maps `header_invalid` to `ok`
  instead of `header_invalid`.
- `bcpack_inspect_unit_class_name_mut`: the `ok` class is
  named `bad_arguments`; `class_and_names` then reads
  `inspect_class_name(ok)` as `bad_arguments` instead of
  `ok`.
- `bcpack_inspect_unit_cap_guard_mut`: the inspection cap
  is eight bytes too high, so a destination one byte over
  the cap is inspected instead of refused;
  `bad_arguments` then reads `inspect_max_output + 1` as
  `destination_misaligned` (and `+ 8` as
  `request_longer_than_stream`) instead of
  `bad_arguments`.
- `bcpack_inspect_unit_misaligned_guard_mut`: the
  misaligned-destination test is weakened to a remainder
  above 1, so a destination whose size leaves a remainder
  of 6 is inspected instead of refused;
  `destination_misaligned` then reads a 510-byte BC1
  request as `request_shorter_than_stream` instead of
  `destination_misaligned`.
- `bcpack_inspect_unit_bc6_result_mut`: a BC6 block with
  an undefined mode is reported as `ok` instead of
  `bc6_mode_invalid`; `bc2_bc6_bc7_fixtures` then reads
  the mode-14 fixture as `ok` instead of
  `bc6_mode_invalid`.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
./out/pe-env/bin/python -B tests/bcpack_inspect_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^bcpack_inspect_unit' -V
```
