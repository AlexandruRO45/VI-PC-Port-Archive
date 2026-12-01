# Unit, overflow-boundary, layout, and mutation tests for x2w_save_pack

`x2w_save_pack` in
[`src/startup_stubs/save_blob_pack.h`](../../src/startup_stubs/save_blob_pack.h)
packs XGameSave blob reads into a caller buffer: one 24-byte `Blob`
record per piece (payload pointer at offset 16), then each name, a
NUL and the payload, with the records pointing into that same buffer.
`bytes_needed()` has two overloads (a `PieceSize` array and a
`vector<Piece>`) and refuses payloads over `UINT32_MAX` and totals
that do not fit in `size_t`, leaving `out` unchanged; `write()`
serializes the pieces into a buffer sized by `bytes_needed()`. The
source itself is unchanged by this change; only tests are added. The
existing `tests/startup_save_blob_pack_check.cpp` coverage is
untouched, and the new check uses the disjoint `save_blob_pack_unit`
prefix so test names do not collide.

[`tests/save_blob_pack_unit_check.cpp`](../../tests/save_blob_pack_unit_check.cpp)
includes only `startup_stubs/save_blob_pack.h` and exercises the
header directly. No GPU, no device and no title data is needed: the
check is portable C++17 and header-only against `src`. Every
mismatch prints `FAIL: <case>: ...` to stderr and exits non-zero, and
a valid case pins the exact byte total or the exact record contents.
[`tests/save_blob_pack_unit_meta_check.py`](../../tests/save_blob_pack_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux, and compiles each of the six CMake
mutation copies the same way.

## Layout

`Blob` is one 24-byte record per piece and `BlobInfo` is its 16-byte
header; the header itself static-asserts the record layout.

- `layout_blob`: `sizeof(Blob)` is 24, `offsetof(Blob, data)` is 16,
  `offsetof(Blob, info)` is 0, `alignof(Blob)` is 8, and
  `sizeof(BlobInfo)` is 16.
- `layout_blob_info`: `sizeof(BlobInfo)` is 16,
  `offsetof(BlobInfo, name)` is 0, `offsetof(BlobInfo, size)` is 8,
  `alignof(BlobInfo)` is 8, `sizeof(PieceSize)` is 16, and its two
  members sit at offsets 0 and 8.

## bytes_needed over a PieceSize array

The exact formula is `count * 24 + sum(name_bytes + 1 + data_bytes)`,
and every refusal leaves `out` at its pre-call sentinel.

- `sizes_empty_null`: count 0 with a null pointer is accepted and
  sets `out` to 0.
- `sizes_empty_pointer`: count 0 with a non-null pointer is accepted
  and sets `out` to 0.
- `sizes_exact_formula`: `{{3, 5}, {0, 0}, {2, 7}}` totals
  `72 + 9 + 1 + 10 = 92`.
- `sizes_count_overflow`: `count == SIZE_MAX / sizeof(Blob) + 1` is
  refused.
- `sizes_null_nonzero`: count 1 with a null pointer is refused.
- `sizes_data_u32_max_accepted`: `{4, UINT32_MAX}` is accepted at
  `24 + 4 + 1 + 4294967295 = 4294967324`.
- `sizes_data_u32_plus_one_refused`: `{4, UINT32_MAX + 1}` is refused.
- `sizes_name_boundary_rejected`: `name_bytes == SIZE_MAX - data_bytes`
  is refused, since no room is left for the NUL.
- `sizes_name_boundary_exact_fit`: `name_bytes == SIZE_MAX - 24 - 1`
  with no payload is accepted, and the total is exactly `SIZE_MAX`.
- `sizes_extra_overflow_by_one`: `name_bytes == SIZE_MAX - 24` with no
  payload is refused, one past the exact fit.
- `sizes_data_size_max_refused`: `{8, SIZE_MAX}` is refused.
- `sizes_multi_piece_cumulative_overflow`: two halves of
  `{SIZE_MAX / 2, 0}` fit on their own but together overflow the
  running total, so the second piece is refused.

## bytes_needed over a vector<Piece>

- `sizes_vector_empty`: an empty vector is accepted and sets `out`
  to 0.
- `sizes_vector_exact_formula`: `{{"ab", {1, 2, 3}}, {"", {}},
  {"c", {0xff}}}` totals `72 + 6 + 1 + 3 = 82`.
- `sizes_vector_matches_piece_sizes`: `{{"hello", {1, 2}}, {"", {3}}}`
  and the matching `{{5, 2}, {0, 1}}` array both total 58, so the two
  overloads agree.

## write

Each case recomputes the expected total from the formula, checks
`bytes_needed()` against it, writes into a buffer with 32 guard bytes
of `0xA5` on each side, and then verifies every record: the name
pointer and payload pointer offsets inside `dest`, the exact name
bytes with their NUL terminator, `info.size`, the exact payload
bytes, the untouched guard bytes, and an end cursor equal to
`bytes_needed()`.

- `write_empty`: an empty write leaves a sentinel buffer untouched,
  accepts a null destination, and `bytes_needed({})` is 0.
- `write_single_empty_name_zero_payload`: a piece with an empty name
  and no payload writes one record, a single NUL, and nothing else.
- `write_single_binary_payload`: `{"slot0", {0x00, 0x01, 0x00, 0xFE,
  0xFF}}` keeps its embedded NUL payload bytes intact.
- `write_multi_piece`: `{"profile", {'o', 'k'}}`, `{"empty_data", {}}`
  and `{"", {0x42}}` serialize back to back with exact offsets.
- `write_name_embedded_nul`: a name holding an embedded NUL
  (`"a\0b"`, 3 bytes) and a `{0x00, 0xff}` payload round-trips
  exactly, and the following piece starts right after it.

## Mutation controls

[`tests/cmake/save_blob_pack_unit.cmake`](../../tests/cmake/save_blob_pack_unit.cmake)
registers one CTest test per case plus `save_blob_pack_unit_all`,
and six `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`src/startup_stubs/save_blob_pack.h` with one guard dropped (the
fragment fails configure if the anchor is gone), and runs the case
that guard must catch. The edits keep the header compiling, so a
control fails because the result is wrong, not because the build
fails.

- `save_blob_pack_unit_u32_cap_mut`: the `UINT32_MAX` payload cap is
  gone; `sizes_data_u32_plus_one_refused` then accepts the oversized
  payload.
- `save_blob_pack_unit_name_nul_guard_mut`: the NUL-room guard admits
  `name_bytes == SIZE_MAX - data_bytes`; `sizes_name_boundary_rejected`
  then accepts the wrapped extra.
- `save_blob_pack_unit_extra_overflow_guard_mut`: the cumulative
  overflow guard rejects the exact fit too;
  `sizes_name_boundary_exact_fit` then refuses a total of `SIZE_MAX`.
- `save_blob_pack_unit_write_nul_mut`: `write()` terminates names
  with 1 instead of 0; `write_single_binary_payload` then finds no
  NUL terminator.
- `save_blob_pack_unit_write_info_size_mut`: `write()` records a
  payload size one too large; `write_single_binary_payload` then
  finds `info.size` 6 instead of 5.
- `save_blob_pack_unit_add_accumulate_mut`: `add_piece_size()` replaces
  the running total instead of adding to it; `sizes_exact_formula`
  then reports 10 instead of 92.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/save_blob_pack_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^save_blob_pack_unit' -V
```
