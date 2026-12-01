# Unit and mutation tests for ViewTable bounds, sampled_table_neighbor, and resolve_view_table

`x2w_startup::ViewTable`, `sampled_table_neighbor`, and
`resolve_view_table` in
[`src/startup_stubs/logical_view_table.h`](../../src/startup_stubs/logical_view_table.h)
bound the window of title-owned descriptor memory that a
logical GPU handle resolves to, the 12-byte records a draw may
read from it, and the sampled neighbours of one such record.
`ViewTable::record(offset, size)` returns `address + offset`
only when `address` is nonzero, `offset <= bytes`, and
`size <= bytes - offset`; `sampled_table_neighbor` steps one
increment backwards or forwards from an offset, refusing a zero
increment, a backward step below zero, and a forward step past
`UINT64_MAX`, and decodes three `uint32_t` words only when the
neighbour record is in bounds and readable; `resolve_view_table`
forms `bytes = count * stride` in 64-bit arithmetic, refuses a
zero `gpu`, `cpu`, `stride`, or `count`, a `cpu` that would run
past `UINT64_MAX`, and a handle below `gpu` or at an offset at
or past `bytes` or not a multiple of `stride`, and otherwise
returns `{cpu + offset, bytes - offset}`. The source itself is
unchanged by this change; only tests are added. The existing
`tests/startup_logical_view_table_check.cpp` and
`tests/sampled_table_neighbor.cpp` coverage is untouched, and
the new check uses the disjoint `logical_view_table_unit`
prefix so test names do not collide.

[`tests/logical_view_table_unit_check.cpp`](../../tests/logical_view_table_unit_check.cpp)
includes only `startup_stubs/logical_view_table.h` and exercises
the header directly. No GPU, no device, no loader and no title
data is needed: the check is portable C++17 and header-only
against `src`. Every case builds its tables directly in memory
(byte buffers filled with `memcpy`, no temporary files) and
probes readability with a functor, not a lambda, with every
shared constant `static constexpr`, so no lambda-capture
constant rule can bite under MSVC. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, so a `WILL_FAIL`
mutation control fails loudly instead of passing silently.
[`tests/logical_view_table_unit_meta_check.py`](../../tests/logical_view_table_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror` on Linux (or
`cl` with `/W4` on a host without `g++`), and compiles each of
the six CMake mutation copies the same way.

## Cases

- `record_zero_address`: a zero address gives no record at any
  offset or size, even an empty record at offset zero; the
  default `ViewTable{}` is address 0, bytes 0; a zero-byte table
  with a nonzero address gives only the empty record at offset
  zero, its exact end.
- `record_bounds`: records inside a 128-byte window, exact-end
  records (`offset + size == bytes`, including offset 127 size
  1 and offset 64 size 64), an empty record at the exact end
  (`offset == bytes && size == 0` returns `address + bytes`),
  `offset > bytes` giving no record even when empty, and
  records crossing the end by one byte giving no record.
- `record_overflow`: `size > bytes - offset` must refuse, even
  when `size <= bytes` (offset 96 size 64, offset 64 size 65,
  offset 32 size 97 in a 128-byte window), with the same
  records at the exact boundary valid; `SIZE_MAX` and
  `UINT64_MAX` sizes refuse without wrapping, as do offsets at
  `UINT64_MAX`.
- `neighbor_zero_increment`: `increment == 0` gives no neighbour
  in either direction at any offset, including `UINT64_MAX`,
  and the readable probe is never invoked.
- `neighbor_underflow_overflow`: backward underflow (`offset <
  increment`, including offsets 0, 5, and 11 with increment 12)
  is absent without invoking readable; `offset == increment`
  is not underflow, and its previous record at offset zero
  decodes; forward overflow (`offset > UINT64_MAX - increment`)
  is absent without invoking readable, and `offset ==
  UINT64_MAX - increment` is absent because its neighbour is
  past the table.
- `neighbor_bounds_readable`: a 12-byte record does not fit in
  an 11-byte table, a neighbour at `offset == bytes` in a
  12-byte table is out of bounds, and a next neighbour past a
  24-byte table is out of bounds, all without invoking
  readable; with `readable == false` a valid neighbour is
  absent but the probe is invoked exactly once with the exact
  record pointer and 12 bytes, for both prev and next.
- `neighbor_valid_words`: valid previous neighbours from
  offsets 12, 24, and 36 decode `{10, 20, 30}`, `{40, 50, 60}`,
  and `{70, 80, 90}`; valid next neighbours from offsets 0 and
  12 decode `{40, 50, 60}` and `{70, 80, 90}`; a previous
  neighbour with increment 4 from offset 12 decodes
  `{30, 40, 50}`. All three `uint32_t` words are pinned in
  every case.
- `resolve_zero_fields`: each zero field alone (`gpu`, `cpu`,
  `stride`, `count`) and all together resolve to nothing, as
  does a zero count with a later handle.
- `resolve_cpu_overflow`: `cpu > UINT64_MAX - bytes` refuses,
  including `cpu == UINT64_MAX` and a mid-table handle with an
  overflowing `cpu`; the exact top boundary `cpu ==
  UINT64_MAX - bytes` resolves to the full table, and the same
  guard holds for the largest heap (`UINT_MAX * UINT_MAX`
  bytes) at both sides of its boundary.
- `resolve_handle_offset`: `handle < gpu` resolves to nothing,
  including one record below the heap and a handle below a heap
  at the top of the address space; `offset >= bytes` resolves
  to nothing, including `offset == bytes`; `offset % stride !=
  0` resolves to nothing, including offset 1, `stride + 8`,
  `bytes - 1`, and offset 64 in a stride-48 table.
- `resolve_valid_narrowing`: the base handle resolves to
  `{cpu, bytes}`; a mid-table handle narrows to
  `{cpu + offset, bytes - offset}` (second record, last record,
  stride-48 mid-table); a 64-bit `count * stride` product above
  4 GiB (134217729 records of 32 bytes, 4294967328 bytes)
  resolves and narrows the same way; and through both, the
  final logical record reads and nothing beyond it does.

## Mutation controls

[`tests/cmake/logical_view_table_unit.cmake`](../../tests/cmake/logical_view_table_unit.cmake)
registers one CTest test per case plus
`logical_view_table_unit_all`, and six `WILL_FAIL TRUE`
controls, mirroring `era_gpu_alias_open_base_control` in
`CMakeLists.txt`. Each control builds the same check against a
configure-time copy of `src/startup_stubs/logical_view_table.h`
with one guard dropped or weakened (the fragment fails
configure if the anchor is gone), and runs the case that guard
must catch. The edits keep the header compiling, so a control
fails because the result is wrong, not because the build fails.

- `logical_view_table_unit_record_overflow_mut`: the record size
  guard compares against `bytes` instead of `bytes - offset`,
  so a record running past the end is admitted;
  `record_overflow` then returns `address + 96` for offset 96
  size 64 instead of no record.
- `logical_view_table_unit_neighbor_underflow_mut`: the
  backward-underflow guard is off by one (`offset < increment`
  becomes `offset <= increment`), so `offset == increment` is
  refused; `neighbor_underflow_overflow` then reports the
  previous record at offset zero absent instead of decoding
  `{10, 20, 30}`.
- `logical_view_table_unit_neighbor_zero_inc_mut`: the
  `increment == 0` guard is dropped, so a zero increment
  returns the record at the offset itself;
  `neighbor_zero_increment` then decodes that record instead
  of reporting absent without invoking readable.
- `logical_view_table_unit_resolve_cpu_overflow_mut`: the `cpu`
  overflow guard is dropped, so a table running past the top of
  the address space is admitted; `resolve_cpu_overflow` then
  returns `cpu == UINT64_MAX - bytes + 1` with the full byte
  count instead of nothing.
- `logical_view_table_unit_resolve_align_mod_mut`: the alignment
  guard (`offset % stride`) is dropped, so a handle inside a
  record is admitted; `resolve_handle_offset` then returns a
  narrowed window for offset `stride + 8` instead of nothing.
- `logical_view_table_unit_resolve_narrow_bytes_mut`: the
  resolved window keeps the full byte count instead of
  `bytes - offset`; `resolve_valid_narrowing` then returns the
  full byte count for the second record instead of
  `bytes - stride`.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/logical_view_table_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^logical_view_table_unit' -V
```
