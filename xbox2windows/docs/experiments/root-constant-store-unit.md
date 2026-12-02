# Unit and mutation tests for the compute root-constant store

`x2w_root_constants::Store` in
[`src/startup_stubs/root_constant_store.h`](../../src/startup_stubs/root_constant_store.h)
keeps the 32-bit compute root arguments a recorded command
list holds (list slots 37 and 39; the graphics slot 40 keeps
its own words). A list keeps 16 root parameters of 8 words
each, with one bound bit per word so a later dispatch can
tell "set to 0" from "never set". A write that starts past
those limits is dropped and one that runs past them is cut
off at the end of the parameter, so the caller can log
either case. The source itself is unchanged by this change;
only tests are added. The existing
`tests/startup_root_constant_store.cpp` coverage is
untouched, and the new check uses the disjoint
`root_constant_store_unit` prefix so test names do not
collide.

[`tests/root_constant_store_unit_check.cpp`](../../tests/root_constant_store_unit_check.cpp)
includes only `startup_stubs/root_constant_store.h` and
exercises the header directly. No GPU, no device, no loader
and no title data is needed: the check is portable C++17 and
header-only against `src`. Every case builds its store
directly in memory (every shared constant `static
constexpr`, so no lambda-capture constant rule can bite
under MSVC). A `set()` with a null source is dropped, so a
check that ignored the null guard would store nothing and
still report the wrong result. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, so a
`WILL_FAIL` mutation control fails loudly instead of passing
silently, except for the null-data control, which dies
dereferencing the null pointer.
[`tests/root_constant_store_unit_meta_check.py`](../../tests/root_constant_store_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror` on Linux (or
`cl` with `/W4` on a host without `g++`), and compiles each of
the six CMake mutation copies the same way.

## Cases

- `constants`: `parameter_count == 16` and
  `words_per_parameter == 8`; `stored`, `truncated` and
  `dropped` are distinct; a default store holds no words and
  no bound bits in any parameter.
- `clear`: clearing a fresh store is a no-op; after filling
  parameters 0, 7 and 15, `clear()` zeroes every word and
  forgets every bound bit; a second `clear()` is still a
  no-op, and the store accepts a write afterwards.
- `set_stored`: a write that fits is stored whole, reads back
  at its offsets, and marks exactly the words it wrote, with
  a range naming an unwritten word unbound; a full row at
  offset 0 and a write ending exactly at the last word are
  stored, not truncated; parameter 15 is the last one kept;
  an overwriting `set_one` changes one word without
  disturbing its neighbours or the bound bits.
- `set_one`: a single word at the last offset is stored and
  bound, with the words before it unbound; writing 0 is
  still a write (`word()` reads 0 either way, but
  `is_bound()` is true); a single word in parameter 15 and an
  overwrite of a single word read back.
- `bad_param`: parameters 16, 17 and the largest unsigned
  value (the unsigned `-1`) are dropped for both `set` and
  `set_one`, leaving sentinel words in parameters 0 and 15
  unchanged and nothing bound; `word(-1, 0)`, `word(16, 0)`
  and `word(INT_MAX, 0)` read 0.
- `bad_offset`: offsets 8, 9 and the largest unsigned value
  (the unsigned `-1`) are dropped for both `set` and
  `set_one`, leaving a sentinel full row unchanged and
  nothing bound; `word(0, 8)`, `word(0, 9)` and
  `word(0, -1)` read 0; offset 7 is the last valid offset.
- `zero_count`: a zero-count write is dropped with valid
  data, a null source, or at offset 3, and writes nothing; a
  zero-count range is never bound even after the whole row is
  written; a range running past the end of the row (offset 7
  count 2, offset 0 count 9, offset 1 count 8) is never bound
  even when every word it names is bound.
- `truncation`: a write running past the end of the parameter
  is cut off (offset 6 count 4, offset 0 count 9, offset 7
  count 2): the words that fit are kept and bound, the rest
  are not stored, words before the write are unchanged, and
  nothing spills into the next parameter; a write ending
  exactly at the last word is stored, not truncated.
- `null_data`: a null source is dropped at any count,
  parameter and offset, writes nothing, and leaves the store
  intact for a later write.
- `word_oob`: every out-of-range read gives 0 on a fresh
  store and after in-range words are set (`-1`, `16`, `17`,
  `INT_MAX` as the parameter; `-1`, `8`, `9`, `INT_MAX` as
  the offset; `INT_MIN` for both); a never-written word also
  reads 0, and only `is_bound()` tells it from a word
  written as 0.

## Mutation controls

[`tests/cmake/root_constant_store_unit.cmake`](../../tests/cmake/root_constant_store_unit.cmake)
registers one CTest test per case plus
`root_constant_store_unit_all`, and six `WILL_FAIL TRUE`
controls, mirroring `era_gpu_alias_open_base_control` in
`CMakeLists.txt`. Each control builds the same check against a
configure-time copy of `src/startup_stubs/root_constant_store.h`
with one guard dropped or weakened (the fragment fails
configure if the anchor is gone), and runs the case that guard
must catch. The edits keep the header compiling, so a control
fails because the result is wrong, not because the build fails.
There is no control for the `data == nullptr` guard: dropping
it dereferences a null pointer, which CTest reports as a crash
rather than an expected failure, so it has no clean `WILL_FAIL`
control; `null_data` still exercises that guard directly.
There is likewise no control for the parameter / offset guards
in `set()`: weakening one lets a write index past the kept
words, which is undefined behaviour rather than a wrong
result; `bad_param` and `bad_offset` still exercise those
guards directly.

- `root_constant_store_unit_count_guard_mut`: the `count == 0`
  guard in `set()` is dropped, so an empty write is stored
  instead of dropped; `zero_count` then returns `stored`
  for `set(0, 0, data, 0)` instead of `dropped`.
- `root_constant_store_unit_trunc_cut_mut`: the truncation cut
  is off by one (`count > words - offset` becomes
  `count >= words - offset`), so a write that exactly fits
  the row is reported truncated; `set_stored` then returns
  `truncated` for `set(0, 8, data, 0)` instead of `stored`.
- `root_constant_store_unit_bound_mask_mut`: the bound mask is
  not shifted to the write offset, so a write at a nonzero
  offset marks the wrong words; `set_stored` then reports
  `is_bound(3, 2, 4)` false after `set(3, 4, data, 2)`.
- `root_constant_store_unit_is_bound_zero_mut`: the
  `count == 0` guard in `is_bound()` is dropped, so an empty
  range reports bound (its mask is zero, and zero always
  matches); `zero_count` then reports `is_bound(0, 0, 0)`
  true after a full row is written.
- `root_constant_store_unit_clear_bound_mut`: `clear()` no
  longer forgets the bound bits, so words cleared to zero
  still report bound; `clear` then reports
  `is_bound(0, 0, 8)` true after `clear()`.
- `root_constant_store_unit_result_swap_mut`: the `stored` /
  `truncated` results are swapped, so a write that fits
  reports truncated and one that runs past the row reports
  stored; `set_stored` then returns `truncated` for
  `set(3, 4, data, 2)` instead of `stored`.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
./out/pe-env/bin/python -B tests/root_constant_store_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^root_constant_store_unit' -V
```
