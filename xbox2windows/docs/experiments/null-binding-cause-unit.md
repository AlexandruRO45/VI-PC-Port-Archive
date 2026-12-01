# Unit, truth-table, and mutation tests for classify_null_binding

`x2w_local::classify_null_binding` and `NullCause` in
[`src/startup_stubs/null_binding_cause.h`](../../src/startup_stubs/null_binding_cause.h)
classify why a translated draw bound a null descriptor, from nine
boolean facts in `BindingFacts`: `texture`, `from_table`,
`entry_readable`, `token_magic`, `token_known`, `resource_wrapper`,
`dimension_matches` (default `true`; every other field defaults to
`false`), `bound`, and `ring_failed`. Each null binding has exactly
one cause, so the per-cause counts add up to the null-bindings
total. The source itself is unchanged by this change; only tests
are added. The existing `tests/null_binding_cause_cases.h`,
`tests/startup_null_cause_labels_check.cpp`, and
`tests/startup_null_views_check.cpp` coverage is untouched, and the
new check uses the disjoint `null_binding_cause_unit` prefix so
test names do not collide.

[`tests/null_binding_cause_unit_check.cpp`](../../tests/null_binding_cause_unit_check.cpp)
includes only `startup_stubs/null_binding_cause.h` and exercises
the header directly. No GPU, no device, no loader and no title
data is needed: the check is portable C++17 and header-only
against `src`. Every case builds its facts directly in memory (no
temporary files, no lambdas, so no lambda-capture constant rule
can bite under MSVC) and every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, so a `WILL_FAIL`
mutation control fails loudly instead of passing silently.
[`tests/null_binding_cause_unit_meta_check.py`](../../tests/null_binding_cause_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror` on Linux (or
`cl` with `/W4` on a host without `g++`), and compiles each of
the seven CMake mutation copies the same way.

## Precedence rules

`classify_null_binding` applies the rules in this order:

1. `!texture && ring_failed` -> `ring_full`.
2. `!texture && bound` -> `none` (the identity fallback: a buffer
   that ended up bound is not a null binding).
3. `from_table && !entry_readable` -> `table_entry`.
4. `from_table && token_magic && !token_known` -> `unknown_token`.
5. Texture path: `!token_magic` -> `unknown_token`,
   `!resource_wrapper` -> `texture_wrapper`,
   `!dimension_matches` -> `dimension_mismatch`, all valid ->
   `none`.
6. Buffer path: `!bound` -> `buffer_unreadable` (the default
   `BindingFacts{}` is a buffer with nothing bound, so it reports
   `buffer_unreadable`).

Two consequences of the order are easy to get wrong, and the
cases below pin both: rule 1 is guarded by `!texture`, so
`ring_failed=true` on a texture never returns `ring_full`; and
rules 1 and 2 are also guarded by `!texture`, so a texture with
`bound=true` still reports its table entry (rule 3) or its
texture cause (rule 5), never `none` through the buffer fallback.

## Cases

- `enum_label_contract`: `NullCause::none == -1` and the dense
  indices `table_entry == 0`, `buffer_unreadable == 1`,
  `unknown_token == 2`, `texture_wrapper == 3`,
  `dimension_mismatch == 4`, `ring_full == 5`;
  `null_cause_count == 6`; and the exact names `"entry"`,
  `"buffer"`, `"token"`, `"wrapper"`, `"dimension"`,
  `"ring_full"`.
- `ring_full_precedence`: a buffer ring failure alone, with
  `bound=true`, with `from_table && !entry_readable`, with
  `from_table && token_magic && !token_known`, and with an
  unreadable entry and an unknown token together all report
  `ring_full`; the same facts without the ring failure report
  `none`.
- `buffer_bound_precedence`: a bound buffer reports `none`
  despite `from_table && !entry_readable`, despite
  `from_table && token_magic && !token_known`, despite an
  unknown token with no magic word, despite a dimension
  mismatch, and despite a missing resource wrapper; the same
  facts unbound report `buffer_unreadable`.
- `table_entry_precedence`: `from_table && !entry_readable`
  reports `table_entry` for a buffer (unbound) and for a texture
  (including a texture with `bound=true`, which still reports
  `table_entry`), beating an unknown token, a missing wrapper,
  and a dimension mismatch. Without `from_table` the same
  unreadable entry is not a table entry: a buffer reports
  `buffer_unreadable` and a texture reports `none`.
- `unknown_token_from_table_precedence`:
  `from_table && token_magic && !token_known` reports
  `unknown_token` for a buffer (beating `!bound`) and for a
  texture (beating `!resource_wrapper` and
  `!dimension_matches`, together and separately). A known token
  falls through to the buffer path (`buffer_unreadable`). A
  direct (non-table) unknown token behaves cleanly: a buffer
  reports `buffer_unreadable` and a texture reports `none`.
  Without the magic word the table-token check is skipped, so a
  buffer with `!token_magic && !token_known` reports
  `buffer_unreadable`.
- `texture_token_magic`: a texture with `!token_magic` reports
  `unknown_token`, even when `token_known=true`, even with a
  missing wrapper and a dimension mismatch, and even when it
  comes direct (not from a table). A direct texture with
  `token_magic && !token_known` reports `none`, because
  `token_known` only matters through the table-token check.
- `texture_wrapper_dimension`: a texture with
  `!resource_wrapper` reports `texture_wrapper`, beating a
  dimension mismatch; a texture with `!dimension_matches`
  reports `dimension_mismatch`; a texture with all facts valid
  reports `none`, including with `bound=true`.
- `texture_ring_ignored`: `ring_failed=true` on a texture does
  NOT return `ring_full`: a valid texture reports `none`, with
  a missing wrapper it reports `texture_wrapper`, with a
  dimension mismatch it reports `dimension_mismatch`, without
  the magic word it reports `unknown_token`, and with an
  unreadable entry it reports `table_entry`.
- `buffer_unreadable_default`: `BindingFacts{}` defaults every
  field to `false` except `dimension_matches=true`, and reports
  `buffer_unreadable`; a buffer with `!bound` reports
  `buffer_unreadable` (table or direct, readable entry or not,
  known token or not, dimension matching or not).
- `truth_table_512`: an exhaustive truth table over all 512
  (`2^9`) combinations of the nine boolean fields of
  `BindingFacts` (bit order, lowest first: `texture`,
  `from_table`, `entry_readable`, `token_magic`, `token_known`,
  `resource_wrapper`, `dimension_matches`, `bound`,
  `ring_failed`), comparing `classify_null_binding` against an
  independent priority specification written from the rule list
  above, and pinning the absolute per-cause totals: `none` 84,
  `table_entry` 80, `buffer_unreadable` 44, `unknown_token` 116,
  `texture_wrapper` 40, `dimension_mismatch` 20, `ring_full`
  128, adding up to 512. A systematic shift in the priority
  order changes those totals.

## Mutation controls

[`tests/cmake/null_binding_cause_unit.cmake`](../../tests/cmake/null_binding_cause_unit.cmake)
registers one CTest test per case plus
`null_binding_cause_unit_all`, and seven `WILL_FAIL TRUE`
controls, mirroring `era_gpu_alias_open_base_control` in
`CMakeLists.txt`. Each control builds the same check against a
configure-time copy of `src/startup_stubs/null_binding_cause.h`
with one guard dropped, inverted, or reordered (the fragment
fails configure if the anchor is gone), and runs the case that
guard must catch. The edits keep the header compiling, so a
control fails because the result is wrong, not because the build
fails.

- `null_binding_cause_unit_ring_full_texture_mut`: the
  ring-failure guard loses its `!texture` condition, so a
  texture ring failure reports `ring_full`;
  `texture_ring_ignored` then reports `ring_full` instead of
  `none`.
- `null_binding_cause_unit_buffer_bound_precedence_mut`: a bound
  buffer reports `buffer_unreadable` instead of `none`;
  `buffer_bound_precedence` then reports `buffer_unreadable`
  instead of `none`.
- `null_binding_cause_unit_table_entry_readable_mut`: the
  table-entry guard is inverted, so a readable entry reports
  `table_entry` and an unreadable one falls through;
  `table_entry_precedence` then falls through instead of
  reporting `table_entry`.
- `null_binding_cause_unit_unknown_token_from_table_mut`: the
  unknown-token guard loses its `from_table` condition, so a
  direct (non-table) unknown token reports `unknown_token`;
  `unknown_token_from_table_precedence` then reports
  `unknown_token` for a direct buffer and a direct texture.
- `null_binding_cause_unit_texture_token_magic_mut`: the texture
  token-magic guard is inverted, so a texture with the magic
  word reports `unknown_token` and one without it falls through;
  `texture_token_magic` then reports `texture_wrapper` or
  `none` for a texture without the magic word.
- `null_binding_cause_unit_texture_dimension_mut`: the texture
  dimension result is swapped, so a matching dimension reports
  `dimension_mismatch` and a mismatch reports `none`;
  `texture_wrapper_dimension` then reports `none` for a
  dimension mismatch.
- `null_binding_cause_unit_buffer_ring_before_bound_mut`: the
  bound check effectively runs before the ring-failure check
  (the ring guard now requires `!bound`, which is exactly the
  observable effect of reordering `!texture && bound` above
  `ring_failed`); `ring_full_precedence` then reports `none`
  for a ring failure with `bound=true` instead of `ring_full`.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/null_binding_cause_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^null_binding_cause_unit' -V
```
