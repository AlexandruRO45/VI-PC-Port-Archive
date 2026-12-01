# Unit and mutation tests for x2w_console_mode

`x2w_console_mode` in
[`src/startup_stubs/console_mode.h`](../../src/startup_stubs/console_mode.h)
is the pure-helper half of the console-mode answer: case folding
and case-insensitive wide-string comparison, the OEM subkey and
ConsoleMode value-name checks, the device-type answer, and the
RegQueryValueExW / RegGetValueW output rules for one REG_DWORD.
The source itself is unchanged by this change; only tests are
added. The existing Windows-only
`tests/startup_console_mode_check.cpp` coverage of the registry
hooks is untouched, and the new test names use the
`console_mode_unit` prefix so they stay disjoint from it.

[`tests/console_mode_unit_check.cpp`](../../tests/console_mode_unit_check.cpp)
includes only `startup_stubs/console_mode.h` and exercises a
fresh value per case. No device, no registry and no Windows
header is needed: the check is portable C++17 and header-only
against `src`. Every mismatch prints `FAIL: <case>: ...` to
stderr and exits non-zero, a valid case pins the exact folded
character, comparison result, answer, status code or serialized
bytes, and a refusal case pins the exact status code with the
outputs left untouched.
[`tests/console_mode_unit_meta_check.py`](../../tests/console_mode_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux, and compiles each of the six CMake
mutation copies the same way.

## fold

`fold(c)` maps `'A'` through `'Z'` to `'a'` through `'z'` and
leaves every other character unchanged.

- `fold_upper_a`: `fold('A')` is `'a'`.
- `fold_upper_z`: `fold('Z')` is `'z'`.
- `fold_upper_mid`: `fold('M')` is `'m'`.
- `fold_neighbors`: `fold('@')` stays `'@'` and `fold('[')`
  stays `'['`, the characters just outside the folded range.
- `fold_lowercase`: `fold('a')` stays `'a'` and `fold('z')`
  stays `'z'`.
- `fold_other`: `fold('0')`, `fold(' ')`, `fold('\\')` and
  `fold(0)` are all unchanged.

## equal_ci

`equal_ci(a, b)` folds both strings character by character and
returns false when either pointer is null.

- `equal_ci_exact`: identical strings compare equal.
- `equal_ci_mixed_case`: all-lowercase vs all-uppercase and a
  mixed-case pair both compare equal.
- `equal_ci_nullptr`: a null first string, a null second
  string, and two null strings all compare unequal.
- `equal_ci_prefix`: a string compares unequal to its prefix,
  in both orders.
- `equal_ci_longer`: a string compares unequal to the same
  string with one extra character, in both orders.
- `equal_ci_empty`: two empty strings compare equal, and an
  empty string compares unequal to a non-empty one, in both
  orders.

## is_oem_subkey

`is_oem_subkey(subkey)` accepts the
`software\microsoft\windows nt\currentversion\oem` subkey
case-insensitively, with one optional leading or trailing
backslash.

- `subkey_canonical`: the canonical subkey is accepted.
- `subkey_mixed_case`: the all-uppercase and a mixed-case
  spelling are accepted.
- `subkey_leading_backslash`: one leading backslash is
  accepted.
- `subkey_trailing_backslash`: one trailing backslash is
  accepted.
- `subkey_both_backslashes`: one leading and one trailing
  backslash are accepted.
- `subkey_double_leading`: two leading backslashes are
  rejected.
- `subkey_double_trailing`: two trailing backslashes are
  rejected.
- `subkey_nullptr`: a null subkey is rejected.
- `subkey_shorter`: the parent subkey, a subkey missing its
  last character, and a short prefix are rejected.
- `subkey_longer_suffix`: the subkey with an `x` appended
  after `OEM` is rejected.
- `subkey_child`: a child of the OEM key (`OEM\a`) is
  rejected.
- `subkey_empty`: an empty subkey is rejected.

## is_console_mode_value

`is_console_mode_value(name)` accepts `ConsoleMode`
case-insensitively.

- `value_canonical`: `"ConsoleMode"` is accepted.
- `value_lower`: `"consolemode"` is accepted.
- `value_upper`: `"CONSOLEMODE"` is accepted.
- `value_nullptr`: a null value name is rejected.
- `value_empty`: an empty value name is rejected.
- `value_suffix`: `"ConsoleMode2"` is rejected.

## answer_for

`answer_for(device_set, device_type, mode)` passes the read
through when the device type is unset or unknown, answers
missing for device type 1, answers `0x60` for type 6 and
`0x64` for type 7, and never dereferences a null mode
pointer.

- `answer_unset_pass`: with `device_set` false, types 1, 6
  and 7 all answer `pass` and leave `*mode` untouched.
- `answer_missing_1`: type 1 answers `missing` and leaves
  `*mode` untouched.
- `answer_series_s_6`: type 6 answers `value` with
  `*mode == 0x60` (`series_s`).
- `answer_series_x_7`: type 7 answers `value` with
  `*mode == 0x64` (`series_x`).
- `answer_pass_0_2_8`: types 0, 2 and 8 answer `pass` and
  leave `*mode` untouched.
- `answer_null_mode`: types 6 and 7 answer `value` and type
  1 answers `missing` with a null mode pointer, and an unset
  device type answers `pass` with a null mode pointer.

## fill_query

`fill_query(value, type, data, bytes)` follows the
RegQueryValueExW output rules for one REG_DWORD: data
without a size pointer is `status_invalid` (87), a null
data pointer reports the size, a short buffer reports
`status_more_data` (234) without touching the data, and an
exact or larger buffer serializes the value little-endian
and resets the size to 4.

- `fill_query_data_no_bytes`: data with a null size pointer
  returns 87 and leaves the type and data untouched.
- `fill_query_null_data`: a null data pointer returns 0,
  sets `*type` to `type_dword` and `*bytes` to 4; the same
  holds with no size pointer (type still set) and with a
  null type pointer (size still set).
- `fill_query_short_buffer`: a 3-byte buffer returns 234,
  sets the type, resets `*bytes` to 4, and leaves the data
  untouched.
- `fill_query_exact`: a 4-byte buffer returns 0, sets the
  type, resets `*bytes` to 4, and holds `0x64` little-endian.
- `fill_query_larger`: a 16-byte buffer returns 0, resets
  `*bytes` to 4, holds `0x60` little-endian in the first
  four bytes, and leaves the remaining bytes untouched.
- `fill_query_null_type`: a null type pointer returns 0,
  resets `*bytes` to 4, and holds `0x60` little-endian.
- `fill_query_le_bytes`: the value `0x12345678` serializes
  as `0x78, 0x56, 0x34, 0x12`.

## fill_get

`fill_get(flags, value, type, data, bytes)` returns
`status_wrong_type` (1630) when the flags lack
`rrf_rt_reg_dword` (0x10), and otherwise delegates to
`fill_query`.

- `fill_get_rejects_no_dword_flag`: flags `0x00`, `0x02`
  and `0x20` return 1630 and leave the type, size and data
  untouched.
- `fill_get_accepts_exact`: the exact `rrf_rt_reg_dword`
  flag returns 0 and holds `0x60` little-endian.
- `fill_get_accepts_compound`: `rrf_rt_reg_dword | 0x20`
  returns 0 and holds `0x64` little-endian.

## Constants

- `status_constants`: `status_ok` 0, `status_not_found` 2,
  `status_invalid` 87, `status_more_data` 234,
  `status_wrong_type` 1630, `type_dword` 4,
  `rrf_rt_reg_dword` 0x10, `series_s` 0x60 and `series_x`
  0x64.

## Mutation controls

[`tests/cmake/console_mode_unit.cmake`](../../tests/cmake/console_mode_unit.cmake)
registers one CTest test per case plus `console_mode_unit_all`,
and six `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each
control builds the same check against a configure-time copy of
`src/startup_stubs/console_mode.h` with one guard dropped (the
fragment fails configure if the anchor is gone), and runs the
case that guard must catch. The mutated copy lives in its own
directory so the `#include "startup_stubs/console_mode.h"`
resolves to it before `src`. The edits keep the header
compiling, so a control fails because the result is wrong, not
because the build fails.

- `console_mode_unit_fold_z_mut`: `fold` stops one short of
  `'Z'`; `fold_upper_z` then expects `'z'` and gets `'Z'`.
- `console_mode_unit_answer_missing_mut`: device type 1
  passes through instead of answering missing;
  `answer_missing_1` then expects `missing` and gets `pass`.
- `console_mode_unit_answer_series_s_mut`: device type 6
  answers the Series X value instead of Series S;
  `answer_series_s_6` then expects `0x60` and gets `0x64`.
- `console_mode_unit_fill_query_invalid_mut`: data without a
  size pointer succeeds instead of returning `status_invalid`;
  `fill_query_data_no_bytes` then expects 87 and gets 0.
- `console_mode_unit_fill_query_short_mut`: a 3-byte buffer
  is accepted instead of reporting more data;
  `fill_query_short_buffer` then expects 234 and gets 0 with
  the value written.
- `console_mode_unit_fill_get_flag_mut`: flags without
  `rrf_rt_reg_dword` succeed instead of returning
  `status_wrong_type`; `fill_get_rejects_no_dword_flag` then
  expects 1630 and gets 0.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/console_mode_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^console_mode_unit' -V
```
