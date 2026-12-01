# Unit, malformed-PE boundary, and mutation tests for x2w_runtime_patch

`x2w_runtime_patch` in
[`src/startup_stubs/runtime_gpa_patch.h`](../../src/startup_stubs/runtime_gpa_patch.h)
lists which PE imports the gaming-runtime proxy notices:
`GetProcAddress` from any module, `QueryApiImpl` only from
`xgameruntime.dll`, on the regular import table and (flagged
`delay_import`) on the delay-import table, with ordinal thunks
ignored and malformed images stopping the walk. The source itself
is unchanged by this change; only tests are added. The existing
`tests/startup_runtime_gpa_patch_check.cpp` coverage is untouched,
and the new check uses the disjoint `runtime_gpa_patch_unit` prefix
so test names do not collide.

[`tests/runtime_gpa_patch_unit_check.cpp`](../../tests/runtime_gpa_patch_unit_check.cpp)
includes only `startup_stubs/runtime_gpa_patch.h` and exercises the
header directly. No GPU, no device, no loader and no title data is
needed: the check is portable C++17 and header-only against `src`.
Every case builds its synthetic PE32+ image directly in a
`std::vector<unsigned char>` (little-endian byte writes, no
`reinterpret_cast` of image data) and every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, so a `WILL_FAIL`
mutation control fails loudly instead of passing silently.
[`tests/runtime_gpa_patch_unit_meta_check.py`](../../tests/runtime_gpa_patch_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux, and compiles each of the six CMake
mutation copies the same way.

The canonical image is 0x800 bytes: DOS stub (`MZ`, `e_lfanew`
0x80), NT headers (`PE\0\0`, PE32+ magic 0x20B), the import
directory at 0x200 and the delay directory at 0x400.
`xgameruntime.dll` imports `GetProcAddress`, `QueryApiImpl`, an
ordinal thunk aliasing the `GetProcAddress` hint, and a second
`GetProcAddress`; `kernel32.dll` imports `QueryApiImpl` (rejected)
and `GetProcAddress`; the delay table imports `QueryApiImpl` and
`GetProcAddress` from `xgameruntime.dll`. The full image yields
6 hits: 3 + 1 + 2.

## dll_is_xgameruntime

- `dll_exact_lower`: `"xgameruntime.dll"` matches.
- `dll_mixed_case`: `"XGaMeRuNtImE.DlL"` matches case-insensitively.
- `dll_upper_case`: `"XGAMERUNTIME.DLL"` matches case-insensitively.
- `dll_nullptr`: a null name is rejected.
- `dll_empty`: an empty name is rejected.
- `dll_short_prefix`: `"xgameruntime.dl"`, `"xgameruntime"` and
  `"x"` are rejected. The names are runtime `std::string`s, not
  literals, so the compiler cannot prove `name[17]` is out of
  bounds for a short literal and warn on the header's own suffix
  check.
- `dll_extra_suffix`: `"xgameruntime.dll2"`,
  `"xgameruntime.dll "` and `"xgameruntime.dllx"` are rejected.

## Import names and classify

- `import_gpa_case_sensitive`: `"GetProcAddress"` matches;
  `"getprocaddress"`, `"GetProcAddres"`, `"GetProcAddress "`,
  null and empty are rejected.
- `import_query_case_sensitive`: `"QueryApiImpl"` matches;
  `"queryapiimpl"`, `"QueryApiImp"`, null and empty are rejected.
- `classify_gpa_any_dll`: `GetProcAddress` classifies as
  `get_proc_address` from `kernel32.dll`, from a null DLL name,
  and from `xgameruntime.dll`.
- `classify_query_only_xgameruntime`: `QueryApiImpl` classifies as
  `query_api_impl` from `xgameruntime.dll` and from
  `XGAMERUNTIME.DLL`, and is rejected from `kernel32.dll`,
  `other.dll` and a null DLL name.
- `classify_rejects`: `"SomethingElse"` is rejected, a null import
  name and a null kind pointer are rejected, all-null inputs are
  rejected, and a rejection leaves `kind` unchanged.

## readable_range and c_string_in_image

- `readable_null_and_zero_bytes`: a null base and zero bytes are
  rejected; one byte at RVA 0 is readable.
- `readable_rva_beyond`: an RVA past the image, an RVA at the
  image end with one byte, a huge RVA, and an empty image are
  rejected.
- `readable_overflow_guard`: RVA 90 with 20 or 11 bytes past a
  100-byte image is rejected, as is a `SIZE_MAX` byte range;
  90 + 10 fits exactly.
- `readable_exact_end`: the whole image, the last byte, and
  `rva + bytes == image_size` are readable.
- `c_string_nul_at_last_byte`: a string ending at the last byte
  and an empty string at the last byte are accepted.
- `c_string_unterminated`: a string with no NUL before the end of
  the buffer, an RVA at or past the image end, and a null base are
  rejected.

## Layout

- `layout_structs`: `sizeof(DosStub)` is 64 with `e_lfanew` at
  offset 60, `sizeof(DataDir)` is 8, `sizeof(ImportDesc)` is 20,
  `sizeof(DelayDesc)` is 32, and `sizeof(Thunk64)` is 8 (the
  header also static-asserts these).

## visit_imports

- `visit_regular_imports`: the image without a delay directory
  yields 4 hits with exact kind, first-thunk RVA, DLL name,
  import name and `delay_import == false`, including the second
  `GetProcAddress` after the ordinal thunk.
- `visit_delay_imports`: the full image yields 6 hits; the two
  delay hits are `QueryApiImpl` at first-thunk RVA 0x4C0 and
  `GetProcAddress` at 0x4C8, both with `delay_import == true`.
- `visit_ordinal_skipped`: with the first thunk rewritten as an
  ordinal aliasing the `GetProcAddress` hint, the walk yields 5
  hits, none at first-thunk RVA 0x2B0, and the named thunks after
  the ordinal are still visited.
- `visit_bad_dos_magic`: `e_magic` 0x5A4E and 0 yield no hits.
- `visit_negative_lfanew`: `e_lfanew` -1 and -64 yield no hits.
- `visit_bad_pe_signature`: a PE signature of 0x4551 and 0 yield
  no hits.
- `visit_pe32_rejected`: optional-header magic 0x10B (PE32) and
  0x107 (ROM) yield no hits.
- `visit_truncated_headers`: a 32-byte image (short DOS stub), a
  0x100-byte image (short NT headers), and `e_lfanew` 0x700 (NT
  headers past the image) yield no hits.
- `visit_sparse_descriptor_skipped`: a descriptor with a null
  name but live thunk tables, inserted between the two real
  descriptors, adds no hits; the walk still yields 6.
- `visit_unterminated_hint_skipped`: a hint string with no NUL
  before the end of the image drops one hit only (no hit at
  first-thunk RVA 0x2B8); the named thunks around it are still
  visited, for 5 hits.
- `visit_custom_classifier_registry`: an always-false classifier
  yields no hits, and a classifier accepting only
  `"SomethingElse"` as `Kind::registry` yields exactly one hit
  (first-thunk RVA 0x2C0, `xgameruntime.dll`, `delay_import ==
  false`).
- `visit_null_and_empty_image`: a null base, an empty image, and
  a 32-byte zero image yield no hits and no callbacks.
- `visit_zero_descriptor_terminates`: an all-zero first
  descriptor stops the regular walk, leaving only the 2 delay
  hits.
- `visit_import_dir_size_zero`: a zero-size import directory
  yields delay hits only, and a zero-size delay directory yields
  regular hits only.

## Mutation controls

[`tests/cmake/runtime_gpa_patch_unit.cmake`](../../tests/cmake/runtime_gpa_patch_unit.cmake)
registers one CTest test per case plus `runtime_gpa_patch_unit_all`,
and six `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`src/startup_stubs/runtime_gpa_patch.h` with one guard dropped (the
fragment fails configure if the anchor is gone), and runs the case
that guard must catch. The edits keep the header compiling, so a
control fails because the result is wrong, not because the build
fails.

- `runtime_gpa_patch_unit_dll_suffix_mut`: the DLL-name suffix
  check is gone; `dll_extra_suffix` then accepts
  `"xgameruntime.dll2"`.
- `runtime_gpa_patch_unit_query_gate_mut`: `QueryApiImpl` is
  accepted from any DLL; `classify_query_only_xgameruntime` then
  accepts it from `kernel32.dll`.
- `runtime_gpa_patch_unit_pe32_magic_mut`: the PE32+ magic check
  accepts PE32 instead; `visit_regular_imports` then finds 0 hits
  in a PE32+ image.
- `runtime_gpa_patch_unit_ordinal_skip_mut`: ordinal thunks are
  no longer skipped; `visit_ordinal_skipped` then reads the
  ordinal's low bits as a name RVA and finds 6 hits instead of 5.
- `runtime_gpa_patch_unit_delay_flag_mut`: delay imports are
  reported as regular imports; `visit_delay_imports` then finds
  the delay hits with `delay_import == false`.
- `runtime_gpa_patch_unit_readable_range_mut`: `readable_range`
  drops its byte-count guard; `readable_overflow_guard` then
  accepts RVA 90 + 20 bytes past a 100-byte image.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/runtime_gpa_patch_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^runtime_gpa_patch_unit' -V
```
