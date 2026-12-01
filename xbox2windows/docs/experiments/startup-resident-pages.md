# Device-free tests for resident_pages.h

`x2w_local::resident_read_write` in
[`src/startup_stubs/resident_pages.h`](../../src/startup_stubs/resident_pages.h)
answers whether every page of `[start, end)` is resident and plain
read-write: valid in the working set, `PAGE_READWRITE` or
`PAGE_EXECUTE_READWRITE`, no guard bit, one `QueryWorkingSetEx` call per
512 pages. It is the destination check behind XCRDAPI
(`src/startup_stubs/xcrdapi.cpp`) and the xmem copy destination
(`src/xmem_mapped_pages.cpp`), and it was untested directly in `tests/`.
The header itself is unchanged by this change; only tests are added.

[`tests/startup_resident_pages_check.cpp`](../../tests/startup_resident_pages_check.cpp)
tests it with no device, using `VirtualAlloc` / `VirtualProtect` /
`VirtualFree` (C++17, `<windows.h>` and `<psapi.h>` only). Every case
touches its pages first so they are resident, and every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero:

- `valid_rw`, `valid_exec_rw`: two touched pages, accepted.
- `unaligned_span`: `[page0 + 0xFFE, page1 + 4)`, accepted; the start
  aligns down to `page0`, so both pages are in range. `unaligned_span_first_corrupt`
  and `unaligned_span_second_corrupt` re-protect one of the two pages
  read-only and are refused, so a corrupt page is caught on either side
  of the boundary. `QueryWorkingSetEx` page-aligns a queried address
  internally, so the `& ~0xFFF` alignment is not what makes this pass:
  the second-corrupt case is what catches a dropped alignment, because
  the walk then steps `0x1000` from `0x...FFE` and skips page 1.
- `large_valid`: 520 touched pages (over 2 MiB), accepted, crossing the
  512-page `QueryWorkingSetEx` batch loop. `large_last_corrupt` re-protects
  page 519, in the second batch, and is refused.
- `reserve_refused`: `MEM_RESERVE` pages, refused. `untouched_refused`:
  committed pages that were never touched, refused: `QueryWorkingSetEx`
  reports them `Valid=0` with `Win32Protection` `0x0`.
- `readonly_refused`, `noaccess_refused`: touched pages re-protected
  `PAGE_READONLY` / `PAGE_NOACCESS`, refused. `guard_refused`: a touched
  page re-protected `PAGE_READWRITE | PAGE_GUARD`, refused: on Windows 11
  `QueryWorkingSetEx` reports it `Valid=0, Bad=0, Win32Protection=0x0`,
  so the protection check already refuses it. The case never
  touches the page again, since that would raise
  `STATUS_GUARD_PAGE_VIOLATION` and clear the guard.
  `mixed_boundary_refused`: a read-write page followed by a read-only
  page, refused across the boundary.
- `empty_range`: `start == end` is accepted (the loop never runs).
  `inverted_range`: `start > end` is accepted for the same reason; callers
  pass `start + bytes`, so this is a defensive edge, not a real range.

## Mutation controls

[`tests/cmake/startup_resident_pages.cmake`](../../tests/cmake/startup_resident_pages.cmake)
registers one CTest test per case plus `startup_resident_pages_all`, and
five `WILL_FAIL TRUE` controls, mirroring
`era_physical_owns_last_page_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`resident_pages.h` with one targeted edit (the fragment fails configure
if the anchor is gone), and runs the case that edit must flip:

| Control | Targeted edit | Control case |
| --- | --- | --- |
| `startup_resident_pages_exec_rw_mut` | drops the `PAGE_EXECUTE_READWRITE` arm | `valid_exec_rw` |
| `startup_resident_pages_step_mut` | steps `0x2000` instead of `0x1000`: every second page is skipped | `mixed_boundary_refused` |
| `startup_resident_pages_readonly_mut` | accepts `PAGE_READONLY` | `readonly_refused` |
| `startup_resident_pages_batch_mut` | `while` becomes `if`: only the first batch is checked | `large_last_corrupt` |
| `startup_resident_pages_align_mut` | drops the `& ~0xFFF` start alignment | `unaligned_span_second_corrupt` |

Two earlier controls were replaced after the Windows run showed they
could not fail: dropping `(protect & PAGE_GUARD)` or `!page_info.Valid`
alone still returns `false`, because `QueryWorkingSetEx` reports both a
guarded page and an untouched committed page as `Valid=0, Bad=0,
Win32Protection=0x0`, and the `(protect & 0xFF) != PAGE_READWRITE` arm
already refuses a `0x0` protection. `guard_refused` and
`untouched_refused` stay as functional tests; the explicit guard and
validity checks in the header are defence in depth, not independently
killable by those cases.

## Checks

[`tests/startup_resident_pages_meta_check.py`](../../tests/startup_resident_pages_meta_check.py)
audits the contract on Linux with no device: the C++ cases and their
loud failures, the fragment wiring (all cases, all five controls, the
`psapi` link, the configure-time anchors), this note, and the Linux list
entry. It also runs the case matrix against a Python transliteration of
`resident_read_write` and kills all 5 targeted mutations, each with its
designated control case.

Run the Linux checks with:

```text
/tmp/pe-env/bin/python -B tests/startup_resident_pages_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Windows execution (MSVC, Win32) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^startup_resident_pages' -V
```

Windows verification of the first head ran 21 tests: the 16 functional
cases passed and `readonly_mut` + `batch_mut` passed, but the other
three `WILL_FAIL TRUE` controls failed, and the run settled two
`QueryWorkingSetEx` behaviours: it page-aligns a queried address
internally instead of failing for an unaligned address, and it reports
both an untouched committed page and a `PAGE_READWRITE | PAGE_GUARD`
page as `Valid=0, Bad=0, Win32Protection=0x0`. The controls above are
the corrected set; the next Windows run settles them.
