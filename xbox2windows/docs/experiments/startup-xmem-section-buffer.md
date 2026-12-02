# D3D12 and xmem lease tests for xmem_section_buffer.h

`x2w_startup::XMemSectionBuffer` in
[`src/startup_stubs/xmem_section_buffer.h`](../../src/startup_stubs/xmem_section_buffer.h)
opens a leased xmem section as a placed D3D12 resource: `open()` pins
the caller's range through the `xmem.dll` lease exports
(`x2w_xmem_lease_section`, `x2w_xmem_release_section`,
`x2w_xmem_match_section`), maps the section window, opens it with
`OpenExistingHeapFromAddress`, and places a cross-adapter buffer over
it. The destructor is the only release path: it drops the buffer and
heap, closes the section handle, unmaps the view and releases the
lease. The class has no `release()` method, so idempotence is checked
through the shim: a second release of the same lease id refuses. The
header itself is unchanged by this change; only tests are added.

[`tests/startup_xmem_section_buffer_check.cpp`](../../tests/startup_xmem_section_buffer_check.cpp)
takes `<warp|hardware> <xmem.dll> [<case>]` (hardware honoring
`XBOX2WINDOWS_ADAPTER` and exiting 77 when no hardware adapter is
available; WARP never skips; a device without existing-heaps support
also exits 77). It never links the shim: the DLL path is passed
cleanly as argv[2] and loaded with `LoadLibraryW`, so the
missing-DLL case runs before the load. Two adjacent 64 KiB pages are
mapped through `XMemVirtualAlloc` / `XMemAllocatePhysicalPages` /
`XMemMapPhysicalPagesScatter` exactly as in
`tests/xmem_section_lease_check.cpp`. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero; usage errors exit 2.

- `refuse_missing_dll`: `open()` before the `xmem.dll` is loaded must
  fail, pin nothing and create no buffer. It needs only the D3D12
  device, so it runs before `LoadLibraryW`.
- `refuse_null_device`: a null device must fail and pin nothing.
- `refuse_zero_address`: address `0` must fail and pin nothing.
- `refuse_zero_size`: zero bytes must fail and pin nothing.
- `refuse_overflow`: `UINT64_MAX - 100` with 4096 bytes must fail.
- `refuse_bad_version`: lease version `UINT_MAX` must fail, since the
  shim pins only version 1.
- `refuse_cpu_address`: an address in the CPU window (not the mirrored
  range) must fail and pin nothing.
- `refuse_unmapped_tail`: `mirror + 2 * page - 16` with 32 bytes must
  fail, since the tail crosses into an unmapped page. A merely
  unaligned start is valid instead: both valid cases use a non-zero
  `first_byte` (`0xf000` / `0xf800`) inside the first mapped page.
- `refuse_accept`: the accept predicate returns false. `open()` must
  fail and create no buffer, the lease must already be pinned at that
  point, and the destructor must release it: afterwards the shim no
  longer matches the lease id, a second release refuses, and the range
  pins again as a new lease.
- `refuse_stale_match`: accept unmaps the mirrored pages and returns
  true. `open()` must still fail, because the final
  `matches(address)` check sees the backing changed under the lease;
  the buffer must not match its address, the destructor must release
  the stale lease, and the pages map back afterwards.
- `refuse_reopen`: a second `open()` on an instance that already holds
  a lease must fail and leave the first buffer, its GPU address and
  its lease untouched (a GPU fill/readback still works through it).
- `valid_single_page`: a one-page lease (`first_byte 0xf000`, 4096
  bytes) opens successfully with a window of exactly one page,
  reports `gpu_address()` as the placed buffer plus `first_byte`,
  matches through the shim, passes a GPU fill of `0x5A` (the CPU
  mirror sees it) and a CPU write (`i ^ 0x3C`, the GPU readback sees
  it), releases exactly once through the destructor, and re-acquires
  through a new instance (`0xA5`) afterwards.
- `valid_multi_page`: a two-page lease (`first_byte 0xf800`, 4096
  bytes, crossing the page boundary) opens with a window of exactly
  two pages and passes the same fill/readback (`0xC3`, re-acquire
  `0x96`).

## Mutation controls

[`tests/cmake/startup_xmem_section_buffer.cmake`](../../tests/cmake/startup_xmem_section_buffer.cmake)
registers the `_warp` and `_hardware` tests (`TIMEOUT 60`,
`SKIP_RETURN_CODE 77`) and five `WILL_FAIL TRUE` controls, mirroring
`era_physical_owns_last_page_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`xmem_section_buffer.h` with one targeted edit (the fragment fails
configure if the anchor is gone), and runs the case that edit must flip.
Every edit keeps the check compiling, so a control fails because the
guard accepts the bad open (or refuses the valid one), not because the
build fails.

| Control | Targeted edit | Control case |
| --- | --- | --- |
| `startup_xmem_section_buffer_accept_mut` | drops ` \|\| !accept(lease)` | `refuse_accept` |
| `startup_xmem_section_buffer_matches_mut` | drops ` && matches(address)` | `refuse_stale_match` |
| `startup_xmem_section_buffer_reopen_mut` | `if (lease.id \|\| !device` becomes `if (!device` | `refuse_reopen` |
| `startup_xmem_section_buffer_destructor_mut` | `release_(version_, lease.id)` becomes `false` | `refuse_accept` |
| `startup_xmem_section_buffer_bytes_mut` | `bytes_ = bytes` becomes `bytes_ = 0` | `valid_single_page` |

`refuse_accept` kills two mutants through different assertions: the
accept mutant makes `open()` succeed, while the destructor mutant
leaves the lease pinned after the instance is destroyed, so the
post-destruction match still succeeds. The bytes mutant stores a zero
length, which the shim refuses in `matches()`, so only the valid
single-page open fails. The early guards (`!device`, `!address`,
`!bytes`, the overflow check) have no mutant of their own: dropping
any of them does not flip its case, because the shim pin (or the
device query) refuses the same range afterwards, so those guards are
defence in depth and their cases pin the refusal, not the guard.

## Checks

[`tests/startup_xmem_section_buffer_meta_check.py`](../../tests/startup_xmem_section_buffer_meta_check.py)
audits the contract on Linux with no device: the C++ cases and their
loud failures (exact messages and return codes 0/1/2/77), the fragment
wiring (both adapters, the shim DLL path, all five controls, the
`d3d12` / `dxgi` links, the configure-time anchors), this note, and
the Linux list entry
([`tests/checks/python-linux/startup_xmem_section_buffer.txt`](../../tests/checks/python-linux/startup_xmem_section_buffer.txt)).
It also runs the case matrix against a Python transliteration of
`open()` plus its destructor and kills all 5 targeted mutations, each
with its designated control case. A scratch-copy self-audit of the
meta check itself (6 mutations: a flipped case expectation, a dropped
C++ case, a dropped `WILL_FAIL TRUE` control, a missing header anchor,
a wrong list entry, a missing note needle) is killed 6/6 with exact
`FAIL:` messages.

Run the Linux checks with:

```text
/tmp/pe-env/bin/python -B tests/startup_xmem_section_buffer_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Windows execution (MSVC, D3D12) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^startup_xmem_section_buffer' -V
```
