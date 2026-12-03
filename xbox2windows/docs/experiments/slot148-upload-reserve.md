# Upload pages behind list slot 148 when the device refuses one

The console builder module fills 32-byte records through the pointer command-list slot 148 returns
and does not check it. On 1 December 2026 a local full-stack run of the x64 build stopped at
164.71 s on a second-chance access violation inside that module, at `+0x1cef4`. The build was a
local integration of `main` at `e1161e43` with the changes of #3728. The faulting
instruction was `mov [rcx+rsi], rax`, the first 8-byte store of the record loop, with `rcx = 0`
(the allocation) and `rsi = 0` (the record index): the write went to address 0 and the reported
parameters were `0x1` (write) and `0x0`.

## The null producer

The line logged immediately before the stop named it:

    x2w-render slot148 list=... stage=CreateCommittedResource hr=0x8007000e bytes=560 alignment=16 pageBytes=65536 open=1 closeFailed=0 device=1 recording=1

`x2w_upload::Arena::allocate` (`src/startup_stubs/list_upload_pages.h`) creates one desktop
upload page per recording on the first request, and `CreateCommittedResource` returned
`E_OUTOFMEMORY` for a 64 KiB page. The arena then returned an empty allocation, slot 148 returned
null, and the title's first record store faulted. The same reporting interval logged DirectStorage
`out of memory` and a list `Close` failure with `0x8007000e`, so the process was out of memory
rather than the builder asking for a bad size.

The 60 ms before the store also carried six first-chance C++ exceptions (`0xe06d7363`) and
repeated first-chance access violations at `d3d12_xs.dll+0x595f15`. The latter are the runtime's
own readability probes (`x2w_local::readable`, `src/startup_stubs/local_log.h`) against title
addresses, each handled in place; neither group names where the null came from.

## Stack

The trap log scans the stack for addresses inside loaded modules instead of unwinding. Its nearest
entries in the builder module were `+0x1c667`, `+0x13a32`, `+0xd772`, `+0xec7e` and
`+0x216e1`, then title frames at `+0xfe4ff2`, `+0xfe4f6c` and `+0x3261900`. The scan also
lists `d3d12_xs.dll+0x6290`, which is the first byte of a nine-byte function
(`mov [rbx],rax; add rsp,0x20; pop rbx; ret`), so that entry is a candidate rather than a return
address. No PDB exists for that local build, so the builder frames stay raw module offsets.

## Change

A request that no page can back is now served from a bounded, process-wide CPU reserve:

- `Allocation::cpu_only` marks the slice. It is writable, zeroed, aligned, and carries `gpu = 0`.
- `CpuReserve` asks for one region with `VirtualAlloc` (4 MiB, falling back to 256 KiB and then
  64 KiB) when an upload page first succeeds, so the memory exists before the run needs it.
- `Arena::range` and `Arena::translate` only see page-backed allocations, so a reserved range has
  no desktop address. The index-view, root-SRV and indirect-record paths already refuse a range
  they cannot map. A graphics root SRV falls back to the existing 64 KiB title-memory copy path,
  because the reserve is readable CPU memory.
- Slot 148 logs `-> CPU reserve, no GPU address` or, once the reserve is spent, `-> no memory at
  all`. The presentation heartbeat reports the slice count and bytes.

The producer therefore stops handing the builder a null pointer; the records it writes never become
a desktop address, so nothing reads them as upload memory.

## Commands and results

Local Windows x64 Release build (`cmake --preset release`, MSVC 14.44, Windows 11 26200):

```powershell
ctest --preset release --no-tests=error -R '^startup_upload_reserve$' -V
ctest --preset release --no-tests=error -R '^(startup_upload_reserve|startup_upload_arena_warp|startup_upload_lifetime_warp|startup_slot148_acceptance_warp|startup_resource_budget_warp_debug0|startup_indirect_draw_indexed_warp|startup_indirect_translated_indexed_upload_warp|startup_list_dispatch|startup_list_dispatch_native_warp|startup_address_srv_warp|upload_reservation|cpu_srv_upload)$' -V
```

Result: 12 passed, 0 failed, 0 skipped, including the source-built
[tests/startup_upload_reserve.cpp](../../tests/startup_upload_reserve.cpp) control and the existing
WARP slot 148 acceptance test. The WARP arena test still gets a desktop address for a valid
allocation and still refuses a null device, a zero size, a zero alignment and a non-power-of-two
alignment.

## Limits

- The reserve adds no memory back to the recording. The recording still has no desktop upload page,
  so any GPU read of those records depends on the existing title-memory copy path.
- Once the 4 MiB reserve is spent, slot 148 returns null again and the fault can recur. That case is
  logged as `-> no memory at all`.
- The fixture exercises the arena and the builder's store pattern without a device; it does not run
  the title. A fresh full-stack run needs to show whether the stop moves past this site.

