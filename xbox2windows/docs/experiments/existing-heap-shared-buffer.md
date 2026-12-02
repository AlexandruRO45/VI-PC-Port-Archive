# Overlapping logical buffers in one existing heap

Refs [#3676](https://github.com/R0Y00/Xbox2Windows/issues/3676), item (e).
The standalone fixture opens a committed 128 KiB `MEM_PRIVATE` allocation with
`OpenExistingHeapFromAddress` and places one cross-adapter UAV-capable buffer over the whole
allocation. Its 256-byte logical views start at `0x100` (A) and `0x180` (B).
They share `[0x180, 0x200)` and meet raw descriptor alignment.

1. The CPU writes A and then B with distinct patterns. Two GPU copies read all 64 dwords
   of each view into a result buffer. A's second half must contain B's first half.
2. A compute dispatch writes B's first 32 dwords through its raw UAV. After the fence,
   the CPU checks those bytes at A's overlap offset and at B's base directly through the
   `VirtualAlloc` pointer. It also checks the full allocation for unexpected writes.
3. A dispatch writes A's second half through A's raw UAV. A UAV barrier on the placed
   buffer orders a second dispatch that reads B's first half through B's raw UAV and
   copies those values to B's second half. The CPU checks the echo and the full allocation
   after the fence.

The offset control binds B's UAV at byte zero. It requires the overlap checks to fail and
verifies that the write changed only bytes in `[0x000, 0x080)`. Run the executable with
`--warp --corrupt-offset` or `--hardware --corrupt-offset` to see the mismatch and exit code 3.

## Reproduce

Run from a Windows PowerShell prompt in the repository root. Set `XBOX2WINDOWS_ADAPTER`
to a substring of the desired physical adapter's name when selecting a specific GPU.

```powershell
. .\tools\dev.ps1
cmake --preset dev
cmake --build --preset dev --target existing_heap_shared_buffer_check
ctest --preset dev --no-tests=error -R '^existing_heap_shared_buffer_' -V
cmake --preset release
cmake --build --preset release --target existing_heap_shared_buffer_check
ctest --preset release --no-tests=error -R '^existing_heap_shared_buffer_' -V
```

The test prints the adapter, driver, Windows build, and debug-layer status. It enables
the debug layer when installed, treats debug-layer errors as failures, and reports a
capability skip (77) when support for existing heaps is missing. The PR smoke preset
includes both WARP cases.
