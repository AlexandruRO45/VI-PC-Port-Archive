# GPU-write to CPU-read visibility reference

This note defines a small protocol for comparing one memory-visibility case between Windows and an authorized Xbox development environment. The Windows fixture runs the production linear-buffer placement and queue wrappers. The console procedure uses the same synthetic bytes. Neither result is accepted as a substitute for the other until both have been recorded.

The question is bounded to one placed buffer. A compute dispatch writes a 4 KiB range. The CPU then waits for the fence value the title would observe and reads the original CPU address of that range. The check must also read the bytes immediately before and after the range.

## Synthetic test vector

The Windows fixture uses a five-page allocation of 64 KiB pages. The first three pages are neighbours. The final two pages form the 128 KiB placed buffer. The GPU writes the 4 KiB range at byte offset `0x18000` inside that buffer.

All values are 32-bit words. For a tag seed and a zero-based word index in the buffer, the expected word is:

```text
pattern(tag, index) = tag_seed ^ (index * 0x9e3779b1)
```

The vector uses these seeds and the initial contents below.

| Name | Seed or value | Initial contents |
|---|---:|---|
| neighbour | `0x6e656967` | The three pages before the buffer. |
| filler | `0x66696c6c` | Every word in the two-page buffer outside the write range. |
| P | `0x50505050` | Every word in the 4 KiB write range before dispatch. |
| G | `0x47474747` | Every word of the dispatch source, indexed with the destination's buffer word index. |
| key | `0x5a5a5a5a` | XOR operand in the compute shader. |

The shader stores `pattern(G, index) ^ key` at buffer byte offset `0x18000 + (index - 0x6000) * 4` for buffer word indices `0x6000` through `0x63ff`. On a backing where the GPU write is visible through the title address after the fence, all 1,024 words at that address become `pattern(G, index) ^ key`. On the kept-default fallback used when a GPU-written buffer cannot share its title pages, a title alias that does not map the default resource remains `pattern(P, index)`. The three neighbour pages must remain `pattern(neighbour, index)`. Words outside the write range in the buffer must remain `pattern(filler, index)`. The window from byte `0x17fc0` through `0x17fff` and the window from `0x19000` through `0x1903f` are explicit guard bytes.

## Windows oracle

Build the fixture and run one path at a time. `share` exercises a shared private allocation and the XMem fallback where sharing the title pages is refused. `copy` requests copying at submit, so this GPU-written case exercises the runtime's decision to keep the default backing instead of accepting an unsupported copy. `refusal` forces the adapter feature gate to report no existing-heap support. The hardware runs skip with code 77 when no physical adapter is available, and `share` can skip when the adapter reports no existing-heap support.

```powershell
cmake --build --preset dev --target linear_buffer_backing_check
ctest --preset dev --no-tests=error -R '^gpu_cpu_visibility_reference_' -V
```

For one adapter and path:

```powershell
$env:XBOX2WINDOWS_ADAPTER = '<adapter name or index accepted by the harness>'
.\out\build\dev\linear_buffer_backing_check.exe hardware copy --reference
```

The bounded rows are `reference.after` and `reference.before`. `reference.after` reads through the title alias after the submission fence completes. `reference.before` holds the GPU work behind a queue wait, checks that the alias still contains `P`, opens the gate, waits for completion and repeats the check. Each row prints one of these classifications:

```text
Windows contract expected=visible
Windows contract expected=stale (title alias keeps its old bytes)
```

The `visible` result requires all 1,024 written words to match `G ^ key`. The `stale` result requires all 1,024 words to retain `P`. Both require every neighbour and filler guard to remain unchanged. Each reference dispatch also copies its GPU-written range to a fixture readback slot in the same submission. That control must contain `G ^ key` before a `stale` title alias can count as a result. These labels describe the current Windows harness only. They are not a console verdict.

### Windows result at this change

On Windows 11 build 26300, with a Debug MSVC build and the debug layer off, all six reference entries pass. The adapters were in-box WARP `10.0.26100.10068` and an AMD Radeon RX 9060 XT with driver `32.0.32029.2010`. No entry skipped.

| Path | Pool | Result after the fence |
|---|---|---|
| `share` | private | `visible` |
| `share` | XMem | `stale`, kept on the default backing |
| `copy` | private | `visible`, kept on an aliased default backing |
| `copy` | XMem | `stale`, kept on the default backing |
| `refusal` | private | `visible`, kept on an aliased default backing |
| `refusal` | XMem | `stale`, kept on the default backing |

Every `stale` row has `GPU readback G ^ key`, so the dispatch ran. The full `linear_buffer_backing_` family also passes 30 of 30 in this build, including its negative controls. A requested debug-layer pass could not start because the D3D12 debug layer is not installed on this host. The console result remains `unmeasured`.

## Console reference run

An authorized developer can run the same vector from an out-of-repo GDK environment. The local GDK extraction is referred to here as `$gdk`. Do not copy headers, libraries, executables or generated GDK output into the repository.

1. Build a source-only test application in `$gdk` that creates the five-page allocation through the console memory API and maps the three neighbour pages and the two-page buffer. Initialise the bytes with the vector above.
2. Place one 128 KiB buffer at the buffer address with `CreatePlacedResourceX` and `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`. Use a source-built compute shader that performs the single DWORD XOR store at the vector range.
3. Record the target range, the 64 guard bytes before it and the 64 guard bytes after it through the CPU address before submitting.
4. Submit the dispatch through the title-style queue path, signal a fence value from that queue and wait on that fence value through the CPU path the title uses. Record the exact fence protocol in the run log.
5. After the wait returns, read the same CPU address again. Compare all 1,024 words with `G ^ key`, the stale alternative `P`, the three neighbour pages with `pattern(neighbour, index)`, and both guard windows with their filler patterns. Keep an independent GPU readback outside this base comparison when the implementation can produce one, so a stale CPU alias is not confused with a dispatch that never ran.
6. Write a title-neutral JSON or text report outside the repository with the adapter, build revision, fence protocol, backing mode, target classification and guard result. Record `unmeasured` when a required step is unavailable.

The comparison accepts a console result only after the same target and guard bytes have been captured. A Windows `visible` or `stale` row establishes the Windows contract at the tested commit and adapter. The console row establishes only the console behavior at the recorded revision and access path.

## Scope

This protocol covers one buffer, one compute dispatch and one queue-to-CPU fence observation. It does not cover multiple aliases, several queues, resource release and reuse, explicit cache operations or texture layout. A later readback implementation needs a separate, measured proposal and its own negative control.
