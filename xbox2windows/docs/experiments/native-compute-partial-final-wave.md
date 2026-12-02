# Partial final waves in direct compute

The direct compute compiler supports multi-wave groups whose last guest wave has fewer than 32 or 64 lanes.
SM 6.6 [WaveSize(32)](https://microsoft.github.io/DirectX-Specs/d3d/HLSL_SM_6_6_WaveSize.html) still applies
to the host shader. An adapter must support 32-lane waves, including when the guest uses wave64.

The compiler rounds the physical group up to the guest wave width and emits it as a 1D group. The existing
wave rank orders host waves by the minimum flat group index in each wave. Combining the rank with the host
lane index gives each physical lane a distinct logical index. The compiler reconstructs X, Y and Z from that
index using the guest dimensions. This gives each full guest wave exactly its width in lanes and puts indices
outside the guest group at the end of the last wave. The manifest records the original dimensions. Dispatch
still counts whole threadgroups.

The entry EXEC words are full for preceding guest waves and contain the low `threads % width` bits for the
last wave. Both host halves of a wave64 receive the same two words. Scalar instructions can still write raw
EXEC. The immutable lane mask gates vector writes, memory side effects, ballots and first-lane selection
after such writes. MBCNT counts the explicitly supplied bits before the current lane. TG_SIZE_EN encodes
the guest wave number in bits [11:6], bit 31 for the first wave, and the rounded-up guest wave count.

Padded lanes participate in the host barriers. Wave64 gives both halves a scratch slot, even when the upper
half has zero guest lanes. Its ballot publishes zero for an empty half, and first-lane reads select a
candidate using the valid EXEC bits. Conditional control flow combined with a group barrier is refused
for partial groups, including the barriers used by wave64 half exchange and LDS lowering. Lane reads
and writes need a constant index that exists in every wave. DPP and permlane forms
retain their source-group alignment checks, and implicit derivatives require complete guest quads.
DS shuffle and append forms and the legacy HLSL profile remain unsupported for partial multi-wave groups.

The source-built fixtures check emitted DXIL, runtime manifest publication, and GPU readback against a
CPU reference. They cover 1D, 2D and 3D groups, initial EXEC words and populations, comparisons, lane
access, quad permutations and an LDS exchange across waves. Every unused UAV word is checked. The
full-EXEC control reports 32 lanes in the 16-lane tail and must fail the normal readback comparison.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; . .\tools\dev.ps1
cmake --build --preset dev --target compile_dxil offscreen_check
ctest --preset dev --no-tests=error -R '^native_partial_final_wave_' -V
```

The WARP test returns 77 if the adapter lacks 32-lane waves. To run it on such a host, configure the
preset with `OFFSCREEN_WARP_DIR` and `OFFSCREEN_AGILITY_620_DIR` pointing to the x64 DLL directories
from Microsoft.Direct3D.WARP 1.0.22 and Microsoft.Direct3D.D3D12 1.620.2.
