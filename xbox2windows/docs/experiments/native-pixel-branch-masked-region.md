# Branches in masked pixel regions

The direct gfx1013 pixel lowerer uses per-invocation DXIL branches for matching
SAVEEXEC or an EXEC intersection and restore with forward control flow inside
an arm. This includes nested masks and uniform scalar diamonds. It also
supports wave64 CMPX with EXECZ skips. VGPR values merge through PHIs at
reconvergence. Scalar writes from an arm, VCC and SCC expire at the arm
boundary because the guest can execute scalar instructions if any lane
enters the arm.

A forward edge may bypass a region and land on its restore if the reaching
saved mask already equals the edge's EXEC. The proof follows all paths from a
dominating EXEC copy. A nested one-arm CMPX can also use its enclosing arm's
restore when the enclosing EXECZ edge already goes there. For a straight-line
CMPX with no EXECZ, the inline predicate ends on the final instruction
preceding the restore. The join receives valid VGPR values from every edge.

Branches entering an arm, crossing between arms or going backward are
refused, and the new control-flow path requires an acyclic graph. Narrowed
arms also refuse exports, early termination, LDS, fetches,
derivative-dependent image operations, DPP, buffer writes and atomics. The
saved EXEC must survive every path, and a two-arm partition must reach its
complement with the original THEN mask.

## Reproduce

From an x64 Visual Studio PowerShell session, point `INTAKE_PYTHON` at the
repository's Python test environment. Substitute `release` for `dev` to
repeat the same build and suite with optimizations.

```powershell
cmake --preset dev -DINTAKE_PYTHON="$PWD/out/pe-env/Scripts/python.exe"
cmake --build --preset dev --target compile_dxil offscreen_check native_pixel_ir_dump
ctest --preset pr --no-tests=error --output-on-failure -R '^native_pixel_branch_masked_region_controls$'
ctest --preset dev --no-tests=error --output-on-failure -R 'native_pixel_branch_masked_region|native_pixel_cmpx|native_pixel_compare_mask|native_graphics_wqm|native_direct_container'
```

The source-built fixtures validate 22 shaders through the native IR dump and
DXC and check 21 refusal diagnostics. Each GPU test compares all four words
of every pixel in 22 8×2 draws. The nested draws split by row and column to
exercise all four predicate combinations. Each draw also uses a wrong
reference with one changed pixel. The test expects the exact mismatch
coordinate and a count of one.

The test build uses base revision `f365f125` plus the patch for this
experiment, MSVC 19.44.35230 and Windows 11 build 26200.9974. The adapters
are Microsoft Basic Render Driver (10.0.26100.9818) and NVIDIA GeForce RTX
5080 (32.0.16.2140). The D3D12 debug layer is unavailable on this host.

The fixtures exercise branch shapes corresponding to the two refusal buckets
in #3814. Coverage of the 416 stages reported there has yet to be measured
with this change.
