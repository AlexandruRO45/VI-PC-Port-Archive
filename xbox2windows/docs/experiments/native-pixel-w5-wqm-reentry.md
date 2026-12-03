# Whole-quad EXECZ joins in native pixel shaders

A straight-line read-only pixel arm can narrow EXEC with `v_cmpx_*`,
`s_and_saveexec_b64`, or `s_and_b64 exec, exec, vcc` and skip to
`s_wqm_b64 exec, s[lo:hi]`. The saved source must hold exact entry coverage
or its whole-quad expansion. Expanding either mask yields the same set of
quads because whole-quad expansion is idempotent. A two-arm region requires
the saved mask to match the incoming EXEC so ANDN2 selects its complement.
Wave32 uses the corresponding `_b32` operations on `exec_lo`.

In a pre-WQM arm, the DXIL predicate intersects the comparison with
`!IsHelperLane()`. This preserves helper VGPR values while covered lanes
execute the arm. The paths rejoin before implicit sampling or a quad read.
The pre-WQM form requires the prologue to leave the helper VGPRs unchanged.
It also accepts an exact restore immediately followed by in-place expansion,
or expansion into an SGPR mask immediately copied to EXEC.

Arm-written SGPRs expire at the join, as does SCC. The proof also excludes
external entries, bypasses, backedges, discarded coverage and writes to
the saved source. Direct expansion of the narrowed EXEC cannot restore an
empty wave. Implicit-LOD samples, quad operations and memory writes stay
outside the arm.

The synthetic controls validate 19 translations through `compile_dxil`,
DXC disassembly and the direct pixel IR dump, and check 23 refusals.
Each GPU test draws eight 8×2 references and repeats each draw with a
deliberately wrong reference. The all-arm, empty-arm and mixed-arm cases
check each covered pixel and its horizontal quad peer. At the triangle edge,
the covered pixel at (4, 0) reads helper pixel (5, 0). It expects the original
position 5.5 in the pre-WQM case and the arm value 1.0 in the post-WQM case.
These fixtures measure translated desktop shader behavior.

With this change based on `f365f125`, on Windows 11 build 26200.9974, the Microsoft Basic Render Driver
(WARP 10.0.26100.9818) and NVIDIA GeForce RTX 5080 (32.0.16.2140)
each matched eight references and reported eight expected mismatches.
The D3D12 debug layer was unavailable on this host.

```powershell
.\tools\dev.ps1
cmake --preset dev -DINTAKE_PYTHON=C:/path/to/venv/Scripts/python.exe
cmake --build --preset dev --target compile_dxil offscreen_check native_pixel_ir_dump
ctest --preset dev --no-tests=error -V -R '^native_pixel_w5_wqm_reentry_'
```
