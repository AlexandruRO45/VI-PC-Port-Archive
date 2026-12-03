# Native pixel live-mask kills

The native gfx1013 pixel frontend recognizes a wave64 alpha-test sequence
that saves active EXEC in an aligned SGPR pair `sK`. The reaching save must
survive every instruction before the compare. The only branches in the
recognized program are the matched `s_cbranch_scc0` guards.

```asm
s_mov_b64 sK, exec
; Alpha calculation
v_cmpx_lt_f32 sA, vX
s_andn2_b64 sK, sK, exec
s_cbranch_scc0 dead
s_and_b64 exec, sC, sK
; Lane-local tail
exp mrt0 ... done
s_endpgm
dead:
s_mov_b64 exec, sK
exp null done vm
s_endpgm
```

CMPX writes the kill bits to EXEC. ANDN2 removes those bits from `sK`.
The DXIL discards where the comparison is true and carries the conjunction of
initial raster coverage and every surviving comparison forward. The two SGPR
words remain opaque, and the wave-wide SCC result expires with the guard.
The guard and its terminal null export are elided because a guest wave with
no survivors has no observable output. Chained guards can share that dead
tail and narrow the same live mask.

Either operand order in the AND restore is valid when `sC` is the proven
saved exact entry coverage. A move from `sK`, or an AND of `sK` with itself,
preserves the coverage mode of the active mask. When that mask still includes
WQM helper lanes, only local ALU and terminal color or depth exports are
admitted. With exact coverage, the suffix can also read supported buffers
or textures at explicit LOD and perform a raw DWORD atomic add. The atomic
predicate combines the surviving coverage bit and the existing bounds
check. The frontend refuses derivatives, DPP, LDS, stores, numeric mask use
and an EXEC restore that could revive a killed lane.

## Reproduction

Use the Windows developer shell and an `INTAKE_PYTHON` environment with
the repository's development requirements. The same commands apply to
`release` with the preset name changed.

```powershell
cmake --preset dev -DINTAKE_PYTHON=<path-to-python.exe>
cmake --build --preset dev --target compile_dxil offscreen_check native_pixel_ir_dump
ctest --preset pr --no-tests=error --output-on-failure -R '^native_pixel_live_mask_kill_controls$'
ctest --preset dev --no-tests=error -V -R '^native_pixel_live_mask_kill_(warp|hardware)$'
```

The [source-built fixtures](../../tests/native_pixel_live_mask_kill_check.py)
validate 12 DXIL cases and cover 28 expected refusals. The GPU tests compare 126
color pixels across six draws and 1,024 depth pixels after two kills with a
whole-quad saved mask. Four raw counter draws require 12 increments for each
single split kill, 6 for two chained kills, and 0 when all pixels are killed.
The inverted color reference differs on all 21 pixels, and a depth reference
that omits the second kill differs on 64 pixels. A counter reference of 21
must fail with an actual value of 12.

Debug and Release runs on Windows 11 build 26200.9974 used DXC 1.9.2602.17
and the Microsoft Basic Render Driver (`1414:008c`, 10.0.26100.9818) and
NVIDIA GeForce RTX 5080 (`10de:2c02`, 32.0.16.2140). The D3D12 debug layer
was unavailable. These readbacks cover synthetic draws through the desktop
test harness. Part of #3814.
