# Mesh `v_readfirstlane_b32` at a converged full-EXEC join

The direct C++ mesh frontend refused `v_readfirstlane_b32` of a VGPR when no
uniform proof reached the read, even at a branch join where guest `EXEC` was
full. The refusal was
`unsupported mesh instruction or EXEC state: v_readfirstlane_b32`; it was
reported at `+0x330` and `+0x378` in the slot 57 variants, including a read
after a branch join (#3416).

Under full guest `EXEC`, lane 0 is active in every guest wave. Broad-casting
that lane's value is therefore the exact `v_readfirstlane_b32` result, and the
translator already has one shared-memory word per guest wave for the copy. The
remaining condition is convergence: no open branch arm, lane skip or pending
branch edge, so every wave reaches the barrier in the same order. A
wave-varying SCC or VCC branch that rejoins at full `EXEC` is accepted even
when its condition is not group-uniform; the join is converged and lane 0 is
active in each wave. A narrowed `EXEC`, an open arm, a pending edge or a source
outside the VGPR class is still refused.

`tests/native_direct_mesh_check.py` pins the generated DXIL for a branch join
with a per-wave SCC condition and its two shared reads, plus the negative
control that narrows `EXEC` at the same join. `tests/native_mesh_readfirstlane_check.py`
builds the gfx1013 mesh fixture with and without that join, reads lane 0 of two
guest waves back through the draw path, and swaps the wave values as a
mismatching control.

```powershell
. .\tools\dev.ps1
ctest --test-dir out\build\dev --output-on-failure -R '^(native_direct_mesh|native_mesh_readfirstlane_(warp|hardware))$'
```

Result on Windows 11, Debug build, WARP adapter `Microsoft Basic Render Driver`
vendor `0x1414` device `0x008c`, driver `10.0.26100.10068`, mesh shader tier
`0xA`, WARP lane count 4: both tests passed in `275.72 s`; 2/2, zero skips.
`native_direct_mesh` exercises branch-join acceptance and narrowed-`EXEC`
refusal without a device. `native_mesh_readfirstlane_warp` reports
`pixels=1024 mismatches=0` for the straight-line and branch-join fixtures, and
`mismatches=1024` for each swapped control.

The same readback test passed on an AMD Radeon RX 9060 XT (vendor `0x1002`,
device `0x7590`, driver `32.0.32029.2010`) with mesh shader tier `0xA` and host
wave widths 32 and 64. All four fixture/control pairs matched for wave32 and
wave64 with `pixels=1024 mismatches=0`, and every swapped control produced
`mismatches=1024`. `native_mesh_readfirstlane_hardware` passed in `89.69 s`;
the D3D12 debug layer was unavailable in this run. The remaining hypothesis is that
the same acceptance clears the captured slot 57 requests at `+0x330`/`+0x378`;
that census has not been rerun here.
