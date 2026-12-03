# Native pixel VCC shortcuts

A guest `s_cbranch_vccz` skips the body when every VCC bit is clear. In a mixed
wave the guest enters the body, but a plain `v_cndmask_b32 dst, dst, candidate, vcc`
keeps the incoming `dst` for clear lanes. The same lanes keep their VGPRs in a
body bracketed by `s_and_saveexec` on the same VCC and a restore of the saved
EXEC. In these cases the direct pixel translator can branch on each invocation's
bit. It requires a closed forward body with local register arithmetic and
expires unguarded scratch writes at the join. The saved EXEC pair and SCC also
expire. Values selected by the new branch retain the condition's input
dependencies at the join.

`s_cbranch_vccnz` skips the body for the entire wave when any bit is set. A
body with an inverted CNDMASK would update clear lanes when executed. In a mixed
wave the guest skips those updates, so the translator still refuses that
projection. It accepts VCCNZ when the condition is wave-uniform. A flat
attribute may differ between primitives in the same wave, and a floating
self-compare can see a NaN. Both keep their input dependencies.

```powershell
ctest --preset pr --no-tests=error --output-on-failure -R '^native_pixel_varying_vcc_branch_controls$'
ctest --preset dev --no-tests=error -R '^native_pixel_varying_vcc_branch_' -V
ctest --preset release --no-tests=error -R '^native_pixel_varying_vcc_branch_' -V
```

The fixture validates source-built gfx1013 pixel containers through DXC. Each
draw checks all 16 pixels and requires the opposite reference to report a pixel
mismatch. The controls also exercise scratch reads, mask clobbers, wrong
polarity, incoming branches, exports, stores, implicit LOD and DPP.
