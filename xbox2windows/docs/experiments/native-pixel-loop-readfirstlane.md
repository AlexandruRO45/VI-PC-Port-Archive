# Wave-uniform readfirstlane in native pixel loops

A pixel loop can carry its counter over the back edge in a VGPR and read it
back with `v_readfirstlane_b32`. Inside a loop, the direct gfx1013 pixel
compiler knows a value's stage-input dependencies only after every block and
back edge has been emitted. It used to refuse each such read with
`graphics readfirstlane requires a wave-uniform reaching value`.

The pixel compiler now records the reads in a loop and checks them after the
loop's dependencies are complete, as it already does for loop branch conditions.
A read is accepted when its value depends on no stage input. Every loop branch
has already passed the varying check, so all lanes take the same path and hold
the same value. A read is refused if the shader uses a quad-coverage vote, or if
the stage binds a UAV, since a lane can observe its own writes. Vertex loops and
reads outside loops keep the existing rule.

The source-built fixture translates two loops: a plain counter and a counter
chosen at a scalar-branch join. Each draw checks an 8×2 target against its trip
count, and the wrong count is the mismatch control. Four controls refuse a read
of a position-derived value, a value that becomes varying on the second trip, a
value written in a CMPX arm before the loop, and a uniform counter in a stage
that writes a UAV. The same loop with the store but no readfirstlane translates.

```powershell
cmake --build --preset dev --target compile_dxil offscreen_check native_pixel_ir_dump
ctest --preset dev --no-tests=error -V -R '^native_pixel_loop_readfirstlane_'
```

The draws need shader model 6.6. On Windows 10, configure with
`OFFSCREEN_AGILITY_620_DIR` and `OFFSCREEN_WARP_DIR`. Refs #3814.
