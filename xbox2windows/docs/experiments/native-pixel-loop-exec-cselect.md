# SCC-selected EXEC in native pixel loops

[Pixel census row L2](https://github.com/R0Y00/Xbox2Windows/issues/3814#issuecomment-7368270349)
identified `s_cselect_b64 s[lo:hi], exec, 0` as the first refusal in 322
pixel stages after the loop counter work in #3904. It identified the
select's operands and location. The consumer sequences below are
source-built, and their prevalence in that census is unmeasured.

The wave64 pixel compiler accepts the select in a looping shader when
SCC is proven uniform after resolving loop dependencies and EXEC holds
entry coverage or its whole-quad expansion. It tracks each invocation's
bit for CNDMASK and carries the wave-wide nonempty condition separately.
The selected mask can be copied or intersected with EXEC. An intersection
into VCC supplies its nonempty condition to a VCC branch in the same
block. The compiler also accepts AND_SAVEEXEC followed by a forward
EXECZ or SCC0 skip over lane-local ALU to a matching EXEC restore.

Numeric reads of the mask words, clobbered mask halves, odd destinations,
other select operands, varying SCC, and unmatched SAVEEXEC regions stay
refused. Shaders with a UAV or a different EXEC mode require a separate
proof.

```powershell
cmake --build out/build/dev --target compile_dxil offscreen_check -- -j 6
ctest --preset dev --no-tests=error -j 1 -V -R '^native_pixel_loop_exec_cselect_'
```

The fixture inspects the emitted DXIL and draws three variants on WARP and
hardware. Each checks a 7×3 image of `(3, 2, 2, 2)` pixels across three
trips. The wrong reference expects the select to accept the third trip.
