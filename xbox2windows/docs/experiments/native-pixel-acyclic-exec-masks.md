# EXEC mask copies and selects in acyclic pixel shaders

[Pixel census row E1](https://github.com/R0Y00/Xbox2Windows/issues/3814#issuecomment-7362244678)
includes `s_cselect_b64 s[lo:hi], exec, 0` and `s_mov_b64 s[lo:hi], exec`.
On base `d2e6a4ed`, source-built selects, a copy in the exact-coverage
tail, and a copy after a CMPX reconvergence all refused with
`undefined graphics register 126`. A plain copy at entry and a copy
after a uniform SCC join already translated. SAVEEXEC consumers of the
new mask sources reached the separate `graphics branch on a wave mask`
refusal. The remaining census count of 175 comes from the private
capture, and the added variants have no measured census delta.

The wave64 pixel compiler uses entry coverage or whole-quad EXEC, with
the exact-coverage predicate where the existing lowering proves it.
The select requires a reaching scalar comparison and wave-uniform SCC.
The result carries one bit per invocation, with both numeric words left
undefined. A write to either half invalidates that mask. At a CFG join,
every incoming path must define the pair before its lane bit can reach
a consumer.

A same-block copy or select, optionally intersected with another lane
mask, can feed a one-armed AND_SAVEEXEC with a forward EXECZ skip and a
matching restore. A reaching unmodified copy of the current base EXEC
can also serve as a same-mode restore. Unproven or partitioned EXEC,
unknown SCC, raw numeric reads, and unproved or clobbered mask pairs
stay refused.

```powershell
cmake --build out/build/dev --target compile_dxil offscreen_check -- -j 6
ctest --preset dev --no-tests=error -j 1 -V -R '^native_pixel_acyclic_exec_masks_'
```

The fixture checks emitted DXIL and compares all 16 pixels per draw on
WARP and hardware. Its cases include true and false selects, a pair
copy across a uniform branch, exact-coverage and post-CMPX captures,
lane-varying AND, and matching SAVEEXEC and restore paths. Each draw
also rejects a deliberately wrong image.
