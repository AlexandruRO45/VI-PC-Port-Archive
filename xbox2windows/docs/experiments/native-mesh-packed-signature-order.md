# Packed mesh PARAM order and EXEC

In the native reflected mesh translator, a packed output record identifies its
first FP16 signature row. A later FP16 row without a record can follow that
anchor when exactly one packed record could own the row. This proof uses
signature register numbers independently of instruction order. Each row still
starts at a fresh source DWORD, and every consumed half must be defined.

With direct allocation, a packed PARAM may precede POS0 or use a separate
`s_and_saveexec_b64` / `s_cbranch_execz` region when the reaching mask is exactly
the flat thread index below the allocated vertex count. The output-count guard
enforces the per-lane write bound. Staged allocation continues to check
attribute coverage against the position mask.

```powershell
cmake --build out/build/dev --target compile_dxil -- -j 6
ctest --preset dev --no-tests=error -R '^native_mesh_packed_(order_dxil|rows_vcc_ir)$'
```

The fixture checks DXIL element IDs, relative columns, and source halves for
out-of-order PARAMs and the allocated-count skip. The refusal controls cover
competing row owners, a missing DWORD, a repeated PARAM and a narrower skip.
These are source-built tests for issue #3703 P2.
