# Paired inverse EXEC arms inside a mesh lane skip

Part of #3703, census row E1. Within an open lane skip, a plain supported
32-bit CMPX or a proven `s_and_b64` mask can narrow EXEC before an EXECZ
branch. Its target must be `s_andn2_b64 exec, saved, exec`, with
`saved` denoting the still-valid EXEC of that same enclosing skip. A second
EXECZ leads to a restore of the same pair inside the enclosing skip.

The translator emits the two lane-local arms as a diamond. Each arm receives
the parent register file, and the join knows which edge supplied each VGPR.
The matcher refuses wave-dependent operands, scalar writes, memory operations,
and branches in either arm. A register must have a reaching value on both
edges before it can be read after their join.

The [fixture](../../tests/native_mesh_inverse_check.py) verifies the DXIL phi
and seven refusal controls. The wave32 and wave64 draws exercise both openers
with different colors on the two paths. The wrong reference leaves the inverse
half at its original color and must differ in 512 pixels.

```powershell
ctest --preset dev --no-tests=error -j 1 -R '^native_mesh_inverse_(ir|warp|hardware)$' -V
ctest --preset release --no-tests=error -j 1 -R '^native_mesh_inverse_(ir|warp|hardware)$' -V
```

The private capture delta remains unmeasured.
