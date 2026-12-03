# Native mesh image loads

The direct mesh compiler lowers 32-bit `image_load` and `image_load_mip` from the
slot 86 Texture1D heap map and from bound Texture1D, Texture2D and Texture2DArray
SRVs. Mesh heap records in `t0,space1` are 16 bytes. Word 0 holds a Texture1D
heap index and words 1–3 hold guest descriptor metadata. The separate pixel
map serves 2D and 2D-array textures.

The loads pack the channels selected by `dmask` into consecutive VGPRs.
Narrowed EXEC preserves the incoming values of inactive lanes. The instructions
use integer texel addresses for either UNORM setting and accept the GLC, DLC
and SLC read hints. Table loads require a full eight-dword SRV record declared
in the guest root or reflected container. The mesh table binder requires a
float-compatible view of the declared dimension. R128, A16, D16, LWE and TFE
are refused.

```powershell
cmake --preset dev
cmake --build out/build/dev --target compile_dxil startup_indirect_draw_indexed -- -j 6
ctest --preset pr --no-tests=error --output-on-failure -R "^native_mesh_image_contract_ir$"
ctest --test-dir out/build/dev --no-tests=error --output-on-failure -R "native_mesh_image_contract_ir|native_direct_mesh|native_direct_container"
```

Repeat the configure, build and directory-based CTest command with `release`.
The new fixture compiles 14 source-built mesh shaders and disassembles their
validated DXIL. It verifies the texture binding, coordinate and mip operands,
selected channels, and preservation of neighboring VGPRs. Its 29 refusal
controls exercise descriptor provenance, table ranges, register bounds and
unsupported operands. The fixture measures translation and DXIL validation.
