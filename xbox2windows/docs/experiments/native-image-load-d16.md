# Native D16 image loads

The direct DXIL translator lowers D16 `image_load` and `image_load_mip`
using the [mesh image load contract](native-mesh-image-contract.md). Mesh
loads can use the Texture1D heap map or a bound Texture1D, Texture2D or
Texture2DArray SRV. The shared compute and graphics lowerer also emits both
D16 forms for bound 1D, 2D, 3D and array texture views. The existing compute
and graphics runtime table manifests refuse those D16 loads.

DMASK selects the components in channel order. The translation rounds each
float to binary16 with the existing D16 sample conversion and packs two halves
per VGPR, low half first. An odd final component uses the low half and leaves
the high half zero, matching the sample path. A masked mesh load retains the incoming destination
words on inactive lanes. See [the AMD RDNA 2 ISA, section 8.2](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf#page=82).

For live mesh table loads and remaps, the runtime accepts SRV formats already
classified as float-exact by the existing D16 SRV checks. Integer and unproven
formats are refused. The 16-bit UNORM formats need a separate conversion to
avoid double rounding. Cube and MSAA D16 loads, D16 gathers and atomics, and
image status modifiers are outside this direct lowering.

```powershell
cmake --build --preset dev --target compile_dxil
ctest --preset pr --no-tests=error --output-on-failure -R '^native_mesh_image_d16_ir$'
```

The source-built fixture verifies DXIL load and packing data flow, contiguous
and NSA mip addressing, inactive lanes, neighboring VGPRs and refusal
diagnostics. The mesh image contract fixture covers raw and reflected bound
table loads. These fixtures measure translation and DXIL validation.
