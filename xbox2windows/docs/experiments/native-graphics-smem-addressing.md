# Cache policies on native graphics scalar loads

The direct GFX10 graphics frontend accepts DLC and GLC on supported read-only
`s_load_dword*` and `s_buffer_load_dword*` instructions. DLC is bit 14 of the
first word and GLC is bit 16. The policies change guest cache behavior. For a
read-only binding the DXIL reads the same data at the same address. The
descriptor-provenance and binding checks still apply to each load.

The second word has a 21-bit byte immediate, four reserved bits and a seven-bit
SOFFSET field. `s_load_dword*` can encode a signed immediate. Buffer loads
require bit 20 clear. Graphics lowers the nonnegative range and accepts a
general SGPR or NULL as SOFFSET. The seven-bit field has no inline integer
encoding. Negative immediates, M0, VCC, EXEC, scalar stores, scratch accesses,
timers and cache-management opcodes are refused. Flagged loads also require
DWORD-aligned immediates and the ISA's register alignment and range.
[AMD RDNA 2 ISA, Chapters 7 and 12](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf)
[LLVM GFX10 load encodings](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/llvm/lib/Target/AMDGPU/SMInstructions.td)

The source-built pixel fixtures compare DXIL IR with and without the flags
for all ten opcodes. Each draw selects four distinct DWORDs from its SRV,
including loads with a nonzero SGPR and a nonzero immediate together. The
buffered cases fetch their guest buffer descriptor from a nonzero table slot.
The desktop harness compares all RGBA words of 16 pixels per draw and checks
that a reversed channel reference fails. The controls also verify that direct
compute continues to refuse these cache policies.

```powershell
cmake --build --preset dev --target compile_dxil offscreen_check native_pixel_ir_dump native_compute_ir_dump
ctest --preset dev --no-tests=error -j 1 -R '^native_graphics_smem_addressing_' -V
```

Repeat with the `release` preset. The fixtures measure the supported forms in
isolation. The effect on the stage count in [#3814](https://github.com/R0Y00/Xbox2Windows/issues/3814)
requires a new census.
