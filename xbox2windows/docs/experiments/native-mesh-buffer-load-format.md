# Formatted buffer loads in direct mesh shaders

The mesh translator lowers `buffer_load_format_x`, `_xy`, `_xyz` and `_xyzw` from a bound
descriptor table with four intact V# words. The MUBUF opcode selects the number of consecutive
32-bit VGPR destinations. The supported addressing uses a VGPR element index with `IDXEN`, or
element zero with `IDXEN` clear. The shared decoder requires a zero immediate offset and inline
zero `SOFFSET`, and refuses `OFFEN`, cache hints, status flags, reserved bits and D16. The guest
data format and component selection come from the V# descriptor.
[AMD RDNA 2 ISA §8.1.2–8.1.5](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf#page=65)

The compiler emits one `dx.op.bufferLoad.i32` for the typed SRV and extracts the requested
components in order. Inside an EXECZ skip or a validated SAVEEXEC arm, each destination goes
through the existing EXEC merge. A full-EXEC load from group-uniform inputs before any memory
store makes each written component available to `v_readfirstlane_b32` and group-uniform scalar
control flow. Lane-varying indices still require a per-wave broadcast.
[DXIL specification, Memory accesses and BufferLoad](https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#memory-accesses)

The Mesh86 runtime binder accepts only single-component `R32_UINT` typed views for tables and
heaps. The wider table cases validate offline DXIL. Wider heap loads are refused during
translation, and the existing single-component heap path still requires a validated heap view.

## Reproduce

From the repository root on x64 Windows with the SDK DXC and a prepared Python environment,
build only the compiler and run the mesh and container checks.

```powershell
.\tools\dev.ps1
cmake --preset dev
cmake --build --preset dev --target compile_dxil
ctest --preset pr --no-tests=error --output-on-failure -R '^native_mesh_buffer_load_format_ir$'
ctest --preset dev --no-tests=error --output-on-failure -R 'native_mesh_buffer_load_format_ir|native_direct_mesh|native_direct_container'
cmake --preset release
cmake --build --preset release --target compile_dxil
ctest --preset release --no-tests=error --output-on-failure -R 'native_mesh_buffer_load_format_ir|native_direct_mesh|native_direct_container'
```

The source-built check expects 46 validated DXIL modules and 26 refusals. It checks both guest
wave sizes, each destination width, indexed and element-zero loads, full EXEC and lane skips,
SAVEEXEC joins, uniformity, and the `R32_UINT` heap regression. Refusal controls include
overwritten and unbound descriptors, destinations past `v255`, undefined values after skip,
unsupported instruction flags, and wider heap loads. The check inspects the IR emitted by
`compile_dxil --dump-ir` and disassembles each compiled module with `dxc -dumpbin`.

The patch based on `f365f125` was checked on x64 Windows build 26200 with MSVC 19.44.35230,
Windows SDK 10.0.26100, DXC 1.9.2602.17 and Python 3.14.7. The `pr` selection passed 1/1,
and the `dev` and `release` selections each passed 3/3. Each run of the new test validated
46 DXIL modules and observed all 26 expected refusals, with zero skips.
