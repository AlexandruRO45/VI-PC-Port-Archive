# Slot 86 pixel EXECZ and heap bindings

`compile_dxil ... gfx1013-mesh86-ps req_<key>.ps86 <desktop-ps.cso>` reads
the reflected pixel program and the D3D12 root signature in the corresponding
`req_<key>.root`. The root describes the guest user-data slots, including the
position of the primitive mask after the directly indexed heaps.

The pixel frontend lowers a forward `EXECZ` shortcut over a closed read-only
arm to a per-pixel branch. It verifies the reaching EXEC save and the matching
restore, keeps vector results from the lane's actual arm, and expires scalar
scratch that may have been skipped. The classifier accepts scalar buffer
reads and explicit-LOD texture reads inside the arm. A control-flow edge that
enters the arm independently or a write that clobbers the saved EXEC keeps the
original refusal. The fixture also checks a read-only arm following a scalar
loop.

The `s_and_saveexec_b64` that opens such an arm, with or without an ELSE
arm, may take its mask from a lane-mask expression. The expression can be
an "if not" (`s_xor_b64` with the inline constant -1, or `s_not_b64`) of
VCC or of a compare pair, or `s_and_b64`, `s_or_b64` or `s_andn2_b64` of two
such masks, also chained. Each operand must reach back to a plain `v_cmp_*`
in the same straight-line run as the SAVEEXEC, with no branch, branch target
or EXEC write in that run. Each pixel branches on its own bit of the
expression. The numeric pairs are unavailable after the operation.
`tests/native_pixel_saveexec_masks_check.py` draws each shape and checks the
refusals: XOR with 1 or with a 32-bit literal, an odd pair or VCC_HI, an
unproven or overwritten pair, a class compare, and control flow or an EXEC
write inside the run.

The offline profile reports the binding requirements it uses:

- A raw buffer SRV at `t1, space1` maps texture heap slots to two physical
  indices per record, for Texture2D and Texture2DArray. Record zero contains
  the typed null indices, and record `n+1` describes guest slot `n`. The lookup
  is bounded by the raw view's complete records.
- A sampler descriptor table at `s0, space1` holds 2048 entries. A fixed
  sampler load must be 16-byte aligned and select slot 0 through 2046.
  Slot 2047 remains the dynamic lookup's fallback.
- A raw SRV at `t<root parameter>, space2` supplies the original bytes of a
  guest descriptor table if the program reads image descriptor words 1
  through 3 as scalar shift or bitfield operands. The typed texture SRV
  has a separate binding.

The frontend also supports a matched packed FP16 interpolation pair when the
prologue selects round toward zero. Each signature row starts at a DWORD
boundary. The second interpolation pass consumes a widened signature value
and writes only its selected half of the guest VGPR. A later full-width read
requires both halves to be defined.

`gfx1013-mesh86-ps-quad` is an offline experiment for the helper-coverage
branch. It recognizes the horizontal sum and vertical exchange of the
helper bits that proves all four pixels in a quad agree on the condition.
The branch uses that quad's vote on desktop, so two quads that shared a
guest wave can choose different arms. The strict profile keeps its refusal
when it cannot preserve the guest wave vote.

## Texture1D runtime validation

`mesh86_cache.py --prove-texture1d-map <dxc>` publishes a version 5 marker for
a desktop pair whose only additional resource binding is the mesh map at
`t0, space1`. It verifies that every direct heap index comes from word zero
of an aligned 16-byte record and that the resulting Texture1D SRV is used by
TextureLoad. The proof rejects reads of the other three words. The native
rendering path below uses the C++ translator's stage binding records for
mixed resources.

The runtime extends the mesh-visible root and compacts registered Texture1D
views into a private shader-visible heap. Address-backed views reuse the
linear console-layout upload path. It retains each draw's immutable map,
descriptor heap and textures until the command-list recording retires.
An empty slot selects a typed null. A raw hardware Texture1D descriptor
without a resolved view is refused. This profile builds a snapshot per draw.

The synthetic draw checks desktop PSO creation and reads back a triangle
using a resident Texture1D, an address-backed sRGB Texture1D with a padded
row, and a typed null.

```powershell
ctest --preset release --no-tests=error -R '^native_direct_container$' --output-on-failure
ctest --preset release --no-tests=error -j1 -R '^startup_indirect_mesh_cache_texture_map_(warp|hardware)$' --output-on-failure
```

## Native runtime bindings

With `X2W_NATIVE_MESH86=1` and `X2W_NATIVE_SHADERS` pointing to the DXC
directory, slot 86 derives the desktop root from the C++ MS and PS translation
of the guest request. DXIL assembly uses the normal C++ shader cache. Each
stage packs its recorded guest root constants into its own `b0`, so a guest
constant block at `b500` can feed both stages. `X2W_NATIVE_MESH86_QUAD=1`
enables the experimental pixel coverage branch for this runtime path.

The direct `DispatchMesh` (command-list slot 129) and indirect mesh paths resolve
material buffers and texture SRVs from the current
guest root tables, keep the typed mesh-buffer selector at its original heap
index, and copy the remapped texture slots into recording-owned tables.
Texture metadata uses the selected view's dimensions and relative mip levels.
Fixed PS samplers use static root samplers. The PS sampler table uses the
recording's snapshot of the bound guest sampler heap.

`X2W_D3D12_TRACE_DIRECT_MESH=1` samples the bound pipeline, group counts,
recording ID and queue submission. A material buffer refusal identifies the
stage, shader register, guest root parameter and byte offset, and gives the
first failed check. Explicit committed buffer SRVs use their registered D3D12
resource. Verified GPU-backed views can span more than 16 MiB up to the
desktop raw SRV limit.

Indexed raw loads in either stage use a reflected table SRV with a dword-aligned
record stride up to 2,048 bytes. The runtime checks the live buffer's stride
against the reflected stride and binds the complete record range as a raw SRV.
`ctest --preset dev --no-tests=error -R '^startup_mesh86_indexed_raw_' -V`
checks exact pixels with both native buffer descriptors and structured view
tokens, plus clear-only results for stride mismatches and missing backing.

A local runtime sample created and selected four desktop Mesh PSOs and
observed their direct dispatch calls. All sampled scene dispatches stopped at
resource binding. One needed a 128-byte root SRV with no mapped backing. The
other three needed a large placed buffer view whose desktop backing did not
alias the guest memory or have a verified GPU producer. Visible scene output
remains unverified.
