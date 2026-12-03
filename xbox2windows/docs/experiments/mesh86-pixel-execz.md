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

The native pixel frontend also recognizes the wave64 live-mask sequence
`v_cmpx_*_f32`, `s_andn2_b64 sK, sK, exec` and `s_cbranch_scc0` to a null
export. After WQM entry, `s_and_b64 exec, sC, sK` restores surviving exact
coverage when `sC` holds the saved entry mask. A move from a live mask saved
in WQM supports a lane-local export suffix. See
[native pixel live-mask kills](native-pixel-live-mask-kill.md) for the
coverage proof and draw fixtures.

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
observed their direct dispatch calls. At the time of that sample, all scene
dispatches stopped at resource binding. One needed a 128-byte root SRV with no
mapped backing. The other three needed a large placed buffer view whose desktop
backing did not
alias the guest memory or have a verified GPU producer. Visible scene output
remains unverified.

## Material placed-buffer backing

A native Mesh86 material SRV on a placed buffer whose desktop backing does not
alias title memory no longer stops the bind. The material path adopts the
existing committed desktop resource through the linear-buffer refresh path
(`linear_buffer_backing.h`): the first submission before a consumer copies the
title range, later submissions compare 4 KiB blocks and copy contiguous changed
runs (runs separated by at most one block are merged; more than 1024 runs fall
back to one span). The consumer queue waits for the refresh fence, and a refresh
waits for earlier tracked submissions. The placed backing is reused, so adoption
adds no default-heap VRAM. A submitted copy or bound UAV makes the
desktop bytes authoritative and stops the refreshes.

The source-built fixture places a 64 KiB buffer at an unaligned title address,
so slot 133 keeps a committed default backing. Two raw SRVs at offsets 0 and
`0x8000` are read by one compute dispatch; the readback distinguishes the two
values. Changing one title word changes only that SRV's value, and the refresh
copies four bytes; two disjoint changed words copy two four-byte runs. Sentinels
outside the placed range stay unchanged. The controls refuse an out-of-range
record, a record over the raw-SRV limit, a UAV view token and a released
resource. The fixture reports one adopted backing and no linear placement.

```powershell
ctest --preset release --no-tests=error -R '^startup_mesh86_material_backing_(warp|hardware)$' --output-on-failure
ctest --preset release --no-tests=error -R '^startup_mesh86_material_backing_mutant_(warp|hardware)$' --output-on-failure
ctest --preset release --no-tests=error -R '^startup_mesh86_material_backing_provenance_(warp|hardware)$' --output-on-failure
```

The mutant keeps the bytes visible at adoption; both normal tests must pass and
both mutant tests must fail (the CTest entries use `WILL_FAIL`).

A GPU write submitted before the first material bind is remembered by
`note_gpu_write` even when linear-buffer tracking is off; adoption then fails
closed with the named refusal instead of refreshing the GPU bytes from stale
title memory. The provenance control seeds a GPU copy while tracking is off,
resolves the first material view (refused) and verifies the GPU bytes survive.
A write performed outside the shim, for example through a desktop list that
bypasses the copy slots, is still not visible. The changed-run comparison runs at each submit
over the whole resource and the first refresh copies it whole, so a 174 MiB
resource still costs a 174 MiB compare per submission even when few bytes
changed. The fixture measures refresh bytes and the reused backing; it does not
measure frame time or peak VRAM against the DXGI budget on a title scene.
+
## Presented-frame proof (#3641)

`tests/startup_mesh86_present_check.py` publishes the constants-only pair of
`tests/startup_indirect_mesh.hlsl`, then records one slot 86 DispatchMesh with
groups (1,1,1) into a 4x2 RGBA8 target with three attachments. It reads the
target back before composition, composites the target as plane 0 with the
window's selection (`composite_steps`) and compositor (`PlaneCompositor`), and
reads the presented plane back. The same frame without its ExecuteIndirect
call must leave both frames at the clear colour.

The fixture also records the sampled draw's root SRV shape (a 128-byte window
with no mapped backing). The published constants-only profile refuses that
root before any record or submission, so the first refusal is reported apart
from the colour evidence. The target and presented readbacks live in the
fixture; the runtime adds no readback, allocation or CPU wait to the normal
rendering path.

`X2W_MESH86_PRESENT_TRACE=1` (also `X2W_D3D12_TRACE_DIRECT_MESH=1`) adds at
most 48 rows per stage and prints the record, close and submit stages of one
recording:

```text
x2w-mesh86-present record list=... recording=... guest_pso=... pso=... mesh86=... groups=1,1,1 groups_known=1 root=... targets=3 format=28
```

The close and submit rows repeat the list pointer and recording ID. The record
row reads the group counts from the title's argument record. Without the
switch the runtime takes one cached environment check per recorded mesh draw
and prints nothing.

```powershell
ctest --preset release --no-tests=error -j1 -R '^startup_mesh86_present_(warp|hardware)$' --output-on-failure
```
