# Mesh image_load through a full table descriptor

The slot 57 capture `req_72e1909e13df6f66.m57` reaches `+0x700` after the
eight-dword heap descriptor load of
[native-mesh-heap-descriptor.md](native-mesh-heap-descriptor.md):

    image_load v[19:21], v11, s[56:63] dmask:0x7 dim:SQ_RSRC_IMG_1D unorm

The descriptor is a complete guest V# read from the resource heap, not a
texture heap slot-map record, so the existing image branch (which requires
`layout.texture_heap_slot_map`) refused it.

## Lowering

A mesh image branch now handles the full-V# form when
`!layout.texture_heap_slot_map`:

- the instruction must be an `image_load` (op 0) with `dim 1D` (0),
  `dmask 0x7`, `unorm` set, no LWE/TFE/R128/reserved bits, no cache-policy
  or descriptor base bits in word 1, a destination inside the VGPR range and
  eight descriptor words in range;
- the descriptor symbol must be an `indexed_descriptor` of the resource heap at
  offset 0 whose eight words share its fetch pc and offsets 0, 4, ..., 28. The
  fetch must be recorded by `heap_fetches` or `heap_descriptor_slots`; the
  words stay symbolic and an overwritten word keeps refusing;
- the slot comes from the fetch: a root-proven selector uses the same
  `heap_fetches` guard as the typed path, records a
  `mesh_heap_reads` entry and takes `and(root, mask)`; a GPU-selected fetch
  uses the `bytes >> 5` slot recorded by the eight-dword load;
- the load binds `createHandleFromHeap(slot)` as a Texture1D
  (`annotateHandle { 1, 1033 }`) and issues `textureLoad.f32` at mip 0 with
  the VGPR coordinate, writing the three integer channels.

Four-channel loads, other dimensions, missing UNORM, a mismatched coordinate or
an unmatched descriptor still refuse with `unsupported mesh image load or
descriptor`.

## Observed

With #3754's corrected head the capture refuses at `+0x69c: unbound numeric
SGPR s57`: `s_bfe_u32 s22, s57, 0x2001e` reads descriptor word 1 to build the
image coordinate. The full-V# branch is covered by source-built fixtures with
a constant coordinate; reaching `+0x700` needs a contract that supplies the
real V# field bits.

## Fixture

[tests/native_direct_mesh_check.py](../../tests/native_direct_mesh_check.py)
adds `mesh-image-full-descriptor`: an eight-dword heap fetch behind a masked
root selector drives the 1D UNORM load, and the IR must hold
`createHandleFromHeap`, one `textureLoad.f32` at mip 0 and the three
extracted channels exported through POS0.x. `mesh-image-full-descriptor-root`
and `-gpu` cover the root-proven and GPU-selected fetch paths without a slot
map. `mesh-image-unsupported-dimension` flips the dimension to 2D and must
refuse; `mesh-image-four-channel-without-map` is the dmask-15 control.

Observed on the captured MS with the v5 profile layout: the `+0x700`
`image_load` refusal is gone. The next refusal is
`+0x7c0: unproven mesh entry register 287`, the full `v31` read after the
`v_fma_mixlo_f16` / `v_fma_mixhi_f16` pair.

**Reproduce** with
`ctest --preset release --no-tests=error -R '^native_direct'` and
`ctest --preset release --no-tests=error -R '^native_fixed_mesh57_warp$'`.

