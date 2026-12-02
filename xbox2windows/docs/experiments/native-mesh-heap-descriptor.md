# Slot 57 mesh heap descriptor load

The stable slot 57 profile `9482ea4411e1e03f` (version 5, heap SGPR 23,
`validate_uint_heap_reads`, views s16..s19 for roots 0..3) reaches the mesh
frontend with `req_72e1909e13df6f66.m57`. The captured MS is the exact part
the profile carries, so `compile_dxil gfx1013-raw-ms` reproduces the run's
refusal byte for byte.

## Decoded form

At code offset `+0x614` the program issues

    s_load_dwordx8 s[56:63], s[12:13], s22

SMEM op 3 (eight dwords), immediate offset 0, SGPR offset s22, base s12:s13
where s12 was copied from the heap SGPR s23 and s13 is the constant 0. The
preceding `s_lshl_b32 s22, s22, 5` proves the byte offset is a multiple of 32,
and the result feeds `image_load v[19:21], v11, s[56:63] dmask:0x7
dim:SQ_RSRC_IMG_1D unorm` at `+0x700`.

## Contract

The mesh heap branch behind `validate_uint_heap_reads` accepted only
`i.op == 2` (one four-dword typed-buffer descriptor). It now also accepts
`i.op == 3`, the eight-dword texture descriptor, with the same address rules:
no immediate offset, an SGPR offset inside the SGPR range, a constant zero high
word and the destination range check. A root-provided selector still records
`heap_fetches`; a GPU-selected selector that is a proven multiple of 32 keeps
the fetch opaque and records only the heap slot:

- the fetch records `bytes >> 5` by its pc for a consumer that brings its own
  descriptor contract. The eight destination words stay symbolic; none of
  their field bits are available, so a numeric read keeps refusing (for
  example `unbound numeric SGPR s33` for word 1 and `s37` for word 5);
- with `texture_heap_slot_map` the texture branch keeps priority and words 1..3
  stay the guest descriptor metadata from the remap record;
- the consumers still need their own proof: a buffer load needs
  `heap_fetches`/`token_fetches` and an image needs
  `texture_heap_fetches`, so an unmapped selection still refuses.

## Observed

Before this change the request refused at `+0x614: unsupported mesh heap
descriptor address`. After accepting the eight-dword form it refused at
`+0x69c: unbound numeric SGPR s57` because the eight words stayed
`indexed_descriptor`. That refusal is the correct one here: the fetch has
recorded the slot, but the image still needs a consumer that can name the V#
fields. The slot-57 image change supplies that consumer separately; it must
use the recorded slot and keep the words symbolic.

## Fixture

[tests/native_direct_mesh_check.py](../../tests/native_direct_mesh_check.py)
adds the eight-dword heap fetch feeding a typed load (`typed-heap-descriptor-x8`),
a sixteen-dword refusal (`typed-heap-descriptor-x16`) and an unaligned-offset
refusal (`typed-heap-descriptor-unproven`). The GPU-selected form is covered by
`gpu-heap-descriptor-x8-typed`, `-x8-image`, `-word-1` and `-word-5`, all of
which keep refusing. `mesh-table-wide-load` and `mesh-heap-wide-load` cover a
sixteen-dword write loop against the eight-word record. The texture fixture has
a masked and an unmasked selector; only the slot-map form reads descriptor
word 1 (`s33`) numerically.

**Reproduce** with
`ctest --preset release --no-tests=error -R '^native_direct'` and
`ctest --preset release --no-tests=error -R '^native_fixed_mesh57_warp$'`.

