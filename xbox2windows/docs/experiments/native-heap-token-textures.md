# GPU-selected heap textures through view tokens in native compute (translator, #3023 stage 3, PR 1)

Issue #3023. The native compute translator accepts a texture that the program loads with `s_load_dwordx8` from the directly
indexed resource heap at a byte offset chosen by GPU data (a "heap token texture"). This change is the translator, the
manifest writer, the reader refusal and the fixtures. The runtime still refuses the new manifest lines by name ("heap token
textures are not bound yet"), so no dispatch behaviour changes. The runtime side (binding the token memory, the dimension
table and the host descriptor ranges) is a later change.

## Why a token

The guest computes the descriptor address itself and the title copies descriptors with its own memory copies, so the
translator cannot mirror heap slots. What the title keeps at the descriptor address of a registered view is a 32-byte view
token: word 0 the magic `0x56573258`, word 1 the view id (a content token has bit 31 set and is not an id). The shader reads
those two words at the guest byte address and maps the id to a host descriptor.

## What the translator does

- A program is eligible when every reached `s_load_dwordx8` from the resource heap with an SGPR offset (a token load) is
  used only as the T# of `image_load`, `image_load_mip`, `image_sample_l`, `image_sample_lz`, `image_gather4_lz` (2D) or
  `image_get_resinfo` of a 1D, 2D or 2D-array view, without D16. A copy, a numeric read, an image field read, a store, a
  comparison, cube or 3D use or a partial use makes the program not eligible; it then keeps today's analysis and its
  refusal text. An eligible program is analysed a second time with the byte address kept in the destination SGPRs
  (`heap_tokens` in `transfer()` and `parse()`).
- The load handler requires an immediate offset and a proven SGPR offset (`constant` or `masked`) that are multiples of 4,
  writes `so + imm` to the eight words, and bypasses the heap view contract: the contract exists because the runtime cannot
  vouch for the view kind of a GPU-selected slot, and this route checks it on every execution.
- Per image instruction of dimension `d`: `valid = word0 == magic && id < count && dims[min(id, count - 1)] == 1 + d`;
  the handle is `ResourceDescriptorHeap[valid ? base(d) + id : null]` (kind 1, 2 or 7, `nonuniform` false: every lane loads
  the same address). When `!valid`, the first lane of the wave adds one to a miss counter (`waveIsFirstLane`, `atomicBinOp`), but only when the wave has an
  active guest lane (`waveActiveBallot` of EXEC is not zero); a wave that reaches the instruction with EXEC = 0 counts nothing.
- Five more `b0` words follow the stride words: `base1d`, `base2d`, `base2da`, `count`, `null`. Three runtime-provided views
  (root parameter `compute_heap_token`): the token memory (`heap_token_srv`, a raw SRV), the dimension table
  (`heap_token_dims_srv`, a raw SRV with one uint per view id: 0 none, else 1 + the image dimension) and the miss counter
  (`heap_token_miss_uav`, a raw UAV). They take the first SRV and UAV registers after the stride views, because the module
  names the registers while it is lowered.
- Manifest lines: `srv N heaptok`, `srv N heaptokdims`, `uav N heaptokmiss`, `udsrc K heaptok base1d|base2d|base2da|count|null`.
  `native_compute_output_revision` is 2: a request with such a load was refused before and is published now, so the
  same request changed meaning. Every published manifest of revision 1 then reads as "another compiler revision; rebuild
  it", also those without a token load, which differ only in the `native` marker line; they are rebuilt once. The native-only
  route (no manifest reader) refuses a program with token words with the same text as the manifest reader,
  `heap token textures are not bound yet`. The root signature of the pipeline sets `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` for them.

## Tests

- `native_heap_token_texture_controls`: compiles source-written requests; checks the published manifest, the module's heap
  handle, wave-first-lane and atomic add, and each consumer or address shape that keeps today's refusal text or gets a new one
  (`heap token byte offset has no proven 4-byte aligned range`, `unaligned heap token immediate byte offset`).
- `native_heap_token_texture_warp` and `_hardware`: the rig runs 1D, 2D and 2D-array programs on a host heap with one range
  per dimension; a valid token gives the texel of its view and no miss; a wrong magic, an id equal to the count, the largest
  id, an id of another dimension, a content token, id 0 and an empty token give the null texel and one miss per wave. WARP has
  no 32-lane waves and reports 77.
- `native_compute_manifest_reasons` covers the writer; `startup_compute_dispatch_texture` the reader refusal.

## Open

The null slot has one word; a null view of another dimension than the instruction's is not defined by D3D12 for dynamic
indexing, so the runtime change has to provide a null slot that every dimension may read (the fixture uses a null view of the
dimension under test).
