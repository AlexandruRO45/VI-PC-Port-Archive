# Texture loads through a descriptor table in the mesh frontend

The C++ mesh frontend (`lower_mesh`) accepted image loads only through the Texture1D heap slot map (#3638). Any other
`image_load` stopped with `mesh image load lacks a remapped Texture1D heap contract`, or, without the slot map, with
`unsupported mesh instruction or EXEC state: image_load`.

It now also accepts an `image_load` (MIMG opcode 0, without D16) whose eight descriptor words were loaded from a
descriptor table. Like every other stage, it goes to the shared `image_io`, which:

- checks the opcode, the modifiers and that the eight descriptor words are contiguous and untouched;
- binds the table record as a texture SRV of the encoded dimension;
- emits `textureLoad`.

The slot 86 runtime already resolves such a texture SRV from the table record (`native_mesh86.inl`, 1D, 2D and 2D
array). Under a narrowed EXEC each written channel is marked as a partial write, as buffer loads already are.

The lowering declares the texture with a float result (`Texture2D<float4>`, `textureLoad.f32`), but a table record can
hold an integer view, for example `R8G8B8A8_UINT`. The slot 86 binder therefore checks each material texture record
in `mesh86_table_texture` before it binds or uploads anything. A UINT or SINT view refuses the draw with `native
Mesh86 material texture has an integer format`. An all-zero record still binds a typed null.

## Checks

`tests/native_direct_mesh_check.py`, next to `root-branch`: `s_load_dwordx8` reads a descriptor from table 1, then
`image_load v1, v[1:2], s[24:31] dmask:0x2 dim:2D unorm` reads one channel.

- `table-texture-load` and `-xy` (DMASK 0x3): a `Texture2D` handle and a two-coordinate `textureLoad`.
- `table-texture-load-skip`: the same load into v3 under `v_cmpx` and an EXECZ skip.
- `table-texture-load-skip-read-after`: v3 is 0 for every lane before the skip. Reading it after full EXEC returns is
  refused (`graphics register undefined on an incoming path: 259`), because only some lanes overwrote it.
- `table-texture-load-d16` and `-overwritten` keep `unsupported image dimension or D16` and
  `non-contiguous resource descriptor`.

`startup_mesh86_table_texture_probe_{warp,hardware}` checks the binder side. It creates one `R8G8B8A8_TYPELESS` 2D
texture through the guest API and writes guest SRVs of it into a guest heap. It then runs each 32-byte record through
the binder's check, using the fixture export `x2w_mesh86_table_texture_probe`, which is the same function the binder
calls:

| Record | Result |
|---|---|
| `R8G8B8A8_UNORM`, `Texture2D` | bound |
| `R8G8B8A8_UINT`, `Texture2D` | refused: integer format |
| `R8G8B8A8_SINT`, `Texture2D` | refused: integer format |
| `R8G8B8A8_UNORM`, `Texture2DArray` | refused: does not resolve to the expected SRV |
| all zero | bound (typed null) |

It checks the binding decision only, and submits no draw.

Controls:

- Without the frontend change, `table-texture-load` fails with `unsupported mesh instruction or EXEC state:
  image_load`.
- Without the partial-write marking, `table-texture-load-skip-read-after` compiles, so its expected refusal is
  missing.
- Without the integer-format check, the probe binds the UINT record and fails.

## Local requests

The 18 captured slot 86 requests behind the scalar loop of #3703 use only this form: `image_load` 2D, DMASK 0x2,
unorm, through a table record, about four per program. With #3707 applied on top of `main` (which has #3702 and #3704), all
18 now translate.
Each binds a 2D table texture, four table buffers, root constants, and the 128-byte root SRV of root parameter 3
(#3639). These are counts only, from `compile_dxil <dxc> <out> gfx1013-container-ms-texture-heap <request>.m86
<out>.cso`.
