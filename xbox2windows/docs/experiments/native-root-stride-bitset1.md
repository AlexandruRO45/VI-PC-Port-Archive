# Root SRV stride bit set with `s_bitset1_b32`

A raw root-buffer V# built from a root SRV address can set its byte stride to one in two ways. Both set bit 16 of
the high address word:

```
s_or_b32      s1, s1, 0x10000   ; already mapped to root_stride_one_high
s_bitset1_b32 s1, 16            ; now mapped to the same symbol
```

`byte_descriptor_field` maps `s_bitset1_b32 <root address high>, 16` to `root_stride_one_high`, so the descriptor
reaches the existing stride-one path (word 2 `0xffffffff`, word 3 `0x11014fac`). Unlike `s_or_b32`, `s_bitset1_b32`
does not write SCC. The compute and mesh code generators leave SCC unchanged for it. Any other bit, the low address
word or `s_bitset0_b32` keeps the previous refusal, `unbound numeric SGPR`.

## Checks

- `tests/native_direct_mesh_check.py`: the `s_or_b32` and `s_bitset1_b32` forms of a mesh root SRV read compile to
  identical DXIL. A compare before the stride write reaches a later `s_cselect_b32` only in the `s_bitset1_b32`
  form. Bit 15, the low word and `s_bitset0_b32` are refused.
- `tests/native_direct_container_check.py`: the same for a compute root descriptor. The `s_or_b32` form stores
  SCC; the `s_bitset1_b32` form does not. Bit 15 is refused.
- Controls: without the source change, both checks fail with `unbound numeric SGPR` (`s27` in the mesh check, `s5`
  in the compute check). With the SCC lines reverted, the two SCC assertions fail.

## Local requests

On 24 slot 86 mesh requests from one local start-up capture, the translator stopped with
`native compute +0xf0: unbound numeric SGPR s1` (18) or `s5` (6) at this instruction. The V# reads up to 128 bytes
of root parameter 3. With this change all 24 pass that point. None translates yet. The next refusals are:

| Next refusal | Requests |
|---|---:|
| `unsupported mesh scalar branch destination` (a uniform counted loop with a backward branch) | 18 |
| `unsupported mesh instruction or EXEC state: v_mad_f32` | 3 |
| `raw buffer load needs offen with zero scalar offset and no modifiers` (`idxen offen`) | 3 |

Counts only, from `compile_dxil <dxc> <out> gfx1013-container-ms-texture-heap <request>.m86 <out>.cso`.
