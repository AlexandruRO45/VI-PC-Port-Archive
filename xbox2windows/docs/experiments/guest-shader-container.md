# Unit, refusal, and mutation tests for guest_shader_container

`x2w::read_guest_shader_container`,
`x2w::native_shader_identifier`,
`GuestShaderStage::physical_user_sgpr` and
`GuestShaderStage::full_precision_code` in
[`src/guest_shader_container.cpp`](../../src/guest_shader_container.cpp)
parse a DXBC container holding Xbox DXIL/XDAT, XBCH and FSSM
native stages. The source itself is unchanged by this change;
only tests are added.

[`tests/guest_shader_container_check.cpp`](../../tests/guest_shader_container_check.cpp)
calls the entry points directly on synthetic containers built
with the helpers below. No GPU, no device and no dxc.exe is
needed: the check is portable C++17 and links only
`src/guest_shader_container.cpp`
(`src/startup_stubs/inflate.h` is header-only). The zlib
streams are encoded as stored deflate blocks with an Adler-32
trailer directly in C++, so there is no external zlib
dependency. Every mismatch prints `FAIL: <case>: ...` to stderr
and exits non-zero, a valid case pins the exact parsed fields,
and a refusal case pins the exact `std::runtime_error` message.
[`tests/guest_shader_container_meta_check.py`](../../tests/guest_shader_container_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux, and compiles each of the five CMake
mutation copies the same way.

## Container layout

- DXBC: `"DXBC"`, total size at offset 24, part count at 28,
  part offsets at 32, then per part a 4-byte kind, a 4-byte
  data size and the data. A HASH part holds 4 unused bytes
  then the 16 identifier bytes; a PSV0 part holds its size at
  offset 0 and the mesh thread count at offset 40.
- DXIL part data: 24 header bytes, `"XDAT"` at 24, the entry
  count at 28, then 12-byte entries (tag, chunk offset, chunk
  size) at 36. Only tag 13 entries are parsed as native
  stages.
- XBCH: `"XBCH"`, version 3 at 4, zlib payload size at 8,
  inflated size at 16, then the zlib payload.
- FSSM: `"FSSM"`, version 0x101 at 4, body size at 8, then the
  body: layout 6 at body offset 0, slot pointers at body
  offsets 8, 16, 24, 32, 40, 48, 72, 96
  (`0xdeadbeefdeadbeef` means the slot is empty). A slot record
  is 84 bytes: code offset at +0, code size at +8, wave32 word
  at +20 (bit 32), input entries offset at +40, resource
  entries offset at +48, input count at +56, resource count at
  +60, lds bytes at +76, VGPR count at +80 (masked with 1023).
  Graphics I/O follows the record at +84; compute I/O is 16
  bytes at +84+36.
- Signature part data: element count at 0, rows offset at 4,
  then name strings, then rows (24 bytes, or 32 for ISG1/OSG1
  with a stream word first): name offset, index, system,
  component, row, mask, io mask.
- The check builds each stage in its own 8192-byte region
  starting at body offset 256 + index * 8192 (ls 0, hs 1, es 2,
  gs 3, vs 4, ps 5, ms 6, cs 7): the record at the region start,
  graphics or compute I/O at +84, the code at +4096 and the
  resource entries at +6144.

## Identifier, SGPR and full-precision cases

- `valid_identifier_basic`: two V_NOP halves carry the sixteen
  HASH bytes. Each half is an instruction word with its high
  16 bits `0xd580`, an operand word matching
  `(operands & 0xfffe0100) == 0x03fe0100`, and a literal dword;
  the identifier is `{0x77, 0x66, 0x5a, 0xb4, 0x44, 0x33, 0x22,
  0x11, 0x11, 0x22, 0xa5, 0x12, 0x88, 0x77, 0x66, 0x55}`.
- `valid_identifier_short`: an empty code, a 23-byte code and
  a 12-byte (one-half) code all return no identifier.
- `valid_identifier_bad_first_half`: the first half has opcode
  `0xd581` instead of `0xd580`, so no identifier is returned.
- `valid_identifier_bad_second_half`: the second half has
  opcode `0xd581`, so no identifier is returned.
- `valid_identifier_bad_operands_bit`: the first half has
  operand bit 8 cleared, so the mask no longer matches and no
  identifier is returned.
- `valid_sgpr_merged`: ls, hs, es, gs and ms map logical 0 to
  physical 8 and logical 5 to physical 13.
- `valid_sgpr_direct`: vs, ps and cs map logical 0 to physical
  0 and logical 7 to physical 7.
- `valid_full_precision_patched`: a ps stage with code
  `"abcdefgh"` and exports at word offsets 0 and 1 patches to
  `"WXYZ1234"`.
- `valid_full_precision_no_exports`: a ps stage with no
  exports returns its code unchanged.

## Valid container cases

- `valid_vs_basic`: one vs stage (wave32 set, 8 VGPRs, 1024
  lds bytes, the 8-byte code) with the HASH identifier, the
  POSITION input signature (index 0, system 1, mask 15,
  io mask 15), the SV_Target output signature, one input
  (type 1, offset 0, 2 SGPRs, base 4, user data 3, root
  parameter 2) and one resource (type 2, root type 1, offset 8,
  lower bound 16, stride 4, 1 dword, user data 5, root
  parameter 6).
- `valid_ps_basic`: one ps stage with pixel input address
  `0x1000`, depth control `0x2000`, one input attribute
  (usage 2, row 1, mask `0x1f` read back as 15, location 3,
  second row 1, flags `0x80`) and one export patch (target 0,
  word offset 1, `"ABCDEFGH"` over the 16-byte code).
- `valid_ms_stride_mesh_threads`: PSV0 thread count 48 over
  16 vertices and 8 primitives gives mesh group stride 48,
  with clip control `0x55`, threads 24, topology 3.
- `valid_ms_stride_max_vertices`: PSV0 thread count 10 over
  32 vertices and 8 primitives gives stride 32.
- `valid_ms_stride_max_primitives`: PSV0 thread count 10 over
  16 vertices and 64 primitives gives stride 64.
- `valid_ms_threads_fallback`: with no PSV0 part the stride
  falls back to `threads[0]` (24).
- `valid_cs_basic`: one cs stage with rsrc2 `0x1234`,
  threads (1, 2, 3) and one input.
- `valid_graphics_stages`: ls, hs, es and gs in one FSSM,
  in order, with VGPR counts 1..4 and merged SGPR offsets.
- `valid_empty_slots`: an FSSM with every slot
  `0xdeadbeefdeadbeef` yields no stages.
- `valid_hash_wrong_size_ignored`: a 16-byte HASH part is
  ignored, so the vs stage has no container identifier.
- `valid_psv0_small_ignored`: a 40-byte PSV0 part is ignored,
  so the ms stride falls back to `threads[0]` (24).
- `valid_xdat_tag_filter`: XDAT entries with tags 7, 13 and
  99 hold vs, ps and cs chunks; only the tag-13 ps stage is
  returned.
- `valid_signature_isg1`: an ISG1 part with two extended rows
  (TEXCOORD index 1 system 2 component 3 row 4, NORMAL) pins
  every semantic field.
- `valid_signature_osgn`: an OSGN part with SV_Target pins the
  output signature.
- `valid_signature_empty`: zero-element ISGN and OSGN parts
  give empty signatures.
- `valid_hash_same_twice`: two identical HASH parts set the
  identifier once.
- `valid_ps_export_skip_max`: ps patches whose `where` is
  `UINT32_MAX` are skipped, so there are no exports.
- `valid_ps_export_adjacent`: two patches at word offsets 0
  and 2 with 2 words each are accepted as non-overlapping,
  and the patched code is `"AAAAAAAABBBBBBBB"`.
- `valid_resource_arrays`: a vs stage with two inputs and two
  resources pins every field of the second entries.
- `valid_vs_attributes`: a vs stage with one input attribute
  (mask `0x1f` read back as 15, last component 4) and one
  output attribute (location 7, flags `0x40`).
- `valid_ps_attributes`: a ps attribute with mask `0x2f` read
  back as 15, second row 1 and flags `0x80`.
- `valid_wave32_clear`: a vs stage with wave word 0 has
  wave32 clear.
- `valid_vgprs_masked`: a raw VGPR count of 1031 (1024 + 7)
  is masked with 1023 to 7.
- `valid_multiple_dxil_parts`: two DXIL parts return a vs
  stage and then a ps stage, in order.
- `valid_ps_patch_zero_words`: a patch with 0 words records
  an empty export and leaves the code unchanged.

## Refusals

Each refusal pins its exact `std::runtime_error` message:

- `refuse_dxbc_bad_magic`, `refuse_dxbc_size_mismatch`:
  `"invalid DXBC length"`.
- `refuse_dxbc_empty`, `refuse_part_offset_outside`,
  `refuse_signature_rows_outside`,
  `refuse_xdat_chunk_outside`, `refuse_slot_record_outside`,
  `refuse_resource_entries_outside`,
  `refuse_pixel_patch_code_outside`: a slice past the end of
  its parent throws `"shader record outside its parent"`.
- `refuse_dxbc_part_count`: a part count of 4097 throws
  `"invalid DXBC part count"`.
- `refuse_conflicting_identifiers`: two different HASH parts
  throw `"conflicting shader identifiers"`.
- `refuse_signature_count`: an ISGN count of 129 throws
  `"invalid signature element count"`.
- `refuse_signature_stream`: an ISG1 row with stream 1 throws
  `"unsupported signature stream"`.
- `refuse_signature_name_empty`: a semantic name pointing at
  its own NUL throws `"invalid shader semantic name"`.
- `refuse_signature_name_no_nul`: a semantic name offset
  pointing at the final byte, past which the part holds no
  NUL, throws `"invalid shader semantic name"`.
- `refuse_xdat_count`: an XDAT entry count of 65 throws
  `"invalid XDAT entry count"`.
- `refuse_xbch_version`, `refuse_xbch_magic`: version 2, or a
  magic other than `"XBCH"`, throws
  `"unsupported native blob version"`.
- `refuse_stage_size_small`: an inflated size of 15 throws
  `"native stage size out of range"`.
- `refuse_stage_size_large`: an inflated size of 16MiB + 1
  throws `"native stage size out of range"`.
- `refuse_stage_size_cumulative`: four 16MiB stages fill the
  64MiB budget exactly, so a fifth stage, however small,
  throws `"native stage size out of range"`.
- `refuse_inflation_bad_checksum`: a flipped Adler-32 byte
  throws `"native stage inflation failed"`.
- `refuse_inflation_empty_payload`: an empty zlib payload
  throws `"native stage inflation failed"`.
- `refuse_fssm_magic`, `refuse_fssm_version`,
  `refuse_fssm_size_field`: a bad FSSM magic, a version other
  than 0x101, or a body size other than size - 16 throws
  `"invalid FSSM header"`.
- `refuse_fssm_layout`: a slot layout of 5 throws
  `"unknown FSSM slot layout"`.
- `refuse_register_count`: a VGPR count of 257 throws
  `"invalid native register count"`.
- `refuse_code_too_large`: a code stream of 1MiB + 4 bytes
  throws `"native instruction stream too large"`.
- `refuse_code_empty`, `refuse_code_unaligned`: a code size of
  0, or of 6 bytes, throws `"invalid native code size"`.
- `refuse_resource_layout`: an input count of 65537 throws
  `"native resource layout too large"`.
- `refuse_attributes_too_many`: a vs input attribute count of
  33 throws `"too many native shader attributes"`.
- `refuse_pixel_patch_size`: a ps patch of 11 words throws
  `"invalid pixel export patch size"`.
- `refuse_pixel_patch_overlap`: ps patches at word offsets 0
  and 1 with 2 words each throw
  `"overlapping pixel export patches"`.

## Mutation controls

[`tests/cmake/guest_shader_container.cmake`](../../tests/cmake/guest_shader_container.cmake)
registers one CTest test per case plus
`guest_shader_container_all`, and five `WILL_FAIL TRUE`
controls, mirroring `era_gpu_alias_open_base_control` in
`CMakeLists.txt`. Each control builds the same check against a
configure-time copy of `src/guest_shader_container.cpp` with
one guard dropped (the fragment fails configure if the anchor
is gone), and runs the case that guard must catch. The edits
keep the parser compiling, so a control fails because the
parse is wrong, not because the build fails.

- `guest_shader_container_sgpr_offset_mut`: drops the
  merged-stage SGPR offset by one (`return logical + 8;`
  becomes `return logical + 7;`); `valid_sgpr_merged` then
  maps logical 0 to physical 7 instead of 8.
- `guest_shader_container_identifier_offset_mut`: reads the
  HASH identifier one byte late (`data.data() + 4` becomes
  `data.data() + 5`); `valid_vs_basic` then sees a shifted
  container identifier.
- `guest_shader_container_mesh_stride_mut`: takes the minimum
  instead of the maximum mesh stride; `valid_ms_stride_mesh_threads`
  then reports 8 instead of 48.
- `guest_shader_container_xdat_tag_mut`: moves the XDAT tag
  filter from 13 to 12; `valid_xdat_tag_filter` then finds no
  stage at all.
- `guest_shader_container_fssm_layout_mut`: expects slot
  layout 5 instead of 6; `valid_ps_basic` then throws
  `"unknown FSSM slot layout"` on a valid container.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/guest_shader_container_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^guest_shader_container' -V
```
