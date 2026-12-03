# Fixed mesh pipelines through device slot 57

The varying fixture sends two distinct values through PARAM12.xy to the pixel shader. With the six-attachment configuration the covered texel reads back as `0xffff00ff`. A mismatched fixed descriptor and a missing color attachment each preserve the clear color. Run `ctest --preset dev --no-tests=error -R '^native_fixed_mesh57_varying_(warp|hardware)$' -V` to reproduce.

For an independently supplied raw pixel stage, `compile_dxil SDK CACHE gfx1013-raw-mesh-ps INPUT OUTPUT` reads a sibling `.pslayout` containing `meshps1 ENABLE ADDRESS WAVE_SIZE` as decimal integers. ENABLE and ADDRESS are the pixel input masks. WAVE_SIZE is 32 or 64. Append `guest_root` to load the corresponding serialized 1.1 root signature from the sibling `.root` file. A raw mesh producer using the same interface specifies `packed_parameters` in its `.mslayout`. Each PARAM occupies one signature register, following position at register zero. Channels with conflicting interpolation modes in one PARAM require a different layout.

The source-built fixture creates a fixed pipeline with guest MS and PS instructions. The stand-in translates both to DXIL using its C++ shader library, creates a desktop mesh PSO and submits a guest command-list slot 61 indirect command. A GPU compute pass supplies the dispatch arguments. The tested interface uses an empty guest root, one to eight single-sample color attachments, explicit rasterizer, blend, depth and stencil state, and an MS with no resource bindings. The PS exports a constant to color target zero.

For offline `gfx1013-raw-ms` and `--refusals`, add `guest_root` to the `.mslayout` to derive descriptor-table, root-constant, root-SRV and directly indexed resource-heap SGPRs from a serialized root signature, read as version 1.1, in the request's sibling `.root` file. A root that denies mesh shader access is refused. The walk starts at s16 and mirrors the register advancement rule in `read_raw_graphics`. Every parameter consumes its register slots in signature order. Only supported parameters visible to all stages or mesh shaders are mapped. Root CBVs and UAVs consume two slots each and remain unmapped. Explicit `table`, `constants`, `root_address` and `resource_heap` lines are mutually exclusive with `guest_root`. The caller still supplies the mesh dimensions, topology, group stride, wave size and any packed-parameter or heap-read validation options. Runtime preparation continues to use the reviewed profile.

From the x64 Windows build environment:

```powershell
cmake --build --preset dev --target startup_indirect_draw_indexed
ctest --preset dev --no-tests=error --output-on-failure -R '^(native_fixed_mesh57(_mask|_mrt)?|startup_indirect_mesh_(request|cache))_(warp|hardware)$'
```

## Published pair for the R1 group-index exchange

The native mesh frontend still refuses one R1 group-index exchange shape
(`0xbefe0481`, `native compute +0x...: mesh group-index exchange shape or entry
state is not covered`). For a buffer-view profile (`X2WM574`), native
translation is attempted first. The publisher's `.ms57.cso` / `.ps57.cso` pair
is legacy input, so it is disabled by default. Set
`X2W_ALLOW_PUBLISHED_MESH57_PAIR=1` to permit the fallback; native translation
still wins whenever it succeeds. Only the exact `mesh57_group_index` refusal
may fall back. A different native refusal is rethrown, as are profiles that
need pixel spans or a directly indexed resource heap. Without the opt-in, the
exact native refusal is rethrown before the manifest or either CSO is opened,
including in the launchers' default `X2W_NATIVE_SHADERS_ONLY=1` mode. With the
opt-in and no published pair, the pipeline is refused.

The fallback reads `<key>.ms57.txt`, a version 4 mesh manifest:

```text
x2w-manifest 4
stage ms
srv 0 buf table 1 0 bytes 388
```

The `srv` lines supply the reads in translated register order. Each carries
the table byte offset or `root` parameter and the accessed byte span computed
from the translated mesh stage's buffer loads. A descriptor whose usable range
is shorter than that span is refused, and each table offset resolves its own
record rather than aliasing the first descriptor. The profile's view entries
are checked for the root parameter and direct/table kind, but their order is not
used. The request-key revision is `x2w-startup-mesh-57-5`; an older pair or a
version 1 manifest is not loaded.

The `startup_mesh57_runtime_{warp,hardware}` fixture creates the guest root
from the exact serialized root the request publisher compiled against. The
request key, profile key and CSO names therefore agree. A GPU compute pass
writes the `DispatchMesh(1,1,1)` record, the direct queue waits on its fence,
and the readback is compared with the CPU rasteriser. The gate control runs the
same on-disk pair twice in native-only mode. Without
`X2W_ALLOW_PUBLISHED_MESH57_PAIR`, the target must stay cleared, the indirect
census must report no forwarded mesh call, and stderr must carry the native
`mesh group-index exchange shape or entry state is not covered` refusal. With
the opt-in, the same bytes must load, report `dispatchmesh 1` and match all
1,024 pixels. The control also checks that the pair bytes did not change between
the two runs; each subprocess gets an explicit environment with inherited
switches removed. The fixture expects `dispatchmesh 1` and 1,024 matching pixels
for the opted-in compiled pair and for a two-descriptor table whose second
record supplies the colours. A four-byte view against the 388-byte accessed
span and a version 1 manifest must each leave the target cleared and forward no
mesh call. Missing or truncated MS/PS bytecode does the same, and a restored
pair must draw again. The `native_fixed_mesh57_published_pair_{warp,hardware}`
control places an unusable pair beside a native-translatable profile with the
opt-in set: the native translation must still win. The
`native_fixed_mesh57_published_pair_refusal_{warp,hardware}` control places the
same pair beside a profile whose native refusal is not the R1 shape, also with
the opt-in set; that refusal must stay a refusal instead of falling back. Run
`ctest --preset dev --no-tests=error -R '^startup_mesh57_runtime_(warp|hardware)$' -V`
to reproduce the gate control.

## Descriptor word table through slot 57

A slot 57 mesh program can read guest V# fields numerically instead of using the whole
descriptor as an image handle. Native lowering turns each such read into a bounds-checked
`Buffer<uint>` load at `t0,space2`. The runtime builds a 1024-entry table of eight DWORDs per
entry from the title's bound view heap. A token SRV contributes its dimensional fields and
guest address. A raw V# is copied unchanged. A missing or non-SRV entry stays zero.

The host root has the guest constant block, the optional table-buffer reads and one
`R32_UINT` buffer SRV covering all 8192 DWORDs. The runtime creates that SRV directly in the
same shader-visible descriptor heap used for the draw, then binds its GPU handle to the
descriptor-table parameter stored when the slot 57 pipeline was prepared. A missing root
parameter, stale guest-table key, absent upload or null GPU handle is a recorded refusal.

`startup_mesh57_runtime_{warp,hardware}` writes a raw V# at guest view-heap slot 1. Its mesh
exports the fixed triangle from clip `(0, 15/16)`, `(0, 0)` and `(1, 0)`; red carries the
low projected width bits and green is 64 only when V# word 5 is nonzero. The test requires
`dispatchmesh 1` and the exact `0xc04000ff` texel at `(2,2)`, while the surrounding negative
controls must keep the target clear and report no forwarded mesh call. A pixel mismatch now
prints the first differing coordinate and both process streams.

The fixture also contains `descriptor-srv-write-probe`, a mesh-independent capability control
that writes two raw buffer SRVs for adjacent 512-byte buffers in a shader-visible guest heap.
It then creates the same 32 by 32 R8G8B8A8 render target and RTV that follow in the two-table
fixture. Markers identify the begin, first SRV, second SRV and RTV completion. A WARP `2173`
is a measured capability skip only when the first marker is present and the success marker is
absent. A zero exit requires the complete success transcript. Every other result is a general
failure. The probe advances the second descriptor by the device's measured handle increment.
The fixture previously hard-coded `cpu + 32`, which assumes a 32-byte resource descriptor.
The hosted WARP 10.0.26100.33648 run accepted the probe at the measured increment but removed
the device when `two-views` used the hard-coded offset. The two-views fixture now creates the
second SRV at the driver's physical increment and copies its 32-byte token to the logical
32-byte slot read by the mesh program. The probe gates only the two-table case and does not
gate descriptor words, which use the raw V# above. WARP 10.0.26100.10068 and an AMD Radeon RX
9060 XT driver 32.0.32029.2010 both complete the probe, then pass the two-table case and
descriptor words with exact pixels.

Mesh pipelines no longer receive the vertex rectangle-list selector at the
start of their `cbuffer`. That word shifted the two mesh root constants by one
and made the shader read a zero vertex count, which rendered a black target.

The three fixture variants use one color target, six color targets with depth/stencil, and the same six with a red-only target-zero write mask. The six-target formats are 29, 28, 28, 28, 34 and 28, with depth/stencil format 20. Back-face culling, counterclockwise front faces, greater-or-equal depth, depth writes and stencil replacement are enabled. The four-by-two GPU readback has a single covered texel at (2,0). It is white with all channels enabled or red with the narrower write mask. Depth/stencil at that texel changes from 0.25/3 to 0.5/7. The other color attachments retain their clear values. Changing a fixed descriptor word or removing a color attachment produces no color or depth/stencil change.

The ten tests above passed on the working tree based on `671b9ac`, Windows build 26200, with the debug layer enabled on WARP and an NVIDIA GeForce RTX 4060 Laptop GPU (driver 32.0.16.1656).

## Mesh-only depth

A reviewed mesh-only profile specifies zero color targets, enabled depth writes and a typed DSV format. The creation descriptor has a zero PS pointer and length, and the exact PS span in the profile is empty. Versions 2–5 use a zeroed pixel entry and retain their MS layout and bindings.

`native_fixed_mesh57_depth_only_hardware` checks all eight D32 depth texels after slot 61 execution. The WARP fixture checks the physical-adapter refusal, which follows the slot-86 mesh-only guard for a known WARP device removal. Both fixtures check missing and changed profiles, a color target, a zero depth-write mask and a typeless DSV.

The native preparation total `ps_uncaptured` counts descriptors with a nonzero PS pointer and zero PS length. Mesh-only descriptors have both fields zero and proceed to profile lookup.

## Per-pixel texture selection

The `native_fixed_mesh57_waterfall_{warp,hardware}` fixture draws a triangle covering eight pixels. The guest PS uses READFIRSTLANE, CMPX, an indexed descriptor load, IMAGE_SAMPLE and a WREXEC retry. Neighboring pixels select different Texture2D views. With a unit UV gradient the two views return red and green from mip 1. The `waterfall_fine` variant holds UV constant and both views return blue from mip 0. The shader computes quad derivatives before sampling the per-pixel texture. Both gradient cases passed on WARP and the RTX 4060 Laptop with the debug layer enabled. Run `ctest --preset dev --no-tests=error -R '^native_fixed_mesh57_(pixel_heap|waterfall(_fine)?)_(warp|hardware)$'` to reproduce.

## Exact state records

Set `X2W_SHADER_CACHE` to the request cache and `X2W_MESH57_CAPTURE_STATE=1` to retain the fixed creation state when a matching root consumes a mesh pipeline. A `req_<variant>.s57` file contains the little-endian 64-bit stage/root request key, three little-endian 32-bit lengths, and the corresponding byte spans for the normalized descriptor, register block A and register block B. For the base layout the stand-in clears the captured root and span pointer fields at DWORD-pair indices 0, 1, 3, 5 and 13. It preserves the lengths and other fields. The variant key extends the existing stage/root key with those three length-prefixed spans. Distinct fixed states can coexist for one stage pair. The fixture overwrites both blocks after creation and checks their archived bytes for accepted and refused variants.

Native preparation reads a separately reviewed `<variant>.mesh57-state` profile from the cache. The stand-in lists the cache's top-level file names once per process, at the first profile lookup (`src/startup_stubs/cache_index.h`), and opens a profile only when that listing has its name. A profile written while the process runs is read by the next process. Its versioned Windows x64 header is defined by `Mesh57Profile` in `src/startup_stubs/mesh57_profile.h`. The header supplies the MS entry layout and desktop fixed-function state. The file ends with the normalized descriptor, register blocks, serialized root and both guest programs. The stand-in compares every byte before building a PSO. The fixture authors this profile from its own known inputs. A captured register block alone does not establish the desktop rasterizer state or MS entry layout.

To serialize reviewed desktop and entry state, run
`python -B tools/startup/mesh57_profile.py ARCHIVE REVIEWED.json OUTPUT_DIR`.
Keep the three request companions beside the archive. The
`check_profile_writer` fixture in `tests/native_direct_mesh_check.py` shows a
complete version 2 record. The tool verifies capture keys and spans, then
atomically publishes `<variant>.mesh57-state` in the existing output directory,
replacing a same-named profile. A record is refused while any required field
is null, while `review_required`, `provenance` or `capture` remains, or when a
reviewed value disagrees with a value the capture decoded. The refusal names
every field, not only the first. An empty `.ps57` is a depth-only profile: it
must have no RTV formats or blend targets, enabled depth writes and a typed
DSV format; versions 2–5 carry a zeroed pixel entry and version 6 is refused.

To draft the review record instead of writing it by hand, run
`python -B tools/startup/mesh57_profile.py --draft ARCHIVE DRAFT.json`.
The draft decodes the mesh-layout depth-stencil words at `A+0x10C` and the
eight blend words at `A+0x124`, using the same rules as
`pipeline_state_decode.h`, `cb_blend.h` and `state_block_blend.h`. When the
adjacent `.t57` sidecar holds exactly one distinct attachment tuple, the draft
also fills `rt_formats`, `depth_format`, `samples.count` and `samples.quality`.
One line per tuple is
`targets <count> <formats...> dsv <format> writable <0-or-1> samples <count> <quality>`;
an `overflow <observations>` line or more than one distinct tuple is refused.
Without a tuple those fields and `blend` stay null. The draft records the
capture's pixel export shape (`mrt0..mrt7`, `mrtz`, `null` or none) and the
attachment counts, and classifies a stage with a color export as `color`.
Mesh entry dimensions, rasterizer state, the pixel entry, root mappings and
the version remain reviewer-supplied: a register block alone does not assign
those offsets. `--check ARCHIVE REVIEWED.json` prints the complete unresolved
list and any capture disagreement without writing a profile. A review that
leaves attachments unverified (no `.t57`) is accepted only because a reviewer
supplied those values; the capture check then covers depth-stencil alone.
`--census DIRECTORY` prints the capture, stage, sidecar and consistency counts
without retaining shader or descriptor bytes.
The decoded depth-stencil and blend values are treated as measured facts: a
reviewed record that changes them is refused. A previously hand-authored
profile that chose a different canonical depth state therefore cannot be
recreated unchanged through this writer; keep the existing file instead.

For the recognized 0x300-byte fixed layout, the variant key ignores relocation
of the two shader record blocks and retains their relative offsets.
`startup_indirect_mesh_create_result` checks two source-built relocated
descriptors, a changed metadata byte, a changed relative offset, and an
unrecognized extended layout whose section fields remain unchanged.

The layout is recognized by its zero and length fields, the two `0x04010000`
metadata words and ten record pointers within 2 GiB of the section pointer at
+0x38. The optional record pointers at +0x198, +0x1b8, +0x1d8 and +0x2f8 are
made relative when present. The allocation addresses at +0x160 and +0x2c0 are
dropped whether or not they are equal. The 32-bit values at +0x188, +0x1a8,
+0x1c8 and +0x2e8 keep only their distance from the first of them. The earlier
check that the low words at +0x110 and +0x288, and +0x270 and +0x120, sit 0x10
apart depended on allocation placement: the same pipeline passed it in one run
and failed it in the next. On 199 captured pipelines whose descriptors were
raw in two runs with the same scripted input, the stored descriptor differed
in every pair before this rule and matched in every pair with it. Pairs where
one run had already normalized the descriptor could not be compared.

A slot holding a relocated value can normalize to zero: an optional pointer
equal to the section base, or the first second-base value. An absent slot
keeps its value, usually zero. So +0x160 holds a presence word in place of
the cleared allocation address: layout version 2 in bits 32..39, bit `i` for
the `i`th optional pointer and bit `4 + i` for the `i`th second-base value.

Profiles and creation archives made before the presence word, or from a raw
extended descriptor, have a different variant name, and the runtime looks up
only the current one: their creations report `profile_absent`. An archive stores the normalized
descriptor, not the raw one, so it cannot be normalized again. Capture the
pipeline again with `X2W_MESH57_CAPTURE_STATE=1` on a build that has the
presence word, then run `tools/startup/mesh57_profile.py` on the new archive
with the same reviewed JSON. The tool accepts an extended descriptor only in
the exact normalized shape: +0x38 zero, the other required record pointers
within 2 GiB as signed base-relative values, +0x160 equal to layout 2 (with a
pixel stage) or layout 3 (without one, and then +0x78 zero) plus presence bits
0..7 and nothing else, and +0x2C0 zero. A raw allocation address whose bits
happen to read as layout 2 or 3 is therefore refused.
`tests/mesh57_profile_draft_check.py` covers each condition with its own
control (earlier normalization, raw, zero section with raw pointers, reserved
bits, kept allocation word, absolute record pointer, nonzero section) and the
accepted current archive. The
`native_mesh57_outcomes_{warp,hardware}` tests check the runtime lookup with
a cache that holds only the earlier profile for one extended record: no open,
`profile_absent`. A second record whose profile uses the current
normalization loads.

Extended descriptors without a pixel stage (+0x30 zero) have a zero section
pointer at +0x38. Their records keep the same fixed distances from +0x78
instead: the helper uses +0x78 as the base, with the same optional pointers,
second-base values and +0x110/+0x270 low words (their high word was a constant
0x150), clears +0x38, +0x160 and +0x2c0, and writes layout 3 in the presence
word. A zero +0x38 with a pixel stage, or a nonzero one without, stays raw.
In one 180 s capture this layout was 82 of 349 extended archives. Over 1524
raw archives of this layout from earlier runs (159 pipelines, 85 of them
captured in more than one run), the helper gives one normalized descriptor per
pipeline and no two pipelines share a variant input. Two captures on a release build
of this change with the same scripted input wrote 84 and 81 layout 3 archives.
All 81 names of the second run were also written by the first, and the first
run's other 3 belong to pipelines the second run did not create.
`read_creation` and the draft accept all 81. The writer accepts layout
3 only with an empty pixel stage and +0x78 and +0x2c0 zero, so a raw allocation
address that reads as layout 3 is still refused. `mesh57_descriptor_relocations`
and `tests/mesh57_profile_draft_check.py` cover the relocation, a changed
distance, the two mismatched pixel/section forms, a layout 2 result whose
offsets read as pointers from +0x78, and the writer refusals.

The source-built `native_fixed_mesh57_constant_{warp,hardware}` tests exercise
one reviewed MS root-constant block with a deferred guest root. The version 3
sidecar stores the physical SGPR, guest root index and DWORD count after the
pixel entry. Slot 61 packs all written words into desktop MS b0 after checking
the creation root and the compiler's binding metadata. Changing guest root 4
(b5, space 2) changes the rendered green channel from 64 to 191 on the same
PSO. A missing word preserves the clear color. This profile supports one block
of up to eight words.

Run `ctest --preset dev --no-tests=error -R '^native_fixed_mesh57_buffers_'`
for the version 4 fixed mesh raw SRV fixture. One slot 61 command reads root
table 0 at byte 2848, root table 1 at bytes 32 and 96, a root 3 byte buffer
at offset 4, and the root 4 constant. Each contributes distinct bits to an
exported value. The expected RGBA at (2,0) is (255,62,255,255). A four-byte
view for an eight-byte span, a readable CPU address outside a GPU allocation,
and a missing root 4 word each preserve the clear color. Static tables share
immutable descriptor pages with other recorded commands on the same desktop
allocator; its queue fences govern page reuse.

The version 5 mesh profile enables one directly indexed R32_UINT buffer read
alongside the static bindings. The compiler supplies the root word and mask.
Run `ctest --preset dev --no-tests=error -R '^native_fixed_mesh57_uint_heap_'`.
The fixture uses two different first elements in one GPU buffer. Selectors
147 and 151 yield RGBA (64,62,64,64) and (191,62,191,191). Replacing view
147 with the second view yields the latter color; shortening the view to one
element yields (0,62,0,0) when reading element 1. A float SRV, absent slot
and out-of-range selector preserve the clear color. The guest source heap
and resource are released after recording and before submission.

Offline, a `.mslayout` can also name `heap_tokens` next to
`validate_uint_heap_reads`. The heap descriptor load may then use a byte
offset that GPU data chooses, such as a dword read from a buffer SRV in a root
descriptor table. The offset must be a value shifted left by 5 or more, so it
is a multiple of the 32-byte descriptor size. The translator does not trust
the title's value. It reads the view token at that byte address: word 0 the
magic `0x56573258` and word 1 the view id. The id's entry in a per-id kind
table must have bit 16 set (one-channel 32-bit typed buffer); other kind bits
on the same id, such as the raw-buffer bit 0x20, are allowed. When the magic, `id < count` and
the kind hold, the read uses `ResourceDescriptorHeap[base + id]` as a typed U32
buffer. Otherwise it uses the null slot, and the first lane of the wave adds
one to a miss counter. The runtime provides the token memory and the kind
table as raw SRVs, the miss counter as a raw UAV, and `base`, `count` and
`null` as words 0 to 2 of cbuffer `b1`. `compile_dxil` prints
`requires_heap_tokens srv=<token SRV> kinds_srv=<kind table SRV>
miss_uav=<UAV> words=b1 reads=<count>`. Native preparation does not set the
option yet and refuses such a program ("MS heap token reads are not bound
yet"). `tests/native_direct_mesh_check.py` checks the guard in the module, two
reads sharing one set of views, a wave32 entry and the unchanged root-constant
route. It also covers six refusals: no option, the option without validated
heap reads, a shift by 4, an offset without a shift, a raw read and an
overwritten descriptor word.

The version 6 mesh profile also binds pixel texture reads from the directly
indexed guest resource heap. An eight-DWORD descriptor load must select a
32-byte-aligned slot within a proven interval. At recording time, each slot
in that interval must contain a registered float or normalized texture SRV
of the expected dimension, or an explicit typed null. The private desktop
heap retains the selected views for the recording and reserves separate
slots for the mesh-stage buffer selector and static bindings.

Run `ctest --preset dev --no-tests=error -R '^native_fixed_mesh57_pixel_heap_'`.
With the same mesh and pixel programs, changing root 4 selects guest slot 32
or 36. The source-built test reads back red or green respectively. Both SRVs
expose mip 1 and both textures have a blue mip 0. A typed null reads as
transparent black. An unregistered slot or an array view in the Texture2D
interval preserves the opaque clear color.

For offline fixed mesh pixel translation, `tools/startup/mesh57_pixel_entry.py`
takes a `req_<key>.ps57`, its creation archive `req_<variant>.s57`, and a
reviewed `<variant>.mesh57-state`. It checks the two content keys and compares
all six input spans before printing the `meshps1` line for the offline
compiler. The enable mask, address mask and wave size come from the reviewed
pixel entry. A creation archive alone preserves the two register blocks but
does not assign hardware register meanings to their offsets. Reproduce the
source-built positive and altered-stage controls with
`ctest --preset dev --no-tests=error -R '^native_direct_mesh$'`.

## Opt-in immediate allocation

`X2W_MESH57_DERIVE_STATE=1`, together with `X2W_SHADER_CACHE` and a compiler directory, can build one desktop mesh pipeline for a direct `DispatchMesh` `ExecuteIndirect` when no reviewed `.mesh57-state` file was opened for that slot 57 pipeline. That is the `graphics/mesh_profile_missing` refusal: a slot 57 mesh with captured stages and no desktop pipeline. The switch does not change the reviewed profile. With the switch unset, the indirect call keeps the existing refusal. `graphics/no_translation` is a different refusal (no captured stages, or the call is not this slot 57 mesh) and this switch does not forward it.

`X2W_MESH57_DXC_DIR` is the directory of `dxcompiler.dll` and `dxil.dll` for this path alone. It does not turn on native translation for other graphics or compute programs. `X2W_NATIVE_SHADERS` is still accepted as the compiler directory for this one pipeline, and setting it also turns that other translation on. When neither directory is set, the call stays refused and the log says `derived mesh needs the native shader compiler`.

On the Windows test PC at `aed2c0c7`, `X2W_MESH57_DERIVE_STATE=1` with no compiler directory logged that refusal and forwarded nothing. Setting `X2W_NATIVE_SHADERS` compiled this path and also translated other programs, which refused fixed graphics entries and compute views before any `ExecuteIndirect`. A startup run that wants only this path sets `X2W_MESH57_DERIVE_STATE=1`, `X2W_MESH57_DXC_DIR`, and `X2W_SHADER_CACHE`, and leaves `X2W_NATIVE_SHADERS` unset.

At `075e4611` the same PC ran 420 seconds with the derive switch and `X2W_MESH57_DXC_DIR` set and `X2W_NATIVE_SHADERS` unset. Menus stayed up. `DispatchMesh` `ExecuteIndirect` still refused 656,186 calls in the graphics-pipeline bucket and forwarded none. The log showed 16 lines, all `derived mesh needs a fixed slot 57 pair`. That 16 is the old log cap, not the number of calls that entered derivation. With the switch on, every `DispatchMesh` `ExecuteIndirect` is now counted, including ones that never enter derivation.

Derivation runs for a direct list whose bound pipeline is slot 57, or slot 55 whose base chain ends at slot 57, when that pipeline has no desktop pipeline and no cached mesh stage. Anything else is counted and left on the existing refusal:

- `not a direct list`
- `no pipeline bound`
- `desktop pipeline already set`
- `cached mesh stage`
- `no pipeline record`
- `pipeline is slot 86` (a stream mesh, or a pipeline that already has a slot 86 key)
- `pipeline is a derived slot 55` (the base chain does not end at slot 57)
- `pipeline is not slot 57`

A slot 57 record is a fixed pair only when the captured descriptor is 768 bytes, the vertex span at `+0x48` is empty, the mesh length at `+0x70` is non-zero, and both the mesh and pixel bytes were copied at creation. Otherwise the call is counted under one of:

- `slot 57 descriptor is shorter than the fixed prefix` (under 120 bytes, so the stage words were not read)
- `slot 57 descriptor is not 768 bytes`
- `slot 57 descriptor has a vertex span` (the capture skips the mesh and pixel copies)
- `slot 57 descriptor has no mesh stage length`
- `slot 57 mesh stage was not captured` (the bytes were unreadable or larger than 1 MiB)
- `slot 57 pixel stage is absent from the descriptor` (the pixel pointer and the pixel length are both zero; the mesh copy is kept)
- `slot 57 pixel stage was not captured` (the descriptor names a pixel span whose bytes were not kept)

Those seven still refuse. The 768-byte rule stays: a shorter descriptor cannot be checked against a reviewed `.mesh57-state` file. While the switch is on, publishing a slot 57 request no longer drops the captured stage bytes, so a later call whose first refusal depended on the command list can still see them.

The first time a reason is seen, stderr gets one `x2w-render mesh57-derive sample` line: the reason, the creating slot (`path`), the derived-from slot (`base`), descriptor and stage sizes, the vertex, mesh and pixel lengths from the descriptor, the pipeline key, the list type, whether a desktop pipeline or a slot 86 key is present, the guest root (`root`, `const`, `other`, `heap`), the first parameter types (`params`), the first slot 55 patch tags and sizes (`patches`), and `raster`. The line has no file path. `params` uses `t` for a descriptor table, `cN` for an N-dword constant block, `cbv`, `srv`, and `uav`. `patches` uses `tag:bytes`. A sample with no root parameters or no patch list prints `-`. `raster=0` means no rasterizer was captured, `raster=1` means the captured rasterizer matches the bound default, and `raster=2` means it does not. Every 300 presented frames the heartbeat adds `x2w-render mesh57-derive:` with the call count of each reason, then `x2w-render mesh57-derive forwards:` with the `forwarded` count. That count is the number of calls that installed a desktop pipeline from this path.

A startup run on the Windows test PC recorded 653,708 refused `DispatchMesh` `ExecuteIndirect` calls in 420 seconds and forwarded none. Across draw and mesh, the graphics-pipeline census counted `graphics/no_translation` 446,421 and `graphics/mesh_profile_missing` 427,428. This switch is only the second of those, and only the immediate-allocation shape below. Slot 86 meshes with no cached stage stay refused.

The accepted program writes `m0` with one `s_mov_b32` of an integer immediate and the next instruction is the only `s_sendmsg` `GS_ALLOC_REQ` (`0xbf900009`). The immediate is `(primitives << 12) | vertices`, both counts are in 1..64, and the high byte is clear. A group-memory count exchange (`0xbf8a0000`) is refused. Any 32-bit instruction that writes `exec` is refused as `derived mesh is wave32`. That includes `s_mov_b32 exec_lo`, every other 32-bit scalar operation whose destination is `exec_lo` (`s_not_b32`, `s_movk_i32`, `s_cselect_b32`, adds, shifts, and the bitwise SOP2 forms), and the implicit writers `*_saveexec_b32` and `*_wrexec_b32`. Their destination field is the saved register, not `exec`. No instruction in the stage proves the wave mode. The RDNA 2 ISA defines `v_mbcnt_hi_u32_b32` in wave32 as well, and a 64-bit write of `exec` is valid there, so neither is read as a wave64 signal. The wave mode and the thread-group size are declared with `X2W_MESH57_DERIVE_WAVE_SIZE` and `X2W_MESH57_DERIVE_THREADS`, the same two values a reviewed `.mesh57-state` profile carries. When either is missing or not a number the derived path is refused as `derived mesh wave size and thread count are not declared`. A declared wave size of 32 is refused as `derived mesh is wave32`, and any other declaration than one wave64 of 64 threads is refused as `derived mesh declared group is not one wave64 of 64 threads`. `v_mbcnt_lo` proves only that the program reads the hardware lane id (`derived mesh thread count is not proven` otherwise). A primitive-index export (export target 20) is the triangle proof (`derived mesh topology is not triangles` otherwise). An allocation by itself is not forwarded. Stride 0 is the bound stride; this path does not invent another. The pixel shader must be a constant `MRT0` export with no resource bindings. A one-constant root is bound at user SGPR s8. A program that reads a different SGPR stays refused (`derived mesh constant is not at user SGPR s8`).

An empty guest root is unchanged. One 32-bit constant parameter of 1..8 dwords and no other parameters is bound, including when the guest root is heap indexed: user SGPR s8 is that block, and the draw copies it into a desktop b0 the same way a reviewed constant profile does. The constant words must already be set on the list. The heap base itself is not bound; a shader that reads it is refused by the lowerer. A heap-indexed root with any other shape (`derived mesh guest root is heap indexed`), a descriptor or root descriptor (`derived mesh guest root has descriptors`), or any other constant shape (`derived mesh guest root constants do not fit one user block`) stays refused. Those need a reviewed SGPR map; this path does not invent one.

A slot 55 pipeline reuses that derived mesh when every patch record is a blend patch (tag 2, 0x14c bytes) or the patch list is empty. The last blend patch replaces the base blend. If the base was already derived and remembered a blend refusal, or `derived mesh desktop pipeline was refused`, a later tag 2 child does not inherit that reason: the patch is applied and derivation continues. A base reason from the allocation, the wave size, the root, or any other check is still returned, and it is not copied onto the child. Tag 2 is the only slot 55 record this repository applies: the graphics path reads that blend descriptor and does not apply any other tag. Depth for a slot 57 base comes from its state block, not from a patch tag. A record whose tag is not 2 stays refused, and the reason names that tag (for example `slot 55 patch tag 3 is not applied`). A list whose size is not a whole number of 0x14c records stays `slot 55 patches are not applied`. The sample lists the first records either way. That refusal is stored on the slot 55 pipeline. The slot 57 base keeps the derive reason it already had. The base's shader, root, and depth rules are unchanged.

Fixed function state comes from state block A. The mesh layout word at `+0x004` must be 6. Blend words are read at the mesh shift (`+0x54` on top of `+0xD0`). Depth and stencil must decode as disabled; an enabled test is refused rather than given a guessed depth format. The color target is the one single-sample target bound on that direct list, with a viewport and a scissor and no depth view. The bound rasterizer is solid, cull none, depth clip, and clockwise front faces. A rasterizer captured with the pipeline must match that state (`derived mesh rasterizer does not match the bound state`). Slot 57 creation does not pass a rasterizer, and the guest `PA_SU_SC_MODE_CNTL` word has no established offset in the register block, so this path does not read or guess one. An absent rasterizer is not a refusal: the bound default is used and the sample records `raster=0`. A `.mesh57-state` file that is present, including one whose bytes do not match, keeps the reviewed path and this switch does not create a pipeline.

A failed derivation is remembered for that pipeline. Attachment and root mismatches are not: a later direct list can still be the first accepted call. The desktop pipeline then keeps the color format of that call.

From the x64 Windows build environment, with DXC available to the native shader stand-in:

```powershell
ctest --preset dev -j 1 --no-tests=error -R "mesh57_derive_alloc|startup_indirect_mesh_derived"
```

`startup_indirect_mesh_derived_{warp,hardware}` forwards one group and reads a white texel at `(2,0)` on a 4 by 2 target. `derived-dxc` does the same with only `X2W_MESH57_DXC_DIR` set, and the process clears `X2W_NATIVE_SHADERS` before the call. `derived-root` is that program plus one guest constant at s8. The mesh multiplies the exported x and y by that word, the word is 1.0, and the same texel is white. `derived-root-zero` sets the word to 0 and stays clear. `derived-root-heap` sets the view-heap flag on that one-constant root, so the draw uses the deferred root, and paints the same texel. `derived-root-sgpr` multiplies by s12 instead of s8 and stays clear. `derived-root-five` is three descriptor tables, one root SRV, and one constant, with the view-heap flag, and stays clear. `derived-slot55` draws through a slot 55 pipeline with no patches and paints the same texel. `derived-slot55-isolate` puts a refused blend word on the base. A slot 55 child with no patch stays clear, and a second child of the same base with a blend patch (tag 2, write mask all) paints. `derived-slot55-base` draws that base first, so the base remembers the blend refusal, then draws a tag 2 child, which paints. `derived-undeclared` is that program with neither `X2W_MESH57_DERIVE_WAVE_SIZE` nor `X2W_MESH57_DERIVE_THREADS` set, and `derived-wave32` declares wave32 for the same instruction bytes. Both stay on the fallback path. Every other mode declares wave64 and 64 threads. `derived-off` leaves the switch unset. `derived-bad` has no immediate allocation. `derived-depth` enables the depth test in the register block. `derived-reviewed` and `derived-dxc-reviewed` supply a profile file that does not match; the second does that with only `X2W_MESH57_DXC_DIR` set. `derived-untranslated` is a slot 57 pipeline with no captured mesh or pixel program. `derived-root-unset` omits the constant word. `derived-root-table` uses a descriptor table. `derived-slot55-mask` applies a blend patch with a zero write mask. Those leave the clear color. Each returns 77 when mesh shaders or the command signature are unavailable. `mesh57_derive_alloc` checks the allocation reader, the 32-bit `exec` writers (including `saveexec` and `wrexec`), the missing thread-count and triangle proofs, the declared group (undeclared, half declared, wave32, and other sizes) on bytes that are the same in either mode, the rasterizer decision (an absent rasterizer is not a refusal), the root decision, the slot 55 patch rule, and the forwards line without a device.

On the Windows test PC at `f358a2ed`, a 420 second run with `X2W_TRANSLATED_INDIRECT_DRAW=1`, `X2W_MESH57_DERIVE_STATE=1`, and `X2W_MESH57_DXC_DIR` set forwarded nothing. The derive census was `slot 57 pixel stage was not captured` 47823, `derived mesh keeps a non-empty guest root refused` 152144, and `pipeline is a derived slot 55` 180066. The non-empty sample had both stages (mesh 9536 bytes, pixel 4352 bytes). The slot 55 sample was a 332-byte descriptor whose base was slot 57 and whose stage lengths were unread. That root refusal is replaced by the three root reasons above, and a slot 55 call now uses its slot 57 base when the patches are blend records. A 4352-byte pixel is still not a constant export, and a program that is not the one immediate allocation is still refused.

On the Windows test PC at `54331137`, the same switches, a 420 second run, forwarded nothing (`x2w-render mesh57-derive forwards: 0`). The census was `derived mesh guest root is heap indexed` 353719, `slot 57 pixel stage was not captured` 130628, and `slot 55 patches are not applied` 514994. The heap-indexed sample was path 57, descriptor 768, mesh 9536, pixel 4352, state A 504, state B 80, root 5, one constant dword, four other parameters, heap 1024. The pixel sample was path 57, mesh 1408, pixel length 0, state A 464, root 5, two constant dwords, four other parameters, heap 3072. The slot 55 sample was one 332-byte record on a slot 57 base with that same five-parameter root and heap 3072.

On the Windows test PC at `35b0d542`, the same switches, a 420 second run, forwarded nothing (`x2w-render mesh57-derive forwards: 0`). Indirect `DispatchMesh` was refused 864129 times and forwarded 0. The census was `derived mesh guest root is heap indexed` 305958 (mesh 9536, pixel 4352, `params=t,t,t,srv,c1`, heap 1024), `slot 57 pixel stage is absent from the descriptor` 111185 (mesh 1408, pixel length 0, `params=t,t,t,srv,c2`, heap 3072), `slot 55 patch tag 1 is not applied` 442686 (`patches=1:332`), and `slot 55 patch tag 0 is not applied` 4300 (`patches=0:332`). The five-parameter heap-indexed root and the slot 55 tags other than 2 stayed refused. Nothing was forwarded.

`note_pipeline` uses `mesh57_stage_copy` and `mesh57_fixed_stages_kept` for this decision, then copies the bytes. The capture copies a pixel stage only when its length is non-zero and the bytes are readable. A zero pointer and a zero length is an empty span: the copy is skipped and the mesh bytes stay. The 1408-byte mesh in that sample was kept, so the pixel words in the creation descriptor were zero. An unreadable non-zero span fails the snapshot and drops both stages; this sample is not that case, and nothing writes the pixel stage after creation. A slot 55 record is state, not a shader. This path does not invent a pixel shader. A zero pixel length is now `slot 57 pixel stage is absent from the descriptor`.

Heap 1024 is the view-heap flag (`0x400`). Heap 3072 is that flag plus the sampler-heap flag (`0xC00`). No reviewed map in this repository assigns user SGPRs for a five-parameter heap-indexed root on the mesh path. The maps that do exist are different ABIs. Raw graphics, and the reflected graphics path, start user SGPRs at s8: a descriptor table is one SGPR, a 32-bit constant block is one SGPR per dword, and a root CBV, SRV, or UAV is two SGPRs, with the heaps following when their flags are set. That layout is for a graphics stage. Direct compute without a reflected stage starts at s4 with the same parameter packing, and both heap flags occupy the next two SGPRs only when they exactly fill the user SGPR count. The 1024 sample has only the view-heap flag, and s4 is the compute ABI. A reviewed `.mesh57-state` profile stores the SGPR, the root parameter, and the count for that one program. These pipelines have no such file. The missing map is the physical user SGPR of each of the five parameters, and the user SGPR of the resource heap (and of the sampler heap when `0x800` is set). The stored root parameter keeps the type, and for a constant block the dword count; a descriptor table's ranges are not kept. This path does not guess the SGPRs. The sample line records the types so the map can be raised with the measured parameter kinds.

## Locating the remaining mesh-layout registers

The guest builds state blocks A and B itself, so no source-built pipeline can
produce a creation block with one field changed. The offsets read today (the
layout tag at A+0x004, `DB_*` at A+0x10C, `CB_BLENDn_CONTROL` at A+0x124) were
found by reading captured blocks against the gfx10 field layouts.
`tools/startup/mesh57_register_scan.py <request_dir>` repeats that over a
capture corpus without assuming a location. For each register below it tests
every aligned offset of both blocks against a predicate tied to evidence held
outside the blocks: the pixel program's exports and interpolation, and the
`.t57` attachment tuple. An offset is located only when every informative
variant agrees, at least three variants are informative, its value varies
between them, and no other offset survives. Registers resolve in the table's
order, and a located offset is not offered to later rows. The output names
offsets and counts only.

| Register | Evidence | Offset |
|---|---|---|
| `CB_SHADER_MASK` | non-zero nibbles equal the exported `mrtN` | ambiguous (two candidates) |
| `CB_COLOR_CONTROL` | reserved bits, `ROP3` logic-op code, `MODE` against colour exports | A+0x0D0 |
| `CB_TARGET_MASK` | no nibble past the `.t57` target count | unresolved |
| `SPI_PS_INPUT_ADDR` | pixel live-in contract (`ps_input_scan.consistent`) | unresolved |
| `SPI_PS_INPUT_ENA` | non-zero subset of the located `SPI_PS_INPUT_ADDR` | needs `SPI_PS_INPUT_ADDR` |
| `SPI_PS_IN_CONTROL` | `NUM_INTERP` covers the highest interpolated attribute | ambiguous (two candidates) |
| `PA_SC_AA_MASK_*` | two words, four equal non-zero sample masks | unresolved |
| `PA_SU_SC_MODE_CNTL` | reserved bits, cull and polygon-mode fields only | ambiguous (five candidates) |
| `DB_ALPHA_TO_MASK` | reserved bits only | A+0x0B4, provisional |

The Offset column comes from three independent capture corpora of 318 to 330
mesh-layout variants each, scanned with the default threshold. All three gave
the same verdict and the same candidates for every row. `CB_COLOR_CONTROL` was
located with every variant informative, three distinct words, and no constant
survivor. `DB_ALPHA_TO_MASK` was located with every variant informative but only
two distinct words, and A+0x0B4 also satisfies the `PA_SU_SC_MODE_CNTL`
predicate. It stays provisional until a row with independent evidence settles
that word. No profile reads either offset yet.

The last three rows have no independent evidence and can stay ambiguous on a
real corpus. `CB_SHADER_MASK` and `CB_TARGET_MASK` can only be separated by
variants that bind more targets than their pixel program exports. Mesh entry
dimensions are not covered. The source-built check plants each register at
offsets chosen for the test. Its negative controls are a word moved by one
dword in one variant, a corpus whose values never vary, and a corpus without
extra bound targets (`ctest --preset dev --no-tests=error -R '^mesh57_register_scan$'`).

## Real-shape v6 group-index exchange

The native mesh frontend now reads the zero-address VGPR from the first
`v_mov_b32_e32` of the group-index exchange instead of requiring v0. The
source-built 85-word fixture also has a formatted heap read through
`v_readfirstlane_b32`, three DS writes and reads, five barriers,
`GS_ALLOC_REQ` and pos0/prim exports. `compile_dxil gfx1013-raw-ms` produces
a 4,876-byte MS and `gfx1013-raw-mesh-ps` a 2,386-byte PS. Changing the zero
VGPR to v5 while the DS fields still name v6 must be refused.

An output count without a proven upper bound is clamped to the layout's
declared maximum vertices or primitives. This moves the real title request
past the count exchange; it stops later on an undefined incoming VGPR.

## Partial-EXEC VGPRs (opt-in)

A VGPR defined under a partial EXEC mask and read after an LDS branch is
refused by default because the merge cannot prove which lanes observed the
write. `X2W_MESH57_PARTIAL_ZERO=1` keeps the last partial value for mesh reads
and exports and materializes a missing merge edge as zero. This lets the first
captured title request compile (MS 12,680 bytes, PS 2,310 bytes), while the
default still refuses it. The mode is a heuristic for lanes the shader has not
proven defined; it is not the reviewed semantic replacement for per-VGPR EXEC
tracking.

The source-built test adds a scalar join before the count exchange whose
pos0.w source (`v9`) exists on the fall-through edge only. It is refused by
default at `+0x148` with `graphics register undefined on an incoming path:
265` and accepted with the switch, where the IR selects `0` on the edge that
did not write the VGPR. This covers the general `reg>=256` merge rule, not
only registers already marked partial. The wrong-zero-VGPR control asserts
the exact `+0x4` `mesh group-index exchange shape or entry state is not
covered` refusal in both modes. No GPU draw exercises the opt-in yet: the
existing `native_fixed_mesh57_*` fixtures submit different MS bytes.

For profile authoring, `X2W_MESH_DUMP_LAYOUT=1` on a `guest_root` raw mesh
request prints the derived SGPR, root parameter and constant count for every
root input, plus the resource-heap SGPR. One captured title request yields
`s16/s17/s18` tables, `s19` root SRV, `s21` root-4 constants of two words
and heap `s23`; that is the mapping used by the first generated
`Mesh57Profile`.

The mesh scalar/vector subset also accepts the ordinary integer forms
`v_sub_nc_u32`, `v_subrev_nc_u32`, `v_add_co_ci_u32`, `s_cmpk_lg_i32` and
`s_lshl2_add_u32`. On twelve captured live requests this moved every
remaining multi-byte request past its first ALU refusal: three now stop at
heap-slot provenance, two at `v_readfirstlane_b32`, two at a raw root buffer
descriptor and one at an unmapped export target. Four depth-only requests
already compile.

The source-built test compiles each of the five forms. `v_add_co_ci_u32`
needs a reaching VCC carry word; the mesh entry defines none, so the same
instruction without a preceding `s_mov_b64 vcc, 0` is refused with
`unproven mesh entry register 106`. `v_sub_co_ci_u32` stays outside the
subset.

The raw root-buffer V# path accepts `root_stride_one_high` with the
`0x31016fac` byte-count format, and OFFEN may carry a nonzero immediate
offset. This moves the live request `314407020a96f733` from
`unsupported raw root buffer descriptor or offset` at `+0x330` to its next
refusal at `+0x614` (a resource-heap descriptor load).

The source-built compute check compiles an OFFEN load with offset 16 for both
the stride-one and the zero-stride byte-count V#; the emitted address adds the
offset. IDXEN never reaches this check: the raw-load decoder refuses it first
with `raw buffer load needs a linear byte offset and no modifiers`. The
relaxed `(i.a & 0x1000)` mask therefore only admits the immediate offset; a
missing OFFEN still refuses with `unsupported raw root buffer descriptor or
offset`.

`X2W_DUMP_SHADER_IR=<path>` on `compile_dxil` writes the DXIL text (or the
HLSL source for profiles that still emit HLSL) before `dxc`; the tests use it
to assert the clamp selects, the partial-edge phi and the OFFEN address. The
source-built mesh test is part of the Windows `pr` test filter.

Reproduce with `ctest --preset dev --no-tests=error -R '^startup_mesh57_real_shape$' -V`.
This tranche covers the compiler shape only; the direct-heap runtime profile
and the draw/readback are still to be added.

The mesh vector subset also accepts `v_cvt_i32_f32` and `v_mad_f32` through the shared ALU: a saturating
conversion with NaN mapped to zero, and an unfused multiply and add (`fmul`, then `fadd`). The VOP3 clamp form of
`v_cvt_i32_f32` keeps `integer conversion output modifier`. The source-built mesh test compiles both and the clamp
form. On 24 captured slot 86 requests, with the root stride-one change of #3702 applied, the three requests that
stopped at `v_mad_f32` now stop at an `idxen offen` raw load, and the 18 requests behind a scalar loop no longer
stop at `v_cvt_i32_f32` once past it (#3703).
