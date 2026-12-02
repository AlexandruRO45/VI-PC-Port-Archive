"""GPU-selected heap textures in compute through view tokens, translated natively (#3023 stage 3, PR 1).

usage: native_heap_token_texture_check.py FIXTURE COMPILE_DXIL SDK ADAPTER   (ADAPTER: controls | warp | hardware)

A guest program loads a 32-byte texture descriptor with s_load_dwordx8 from the directly indexed resource heap at a byte
offset chosen by GPU data (a raw SRV, t0), and samples or loads it. The translator does not read descriptor words: it
reads the view token that the title keeps at that heap address (word 0 the magic, word 1 the view id), checks the magic,
the id range and the dimension recorded for the id, and uses ResourceDescriptorHeap[base(dimension) + id] (the null slot
otherwise, counting one miss per wave). The published manifest names the runtime-provided views and words; the runtime
reader still refuses them by name.

  controls  compiles source-written requests: the published manifest, the module's handles, and every consumer or address
            shape that must keep today's refusal text (or get the new text), each with a control that compiles.
  warp/     runs the fixture `native_heap_token_texture` (valid 1D, 2D and 2D-array views; wrong magic, id out of range,
  hardware  a view of another dimension, a content token and an empty token read the null slot and count one miss per
            wave). Exit 77 when the fixture reports a capability skip (WARP has no 32-lane waves).

Instruction words were assembled once with LLVM 15 (clang -cc1as -triple amdgcn -target-cpu gfx1013 -filetype asm
-show-encoding); the comment on each line is the assembler source. The test needs no LLVM.
"""
import pathlib
import struct
import subprocess
import sys
import tempfile

# Same helper as native_sampler_heap_check.py: writes req_<key>.c67 and its parts.
from native_compute_clear_check import write_request

ROOT = "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), DescriptorTable(SRV(t0), UAV(u0))"
ROOT_NO_HEAP = "DescriptorTable(SRV(t0), UAV(u0))"
HEAP_REFUSAL = "direct resource-heap load requires the selected GPU slot and its view type"
UNPROVEN = "heap token byte offset has no proven 4-byte aligned range"
UNALIGNED_IMMEDIATE = "unaligned heap token immediate byte offset"

BASES = [
    0xbe880304,  # s_mov_b32 s8, s4      (s[8:9]: the table pointer, high word constant 0)
    0xbe890380,  # s_mov_b32 s9, 0
    0xbe8a0305,  # s_mov_b32 s10, s5     (s[10:11]: the resource heap base, high word constant 0)
    0xbe8b0380,  # s_mov_b32 s11, 0
]
TABLE_LOADS = [
    0xf4080304, 0xfa000000,  # s_load_dwordx4 s[12:15], s[8:9], 0x0     (t0: the selector, a raw buffer)
    0xf4080604, 0xfa000020,  # s_load_dwordx4 s[24:27], s[8:9], 0x20    (u0: the output)
]
SELECTOR_HEAD = [
    0xbf8cc07f,  # s_waitcnt lgkmcnt(0)
    0xf4200406, 0xfa000000,  # s_buffer_load_dword s16, s[12:15], 0x0   (the byte address of the token)
    0xbf8cc07f,  # s_waitcnt lgkmcnt(0)
]
MASK = [
    0x8711ff10, 0x0000fffc,  # s_and_b32 s17, s16, 0xfffc               (proves a 4-byte aligned range)
]
SELECTOR = [*SELECTOR_HEAD, *MASK]
TOKEN_LOAD = [
    0xf40c0805, 0x22000000,  # s_load_dwordx8 s[32:39], s[10:11], s17   (the texture: a view token in the title heap)
]
SAMPLER = [
    0xbea803ff, 0x00000092,  # s_mov_b32 s40, 0x92    (static sampler: clamp x, y and z, point)
    0xbea90380,  # s_mov_b32 s41, 0
    0xbeaa0380,  # s_mov_b32 s42, 0
    0xbeab0380,  # s_mov_b32 s43, 0
    0x34100084,  # v_lshlrev_b32_e32 v8, 4, v0
]
COMPARISON_SAMPLER = [
    0xbea803ff, 0x08001012,  # s_mov_b32 s40, 0x8001012
    0xbea903ff, 0x00fff000,  # s_mov_b32 s41, 0xfff000
    0xbeaa03ff, 0x04000000,  # s_mov_b32 s42, 0x4000000
    0xbeab0380,  # s_mov_b32 s43, 0
    0x34100084,  # v_lshlrev_b32_e32 v8, 4, v0
]
COORDS_2D = [
    0x7e0202ff, 0x3ec00000,  # v_mov_b32_e32 v1, 0x3ec00000   (u = 0.375: texel 1 of 4)
    0x7e0402ff, 0x3f200000,  # v_mov_b32_e32 v2, 0x3f200000   (v = 0.625: texel 2 of 4)
]
COORDS_1D = [
    0x7e020281,  # v_mov_b32_e32 v1, 1
]
COORDS_2DA = [
    0x7e020281,  # v_mov_b32_e32 v1, 1
    0x7e040282,  # v_mov_b32_e32 v2, 2
    0x7e060281,  # v_mov_b32_e32 v3, 1
]
FILL_V3 = [
    0x7e0602f2,  # v_mov_b32_e32 v3, 1.0
]
WAIT = [0xbf8cc07f]  # s_waitcnt lgkmcnt(0)
STORE = [
    0xbf8c3f70,  # s_waitcnt vmcnt(0)
    0xe0781000, 0x80060408,  # buffer_store_dwordx4 v[4:7], v8, s[24:27], 0 offen
    0xbf810000,  # s_endpgm
]
END = [0xbf810000]  # s_endpgm

SAMPLE_2D = [0xf09c0f08, 0x01480401]  # image_sample_lz v[4:7], v[1:2], s[32:39], s[40:43] dmask:0xf dim:SQ_RSRC_IMG_2D
LOAD_1D = [0xf0000f00, 0x00080401]  # image_load v[4:7], v1, s[32:39] dmask:0xf dim:SQ_RSRC_IMG_1D
LOAD_2DA = [0xf0000f28, 0x00080401]  # image_load v[4:7], v[1:3], s[32:39] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY
JOIN = [
    0xbf068010,  # s_cmp_eq_u32 s16, 0
    0xbf850002,  # s_cbranch_scc1 2    (skips the token load)
]
HEAP_ADDRESS = [
    0x8014110a,  # s_add_u32 s20, s10, s17
    0x82158080,  # s_addc_u32 s21, 0, 0
    0xf4080b0a, 0xfa000000,  # s_load_dwordx4 s[44:47], s[20:21], 0x0   (a heap descriptor address built by an add)
]
SAMPLE_2D_PARTIAL = [0xf09c0f08, 0x01470401]  # image_sample_lz v[4:7], v[1:2], s[28:35], s[40:43] dmask:0xf dim:SQ_RSRC_IMG_2D
ALL_OPS = [
    0xf0900f08, 0x01480401,  # image_sample_l v[4:7], v[1:3], s[32:39], s[40:43] dmask:0xf dim:SQ_RSRC_IMG_2D
    0xf0040f08, 0x00080c01,  # image_load_mip v[12:15], v[1:3], s[32:39] dmask:0xf dim:SQ_RSRC_IMG_2D
    0xf11c0108, 0x01481001,  # image_gather4_lz v[16:19], v[1:2], s[32:39], s[40:43] dmask:0x1 dim:SQ_RSRC_IMG_2D
    0xf0380f08, 0x00081401,  # image_get_resinfo v[20:23], v1, s[32:39] dmask:0xf dim:SQ_RSRC_IMG_2D
    0xf09c0f08, 0x01480401,  # image_sample_lz v[4:7], v[1:2], s[32:39], s[40:43] dmask:0xf dim:SQ_RSRC_IMG_2D
]


EXEC_UPPER_HALF = [0xbefe03ff, 0xffff0000]  # s_mov_b32 exec_lo, 0xffff0000   (lane 0 is inactive)
EXEC_NONE = [0xbefe0380]  # s_mov_b32 exec_lo, 0   (the load and the sample still execute)


def full(coords, op, load=TOKEN_LOAD, sampler=SAMPLER, store=STORE, selector=SELECTOR, exec_mask=()):
    return [*BASES, *TABLE_LOADS, *selector, *load, *sampler, *exec_mask, *coords, *WAIT, *op, *store]


PROGRAMS = {
    "tex2d": full(COORDS_2D, SAMPLE_2D),
    "tex1d": full(COORDS_1D, LOAD_1D),
    "tex2da": full(COORDS_2DA, LOAD_2DA),
    # The same sample with EXEC cut after the token load: a miss counts only in a wave with an active lane.
    "tex2d_exechalf": full(COORDS_2D, SAMPLE_2D, exec_mask=EXEC_UPPER_HALF),
    "tex2d_execnone": full(COORDS_2D, SAMPLE_2D, exec_mask=EXEC_NONE),
    "all_ops": full([*COORDS_2D, *FILL_V3], ALL_OPS),
    # A token load that is never used.
    "unused": [*BASES, *TABLE_LOADS, *SELECTOR, *TOKEN_LOAD, *END],
}
# Uses that keep today's refusal: the token words are not only the T# of a supported image instruction.
CONSUMER_CONTROLS = {
    "copy": full(COORDS_2D, [0xbeac0320, *SAMPLE_2D]),  # s_mov_b32 s44, s32
    # image_store v[4:7], v[1:2], s[32:39] dmask:0xf dim:SQ_RSRC_IMG_2D
    "store": full(COORDS_2D, [0xf0200f08, 0x00080401], store=END),
    # image_sample_c_lz v8, v[1:3], s[32:39], s[40:43] dmask:0x1 dim:SQ_RSRC_IMG_2D
    "comparison": full([*COORDS_2D, *FILL_V3], [0xf0bc0108, 0x01480801], sampler=COMPARISON_SAMPLER, store=END),
    # image_sample_lz v[4:7], v[1:3], s[32:39], s[40:43] dmask:0xf dim:SQ_RSRC_IMG_CUBE
    "cube": full([*COORDS_2D, *FILL_V3], [0xf09c0f18, 0x01480401], store=END),
    # the same with dim:SQ_RSRC_IMG_3D
    "volume": full([*COORDS_2D, *FILL_V3], [0xf09c0f10, 0x01480401], store=END),
    "numeric": full(COORDS_2D, [0x872cff20, 0x000000ff, *SAMPLE_2D]),  # s_and_b32 s44, s32, 0xff
    # the token load runs on one path only: after the join the words are not the token symbol any more
    "join": full(COORDS_2D, SAMPLE_2D, load=[*JOIN, *TOKEN_LOAD]),
    # the T# holds four words of the token load and four others
    "partial": full(COORDS_2D, SAMPLE_2D_PARTIAL),
    # a descriptor address formed by s_add_u32 next to a token load
    "heap_address": full(COORDS_2D, SAMPLE_2D, load=[*HEAP_ADDRESS, *TOKEN_LOAD]),
    "join_copy": full(COORDS_2D, [0xbeac0320, *SAMPLE_2D], load=[*JOIN, *TOKEN_LOAD]),  # s_mov_b32 s44, s32 after the join
    "numeric_join": full(COORDS_2D, [0x872cff20, 0x000000ff, *SAMPLE_2D], load=[*JOIN, *TOKEN_LOAD]),  # s_and_b32 s44, s32, 0xff
    "field": full(COORDS_2D, [0x93acff21, 0x000e0010, *SAMPLE_2D]),  # s_bfe_u32 s44, s33, 0xe0010 (an image field read)
    # v_cndmask_b32 v9, v1, v2, s[31:32]: the lane mask is a pair in wave64 and reaches into the T# at s32
    "mask_pair": full(COORDS_2D, [0xd5010009, 0x007e0501, *SAMPLE_2D]),
}
# Control for mask_pair: the same instruction with the mask clear of the T# (s[40:41]) keeps the program eligible.
MASK_CLEAR = full(COORDS_2D, [0xd5010009, 0x00a20501, *SAMPLE_2D])  # v_cndmask_b32 v9, v1, v2, s[40:41]
# Address shapes. Each program is eligible, so it reaches the load and is refused there.
ADDRESS_CONTROLS = {
    # s_load_dwordx8 s[32:39], s[10:11], s16: the offset register is not masked
    "unmasked": (full(COORDS_2D, SAMPLE_2D, load=[0xf40c0805, 0x20000000], selector=SELECTOR_HEAD), UNPROVEN),
    # s_and_b32 s17, s16, 0xfffe: bit 1 may be set
    "misaligned": (full(COORDS_2D, SAMPLE_2D, selector=[*SELECTOR_HEAD, 0x8711ff10, 0x0000fffe]), UNPROVEN),
    # s_load_dwordx8 s[32:39], s[10:11], s17 offset:0x2
    "immediate2": (full(COORDS_2D, SAMPLE_2D, load=[0xf40c0805, 0x22000002]), UNALIGNED_IMMEDIATE),
    # s_load_dwordx8 s[32:39], s[10:11], 0x20: no SGPR offset keeps the contract refusal
    "immediate_only": (full(COORDS_2D, SAMPLE_2D, load=[0xf40c0805, 0xfa000020]), HEAP_REFUSAL),
    # s_load_dwordx4 s[32:35], s[10:11], s17: a four-word heap load keeps the contract refusal
    "x4": (full(COORDS_2D, SAMPLE_2D, load=[0xf4080805, 0x22000000]), HEAP_REFUSAL),
}
ACCEPTED_ADDRESS = {
    # s_load_dwordx8 s[32:39], s[10:11], s17 offset:0x20
    "immediate": full(COORDS_2D, SAMPLE_2D, load=[0xf40c0805, 0x22000020]),
}

# GPU-selected raw buffers (PR 1c). The V# of the buffer is an s_load_dwordx4 from the resource heap, at a 32-byte aligned
# byte address chosen by GPU data (the same address form as the texture token), or through an address formed by s_add_u32.
MASK32 = [
    0x8711ff10, 0x0000ffe0,  # s_and_b32 s17, s16, 0xffe0   (proves a 32-byte aligned range)
]
SELECTOR32 = [*SELECTOR_HEAD, *MASK32]
BUFFER_LOAD = [0xf4080805, 0x22000000]  # s_load_dwordx4 s[32:35], s[10:11], s17   (a raw buffer: a view token in the heap)
BUFFER_LOAD_IMM = [0xf4080805, 0x22000020]  # s_load_dwordx4 s[32:35], s[10:11], s17 offset:0x20
BUFFER_LOAD_IMM4 = [0xf4080805, 0x22000004]  # s_load_dwordx4 s[32:35], s[10:11], s17 offset:0x4
ADD_HEAP = [
    0x8014110a,  # s_add_u32 s20, s10, s17
    0x82158080,  # s_addc_u32 s21, 0, 0
]
ADD_HEAP_UNMASKED = [
    0x8014100a,  # s_add_u32 s20, s10, s16   (the offset is not masked)
    0x82158080,  # s_addc_u32 s21, 0, 0
]
BUFFER_LOAD_ADDED = [0xf408080a, 0xfa000000]  # s_load_dwordx4 s[32:35], s[20:21], 0x0
BUFFER_LOAD_ADDED_IMM = [0xf408080a, 0xfa000020]  # s_load_dwordx4 s[32:35], s[20:21], 0x20
# The byte-window rewrite of the V# in s[32:35] (word 1 without stride, word 2 the byte count, word 3 the raw out-of-bounds
# mode), the sequence of the direct heap descriptor path.
REWRITE = [
    0x93a4ff21, 0x000e0010,  # s_bfe_u32 s36, s33, 0xe0010
    0x84a48124,  # s_max_u32 s36, s36, 1
    0x93222422,  # s_mul_i32 s34, s34, s36
    0x8721ff21, 0xc000ffff,  # s_and_b32 s33, s33, 0xc000ffff
    0x8723ff23, 0xcfffffff,  # s_and_b32 s35, s35, 0xcfffffff
    0x8823ff23, 0x30000000,  # s_or_b32 s35, s35, 0x30000000
]
REWRITE_NO_WORD3 = REWRITE[:-4]  # the rewrite without the out-of-bounds mode words
LANE = [0x34100084]  # v_lshlrev_b32_e32 v8, 4, v0
LOAD_X4 = [0xe0381000, 0x80080408]  # buffer_load_dwordx4 v[4:7], v8, s[32:35], 0 offen
LOAD_X1 = [0xe0301000, 0x80080408]  # buffer_load_dword v4, v8, s[32:35], 0 offen
LOAD_X3 = [0xe03c1000, 0x80080408]  # buffer_load_dwordx3 v[4:6], v8, s[32:35], 0 offen
LOAD_X4_IDXEN = [0xe0382000, 0x80080408]  # buffer_load_dwordx4 v[4:7], v8, s[32:35], 0 idxen
LOAD_FORMAT = [0xe00c1000, 0x80080408]  # buffer_load_format_xyzw v[4:7], v8, s[32:35], 0 offen
LOAD_TBUFFER = [0xea6b1000, 0x80080408]  # tbuffer_load_format_xyzw v[4:7], v8, s[32:35], 0 format:[BUF_FMT_32_32_32_32_FLOAT] offen
STORE_V = [0xe0781000, 0x80080408]  # buffer_store_dwordx4 v[4:7], v8, s[32:35], 0 offen   (a store through the V#)
SBUFFER_X4 = [0xf4280a10, 0xfa000000]  # s_buffer_load_dwordx4 s[40:43], s[32:35], 0x0
SBUFFER_VGPR = [0x7e080228, 0x7e0a0229, 0x7e0c022a, 0x7e0e022b]  # v_mov_b32 v4..v7, s40..s43
COPY_WORD2 = [0xbeac0322]  # s_mov_b32 s44, s34
NUMERIC_WORD2 = [0x872cff22, 0x000000ff]  # s_and_b32 s44, s34, 0xff


def buffer_full(load, rewrite=REWRITE, consumer=LOAD_X4, selector=SELECTOR32, store=STORE, pre=(), between=()):
    return [*BASES, *TABLE_LOADS, *selector, *pre, *load, *WAIT, *between, *rewrite, *LANE, *WAIT, *consumer, *store]


def loop_body(words):
    """words as a single-block loop: a backward conditional branch to its first instruction."""
    return [*words, JOIN[0], 0xbf840000 | ((-(len(words) + 2)) & 0xffff)]  # s_cmp_eq_u32 s16, 0 ; s_cbranch_scc0 top


BUFFER_PROGRAMS = {
    "rawbuf": buffer_full(BUFFER_LOAD),
    "rawbuf_waterfall": buffer_full(BUFFER_LOAD_ADDED, pre=ADD_HEAP),
    "sbuf": [*BASES, *TABLE_LOADS, *SELECTOR32, *BUFFER_LOAD, *WAIT, *SBUFFER_X4, *WAIT, *SBUFFER_VGPR, *LANE, *STORE],
}
# Eligible variants that must compile: the other dword widths, an immediate offset, and a texture next to a buffer.
BUFFER_ACCEPTED = {  # (mask_wide is added below, after its mask)
    "x1": buffer_full(BUFFER_LOAD, consumer=LOAD_X1),
    "x3": buffer_full(BUFFER_LOAD, consumer=LOAD_X3),
    "immediate": buffer_full(BUFFER_LOAD_IMM),
    # s_buffer_load_dwordx4 s[40:43], s[32:35], s17: the SGPR offset of a scalar buffer load that is not the token's
    "sbuf_offset": [*BASES, *TABLE_LOADS, *SELECTOR32, *BUFFER_LOAD, *WAIT, 0xf4280a10, 0x22000000, *WAIT, *SBUFFER_VGPR,
                    *LANE, *STORE],
}
# A texture and a buffer in one program: the V# of the buffer is s[48:51], its rewrite temporaries s52.
MIXED_BUFFER_LOAD = [0xf4080c05, 0x22000000]  # s_load_dwordx4 s[48:51], s[10:11], s17
MIXED_REWRITE = [
    0x93b4ff31, 0x000e0010,  # s_bfe_u32 s52, s49, 0xe0010
    0x84b48134,  # s_max_u32 s52, s52, 1
    0x93323432,  # s_mul_i32 s50, s50, s52
    0x8731ff31, 0xc000ffff,  # s_and_b32 s49, s49, 0xc000ffff
    0x8733ff33, 0xcfffffff,  # s_and_b32 s51, s51, 0xcfffffff
    0x8833ff33, 0x30000000,  # s_or_b32 s51, s51, 0x30000000
]
MIXED_CONSUME = [
    0x34180084,  # v_lshlrev_b32_e32 v12, 4, v0
    0xe0381000, 0x800c100c,  # buffer_load_dwordx4 v[16:19], v12, s[48:51], 0 offen
]


def mixed(buffer_rewrite, texture_load=TOKEN_LOAD, texture_selector=SELECTOR32, consume=MIXED_CONSUME,
          buffer_first=False):
    textures = [*texture_load, *SAMPLER, *COORDS_2D]
    buffers = [*MIXED_BUFFER_LOAD, *WAIT, *buffer_rewrite, *consume]
    order = [*buffers, *textures] if buffer_first else [*textures, *buffers]
    return [*BASES, *TABLE_LOADS, *texture_selector, *order, *WAIT, *SAMPLE_2D, *STORE]


MIXED_PROGRAMS = {
    "mixed": mixed(MIXED_REWRITE),
}
# An eligible texture next to a buffer load that is not eligible (its V# is read without the byte-window rewrite): the
# buffer load keeps today's result, and the texture stays on the token route. The refusal text says which load stopped
# the translation first (program order): a texture shape text only the token route has, or the heap contract text.
MIXED_CONTROLS = {
    # the texture load is first and its offset register is not masked: the token route's text
    "texture_first": (mixed([], texture_selector=SELECTOR_HEAD, texture_load=[0xf40c0805, 0x20000000]), UNPROVEN),
    # the buffer load is first: the heap contract text of the load that keeps today's path
    "buffer_first": (mixed([], buffer_first=True), HEAP_REFUSAL),
    # the buffer load is never read: not a consumer, so it is dropped and keeps today's text after the texture
    "texture_unread": (mixed([], consume=[]), HEAP_REFUSAL),
    "unread_first": (mixed([], consume=[], buffer_first=True), HEAP_REFUSAL),
}

MASK_WIDE = [0x8711ff10, 0xffffffe0]  # s_and_b32 s17, s16, 0xffffffe0   (32-byte aligned, but up to 0xffffffe0)
# More than 32 entry words: the token words (7 with a buffer) and the descriptor strides of table SRVs read as s_bfe_u32
# stride fields. 25 strides fit next to seven words, 26 do not: the buffer route is dropped and the program keeps today's text.
ROOT_STRIDES = ("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), DescriptorTable(SRV(t0, numDescriptors = 32), UAV(u0))")
STRIDE_TABLE_LOADS = [
    0xf4080304, 0xfa000000,  # s_load_dwordx4 s[12:15], s[8:9], 0x0      (t0: the selector)
    0xf4080604, 0xfa000400,  # s_load_dwordx4 s[24:27], s[8:9], 0x400    (u0 follows the 32 SRVs)
]


def stride_reads(count):
    words = []
    for k in range(1, count + 1):
        words += [0xf4080c04, 0xfa000000 | (32 * k),  # s_load_dwordx4 s[48:51], s[8:9], 32 * k
                  0x93b4ff31, 0x000e0010,  # s_bfe_u32 s52, s49, 0xe0010   (the stride of table slot k)
                  0x85358081]  # s_cselect_b32 s53, 1, 0   (reads SCC: the stride is the runtime's)
    return words


def stride_program(count):
    return [*BASES, *STRIDE_TABLE_LOADS, *stride_reads(count), *SELECTOR32, *BUFFER_LOAD, *WAIT, *REWRITE, *LANE, *WAIT,
            *LOAD_X4, *STORE]


LOOP = "heap byte window loaded inside a loop"
# V# uses that make the buffer load not eligible: the refusal text is the one these programs get without the buffer route
# (checked against the base of this change). Two of them are refused before the heap load is reached.
IDXEN_REFUSAL = "raw buffer load needs a linear byte offset and no modifiers"
FORMAT_REFUSAL = "formatted load requires zero or a single linear index"
BUFFER_CONTROLS = {
    "plain": (buffer_full(BUFFER_LOAD, rewrite=[]), HEAP_REFUSAL),  # no byte-window rewrite
    "idxen": (buffer_full(BUFFER_LOAD, consumer=LOAD_X4_IDXEN), IDXEN_REFUSAL),
    "format": (buffer_full(BUFFER_LOAD, consumer=LOAD_FORMAT), FORMAT_REFUSAL),
    "tbuffer": (buffer_full(BUFFER_LOAD, consumer=LOAD_TBUFFER), HEAP_REFUSAL),
    "store": (buffer_full(BUFFER_LOAD, consumer=STORE_V, store=END), HEAP_REFUSAL),
    # s_and_b32 s44, s34, 0xff before the rewrite
    "numeric_word2": (buffer_full(BUFFER_LOAD, between=NUMERIC_WORD2), HEAP_REFUSAL),
    # s_mov_b32 s44, s34 after the rewrite
    "copy_field": (buffer_full(BUFFER_LOAD, consumer=[*COPY_WORD2, *LOAD_X4]), HEAP_REFUSAL),
    "partial": (buffer_full(BUFFER_LOAD, rewrite=REWRITE_NO_WORD3), HEAP_REFUSAL),  # word 3 is still the token
    # the buffer load runs on one path only: after the join the words are not the token symbol any more
    "join": (buffer_full([*JOIN, *BUFFER_LOAD]), HEAP_REFUSAL),
    # the immediate offset 4 moves the words off the 32-byte descriptor layout the rewrite recognizes
    "immediate4": (buffer_full(BUFFER_LOAD_IMM4), HEAP_REFUSAL),
}
# Address shapes. The analysis judges the address of the load (the state at the load, as the lowering uses it): a load whose
# address has no proven 32-byte aligned range, an immediate that is not a multiple of 32, a high word that is not the
# constant 0, an offset sum that may overflow, or an added address with an immediate or an unmasked offset is not eligible,
# so it keeps today's path and text (the heap contract text). The refusals of the lowering stay as a safeguard and are not
# reachable from a request.
BUFFER_ADDRESS_CONTROLS = {
    # s_load_dwordx4 s[32:35], s[10:11], s17 where s17 is s16: not masked
    "unmasked": (buffer_full(BUFFER_LOAD, selector=SELECTOR_HEAD), HEAP_REFUSAL),
    # s_and_b32 s17, s16, 0xfffc: bit 2 to 4 may be set
    "misaligned": (buffer_full(BUFFER_LOAD, selector=[*SELECTOR_HEAD, *MASK]), HEAP_REFUSAL),
    # the scalar buffer load of the unrewritten words with s_load_dwordx4 ... offset:0x4
    "immediate4": ([*BASES, *TABLE_LOADS, *SELECTOR32, *BUFFER_LOAD_IMM4, *WAIT, *SBUFFER_X4, *WAIT, *SBUFFER_VGPR, *LANE,
                    *STORE], HEAP_REFUSAL),
    # offset:0x20 after a mask that allows 0xffffffe0: the sum may overflow
    "overflow": (buffer_full(BUFFER_LOAD_IMM, selector=[*SELECTOR_HEAD, *MASK_WIDE]), HEAP_REFUSAL),
    # s_mov_b32 s11, s5 instead of s_mov_b32 s11, 0: the high word of the heap pointer is not the constant 0
    "high_word": ([0xbe880304, 0xbe890380, 0xbe8a0305, 0xbe8b0305, *TABLE_LOADS, *SELECTOR32, *BUFFER_LOAD, *WAIT,
                   *REWRITE, *LANE, *WAIT, *LOAD_X4, *STORE], HEAP_REFUSAL),
    "added_unmasked": (buffer_full(BUFFER_LOAD_ADDED, pre=ADD_HEAP_UNMASKED), HEAP_REFUSAL),
    "added_immediate": (buffer_full(BUFFER_LOAD_ADDED_IMM, pre=ADD_HEAP), HEAP_REFUSAL),
    # the load and its rewrite inside a one-block loop (s_cmp_eq_u32 s16, 0 ; s_cbranch_scc0 back to the load): the lowering
    # would refuse the byte window ("heap byte window loaded inside a loop"), so the analysis drops the candidate
    "loop": ([*BASES, *TABLE_LOADS, *SELECTOR32, *loop_body([*BUFFER_LOAD, *WAIT, *REWRITE, *LANE, *WAIT, *LOAD_X4]),
              *STORE], HEAP_REFUSAL),
    # a texture on the token route next to the same loop: the texture is not taken down with the buffer
    "mixed_loop": ([*BASES, *TABLE_LOADS, *SELECTOR32, *TOKEN_LOAD, *SAMPLER, *COORDS_2D,
                    *loop_body([*MIXED_BUFFER_LOAD, *WAIT, *MIXED_REWRITE, *MIXED_CONSUME]), *WAIT, *SAMPLE_2D, *STORE],
                   HEAP_REFUSAL),
}
# The same address with a proven range compiles (controls for the refusals above).
BUFFER_ACCEPTED["mask_wide"] = buffer_full(BUFFER_LOAD, selector=[*SELECTOR_HEAD, *MASK_WIDE])

EXPECTED_MANIFEST = """x2w-manifest 2
stage cs
group 32 1 1
ud 5
udsrc 0 heaptok base1d
udsrc 1 heaptok base2d
udsrc 2 heaptok base2da
udsrc 3 heaptok count
udsrc 4 heaptok null
srv 0 heaptok
srv 1 heaptokdims
srv 2 buf table 0 0
uav 0 heaptokmiss
uav 1 table 0 32
smpl 0 00000092 00000000 00000000 00000000
native 3
"""
EXPECTED_BUFFER_MANIFEST = """x2w-manifest 2
stage cs
group 32 1 1
ud 7
udsrc 0 heaptok base1d
udsrc 1 heaptok base2d
udsrc 2 heaptok base2da
udsrc 3 heaptok count
udsrc 4 heaptok null
udsrc 5 heaptok baseraw
udsrc 6 heaptok nullraw
srv 0 heaptok
srv 1 heaptokdims
srv 2 buf table 0 0
uav 0 heaptokmiss
uav 1 table 0 32
native 3
"""

FIXTURE_CASES = ("valid", "wrong_magic", "id_at_count", "id_max", "dims_mismatch", "content_token", "id_zero", "no_token")
BUFFER_FIXTURE_CASES = FIXTURE_CASES + ("second_view",)


def main():
    fixture, compile_dxil, sdk, adapter = sys.argv[1:5]
    ok_lines = 0

    def require(condition, message):
        nonlocal ok_lines
        if not condition:
            print("FAIL: " + message)
            sys.exit(1)
        ok_lines += 1
        print("ok: " + message)

    def run(command, expect_skip=False):
        result = subprocess.run([str(part) for part in command], capture_output=True, timeout=300)
        out = result.stdout.decode("utf-8", "replace")
        err = result.stderr.decode("utf-8", "replace")
        print("$ " + " ".join(pathlib.Path(str(c)).name if i == 0 else str(c) for i, c in enumerate(command)))
        for text in (out, err):
            for line in text.strip().splitlines()[-60:]:
                print("    " + line)
        print(f"    -> exit {result.returncode}")
        if result.returncode == 77 and expect_skip:
            print("fixture capability skip (77)")
            sys.exit(77)
        return result.returncode, out, err

    with tempfile.TemporaryDirectory(prefix="x2w_heap_token_") as scratch:
        base = pathlib.Path(scratch)
        roots = {}

        def root(text):
            if text not in roots:
                source = base / f"root{len(roots)}.hlsl"
                source.write_text(f'#define RS "{text}"')
                binary = base / f"root{len(roots)}.bin"
                subprocess.run([pathlib.Path(sdk) / "dxc.exe", "-T", "rootsig_1_1", "-E", "RS", "-Fo", binary, source],
                               check=True, capture_output=True)
                roots[text] = binary.read_bytes()
            return roots[text]

        counter = 0

        def request(name, words, root_text=ROOT):
            nonlocal counter
            counter += 1
            folder = base / f"req_{counter}_{name}"
            folder.mkdir()
            user = 6 if root_text in (ROOT, ROOT_STRIDES) else 5  # four reserved SGPRs, the table, and the resource heap
            sa = struct.pack("<7I", 0, 0, 0, 32 | (1 << 16), 1, 0, user << 1)
            return write_request(folder, words, root(root_text), sa)

        def compile_request(marker):
            output = marker.with_suffix(".cso")
            code, out, err = run([compile_dxil, sdk, marker.parent / "cache", "gfx1013-direct-cs@0", marker, output])
            return code, out, err, output

        if adapter != "controls":
            for mode in ("tex2d", "tex1d", "tex2da", "tex2d_exechalf", "tex2d_execnone"):
                marker = request(mode, PROGRAMS[mode])
                cache = base / f"cache_{mode}"
                cache.mkdir()
                code, out, err = run([fixture, sdk, cache, marker, adapter, mode], expect_skip=True)
                require(code == 0, f"fixture mode {mode} exits 0")
                for case in FIXTURE_CASES:
                    require(f"pass: {mode} {case}:" in out, f"{mode}: case {case} held")
                require(f"pass: {mode} the manifest names the token views and words" in out,
                        f"{mode}: the manifest names heaptok, heaptokdims, heaptokmiss and five heaptok words")
            for mode in BUFFER_PROGRAMS:
                marker = request(mode, BUFFER_PROGRAMS[mode])
                cache = base / f"cache_{mode}"
                cache.mkdir()
                code, out, err = run([fixture, sdk, cache, marker, adapter, mode], expect_skip=True)
                require(code == 0, f"fixture mode {mode} exits 0")
                for case in BUFFER_FIXTURE_CASES:
                    require(f"pass: {mode} {case}:" in out, f"{mode}: case {case} held")
                require(f"pass: {mode} the manifest names the token views and words" in out,
                        f"{mode}: the manifest names heaptok, heaptokdims, heaptokmiss and seven heaptok words")
            print(f"{ok_lines} assertions held")
            return

        # 1. The accepted programs compile, and the module reads the token and the heap.
        for name in ("tex2d", "tex1d", "tex2da", "all_ops", "unused"):
            marker = request(name, PROGRAMS[name])
            code, out, err, output = compile_request(marker)
            require(code == 0 and output.exists(), f"{name}: compiles")
            if name == "unused":
                # An eligible load without a consumer needs no token view or word.
                out_dir = base / "unused_out"
                code, out, err = run([compile_dxil, sdk, base / "cache_unused", "gfx1013-direct-cs@0", "--requests",
                                      marker.parent, out_dir])
                text = (out_dir / (marker.stem[len("req_"):] + ".txt")).read_text()
                require(code == 0 and "heaptok" not in text, "unused: a token load without a consumer publishes no token line")
                continue
            listing = subprocess.run([pathlib.Path(sdk) / "dxc.exe", "-dumpbin", output], capture_output=True,
                                     text=True).stdout
            require("@dx.op.createHandleFromHeap(i32 218" in listing, f"{name}: the texture comes from createHandleFromHeap")
            require("@dx.op.waveIsFirstLane(i32 110)" in listing, f"{name}: the miss is counted by the first lane (op 110)")
            require("@dx.op.atomicBinOp.i32(i32 78" in listing, f"{name}: the miss counter is an atomic add (op 78)")
            require(listing.count("@dx.op.rawBufferLoad.i32(") >= 3,
                    f"{name}: the module loads the token words and the dimension")
            require(", 1448555096" in listing, f"{name}: the module compares the view token magic")
        marker = request("tex2d", PROGRAMS["tex2d"])

        # 2. The published manifest.
        out_dir = base / "requests_out"
        code, out, err = run([compile_dxil, sdk, base / "cache_requests", "gfx1013-direct-cs@0", "--requests",
                              marker.parent, out_dir])
        manifest = out_dir / (marker.stem[len("req_"):] + ".txt")
        require(code == 0 and manifest.exists(), "--requests publishes a manifest for a heap token program")
        require(manifest.read_text() == EXPECTED_MANIFEST, "the manifest names the token views and the five token words")
        # Control: a program without a token load publishes no token line.
        plain = request("plain", [*BASES, *TABLE_LOADS, 0xbf810000])
        plain_out = base / "plain_out"
        code, out, err = run([compile_dxil, sdk, base / "cache_plain", "gfx1013-direct-cs@0", "--requests",
                              plain.parent, plain_out])
        text = (plain_out / (plain.stem[len("req_"):] + ".txt")).read_text()
        require(code == 0 and "heaptok" not in text, "control: a program without a token load has no token line")

        # 3. Consumers that make the load not eligible keep today's refusal text.
        for name, words in CONSUMER_CONTROLS.items():
            code, out, err, output = compile_request(request("c_" + name, words))
            require(code != 0 and HEAP_REFUSAL in err and not output.exists(),
                    f"{name}: refused with \"{HEAP_REFUSAL}\" and no .cso")
        code, out, err, output = compile_request(request("c_mask_clear", MASK_CLEAR))
        require(code == 0 and output.exists(), "control: a lane mask clear of the token words keeps the program eligible")
        # 4. Address shapes.
        for name, (words, text) in ADDRESS_CONTROLS.items():
            code, out, err, output = compile_request(request("a_" + name, words))
            require(code != 0 and text in err and not output.exists(), f"{name}: refused with \"{text}\" and no .cso")
        for name, words in ACCEPTED_ADDRESS.items():
            code, out, err, output = compile_request(request("a_" + name, words))
            require(code == 0 and output.exists(), f"control: {name} compiles")
        # 5. Without the heap flag there is no heap base to load from.
        code, out, err, output = compile_request(request("noheap", PROGRAMS["tex2d"], ROOT_NO_HEAP))
        require(code != 0 and not output.exists(), "a root without the heap flag does not compile the token program")

        # 6. GPU-selected raw buffers. The eligible programs compile and publish seven token words; the module reads the
        # token, checks it and reads the buffer from the heap.
        for name, words in {**BUFFER_PROGRAMS, **BUFFER_ACCEPTED, **MIXED_PROGRAMS}.items():
            marker = request("b_" + name, words)
            code, out, err, output = compile_request(marker)
            require(code == 0 and output.exists(), f"{name}: compiles")
            listing = subprocess.run([pathlib.Path(sdk) / "dxc.exe", "-dumpbin", output], capture_output=True,
                                     text=True).stdout
            require("@dx.op.createHandleFromHeap(i32 218" in listing, f"{name}: the buffer comes from createHandleFromHeap")
            require("@dx.op.waveIsFirstLane(i32 110)" in listing, f"{name}: the miss is counted by the first lane (op 110)")
            require(listing.count("@dx.op.rawBufferLoad.i32(") >= 4,
                    f"{name}: the module loads the token words, the dimension and the data")
            require(", 1448555096" in listing,
                    f"{name}: the module compares the view token magic")
            out_dir = base / f"b_{name}_out"
            code, out, err = run([compile_dxil, sdk, base / f"cache_b_{name}", "gfx1013-direct-cs@0", "--requests",
                                  marker.parent, out_dir])
            text = (out_dir / (marker.stem[len("req_"):] + ".txt")).read_text()
            if name in ("rawbuf", "rawbuf_waterfall", "sbuf", "x1", "x3", "immediate", "sbuf_offset", "mask_wide"):
                require(code == 0 and text == EXPECTED_BUFFER_MANIFEST,
                        f"{name}: the manifest names the token views and the seven token words, and no heap buffer view")
            else:
                require(code == 0 and "udsrc 6 heaptok nullraw\n" in text and "udsrc 4 heaptok null\n" in text and
                        "ud 7\n" in text, f"{name}: a texture and a buffer publish seven token words")
        # Controls: a V# use that is not the byte window of a raw load or a scalar buffer load keeps today's refusal.
        for name, (words, text) in BUFFER_CONTROLS.items():
            code, out, err, output = compile_request(request("bc_" + name, words))
            require(code != 0 and text in err and not output.exists(), f"{name}: refused with \"{text}\" and no .cso")
        # Mixed: a buffer load that is not eligible does not take the textures off the token route (and the reverse).
        for name, (words, text) in MIXED_CONTROLS.items():
            code, out, err, output = compile_request(request("mc_" + name, words))
            require(code != 0 and text in err and not output.exists(), f"mixed {name}: refused with \"{text}\" and no .cso")
        for name, (words, text) in BUFFER_ADDRESS_CONTROLS.items():
            code, out, err, output = compile_request(request("ba_" + name, words))
            require(code != 0 and text in err and not output.exists(), f"buffer {name}: refused with \"{text}\" and no .cso")
        # The word budget: 25 strides + 7 token words fit; 26 do not, and the buffer route is dropped (today's text).
        code, out, err, output = compile_request(request("strides25", stride_program(25), ROOT_STRIDES))
        require(code == 0 and output.exists(), "25 descriptor strides next to the seven token words compile")
        code, out, err, output = compile_request(request("strides26", stride_program(26), ROOT_STRIDES))
        require(code != 0 and HEAP_REFUSAL in err and not output.exists(),
                f"26 descriptor strides: the buffer route is dropped, refused with \"{HEAP_REFUSAL}\" and no .cso")
        # Texture-only programs keep their five words (the same program with a buffer has seven).
        code, out, err, output = compile_request(request("t_only", PROGRAMS["tex2d"]))
        require(code == 0, "control: the texture-only program still compiles")

    print(f"{ok_lines} assertions held")


if __name__ == "__main__":
    main()
