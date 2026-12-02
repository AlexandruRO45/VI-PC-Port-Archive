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
native 2
"""

FIXTURE_CASES = ("valid", "wrong_magic", "id_at_count", "id_max", "dims_mismatch", "content_token", "id_zero", "no_token")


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
            user = 6 if root_text == ROOT else 5  # four reserved SGPRs, the table, and the resource heap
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

    print(f"{ok_lines} assertions held")


if __name__ == "__main__":
    main()
