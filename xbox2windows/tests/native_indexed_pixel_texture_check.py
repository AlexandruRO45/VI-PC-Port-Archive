"""Verify bounded eight-DWORD PS texture lookups in the linked native path."""
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, publish, vertex, words


# Explicit words of the fixture's point sampler (2 bits set at bit 54).
SAMPLER = [0xbeac0380, 0xbead03ff, 0x00c00000, 0xbeae0380, 0xbeaf0380]
# An implicit-LOD sample needs a representable mip filter: MIP_FILTER (word 2,
# bits 27:26) = 1 (point), matching the draw's static MIN_MAG_MIP_POINT sampler.
MIP_POINT_SAMPLER = [0xbeac0380, 0xbead03ff, 0x00c00000, 0xbeae03ff, 0x04000000, 0xbeaf0380]


def table_source(original):
    # Adapt the existing MRT draw. t0 holds one runtime byte offset and the UV
    # offset. t1 and t2 have different colors and different spatial patterns.
    source = list(struct.unpack(f"<{len(original) // 4}I", original))
    start = source.index(0xf4100000 | (16 << 6) | 10)
    assert source[start + 1] == 0xfa000020 and source[start + 3] == 0xfa000038

    # Move the table base to s[48:49] before reading s[16:23] and s[24:31].
    source[0:2] = [0xbe800300 | (48 << 16) | 8, 0xbe800380 | (49 << 16)]
    source[start - 2] = (source[start - 2] & ~63) | 24

    # Interleave a different destination between the two writes defining v80.
    # Only v47 and v81 need initial upper halves for their partial exports.
    initial = [0x7e000280 | (dst << 17) for dst in (47, 81)]
    lo = source.index(0xcc214000 | 80)
    high, other_low = source[lo+2:lo+4], source[lo+4:lo+6]
    assert high[0] == 0xcc224000 | 80 and other_low[0] == 0xcc214000 | 81
    source[lo+2:lo+6] = other_low + high
    return source, start, initial


def waterfall_program(original, modifier=None, byte_key=False, implicit=False, column=False, spread=False):
    # Replace the first sample's fixed t1 descriptor with a guest waterfall.
    # Each lane derives a slot of table 0 from its own U coordinate; one pass
    # per distinct slot loads that descriptor and samples for those lanes only.
    source, start, initial = table_source(original)
    offset_load = source[start + 2:start + 4]
    first = start + 14  # m0, two interpolation pairs and two UV adds precede it
    assert source[first:first + 2] == [0xf09c0708, 0x01642006], source[first:first + 2]
    image = [0xf0800708 if implicit else 0xf09c0708, 0x01642006]  # v[32:34] from v[6:7], s[16:23]

    mask = 7 if modifier == "short-table" else 1
    if column:
        # U is (x + 0.5) / 8 at the pixel centers of the 8x4 target.
        key = [0x10120cf6, 0x101212f4, 0x7e120f09]  # v9 = u32(2.0 * (4.0 * v6)), the pixel column
    else:
        key = [0x7e120f06]  # v_cvt_u32_f32 v9, v6
    if modifier != "unbounded":
        key.append(0x36121280 | mask)  # v_and_b32 v9, mask, v9
    if spread:
        key.append(0x34121281)  # v_lshlrev_b32 v9, 1, v9: slots 0 and 2, no lane selects slot 1
    if byte_key:
        key.append(0x34121285)  # v_lshlrev_b32 v9, 5, v9
    t2 = [0xf40c0000 | (24 << 6) | 24, 0xfa000040]  # fixed s_load_dwordx8 s[24:31], s[48:49], 64
    if modifier == "counter":
        # Not a waterfall: a uniform two-pass counter loop around a local CMPX
        # region and the fixed t1 sample. It stays with the generic lowering.
        block = [0xf40c0418, 0xfa000020,  # s_load_dwordx8 s[16:23], s[48:49], 32
                 0xbefe0a7e,  # s_wqm_b64 exec, exec: the CMPX region needs a whole-quad parent
                 0xb0330002]  # s_movk_i32 s51, 2
        head = len(block)
        block += [0xbeb4047e,  # s_mov_b64 s[52:53], exec
                  0x7c2800f4,  # v_cmpx_gt_f32 2.0, v0
                  0x7e1402f2,  # v_mov_b32 v10, 1.0
                  0xbefe0434,  # s_mov_b64 exec, s[52:53]
                  *image,
                  0x8133c133,  # s_add_i32 s51, s51, -1
                  0xbf078033]  # s_cmp_lg_u32 s51, 0
        block.append(0xbf850000 | ((head - len(block) - 1) & 0xffff))  # s_cbranch_scc1
        return words(*initial, *source[:start], *offset_load, *t2, *SAMPLER,
                     *source[start + 7:first], *block, *source[first + 2:])
    left = 0xbeb6046a if modifier == "wrong-mask" else 0xbeb6047e
    block = list(key)
    enter = len(block)
    if modifier == "enter":
        block.append(None)  # s_cbranch_scc0 into the loop body, patched below
    block += [0xbeb4047e, left]  # s[52:53] restores, s[54:55] tracks pending lanes
    head = len(block)
    block.append(0x7e640509)  # v_readfirstlane_b32 s50, v9
    block.append(0x7da41233 if modifier == "wrong-key" else 0x7da41232)  # v_cmpx_eq_u32 s50 (or s51), v9
    if not byte_key:
        block.append(0x8f328532)  # s_lshl_b32 s50, s50, 5
    load = len(block)
    block.extend([0xf40c0418, 50 << 25, *image])  # s_load_dwordx8 s[16:23], s[48:49], s50
    if modifier == "enter":
        block[enter] = 0xbf840000 | ((load - enter - 1) & 0xffff)
    block.append(0xbeb63a36)  # s_andn2_wrexec_b64 s[54:55], s[54:55]
    if modifier == "effect":
        block.append(0x7e0a0281)  # v_mov_b32 v5, 1 runs once per pass
    branch = 0xbf890000 if byte_key else 0xbf850000  # s_cbranch_execnz / s_cbranch_scc1
    target = head + 1 if modifier == "backedge" else head  # "backedge" skips the key read
    block.append(branch | ((target - len(block) - 1) & 0xffff))
    block.append(0xbefe0434)  # s_mov_b64 exec, s[52:53]

    return words(*initial, *source[:start], *offset_load, *t2, *(MIP_POINT_SAMPLER if implicit else SAMPLER),
                 *source[start + 7:first], *block, *source[first + 2:])


def texture_program(original, mask, opposite, base_offset=32):
    source, start, initial = table_source(original)
    offset_load = source[start + 2:start + 4]
    sampler = SAMPLER

    def and_mask(dst, src):
        return 0x87000000 | (dst << 16) | ((128 + mask) << 8) | src

    # s40 = s12 & mask; s41 = (s12 ^ toggle) & mask. Select each
    # descriptor from the same base byte offset in the same bound root table.
    toggle = 32 if opposite else 0
    lookups = [*offset_load, and_mask(40, 12),
               0xf40c0000 | (16 << 6) | 24, (40 << 25) | base_offset,
               0x89000000 | (41 << 16) | ((128 + toggle) << 8) | 12,
               and_mask(41, 41), 0xf40c0000 | (24 << 6) | 24, (41 << 25) | base_offset]
    return words(*initial, *source[:start], *lookups, *sampler, *source[start + 7:])


NONUNIFORM_SPAN = re.compile(r"call %dx\.types\.Handle @dx\.op\.createHandleFromBinding\(i32 217, "
                             r"%dx\.types\.ResBind \{ i32 (\d+), i32 (\d+), i32 \d+, i8 0 \}, i32 %[\w.]+, i1 true\)")


def check_waterfalls(work, compiler, sdk, vs, ps, root):
    # A bound-table waterfall becomes one sample through a nonuniform index
    # into the proven two-slot span. Loops that cannot be projected per lane
    # stay refused.
    cache, output = work / "cache", work / "objects"

    def compile_request(name, program):
        key = publish(work / name, program, vs, root, ps_inputs=(2, 2))
        result = subprocess.run([compiler, sdk, cache, "gfx1013-container-pair",
                                 "--requests", work / name, output], capture_output=True, text=True)
        return key, result

    for name, byte_key, implicit in (("waterfall-slot", False, False), ("waterfall-byte", True, False),
                                     ("waterfall-implicit", False, True)):
        key, result = compile_request(name, waterfall_program(ps, byte_key=byte_key, implicit=implicit))
        assert result.returncode == 0, result.stderr
        views = {line.split(" ", 2)[2] for line in (output / f"{key}.txt").read_text().splitlines()
                 if line.startswith("srv ")}
        assert {"tex2d table 0 0", "tex2d table 0 32", "tex2d table 0 64"} <= views, views
        dump = subprocess.check_output([Path(sdk) / "dxc.exe", "-dumpbin", output / f"{key}.ps.cso"], text=True)
        spans = [(int(low), int(high)) for low, high in NONUNIFORM_SPAN.findall(dump)]
        assert len(spans) == 1 and spans[0][1] == spans[0][0] + 1, dump
        sample_level = dump.count("call %dx.types.ResRet.f32 @dx.op.sampleLevel.f32(")
        sample_grad = dump.count("call %dx.types.ResRet.f32 @dx.op.sampleGrad.f32(")
        if implicit:
            # The guest pass lowers coverage, not the quad: gradients come from
            # the original coordinates of the whole quad, helper lanes included.
            assert (sample_level, sample_grad) == (1, 1), dump
            assert "@dx.op.unary.f32(i32 83," in dump and "@dx.op.unary.f32(i32 84," in dump, dump
        else:
            assert (sample_level, sample_grad) == (2, 0), dump
        print(name, "nonuniform span", spans[0])

    for name, refusal in (("unbounded", "waterfall requires a bounded aligned material index"),
                          ("short-table", "indexed SRV span exceeds its declared root range"),
                          ("effect", "the retry does not directly follow the s_andn2_wrexec update of the pending lanes"),
                          ("wrong-mask", "the pending or restored lanes are not a copy of the entering EXEC"),
                          ("wrong-key", "the compare does not select the lanes holding the read key"),
                          ("backedge", "the backedge does not target the readfirstlane head"),
                          ("enter", "a branch enters the loop past an EXEC copy")):
        key, result = compile_request("waterfall-" + name, waterfall_program(ps, modifier=name))
        assert result.returncode and not (output / f"{key}.txt").exists(), (name, result.stderr)
        assert refusal in result.stderr, (name, result.stderr)
        print("waterfall-" + name, "refused")

    # A uniform counter loop around a local CMPX region and an image is not a
    # waterfall attempt. The detector must leave it to the generic loop
    # lowering, which may translate it or refuse it for its own reason.
    key, result = compile_request("waterfall-counter", waterfall_program(ps, modifier="counter"))
    assert "pixel descriptor waterfall" not in result.stderr, result.stderr
    assert result.returncode or (output / f"{key}.ps.cso").exists(), result.stdout
    print("waterfall-counter", "translated" if result.returncode == 0 else result.stderr.strip())


# Guest table 0 as the writer's --waterfall mode fills it, by byte offset.
WATERFALL_TABLE = {0: "A", 32: "B", 64: "C", 96: "buf"}


def draw_waterfalls(work, writer, compiler, sdk, adapter, vs, ps, root):
    # Lanes select a slot from their pixel column: two textures in alternate
    # columns (repeated indices in every quad), slots 0 and 2 of a three-slot
    # span (slot 1 has no lane), and the alternate selection at implicit LOD.
    # The writer computes each expected color from the texture contents and
    # the pixel position.
    cache, output = work / "cache", work / "objects"
    for mode, program in (("alternate", waterfall_program(ps, column=True)),
                          ("empty", waterfall_program(ps, column=True, spread=True)),
                          ("implicit", waterfall_program(ps, column=True, implicit=True))):
        name = "waterfall-draw-" + mode
        key = publish(work / name, program, vs, root, ps_inputs=(2, 2))
        result = subprocess.run([compiler, sdk, cache, "gfx1013-container-pair",
                                 "--requests", work / name, output], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        views = []
        for line in (output / f"{key}.txt").read_text().splitlines():
            if not line.startswith("srv "):
                continue
            _, register, kind, table, parameter, offset = line.split()
            view = WATERFALL_TABLE[int(offset)]
            assert (table, parameter, int(register)) == ("table", "0", len(views)), line
            assert kind == ("buf" if view == "buf" else "tex2d"), line
            views.append(view)
        # Slot 1 (B) stays declared in the empty case; C also backs the fixed MRT1 sample.
        assert set(views) == {"buf", "A", "B", "C"} and len(views) == (5 if mode == "empty" else 4), views
        result = subprocess.run([writer, "--waterfall", adapter, sdk, cache, output / f"{key}.ps.cso",
                                 output / f"{key}.vs.cso", mode, ",".join(views)], text=True, capture_output=True)
        print(name, result.returncode, result.stdout.strip(), result.stderr.strip())
        if result.returncode == 77:
            return 77
        assert result.returncode == 0, result.stderr
    return 0


def run(work, writer, compiler, sdk, adapter):
    subprocess.run([writer, "--write-fixture", work], check=True)
    vs, ps, root = [(work / name).read_bytes() for name in ("vertex.bin", "pixel.bin", "root.bin")]
    check_waterfalls(work, compiler, sdk, vs, ps, root)
    if draw_waterfalls(work, writer, compiler, sdk, adapter, vs, ps, root) == 77:
        return 77
    cache, output = work / "cache", work / "objects"
    for name, mask, offset, refusal in (
        ("distinct", 32, 32, ""), ("same", 32, 32, ""),
        ("unaligned", 31, 32, "32-byte-aligned SRV offset"),
        ("short-table", 32, 96, "exceeds its declared root range"),
    ):
        program = texture_program(ps, mask, name != "same", offset)
        key = publish(work / name, program, vs, root, ps_inputs=(2, 2))
        result = subprocess.run([compiler, sdk, cache, "gfx1013-container-pair",
                                 "--requests", work / name, output], capture_output=True, text=True)
        if refusal:
            assert result.returncode and refusal in result.stderr, result.stderr
            print(name, refusal)
            continue
        assert result.returncode == 0, result.stderr
        manifest = (output / f"{key}.txt").read_text().splitlines()
        assert {"srv 1 tex2d table 0 32", "srv 2 tex2d table 0 64"} <= set(manifest), manifest
        result = subprocess.run([writer, adapter, sdk, cache, output / f"{key}.ps.cso", output / f"{key}.vs.cso"],
                                text=True, capture_output=True)
        print(name, result.returncode, result.stdout.strip(), result.stderr.strip())
        if result.returncode == 77:
            return 77
        if name == "distinct":
            assert result.returncode == 0, result.stderr
        else:
            assert result.returncode and "sampled MRT mismatch" in result.stderr, result.stderr

    # Type 5 denotes the global resource heap. A real table at root 0 exists,
    # but a load via this unrelated ABI input must never resolve to that table.
    heap = [0xbe810380, 0x8702a002, 0xf40c0200, 2 << 25, 0x7e000280, 0x7e020280,
            0xf0000108, 0x00020000]
    pixel = patched_pixel(len(heap), heap, root_inputs=((5, 0, 1, 0, 0), (0, 0, 1, 0, 0x102)))
    request = work / "global-heap"
    key = publish(request, vertex(), pixel, root)
    result = subprocess.run([compiler, sdk, cache, "gfx1013-container-pair",
                             "--requests", request, output], capture_output=True, text=True)
    assert result.returncode and not (output / f"{key}.txt").exists(), result.stderr
    assert "direct descriptor address outside bound table" in result.stderr, result.stderr
    print("global-heap", result.stderr.strip())
    return 0


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        sys.exit(run(Path(folder), *sys.argv[1:]))
