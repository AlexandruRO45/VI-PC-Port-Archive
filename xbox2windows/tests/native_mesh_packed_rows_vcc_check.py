"""Check packed mesh exports and wave-uniform VCC branches in validated DXIL."""
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from native_direct_container_check import pack, signature_rows, words
from native_direct_mesh_check import _sop1, _sop2, _sopc, triangle
from native_mesh_output_mask_check import saveexec_skip


SSA = r"%[\w.]+"
VCC_REFUSAL = "VCC branch without a whole-wave mask"
PACKED_REFUSAL = "unproven packed mesh signature rows"


def mesh_container(code, outputs, attributes):
    record = 112
    io = record + 84
    body = bytearray(io + 0x450)
    struct.pack_into("<Q", body, 0, 6)
    for offset in (8, 16, 24, 32, 40, 48, 96):
        struct.pack_into("<Q", body, offset, 0xDEADBEEFDEADBEEF)
    struct.pack_into("<Q", body, 72, record)
    struct.pack_into("<QQ", body, record, len(body), len(code))
    struct.pack_into("<I", body, io + 0x188, len(attributes))
    for index, (row, target, flags) in enumerate(attributes):
        struct.pack_into("<6B", body, io + 0xc8 + 6 * index, 6, row, target, 0, 0, flags)
    struct.pack_into("<HHH", body, io + 0x448, 128, 3, 1)
    body[io + 0x44f] = 2
    signature = signature_rows([(b"SV_Position", 1, 3, 0, 15), *outputs])
    return pack(body + code, ((b"OSG1", signature),))


def definitions(text):
    return {name: expr.split("  ;", 1)[0] for name, expr in re.findall(rf"^\s*({SSA}) = (.+)$", text, re.M)}


def check_reads(text, packed, rows, first_element=1, total_reads=None):
    """Check source DWORD and half, signature element, and relative column."""
    defs = definitions(text)
    stores = re.findall(
        rf"call void @dx\.op\.storeVertexOutput\.f32\(i32 171, i32 (\d+), i32 0, i8 (\d+), "
        rf"float ({SSA}), i32 {SSA}\)", text)
    expected = []
    dword = 0
    for element, (name, row, mask) in enumerate(rows, first_element):
        components = "".join(c for i, c in enumerate("xyzw") if mask & (1 << i))
        assert re.search(rf"^;\s*{name}\s+0\s+{components}\s+{row}\s+NONE\s+float\b", text, re.M), text
        for col in range(len(components)):
            half = f"lshr i32 {packed[dword + col // 2]}, 16" if col % 2 else (
                f"and i32 {packed[dword + col // 2]}, 65535")
            expected.append((element, col, half))
        dword += (len(components) + 1) // 2
    actual = []
    for element, col, value in stores:
        if not first_element <= int(element) < first_element + len(rows):
            continue
        unpack = re.fullmatch(rf"call float @dx\.op\.legacyF16ToF32\(i32 131, i32 ({SSA})\)", defs[value])
        assert unpack, text
        actual.append((int(element), int(col), defs[unpack[1]]))
    assert actual == expected, (expected, actual, text)
    assert text.count("call float @dx.op.legacyF16ToF32(") == (total_reads or len(expected)), text


def check_packed(run):
    packed = (0x40003c00, 0x44004200, 0x46004500, 0x48004700)
    moves = [word for v, value in enumerate(packed, 10) for word in (0x7e0002ff | (v << 17), value)]
    program = triangle()
    texcoord = (b"TEXCOORD", 0, 6, 1, 3)
    color = (b"COLOR", 0, 6, 2, 2)
    normal = (b"NORMAL", 0, 6, 3, 15)
    tangent = (b"TANGENT", 0, 6, 4, 1)

    def fixture(name, rows, channels, error=None, *, attributes=((1, 0, 3),), extra=()):
        code = words(*program[:11], *moves, 0xf80000cf, program[12],
                     0xf8000200 | channels, 0x0d0c0b0a, *extra, *program[13:])
        return run(name, "gfx1013-container-ms", mesh_container(code, rows, attributes), error)

    for name, rows, channels in (
        ("one-float2", [texcoord], 1),
        ("one-float4", [(*texcoord[:4], 15)], 3),
        ("one-zw", [(*texcoord[:4], 12)], 1),
        ("three-rows", [normal, texcoord, color], 15),  # Deliberately out of register order.
        ("four-rows", [texcoord, color, (*normal[:4], 4), tangent], 15),
    ):
        text = fixture(name, rows, channels)
        check_reads(text, packed, [(s[0].decode(), s[3], s[4]) for s in sorted(rows, key=lambda s: s[3])])
    text = fixture("separate-packed-targets", [texcoord, color], 1, attributes=((1, 0, 3), (2, 1, 3)),
                   extra=(0xf8000211, 0x0d0c0a0b))
    check_reads(text, packed, [("TEXCOORD", 1, 3), ("COLOR", 2, 2)])

    fixture("too-many-dwords", [texcoord, color, normal, tangent], 15,
            "unsupported packed mesh signature channels")
    fixture("missing-channel", [texcoord, color, normal], 13, "packed mesh export omits a signature channel")
    fixture("noncontiguous-mask", [(*texcoord[:4], 5)], 1, "noncontiguous signature channels")
    fixture("integer-tail", [texcoord, (b"COLOR", 0, 1, 2, 2)], 3, PACKED_REFUSAL)
    fixture("integer-first", [(b"TEXCOORD", 0, 1, 1, 3)], 1, PACKED_REFUSAL)
    fixture("shared-integer-row", [texcoord, (b"COLOR", 0, 1, 1, 12)], 3, PACKED_REFUSAL)
    fixture("mixed-target", [texcoord, (b"COLOR", 0, 1, 2, 3)], 3, PACKED_REFUSAL,
            attributes=((1, 0, 3), (2, 0, 0)))
    fixture("ambiguous-tail", [texcoord, color, normal], 15, PACKED_REFUSAL,
            attributes=((1, 0, 3), (2, 1, 3)))
    fixture("repeated-target", [texcoord], 1, PACKED_REFUSAL, extra=(0xf8000201, 0x0d0c0b0a))


def check_order(run):
    program = triangle()
    # Compute the flat thread index before initializing position and attributes.
    flat = [0x9396ff03, 0x40018, *program[3:5], 0xd7660000, 0x200c1,
            0xd7460000, 22 | (134 << 9) | (256 << 18)]
    packed = (0x40003c00, 0x44004200)
    moves = [word for v, value in enumerate(packed, 10) for word in (0x7e0002ff | (v << 17), value)]
    prefix = [*program[:3], *flat, *program[5:11], *moves]
    pos = program[11:13]
    param0 = [0xf8000203, 0x0b0a]  # exp param0 v10, v11
    param1 = [0xf8000211, 10]      # exp param1 v10
    texcoord = (b"TEXCOORD", 0, 6, 1, 3)
    color = (b"COLOR", 0, 6, 2, 1)
    normal = (b"NORMAL", 0, 6, 3, 3)
    expected = [("TEXCOORD", 1, 3), ("COLOR", 2, 1)]
    attributes = ((1, 0, 3), (3, 1, 3))

    def fixture(name, body, error=None, *, rows=(normal, color, texcoord), records=attributes):
        code = words(*prefix, *body, *program[13:])
        return run(name, "gfx1013-container-ms", mesh_container(code, rows, records), error)

    text = fixture("lower-param-last", [*pos, *param1, *param0])
    check_reads(text, (packed[0], *packed), [("NORMAL", 3, 3), *expected])
    text = fixture("packed-param-before-position", [*param0, *pos, *param1])
    check_reads(text, packed, expected, first_element=0, total_reads=5)
    check_reads(text, packed, [("NORMAL", 3, 3)], first_element=3, total_reads=5)

    def skipped(count):
        return [_sop1(3, 20, 128 + count), *saveexec_skip(param0)]

    text = fixture("allocated-vertex-saveexec", [*pos, *param1, *skipped(3)])
    check_reads(text, (packed[0], *packed), [("NORMAL", 3, 3), *expected])
    assert "%mesh_work" in text and "icmp ult i32" in text, text
    fixture("narrower-saveexec", [*pos, *param1, *skipped(2)],
            "mesh scalar branch crosses allocation, EXEC or export")
    fixture("ambiguous-tail-after-both-anchors", [*pos, *param1, *param0], PACKED_REFUSAL,
            rows=((*color[:3], 4, color[4]), normal, texcoord))
    fixture("missing-tail-dword", [*pos, *param1, (param0[0] & ~2), param0[1]],
            "packed mesh export omits a signature channel")
    fixture("repeated-lower-param", [*pos, *param1, *param0, *param0], PACKED_REFUSAL)


def check_vcc(run, raw):
    program = triangle()
    root_move = _sop1(3, 21, 20)  # s21 = the root constant.
    uniform_cmp = [0xd4c4006a, 21 | (134 << 9)]  # v_cmp_gt_u32_e64 vcc, s21, 6
    count_cmp = 0x7d880015  # v_cmp_gt_u32_e32 vcc, s21, v0
    exec_cmp = 0x7da80015   # v_cmpx_gt_u32_e32 s21, v0
    mov_exec = _sop1(4, 106, 126)
    zero, ones = _sop1(4, 106, 128), _sop1(4, 106, 193)
    nop = 0xbf800000
    save_exec, restore_exec = _sop1(4, 12, 126), _sop1(4, 126, 12)

    def fixture(name, prefix, value=None, *, take_zero=False, suffix=(), error=None):
        branch = 0xbf860001 if take_zero else 0xbf870001
        text = run(name, "gfx1013-raw-ms", words(*prefix, branch, nop, *suffix, *program), error)
        if error:
            return
        defs = definitions(text)
        match = re.search(rf"br i1 ({SSA}), label %mesh_edge\d+, label %mesh_fall{4 * len(prefix)}\b", text)
        assert match, text

        def expand(operand):
            expr = defs[operand]
            if expr.startswith("call i32 @dx.op.flattenedThreadIdInGroup.i32"):
                return "thread"
            if re.fullmatch(rf"extractvalue %dx\.types\.CBufRet\.i32 {SSA}, 0", expr):
                return "root"
            return "(" + re.sub(SSA, lambda part: expand(part[0]), expr).replace("4294967295", "-1") + ")"

        predicate = "eq" if take_zero else "ne"
        assert expand(match[1]) == f"(icmp {predicate} i32 {value}, 0)", (value, expand(match[1]), text)

    def mask(value):
        cond = f"(icmp ne i32 (zext i1 (icmp eq i32 root, {value}) to i32), 0)"
        return f"(sub i32 0, (select i1 {cond}, i32 1, i32 0))"

    select_masks = [_sopc(6, 21, 129), _sop2(11, 22, 193, 128),
                    _sopc(6, 21, 130), _sop2(11, 24, 193, 128)]
    for width in (32, 64):
        def vcc_words(lo, hi):
            return lo if width == 32 else f"(or i32 {lo}, {hi})"

        raw.with_suffix(".mslayout").write_text(f"mesh1 128 3 1 2 128 {width}\nconstants 20 0 1")
        flat = [0x9396ff03, 0x40018, *program[3:5], 0xd7660000, 0x200c1,
                0xd7460000, 22 | ((128 + width.bit_length() - 1) << 9) | (256 << 18)]
        any_lane = ("(icmp ugt i32 (select i1 (icmp ult i32 root, 128), i32 root, i32 128), "
                    f"(sub i32 thread, (and i32 thread, {width - 1})))")
        uniform = "(icmp ugt i32 root, 6)"
        for take_zero in (False, True):
            tag = f"wave{width}-{'z' if take_zero else 'nz'}"
            for name, prefix, condition in (
                ("uniform-compare", [*uniform_cmp], f"(zext i1 {uniform} to i32)"),
                ("constant-zero", [zero], "0"),
                ("constant-ones", [ones], "-1"),
                ("exec-copy", [mov_exec], "1"),
                ("lane-count", [*flat, count_cmp], f"(zext i1 {any_lane} to i32)"),
            ):
                fixture(f"{tag}-{name}", [root_move, *prefix], condition, take_zero=take_zero)
            for name, opcode in (("and", 15), ("or", 17), ("xor", 19), ("andn2", 21)):
                rhs = f"(xor i32 {mask(2)}, -1)" if name == "andn2" else mask(2)
                op = "and" if name == "andn2" else name
                word = f"({op} i32 {mask(1)}, {rhs})"
                fixture(f"{tag}-{name}", [root_move, *select_masks, _sop2(opcode, 106, 22, 24)],
                        vcc_words(word, word), take_zero=take_zero)

            word = f"(and i32 -1, {mask(1)})"
            fixture(f"{tag}-and-exec", [root_move, *select_masks[:2], _sop2(15, 106, 126, 22)],
                    vcc_words(word, word), take_zero=take_zero)
            fixture(f"{tag}-and-exec-sgprs", [root_move, _sop1(3, 22, 21), _sop1(3, 23, 128),
                    _sop2(15, 106, 126, 22)], vcc_words("(and i32 -1, root)", "(and i32 -1, 0)"),
                    take_zero=take_zero)
            high_only = [_sop1(3, 22, 128), _sop1(3, 23, 21)]
            fixture(f"{tag}-mov-high-only", [root_move, *high_only, _sop1(4, 106, 22)],
                    vcc_words("0", "root"), take_zero=take_zero)
            fixture(f"{tag}-xor-high-only", [root_move, *high_only, _sop2(19, 106, 22, 128)],
                    vcc_words("(xor i32 0, 0)", "(xor i32 root, 0)"), take_zero=take_zero)
            for name, body, condition in (
                ("exec-copy-under-skip", [mov_exec], any_lane),
                ("uniform-compare-under-skip", uniform_cmp, f"(and i1 {uniform}, {any_lane})"),
            ):
                fixture(f"{tag}-{name}", [root_move, *flat, save_exec, exec_cmp,
                        0xbf880000 | (len(body) + 2), *body], f"(zext i1 {condition} to i32)",
                        take_zero=take_zero, suffix=[restore_exec])

            for name, prefix in (
                ("varying-compare", [*program[3:5], count_cmp]),  # Wave-lane index is not a flat thread ID.
                ("overwritten-lo", [ones, _sop1(3, 106, 128)]),
                ("overwritten-hi", [*uniform_cmp, _sop1(3, 107, 128)]),
            ):
                fixture(f"{tag}-{name}", [root_move, *prefix], take_zero=take_zero, error=VCC_REFUSAL)


def main():
    compiler, sdk = map(Path, sys.argv[1:3])
    out = Path(__file__).resolve().parents[1] / "out"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        raw = root / "fixture.ms"
        hlsl = root / "root.hlsl"
        hlsl.write_text('#define RS "RootConstants(num32BitConstants=1,b0)"\n')
        dxc = sdk / "dxc.exe"
        subprocess.run([dxc, "-T", "rootsig_1_1", "-E", "RS", "-Fo", raw.with_suffix(".root"), hlsl], check=True)

        def run(name, kind, code, error=None):
            source = raw if kind == "gfx1013-raw-ms" else root / f"{name}.dxbc"
            source.write_bytes(code)
            output = root / f"{name}.dxil"
            result = subprocess.run([compiler, sdk, root / "cache", kind, source, output],
                                    capture_output=True, text=True)
            if error:
                assert result.returncode and error in result.stderr and not output.exists(), (name, result.stderr)
                return ""
            assert result.returncode == 0, (name, result.stderr)
            return subprocess.check_output([dxc, "-dumpbin", output], text=True)

        if sys.argv[3:] == ["--order"]:
            check_order(run)
        else:
            check_packed(run)
            check_vcc(run, raw)


if __name__ == "__main__":
    main()
