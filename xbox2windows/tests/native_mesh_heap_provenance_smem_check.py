"""Validate mesh heap selectors and scalar memory mappings in source-built DXIL."""

from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from native_direct_mesh_check import TRIANGLE_LAYOUT, _sop1, _sop2, assert_export_column, triangle


VALUE = r"%[\w.]+"
NO_SELECTOR = "mesh heap slot lacks masked root constant provenance"


def vop2(op, dst, src0, src1):
    return (op << 25) | (dst << 17) | (src1 << 9) | src0


def vop3(op, dst, src0, src1, src2=0):
    return [0xD4000000 | (op << 16) | dst, src0 | (src1 << 9) | (src2 << 18)]


def mov(dst, src):
    return 0x7E000200 | (dst << 17) | src


def smem(op, dst, base, offset, reg=125):
    return [0xF4000000 | (op << 18) | (dst << 6) | (base // 2), (reg << 25) | offset]


def check_selector(report, ir, mask, shift, base, *, image=False):
    expected = "requires_heap_r32_uint root=2 dword=2 mask=" + str(mask)
    ops = []
    if shift:
        expected += f" shift={shift}"
        ops.append(("lshr", shift))
    ops.append(("and", mask))
    if base:
        expected += f" base={base}"
        ops.append(("add", base))
    assert [line for line in report.splitlines() if line.startswith("requires_heap_")] == [expected], report
    row = re.search(
        rf"({VALUE}) = call %dx\.types\.CBufRet\.i32 @dx\.op\.cbufferLoadLegacy\.i32"
        rf"\(i32 59, %dx\.types\.Handle {VALUE}, i32 0\)", ir)
    assert row, ir
    word = re.search(rf"({VALUE}) = extractvalue %dx\.types\.CBufRet\.i32 {re.escape(row[1])}, 2\b", ir)
    heap = re.search(rf"({VALUE}) = call %dx\.types\.Handle @dx\.op\.createHandleFromHeap"
                     rf"\(i32 218, i32 ({VALUE}), i1 false, i1 true\)", ir)
    assert word and heap, ir
    slot = heap[2]
    for op, imm in reversed(ops):
        step = re.search(rf"{re.escape(slot)} = {op} i32 ({VALUE}), {imm}\b", ir)
        assert step, (op, imm, ir)
        slot = step[1]
    assert slot == word[1], ir
    kind, props = (1, 1033) if image else (10, 261)
    view = re.search(rf"({VALUE}) = call %dx\.types\.Handle @dx\.op\.annotateHandle"
                     rf"\(i32 216, %dx\.types\.Handle {re.escape(heap[1])}, "
                     rf"%dx\.types\.ResourceProperties \{{ i32 {kind}, i32 {props} \}}\)", ir)
    opcode = "textureLoad.f32(i32 66" if image else "bufferLoad.i32(i32 68"
    assert view and f"{opcode}, %dx.types.Handle {view[1]}," in ir, ir


def check_heap(run):
    read_lane = 0x7E2A0506  # s21 = readfirstlane(v6)
    scale = _sop2(0x1E, 21, 21, 133)  # s21 <<= 5
    bfe = [_sop2(0x27, 21, 21, 255), 0x50006]
    vbfe = vop3(0x148, 6, 21, 134, 133)
    and_root = _sop2(0x0E, 21, 21, 159)
    add_signed = _sop2(2, 21, 21, 131)
    cmp = 0xBF068014  # s_cmp_eq_u32 s20, 0
    # The arms define different SSA values with the same selector.
    phi = [cmp, 0xBF850002, and_root, 0xBF820001, _sop2(0x0E, 21, 159, 21)]
    vector_select = [mov(7, 21), vop2(0x1B, 6, 159, 7), vop2(0x1B, 7, 159, 7),
                     0xBEEA04C1, vop2(1, 6, 262, 7)]  # vcc = -1; cndmask v6, v6, v7
    setup = [0xBE9E0317, 0xBE9F0380]  # heap base s23, high word zero
    formatted = [0xE0000000, 0x80080A00]  # typed read from s[32:35], element 0
    exported = triangle()
    exported[7] = 0x7E020D0A  # convert the fetched uint to the x position

    def program(seq, immediate=0, op=2):
        return setup + seq + smem(op, 32, 30, immediate, 21) + [0xBF8CC07F] + formatted + exported

    for name, seq, mask, shift, base, immediate, op in (
        ("scalar-packed-shift", bfe + [scale], 31, 6, 0, 0, 2),
        ("vector-bfe-and-copy", vop3(0x148, 7, 21, 134, 133) + [mov(6, 263), mov(7, 128), read_lane, scale],
         31, 6, 0, 0, 2),
        ("vector-base-and-scale", vbfe + [vop2(0x25, 6, 131, 6), vop2(0x1A, 6, 133, 6), read_lane],
         31, 6, 3, 0, 2),
        ("vector-disjoint-or", vbfe + [vop2(0x1C, 6, 160, 6), read_lane, scale], 31, 6, 32, 0, 2),
        ("vector-mask-then-shifts",
         [mov(6, 21), *vop3(0x11B, 6, 262, 255), 0x1540, vop2(0x16, 6, 130, 6),
          vop2(0x16, 6, 132, 6), read_lane, scale], 0x55, 6, 0, 0, 2),
        ("scalar-mask-and-extra-offset",
         [_sop1(3, 22, 255), 0x1540, _sop2(0x0E, 21, 22, 21), _sop2(0x20, 21, 21, 134),
          add_signed, scale], 0x55, 6, 5, 64, 3),
        ("scalar-copy-and-select", [and_root, _sop1(3, 22, 21), cmp, _sop2(0x0A, 21, 21, 22), scale],
         31, 0, 0, 0, 2),
        ("scalar-base-and-immediate", [and_root, _sop2(0, 21, 130, 21), scale], 31, 0, 3, 32, 2),
        ("vector-select", vector_select + [read_lane, scale], 31, 0, 0, 0, 2),
        ("branch-merge", phi + [scale], 31, 0, 0, 0, 2),
    ):
        check_selector(*run(name, program(seq, immediate, op)), mask, shift, base)

    # The full Texture1D consumer must use the same shifted selector and slot
    # displacement that the manifest reports for the eight-dword fetch.
    texture = [mov(11, 128), 0xF0001700, 0x00080A0B]  # image_load v[10:12], v11, s[32:39]
    texture_export = triangle()
    texture_export[7] = mov(1, 266)
    check_selector(*run("image-root-selector", setup + bfe + [add_signed, scale] +
                        smem(3, 32, 30, 64, 21) + [0xBF8CC07F] + texture + texture_export),
                   31, 6, 5, image=True)

    for name, seq in (
        ("unmasked", [scale]),
        ("wide-field", vop3(0x148, 6, 21, 128, 156) + [read_lane, scale]),
        ("variable-field", vop3(0x148, 6, 21, 20, 133) + [read_lane, scale]),
        ("variable-width", vop3(0x148, 6, 21, 134, 20) + [read_lane, scale]),
        ("variable-mask", vop3(0x11B, 6, 21, 20) + [read_lane, scale]),
        ("variable-shift", [and_root, _sop2(0x20, 21, 21, 20), scale]),
        ("overwritten", vbfe + [mov(6, 128), read_lane, scale]),
        ("non-slot-multiply", [and_root, _sop2(0x26, 21, 21, 144)]),
        ("non-constant-base", [and_root, _sop2(0, 21, 21, 20), scale]),
        ("different-select", [and_root, cmp, _sop2(0x0A, 21, 21, 128), scale]),
        ("different-vector-select", vector_select[:-1] + [vop2(1, 6, 128, 7), read_lane, scale]),
        ("different-merge", phi[:-1] + [_sop2(0x0E, 21, 143, 21), scale]),
        ("wrapping-base", [and_root, _sop2(0, 21, 21, 193), scale]),
    ):
        run(name, program(seq), NO_SELECTOR)
    run("unaligned-heap-immediate", program(bfe + [scale], 4), "unsupported mesh heap descriptor address")
    run("unproven-x8", program([scale], op=3), "formatted mesh load lacks an R32_UINT resource heap contract")


def check_smem(run):
    wait = [0xBF8CC07F]
    copy_root = [_sop1(3, 26, 17), _sop1(3, 27, 18)]
    for name, setup, load, width, offset in (
        ("root-x4-immediate", copy_root, smem(2, 32, 26, 12), 4, 12),
        ("root-x4-sgpr", copy_root + [_sop1(3, 32, 148)], smem(2, 32, 26, 8, 32), 4, 28),
        ("root-x8", copy_root, smem(3, 32, 26, 65504), 8, 65504),
        ("root-x16", copy_root, smem(4, 32, 26, 128), 16, 128),
        ("root-x2", copy_root, smem(1, 32, 26, 16), 2, 16),
        ("root-x1", copy_root, smem(0, 32, 26, 16), 1, 16),
    ):
        # This mesh profile fixes Z/W. OR the even and odd words into X/Y.
        accumulators = [_sop2(0x10, 32+(j%2), 32+(j%2), 32+j) for j in range(2, width)]
        exported = triangle()
        exported[7] = 0x7E020C20  # v_cvt_f32_u32 v1, s32
        if width > 1:
            exported[8] = 0x7E040C21  # v_cvt_f32_u32 v2, s33
        report, ir = run(name, setup + load + wait + accumulators + exported)
        assert "requires_heap_" not in report, report
        words = []
        for j in range(0, width, 4):
            mask = (1 << min(4, width-j))-1
            load_ir = re.search(rf"({VALUE}) = call %dx\.types\.ResRet\.i32 @dx\.op\.rawBufferLoad\.i32"
                                rf"\(i32 139, %dx\.types\.Handle {VALUE}, i32 {offset+4*j}, "
                                rf"i32 undef, i8 {mask}, i32 4\)", ir)
            assert load_ir, ir
            for k in range(min(4, width-j)):
                word = re.search(rf"({VALUE}) = extractvalue %dx\.types\.ResRet\.i32 {re.escape(load_ir[1])}, {k}\b", ir)
                assert word, ir
                words.append(word[1])
        for column in range(min(2, width)):
            value = words[column]
            for word in words[column+2::2]:
                combined = re.search(rf"({VALUE}) = or i32 {re.escape(value)}, {re.escape(word)}\b", ir)
                assert combined, ir
                value = combined[1]
            assert_export_column(ir, value, column)

    table = [_sop1(3, 24, 16), _sop1(3, 25, 128)]
    consume = smem(8, 32, 36, 12) + wait + triangle()[:7] + [0x7E020C20] + triangle()[8:]
    _, immediate = run("table-immediate", table + smem(2, 36, 24, 64) + wait + consume)
    _, indexed = run("table-fixed-sgpr", table + [_sop1(3, 36, 160)] + smem(2, 36, 24, 32, 36) + wait + consume)
    assert indexed == immediate and "rawBufferLoad.i32" in indexed, indexed

    for name, setup, load, reason in (
        ("unbound-base", [], smem(2, 32, 26, 0), "needs a verified guest root mapping"),
        ("wrong-root-high", copy_root + [_sop1(3, 27, 128)], smem(2, 32, 26, 0), "mismatched root address high half"),
        ("unaligned-root", copy_root, smem(2, 32, 26, 2), "unsupported root descriptor load range"),
        ("unaligned-root-sgpr", copy_root + [_sop1(3, 22, 129)], smem(2, 32, 26, 4, 22),
         "unsupported mesh scalar memory offset"),
        ("root-out-of-range", copy_root, smem(2, 32, 26, 65524), "unsupported root descriptor load range"),
        ("root-variable-offset", copy_root, smem(2, 32, 26, 0, 21), "unbounded root scalar memory offset"),
        ("root-negative-immediate", copy_root, smem(2, 32, 26, 0x1FFFFC), "unsupported scalar memory addressing"),
        ("root-reserved-offset-bit", copy_root, smem(2, 32, 26, 1 << 21), "unsupported scalar memory addressing"),
        ("table-unaligned", table + [_sop1(3, 22, 132)], smem(2, 36, 24, 0, 22),
         "invalid fixed mesh descriptor table offset"),
        ("table-out-of-range", table + [_sop1(3, 22, 192)], smem(2, 36, 24, 32, 22),
         "fixed mesh descriptor offset outside declared table range"),
        ("table-variable-offset", table, smem(2, 36, 24, 0, 21), "indexed mesh descriptor table lacks a binding contract"),
    ):
        run(name, setup + load + triangle(), reason)

    # The GPU's root-buffer contents are outside the CPU root-constant guard.
    heap = [_sop1(3, 30, 23), _sop1(3, 31, 128), _sop2(0x0E, 21, 32, 159), _sop2(0x1E, 21, 21, 133)]
    run("root-buffer-is-not-root-constant",
        copy_root + smem(2, 32, 26, 0) + wait + heap + smem(2, 32, 30, 0, 21) + triangle(), NO_SELECTOR)


def main():
    compiler, sdk = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        fixture = directory / "mesh.m57"
        fixture.with_suffix(".mslayout").write_text(
            TRIANGLE_LAYOUT + "\nguest_root\nvalidate_uint_heap_reads\n", encoding="ascii")
        rs = directory / "root.hlsl"
        rs.write_text('#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED),'
                      'DescriptorTable(SRV(t0,numDescriptors=3)),SRV(t3),RootConstants(num32BitConstants=4,b0)"\n',
                      encoding="ascii")
        subprocess.run([sdk/"dxc.exe", "-T", "rootsig_1_1", "-E", "RS", "-Fo", fixture.with_suffix(".root"), rs],
                       check=True)

        def run(name, words, refused=None):
            fixture.write_bytes(struct.pack(f"<{len(words)}I", *words))
            out = directory / f"{name}.dxil"
            result = subprocess.run([compiler, sdk, directory/"cache", "gfx1013-raw-ms", fixture, out],
                                    capture_output=True, text=True)
            if refused:
                assert result.returncode and refused in result.stderr and not out.exists(), (name, result.stderr)
                return None
            assert result.returncode == 0, (name, result.stdout, result.stderr)
            return result.stdout, subprocess.check_output([sdk/"dxc.exe", "-dumpbin", out], text=True)

        check_heap(run)
        check_smem(run)
    print("Mesh heap selectors, fixed scalar memory mappings and refusal controls passed")


if __name__ == "__main__":
    main()
