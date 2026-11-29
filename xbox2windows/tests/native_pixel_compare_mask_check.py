"""Lower a pixel compare mask composed with VCC in a whole-quad tail.

The program is hand-built from gfx1013 source words. A diagonal draw covers
x + y < 5.5, so the quad at x = 4..5 has one covered lane, (4, 0), and three
helper lanes. The named mask is y > 1, taken under whole-quad execution, and
VCC is x > 2 after exact coverage is restored. AND, OR and both ANDN2 orders
write different covered pixels. The vertical quad read of the mask is 1 at
(4, 0) only because the helper at (4, 1) contributed a bit.
"""
import re
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, signature
from native_scalar_lds_check import sop1, vmove


HALF = "compare mask half overwritten"
SCC = "SCC read without an established wave-wide nonzero result"
UNPROVEN = "unproven graphics CNDMASK source"
NOT_PAIR = "compare mask is not a 64-bit lane mask"
CLEAR = -1.0


def cmp_gt(dst, src0, src1):
    return [0xD4000000 | (4 << 16) | dst, src0 | (src1 << 9)]


def cndmask(dst, false, true, mask):
    return [0xD5010000 | dst, false | (true << 9) | (mask << 18)]


def scalar(op, dst, src0, src1):
    return 0x80000000 | (op << 23) | (dst << 16) | (src1 << 8) | src0


def container(code, wave32=False):
    return patched_pixel(len(code), code, input_address=3 << 8,
                         input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                                          (b"OSG1", signature(b"SV_Target", 64))),
                         export=(0xF800180F, 0x03020100), wave32=wave32)


def tail(op, src0, src1, *, after=()):
    # s[4:5] is y > 1 under WQM. v5 is that bit read from the other row.
    # VCC is x > 2 after the saved coverage returns. s[8:9] is the copy.
    # v2 and v3 are not pixel-entry registers. Define them before exact
    # coverage returns so the later select has an incoming value.
    code = [sop1(4, 20, 126), sop1(10, 126, 126), *cmp_gt(4, 257, 242),
            *cndmask(4, 128, 242, 4), vmove(5, 250), 0xFF044E04,
            vmove(2, 128), vmove(3, 128),
            sop1(4, 126, 20), *cmp_gt(106, 256, 244),
            scalar(op, 6, src0, src1), sop1(4, 8, 6), *after,
            *cndmask(0, 128, 242, 8), vmove(1, 261), *cndmask(2, 128, 242, 106), vmove(3, 242)]
    return container(code)


def scc_program(*, varying):
    # Both compares run before coverage returns, so a constant result stays
    # uniform. A position compare does not: its bit differs across the wave.
    # The OR is after the restore. Only the uniform OR may be read back through SCC.
    code = [sop1(4, 20, 126), sop1(10, 126, 126)]
    code += cmp_gt(4, 257, 242) if varying else cmp_gt(4, 242, 128)
    code += cmp_gt(106, 256, 244) if varying else cmp_gt(106, 128, 242)
    code += [vmove(0, 128), vmove(1, 128), vmove(2, 128), vmove(3, 242),
             sop1(4, 126, 20), scalar(17, 6, 4, 106), scalar(10, 0, 242, 128), vmove(0, 0)]
    return container(code)


def half_overwrite():
    return tail(15, 4, 106, after=[sop1(3, 9, 128)])


def with_exports(code, wave32=False):
    return container(code + [vmove(1, 128), vmove(2, 128), vmove(3, 242)], wave32)


def whole_quad_compare():
    # Saved exact coverage, then whole-quad mode, then y > 1 in s[4:5].
    return [sop1(4, 20, 126), sop1(10, 126, 126), *cmp_gt(4, 257, 242)]


def literal_pair_zero():
    # s_mov_b64 of literal 0 skips the tagged-source copy and must not keep the old bit.
    code = whole_quad_compare() + [sop1(4, 4, 128), *cndmask(0, 128, 242, 4)]
    return with_exports(code)


def literal_copy_zero():
    # Same hole on the fixture tail: the copy into s[8:9] is then replaced by 0.
    return tail(15, 4, 106, after=[sop1(4, 8, 128)])


def numeric_pair_mov():
    # s[10:11] is an untagged numeric pair, not a compare.
    code = whole_quad_compare() + [sop1(3, 10, 128), sop1(3, 11, 128), sop1(4, 4, 10),
                                   *cndmask(0, 128, 242, 4)]
    return with_exports(code)


def movk_high():
    # s_movk_i32 s5, 0 overwrites the high half. SOPK is not s_mov_b32.
    code = whole_quad_compare() + [0xB0000000 | (5 << 16), *cndmask(0, 128, 242, 4)]
    return with_exports(code)


def add_high():
    # s_add_u32 s5, 0, 1 writes the high half from constants. It is not a mask combine.
    code = whole_quad_compare() + [scalar(0, 5, 128, 129), *cndmask(0, 128, 242, 4)]
    return with_exports(code)


def smem_low():
    # s_mov_b32 s1, 0 keeps the table high half constant, then s_load_dword s4, s0, 0.
    code = whole_quad_compare() + [sop1(3, 1, 128), 0xF4000100, 0xFA000000, *cndmask(0, 128, 242, 4),
                                   vmove(1, 128), vmove(2, 128), vmove(3, 242)]
    return patched_pixel(len(code), code, table=True, input_address=3 << 8,
                         input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                                          (b"OSG1", signature(b"SV_Target", 64))),
                         export=(0xF800180F, 0x03020100))


def mismatched_copy():
    # s5 is no longer the high half of s4, so the copy must not keep s[8:9]'s old bit.
    movk = 0xB0000000 | (5 << 16)
    code = whole_quad_compare() + [*cmp_gt(8, 256, 244), movk, sop1(4, 8, 4),
                                   *cndmask(0, 128, 242, 8)]
    return with_exports(code)


def broken_copy():
    # A 32-bit clobber stays broken across s_mov_b64 onto the select source.
    return tail(15, 4, 106, after=[sop1(3, 5, 128), sop1(4, 8, 4)])


def broken_combine():
    # The combine itself must see the broken source, not the bit recorded before the clobber.
    code = whole_quad_compare() + [*cmp_gt(106, 256, 244), sop1(3, 5, 128),
                                   scalar(15, 6, 4, 106), *cndmask(0, 128, 242, 6)]
    return with_exports(code)


def missing_vcc_operand():
    # Both operands are tracked, but VCC has no bit yet.
    code = whole_quad_compare() + [scalar(15, 6, 4, 106), *cndmask(0, 128, 242, 6)]
    return with_exports(code)


SCC_TRUE = 0xBF000000 | (6 << 16) | (129 << 8) | 129  # s_cmp_eq_u32 1, 1


def branch(op, offset):
    return 0xBF800000 | (op << 16) | offset


def join_after_clear():
    # SCC is 1, so the guest always runs the then arm and v0 is 0 on every lane.
    # The else arm copies the compare. The join must not select on it.
    code = whole_quad_compare() + [SCC_TRUE, branch(4, 2),         # s_cbranch_scc0 else
                                   sop1(4, 4, 128), branch(2, 1),  # then: s_mov_b64 s[4:5], 0
                                   sop1(4, 4, 4),                  # else: s_mov_b64 s[4:5], s[4:5]
                                   *cndmask(0, 128, 242, 4)]       # join
    return with_exports(code)


def join_after_redefine():
    # The then arm redefines s[4:5]. A join select on that bit would read a
    # value that does not dominate it.
    code = whole_quad_compare() + [SCC_TRUE, branch(4, 2), *cmp_gt(4, 256, 244),
                                   *cndmask(0, 128, 242, 4)]
    return with_exports(code)


def wave32_high_write():
    # Wave32: s_mov_b32 s20, exec_lo; s_wqm_b32 exec_lo, exec_lo; the compare
    # writes s4 only. s_mov_b32 s5, 0 leaves that mask, so the select lowers.
    code = [sop1(3, 20, 126), sop1(9, 126, 126), *cmp_gt(4, 257, 242), sop1(3, 5, 128),
            *cndmask(0, 128, 242, 4)]
    return with_exports(code, wave32=True)


def cselect_replaces_pair():
    # s_cmp_eq_u32 1, 1 then s_cselect_b64 s[4:5], -1, 0 replaces the compare with a full mask.
    cmp = 0xBF000000 | (6 << 16) | (129 << 8) | 129
    code = whole_quad_compare() + [cmp, scalar(11, 4, 193, 128), *cndmask(0, 128, 242, 4)]
    return with_exports(code)


CASES = {
    "and": (15, 4, 106),
    "and-swap": (15, 106, 4),
    "or": (17, 4, 106),
    "or-swap": (17, 106, 4),
    "andn2-mask-vcc": (21, 4, 106),
    "andn2-vcc-mask": (21, 106, 4),
}


def covered(x, y):
    return (x + 0.5) + (y + 0.5) < 5.5


def mask_bit(x, y):
    return (y + 0.5) > 1.0


def vcc_bit(x, y):
    return (x + 0.5) > 2.0


def combine(name, mask, vcc):
    if name.startswith("andn2"):
        left, right = (vcc, mask) if name.endswith("vcc-mask") else (mask, vcc)
        return left and not right
    if name.startswith("and"):
        return mask and vcc
    return mask or vcc


def image(name):
    pixels = []
    for y in range(2):
        for x in range(8):
            if not covered(x, y):
                pixels.append((CLEAR, CLEAR, CLEAR, CLEAR))
                continue
            bit = combine(name, mask_bit(x, y), vcc_bit(x, y))
            helper = mask_bit(x, y ^ 1)
            pixels.append((float(bit), float(helper), float(vcc_bit(x, y)), 1.0))
    return pixels


def scc_image():
    return [(1.0, 0.0, 0.0, 1.0) if covered(x, y) else (CLEAR,) * 4
            for y in range(2) for x in range(8)]


def assert_references_differ():
    pictures = {name: tuple(image(name)) for name in CASES}
    names = list(pictures)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            if left.split("-")[0] == right.split("-")[0] and not left.startswith("andn2"):
                assert pictures[left] == pictures[right], (left, right)
            else:
                assert pictures[left] != pictures[right], (left, right)
    own = mask_bit(4, 0)
    assert own is False and image("and")[4][1] == 1.0
    assert image("and")[4][0] == 0.0 and image("or")[4][0] == 1.0
    assert image("andn2-mask-vcc")[4] != image("andn2-vcc-mask")[4]
    assert all(pixel == (CLEAR,) * 4 for pixel in image("or")[5:8])


def run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 77:
        sys.exit(77)
    return result


def draw(compile_guest, raster, backend, vs, blob, pixels, work):
    compiled = compile_guest(blob)
    assert compiled.returncode == 0, compiled.stderr
    expected = work / "expected.bin"
    expected.write_bytes(b"".join(struct.pack("<4f", *pixel) for pixel in pixels))
    result = run([raster, backend, "--startup-pixel-words", vs, work / "ps.cso", "8", "2", expected])
    return result


def compile_main(cli, sdk):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        def compile_guest(blob):
            source = work / "guest"
            source.write_bytes(blob)
            return subprocess.run([cli, sdk, work / "cache", "gfx1013-container-ps", source, work / "ps.cso"],
                                  capture_output=True, text=True)
        kept = work / "and.cso"
        for name, (op, src0, src1) in CASES.items():
            result = compile_guest(tail(op, src0, src1))
            assert result.returncode == 0, (name, result.stderr)
            if name == "and":
                kept.write_bytes((work / "ps.cso").read_bytes())
            print(f"validated {name}")
        uniform = compile_guest(scc_program(varying=False))
        assert uniform.returncode == 0, uniform.stderr
        print("validated uniform SCC select")
        done = set(CASES) | {"compare-scc-uniform"}
        for label, blob, reason in container_cases():
            if label in done:
                continue
            result = compile_guest(blob)
            if reason:
                assert result.returncode and reason in result.stderr, (label, result.stderr)
                print(f"refused {label}")
            else:
                assert result.returncode == 0, (label, result.stderr)
                print(f"validated {label}")
        dump = subprocess.run([Path(sdk) / "dxc.exe", "-dumpbin", kept],
                              capture_output=True, text=True)
        assert dump.returncode == 0 and "@dx.op.isHelperLane.i1" in dump.stdout, dump.stdout
        print("direct container: DXIL validated, helper-lane coverage is in the module")


def ir_main(dump):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        def lower(blob):
            path = work / "guest"
            path.write_bytes(blob)
            return subprocess.run([dump, path], capture_output=True, text=True)
        and_ir = lower(tail(15, 4, 106))
        assert and_ir.returncode == 0, and_ir.stderr
        text = and_ir.stdout
        assert "dx.op.quadOp.i32" in text and "i8 1" in text, text
        assert "dx.op.isHelperLane" in text and " and i32 " in text, text
        or_ir = lower(tail(17, 4, 106))
        assert or_ir.returncode == 0 and " or i32 " in or_ir.stdout, or_ir.stderr
        nand = lower(tail(21, 106, 4))
        assert nand.returncode == 0 and " xor i32 " in nand.stdout, nand.stderr
        for label, blob, reason in container_cases():
            if not reason:
                continue
            refused = lower(blob)
            assert refused.returncode and reason in refused.stderr, (label, refused.stderr)
            print(f"ir refused {label}")
        uniform = lower(scc_program(varying=False))
        assert uniform.returncode == 0, uniform.stderr
        replaced = lower(cselect_replaces_pair())
        assert replaced.returncode == 0, replaced.stderr
        # The select condition is the new full mask. A stale compare bit still
        # compiles, so the icmp has to read this select and not the earlier compare.
        assert re.search(
            r"%(\w+) = select i1 %\w+, i32 4294967295, i32 0\n\s*%\w+ = icmp ne i32 %\1, 0",
            replaced.stdout), replaced.stdout
        print("ir: and, or, andn2, quad read, exact coverage and scalar mask replace")


def draw_main(cli, raster, sdk, backend):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        vs = work / "vs.cso"
        source = work / "vs.hlsl"
        source.write_text(
            "float4 main(uint i:SV_VertexID):SV_Position {"
            "return float4(i==0?-0.25:(i==1?0.5:-5),i==0?-1.5:(i==1?1.5:0),0,1);}")
        subprocess.run([Path(sdk) / "dxc.exe", "-T", "vs_6_6", "-Fo", vs, source], check=True)
        def compile_guest(blob):
            guest = work / "guest"
            guest.write_bytes(blob)
            return subprocess.run([cli, sdk, work / "cache", "gfx1013-container-ps", guest, work / "ps.cso"],
                                  capture_output=True, text=True)
        for name in ("and", "or", "andn2-mask-vcc", "andn2-vcc-mask"):
            op, src0, src1 = CASES[name]
            result = draw(compile_guest, raster, backend, vs, tail(op, src0, src1), image(name), work)
            assert result.returncode == 0, (name, result.stdout, result.stderr)
            print(f"{backend} {name}: 16 pixels matched")
        swapped = draw(compile_guest, raster, backend, vs, tail(*CASES["andn2-vcc-mask"]),
                       image("andn2-mask-vcc"), work)
        assert swapped.returncode == 1 and "pixels differ" in swapped.stderr, swapped.stderr
        print(f"{backend} andn2 operand order: pixels differ")
        uniform = draw(compile_guest, raster, backend, vs, scc_program(varying=False), scc_image(), work)
        assert uniform.returncode == 0, (uniform.stdout, uniform.stderr)
        print(f"{backend} uniform SCC select: 16 pixels matched")


def container_cases():
    """Blobs for the direct-container regression. Empty reason means the compile must succeed."""
    cases = [(name, tail(op, src0, src1), "") for name, (op, src0, src1) in CASES.items()]
    cases.append(("compare-scc-uniform", scc_program(varying=False), ""))
    cases.append(("compare-half-overwrite", half_overwrite(), HALF))
    cases.append(("compare-scc-varying", scc_program(varying=True), SCC))
    cases.append(("compare-literal-zero", literal_pair_zero(), UNPROVEN))
    cases.append(("compare-literal-copy-zero", literal_copy_zero(), UNPROVEN))
    cases.append(("compare-numeric-mov", numeric_pair_mov(), UNPROVEN))
    cases.append(("compare-movk-high", movk_high(), UNPROVEN))
    cases.append(("compare-add-high", add_high(), UNPROVEN))
    cases.append(("compare-smem-low", smem_low(), UNPROVEN))
    cases.append(("compare-mismatched-copy", mismatched_copy(), UNPROVEN))
    cases.append(("compare-broken-copy", broken_copy(), HALF))
    cases.append(("compare-broken-combine", broken_combine(), HALF))
    cases.append(("compare-missing-vcc", missing_vcc_operand(), NOT_PAIR))
    cases.append(("compare-cselect-mask", cselect_replaces_pair(), ""))
    cases.append(("compare-wave32-high-write", wave32_high_write(), ""))
    cases.append(("compare-join-after-clear", join_after_clear(), UNPROVEN))
    cases.append(("compare-join-after-redefine", join_after_redefine(), UNPROVEN))
    return cases


if __name__ == "__main__":
    assert_references_differ()
    if len(sys.argv) == 1:
        print("compare-mask references differ for and, or and both andn2 orders")
    elif sys.argv[1] == "ir":
        ir_main(sys.argv[2])
    elif sys.argv[1] == "container":
        compile_main(sys.argv[2], sys.argv[3])
    else:
        draw_main(*sys.argv[1:])
