"""A wave64 pixel SAVEEXEC whose mask is an expression of lane compares.

The guest programs are source-built gfx1013 words in a synthetic pixel container (v0 = SV_Position.x,
v1 = SV_Position.y). A is x > 4 and B is y > 1, so the 8x2 draw has all four combinations of A and B:

    v_mov_b32 v2, 2.0
    <compares and mask operations>      ; s[6:7] = ~A, A | B, A & ~B, ...
    s_and_saveexec_b64 s[4:5], s[6:7]
    s_cbranch_execz join
    v_mov_b32 v2, 1.0
  [ s_andn2_b64 exec, s[4:5], exec      ; optional ELSE arm
    s_cbranch_execz join
    v_mov_b32 v2, 0.5 ]
  join:
    s_mov_b64 exec, s[4:5]
    exp mrt0 v2, v2, v2, v2

The mask operations are an "if not" (s_xor_b64 with inline -1, s_not_b64) and s_and_b64, s_or_b64 and
s_andn2_b64 of VCC and SGPR compare pairs, alone or chained. Each lane's arm comes from its own bit.

Every operand must reach back to a plain v_cmp_* in the same straight-line run as the SAVEEXEC, with no
other EXEC. An XOR with 1 or with a 32-bit literal does not invert all 64 lanes, an odd pair or VCC_HI is
not a lane mask, and an unproven pair, an overwritten pair, a branch into the run or an EXEC write in it
keeps the refusal. The numeric pairs stay unavailable after the join.

Modes: controls (compile and refusal checks only) and warp/hardware (the draws as well).
"""
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, signature
from native_graphics_wqm_check import VERTEX
from native_scalar_lds_check import sop1, vmove

REFUSAL = "graphics branch on a wave mask"
ONE, HALF, TWO, FOUR = 242, 240, 244, 246  # inline 1.0, 0.5, 2.0, 4.0
VCC, VCC_HI, MINUS_ONE, PLUS_ONE, LITERAL = 106, 107, 193, 129, 255
SAVED = 4


def scalar(op, dst, src0, src1):
    return 0x80000000 | op << 23 | dst << 16 | src1 << 8 | src0


def s_and(dst, a, b):
    return scalar(15, dst, a, b)


def s_or(dst, a, b):
    return scalar(17, dst, a, b)


def s_xor(dst, a, b):
    return scalar(19, dst, a, b)


def s_andn2(dst, a, b):
    return scalar(21, dst, a, b)


def s_not(dst, src):
    return sop1(8, dst, src)


def saveexec(dst, src):
    return sop1(36, dst, src)


def execz(distance):
    return 0xBF880000 | distance


# VOPC v_cmp_lt_f32 vcc, 4.0, v0 (A) and vcc, 1.0, v1 (B).
VCC_A, VCC_B = 0x7C0200F6, 0x7C0202F2


def sgpr_a(dst):
    return [0xD4010000 | dst, FOUR | 256 << 9]  # VOP3 v_cmp_lt_f32 s[dst:dst+1], 4.0, v0


def sgpr_b(dst):
    return [0xD4010000 | dst, ONE | 257 << 9]   # VOP3 v_cmp_lt_f32 s[dst:dst+1], 1.0, v1


def region(chain, source=6, *, else_arm=False, after=(), saved=SAVED):
    seq = [vmove(2, TWO), *chain, saveexec(saved, source), execz(1), vmove(2, ONE)]
    if else_arm:
        seq += [s_andn2(126, saved, 126), execz(1), vmove(2, HALF)]
    seq += [sop1(4, 126, saved), *after]
    return patched_pixel(len(seq), seq, input_address=3 << 8,
                         input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                                          (b"OSG1", signature(b"SV_Target", 64))),
                         export=(0xF800180F, 0x02020202))


def a_of(x, y):
    return x > 4


def b_of(x, y):
    return y > 1


def lanes(predicate):
    return lambda x, y: predicate(a_of(x, y), b_of(x, y))


# (label, chain, mask(a, b), two arms[, saved EXEC pair])
POSITIVE = (
    ("xor-vcc-minus-one", [VCC_A, s_xor(6, VCC, MINUS_ONE)], lambda a, b: not a, False),
    ("xor-minus-one-vcc", [VCC_A, s_xor(6, MINUS_ONE, VCC)], lambda a, b: not a, False),
    ("xor-sgpr-minus-one", [*sgpr_a(8), s_xor(6, 8, MINUS_ONE)], lambda a, b: not a, False),
    ("xor-in-place", [*sgpr_a(6), s_xor(6, 6, MINUS_ONE)], lambda a, b: not a, False),
    ("not-vcc", [VCC_A, s_not(6, VCC)], lambda a, b: not a, False),
    ("sgpr-compare", [*sgpr_a(6)], lambda a, b: a, False),
    ("or-sgprs", [*sgpr_a(8), *sgpr_b(10), s_or(6, 8, 10)], lambda a, b: a or b, False),
    ("or-vcc-sgpr", [VCC_A, *sgpr_b(10), s_or(6, VCC, 10)], lambda a, b: a or b, False),
    ("and-sgpr-vcc", [VCC_A, *sgpr_b(10), s_and(6, 10, VCC)], lambda a, b: a and b, False),
    ("and-vcc-sgpr", [VCC_A, *sgpr_b(10), s_and(6, VCC, 10)], lambda a, b: a and b, False),
    ("and-vcc-sgpr-in-place", [*sgpr_b(6), VCC_A, s_and(6, VCC, 6)], lambda a, b: a and b, False),
    ("andn2-sgprs", [*sgpr_a(8), *sgpr_b(10), s_andn2(6, 8, 10)], lambda a, b: a and not b, False),
    ("andn2-sgprs-reversed", [*sgpr_a(8), *sgpr_b(10), s_andn2(6, 10, 8)], lambda a, b: b and not a, False),
    ("andn2-vcc-sgpr", [VCC_A, *sgpr_b(10), s_andn2(6, VCC, 10)], lambda a, b: a and not b, False),
    ("andn2-sgpr-vcc", [VCC_A, *sgpr_b(10), s_andn2(6, 10, VCC)], lambda a, b: b and not a, False),
    ("not-then-or", [VCC_A, *sgpr_b(10), s_xor(6, VCC, MINUS_ONE), s_or(6, 6, 10)],
     lambda a, b: (not a) or b, False),
    ("not-then-and", [*sgpr_a(8), VCC_B, s_not(12, 8), s_and(6, VCC, 12)],
     lambda a, b: b and not a, False),
    ("or-then-not", [*sgpr_a(8), *sgpr_b(10), s_or(12, 8, 10), s_xor(6, 12, MINUS_ONE)],
     lambda a, b: not (a or b), False),
    # Independent vector work between the compare and the mask operation stays in the run.
    ("interleaved-valu", [VCC_A, vmove(3, ONE), s_xor(6, VCC, MINUS_ONE)], lambda a, b: not a, False),
    ("if-else-not", [VCC_A, s_xor(6, VCC, MINUS_ONE)], lambda a, b: not a, True),
    ("if-else-andn2", [VCC_A, *sgpr_b(10), s_andn2(6, 10, VCC)], lambda a, b: b and not a, True),
    ("if-else-not-or", [VCC_A, *sgpr_b(10), s_not(6, VCC), s_or(6, 6, 10)], lambda a, b: (not a) or b, True),
    # The SAVEEXEC writes the old EXEC over its own mask pair: s_and_saveexec_b64 s[6:7], s[6:7].
    ("save-over-mask", [VCC_A, s_xor(6, VCC, MINUS_ONE)], lambda a, b: not a, False, 6),
    ("if-else-save-over-mask", [VCC_A, *sgpr_b(10), s_or(6, VCC, 10)], lambda a, b: a or b, True, 6),
)


def colour(predicate, two_arms):
    return lambda x, y: (1.0 if predicate(a_of(x, y), b_of(x, y)) else 0.5 if two_arms else 2.0)


def reference(colour_of):
    return [(colour_of(x + 0.5, y + 0.5),) * 4 for y in range(2) for x in range(8)]


def main(cli, raster, sdk, backend="controls"):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        source, vs, ps = work / "source", work / "vs.cso", work / "ps.cso"

        def compile_guest(blob):
            ps.unlink(missing_ok=True)
            source.write_bytes(blob)
            return subprocess.run([cli, sdk, work / "cache", "gfx1013-container-ps", source, ps],
                                  capture_output=True, text=True)

        def accepted(label, blob):
            result = compile_guest(blob)
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            dump = subprocess.check_output([Path(sdk) / "dxc.exe", "-dumpbin", ps], text=True)
            # A per-lane branch and a merge, with no wave operation standing in for the guest mask.
            assert "br i1" in dump and "phi " in dump and "@dx.op.wave" not in dump, (label, dump)
            assert dump.count("fcmp ") >= 1, (label, dump)
            print(f"translated: {label}: ok")

        def refused(label, blob, reason=REFUSAL):
            result = compile_guest(blob)
            assert result.returncode and reason in result.stderr and not ps.exists(), \
                (label, result.stdout, result.stderr)
            print(f"refused: {label}: ok")

        for label, chain, mask, two_arms, *saved in POSITIVE:
            accepted(label, region(chain, else_arm=two_arms, saved=saved[0] if saved else SAVED))

        # Only the inline -1 sign-extends to all 64 lanes. 1 and a 32-bit literal leave lanes 1..63 or 32..63.
        refused("xor-one", region([VCC_A, s_xor(6, VCC, PLUS_ONE)]))
        refused("xor-literal", region([VCC_A, s_xor(6, VCC, LITERAL), 0xFFFFFFFF]))
        refused("xor-two-minus-ones", region([VCC_A, s_xor(6, MINUS_ONE, MINUS_ONE)]))
        # A 64-bit operand must be an even pair; VCC_HI is the high half of VCC.
        refused("odd-operand", region([VCC_A, *sgpr_b(4), s_or(6, 5, VCC)]))
        refused("vcc-hi", region([VCC_A, s_xor(6, VCC_HI, MINUS_ONE)]))
        refused("odd-source", region([*sgpr_a(6), s_xor(8, 6, MINUS_ONE)], source=7))
        # A pair with no reaching compare, or a compare this rule does not model.
        refused("unproven-or", region([VCC_A, sop1(4, 12, 128), s_or(6, 12, VCC)]))
        refused("unproven-and", region([VCC_A, s_and(6, VCC, 12)]))
        refused("class-compare", region([0x7D100300, s_xor(6, VCC, MINUS_ONE)]))  # v_cmp_class_f32 vcc, v0, v1
        refused("copied-mask", region([*sgpr_a(8), sop1(4, 6, 8)]))
        # A write to half of a pair between its definition and its use.
        refused("overwritten-intermediate", region([VCC_A, s_xor(6, VCC, MINUS_ONE), sop1(3, 7, 128)]))
        refused("overwritten-compare", region([*sgpr_a(8), sop1(3, 8, 128), s_xor(6, 8, MINUS_ONE)]))
        refused("overwritten-vcc", region([VCC_A, 0x7E060280, 0x50060702, s_xor(6, VCC, MINUS_ONE)]))  # v_add_co_ci_u32 v3 writes VCC
        # Control flow and EXEC inside the run.
        refused("branch-into-chain", region([0xBF068181, 0xBF840001, VCC_A, s_xor(6, VCC, MINUS_ONE)]))
        refused("branch-in-chain", region([VCC_A, 0xBF820000, s_xor(6, VCC, MINUS_ONE)]))
        refused("exec-write-in-chain", region([VCC_A, sop1(4, 126, 126), s_xor(6, VCC, MINUS_ONE)]))
        # The numeric pairs depend on the whole guest wave and stay unavailable after the join.
        refused("numeric-mask-after-join", region([VCC_A, s_xor(6, VCC, MINUS_ONE)], after=(vmove(2, 6),)),
                "graphics register undefined")
        refused("numeric-compare-after-join", region([*sgpr_a(8), s_xor(6, 8, MINUS_ONE)], after=(vmove(2, 8),)),
                "unbound numeric SGPR s8")
        if backend == "controls":
            return

        source.write_text(VERTEX["full"])
        subprocess.run([Path(sdk) / "dxc.exe", "-T", "vs_6_6", "-Fo", vs, source], check=True)

        def draw(blob, pixels):
            result = compile_guest(blob)
            assert not result.returncode, result.stderr
            expected = work / "expected.bin"
            expected.write_bytes(b"".join(struct.pack("<4f", *pixel) for pixel in pixels))
            result = subprocess.run([raster, backend, "--startup-pixel-words", vs, ps, "8", "2", expected],
                                    capture_output=True, text=True)
            if result.returncode == 77:
                sys.exit(77)
            return result

        for label, chain, mask, two_arms, *saved in POSITIVE:
            blob = region(chain, else_arm=two_arms, saved=saved[0] if saved else SAVED)
            result = draw(blob, reference(colour(mask, two_arms)))
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            # Negative references on the same stage: the complement, the operands of the mask swapped
            # (A & ~B against B & ~A), and every lane through one arm.
            wrong = {"complement": lambda a, b, m=mask: not m(a, b),
                     "operands-swapped": lambda a, b, m=mask: m(b, a),
                     "all-then": lambda a, b: True, "all-skipped": lambda a, b: False}
            checked = []
            for name, other in wrong.items():
                pixels = reference(colour(other, two_arms))
                if pixels == reference(colour(mask, two_arms)):
                    continue  # A symmetric mask, such as A | B, is its own operand swap.
                result = draw(blob, pixels)
                assert result.returncode not in (0, 77), (label, name, result.stdout, result.stderr)
                checked.append(name)
            print(f"draw: {label}: ok ({', '.join(checked)} references differ)")


if __name__ == "__main__":
    main(*sys.argv[1:])
