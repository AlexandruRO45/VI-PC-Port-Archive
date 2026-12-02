"""Wave64 pixel alpha-test kills and coverage re-application (Part of #3814).

The guest programs are source-built gfx1013 words in a synthetic pixel container (v0 = SV_Position.x, v2 is the
exported colour). Three shapes, alone and combined:

  kill      v_cmpx_<op>_f32 limit, v0            ; EXEC write with no saved EXEC to restore: an alpha test.
                                                  ; Failing lanes never come back, so they are discarded.
            [s_cbranch_execz EXP_NULL or a later instruction]  ; taken only when the guest wave is empty
  coverage  s_mov_b64 s[4:5], exec               ; entry coverage
            s_wqm_b64 exec, exec
            ...
            s_and_b64 exec, exec, s[4:5]         ; or exec = s[4:5] & exec: leave whole-quad mode
  arm       s_mov_b64 s[6:7], exec
            v_cmpx_lt_f32 3.0, v0
            s_cbranch_execz L
            <arm>
         L: s_mov_b64 exec, s[6:7]               ; then the coverage AND, or the arm restores s[4:5] itself

The draw covers an 8x2 target. A killed pixel keeps the clear value; every other pixel shows the colour its own
lane computed. Each draw is repeated with references that must differ: no pixel killed, the opposite pixels killed,
and, with an arm, the arm's values swapped.

Refused: an export before the kill, a quad, DPP or EXEC read after it, s_wqm_b64 after it, an EXEC restore that
would bring killed lanes back, a branch into the kill or around it, a class or clamped compare, and coverage
re-application from a pair that is not the saved entry coverage or whose saved half was overwritten.

Modes: controls (DXIL shape and refusals) and warp/hardware (the draws as well).
"""
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, signature
from native_graphics_wqm_check import VERTEX
from native_scalar_lds_check import sop1, vmove

CLEAR = (-1.0,) * 4
ONE, HALF, TWO = 242, 240, 244                     # inline 1.0, 0.5, 2.0
NULL_DONE_VM = (0xF8001890, 0x80808080, 0xBF810000)
LT, EQ, LE, GT, GE = 0x11, 0x12, 0x13, 0x14, 0x16  # v_cmpx_*_f32
WQM = sop1(10, 126, 126)                           # s_wqm_b64 exec, exec
ENTRY = (sop1(4, 4, 126), WQM)                     # s_mov_b64 s[4:5], exec; s_wqm_b64 exec, exec
UNIFORM_TRUE = 0xBF068080                          # s_cmp_eq_u32 0, 0


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def sop2(op, dst, src0, src1):
    return 0x80000000 | op << 23 | dst << 16 | src1 << 8 | src0


def cmpx(op, limit):
    return [0x7C000000 | op << 17 | 255, bits(limit)]   # v_cmpx_<op>_f32 limit, v0


def and_exec(pair, exec_first=True):
    return sop2(15, 126, 126, pair) if exec_first else sop2(15, 126, pair, 126)


def arm(body, save=6, restore=6):
    """One-armed CMPX skip on 3.0 < x. save=None leaves the save to the entry coverage."""
    pre = [sop1(4, save, 126)] if save is not None else []
    return [*pre, *cmpx(LT, 3.0), ("execz", "join"), *body, ("label", "join"), sop1(4, 126, restore)]


def program(seq):
    """"null" is an EXECZ to EXP_NULL, ("execz"|"scc1", name) a branch to ("label", name)."""
    labels, words, branches = {}, [], []
    for item in seq:
        if isinstance(item, tuple) and item[0] == "label":
            labels[item[1]] = len(words)
        elif item == "null" or isinstance(item, tuple):
            branches.append((len(words), item))
            words.append(0)
        else:
            words.append(item)
    for at, item in branches:
        # The colour export (two words) and s_endpgm follow the program; EXP_NULL comes after them.
        target = len(words) + 3 if item == "null" else labels[item[1]]
        opcode = 0xBF850000 if item != "null" and item[0] == "scc1" else 0xBF880000
        words[at] = opcode | (target - (at + 1))
    return patched_pixel(len(words), words, input_address=1 << 8,
                         input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                                          (b"OSG1", signature(b"SV_Target", 64))),
                         export=(0xF800180F, 0x02020202), tail=NULL_DONE_VM if "null" in seq else ())


def armed(x, value=1.0, otherwise=2.0):
    return value if 3.0 < x else otherwise


# (label, guest words, colour(x), kept(x) or None, colour with the arm's values swapped or None)
CASES = (
    ("kill-lt", program([*cmpx(LT, 3.0), vmove(2, ONE)]), lambda x: 1.0, lambda x: 3.0 < x, None),
    ("kill-gt-execz-null", program([*cmpx(GT, 6.0), "null", vmove(2, ONE)]), lambda x: 1.0, lambda x: x < 6.0, None),
    # VOP3 v_cmpx_gt_f32 -4.0, -v0 keeps 4 < x.
    ("kill-e64-neg", program([0xD414007E, 247 | 256 << 9 | 2 << 29, vmove(2, ONE)]),
     lambda x: 1.0, lambda x: 4.0 < x, None),
    # A #3815 if/else first, then the kill and its skip: the shader has three branches.
    ("if-else-then-kill-ge", program([vmove(2, TWO), sop1(4, 4, 126), *cmpx(LT, 3.0), ("execz", "else"), vmove(2, ONE),
                                      ("label", "else"), sop2(21, 126, 4, 126), ("execz", "join"), vmove(2, HALF),
                                      ("label", "join"), sop1(4, 126, 4), *cmpx(GE, 6.0), "null"]),
     lambda x: armed(x, 1.0, 0.5), lambda x: x <= 6.0, lambda x: armed(x, 0.5, 1.0)),
    ("coverage-exec-first", program([*ENTRY, vmove(2, ONE), and_exec(4)]), lambda x: 1.0, None, None),
    ("coverage-pair-first", program([*ENTRY, vmove(2, ONE), and_exec(4, False)]), lambda x: 1.0, None, None),
    # Exact coverage, then the kill; a compare and select after it still follow the lane's own bit.
    ("coverage-then-kill", program([*ENTRY, vmove(2, ONE), and_exec(4), *cmpx(GT, 6.0), 0x7C0200FF, bits(5.0),
                                    vmove(3, HALF), 0x02000000 | 2 << 17 | 3 << 9 | 258]),
     lambda x: 0.5 if 5.0 < x else 1.0, lambda x: x < 6.0, None),
    ("coverage-pair-first-then-kill-eq", program([*ENTRY, vmove(2, ONE), and_exec(4, False), *cmpx(EQ, 2.5)]),
     lambda x: 1.0, lambda x: x == 2.5, None),
    # A uniform branch (taken: 0 == 0) before the coverage AND; the AND is where every path meets.
    ("uniform-branch-then-coverage-kill", program([*ENTRY, vmove(2, TWO), UNIFORM_TRUE, ("scc1", "end"),
                                                   vmove(2, HALF), ("label", "end"), and_exec(4), *cmpx(GT, 6.0)]),
     lambda x: 2.0, lambda x: x < 6.0, None),
    ("wqm-kill-then-coverage", program([*ENTRY, vmove(2, ONE), *cmpx(GT, 6.0), "null", and_exec(4)]),
     lambda x: 1.0, lambda x: x < 6.0, None),
    ("wqm-kill-skips-to-coverage", program([*ENTRY, vmove(2, TWO), *cmpx(LE, 5.5), ("execz", "exact"), vmove(2, ONE),
                                            ("label", "exact"), and_exec(4)]),
     lambda x: 1.0, lambda x: x >= 5.5, None),
    ("arm-then-coverage", program([*ENTRY, vmove(2, TWO), *arm([vmove(2, ONE)]), and_exec(4)]),
     armed, None, lambda x: armed(x, 2.0, 1.0)),
    ("arm-restores-coverage", program([*ENTRY, vmove(2, TWO), *arm([vmove(2, ONE)], save=None, restore=4)]),
     armed, None, lambda x: armed(x, 2.0, 1.0)),
    ("kill-arm-coverage", program([*ENTRY, vmove(2, TWO), *cmpx(GT, 6.0), "null", *arm([vmove(2, ONE)]),
                                   and_exec(4)]),
     armed, lambda x: x < 6.0, lambda x: armed(x, 2.0, 1.0)),
    ("arm-coverage-kill", program([*ENTRY, vmove(2, TWO), *arm([vmove(2, ONE)]), and_exec(4), *cmpx(GT, 6.0),
                                   "null"]),
     armed, lambda x: x < 6.0, lambda x: armed(x, 2.0, 1.0)),
    ("arm-restores-coverage-kill", program([*ENTRY, vmove(2, TWO), *arm([vmove(2, ONE)], save=None, restore=4),
                                            *cmpx(GT, 6.0), "null"]),
     armed, lambda x: x < 6.0, lambda x: armed(x, 2.0, 1.0)),
)

KILL_REFUSAL = "graphics wave or control-flow instruction"
BRANCH_REFUSAL = "graphics branch on a wave mask"
REFUSALS = (
    # A valid-mask export before the compare has already delivered the lane.
    ("export-before-kill", program([vmove(2, ONE), 0xF800100F, 0x02020202, *cmpx(LT, 3.0), vmove(2, HALF)]),
     KILL_REFUSAL),
    # After the kill a DXIL helper keeps computing where the guest lane stopped: no lane may read another.
    ("dpp-after-kill", program([*ENTRY, *cmpx(GT, 6.0), vmove(3, 250), 0xFF00B100, vmove(2, 3), and_exec(4)]),
     KILL_REFUSAL),
    ("quad-swizzle-after-kill", program([*ENTRY, *cmpx(GT, 6.0), 0xD8D480B1, 0x03000000, vmove(2, 3), and_exec(4)]),
     KILL_REFUSAL),
    ("exec-read-after-kill", program([*cmpx(LT, 3.0), sop1(4, 20, 126), vmove(2, ONE)]), KILL_REFUSAL),
    ("wqm-after-kill", program([sop1(4, 4, 126), *cmpx(GT, 6.0), WQM, vmove(2, ONE), and_exec(4)]), KILL_REFUSAL),
    # Restoring a pair saved before the kill brings the killed lanes back.
    ("restore-revives-killed-lanes", program([sop1(4, 6, 126), *cmpx(GT, 6.0), "null", vmove(2, ONE),
                                              sop1(4, 126, 6)]), BRANCH_REFUSAL),
    # A uniform branch into the kill's skip, or around the kill itself.
    ("branch-into-kill", program([UNIFORM_TRUE, ("scc1", "skip"), *cmpx(GT, 6.0), ("label", "skip"), "null",
                                  vmove(2, ONE)]), BRANCH_REFUSAL),
    ("kill-under-uniform-branch", program([UNIFORM_TRUE, ("scc1", "after"), *cmpx(GT, 6.0), ("label", "after"),
                                           vmove(2, ONE)]), "pixel lane kill is not on every path to the code after it"),
    ("class-compare", program([*ENTRY, 0x7C000000 | 0x98 << 17 | 1 << 9 | 256, vmove(2, ONE), and_exec(4)]),
     KILL_REFUSAL),
    ("clamped-compare", program([0xD411807E, 246 | 256 << 9, vmove(2, ONE)]), KILL_REFUSAL),
    # Coverage re-application needs the saved entry coverage, intact.
    ("coverage-from-other-pair", program([*ENTRY, sop1(4, 8, 193), vmove(2, ONE), and_exec(8), *cmpx(GT, 6.0)]),
     KILL_REFUSAL),
    ("coverage-half-overwritten", program([*ENTRY, sop1(3, 5, 128), vmove(2, ONE), and_exec(4), *cmpx(GT, 6.0)]),
     KILL_REFUSAL),
    ("arm-restores-overwritten-coverage", program([*ENTRY, vmove(2, TWO), sop1(3, 4, 128),
                                                   *arm([vmove(2, ONE)], save=None, restore=4)]), BRANCH_REFUSAL),
    # Exact coverage reached through the arm, then another branch: the exact mask would cross it.
    ("arm-restores-coverage-before-branch", program([*ENTRY, vmove(2, TWO), *arm([vmove(2, ONE)], save=None, restore=4),
                                                     UNIFORM_TRUE, ("scc1", "end"), vmove(2, HALF), ("label", "end")]),
     "CMPX arm restore to coverage requires"),
    # Inside a uniform branch's arm the AND would leave whole-quad mode on one path only.
    ("coverage-inside-uniform-branch", program([*ENTRY, vmove(2, TWO), UNIFORM_TRUE, ("scc1", "end"), and_exec(4),
                                                vmove(2, HALF), ("label", "end"), *cmpx(GT, 6.0)]), KILL_REFUSAL),
    # With an earlier s_endpgm, the second exit arm is not a unique post-dominating tail: leaving WQM there
    # could run before the first arm in topological order and leak exact-mode state across sibling blocks.
    ("coverage-after-early-endpgm", program([*ENTRY, vmove(2, TWO), UNIFORM_TRUE, ("scc1", "arm2"),
                                             0xF800180F, 0x02020202, 0xBF810000, ("label", "arm2"),
                                             and_exec(4), vmove(2, ONE), *cmpx(GT, 6.0)]), KILL_REFUSAL),
)


def reference(colour, kept=None):
    return [(colour(x + 0.5),) * 4 if kept is None or kept(x + 0.5) else CLEAR for _ in range(2) for x in range(8)]


def main(cli, raster, sdk, backend="controls"):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        source, vs, ps = work / "source", work / "vs.cso", work / "ps.cso"

        def compile_guest(blob):
            ps.unlink(missing_ok=True)
            source.write_bytes(blob)
            return subprocess.run([cli, sdk, work / "cache", "gfx1013-container-ps", source, ps],
                                  capture_output=True, text=True)

        for label, blob, _, kept, swapped in CASES:
            result = compile_guest(blob)
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            dump = subprocess.check_output([Path(sdk) / "dxc.exe", "-dumpbin", ps], text=True)
            # A kill is one discard of the failing lanes. Every EXECZ shortcut is gone: only an arm or the
            # uniform branch still branches.
            assert dump.count("call void @dx.op.discard(i32 82") == (kept is not None), (label, dump)
            assert ("br i1" in dump) == (swapped is not None or label.startswith("uniform-")), (label, dump)
            assert "@dx.op.wave" not in dump and "@dx.op.quadOp" not in dump, (label, dump)
            print(f"translated: {label}: ok")
        for label, blob, reason in REFUSALS:
            result = compile_guest(blob)
            assert result.returncode and reason in result.stderr and not ps.exists(), \
                (label, result.stdout, result.stderr)
            print(f"refused: {label}: ok")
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

        for label, blob, colour, kept, swapped in CASES:
            result = draw(blob, reference(colour, kept))
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            wrong = []
            if kept is not None:
                wrong += [("nothing-killed", reference(colour)),
                          ("opposite-killed", reference(colour, lambda x, k=kept: not k(x)))]
            if swapped is not None:
                wrong.append(("arm-swapped", reference(swapped, kept)))
            if not wrong:
                wrong.append(("all-clear", reference(colour, lambda x: False)))
            for name, pixels in wrong:
                result = draw(blob, pixels)
                assert result.returncode not in (0, 77), (label, name, result.stdout, result.stderr)
            print(f"draw: {label}: ok ({', '.join(name for name, _ in wrong)} differ)")

        # Every lane fails the kill: the whole target keeps the clear value, with and without the skip.
        for label, blob in (("all-killed", program([*cmpx(GT, -100.0), vmove(2, ONE)])),
                            ("all-killed-wqm-execz-null", program([*ENTRY, vmove(2, ONE), *cmpx(GT, -100.0), "null",
                                                                   and_exec(4)]))):
            result = draw(blob, reference(lambda x: 1.0, lambda x: False))
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            print(f"draw: {label}: ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
