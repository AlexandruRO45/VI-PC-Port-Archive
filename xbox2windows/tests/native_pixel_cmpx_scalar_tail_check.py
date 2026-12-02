"""A wave64 pixel CMPX skip over one arm, with scalar loads and SALU in the arm, before the restore and after it.

The guest programs are source-built gfx1013 words in a synthetic pixel container (v0 = SV_Position.x, s[0:1] = a
root address over a buffer of WORDS):

    v_mov_b32 v2, 2.0
    s_mov_b64 s[4:5], exec
    v_cmpx_lt_f32 limit, v0          ; EXEC &= limit < x
    s_cbranch_execz join
    <arm>                            ; vector work, scalar loads and SALU
  join:
    <tail>                           ; scalar loads and SALU: the wave runs them on both paths
    s_mov_b64 exec, s[4:5]           ; or s_or_b64 exec, exec, s[4:5]
    <after>                          ; scalar loads and SALU, then the colour
    exp mrt0 v2, v2, v2, v2

Scalar work ignores EXEC, so the tail runs whether or not the skip was taken. Each pixel shows the value of its own
arm and the tail's scalar results, read back from the GPU. The references with the arms swapped, or with every
lane on one side, must differ. A scalar written only in the arm is undefined after the join, as the wave may
not have run the arm. Refused: an arm or tail that writes the saved pair, a vector or EXEC write or a branch in the
tail, a branch into the region, and an arm that reads or writes EXEC, exports, stores or samples with implicit LOD.

Modes: controls (compile and refusal checks only) and warp/hardware (the draws as well).
"""
import re
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, signature
from native_graphics_wqm_check import VERTEX
from native_scalar_lds_check import sop1, vmove

REFUSAL = "graphics branch on a wave mask"
SAVE, RESTORE = sop1(4, 4, 126), sop1(4, 126, 4)   # s_mov_b64 s[4:5], exec / exec, s[4:5]
ONE, TWO = 242, 244                                # inline 1.0, 2.0
WAIT = 0xBF8C007F                                  # s_waitcnt lgkmcnt(0)
WORDS = (5, 40, 0x1234, 7)                         # the root SRV at t0
LIMIT = 3.0


def undefined(reg):
    """The refusal of a read of a register with no value on some incoming path (128 is SCC)."""
    sgpr = rf"unbound numeric SGPR s{reg}$|" if reg < 128 else ""
    return re.compile(sgpr + rf"graphics register undefined on an incoming path: {reg}$", re.M)


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def execz(distance):
    return 0xBF880000 | distance


def sop2(op, dst, src0, src1):
    return 0x80000000 | op << 23 | dst << 16 | src1 << 8 | src0


def sopk(op, dst, value):
    return 0xB0000000 | op << 23 | dst << 16 | (value & 0xFFFF)


def sopc(op, src0, src1):
    return 0xBF000000 | op << 16 | src1 << 8 | src0


def s_load(dst, offset=0, count=1):
    """s_load_dword(xN) s[dst..], s[0:1], offset: a load from the root address."""
    op = {1: 0, 2: 1, 4: 2}[count]
    return [0xF4000000 | op << 18 | dst << 6, 0xFA000000 | offset]


def movk(dst, value):
    return sopk(0, dst, value)


def to_float(vdst, sgpr):
    return 0x7E000C00 | vdst << 17 | sgpr          # v_cvt_f32_u32


ADD_V3 = 0x06040702                                # v_add_f32 v2, v2, v3
S_ADD, S_CSELECT, S_LSHL, S_LSHR, S_MUL = 0, 10, 30, 32, 38
S_CMP_GT_U32 = 8


def stage(arm, tail=(), after=(), *, before=(), restore=RESTORE, root=True, extra=0, limit=LIMIT):
    seq = [vmove(2, TWO), *before, SAVE, 0x7C2200FF, bits(limit)]   # v_cmpx_lt_f32 limit, v0
    seq += [execz(len(arm) + extra), *arm, *tail, *([restore] if isinstance(restore, int) else restore), *after]
    return patched_pixel(len(seq), seq, input_address=1 << 8, constants=(0, 2, 1) if root else None,
                         input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                                          (b"OSG1", signature(b"SV_Target", 64))),
                         export=(0xF800180F, 0x02020202))


# Positive cases: (label, stage, colour of an arm lane, colour of a skipped lane, loads in the arm, the join block).
ARM_LOADS = stage([vmove(2, ONE), *s_load(8), WAIT, sop2(S_LSHL, 8, 8, 129),      # s8 = 5 << 1
                   sopc(S_CMP_GT_U32, 8, 132), sop2(S_CSELECT, 9, 8, 128),        # s9 = s8 > 4 ? s8 : 0
                   to_float(3, 9), ADD_V3])
# The arm writes s9; the tail loads s[8:9] again on both paths and computes s8 = (5 + 40) * 3.
TAIL_LOADS = [*s_load(8, count=2), WAIT, sop2(S_ADD, 8, 8, 9), movk(10, 3), sop2(S_MUL, 8, 8, 10)]
TAIL = stage([vmove(2, ONE), movk(9, 7), *s_load(12, 8)], TAIL_LOADS, [to_float(3, 8), ADD_V3])
# Loads after the restore: s8 = 40 >> 2. The arm's own load of s8 is dead at the join.
AFTER = stage([vmove(2, ONE), *s_load(8)], (), [*s_load(8, 4), WAIT, sop2(S_LSHR, 8, 8, 130), to_float(3, 8), ADD_V3])
OR_RESTORE = stage([vmove(2, ONE), movk(9, 7)], TAIL_LOADS, [to_float(3, 8), ADD_V3],
                   restore=sop2(17, 126, 126, 4))                                 # s_or_b64 exec, exec, s[4:5]
# The base of the refusals below: SALU alone in the arm and the tail, s8 = 1.
SALU = stage([vmove(2, ONE), movk(9, 7)], [movk(8, 1)], [to_float(3, 8), ADD_V3])
CASES = (("salu-tail", SALU, 2.0, 3.0, 0, 0),
         ("arm-loads", ARM_LOADS, 11.0, 2.0, 1, 0),
         ("tail-loads", TAIL, 136.0, 137.0, 1, 1),
         ("after-restore-loads", AFTER, 11.0, 12.0, 1, 1),
         ("or-restore-tail", OR_RESTORE, 136.0, 137.0, 0, 1))


def blocks(dump):
    """Map each block label of @main to its instruction lines."""
    body = dump[dump.index("define void @main()"):]
    body = body[:body.index("\n}\n")]
    labels, current = {}, None
    for line in body.splitlines()[1:]:
        label = re.match(r"(\w+):", line)
        if label:
            current = labels.setdefault(label[1], [])
        elif current is not None and line.strip():
            current.append(line.strip())
    return labels


def check_layout(label, dump, arm_loads, join_loads):
    """The arm's loads sit in the arm block; the tail's and later loads follow the join's phi."""
    found = blocks(dump)
    load = "@dx.op.rawBufferLoad"
    join = [name for name, lines in found.items() if any(line.split("=")[-1].lstrip().startswith("phi ")
                                                         for line in lines)]
    assert len(join) == 1, (label, join, dump)
    lines = found[join[0]]
    last_phi = max(n for n, line in enumerate(lines) if " = phi " in line)
    assert sum(load in line for line in lines[last_phi:]) == join_loads, (label, lines)
    assert not any(load in line for line in lines[:last_phi]), (label, lines)
    arm = [name for name, lines in found.items() if name not in ("entry", "g0", join[0], "graphicsEnd")]
    assert sum(load in line for name in arm for line in found[name]) == arm_loads, (label, arm, dump)
    assert not any(load in line for name in ("entry", "g0") for line in found.get(name, ())), (label, dump)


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
            assert "br i1" in dump and "phi " in dump and "@dx.op.wave" not in dump, (label, dump)
            return dump

        def refused(label, blob, reason=REFUSAL):
            result = compile_guest(blob)
            ok = reason.search(result.stderr) if isinstance(reason, re.Pattern) else reason in result.stderr
            assert result.returncode and ok and not ps.exists(), (label, result.stdout, result.stderr)
            print(f"refused: {label}: ok")

        for label, blob, _, _, arm_loads, join_loads in CASES:
            check_layout(label, accepted(label, blob), arm_loads, join_loads)
            print(f"translated: {label}: ok ({arm_loads} arm load, {join_loads} load after the join)")

        # A scalar the arm wrote is undefined after the join: in the tail, after the restore, or a load result.
        arm_s9 = [vmove(2, ONE), movk(9, 7)]
        refused("tail-reads-arm-scalar", stage(arm_s9, [sop2(S_ADD, 8, 9, 129)], [to_float(3, 8)]), undefined(9))
        refused("after-reads-arm-scalar", stage(arm_s9, (), [to_float(3, 9)]), undefined(9))
        refused("after-reads-arm-load", stage([vmove(2, ONE), *s_load(9)], [WAIT], [to_float(3, 9)]), undefined(9))
        # The same with s9 = 3 before the region: the wave holds 7 after the join whenever any lane ran the arm,
        # including in the lanes that skipped it, so a per-lane merge of the two values would be wrong.
        defined = (movk(9, 3),)
        refused("tail-reads-redefined-scalar", stage(arm_s9, [sop2(S_ADD, 8, 9, 129)], [to_float(3, 8)],
                                                     before=defined), undefined(9))
        refused("after-reads-redefined-scalar", stage(arm_s9, (), [to_float(3, 9)], before=defined), undefined(9))
        refused("after-reads-reloaded-scalar", stage([vmove(2, ONE), *s_load(9)], [WAIT], [to_float(3, 9)],
                                                     before=defined), undefined(9))
        # SCC from before the region is not carried through the join, nor is SCC past an OR restore.
        refused("tail-reads-entry-scc", stage(arm_s9, [sop2(S_CSELECT, 9, 129, 130)], [to_float(3, 9)],
                                              before=(sopc(S_CMP_GT_U32, 129, 128),)), undefined(128))
        refused("or-restore-scc-read", stage(arm_s9, [movk(8, 1)], [sop2(S_CSELECT, 9, 129, 130), to_float(3, 9)],
                                             restore=sop2(17, 126, 126, 4)), undefined(128))
        # The restore needs the saved pair intact.
        refused("arm-writes-saved-pair", stage([vmove(2, ONE), movk(5, 0)], [movk(8, 1)]))
        refused("tail-writes-saved-pair", stage(arm_s9, [movk(4, 0)]))
        refused("tail-loads-saved-pair", stage(arm_s9, [*s_load(4, count=2), WAIT]))
        # Only scalar work may stand between the join and the restore.
        refused("tail-vector-write", stage(arm_s9, [movk(8, 1), vmove(2, ONE)]))
        refused("tail-exec-write", stage(arm_s9, [movk(8, 1), sop1(3, 126, 128)]))       # s_mov_b32 exec_lo, 0
        refused("tail-exec-read", stage(arm_s9, [sop1(3, 8, 126)], [to_float(3, 8)]))  # s_mov_b32 s8, exec_lo
        refused("tail-vcc-read", stage(arm_s9, [sop1(3, 8, 106)], [to_float(3, 8)]))   # s_mov_b32 s8, vcc_lo
        refused("tail-branch", stage(arm_s9, [movk(8, 1), 0xBF820000]))                 # s_branch to the next word
        refused("tail-then-restore-other-pair", stage(arm_s9, [movk(8, 1)], restore=sop1(4, 126, 6)))
        # Nothing may enter the arm or the tail except the skip.
        refused("branch-into-arm", stage(arm_s9, [movk(8, 1)], before=(sopc(6, 128, 128), 0xBF850006)))
        refused("branch-into-tail", stage(arm_s9, [movk(8, 1), movk(10, 1)], before=(sopc(6, 128, 128), 0xBF850007)))
        # A skip past the restore leaves the restore inside the arm.
        refused("skip-past-restore", stage(arm_s9, [movk(8, 1)], [movk(10, 1)], extra=2))
        # The arm stays lane-local and read-only.
        refused("arm-exec-read", stage([vmove(2, ONE), sop1(3, 8, 126)], [movk(8, 1)]))
        refused("arm-exec-write", stage([vmove(2, ONE), sop1(3, 126, 128)], [movk(8, 1)]))
        refused("arm-export", stage([vmove(2, ONE), 0xF800180F, 0x02020202], [movk(8, 1)]))
        refused("arm-buffer-atomic", stage([vmove(2, ONE), 0xE0C80000, 0x80000200], [movk(8, 1)]))
        refused("arm-implicit-sample", stage([vmove(2, ONE), 0xF0800108, 0x00220000], [movk(8, 1)]))
        if backend == "controls":
            return

        source.write_text(VERTEX["full"])
        subprocess.run([Path(sdk) / "dxc.exe", "-T", "vs_6_6", "-Fo", vs, source], check=True)
        root = ",".join(f"{word:x}" for word in WORDS)

        def draw(blob, colour):
            result = compile_guest(blob)
            assert not result.returncode, result.stderr
            expected = work / "expected.bin"
            expected.write_bytes(b"".join(struct.pack("<4f", *(colour(x + 0.5),) * 4)
                                          for _ in range(2) for x in range(8)))
            result = subprocess.run([raster, backend, "--startup-pixel-words", vs, ps, "8", "2", expected, root],
                                    capture_output=True, text=True)
            if result.returncode == 77:
                sys.exit(77)
            return result

        for label, blob, taken, skipped, _, _ in CASES:
            result = draw(blob, lambda x, t=taken, s=skipped: t if LIMIT < x else s)
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            # Negative controls on the same stage: arms swapped, and every lane on one side.
            for name, wrong in (("swapped", lambda x, t=taken, s=skipped: s if LIMIT < x else t),
                                ("all-arm", lambda x, t=taken: t), ("none-arm", lambda x, s=skipped: s)):
                result = draw(blob, wrong)
                assert result.returncode not in (0, 77), (label, name, result.stdout, result.stderr)
            print(f"draw: {label}: ok (swapped, all-arm and none-arm references differ)")

        # Every lane on one side: the wave skips the arm as a whole, and still runs the tail.
        for name, edge, colour in (("all-arm", -100.0, 136.0), ("none-arm", 100.0, 137.0)):
            result = draw(stage([vmove(2, ONE), movk(9, 7)], TAIL_LOADS, [to_float(3, 8), ADD_V3], limit=edge),
                          lambda x, c=colour: c)
            assert result.returncode == 0, (name, result.stdout, result.stderr)
            print(f"draw: tail-loads {name}: ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
