"""A wave64 pixel if/else on a compare that writes EXEC, each arm behind its own EXECZ skip.

The guest programs are source-built gfx1013 words in a synthetic pixel container (v0 = SV_Position.x):

    s_mov_b64 s[4:5], exec
    v_cmpx_lt_f32 limit, v0          ; EXEC &= limit < x
    s_cbranch_execz else
    <then>
  else:
    s_andn2_b64 exec, s[4:5], exec   ; the saved lanes that failed the compare
    s_cbranch_execz join
    <else>
  join:
    s_mov_b64 exec, s[4:5]
    exp mrt0 v2, v2, v2, v2

Each lane takes exactly one arm, so every pixel of the 8x2 draw shows the value its own arm wrote, or the value
from before the region when only the other arm writes v2. The opposite reference must differ. A scalar written in
one arm is not readable after the ELSE mask, and a readfirstlane inside an arm needs a wave-uniform source.
Mismatched masks, skips and restores stay refused.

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

CLEAR = (-1.0,) * 4
REFUSAL = "graphics branch on a wave mask"
SAVE, RESTORE = sop1(4, 4, 126), sop1(4, 126, 4)   # s_mov_b64 s[4:5], exec / exec, s[4:5]
ELSE_MASK = 0x8AFE7E04                             # s_andn2_b64 exec, s[4:5], exec
ONE, HALF, TWO = 242, 240, 244                     # inline 1.0, 0.5, 2.0


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def execz(distance):
    return 0xBF880000 | distance


def readfirstlane(sdst, vsrc):
    return 0x7E000400 | sdst << 17 | (256 + vsrc)


def if_else(limit, then, otherwise, *, before=(vmove(2, TWO),), else_mask=ELSE_MASK, restore=RESTORE,
            then_extra=0, else_extra=0, after=()):
    seq = [*before, SAVE, 0x7C2200FF, bits(limit)]          # v_cmpx_lt_f32 limit, v0
    seq += [execz(len(then) + then_extra), *then]
    seq += [else_mask, execz(len(otherwise) + else_extra), *otherwise, restore, *after]
    return patched_pixel(len(seq), seq, input_address=1 << 8,
                         input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                                          (b"OSG1", signature(b"SV_Target", 64))),
                         export=(0xF800180F, 0x02020202))


def reference(colour):
    return [(colour(x + 0.5),) * 4 for _ in range(2) for x in range(8)]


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
            print(f"translated: {label}: ok")

        def refused(label, blob, reason=REFUSAL):
            result = compile_guest(blob)
            assert result.returncode and reason in result.stderr and not ps.exists(), \
                (label, result.stdout, result.stderr)
            print(f"refused: {label}: ok")

        limit = 3.0
        both = if_else(limit, [vmove(2, ONE)], [vmove(2, HALF)])
        then_only = if_else(limit, [vmove(2, ONE)], [vmove(3, HALF)])
        else_only = if_else(limit, [vmove(3, ONE)], [vmove(2, HALF)])
        # ELSE reads a wave-uniform constant back through readfirstlane: s6 -> v3 -> s7 -> v2.
        uniform = if_else(limit, [vmove(2, ONE)], [vmove(3, 6), readfirstlane(7, 3), vmove(2, 7)],
                          before=(vmove(2, TWO), sop1(3, 6, 255), bits(0.5)))
        cases = (("both-arms", both, lambda x: 1.0 if limit < x else 0.5),
                 ("then-only", then_only, lambda x: 1.0 if limit < x else 2.0),
                 ("else-only", else_only, lambda x: 2.0 if limit < x else 0.5),
                 ("readfirstlane-uniform", uniform, lambda x: 1.0 if limit < x else 0.5))
        for label, blob, _ in cases:
            accepted(label, blob)

        # A scalar from THEN is not available after the ELSE mask, nor to the code after the join. s6 holds
        # 2.0 before the region: the guest's ELSE lanes would see THEN's 1.0, not their own lane's 2.0.
        defined = (vmove(2, TWO), sop1(3, 6, TWO))
        refused("then-scalar-read-in-else",
                if_else(limit, [sop1(3, 6, ONE), vmove(2, ONE)], [vmove(2, 6)], before=defined),
                "graphics register undefined on an incoming path: 6")
        refused("arm-scalar-read-after-join",
                if_else(limit, [vmove(2, ONE)], [sop1(3, 6, ONE), vmove(2, HALF)], before=defined,
                        after=(vmove(2, 6),)),
                "graphics register undefined on an incoming path: 6")
        # readfirstlane of the varying position: the first active lane is not this lane.
        refused("readfirstlane-varying",
                if_else(limit, [vmove(2, ONE)], [readfirstlane(7, 0), vmove(2, 7)]),
                "graphics readfirstlane requires a wave-uniform reaching value")
        # The ELSE mask and the restore must name the saved pair; each skip must land on the next mask.
        refused("else-from-other-pair", if_else(limit, [vmove(2, ONE)], [vmove(2, HALF)], else_mask=0x8AFE7E06))
        refused("restore-other-pair", if_else(limit, [vmove(2, ONE)], [vmove(2, HALF)], restore=sop1(4, 126, 6)))
        refused("then-skips-past-else", if_else(limit, [vmove(2, ONE)], [vmove(2, HALF)], then_extra=1))
        refused("else-skips-past-restore", if_else(limit, [vmove(2, ONE)], [vmove(2, HALF), vmove(3, HALF)],
                                                   else_extra=1))
        # A branch inside an arm leaves the region unstructured.
        refused("branch-in-else", if_else(limit, [vmove(2, ONE)], [0xBF850000, vmove(2, HALF)]))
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

        for label, blob, colour in cases:
            result = draw(blob, reference(colour))
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            # Negative controls on the same stage: arms swapped, and every lane through one arm.
            swapped = lambda x, c=colour: c(limit + 1.0) if x <= limit else c(limit - 1.0)
            for name, wrong in (("swapped", swapped), ("all-then", lambda x, c=colour: c(limit + 1.0)),
                                ("all-else", lambda x, c=colour: c(limit - 1.0))):
                result = draw(blob, reference(wrong))
                assert result.returncode not in (0, 77), (label, name, result.stdout, result.stderr)
            print(f"draw: {label}: ok (swapped, all-then and all-else references differ)")

        # Every lane on one side: the guest skips the empty arm as a whole wave.
        for name, edge, colour in (("all-then", -100.0, 1.0), ("all-else", 100.0, 0.5)):
            result = draw(if_else(edge, [vmove(2, ONE)], [vmove(2, HALF)]), reference(lambda x: colour))
            assert result.returncode == 0, (name, result.stdout, result.stderr)
            print(f"draw: {name}: ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
