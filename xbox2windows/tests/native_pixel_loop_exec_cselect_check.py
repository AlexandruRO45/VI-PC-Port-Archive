"""Check SCC-selected wave64 EXEC in source-built pixel loops."""

import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, signature
from native_graphics_wqm_check import VERTEX
from native_pixel_cmpx_if_else_check import ONE, execz, readfirstlane
from native_pixel_compare_mask_check import cndmask
from native_pixel_exec_writelane_vcc_check import restore, wqm
from native_pixel_loop_readfirstlane_check import BUMP, vadd_u32
from native_scalar_lds_check import scalar, sop1, vmove


EXEC, VCC, ZERO = 126, 106, 128
MASK, INTERSECTION, SAVED = 20, 22, 24
WIDTH, HEIGHT = 7, 3


def cselect(dst=MASK, yes=EXEC, no=ZERO):
    return scalar(11, dst, yes, no)


def mask_and(dst, left, right):
    return scalar(15, dst, left, right)


def cmp_le(reg, limit):
    return 0xBF0B0000 | (128 + limit) << 8 | reg  # s_cmp_le_u32


def add_mask():
    return 0x06000000 | 7 << 17 | 7 << 9 | (256 + 6)  # v_add_f32 v7, v6, v7


def loop(body, *, whole_quad=False, vcc_latch=False, prefix=()):
    # v_readfirstlane feeds the incremented counter back through s0.
    entry = [sop1(3, 0, ZERO), vmove(5, ZERO), vmove(7, ZERO), *prefix]
    counter = [BUMP, vmove(4, 0), vadd_u32(4, 1, 4), readfirstlane(0, 4)]
    latch = [] if vcc_latch else [cmp_le(0, 2)]
    branch = 0xBF870000 if vcc_latch else 0xBF850000
    back = (-(len(counter) + len(body) + len(latch) + 1)) & 0xFFFF
    return [*([wqm()] if whole_quad else []), *entry, *counter, *body, *latch, branch | back]


def pixel(code, wave32=False):
    return patched_pixel(
        len(code), code, wave32=wave32, input_address=3 << 8,
        input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                         (b"OSG1", signature(b"SV_Target", 64))),
        export=(0xF800180F, 0x07070705),
    )


def cases():
    choose = [cmp_le(0, 2), cselect()]
    # The exact-coverage mask goes through CNDMASK and VCC. The VCC branch
    # needs the wave's nonempty result even for a helper invocation.
    vcc = loop([*choose, *cndmask(6, ZERO, ONE, MASK), add_mask(), mask_and(VCC, MASK, EXEC)], vcc_latch=True)
    yield "exact-vcc-latch", vcc, True
    for which, branch, join in (("execz", execz(1), restore(SAVED)),
                                ("scc0", 0xBF840001, scalar(17, EXEC, EXEC, SAVED))):
        # A copy and another intersection feed SAVEEXEC; the third trip
        # reaches the restore via the skip and never adds to v7.
        gate = [*choose, sop1(4, 26, MASK), mask_and(INTERSECTION, EXEC, 26),
                sop1(0x24, SAVED, INTERSECTION), branch,
                0x06000000 | 7 << 17 | 7 << 9 | ONE, join]
        if which == "scc0":
            # OR restores nonempty EXEC and sets SCC even on the skipped trip.
            # A stale false SCC would add an extra one to v7 on that trip.
            gate += [scalar(10, 28, ZERO, ONE), vmove(6, 28), add_mask()]
        yield f"wqm-saveexec-{which}", loop(gate, whole_quad=True), False


def refusals():
    choose = [cmp_le(0, 2), cselect()]
    use = [*cndmask(6, ZERO, ONE, MASK), add_mask()]
    mask_error = "unsupported wave64 scalar mask operation"
    yield "reversed-select", pixel(loop([choose[0], cselect(yes=ZERO, no=EXEC), *use])), mask_error
    yield "nonzero-alternate", pixel(loop([choose[0], cselect(no=129), *use])), mask_error
    yield "odd-destination", pixel(loop([choose[0], cselect(dst=MASK + 1), *use])), "unsupported wave64 scalar operation"
    yield "wave32", pixel(loop([*choose, *use]), wave32=True), mask_error
    yield "numeric-low-half", pixel(loop([*choose, vmove(7, MASK)])), "unbound numeric SGPR s20"
    yield "overwritten-high-half", pixel(loop([*choose, sop1(3, MASK + 1, ZERO), *use])), "unproven graphics CNDMASK source"
    # s6 is uniform on entry and takes the varying position bits on the
    # back edge, so SCC at the select only becomes varying after the join.
    varying = loop([cmp_le(6, 2), cselect(), *use, 0x7E000000 | 6 << 17 | 7 << 9 | 256,
                    readfirstlane(6, 6)], prefix=(sop1(3, 6, ZERO),))
    yield "varying-back-edge", pixel(varying), "loop EXEC select requires a wave-uniform reaching SCC"
    # The damaged restore is also a branch target. It cannot reestablish
    # incoming EXEC when both edges meet there.
    bad_restore = loop([*choose, sop1(0x24, SAVED, MASK), execz(1), vmove(7, ONE), restore(28)])
    yield "wrong-restore", pixel(bad_restore), "graphics branch on a wave mask"


def main(cli, raster, sdk, backend):
    cli, sdk = Path(cli).resolve(), Path(sdk).resolve()
    with TemporaryDirectory(prefix="loop-exec-cselect-", dir=Path.cwd()) as tmp:
        work = Path(tmp)
        guest, vs, ps, expected = (work / name for name in ("guest.bin", "vs.cso", "ps.cso", "expected.bin"))

        def compile_guest(blob):
            ps.unlink(missing_ok=True)
            guest.write_bytes(blob)
            return subprocess.run([cli, sdk, work / "cache", "gfx1013-container-ps", guest, ps],
                                  capture_output=True, text=True)

        if backend != "controls":
            raster = Path(raster).resolve()
            source = work / "vs.hlsl"
            source.write_text(VERTEX["full"], encoding="ascii")
            subprocess.run([sdk / "dxc.exe", "-T", "vs_6_6", "-Fo", vs, source], check=True)

        for label, code, helper_bit in cases():
            result = compile_guest(pixel(code))
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            dump = subprocess.check_output([sdk / "dxc.exe", "-dumpbin", ps], text=True)
            assert "br i1" in dump and "phi i32" in dump and "@dx.op.wave" not in dump, (label, dump)
            assert ("@dx.op.isHelperLane" in dump) == helper_bit, (label, dump)
            print(f"translated: {label}: ok", flush=True)
            if backend != "controls":
                for selected_trips in (2.0, 3.0):
                    expected.write_bytes(struct.pack("<4f", 3.0, *([selected_trips] * 3)) * (WIDTH * HEIGHT))
                    result = subprocess.run([raster, backend, "--startup-pixel-words", vs, ps,
                                             str(WIDTH), str(HEIGHT), expected], capture_output=True, text=True)
                    if result.returncode == 77:
                        print(result.stdout, result.stderr, end="", flush=True)
                        sys.exit(77)
                    if selected_trips == 2.0:
                        assert result.returncode == 0, (label, result.stdout, result.stderr)
                        print(result.stdout, end="", flush=True)
                    else:
                        assert result.returncode == 1 and "pixel mismatch (" in result.stderr, (
                            label, result.stdout, result.stderr)
                print(f"draw: {label}: ok", flush=True)

        if backend == "controls":
            for label, blob, diagnostic in refusals():
                result = compile_guest(blob)
                assert result.returncode and diagnostic in result.stderr and not ps.exists(), (
                    label, result.stdout, result.stderr)
                print(f"refused: {label}: ok", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
