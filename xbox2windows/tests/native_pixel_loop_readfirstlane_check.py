"""Carry a wave-uniform loop counter over a pixel loop's back edge with v_readfirstlane_b32.

The guest loops are source-built gfx1013 words. The counter reaches the read as a VGPR that a join or an
earlier trip defines, so it is uniform only when the whole loop is known. Each draw is checked against an
independent reference; a wrong trip count is the mismatch control.

Modes: controls (compile and refusal checks only) and warp/hardware (the draws as well).
"""
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, signature
from native_graphics_wqm_check import VERTEX
from native_pixel_cmpx_if_else_check import HALF, ONE, RESTORE, SAVE, bits, execz, readfirstlane
from native_scalar_lds_check import scalar, sop1, vmove

WIDTH, HEIGHT = 8, 2
REFUSAL = "graphics readfirstlane requires a wave-uniform reaching value"
LIMIT = 3
SKIP_LATCH = 0xBF820001                               # s_branch over the one-word latch
BUMP = 0x06000000 | 5 << 17 | 5 << 9 | ONE            # v_add_f32 v5, 1.0, v5


def vadd_u32(dst, constant, src):
    return 0x4A000000 | dst << 17 | src << 9 | (128 + constant)


def latched_loop(body, limit=LIMIT, start=(sop1(3, 0, 128), vmove(5, 128))):
    """s0 = 0; do { body } while (!(limit <= v4)), where the latch sets s0 = readfirstlane(v4)."""
    code = [readfirstlane(0, 4), *body,
            0x7C000000 | 0xC3 << 17 | 4 << 9 | (128 + limit)]   # v_cmp_le_u32 vcc, limit, v4
    back = 0xBF860000 | (-(len(code) + 1) & 0xFFFF)             # s_cbranch_vccz latch
    return [*start, SKIP_LATCH, *code, back]


def pixel(code, table=False):
    return patched_pixel(len(code), code, table=table, input_address=3 << 8,
                         input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                                          (b"OSG1", signature(b"SV_Target", 64))),
                         export=(0xF800180F, 0x05050505))


def main(cli, raster, sdk, backend="controls"):
    cli, sdk = Path(cli).resolve(), Path(sdk).resolve()
    step = [BUMP, vmove(4, 0), vadd_u32(4, 1, 4)]               # v4 = s0 + 1
    # s1 = s0 + 1; v4 = s1 < 3 ? s1 : s0, chosen by an SCC branch; v4 += 1. Two trips: 2, then 3.
    joined = [BUMP, scalar(0, 1, 0, 129), 0xBF090000 | 131 << 8 | 1,   # s_add_u32; s_cmp_ge_u32 s1, 3
              0xBF850002, vmove(4, 1), 0xBF820001, vmove(4, 0), vadd_u32(4, 1, 4)]
    arm = [SAVE, 0x7C2200FF, bits(3.0), execz(1), vmove(9, 130), RESTORE]   # v_cmpx_lt_f32 3.0, v0
    # Every refused read is apart from the counter: the loop branch has its own varying check.
    fptoint = 0x7E000000 | 6 << 17 | 7 << 9 | 256               # v_cvt_u32_f32 v6, v0
    # v7 is uniform on trip one; the next trip reads what this trip added from SV_Position.
    carried = [BUMP, readfirstlane(6, 7), 0x7E000000 | 8 << 17 | 7 << 9 | 256,
               0x4A000000 | 7 << 17 | 8 << 9 | (256 + 7), vmove(4, 0), vadd_u32(4, 1, 4)]
    cases = (("counter", latched_loop(step), LIMIT), ("joined-counter", latched_loop(joined), 2))
    refusals = (
        ("varying-source", latched_loop([*step, fptoint, readfirstlane(7, 6)])),
        ("varying-over-back-edge",
         latched_loop(carried, start=(sop1(3, 0, 128), vmove(5, 128), vmove(7, 128)))),
        ("written-in-a-lane-arm", latched_loop([*step, readfirstlane(7, 9)],
                                               start=(vmove(9, 128), *arm, sop1(3, 0, 128), vmove(5, 128)))),
    )
    with TemporaryDirectory(prefix="loop-readfirstlane-", dir=Path.cwd()) as tmp:
        work = Path(tmp)
        source, vs, ps, expected = (work / n for n in ("guest.bin", "vs.cso", "ps.cso", "expected.bin"))

        def compile_guest(blob):
            ps.unlink(missing_ok=True)
            source.write_bytes(blob)
            return subprocess.run([cli, sdk, work / "cache", "gfx1013-container-ps", source, ps],
                                  capture_output=True, text=True)

        def accepted(label, blob):
            result = compile_guest(blob)
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            return subprocess.check_output([sdk / "dxc.exe", "-dumpbin", ps], text=True)

        for label, code, _ in cases:
            dump = accepted(label, pixel(code))
            assert "br i1" in dump and "phi i32" in dump and "@dx.op.wave" not in dump, (label, dump)
            print(f"translated: {label}: ok", flush=True)
        for label, code in refusals:
            result = compile_guest(pixel(code))
            assert result.returncode and REFUSAL in result.stderr and not ps.exists(), \
                (label, result.stdout, result.stderr)
            print(f"refused: {label}: ok", flush=True)

        # A stage that writes a UAV can observe its own writes, so its loads need not be uniform. The same
        # loop and store translate when the counter skips the VGPR.
        descriptor = (0xBE810380, 0xF40C0200, 0xFA000000 | 32)  # s[8:11] = the table's second descriptor
        store = [vmove(2, 128), 0xE0701000, 0x80020400]         # buffer_store_dword v4, v2, s[8:11]
        start = (*descriptor, sop1(3, 0, 128), vmove(5, 128))
        # do { v5 += 1; store; s0 += 1 } while (s0 < 3): s_add_u32, s_cmp_lt_u32, s_cbranch_scc1.
        body = [BUMP, vmove(4, 0), *store, scalar(0, 0, 0, 129), 0xBF0A0000 | (128 + LIMIT) << 8]
        accepted("store-without-readfirstlane",
                 pixel([*start, *body, 0xBF850000 | (-(len(body) + 1) & 0xFFFF)], table=True))
        stored = latched_loop([*step, *store], start=start)
        result = compile_guest(pixel(stored, table=True))
        assert result.returncode and REFUSAL in result.stderr and not ps.exists(), (result.stdout, result.stderr)
        print("refused: stage-writes-a-uav: ok", flush=True)
        if backend == "controls":
            return

        raster = Path(raster).resolve()
        (work / "vs.hlsl").write_text(VERTEX["full"], encoding="ascii")
        subprocess.run([sdk / "dxc.exe", "-T", "vs_6_6", "-Fo", vs, work / "vs.hlsl"], check=True)
        for label, code, trips in cases:
            accepted(label, pixel(code))
            for count, code_expected in ((trips, 0), (trips - 1, 1)):
                expected.write_bytes(struct.pack("<4f", *(float(count),) * 4) * (WIDTH * HEIGHT))
                result = subprocess.run([raster, backend, "--startup-pixel-words", vs, ps,
                                         str(WIDTH), str(HEIGHT), expected], capture_output=True, text=True)
                if result.returncode == 77:
                    print(result.stdout, result.stderr, end="", flush=True)
                    sys.exit(77)
                assert result.returncode == code_expected and \
                    (count == trips or "pixel mismatch (" in result.stderr), (label, result.stdout, result.stderr)
            print(f"draw: {label}: ok", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
