"""Check EXEC mask copies and SCC selects outside pixel loops."""

import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, signature
from native_graphics_wqm_check import VERTEX
from native_pixel_compare_mask_check import branch, cndmask, container
from native_pixel_exec_writelane_vcc_check import restore, save, wqm
from native_pixel_saveexec_masks_check import region, s_and, sgpr_a
from native_pixel_w7_cmpx_ifelse_check import ELSE, THEN, pixel as cmpx_region, smem
from native_scalar_lds_check import scalar, sop1, vmove

PAIR, EXEC, ZERO, ONE, HALF = 20, 126, 128, 242, 240
SCC_TRUE = 0xBF068080   # s_cmp_eq_u32 0, 0
SCC_FALSE = 0xBF068180  # s_cmp_eq_u32 0, 1
RAW = "undefined graphics register 126"
WIDTH, HEIGHT = 8, 2
COLOR = [vmove(0, ZERO), vmove(1, ZERO), vmove(2, ZERO), vmove(3, ONE)]


def select(dst=PAIR, yes=EXEC, no=ZERO):
    return scalar(11, dst, yes, no)


def mask_color(pair=PAIR, *, on=ONE):
    return cndmask(2, HALF, on, pair)


def per_column(color):
    return [color(x) for _ in range(HEIGHT) for x in range(WIDTH)]


def cases():
    def channel(value):
        return 0.0, 0.0, value, 1.0

    yield "scc-true", container([*COLOR, SCC_TRUE, select(), *mask_color()]), [channel(1)] * 16, RAW
    # Copy the SSA mask to another pair across a uniform forward branch.
    joined = [*COLOR, SCC_FALSE, select(), branch(4, 1), vmove(2, ONE),
              sop1(4, 22, PAIR), *mask_color(22)]
    yield "scc-false-after-branch", container(joined), [channel(0.5)] * 16, RAW
    exact = [save(8), wqm(), *COLOR, restore(8), save(PAIR), *mask_color()]
    yield "exact-coverage-copy", container(exact), [channel(1)] * 16, RAW

    expected = per_column(lambda x: (0.5 if x < 3 else 1.0,) * 4)
    # Preserve the varying CMPX output on active lanes. The post-join EXEC
    # copy must include both arms, including lanes that skipped THEN.
    yield "copy-after-cmpx", cmpx_region(THEN, ELSE, after=(save(PAIR), *mask_color(on=258))), expected, RAW
    yield "select-after-cmpx", cmpx_region(THEN, ELSE, after=(SCC_TRUE, select(), *mask_color(on=258))), expected, RAW
    combine = (save(PAIR), *sgpr_a(22), s_and(24, PAIR, 22), *mask_color(24))
    yield "copy-and-after-cmpx", cmpx_region(THEN, ELSE, after=combine), \
        per_column(lambda x: (0.5 if x < 4 else 1.0,) * 4), RAW

    yield "select-saveexec", region([SCC_TRUE, select()], source=PAIR), [(1.0,) * 4] * 16, "graphics branch on a wave mask"
    yield "empty-select-saveexec", region([SCC_FALSE, select()], source=PAIR), [(2.0,) * 4] * 16, "graphics branch on a wave mask"
    chain = [save(PAIR), *sgpr_a(22), s_and(6, PAIR, 22)]
    yield "copy-and-saveexec-restore", region(chain, after=(restore(PAIR),)), \
        per_column(lambda x: (2.0 if x < 4 else 1.0,) * 4), "graphics branch on a wave mask"


def refusals():
    undefined = "unproven graphics CNDMASK source"
    yield "numeric-exec", container([*COLOR, sop1(3, 7, EXEC)]), RAW
    yield "numeric-copy", container([*COLOR, save(PAIR), vmove(2, PAIR)]), "unbound numeric SGPR s20"
    # With L2's symbolic pair tracking, the numeric read fails before it reaches the undefined word.
    yield "numeric-select", container([*COLOR, SCC_TRUE, select(), vmove(2, PAIR)]), (
        "graphics register undefined on an incoming path: 20", "unbound numeric SGPR s20",
    )
    yield "odd-copy", container([*COLOR, save(21)]), RAW
    yield "reversed-select", container([*COLOR, SCC_TRUE, select(yes=ZERO, no=EXEC)]), RAW
    yield "nonzero-select-alternate", container([*COLOR, SCC_TRUE, select(no=129)]), RAW
    yield "unproven-scc", container([*COLOR, scalar(0, 6, 129, 129), select()]), "requires a reaching scalar SCC comparison"
    yield "half-overwrite", container([*COLOR, SCC_TRUE, select(), sop1(3, 21, ZERO), *mask_color()]), undefined
    yield "missing-edge", container([*COLOR, SCC_TRUE, branch(5, 2), SCC_TRUE, select(), *mask_color()]), undefined
    yield "clobbered-join-edge", container([*COLOR, SCC_TRUE, select(), branch(5, 1),
                                           sop1(3, 21, ZERO), *mask_color()]), undefined
    overwritten = [sop1(3, 1, ZERO), *COLOR, SCC_TRUE, select(), *smem(2, PAIR, 0), *mask_color()]
    yield "descriptor-overwrite", patched_pixel(len(overwritten), overwritten, table=True,
                                                input_signature=((b"OSG1", signature(b"SV_Target", 64)),),
                                                export=(0xF800180F, 0x03020100)), undefined
    yield "overwritten-saveexec-source", region([SCC_TRUE, select(), sop1(3, 21, ZERO)], source=PAIR), \
        "graphics branch on a wave mask"
    yield "wrong-restore", region([save(PAIR), *sgpr_a(22), s_and(6, PAIR, 22)], saved=8,
                                  after=(restore(24),)), "graphics wave or control-flow instruction"


def main(cli, raster, sdk, backend):
    cli, sdk = Path(cli).resolve(), Path(sdk).resolve()
    with TemporaryDirectory(prefix="acyclic-exec-", dir=Path.cwd()) as tmp:
        work = Path(tmp)
        guest, vs, ps, expected = (work / name for name in ("guest.bin", "vs.cso", "ps.cso", "expected.bin"))

        def compile_guest(blob):
            ps.unlink(missing_ok=True)
            guest.write_bytes(blob)
            return subprocess.run([cli, sdk, work / "cache", "gfx1013-container-ps", guest, ps],
                                  capture_output=True, text=True)

        gpu = backend in ("warp", "hardware")
        if gpu:
            raster = Path(raster).resolve()
            source = work / "vs.hlsl"
            source.write_text(VERTEX["full"], encoding="ascii")
            subprocess.run([sdk / "dxc.exe", "-T", "vs_6_6", "-Fo", vs, source], check=True)

        for label, blob, colors, baseline in cases():
            result = compile_guest(blob)
            if backend == "baseline":
                assert result.returncode and baseline in result.stderr and not ps.exists(), (label, result.stderr)
                print(f"base refusal {label}: {result.stderr.strip()}", flush=True)
                continue
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            dump = subprocess.check_output([sdk / "dxc.exe", "-dumpbin", ps], text=True)
            assert "@dx.op.storeOutput.f32" in dump and "@dx.op.wave" not in dump, (label, dump)
            if label == "exact-coverage-copy":
                assert "@dx.op.isHelperLane" in dump, dump
            if label == "copy-and-saveexec-restore":
                assert "br i1" in dump and "phi " in dump, dump
            print(f"translated {label}", flush=True)
            if gpu:
                for wrong in (False, True):
                    oracle = [(9.0, *color[1:]) for color in colors] if wrong else colors
                    expected.write_bytes(b"".join(struct.pack("<4f", *color) for color in oracle))
                    result = subprocess.run([raster, backend, "--startup-pixel-words", vs, ps,
                                             str(WIDTH), str(HEIGHT), expected], capture_output=True, text=True)
                    if result.returncode == 77:
                        print(result.stdout, result.stderr, end="", flush=True)
                        sys.exit(77)
                    assert result.returncode == int(wrong), (label, result.stdout, result.stderr)
                    if wrong:
                        assert "pixel mismatch (" in result.stderr, (label, result.stderr)
                    else:
                        print(result.stdout, end="", flush=True)
                print(f"draw {label}: {WIDTH * HEIGHT} pixels matched and wrong reference rejected", flush=True)

        if backend == "controls":
            for label, blob, diagnostic in refusals():
                result = compile_guest(blob)
                diagnostics = (diagnostic,) if isinstance(diagnostic, str) else diagnostic
                assert result.returncode and any(message in result.stderr for message in diagnostics) and not ps.exists(), (
                    label, result.stdout, result.stderr)
                print(f"refused {label}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
