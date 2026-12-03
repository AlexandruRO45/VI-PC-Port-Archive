"""Join a nested mesh CMPX skip before a scheduled scalar tail and its local EXEC restore."""

from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from native_direct_mesh_check import _vopc
from native_mesh_readfirstlane_active_check import compile_case, count_guard, draw_corners, entry
from native_mesh_readfirstlane_check import readback
from native_pixel_cmpx_scalar_tail_check import execz
from native_scalar_lds_check import scalar, sop1, vmove


COPY = sop1(4, 28, 126)     # s_mov_b64 s[28:29], exec
RESTORE = sop1(4, 126, 28)  # s_mov_b64 exec, s[28:29]
WAIT = 0xBF8C3F70          # s_waitcnt vmcnt(0) lgkmcnt(0)
ADD_TAIL = scalar(0, 32, 32, 133)  # s_add_u32 s32, s32, 5
TAIL = (WAIT, sop1(3, 32, 130), ADD_TAIL)  # s_mov_b32 s32, 2; s32 += 5
ADD_RED = 0x4A0C0C20      # v_add_nc_u32 v6, s32, v6
REFUSAL = "mesh SAVEEXEC then arm depends on EXEC"


def program(width, *, inverse=False, tail=TAIL, restore=RESTORE, work=None, prefix=()):
    # Every visible corner is odd. The CMPX takes odd lanes of the first guest
    # wave and is empty for the second, even when the outer then arm runs there.
    mask_corner = [0x361600FF, width | 1]  # v_and_b32 v11, width | 1, v0
    cmpx = _vopc(0xD2, 129, 11)  # v_cmpx_eq_u32 1, v11
    work = [vmove(6, 145)] if work is None else work  # v6 = 17
    then = [*prefix, COPY, cmpx, execz(len(work)), *work, *tail, restore, ADD_RED]
    outer_limit = width if inverse else 2 * width
    limit_words = [_vopc(0xC4, 128 + outer_limit, 0)] if outer_limit <= 64 else [_vopc(0xC4, 255, 0), outer_limit]
    outer = [*limit_words,  # v_cmp_gt_u32 vcc, outer_limit, v0
             sop1(0x24, 30, 106), execz(len(then)), *then]
    if inverse:
        outer.extend([scalar(0x15, 126, 30, 126), execz(1), vmove(6, 163)])  # s_andn2_b64; else v6 = 35
    outer.append(sop1(4, 126, 30))
    positions = draw_corners(width, 2)
    positions[0] = 0x7E0C0D06  # v_cvt_f32_u32 v6, v6
    return [*entry(width), vmove(6, 137), *mask_corner, *count_guard(2 * width),
            execz(len(outer)), *outer, sop1(4, 126, 193), *positions]


def checks(compiler, sdk, work):
    for width in (32, 64):
        for inverse in (False, True):
            mesh = compile_case(compiler, sdk, work, f"tail-{inverse}", width, 2, program(width, inverse=inverse))
            ir = subprocess.check_output([sdk / "dxc.exe", "-dumpbin", mesh], text=True)
            # The CMPX paths rejoin with v6 preserved on the empty edge.
            # Both then use the common tail's scalar result in the vector add.
            assert re.search(
                r"mesh_join(?P<id>\d+):[^\n]*\n\s*(?P<red>%[\w.]+) = phi i32 "
                r"\[ %[\w.]+, %mesh_then_end(?P=id) \], \[ 9, %mesh_else_end(?P=id) \]"
                r".*?(?P<tail>%[\w.]+) = add i32 2, 5\n.*?add i32 (?P=tail), (?P=red)", ir, re.S
            ), ir

    for name, change, error in (
        ("wrong-restore", {"restore": sop1(4, 126, 30)}, REFUSAL),
        ("tail-reads-exec", {"tail": (*TAIL, sop1(3, 33, 126))}, REFUSAL),
        ("tail-writes-exec", {"tail": (*TAIL, sop1(4, 126, 193))}, REFUSAL),
        ("tail-reads-vcc", {"tail": (*TAIL, sop1(3, 33, 106))}, REFUSAL),
        ("tail-vector", {"tail": (*TAIL, vmove(6, 128))}, REFUSAL),
        ("tail-branch", {"tail": (*TAIL, 0xBF820000)}, REFUSAL),  # s_branch to the local restore
        ("overwritten-copy-low", {"tail": (*TAIL, sop1(3, 28, 128))}, "restore lacks its reaching parent EXEC"),
        ("overwritten-copy-high", {"tail": (*TAIL, sop1(3, 29, 128))}, "restore lacks its reaching parent EXEC"),
        ("overwritten-outer-copy", {"tail": (*TAIL, sop1(3, 30, 128))}, "then arm overwrites the saved EXEC"),
        ("tail-reads-arm-scalar", {"work": [sop1(3, 32, 131)], "tail": (ADD_TAIL,)}, "unbound numeric SGPR s32"),
        ("branch-into-region", {"prefix": (0xBF820001,)}, "mesh scalar branch crosses a nested SAVEEXEC region"),
    ):
        compile_case(compiler, sdk, work, name, 32, 2, program(32, **change), error)
    print("4 nested CMPX tail DXIL cases and 11 refusal controls passed")


def gpu_checks(compiler, sdk, work, renderer, backend):
    source = work / "pixel.hlsl"
    source.write_text("float4 main(float r : TEXCOORD0) : SV_Target { return float4(r / 255, 0, 0, 1); }", encoding="ascii")
    pixel = source.with_suffix(".dxil")
    subprocess.run([sdk / "dxc.exe", "-T", "ps_6_0", "-E", "main", "-Fo", pixel, source], check=True)
    fixture = work / "draw.bin"
    for width in (32, 64):
        for inverse, right in ((False, 16), (True, 35)):
            print(f"wave{width} inverse={inverse}, expected red 24/{right}", flush=True)
            mesh = compile_case(compiler, sdk, work, f"tail-{inverse}", width, 2, program(width, inverse=inverse))
            run = readback(renderer, backend, mesh, pixel, fixture, 24, right)
            if run.returncode == 77:
                return 77
            assert run.returncode == 0 and "pixels=1024 mismatches=0" in run.stdout, (run.stdout, run.stderr)
            if not inverse:
                # An omitted tail differs in all 512 right-half pixels.
                print(f"wave{width} wrong reference 24/9, expected 512 mismatches", flush=True)
                run = readback(renderer, backend, mesh, pixel, fixture, 24, 9)
                assert run.returncode == 1 and "Draw reference mismatch" in run.stderr, (run.stdout, run.stderr)
                assert "pixels=1024 mismatches=512" in run.stdout, run.stdout
    return 0


if __name__ == "__main__":
    compiler, sdk = map(Path, sys.argv[1:3])
    with TemporaryDirectory(prefix="native-mesh-saveexec-cmpx-tail-", dir=Path.cwd()) as temp:
        if len(sys.argv) == 3:
            checks(compiler, sdk, Path(temp))
        else:
            sys.exit(gpu_checks(compiler, sdk, Path(temp), Path(sys.argv[3]), sys.argv[4]))
