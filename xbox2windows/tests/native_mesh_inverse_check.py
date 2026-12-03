"""Exercise paired EXECZ arms that invert a saved lane skip's EXEC."""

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


REFUSAL = "mesh EXEC write inside a lane-skip block"
SAVED = 28
COPY = sop1(4, SAVED, 126)
RESTORE = sop1(4, 126, SAVED)
INVERSE = scalar(0x15, 126, SAVED, 126)


def program(width, narrow, *, inverse=INVERSE, restore=RESTORE, then=None, otherwise=None, after=()):
    # All visible corners have odd thread IDs. Mask off everything except the
    # odd bit and the guest wave bit, so the comparison picks the left corners.
    prefix = [*entry(width), vmove(6, 137), 0x361600FF, width | 1]  # v6 = 9; v11 = v0 & (width | 1)
    if narrow == "cmpx":
        opener = [_vopc(0xD2, 129, 11)]  # v_cmpx_eq_u32 1, v11
    else:
        opener = [_vopc(0xC2, 129, 11), scalar(0x0F, 126, 106, 126)]  # v_cmp_eq_u32; s_and_b64 exec, vcc, exec
    then = [vmove(6, 145)] if then is None else then  # v6 = 17
    otherwise = [vmove(6, 163)] if otherwise is None else otherwise  # v6 = 35
    pair = [COPY, *opener, execz(len(then)), *then,
            inverse, execz(len(otherwise)), *otherwise, restore, *after]
    draw = draw_corners(width, 2)
    draw[0] = 0x7E0C0D06  # v_cvt_f32_u32 v6, v6
    return [*prefix, *count_guard(2 * width), execz(len(pair)), *pair, sop1(4, 126, 193), *draw]


def checks(compiler, sdk, work):
    for width in (32, 64):
        for narrow in ("cmpx", "and"):
            mesh = compile_case(compiler, sdk, work, narrow, width, 2, program(width, narrow))
            dxil = subprocess.check_output([sdk / "dxc.exe", "-dumpbin", mesh], text=True)
            pattern = (
                r"mesh_then(?P<tag>\d+):.*?(?P<yes>%\w+) = select i1 %\w+, i32 17, i32 9"
                r".*?mesh_else(?P=tag):.*?(?P<no>%\w+) = select i1 %\w+, i32 35, i32 9"
                r".*?phi i32 \[ (?P=yes), %mesh_then_end(?P=tag) \], \[ (?P=no), %mesh_else_end(?P=tag) \]"
            )
            assert re.search(pattern, dxil, re.S) and "storeVertexOutput" in dxil, dxil

    for name, change in (
        ("unproven-inverse", {"inverse": scalar(0x15, 126, 30, 126)}),
        ("else-branch", {"otherwise": [0xBF820000, vmove(6, 163)]}),  # s_branch to the next word
        ("wrong-restore", {"restore": sop1(4, 126, 30)}),
        ("wave-write", {"otherwise": [sop1(3, SAVED, 128), vmove(6, 163)]}),
        ("exec-read", {"otherwise": [vmove(6, 126)]}),
        ("second-narrow", {"otherwise": [_vopc(0xD2, 129, 11), vmove(6, 163)]}),
    ):
        compile_case(compiler, sdk, work, name, 32, 2, program(32, "cmpx", **change), REFUSAL)
    compile_case(compiler, sdk, work, "undefined-at-restore", 32, 2, program(
        32, "cmpx", then=[vmove(12, 145)], after=[vmove(6, 268)]),
        "graphics register undefined on an incoming path: 268")
    print("4 paired inverse DXIL cases and 7 refusal controls passed")


def gpu_checks(compiler, sdk, work, renderer, backend):
    source = work / "pixel.hlsl"
    source.write_text("float4 main(float r : TEXCOORD0) : SV_Target { return float4(r / 255, 0, 0, 1); }",
                      encoding="ascii")
    pixel = source.with_suffix(".dxil")
    subprocess.run([sdk / "dxc.exe", "-T", "ps_6_0", "-E", "main", "-Fo", pixel, source], check=True)
    for width in (32, 64):
        for narrow in ("cmpx", "and"):
            mesh = compile_case(compiler, sdk, work, narrow, width, 2, program(width, narrow))
            print(f"wave{width} {narrow}, expected red 17/35", flush=True)
            run = readback(renderer, backend, mesh, pixel, work / "draw.bin", 17, 35)
            if run.returncode == 77:
                return 77
            assert run.returncode == 0 and "pixels=1024 mismatches=0" in run.stdout, (run.stdout, run.stderr)
            if narrow == "cmpx":
                run = readback(renderer, backend, mesh, pixel, work / "draw.bin", 17, 9)
                assert run.returncode == 1 and "Draw reference mismatch" in run.stderr, (run.stdout, run.stderr)
                assert "pixels=1024 mismatches=512" in run.stdout, run.stdout
    return 0


if __name__ == "__main__":
    compiler, sdk = map(Path, sys.argv[1:3])
    with TemporaryDirectory(prefix="native-mesh-inverse-", dir=Path.cwd()) as tmp:
        if len(sys.argv) == 3:
            checks(compiler, sdk, Path(tmp))
        else:
            sys.exit(gpu_checks(compiler, sdk, Path(tmp), Path(sys.argv[3]), sys.argv[4]))
