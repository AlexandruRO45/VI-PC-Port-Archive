"""Draw every active corner and verify narrowed guest-wave broadcasts."""
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from native_direct_mesh_check import _vopc, triangle
from native_mesh_readfirstlane_check import mesh_words, readback


READ_FIRST = 0x7e240506  # v_readfirstlane_b32 s18, v6
RESTORE_EXEC = 0xbefe04c1  # s_mov_b64 exec, -1
SAVE_EXEC = 0xbe9e246a  # s_and_saveexec_b64 s[30:31], vcc
RESTORE_SAVED = 0xbefe041e  # s_mov_b64 exec, s[30:31]
REFUSAL = "unsupported mesh instruction or EXEC state: v_readfirstlane_b32"
BARRIER = "call void @dx.op.barrier(i32 80, i32 9)"


def entry(width, swap=False, uniform=False):
    words = mesh_words(swap, width)
    # Keep the allocation first so the refusal controls can omit it, even
    # when the shared fixture reads the wave ID before GS_ALLOC_REQ.
    alloc = words.index(0xbefc03ff)  # s_mov_b32 m0, literal
    broadcast = words.index(READ_FIRST)
    prefix = words[alloc:alloc+3] + words[:alloc] + words[alloc+3:broadcast]
    prefix[1] = 0x4000 | (2 * width)  # GS_ALLOC_REQ for all vertices and four triangles
    if width == 32:
        # Adds zero in wave32 and completes the flat-thread proof for count guards.
        flatten = prefix.index(0xd7460000)  # v_lshl_add_u32 v0, s22, 5, v0
        prefix[flatten:flatten] = [0xd7660000, 0x200c1]  # v_mbcnt_hi_u32_b32 v0, -1, v0
    if uniform:
        prefix[-2:] = [0x7e0c02a1]  # v_mov_b32 v6, 33
    return prefix


def active_corners(width, empty_second=False, saveexec=False):
    half = width // 2
    shift = width.bit_length() - 1 if empty_second else 3
    return [
        0x8f148016 | (shift << 8),  # s_lshl_b32 s20, s22, shift
        0x80148314,                # s_add_u32 s20, s20, 3
        0x36160080 | (half - 5),   # v_and_b32 v11, (half - 1) & ~4, v0
        # v_cmp_eq_u32 vcc, s20, v11 for SAVEEXEC, otherwise v_cmpx_eq_u32.
        _vopc(0xc2 if saveexec else 0xd2, 20, 11),
    ]


def count_guard(count):
    return [
        0xb0140000 | count,  # s_movk_i32 s20, count
        0x7da80014,          # v_cmpx_gt_u32 s20, v0
    ]


def draw_corners(width, waves):
    half = width // 2
    base = 3 if waves == 2 else 0
    first_triangle = base | ((base + 4) << 10) | ((base + half) << 20)
    return [
        0x7e0c0c12,                        # v_cvt_f32_u32 v6, s18
        0x2c020082, 0x36020281,             # v1 = (tid >> 2) & 1
        0x2c040080 | (half.bit_length() - 2), 0x36040482,  # v2 = high lane bit * 2
        0x4a020216 if waves == 2 else 0x34020281,  # v1 += wave, or v1 <<= 1
        0x7e020d01, 0x7e040d02,             # convert X, Y to float
        0x060202f3, 0x060404f3,             # v_add_f32 v1, -1.0, v1; same for v2
        0x7e060280, 0x7e0802f2,             # Z = 0, W = 1
        0xf80008cf, 0x04030201,             # exp pos0
        0xf8000201, 0x00000006,             # exp param0 (interpolated red)
        # Corners (0,1,2) then (2,1,3). Each of the four active vertices is visible.
        0x360e0081, 0x36100082,             # v7 = tid & 1; v8 = tid & 2
        0x7e1202ff, half | (4 << 20),       # packed delta for second triangle
        0x7e1402ff, first_triangle,
        0xd5430007, 0x042a1307,             # v_mad_u32_u24 v7, v7, v9, v10
        0x7e1202ff, ((width + 8) // 2) * 0x100401,  # half of right-hand index delta
        0xd5690008, 0x00021308,             # v_mul_lo_u32 v8, v8, v9
        0x4a0e0f08,                        # v_add_nc_u32 v7, v8, v7
        0xf8000941, 0x80808007,             # exp prim done
        0xbf810000,
    ]


def compile_case(compiler, sdk, work, name, width, waves, words, error=None):
    raw = work / f"{name}-w{width}.m57"
    raw.write_bytes(struct.pack(f"<{len(words)}I", *words))
    raw.with_suffix(".mslayout").write_text(
        f"mesh1 {width * waves} {width * waves} {2 * waves} 2 128 {width}", encoding="ascii")
    mesh = raw.with_suffix(".dxil")
    run = subprocess.run([compiler, sdk, work / "cache", "gfx1013-raw-ms", raw, mesh],
                         capture_output=True, text=True, timeout=30)
    if error:
        assert run.returncode and error in run.stderr and not mesh.exists(), (name, run)
    else:
        assert run.returncode == 0, (name, run)
    return mesh


def cases(width):
    tail = draw_corners(width, 2)
    narrowed = [*active_corners(width), READ_FIRST, RESTORE_EXEC, *tail]
    yield "active", 2, entry(width) + narrowed, (4, width + 12)
    yield "swapped", 2, entry(width, swap=True) + narrowed, (width + 4, 12)
    yield "empty-second-wave", 2, [
        *entry(width), *active_corners(width, empty_second=True), READ_FIRST, RESTORE_EXEC, *tail,
    ], (4, width + 1)
    yield "saveexec", 2, [
        *entry(width), *active_corners(width, saveexec=True), SAVE_EXEC, READ_FIRST, RESTORE_SAVED, *tail,
    ], (4, width + 12)
    for name, count, red in (("whole-wave-skip", width // 2 + 5, 1), ("skip-empty", 0, 33)):
        prefix = entry(width)
        prefix[1] = 0x2000 | width  # GS_ALLOC_REQ for two triangles
        yield name, 1, [
            *prefix, 0xbe9203a1,  # s_mov_b32 s18, 33; readfirstlane overwrites it only on the work edge
            *count_guard(count), 0xbf880001, READ_FIRST, RESTORE_EXEC, *draw_corners(width, 1),
        ], (red, red)


def controls(compiler, sdk, work):
    for width in (32, 64):
        for name, waves, words, _ in cases(width):
            mesh = compile_case(compiler, sdk, work, name, width, waves, words)
            ir = subprocess.check_output([sdk / "dxc.exe", "-dumpbin", mesh], text=True)
            for shared in ("meshReadFirstLane", "meshFirstActiveLane"):
                assert re.search(rf"@{shared}\d+ = internal addrspace\(3\) global \[{waves} x i32\]", ir), ir
            assert "waveReadLane" not in ir and "atomicrmw umin" in ir and ir.count(BARRIER) == 3, ir
        prefix = entry(width)
        for name, waves, guard in (
            ("per-lane-skip", 1, active_corners(width)),
            ("multi-wave-skip", 2, count_guard(width // 2)),
        ):
            # Check at the instruction under test, before any export validation.
            compile_case(compiler, sdk, work, name, width, waves,
                         [*prefix[3:], *guard, 0xbf880001, READ_FIRST, RESTORE_EXEC, *triangle()], REFUSAL)
        # The taken edge has already joined, so the refusal depends on group_flow.
        wave_branch = [0xbf068016, 0xbf840001, 0xbf800000]  # s_cmp_eq_u32 s22, 0; s_cbranch_scc0; nop
        compile_case(compiler, sdk, work, "after-varying-branch", width, 2,
                     [*prefix[3:], *wave_branch, *active_corners(width), READ_FIRST, RESTORE_EXEC, *triangle()],
                     REFUSAL)
        # The broadcast narrows EXEC in place instead of opening a diamond.
        # The SAVEEXEC arm rules still apply, and an else arm keeps the diamond.
        for name, arm, close, refusal in (
            ("saveexec-exec-write", [READ_FIRST, RESTORE_EXEC], [RESTORE_SAVED], "then arm depends on EXEC"),
            ("saveexec-cmpx", [_vopc(0xd2, 20, 11), READ_FIRST], [RESTORE_SAVED], "then arm depends on EXEC"),
            # Both mask operations are valid in a SAVEEXEC region with exact EXEC.
            # A varying readfirstlane still cannot use a barrier in that region.
            ("saveexec-mask-copy", [0x87987e6a, READ_FIRST], [RESTORE_SAVED], REFUSAL),  # s_and_b64 s[24:25], vcc, exec
            ("saveexec-mask-select", [0xbf088014, 0x8598807e, READ_FIRST], [RESTORE_SAVED], REFUSAL),
            ("saveexec-overwrite", [0x7e3c0506], [RESTORE_SAVED],  # v_readfirstlane_b32 s30, v6
             "then arm overwrites the saved EXEC"),
            ("saveexec-else", [READ_FIRST], [0x8afe7e1e, 0x7e020280, RESTORE_SAVED], REFUSAL),  # else: v1 = 0
        ):
            compile_case(compiler, sdk, work, name, width, 2, [
                *entry(width), *active_corners(width, saveexec=True), SAVE_EXEC, *arm, *close,
                *draw_corners(width, 2),
            ], refusal)
        compile_case(compiler, sdk, work, "inline-source", width, 2,
                     [0x7e240481, *triangle()], REFUSAL)  # Inline constant 1 is outside the ISA's source class.
        uniform = compile_case(compiler, sdk, work, "uniform", width, 2, [
            *entry(width, uniform=True), *active_corners(width, empty_second=True),
            READ_FIRST, RESTORE_EXEC, *draw_corners(width, 2),
        ])
        ir = subprocess.check_output([sdk / "dxc.exe", "-dumpbin", uniform], text=True)
        assert BARRIER not in ir and "uitofp i32 33 to float" in ir, ir
    print("Active-lane DXIL, uniform fast path and divergent barrier refusals passed")


def gpu_checks(compiler, sdk, renderer, backend, work):
    source = work / "pixel.hlsl"
    source.write_text("""float4 main(float value : TEXCOORD0) : SV_Target0 {
    return float4(value / 255.0, 0, 0, 1);
}
""", encoding="ascii")
    pixel = source.with_suffix(".dxil")
    subprocess.run([sdk / "dxc.exe", "-T", "ps_6_0", "-E", "main", "-Fo", pixel, source], check=True)
    fixture = work / "draw.bin"
    for width in (32, 64):
        for name, waves, words, expected in cases(width):
            print(f"wave{width} {name}: expected red bytes {expected}", flush=True)
            mesh = compile_case(compiler, sdk, work, name, width, waves, words)
            run = readback(renderer, backend, mesh, pixel, fixture, *expected)
            if run.returncode == 77:
                return 77
            assert run.returncode == 0 and "pixels=1024 mismatches=0" in run.stdout, (run.stdout, run.stderr)
            wrong = {"active": (1, width + 1), "swapped": (4, width + 12)}.get(name)
            if wrong:
                print(f"wave{width} {name}: wrong reference {wrong} must mismatch all pixels", flush=True)
                run = readback(renderer, backend, mesh, pixel, fixture, *wrong)
                assert run.returncode == 1 and "Draw reference mismatch" in run.stderr, (run.stdout, run.stderr)
                assert "pixels=1024 mismatches=1024" in run.stdout, run.stdout
    return 0


if __name__ == "__main__":
    compiler_path, sdk_path = map(Path, sys.argv[1:3])
    with tempfile.TemporaryDirectory(prefix="native-mesh-readfirstlane-active-", dir=Path.cwd()) as temp:
        if len(sys.argv) == 3:
            controls(compiler_path, sdk_path, Path(temp))
        else:
            sys.exit(gpu_checks(compiler_path, sdk_path, Path(sys.argv[3]), sys.argv[4], Path(temp)))
