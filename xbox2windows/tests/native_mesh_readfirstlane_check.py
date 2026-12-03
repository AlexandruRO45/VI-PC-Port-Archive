"""Read back lane-0 broadcasts from multiple guest waves in one mesh dispatch."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from native_direct_mesh_check import assert_readfirstlane_broadcast


def mesh_words(swap_values, wave_size=64, branch=False):
    assert wave_size in (32, 64), wave_size
    if wave_size == 64:
        flat_id = [
            0xd7650000, 0x100c1,         # v_mbcnt_lo_u32_b32 v0, -1, 0
            0xd7660000, 0x200c1,         # v_mbcnt_hi_u32_b32 v0, -1, v0
            0xd7460000, 0x4010c16,       # v_lshl_add_u32 v0, s22, 6, v0 (flat thread ID)
        ]
        swap_op = 0x3a0c00c0             # v_xor_b32 v6, 64, v0
        base_tri = 0x02208420            # packed (32, 33, 34): upper half of guest wave 0
        wave_delta = 0x02008020          # packed delta (32, 32, 32): *2 -> (96, 97, 98) in wave 1
    else:
        flat_id = [
            0xd7650000, 0x100c1,         # v_mbcnt_lo_u32_b32 v0, -1, 0
            0xd7460000, 0x4010a16,       # v_lshl_add_u32 v0, s22, 5, v0 (flat thread ID)
        ]
        swap_op = 0x3a0c00a0             # v_xor_b32 v6, 32, v0
        base_tri = 0x01204410            # packed (16, 17, 18): upper half of guest wave 0
        wave_delta = 0x01004010          # packed delta (16, 16, 16): *2 -> (48, 49, 50) in wave 1
    return [
        0x9396ff03, 0x40018,             # s_bfe_u32 s22, s3, 0x40018 (guest wave ID)
        *(  # s_cmp_eq_u32 s22, 0; s_cbranch_scc0 over s_nop: both guest waves rejoin at the allocation.
            [0xbf068016, 0xbf840001, 0xbf800000] if branch else []),
        0xbefc03ff, 0x4080, 0xbf900009,  # GS_ALLOC_REQ: 128 vertices, 4 triangles
        *flat_id,
        # Swap the two waves' source values in the control, with the same geometry and barrier.
        swap_op if swap_values else 0x7e0c0300,  # v6 = v0 ^ wave_size, or v_mov_b32 v6, v0
        0x4a0c0c81,                    # v_add_nc_u32 v6, 1, v6
        0x7e240506,                    # v_readfirstlane_b32 s18, v6
        0x7e0c0c12,                    # v_cvt_f32_u32 v6, s18 (1 or wave_size + 1)
        # Vertex corners are (tid & 1) + wave - 1, (tid & 2) - 1.
        0x36020081, 0x36040082,         # v_and_b32 v1, 1, v0; v_and_b32 v2, 2, v0
        0x4a020216,                    # v_add_nc_u32 v1, s22, v1
        0x7e020d01, 0x7e040d02,         # v_cvt_f32_u32 v1, v1; v_cvt_f32_u32 v2, v2
        0x060202f3, 0x060404f3,         # v_add_f32 v1, -1.0, v1; v_add_f32 v2, -1.0, v2
        0x7e060280, 0x7e0802f2,         # v_mov_b32 v3, 0; v_mov_b32 v4, 1.0
        0xf80008cf, 0x04030201,         # exp pos0, v1, v2, v3, v4
        0xf8000201, 0x00000006,         # exp param0, v6, off, off, off
        # For each half, triangles use corners (0,1,2) and (2,1,3).
        # Every referenced vertex comes from the upper half of its guest wave
        # (a different host wave on narrower hosts, or two guest waves inside one host wave64).
        0x360e0081, 0x36100082,         # v_and_b32 v7, 1, v0; v_and_b32 v8, 2, v0
        0x7e1202ff, 0x100002,           # v_mov_b32 v9, packed difference between the two triangles
        0x7e1402ff, base_tri,           # v_mov_b32 v10, packed upper-half wave-0 base triangle
        0xd5430007, 0x042a1307,         # v_mad_u32_u24 v7, v7, v9, v10
        0x7e1202ff, wave_delta,         # v_mov_b32 v9, packed half-wave delta
        0xd5690008, 0x00021308,         # v_mul_lo_u32 v8, v8, v9
        0x4a0e0f08,                    # v_add_nc_u32 v7, v8, v7
        0xf8000941, 0x80808007,         # exp prim, v7, off, off, off done
        0xbf810000,                    # s_endpgm
    ]


def compile_mesh(compiler, sdk, work, name, swap_values, wave_size=64, branch=False):
    raw = work / f"{name}.m57"
    words = mesh_words(swap_values, wave_size, branch)
    raw.write_bytes(struct.pack(f"<{len(words)}I", *words))
    raw.with_suffix(".mslayout").write_text(f"mesh1 128 128 4 2 128 {wave_size}", encoding="ascii")
    mesh = work / f"{name}.dxil"
    subprocess.run([compiler, sdk, work / "cache", "gfx1013-raw-ms", raw, mesh], check=True)
    return mesh


def readback(renderer, backend, mesh, pixel, fixture, left, right):
    row = bytes((left, 0, 0, 255)) * 16 + bytes((right, 0, 0, 255)) * 16
    # --mesh-multi takes two 512-byte CBVs and a trace reference. Neither
    # stage reads the CBVs or writes the trace, so its sentinels stay intact.
    fixture.write_bytes(bytes(1024) + bytes([0xCD]) * 80 + row * 32)
    run = subprocess.run([renderer, backend, "--mesh-multi", mesh, pixel, fixture],
                         capture_output=True, text=True, timeout=30)
    print(run.stdout, end="")
    return run


def check(compiler, sdk, renderer, backend, work):
    dxc = sdk / "dxc.exe"
    source = work / "pixel.hlsl"
    source.write_text("""float4 main(float value : TEXCOORD0) : SV_Target0 {
    return float4(value / 255.0, 0, 0, 1);
}
""", encoding="ascii")
    pixel = source.with_suffix(".dxil")
    subprocess.run([dxc, "-T", "ps_6_0", "-E", "main", "-Fo", pixel, source], check=True)
    fixture = work / "draw.bin"

    for wave_size in (64, 32):
        left, right = 1, wave_size + 1
        for branch in (False, True):
            case = "branch-join" if branch else "straight-line"
            mesh = compile_mesh(compiler, sdk, work, f"broadcast-{case}-w{wave_size}",
                                swap_values=False, wave_size=wave_size, branch=branch)
            assert_readfirstlane_broadcast(subprocess.check_output([dxc, "-dumpbin", mesh], text=True), wave_size)

            print(f"wave{wave_size} {case} broadcast: expected red bytes left={left} right={right}", flush=True)
            run = readback(renderer, backend, mesh, pixel, fixture, left, right)
            if run.returncode == 77:
                return 77
            assert run.returncode == 0 and "pixels=1024 mismatches=0" in run.stdout, (run.stdout, run.stderr)

            mutant = compile_mesh(compiler, sdk, work, f"swapped-{case}-w{wave_size}",
                                  swap_values=True, wave_size=wave_size, branch=branch)
            print(f"wave{wave_size} {case} swapped broadcast against original reference: "
                  "expected 1024 mismatches", flush=True)
            run = readback(renderer, backend, mutant, pixel, fixture, left, right)
            assert run.returncode == 1 and "Draw reference mismatch" in run.stderr, (run.stdout, run.stderr)
            assert "pixels=1024 mismatches=1024" in run.stdout, run.stdout

            print(f"wave{wave_size} {case} swapped broadcast: expected red bytes left={right} right={left}", flush=True)
            run = readback(renderer, backend, mutant, pixel, fixture, right, left)
            assert run.returncode == 0 and "pixels=1024 mismatches=0" in run.stdout, (run.stdout, run.stderr)
    return 0


if __name__ == "__main__":
    compiler, sdk, renderer = map(Path, sys.argv[1:4])
    with tempfile.TemporaryDirectory(prefix="native-mesh-readfirstlane-", dir=Path.cwd()) as temp:
        sys.exit(check(compiler, sdk, renderer, sys.argv[4], Path(temp)))
