"""Check entry interpolation across pixel branches and counted loops."""
import re
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, signature, signature_rows
from native_pixel_cmpx_if_else_check import ELSE_MASK, HALF, ONE, RESTORE, SAVE, bits, execz
from native_scalar_lds_check import vmove


WIDTH, HEIGHT = 8, 2
TRIPS = 3
REFUSAL = "looping graphics shader uses an entry input operation after a branch"
VERTEX = """struct Output {
    float4 position : SV_Position;
    float2 smoothValue : TEXCOORD0;
    nointerpolation float3 flatValue : COLOR0;
};
Output main(uint i : SV_VertexID) {
    Output o;
    float x = i == 1 ? 3 : -1, y = i == 2 ? 3 : -1;
    o.position = float4(x, y, 0, 1);
    o.smoothValue = float2(x * 4 + 5, 2 - y);
    o.flatValue = float3(3, 5, 7) + 10 * i;
    return o;
}"""


def p1p2(dst, channel=0, p1_src=0):
    p1 = 0xC8000000 | dst << 18 | channel << 8
    return [p1 | p1_src, p1 | 1 << 16 | 1]


def flat(dst, channel, selector=2):
    return 0xC8020400 | dst << 18 | channel << 8 | selector  # attr1, P0


def floor(dst, src):
    return 0x7E004900 | dst << 17 | src  # v_floor_f32


def add(dst, a, b):
    return 0x06000000 | dst << 17 | b << 9 | a  # v_add_f32


def cmpx(then, otherwise):
    # v0/v1 = perspective-center I/J, v2 = SV_Position.x.
    return [SAVE, 0x7C2204FF, bits(3.0), execz(len(then)), *then,
            ELSE_MASK, execz(len(otherwise)), *otherwise, RESTORE]


def loop(body):
    # s_movk_i32 s0, TRIPS; body; s_addk_i32 s0, -1;
    # s_cmp_lg_i32 s0, 0; s_cbranch_scc1 body.
    return [0xB0000000 | TRIPS, *body, 0xB780FFFF, 0xBF078000,
            0xBF850000 | (-(len(body) + 3) & 0xFFFF)]


def pixel(code, output=(4, 4, 4, 4)):
    inputs = signature_rows([(b"SV_Position", 1, 3, 0, 15),
                             (b"TEXCOORD", 0, 3, 1, 3), (b"COLOR", 0, 3, 2, 7)])
    attrs = ((6, 1, 3, 0, 0, 0, 0, 0), (6, 2, 7, 1, 0, 0, 0, 1))
    return patched_pixel(len(code), code, input_address=(1 << 8) | 2, attributes=attrs,
                         input_signature=((b"ISG1", inputs), (b"OSG1", signature(b"SV_Target", 64))),
                         export=(0xF800180F, int.from_bytes(bytes(output), "little")))


def main(cli, raster, sdk, backend):
    cli, raster, sdk = Path(cli).resolve(), Path(raster).resolve(), Path(sdk).resolve()
    branch = [vmove(5, 128), *cmpx([vmove(5, ONE)], [vmove(5, HALF)])]
    smooth = p1p2(4)
    smooth_x = [*smooth, floor(4, 4)]
    rolling = add(5, 256 + 5, 4)
    zero = [vmove(5, 128)]
    # A later v0 write is safe if there is no path back to the read.
    before = [*branch, *smooth_x, *loop([add(4, 256 + 4, 5), vmove(0, 128)])]
    inside = [*zero, *loop([*smooth_x, rolling])]
    flat_before = [*branch, vmove(2, 128), flat(4, 0), *zero]
    flat_loop = loop([flat(6, 1), add(5, 256 + 5, 6)])
    flat_all = [*flat_before, *flat_loop, flat(7, 2)]
    # P1 may overwrite its own I source after consuming it on the exit path.
    after_loop = [*zero, *loop([add(5, HALF, 5)])]
    after = [*after_loop, *p1p2(0, channel=1), floor(0, 0), add(4, 256, 5)]

    def mono(value):
        return (value,) * 4

    # Each reference is parameterized so a wrong trip count exercises the
    # same shader and the same readback path as the correct draw.
    cases = (
        ("cmpx-join-before-loop", pixel(before), (4 * (len(branch) - 1),),
         lambda x, y, n: mono(x + 1 + n * (0.5 if x < 3 else 1.0))),
        ("smooth-in-loop", pixel(inside, (5,) * 4), (4 * (len(zero) + 1),),
         lambda x, y, n: mono(n * (x + 1))),
        ("flat-before-in-after-loop", pixel(flat_all, (4, 5, 7, 4)),
         tuple(4 * k for k in (len(branch) - 1, len(flat_before) + 1, len(flat_before) + len(flat_loop))),
         lambda x, y, n: (3, 5 * n, 7, 3)),
        ("smooth-after-loop", pixel(after), (4 * len(after_loop),),
         lambda x, y, n: mono(y + 1 + n * 0.5)),
    )
    refusals = (
        ("loop-writes-i-after-pair", [*zero, *loop([*smooth, vmove(0, ONE)])], REFUSAL),
        ("loop-writes-j-after-pair", [*zero, *loop([*smooth, vmove(1, ONE)])], REFUSAL),
        ("loop-p1-writes-own-source", [*loop(p1p2(0)), vmove(4, 256)], REFUSAL),
        ("pre-loop-arm-clobbers-i",
         [*cmpx([vmove(0, ONE)], [vmove(5, HALF)]), *smooth, *loop([])], REFUSAL),
        # v_swap_b32 v6, v1 writes v1 through the encoded source operand.
        ("predecessor-swap-clobbers-j", [vmove(6, ONE), 0x7E0CCB01, *loop([]), *smooth], REFUSAL),
        ("p1-clobbers-p2-source", [*loop([]), *p1p2(1), vmove(4, 257)], REFUSAL),
        ("split-pair", [*loop([]), smooth[0], 0xBF820000, smooth[1]],
         "interpolation pair crosses a loop block boundary"),
        ("position-instead-of-barycentric", [*loop([]), *p1p2(4, p1_src=2)],
         "interpolation barycentric source is not an entry register"),
        ("invalid-flat-selector", [*loop([]), flat(4, 0, selector=1)],
         "unsupported provoking vertex or smooth flat fetch"),
    )
    with TemporaryDirectory(prefix="loop-entry-inputs-", dir=Path.cwd()) as tmp:
        work = Path(tmp)
        source, ps = work / "guest.bin", work / "ps.cso"
        dxc = sdk / "dxc.exe"

        def compile_pixel(blob):
            ps.unlink(missing_ok=True)
            source.write_bytes(blob)
            return subprocess.run([cli, sdk, work / "cache", "gfx1013-container-ps", source, ps],
                                  capture_output=True, text=True)

        def accept(label, blob, load_blocks):
            result = compile_pixel(blob)
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            dump = subprocess.check_output([dxc, "-dumpbin", ps], text=True)
            assert "br i1" in dump and "phi i32" in dump and "@dx.op.wave" not in dump, (label, dump)
            # Each attribute load belongs to its guest block in the emitted
            # DXIL. The only other input load is the CMPX position in entry.
            for pc in load_blocks:
                block = re.search(rf"^g{pc}:.*?\n(.*?)(?=^\S|\Z)", dump, re.M | re.S)
                assert block and "call float @dx.op.loadInput.f32" in block[1], (label, pc, dump)
            print(f"translated: {label}: ok", flush=True)

        for label, blob, loads, _ in cases:
            accept(label, blob, loads)
        for label, code, reason in refusals:
            result = compile_pixel(pixel(code))
            assert result.returncode and reason in result.stderr and not ps.exists(), \
                (label, result.stdout, result.stderr)
            print(f"refused: {label}: ok", flush=True)
        if backend == "controls":
            return

        vs_source, vs, expected = work / "vs.hlsl", work / "vs.cso", work / "expected.bin"
        vs_source.write_text(VERTEX, encoding="ascii")
        subprocess.run([dxc, "-T", "vs_6_6", "-Fo", vs, vs_source], check=True)

        def draw(reference, trips):
            pixels = (reference(x, y, trips) for y in range(HEIGHT) for x in range(WIDTH))
            expected.write_bytes(b"".join(struct.pack("<4f", *p) for p in pixels))
            result = subprocess.run([raster, backend, "--startup-pixel-words", vs, ps,
                                     str(WIDTH), str(HEIGHT), expected], capture_output=True, text=True)
            if result.returncode == 77:
                print(result.stdout, result.stderr, end="", flush=True)
                sys.exit(77)
            return result

        for label, blob, _, reference in cases:
            result = compile_pixel(blob)
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            result = draw(reference, TRIPS)
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            wrong = draw(reference, TRIPS - 1)
            assert wrong.returncode == 1 and "pixel mismatch (" in wrong.stderr, \
                (label, wrong.stdout, wrong.stderr)
            print(f"draw: {label}: {result.stdout}{wrong.stderr}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
