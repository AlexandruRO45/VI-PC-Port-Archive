"""Draw the zero-interpolant fixed packed-position ABI through the native slot 57 path."""
import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from native_direct_container_check import patched_pixel, vertex, words
from native_fixed_graphics_psi1_check import table_pixel, table_texture_program
from startup_stream_draw_check import vop1, vop2


END = 0xbf810000
VS_ID = [0xd5800000, 255, 0x123, 0xd5800000, 255, 0x456]
PS_ID = [0xd5800000, 255, 0x789, 0xd5800000, 255, 0xabc]
CLEAR = bytes((0, 0, 255, 255))


def vertex_program():
    # Fullscreen triangle computed from SV_VertexID, with no PARAM exports.
    code = [vop2(0x1a, 1, 129, 0), vop2(0x1b, 1, 130, 1), vop2(0x1b, 2, 130, 0)]
    for reg in (1, 2):
        code.extend([vop1(6, reg, 256 + reg), vop2(8, reg, 244, reg), vop2(3, reg, 243, reg)])
    return words(*VS_ID, *code, vop1(1, 3, 128), vop1(1, 4, 242), 0xf80008cf, 0x04030201, END)


def pixel_program():
    # v1 is packed XY. Red and green encode X and Y independently on the 8x4 target.
    return words(*PS_ID,
                 vop2(0x1b, 2, 255, 1), 0xffff, vop2(0x16, 3, 144, 1),
                 vop1(6, 2, 258), vop1(6, 3, 259),
                 vop2(8, 2, 255, 2), 0x3e000000, vop2(8, 3, 255, 3), 0x3e000000,
                 vop1(1, 4, 128), vop1(1, 5, 242), 0xf800180f, 0x05040302, END)


def check(folder, consumer, sdk, adapter):
    vs, ps, root, pixels = (folder / name for name in ("vs", "ps", "root", "pixels"))
    stages = vertex_program(), pixel_program()
    vs.write_bytes(stages[0])
    ps.write_bytes(stages[1])
    gradient = b"".join(bytes((round(255 * x / 8), round(255 * y / 8), 0, 255)) if x < 4 else CLEAR
                        for y in range(4) for x in range(8))
    # The catalog variants share the embedded shader IDs but have different code and a PARAM.
    catalog = (vertex(program=VS_ID + [END], varying=True),
               patched_pixel(7, PS_ID + [vop1(1, 0, 128)], input_address=0x302,
                             attributes=[(6, 0, 1, 0, 0, 0, 0, 2)]))
    for case, address, expected in (("raw", 0x8080, gradient),
                                    ("catalog", 0x8080, gradient),
                                    ("wrong-address", 0x0080, CLEAR * 32)):
        cache = folder / case
        cache.mkdir()
        if case == "catalog":
            interfaces = cache / "interfaces"
            interfaces.mkdir()
            for stage, companion in zip(stages, catalog):
                (interfaces / (hashlib.sha256(stage).hexdigest() + ".cdxil")).write_bytes(companion)
        env = dict(os.environ, X2W_SHADER_CACHE=str(cache), X2W_NATIVE_SHADERS=sdk, X2W_NATIVE_SHADERS_ONLY="1",
                   X2W_D3D12_DEBUG="1", X2W_D3D12_RENDER="1", X2W_D3D12_PERMISSIVE="1", X2W_D3D12_LIST_NOOP="1")
        run = subprocess.run([consumer, vs, ps, root, adapter, pixels, "slot57", f"58:{address:x},5c:0"],
                             env=env, capture_output=True, text=True, timeout=45)
        print(run.stdout, end="")
        if run.returncode == 77:
            return 77
        assert run.returncode == 0, run.stderr
        assert not re.search(r"x2w-d3d12-debug .* sev=[01] ", run.stderr), run.stderr
        for line in run.stderr.splitlines():
            if "debug layer:" in line:
                print(line)
        if case == "wrong-address":
            assert "unsupported fixed pixel entry layout" in run.stderr and "-> drawn;" not in run.stderr, run.stderr
        else:
            assert "ready=1 cache(frontend,vs,ps)=" in run.stderr and "-> drawn;" in run.stderr, run.stderr
        entries = list(cache.glob("req_*.ps57in"))
        assert len(entries) == 1 and entries[0].read_bytes() == struct.pack("<4sII", b"PSI1", address, 0), entries
        actual = pixels.read_bytes()
        assert actual == expected, f"{case}: actual {actual.hex()} expected {expected.hex()}"
        print(f"{adapter} {case}: " + ("32 clear pixels" if case == "wrong-address" else "16 XY and 16 clear pixels"))

    cache = folder / "physical-table"
    cache.mkdir()
    env["X2W_SHADER_CACHE"] = str(cache)
    colors = b"".join(bytes((20 + 17 * x, 30 + 41 * y, 73, 255)) for y in range(4) for x in range(8))
    texture_record = "missing typed texture SRV record"
    cbv_record = "missing CBV record or insufficient CBV span"
    cases = (
        ("physical", table_texture_program(), "58:8080,5c:0", colors, None),
        ("short-heap", table_texture_program(), "58:8080,5c:0", None, None),
        ("physical-cbv", table_texture_program(), "58:8080,5c:0", None, None),  # Wrong descriptor kind.
        ("physical-cbv", table_pixel(64), "58:2,5c:1", bytes((255, 255, 255, 255)) * 32, None),
        ("physical-cbv", table_pixel(64, cbv_offset=256), "58:2,5c:1", None, None),
        # A valid texture token right after a two-record guest heap: only the heap bound refuses it.
        ("past-heap", table_texture_program(), "58:8080,5c:0", None, texture_record),
        # A 2D texture SRV in the physical slot of a CBV/buffer read.
        ("physical", table_pixel(64), "58:2,5c:1", None, cbv_record),
        # Slot 0 is declared as a CBV. The shader reads a texture there, so only a texture SRV record draws.
        ("cbv-range", table_texture_program(0), "58:8080,5c:0", colors, None),
        ("cbv-range-cbv", table_texture_program(0), "58:8080,5c:0", None, texture_record),
    )
    for mode, program, entry, expected, reason in cases:
        byte = 0 if mode.startswith("cbv-range") else 64
        ps.write_bytes(program)
        run = subprocess.run([consumer, vs, ps, root, adapter, pixels, "slot57", entry],
                             env=dict(env, X2W_TEST_SLOT57_POSITION_TEXTURE=mode),
                             capture_output=True, text=True, timeout=45)
        assert run.returncode == 0 and "ready=1 cache(frontend,vs,ps)=" in run.stderr, run.stderr
        assert not re.search(r"x2w-d3d12-debug .* sev=[01] ", run.stderr), run.stderr
        if expected is not None:
            assert "-> drawn;" in run.stderr, run.stderr
        else:
            assert f"physical table 0 byte {byte} refused" in run.stderr and "-> drawn;" not in run.stderr, run.stderr
            if reason is not None:
                assert f"physical table 0 byte {byte} refused: {reason}" in run.stderr, (mode, reason, run.stderr)
            expected = CLEAR * 32
        actual = pixels.read_bytes()
        assert actual == expected, f"{mode}: actual {actual.hex()} expected {expected.hex()}"
        print(f"{adapter} {mode}: {len(actual) // 4} expected pixels" + (f", refused: {reason}" if reason else ""))
    return 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="slot57-position-") as directory:
        sys.exit(check(Path(directory), *sys.argv[1:]))
