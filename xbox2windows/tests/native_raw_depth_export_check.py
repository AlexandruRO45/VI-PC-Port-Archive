"""A raw fixed VS/PS pair whose pixel stage exports depth and no colour.

The fixtures are source-built raw gfx1013 programs with a slot-57 PSI1 entry
and no reviewed .cdxil sidecar, so the pair takes the raw front end. An
uncompressed MRTZ export of depth alone becomes SV_Depth. Stencil or coverage
channels, a compressed export, and depth next to a colour export need a
reviewed interface and stay refused.
"""
import pathlib
import subprocess
import sys
import tempfile

from native_direct_container_check import publish, words
from native_fixed_graphics_psi1_check import END, ROOT, VS, interpolate


COLOUR = (0xF800180F, 0x04040404)  # exp mrt0 v4, v4, v4, v4 done vm


def mrtz(enable=1, compressed=False):
    # EXP: EN [3:0], TARGET [9:4] = 8 (MRTZ), COMPR [10], DONE [11], VM [12]; VSRC0 = v4 holds depth.
    return (0xF8001880 | enable | (0x400 if compressed else 0), 4)


def pixel(*exports):
    prefix = [0xD5800000, 255, 17, 0xD5800000, 255, 23]
    body = [interpolate(0, 0, 0, 4, 0), interpolate(0, 0, 1, 4, 1)]
    for export in exports:
        body.extend(export)
    return words(*prefix, *body, END)


def main(compiler, sdk):
    compiler, sdk = pathlib.Path(compiler), pathlib.Path(sdk)
    with tempfile.TemporaryDirectory() as tmp:
        base = pathlib.Path(tmp)
        cache = base / "cache"

        def compile_case(name, program, expected=None, expect_hit=None):
            requests = base / (name + "-requests")
            output = base / (name + "-output")
            key = publish(requests, program, VS, ROOT, slot57_inputs=(2, 1))
            result = subprocess.run(
                [compiler, sdk, cache, "gfx1013-container-pair", "--requests", requests, output],
                capture_output=True, text=True)
            if expected is not None:
                assert result.returncode and expected in result.stderr, (name, result.stdout, result.stderr)
                assert not list(output.glob("*.cso")), (name, sorted(p.name for p in output.glob("*")))
                return None
            assert result.returncode == 0, (name, result.stdout, result.stderr)
            if expect_hit is not None:
                assert f"frontend_cache_hit={expect_hit}" in result.stdout, result.stdout
            return output / f"{key}.ps.cso"

        def dumpbin(stage):
            return subprocess.check_output([sdk / "dxc.exe", "-dumpbin", stage], text=True)

        # Depth alone: the pixel stage has one output, SV_Depth, and stores the interpolated value to it.
        stage = compile_case("depth", pixel(mrtz()), expect_hit=0)
        dump = dumpbin(stage)
        assert "SV_Depth" in dump and "storeOutput.f32" in dump and "SV_Target" not in dump, dump

        # A second process reads the pair back from the frontend cache: the depth row survives the round trip.
        first = stage.read_bytes()
        assert compile_case("depth", pixel(mrtz()), expect_hit=1).read_bytes() == first

        # Control: the same program exporting colour still compiles and has no depth output.
        dump = dumpbin(compile_case("colour", pixel(COLOUR)))
        assert "SV_Target" in dump and "SV_Depth" not in dump, dump

        # Stencil (EN bit 1) and coverage (EN bit 2) have no raw signature row.
        for enable in (3, 5, 2):
            compile_case(f"enable-{enable}", pixel(mrtz(enable)),
                         expected="raw graphics varying or system export requires a stage interface")
        compile_case("compressed", pixel(mrtz(compressed=True)),
                     expected="raw graphics varying or system export requires a stage interface")

        # A raw colour target is typed without a signature; with a depth row present it would be refused later
        # under a misleading name, so the reader names the combination.
        compile_case("colour-and-depth", pixel((0xF800100F, 0x04040404), mrtz()),
                     expected="raw depth export next to a color export requires a stage interface")


if __name__ == "__main__":
    main(*sys.argv[1:])
