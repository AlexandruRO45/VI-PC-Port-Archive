"""Fixed VS/PS pairs with a slot-57 PSI1 entry.

The fixtures are source-built raw gfx1013 programs. The test derives the
minimal pixel interface from SPI_PS_INPUT_ADDR, SPI_PS_IN_CONTROL and the
programs themselves, and checks that unsupported masks or a contradictory
interface are refused before any stage is published. The packed-position case
also exercises a catalog variant with a different entry layout.
"""
import hashlib
import pathlib
import subprocess
import sys
import tempfile

from native_direct_container_check import patched_pixel, publish, signature, vertex, words


END = 0xBF810000
VS = words(0x7E0002F2, 0xF80008CF, 0, 0xF800020F, 0, 0xF800021F, 0, END)


def root_signature(*description):
    payload = words(*description)
    return b"DXBC" + bytes(16) + words(1, 44 + len(payload), 1, 36) + b"RTS0" + words(len(payload)) + payload


ROOT = root_signature(2, 0, 24, 0, 24, 0)
TABLE_ROOT = root_signature(2, 1, 24, 0, 68, 0,
                            0, 0, 36, 1, 44,
                            0, 1, 0, 0, 0, 0xffffffff)


def interpolate(attr, channel, op, dst, src):
    return 0xC8000000 | dst << 18 | op << 16 | attr << 10 | channel << 8 | src


def center_pixel(prologue=()):
    prefix = [0xD5800000, 255, 17, 0xD5800000, 255, 23]
    return words(*prefix, *prologue, interpolate(0, 0, 0, 4, 0), interpolate(0, 0, 1, 4, 1),
                 0xF800180F, 0x04040404, END)


def two_attribute_pixel():
    prefix = [0xD5800000, 255, 17, 0xD5800000, 255, 23]
    return words(*prefix, interpolate(0, 0, 0, 4, 0), interpolate(0, 0, 1, 4, 1),
                 interpolate(1, 0, 0, 6, 0), interpolate(1, 0, 1, 6, 1),
                 0xF800180F, 0x06060606, END)


def packed_position_pixel():
    # SPI_PS_INPUT_ADDR bit 15 delivers the packed screen coordinate in v2.
    return words(0x7E000302, 0xF800180F, 0x01010101, END)


def packed_xy_pixel(prefix=()):
    # Bit 7 reserves v0. Bit 15 delivers packed XY in v1. Export its low half.
    return words(*prefix, 0x7E000CF9, 0x00040601, 0xF800180F, 0, END)


def main(compiler, sdk):
    compiler, sdk = pathlib.Path(compiler), pathlib.Path(sdk)
    with tempfile.TemporaryDirectory() as tmp:
        base = pathlib.Path(tmp)
        cache = base / "cache"

        def compile_case(name, pixel, entry, expected=None, expect_hit=None, *, case_cache=cache, vertex_code=VS,
                         root=ROOT):
            requests = base / (name + "-requests")
            output = base / (name + "-output")
            key = publish(requests, pixel, vertex_code, root, slot57_inputs=entry)
            result = subprocess.run(
                [compiler, sdk, case_cache, "gfx1013-container-pair", "--requests", requests, output],
                capture_output=True, text=True)
            if expected is not None:
                assert result.returncode and expected in result.stderr, (result.stdout, result.stderr)
                assert not list(output.glob("*.cso")), (name, sorted(p.name for p in output.glob("*")))
                return None
            assert result.returncode == 0, (name, result.stdout, result.stderr)
            for stage in ("vs", "ps"):
                assert (output / f"{key}.{stage}.cso").read_bytes().startswith(b"DXBC"), (name, stage)
            if expect_hit is not None:
                assert f"frontend_cache_hit={expect_hit}" in result.stdout, result.stdout
            return key, output

        # The base refusal: a fixed pair with PSI1 and only raw programs.
        key, output = compile_case("center", center_pixel(), (2, 1))
        dump = subprocess.check_output(
            [sdk / "dxc.exe", "-dumpbin", output / f"{key}.ps.cso"], text=True)
        assert "loadInput.f32" in dump and "TEXCOORD" in dump, dump

        # A second lookup uses the published frontend pair rather than a sidecar.
        compile_case("center", center_pixel(), (2, 1), expect_hit=1)

        # A table in s8 places the primitive mask in s9. Copy it before reusing
        # s9, initialize M0 and enter WQM without changing the coverage mask.
        save_primitive = (0xBE8C0309, 0xBE890380, 0xBEFC030C)
        enter_wqm = (0xBE8A047E, 0xBEFE0A7E)
        compile_case("wqm-primitive-m0", center_pixel(save_primitive + enter_wqm), (2, 1), root=TABLE_ROOT)
        compile_case("wqm-numeric-m0", center_pixel((*save_primitive[:2], 0xBEFC0309, *enter_wqm)),
                     (2, 1), expected="graphics wave or control-flow instruction", root=TABLE_ROOT)
        compile_case("wqm-reads-m0", center_pixel((*save_primitive, *enter_wqm, 0xBE8D037C)),
                     (2, 1), expected="direct DXIL operand encoding", root=TABLE_ROOT)
        compile_case("wqm-after-vector-write", center_pixel((*save_primitive, 0x7E0802F2, *enter_wqm)),
                     (2, 1), expected="whole-quad mode requires an unmodified pixel entry mask", root=TABLE_ROOT)

        # The reviewed interface uses ADDR 0x302 for this captured 0x8002 mask.
        # Without a sidecar the raw address still allocates the packed XY VGPR.
        key, output = compile_case("packed", packed_position_pixel(), (0x8002, 1))
        dump = subprocess.check_output(
            [sdk / "dxc.exe", "-dumpbin", output / f"{key}.ps.cso"], text=True)
        assert "SV_Position" in dump or "loadInput" in dump, dump

        def check_screen_position(key, output):
            dump = subprocess.check_output(
                [sdk / "dxc.exe", "-dumpbin", output / f"{key}.ps.cso"], text=True)
            assert "SV_Position" in dump and "@dx.op.loadInput.f32" in dump, dump
            assert "TEXCOORD" not in dump and "SV_Barycentrics" not in dump, dump

        # The fixed capture has zero interpolants and consumes only packed XY.
        packed_entry = (0x8080, 0)
        raw_position_vs = words(0x7E020B00, 0xF80008CF, 0x01010101, END)

        def compile_packed_case(name, pixel, entry=packed_entry, **kwargs):
            return compile_case(name, pixel, entry, vertex_code=raw_position_vs, **kwargs)

        check_screen_position(*compile_packed_case("packed-zero", packed_xy_pixel(), expect_hit=0))
        compile_packed_case("packed-zero", packed_xy_pixel(), expect_hit=1)

        # The available catalog pixel shares the embedded ID, but reads float
        # position using a different entry layout. The capture describes the
        # actual raw pixel, which must still use the packed v1 position.
        catalog_cache = base / "catalog-cache"
        interfaces = catalog_cache / "interfaces"
        interfaces.mkdir(parents=True)
        pixel_id = (0xD5800000, 255, 37, 0xD5800000, 255, 41)
        raw_pixel = packed_xy_pixel(pixel_id)
        reference = [*pixel_id, 0x7E000302]
        (interfaces / (hashlib.sha256(raw_pixel).hexdigest() + ".cdxil")).write_bytes(
            patched_pixel(len(reference), reference, input_address=0x0302,
                          input_signature=((b"ISG1", signature(b"SV_Position", system=1)),)))
        (interfaces / (hashlib.sha256(raw_position_vs).hexdigest() + ".cdxil")).write_bytes(vertex())
        check_screen_position(*compile_packed_case("packed-zero-catalog", raw_pixel,
                                                   expect_hit=0, case_cache=catalog_cache))

        compile_packed_case("packed-zero-missing-position", packed_xy_pixel(), (0x0080, 0),
                            expected="unsupported fixed pixel entry layout")
        compile_packed_case("packed-with-interpolants", packed_xy_pixel(), (0x8080, 1),
                            expected="unsupported fixed pixel entry layout")
        compile_packed_case("packed-zero-wrong-register", packed_position_pixel(),
                            expected="unsupported pixel entry VGPR 2")
        compile_packed_case("packed-zero-unused-position", words(0x7E0002F2, 0xF800180F, 0, END),
                            expected="fixed packed pixel entry requires screen XY without interpolants")

        # Other address forms still require a reviewed interface or refusal.
        for address in (0x8003, 0x302, 3):
            compile_case(f"address-{address:04x}", center_pixel(), (address, 1),
                         expected="unsupported fixed pixel entry layout")
        compile_case("control-flags", center_pixel(), (2, 0x10),
                     expected="unsupported fixed pixel entry control")

        # A raw PS that interpolates more rows than SPI_PS_IN_CONTROL says
        # contradicts the captured entry, even when the VS exports those rows.
        compile_case("too-many-interpolants", two_attribute_pixel(), (2, 1),
                     expected="raw interpolation exceeds captured pixel entry")

        # ADDR 2 does not allocate the packed position VGPR that this PS reads.
        compile_case("packed-without-address", packed_position_pixel(), (2, 1),
                     expected="unsupported pixel entry VGPR 2")


if __name__ == "__main__":
    main(*sys.argv[1:])
