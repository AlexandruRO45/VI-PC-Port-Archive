"""A pixel stage that discards with a compare writing EXEC, then skips to EXP_NULL when the wave is empty.

The guest programs are source-built gfx1013 words in a synthetic pixel container:

    v_cmpx_lt_f32 limit, v0      ; EXEC &= limit < SV_Position.x
    s_cbranch_execz null
    <tail>                       ; registers and the colour export only
    s_endpgm
  null:
    exp null ... done vm
    s_endpgm

The draw covers an 8x2 target. Pixels whose x is not above the limit keep the clear value; the others take the
exported colour, which a second compare and a select in the tail choose per pixel. The opposite reference must
differ. A tail that reads the narrowed EXEC, a skip target that is not a valid-mask EXP_NULL and an export before
the compare stay refused. The same shape in a raw fixed VS/PS pair (no container) compiles to a discard.
"""
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, publish, signature, words
from native_fixed_graphics_psi1_check import END, ROOT, VS, interpolate
from native_graphics_wqm_check import VERTEX
from native_scalar_lds_check import sop1, vmove

CLEAR = (-1.0,) * 4
NULL_DONE_VM = (0xF8001890, 0x80808080, 0xBF810000)
REFUSAL = "graphics branch on a wave mask"


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def kill_program(limit, *, before=(), tail=(), split=None, null=NULL_DONE_VM):
    seq = [*before, 0x7C2200FF, bits(limit)]  # v_cmpx_lt_f32 limit, v0
    branch = len(seq)
    seq.append(0)                             # s_cbranch_execz null, patched below
    seq += [*tail, vmove(2, 242)]             # v2 = 1.0
    if split is not None:
        # v_cmp_lt_f32 vcc, split, v0; v2 = vcc ? 0.5 : 1.0. VCC after the kill is the lane's own bit.
        seq += [0x7C0200FF, bits(split), vmove(3, 240), 0x02000000 | 2 << 17 | 3 << 9 | 258]
    seq[branch] = 0xBF880000 | (len(seq) + 3 - (branch + 1))  # over the colour export and s_endpgm
    return patched_pixel(len(seq), seq, input_address=1 << 8,
                         input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                                          (b"OSG1", signature(b"SV_Target", 64))),
                         export=(0xF800180F, 0x02020202), tail=null)


def reference(keep, split=None):
    colour = lambda x: (0.5 if split is not None and split < x else 1.0,) * 4
    return [colour(x + 0.5) if keep(x + 0.5) else CLEAR for _ in range(2) for x in range(8)]


def raw_pair_pixel():
    # No container: interpolate attr0.x into v4, keep lanes with 0.5 < v4, export v4 as colour.
    prefix = [0xD5800000, 255, 17, 0xD5800000, 255, 23]
    return words(*prefix, interpolate(0, 0, 0, 4, 0), interpolate(0, 0, 1, 4, 1),
                 0x7C000000 | 0x11 << 17 | 4 << 9 | 240, 0xBF880003,
                 0xF800180F, 0x04040404, END, *NULL_DONE_VM)


def main(cli, raster, sdk, backend="warp"):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        source, vs, ps = work / "source", work / "vs.cso", work / "ps.cso"
        source.write_text(VERTEX["full"])
        subprocess.run([Path(sdk) / "dxc.exe", "-T", "vs_6_6", "-Fo", vs, source], check=True)

        def compile_guest(blob):
            source.write_bytes(blob)
            return subprocess.run([cli, sdk, work / "cache", "gfx1013-container-ps", source, ps],
                                  capture_output=True, text=True)

        def draw(blob, pixels):
            result = compile_guest(blob)
            assert not result.returncode, result.stderr
            expected = work / "expected.bin"
            expected.write_bytes(b"".join(struct.pack("<4f", *pixel) for pixel in pixels))
            result = subprocess.run([raster, backend, "--startup-pixel-words", vs, ps, "8", "2", expected],
                                    capture_output=True, text=True)
            if result.returncode == 77:
                sys.exit(77)
            return result

        limit = 3.0
        result = draw(kill_program(limit), reference(lambda x: limit < x))
        assert result.returncode == 0, (result.stdout, result.stderr)
        print(result.stdout.strip())
        dump = subprocess.check_output([Path(sdk) / "dxc.exe", "-dumpbin", ps], text=True)
        assert "@dx.op.discard" in dump, dump

        # Negative controls on the same compiled stage: the opposite survivors, and no discard at all.
        for label, keep in (("opposite", lambda x: not limit < x), ("no-discard", lambda x: True)):
            result = draw(kill_program(limit), reference(keep))
            assert result.returncode not in (0, 77), (label, result.stdout, result.stderr)
            print(f"differs from the readback: {label}: ok")

        # Every lane fails the compare: the whole target keeps the clear value.
        result = draw(kill_program(100.0), reference(lambda x: False))
        assert result.returncode == 0, (result.stdout, result.stderr)

        # A second compare and a select after the kill: survivors above the split take the other colour.
        split = 5.0
        result = draw(kill_program(limit, split=split), reference(lambda x: limit < x, split))
        assert result.returncode == 0, (result.stdout, result.stderr)
        result = draw(kill_program(limit, split=split), reference(lambda x: limit < x))
        assert result.returncode not in (0, 77), (result.stdout, result.stderr)
        print("select after the kill follows the lane's own compare: ok")

        # s_mov_b64 s[20:21], exec in the tail would observe the narrowed mask; the shape is not taken.
        refusals = (("tail-reads-exec", kill_program(limit, tail=(sop1(4, 20, 126),))),
                    # EXP_NULL without VM does not discard, so the skip is not the wave-empty shortcut.
                    ("null-without-vm", kill_program(limit, null=(0xF8000890, 0x80808080, 0xBF810000))),
                    # A valid-mask export before the compare has already delivered the lane.
                    ("export-before-compare", kill_program(limit, before=(vmove(2, 242), 0xF800100F, 0x02020202))))
        for label, blob in refusals:
            rejected = compile_guest(blob)
            assert rejected.returncode and REFUSAL in rejected.stderr, (label, rejected.stdout, rejected.stderr)
            print(f"refused: {label}: ok")

        # The raw front end reaches the same lowering for a fixed pair with a PSI1 entry and no container.
        requests, output = work / "raw-requests", work / "raw-output"
        key = publish(requests, raw_pair_pixel(), VS, ROOT, slot57_inputs=(2, 1))
        result = subprocess.run([cli, sdk, work / "cache", "gfx1013-container-pair", "--requests", requests, output],
                                capture_output=True, text=True)
        assert result.returncode == 0, (result.stdout, result.stderr)
        dump = subprocess.check_output([Path(sdk) / "dxc.exe", "-dumpbin", output / f"{key}.ps.cso"], text=True)
        assert "@dx.op.discard" in dump and "SV_Target" in dump, dump
        print("raw fixed pair: discard emitted: ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
