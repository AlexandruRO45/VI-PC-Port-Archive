"""Synthetic gfx1013 EXEC partitions with DXIL and exact 8x2 readback controls."""
import re
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, signature
from native_graphics_wqm_check import VERTEX
from native_pixel_compare_mask_check import cndmask, cmp_gt, scalar
from native_pixel_cmpx_if_else_check import bits, execz
from native_scalar_lds_check import sop1, vmove
from startup_image_load_d16_check import FLOAT_MIP1, FLOAT_TEXELS

REFUSAL = "masked graphics region requires lane-local vector arithmetic"
OLD = bits(8.0)
CLAUSE = 0xBFA10000  # s_clause 0
WAIT = 0xBF8CC07F
TABLE = [sop1(3, 1, 128), 0xF40C0200, 0xFA000000, WAIT]  # s[8:15] = descriptor at offset 0
SAMPLER = [word for r, value in enumerate((0x12, 0xFFF000, 0x04500000, 0), 4)
           for word in (sop1(3, r, 255), value)]


def literal(dst, value):
    return [vmove(dst, 255), value]


def program(then, otherwise=None, *, before=(), after=(), old=OLD, resource=None, cmpx=False):
    # v0 is SV_Position.x. THEN owns x=3..7, its complement owns x=0..2.
    code = [*before, *literal(2, old)]
    if cmpx:
        # WQM, a dominating save, then CMPX with no EXECZ shortcut.
        code.insert(0, sop1(10, 126, 126))
        code += [sop1(4, 20, 126), 0x7C2200FF, bits(3.0)]
    else:
        code += [*cmp_gt(106, 256, 255), bits(3.0), sop1(0x24, 20, 106), execz(len(then))]
    code += then
    if otherwise is not None:
        code += [scalar(21, 126, 20, 126)]
        if not cmpx:
            code += [execz(len(otherwise))]
        code += otherwise
    code += [sop1(4, 126, 20), *after]
    return pixel(code, resource)


def pixel(code, resource=None):
    return patched_pixel(len(code), code, table=resource is not None, input_address=1 << 8,
                         input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                                          (b"OSG1", signature(b"SV_Target", 64, 1 if resource else 3))),
                         export=(0xF800180F, 0x02020202))


def mix(op, a=242, b=242, c=242):
    return [0xCC200002 | (op << 16), a | (b << 9) | (c << 18)]


def image(op):
    return [0xF0000108 | (op << 18), 0x00220204]


def position_words(*values):
    return [word for r, value in enumerate(values, 4) for word in literal(r, value)]


def reference(then, otherwise):
    return b"".join(struct.pack("<I", then(x) if x >= 3 else otherwise) * 4
                    for _ in range(2) for x in range(8))


def cases():
    packed = 0x41003C00
    yield "clause", program([CLAUSE, vmove(2, 242)]), lambda x: bits(1.0), OLD, None, None
    yield "clause-else", program([CLAUSE, vmove(2, 242)], [CLAUSE, vmove(2, 244)]), \
        lambda x: bits(1.0), bits(2.0), None, None
    yield "mix-f32", program(mix(0)), lambda x: bits(2.0), OLD, None, "tertiary.f32"
    yield "mix-low", program(mix(1), old=packed), lambda x: 0x41004000, packed, None, "legacyF32ToF16"
    yield "cmpx-mix-high", program([CLAUSE, *mix(2, b=244)], [CLAUSE, vmove(2, 258)], cmpx=True, old=packed), \
        lambda x: 0x42003C00, packed, None, "legacyF32ToF16"
    inner = [*cmp_gt(106, 256, 255), bits(5.0), *cndmask(2, 242, 244, 106)]
    yield "compare-cndmask", program(inner), lambda x: bits(2.0 if x >= 5 else 1.0), OLD, None, None
    salu = [0xB0170800, scalar(0x1E, 22, 23, 128 + 19), scalar(0, 22, 22, 128), vmove(2, 22)]
    yield "scalar-alu", program(salu), lambda x: bits(2.0), OLD, None, None

    for tag, op, coords, value, method in (
        ("image-load", 0, (0, 0), FLOAT_TEXELS[0][0], "textureLoad.f32"),
        ("image-load-mip", 1, (0, 0, 1), FLOAT_MIP1[0][0], "textureLoad.f32"),
        ("sample-lz", 0x27, (bits(0.0625), bits(0.25)), FLOAT_TEXELS[0][0], "sampleLevel.f32"),
        ("sample-l", 0x24, (bits(0.125), bits(0.5), bits(1.0)), FLOAT_MIP1[0][0], "sampleLevel.f32"),
        ("sample-d", 0x22, (0, 0, 0, 0, bits(0.0625), bits(0.25)), FLOAT_TEXELS[0][0], "sampleGrad.f32"),
    ):
        before = [*TABLE, *SAMPLER, *position_words(*coords)]
        yield tag, program([*image(op), WAIT], before=before, resource="texture"), \
            lambda x, word=value: word, OLD, "sample" if op >= 0x20 else "texture", method

    raw = [0xE0301000, 0x80020204]  # buffer_load_dword v2, v4, s[8:11], 0 offen
    # Negative inactive addresses exercise the speculative address guard.
    before = [*TABLE, *cmp_gt(106, 256, 255), bits(3.0), *literal(4, 0xFFFFFFFC), *cndmask(4, 260, 128, 106)]
    yield "raw-load", program([*raw, WAIT], before=before, resource="raw"), \
        lambda x: FLOAT_TEXELS[0][0], OLD, "raw", "rawBufferLoad.i32"
    smem = [0xF4200604, 0xFA000000, WAIT, vmove(2, 24)]  # s_buffer_load_dword s24, s[8:11], 0
    yield "scalar-load", program(smem, before=TABLE, resource="raw"), \
        lambda x: FLOAT_TEXELS[0][0], OLD, "raw", "rawBufferLoad.i32"

    comparison = [word for r, value in enumerate((0x08001012, 0xFFF000, 0x04000000, 0), 4)
                  for word in (sop1(3, r, 255), value)]
    before = [*TABLE, *comparison, *position_words(bits(0.5), bits(0.0625), bits(0.25))]
    yield "sample-c-lz", program([*image(0x2F), WAIT], before=before, resource="texture"), \
        None, OLD, None, "sampleCmpLevelZero.f32"
    typed = [0xE0000000, 0x80020200, WAIT]  # buffer_load_format_x v2, off, s[8:11], 0
    yield "formatted-load", program(typed, before=TABLE, resource="buffer"), \
        None, OLD, None, "bufferLoad.i32"


def refusals():
    table = dict(before=[*TABLE, *SAMPLER, *position_words(0, 0)], resource="texture")
    for tag, op in (("implicit", 0x20), ("implicit-bias", 0x25), ("image-store", 8),
                    ("sample-d-cl", 0x23), ("sample-c-l", 0x2C)):
        yield tag, program(image(op), **table), REFUSAL
    for tag, body in (
        ("buffer-store", [0xE0701000, 0x80020204]),
        ("buffer-atomic-sub", [0xE0CC1000, 0x80020204]),
        ("ds-swizzle", [0xD8D480B1, 0x02000000]),
        ("dpp16", [0x060000FA, 0xFF0CB100]),
        ("dpp8", [0x060000E9, sum((n & 4) << (8 + 3 * n) for n in range(8))]),
        ("readlane", [0xD7600018, 0x00010100]),
        ("mbcnt", [0xD7650002, 0x000100C1]),
        ("carry-vcc", [0xD70F6A02, 0x00020080]),
        ("scalar-unsafe-load", [0xF4200600, 0xFA000000]),
        ("compare-sgpr-pair", [*cmp_gt(24, 256, 255), bits(5.0)]),
    ):
        yield tag, program(body), REFUSAL
    yield "saved-exec-high", program([sop1(3, 21, 128)]), "overwrites its saved EXEC"
    yield "cmpx-saved-exec", program([sop1(3, 20, 128)], cmpx=True), "overwrites its saved EXEC"
    yield "scalar-load-saved-exec", program([0xF4200504, 0xFA000000], before=TABLE, resource="raw"), \
        "overwrites its saved EXEC"
    for tag, body, read, reg in (
        ("sgpr", [sop1(3, 24, 242)], [vmove(2, 24)], 24),
        ("vcc", cmp_gt(106, 256, 242), cndmask(2, 242, 244, 106), 106),
        ("scc", [scalar(0, 24, 128, 128)], [scalar(10, 25, 128, 129), vmove(2, 25)], 128),
    ):
        for boundary, kwargs in (("restore", dict(after=read)), ("complement", dict(otherwise=read))):
            yield f"{tag}-after-{boundary}", program(body, before=[sop1(3, 24, 244)], **kwargs), \
                f"undefined on an incoming path: {reg}"
    # Exact coverage restored after WQM, then a SAVEEXEC arm narrows it to x >= 3. The arm's
    # fresh v4 is undefined on the wider coverage that reads it after the restore, so the
    # narrower predicate must not count as full coverage for the write.
    narrowed = [sop1(4, 10, 126), sop1(10, 126, 126), sop1(4, 12, 126), sop1(4, 126, 10),
                *cmp_gt(106, 256, 255), bits(3.0), sop1(0x24, 20, 106), execz(1),
                vmove(4, 242), sop1(4, 126, 20), vmove(2, 260)]
    yield "exact-narrowed-fresh-write", pixel(narrowed), "+0x24: unsupported pixel entry VGPR 4"


def run(args):
    return subprocess.run(args, capture_output=True, text=True, timeout=60)


def main(cli, ir_dump, sdk, backend, renderer=None):
    dxc = Path(sdk) / "dxc.exe"
    # CTest runs from the build directory under out/.
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        work = Path(tmp)
        guest, ps, vs, expected = (work / name for name in ("guest", "ps.cso", "vs.cso", "expected.bin"))
        if renderer:
            source = work / "vs.hlsl"
            source.write_text(VERTEX["full"], encoding="ascii")
            subprocess.run([dxc, "-T", "vs_6_6", "-Fo", vs, source], check=True)

        def draw(resource, data):
            expected.write_bytes(data)
            args = [renderer, backend]
            if resource:
                args += ["--startup-image-load-d16", "raw" if resource == "raw" else "rgba32f", vs, ps, expected]
                if resource == "sample":
                    args += ["smp 0 0x12 0xfff000 0x4500000 0x0"]
            else:
                args += ["--startup-pixel-words", vs, ps, "8", "2", expected]
            result = run(args)
            if result.returncode == 77:
                print(result.stdout, result.stderr)
                sys.exit(77)
            return result

        for tag, blob, then, inactive, resource, opcode in cases():
            guest.write_bytes(blob)
            ir = run([ir_dump, guest])
            assert ir.returncode == 0 and "select i1" in ir.stdout and "br i1" not in ir.stdout, (tag, ir.stderr, ir.stdout)
            if tag == "raw-load":
                address = re.search(r"(%\w+) = select i1 (%\w+), i32 [^,\n]+, i32 0\n"
                                    r"[^\n]*@dx.op.rawBufferLoad.i32\([^\n]+, i32 \1,", ir.stdout)
                assert address and re.search(rf"select i1 {address[2]}, i32 %\w+, i32 {OLD}\b", ir.stdout), ir.stdout
            compiled = run([cli, sdk, work / "cache", "gfx1013-container-ps", guest, ps])
            assert compiled.returncode == 0, (tag, compiled.stderr, compiled.stdout)
            dump = run([dxc, "-dumpbin", ps])
            assert dump.returncode == 0 and "select i1" in dump.stdout, (tag, dump.stderr, dump.stdout)
            if opcode:
                assert "@dx.op." + opcode in dump.stdout, (tag, dump.stdout)
            print(f"{tag}: validated predicated DXIL", flush=True)
            if renderer and then is not None:
                correct = draw(resource, reference(then, inactive))
                assert correct.returncode == 0, (tag, correct.stdout, correct.stderr)
                if tag == "clause":
                    print(correct.stdout, end="")
                wrong = draw(resource, reference(then, then(3)))
                assert wrong.returncode == 1 and "(0,0)" in wrong.stderr and "mismatch" in wrong.stderr and \
                    "6 of 16 pixels differ" in wrong.stderr, (tag, wrong.stdout, wrong.stderr)
                print(f"{tag}: 16 pixels matched, inactive-lane mutation differed on 6", flush=True)

        if backend == "controls":
            for tag, blob, reason in refusals():
                guest.write_bytes(blob)
                result = run([ir_dump, guest])
                assert result.returncode == 1 and reason in result.stderr, (tag, reason, result.stderr)
                print(f"{tag}: refused ({result.stderr.strip()})", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
