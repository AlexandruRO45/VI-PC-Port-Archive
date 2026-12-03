"""Validate source-built pixel VCC shortcuts and compare every pixel of an 8x2 draw."""

import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, signature
from native_graphics_wqm_check import VERTEX
from native_pixel_cmpx_if_else_check import bits, readfirstlane
from native_pixel_compare_mask_check import cmp_gt, cndmask
from native_scalar_lds_check import scalar, sop1, vmove


VCCZ, VCCNZ, SCC0, SCC1 = 0xBF860000, 0xBF870000, 0xBF840000, 0xBF850000
ZERO, HALF, ONE, TWO = 128, 240, 242, 244
REFUSAL = "graphics scalar condition depends on a varying input"
UNDEFINED = "graphics register undefined on an incoming path:"
DOUBLE = 0x100404F4  # v_mul_f32 v2, 2.0, v2
SCRATCH = 0x100604F4  # v_mul_f32 v3, 2.0, v2
KEEP_CLEAR = cndmask(2, 258, 259, 106)
KEEP_SET = cndmask(2, 259, 258, 106)
SAVE = sop1(0x24, 4, 106)
RESTORE = sop1(4, 126, 4)


def container(code, **kwargs):
    return patched_pixel(len(code), code, input_address=1 << 8,
                         input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                                          (b"OSG1", signature(b"SV_Target", 64))),
                         export=(0xF800180F, 0x02020202), **kwargs)


def shortcut(body, *, limit=3.0, branch=VCCZ, before=(), after=(), **kwargs):
    # v_cmp_lt_f32 vcc, limit, v0 (SV_Position.x)
    return container([vmove(2, HALF), *before, 0x7C0200FF, bits(limit),
                      branch | len(body), *body, *after], **kwargs)


def uniform_alu(branch, limit, *, wqm_scc=False, readfirst=False):
    # s6 = 0.5; v3 = (s6 + vmove(s6)) * 2.0; vcc = (v3 > limit).
    prefix = [sop1(10, 126, 126)] if wqm_scc else []
    prefix += [vmove(2, HALF), sop1(3, 6, HALF), vmove(3, 6),
               0x06060606, 0x100606F4]
    if readfirst:
        prefix += [readfirstlane(7, 3), vmove(3, 7)]
    prefix += [*cmp_gt(106, 259, limit)]
    if wqm_scc:
        prefix += [scalar(15, 4, 106, 126)]  # s_and_b64 s[4:5], vcc, exec
    return container([*prefix, branch | 1, vmove(2, ONE)])


def cancellation(compare, prefix=()):
    # Unguarded live write requires a genuinely uniform condition.
    return container([vmove(2, HALF), *prefix, *compare, VCCZ | 1, vmove(2, ONE)])


def flat_branch():
    # v_interp_mov_f32 v3, p0, attr0.x, then an unguarded VCCZ body.
    code = [vmove(2, HALF), 0xC80E0002, *cmp_gt(106, 259, HALF), VCCZ | 1, vmove(2, ONE)]
    return patched_pixel(len(code), code,
                         attributes=((6, 0, 1, 0, 0, 0, 0, 1),),
                         input_signature=((b"ISG1", signature(b"TEXCOORD", mask=1)),
                                          (b"OSG1", signature(b"SV_Target", 64))),
                         export=(0xF800180F, 0x02020202))


def main(cli, raster, sdk, mode):
    dxc = Path(sdk) / "dxc.exe"
    cases = []
    for name, body, kwargs in (
        ("cndmask", [SCRATCH, *KEEP_CLEAR], {}),
        ("cndmask-wave32", [SCRATCH, *KEEP_CLEAR], {"wave32": True}),
        ("saveexec", [SAVE, SCRATCH, vmove(2, 259), RESTORE], {}),
    ):
        for mask, limit in (("mixed", 3.0), ("all-clear", 9.0), ("all-set", 0.0)):
            expected = [1.0 if x + 0.5 > limit else 0.5 for x in range(8)]
            cases.append((f"{name}-{mask}", shortcut(body, limit=limit, **kwargs), expected))
    for name, branch, wqm in (("vccz", VCCZ, False), ("vccnz", VCCNZ, False),
                               ("wqm-scc0", SCC0, True), ("wqm-scc1", SCC1, True)):
        for limit, take in ((HALF, True), (TWO, False)):
            run_body = take if branch in (VCCZ, SCC0) else not take
            cases.append((f"uniform-{name}-{limit}", uniform_alu(branch, limit, wqm_scc=wqm),
                          [1.0 if run_body else 0.5] * 8))
    cases += [
        ("uniform-readfirstlane", uniform_alu(VCCZ, HALF, readfirst=True), [1.0] * 8),
        ("and-zero", cancellation(cmp_gt(106, HALF, 259), [0x36060080]), [1.0] * 8),
        ("integer-self-compare", cancellation([0xD4C2006A, 256 | (256 << 9)]), [1.0] * 8),
        ("wqm-intersect-compare-with-exec",
         container([sop1(10, 126, 126), vmove(2, HALF), *cmp_gt(4, 256, 244),
                    scalar(15, 106, 126, 4), VCCZ | 3, SCRATCH, *KEEP_CLEAR]),
         [0.5] * 2 + [1.0] * 6),
    ]
    refusals = [
        ("unguarded live write", shortcut([DOUBLE]), REFUSAL),
        ("wrong cndmask polarity", shortcut([SCRATCH, *KEEP_SET]), REFUSAL),
        # In a mixed wave VCCNZ skips both lanes, even the one with VCC clear.
        ("varying vccnz with inverted cndmask", shortcut([SCRATCH, *KEEP_SET], branch=VCCNZ), REFUSAL),
        ("scratch VGPR read", shortcut([SCRATCH, *KEEP_CLEAR], before=[vmove(3, TWO)],
                                       after=[vmove(2, 259)]), f"{UNDEFINED} 259"),
        ("scratch SGPR read", shortcut([sop1(3, 6, TWO), SCRATCH, *KEEP_CLEAR],
                                       before=[sop1(3, 6, ONE)], after=[vmove(2, 6)]), f"{UNDEFINED} 6"),
        ("scratch SGPR dead", shortcut([sop1(3, 6, TWO), SCRATCH, *KEEP_CLEAR],
                                       before=[sop1(3, 6, ONE)]), None),
        ("saved EXEC pair read", shortcut([SAVE, DOUBLE, RESTORE], before=[sop1(3, 4, ONE)],
                                          after=[vmove(2, 4)]), f"{UNDEFINED} 4"),
        ("SAVEEXEC SCC read", shortcut([SAVE, DOUBLE, RESTORE], before=[sop1(3, 6, ZERO), 0xBF060680],
                                       after=[SCC0 | 1, vmove(2, HALF)]), f"{UNDEFINED} 128"),
        ("wrong restore", shortcut([SAVE, DOUBLE, sop1(4, 126, 6)]), REFUSAL),
        ("join retains varying control", shortcut([SAVE, vmove(2, ONE), RESTORE],
                                                  after=[*cmp_gt(106, 258, HALF), VCCZ | 1, vmove(2, TWO)]),
         REFUSAL),
        ("overwritten VCC", shortcut([SCRATCH, *cmp_gt(106, 256, ONE), *KEEP_CLEAR]), REFUSAL),
        ("clobbered kept value", shortcut([DOUBLE, SCRATCH, *KEEP_CLEAR]), REFUSAL),
        ("export", shortcut([0xF800000F, 0x02020202, SCRATCH, *KEEP_CLEAR]), REFUSAL),
        ("store", shortcut([0xE0701000, 0x80000405, SCRATCH, *KEEP_CLEAR]), REFUSAL),
        ("implicit LOD", shortcut([0xF0800108, 0x00280200, SCRATCH, *KEEP_CLEAR]), REFUSAL),
        ("DPP", shortcut([0x7E0602FA, 0xFF00B100, *KEEP_CLEAR]), REFUSAL),
        ("branch leaving body", shortcut([SCC0 | 1, SCRATCH, *KEEP_CLEAR]), REFUSAL),
        ("branch entering body", shortcut([SCRATCH, *KEEP_CLEAR],
                                          before=[0xBF068080, SCC0 | 3]), REFUSAL),
        ("floating self-compare may see NaN", cancellation([0xD402006A, 256 | (256 << 9)]), REFUSAL),
        ("flat attribute can vary across primitives", flat_branch(), REFUSAL),
        ("varying readfirstlane", container([readfirstlane(7, 0), vmove(2, 7)]),
         "graphics readfirstlane requires a wave-uniform reaching value"),
    ]

    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        source, vs, ps = work / "guest", work / "vs.cso", work / "ps.cso"

        def compile_guest(blob):
            source.write_bytes(blob)
            ps.unlink(missing_ok=True)
            return subprocess.run([cli, sdk, work / "cache", "gfx1013-container-ps", source, ps],
                                  capture_output=True, text=True)

        for label, blob, reason in refusals:
            result = compile_guest(blob)
            if reason:
                assert result.returncode and reason in result.stderr and not ps.exists(), (
                    label, result.stdout, result.stderr)
            else:
                assert result.returncode == 0, (label, result.stdout, result.stderr)
            print(f"control {label}: ok")

        if mode != "controls":
            vertex_source = work / "vs.hlsl"
            vertex_source.write_text(VERTEX["full"])
            subprocess.run([dxc, "-T", "vs_6_6", "-Fo", vs, vertex_source], check=True)
        expected_path = work / "expected.bin"

        def draw(row):
            expected_path.write_bytes(b"".join(struct.pack("<4f", *([value] * 4)) for value in row * 2))
            return subprocess.run([raster, mode, "--startup-pixel-words", vs, ps, "8", "2", expected_path],
                                  capture_output=True, text=True)

        for index, (label, blob, expected) in enumerate(cases):
            result = compile_guest(blob)
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            dump = subprocess.check_output([dxc, "-dumpbin", ps], text=True)
            assert "@dx.op.storeOutput" in dump and "@dx.op.wave" not in dump, (label, dump)
            if mode != "controls":
                result = draw(expected)
                if index == 0 or result.returncode:
                    print(result.stdout, end="")
                if result.returncode == 77:
                    print(result.stderr, end="")
                    sys.exit(77)
                assert result.returncode == 0, (label, result.stdout, result.stderr)
                wrong = draw([1.5 - value for value in expected])
                assert wrong.returncode == 1 and "pixel mismatch (0,0)" in wrong.stderr, (
                    label, wrong.stdout, wrong.stderr)
            print(f"{label}: ok" + (" (opposite reference mismatched)" if mode != "controls" else ""))


if __name__ == "__main__":
    main(*sys.argv[1:])
