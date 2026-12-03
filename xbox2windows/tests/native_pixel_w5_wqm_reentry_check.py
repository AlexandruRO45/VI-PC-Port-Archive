"""Synthetic gfx1013 pixel EXECZ arms with a whole-quad restore at the join."""
import re
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, signature
from native_graphics_wqm_check import VERTEX
from native_pixel_cmpx_if_else_check import bits, execz
from native_scalar_lds_check import sop1, vmove

REFUSAL = "graphics branch on a wave mask"
ARM = (vmove(0, 242),)                           # v0 = 1.0
QUAD = (vmove(2, 250), 0xFF04B100)               # v2 = v0 from horizontal peer
TABLE = (0xBE810380, 0xF40C0800, 0xFA000000,      # texture descriptor s[32:39]
         0xBE840380, 0xBE8503FF, 0x00FFF000, 0xBE8603FF, 0x04000000, 0xBE870380,
         0xF4080A00, 0xFA000020)                  # buffer descriptor s[40:43]
LOAD = (0xF4200794, 0xFA000000, 0xBF8C0070)      # s_buffer_load_dword s30, s[40:43], 0
ADD = 0x801E801E                                # s_add_u32 s30, s30, 0
SAMPLE = (0xF0800108, 0x00280300)                # image_sample v3, v[0:1], s[32:39], s[4:7]
SAMPLE_LZ = (0xF09C0108, 0x00280300)


def program(*, mode="pre", mask="cmpx", join="direct", limit=3.0, arm=ARM, otherwise=None,
            wave32=False, parent=12, before=(), prefix=(), after=(), observer=QUAD, table=False,
            terminal=True, kill=False):
    mov, wqm = (3, 9) if wave32 else (4, 10)
    entry = 12
    code = [*prefix]
    if mode in ("pre", "post-entry") and (mask != "saveexec" or mode == "post-entry"):
        code.append(sop1(mov, entry, 126))
    if mode != "pre":
        code.append(sop1(wqm, 126, 126))
        if mode == "post" and mask != "saveexec":
            code.append(sop1(mov, parent, 126))
    code += before
    code += [0x7C2200FF if mask == "cmpx" else 0x7C0200FF, bits(limit)]
    if mask == "saveexec":
        code.append(sop1(60 if wave32 else 36, 14 if mode == "post-entry" else parent, 106))
    if mask == "and":
        code.append(0x877E6A7E if wave32 else 0x87FE6A7E)  # s_and exec, exec, vcc
    code += [execz(len(arm)), *arm]
    if otherwise is not None:
        code += [(0x8A7E7E00 if wave32 else 0x8AFE7E00) | parent, execz(len(otherwise)), *otherwise]
    if join == "move-first":
        code += [sop1(mov, 126, parent), sop1(wqm, 126, 126)]
    elif join == "temp":
        code += [sop1(wqm, 16, parent), sop1(mov, 126, 16)]
    elif join == "half":
        code.append(sop1(9, 126, parent))
    elif join == "self":
        code.append(sop1(wqm, 126, 126))
    elif join == "literal":
        code.append(sop1(wqm, 126, 193))           # WQM(-1) cannot prove pixel coverage
    else:
        code.append(sop1(wqm, 126, parent))
    code += [*after, *observer]
    if terminal and mode != "post":
        code.append((0x87FE007E | entry << 8) if terminal == "and" else sop1(mov, 126, entry))
    tail = ()
    if kill:
        # A preceding discard narrows EXEC and skips the entire shader body
        # for an empty wave. A later WQM cannot restore the discarded lanes.
        code = [0x7C2200FF, bits(2.0), execz(len(code) + 3), *code]
        tail = (0xF8001890, 0x80808080, 0xBF810000)
    return container(code, wave32=wave32, table=table, sample=observer == SAMPLE, tail=tail)


def container(code, *, wave32=False, table=False, sample=False, tail=()):
    return patched_pixel(len(code), code, table=table, wave32=wave32, input_address=3 << 8,
                         input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                                          (b"OSG1", signature(b"SV_Target", 64))),
                         export=(0xF800180F, 0x03030000 if sample else 0x02020000), tail=tail)


def controls(compile_guest, source, ps, dxc, dump):
    accept = (
        ("post-cmpx-wqm", dict(mode="post")),
        ("post-cmpx-entry", dict(mode="post-entry")),
        ("post-saveexec-wqm", dict(mode="post", mask="saveexec")),
        ("post-saveexec-entry", dict(mode="post-entry", mask="saveexec")),
        ("post-saveexec-load-add", dict(mode="post", mask="saveexec", prefix=TABLE, table=True,
                                      arm=(*LOAD, ADD, vmove(0, 30)))),
        ("post-and-entry", dict(mode="post-entry", mask="and")),
        ("post-two-arms", dict(mode="post", otherwise=(vmove(0, 244),))),
        ("post-explicit-lod", dict(mode="post-entry", prefix=TABLE, table=True,
                                  arm=(*SAMPLE_LZ, vmove(0, 259)))),
        ("post-load-add-implicit-lod", dict(mode="post-entry", prefix=TABLE, table=True,
                                           arm=(*LOAD, ADD, vmove(0, 30)), observer=SAMPLE)),
        ("pre-cmpx", dict()),
        ("pre-saveexec", dict(mask="saveexec")),
        ("pre-and", dict(mask="and")),
        ("pre-terminal-intersection", dict(terminal="and")),
        ("pre-two-arms", dict(otherwise=(vmove(0, 244),))),
        ("pre-move-first", dict(join="move-first")),
        ("pre-temp", dict(join="temp")),
        ("pre-implicit-lod", dict(mask="saveexec", prefix=TABLE, table=True, observer=SAMPLE)),
        ("wave32-cmpx", dict(wave32=True)),
        ("wave32-saveexec", dict(wave32=True, mask="saveexec")),
    )
    for label, options in accept:
        result = compile_guest(program(**options))
        assert result.returncode == 0, (label, result.stdout, result.stderr)
        validated = subprocess.check_output([dxc, "-dumpbin", ps], text=True)
        ir = subprocess.check_output([dump, source], text=True)
        for output in (validated, ir):
            assert "br i1" in output and "phi " in output and "@dx.op.wave" not in output, (label, output)
            observer = "@dx.op.sample.f32" if options.get("observer") == SAMPLE else "@dx.op.quadOp.i32"
            assert output.index(observer) > output.index("phi "), (label, output)
        if options.get("mode", "pre") == "pre":
            coverage = re.search(r"(%\w+) = call i1 @dx.op.isHelperLane.i1[^\n]*\n"
                                 r"\s*(%\w+) = xor i1 \1, true", ir)
            assert coverage and re.search(rf"and i1 {coverage[2]}, %\w+", ir), (label, ir)
        else:
            assert "@dx.op.isHelperLane" not in ir, (label, ir)
        if "load-add" in label:
            assert "@dx.op.rawBufferLoad.i32" in ir and "add i32" in ir, ir
        if label == "post-explicit-lod":
            assert "@dx.op.sampleLevel.f32" in ir, ir
        print(f"accepted: {label}")

    refused = (
        ("wqm-of-narrowed-exec", dict(join="self"), REFUSAL),
        ("unproven-source", dict(parent=16), REFUSAL),
        ("literal-source", dict(join="literal"), REFUSAL),
        ("clobbered-save-before-mask", dict(before=(sop1(3, 13, 128),)), REFUSAL),
        ("clobbered-low-half-in-arm", dict(arm=(sop1(3, 12, 128), *ARM)), REFUSAL),
        ("clobbered-high-half-in-arm", dict(arm=(sop1(3, 13, 128), *ARM)), REFUSAL),
        ("clobbered-saveexec-pair", dict(mask="saveexec", arm=(sop1(3, 13, 128), *ARM)), REFUSAL),
        ("clobbered-save-in-else", dict(otherwise=(sop1(3, 12, 128),)), REFUSAL),
        ("arm-sgpr-escapes", dict(before=(sop1(3, 20, 244),), arm=(sop1(3, 20, 242), *ARM),
                                 after=(vmove(0, 20),)), "graphics register undefined on an incoming path: 20"),
        ("else-reads-then-sgpr", dict(before=(sop1(3, 20, 244),), arm=(sop1(3, 20, 242), *ARM),
                                     otherwise=(vmove(0, 20),)), "graphics register undefined on an incoming path: 20"),
        ("scc-read-after-wqm", dict(after=(vmove(0, 253),)),
         "graphics register undefined on an incoming path: 128"),
        ("external-entry-to-arm", dict(before=(0xBF840003,)), REFUSAL),
        ("external-entry-to-second-restore", dict(join="move-first", before=(0xBF840005,)), REFUSAL),
        ("branch-bypasses-join", dict(before=(0xBF840005,)), REFUSAL),
        ("implicit-lod-inside-arm", dict(prefix=TABLE, table=True, arm=SAMPLE), REFUSAL),
        ("dpp-inside-arm", dict(arm=QUAD), REFUSAL),
        ("store-inside-arm", dict(prefix=TABLE, table=True, arm=(0xF0200108, 0x00020300)), REFUSAL),
        ("scalar-store-inside-arm", dict(prefix=TABLE, table=True, arm=(0xF4600794, 0xFA000000)),
         "unsupported scalar memory addressing"),
        ("atomic-inside-arm", dict(arm=(0xE0C80000, 0x80000300)), REFUSAL),
        ("b32-on-wave64", dict(join="half"), REFUSAL),
        ("reentry-after-discard", dict(kill=True), REFUSAL),
        ("post-exact-else-parent", dict(mode="post-entry", otherwise=ARM),
         "WQM arm requires an unfiltered pixel entry"),
        ("pre-helper-vgpr-overwrite", dict(before=(vmove(0, 244),)), "requires unchanged helper VGPRs"),
    )
    for label, options, reason in refused:
        result = compile_guest(program(**options))
        assert result.returncode and reason in result.stderr and not ps.exists(), (label, result.stdout, result.stderr)
        print(f"refused: {label}")
    print(f"{len(accept)} accepted controls and {len(refused)} refusals")


def draws(compile_guest, work, ps, dxc, raster, backend):
    vs = {}
    for shape in ("full", "diagonal"):
        hlsl = work / f"{shape}.hlsl"
        hlsl.write_text(VERTEX[shape], encoding="ascii")
        vs[shape] = work / f"{shape}.cso"
        subprocess.run([dxc, "-T", "vs_6_6", "-Fo", vs[shape], hlsl], check=True)

    expected = work / "expected.bin"

    def reference(shape, mode, limit):
        def covered(x, y):
            return shape == "full" or x + y + 1.0 < 5.5

        def value(x, y):
            return 1.0 if x + 0.5 > limit and (mode == "post" or covered(x, y)) else x + 0.5

        return [((value(x, y),) * 2 + (value(x ^ 1, y),) * 2) if covered(x, y) else (-1.0,) * 4
                for y in range(2) for x in range(8)]

    for mode, mask in (("pre", "cmpx"), ("post", "saveexec")):
        for label, shape, limit, wrong_mode, wrong_limit in (
            ("mixed", "full", 3.0, mode, -100.0),
            ("all", "full", -100.0, mode, 100.0),
            ("none", "full", 100.0, mode, -100.0),
            ("helper-edge", "diagonal", 5.0, "post" if mode == "pre" else "pre", 5.0),
        ):
            result = compile_guest(program(mode=mode, mask=mask, limit=limit))
            assert result.returncode == 0, (mode, label, result.stdout, result.stderr)
            for negative, pixels in enumerate((reference(shape, mode, limit),
                                               reference(shape, wrong_mode, wrong_limit))):
                expected.write_bytes(b"".join(struct.pack("<4f", *pixel) for pixel in pixels))
                result = subprocess.run([raster, backend, "--startup-pixel-words", vs[shape], ps, "8", "2", expected],
                                        capture_output=True, text=True)
                if result.returncode == 77:
                    print(result.stdout, result.stderr)
                    sys.exit(77)
                if negative:
                    assert result.returncode and "pixel mismatch" in result.stderr, (mode, label, result)
                else:
                    assert result.returncode == 0, (mode, label, result.stdout, result.stderr)
                    print(f"{mode} {label}: {result.stdout.strip()}")
    print("8 exact 8x2 draws and 8 wrong-reference controls")


def main(cli, dump, raster, sdk, mode):
    with TemporaryDirectory(prefix="w5-", dir=Path(cli).resolve().parent) as folder:
        work = Path(folder)
        source, ps = work / "input.cdx", work / "pixel.cso"
        dxc = Path(sdk) / "dxc.exe"

        def compile_guest(blob):
            source.write_bytes(blob)
            ps.unlink(missing_ok=True)
            return subprocess.run([cli, sdk, work / "cache", "gfx1013-container-ps", source, ps],
                                  capture_output=True, text=True)

        if mode == "controls":
            controls(compile_guest, source, ps, dxc, dump)
        else:
            draws(compile_guest, work, ps, dxc, raster, mode)


if __name__ == "__main__":
    main(*sys.argv[1:])
