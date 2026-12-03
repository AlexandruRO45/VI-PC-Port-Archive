"""Compile and draw source-built wave64 CMPX arms with read-only work and local EXEC masks."""
import re
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, publish, signature, vertex
from native_graphics_wqm_check import VERTEX
from native_indexed_pixel_texture_check import NONUNIFORM_SPAN
from native_pixel_cmpx_if_else_check import ELSE_MASK, HALF, ONE, REFUSAL, RESTORE, SAVE, TWO, bits, execz, readfirstlane
from native_scalar_lds_check import scalar, sop1, vmove


LIMIT = 3.0
THEN, ELSE = (vmove(2, ONE),), (vmove(2, HALF),)
OR_RESTORE = scalar(0x11, 126, 126, 4)
CSELECT = scalar(0x0a, 7, ONE, HALF)
WAIT = 0xbf8c0000  # s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
TABLE = (sop1(3, 1, 128),)  # zero the high half of the root table address
SAMPLER = (sop1(3, 12, 255), 0x08001012, sop1(3, 13, 255), 0x00fff000,
           sop1(3, 14, 255), 0x04000000, sop1(3, 15, 128))


def cmpx(limit):
    return 0x7c2200ff, bits(limit)  # v_cmpx_lt_f32 limit, v0


def compare_vcc(limit):
    return 0x7c0200ff, bits(limit)  # v_cmp_lt_f32 vcc, limit, v0


def pixel(then, otherwise, *, limit=LIMIT, before=(), after=(), restore=RESTORE, skip_else=True,
          table=False, uint=False, entry_arm=None):
    seq = [vmove(2, TWO), *before, SAVE, *cmpx(limit), execz(len(then))]
    then_start = len(seq)
    seq += [*then, ELSE_MASK]
    if skip_else:
        seq += [execz(len(otherwise))]
    else_start = len(seq)
    seq += [*otherwise, restore, *after]
    if entry_arm is not None:
        seq.insert(0, 0xbf840000 | (then_start if entry_arm == "then" else else_start))
    return patched_pixel(len(seq), seq, table=table, input_address=1 << 8,
                         input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                                          (b"OSG1", signature(b"SV_Target", 64, component=1 if uint else 3))),
                         export=(0xf800180f, 0x02020202))


def salu(seed):
    # s6 = (seed + 1) << 23. Recompute SCC locally before selecting s6.
    return (0xb0060000 | seed, scalar(0, 6, 6, 129), scalar(0x1e, 6, 6, 151),
            0xbf060606, scalar(0x0a, 7, 6, TWO), vmove(2, 7))


def smem(op, dst, base, offset=0):
    return 0xf4000000 | op << 18 | dst << 6 | base // 2, 0xfa000000 | offset


def image(op, *, addr=8, mask=1):
    return 0xf0000008 | op << 18 | mask << 8, 0x00640200 | addr


def buffer(word):
    return word, 0x80040208  # vdata v2, vaddr v8, resource s[16:19], offset 0


def texture(x):
    return (vmove(8, 128 + x), vmove(9, 128), vmove(10, 129), *smem(3, 16, 0), WAIT, *image(1), WAIT)


def saveexec(body, pair=22):
    return (sop1(0x24, pair, 106), *body, sop1(4, 126, pair))


def inner_cmpx(limit, body, pair=24):
    return (sop1(4, pair, 126), *cmpx(limit), *body, sop1(4, 126, pair))


def masked_ifelse():
    # SAVE, two-word CMPX, THEN skip, inversion, ELSE skip and inner restore.
    inner_words = 7 + len(THEN) + len(ELSE)
    return pixel(THEN, ELSE, before=(*compare_vcc(1.0), sop1(0x24, 22, 106), execz(inner_words)),
                 after=(sop1(4, 126, 22),))


def check_waterfall_replay(work, cli, sdk, dxc):
    # The column's low bit selects a table slot, and the arm's v2 selects the texel.
    loop = [0x7e060f00, 0x36060681, 0x7e100f02, vmove(9, 128),
            sop1(4, 52, 126), sop1(4, 54, 126)]
    head = len(loop)
    loop += [0x7e640503, 0x7da40632, 0x8f328532,  # read key, compare EXEC, shift to bytes
             0xf40c0400, 50 << 25, *image(0), 0xbeb63a36]
    loop.append(0xbf850000 | ((head - len(loop) - 1) & 0xffff))
    loop.append(sop1(4, 126, 52))

    root_source, root = work / "waterfall-root.hlsl", work / "waterfall.root"
    root_source.write_text('#define RS "DescriptorTable(SRV(t0, numDescriptors=2))"\n', encoding="ascii")
    subprocess.run([dxc, "-T", "rootsig_1_1", "-E", "RS", "-Fo", root, root_source], check=True)
    output = work / "waterfall-objects"
    for escape in (False, True):
        name = "waterfall-descriptor-escapes" if escape else "waterfall-after-cmpx-join"
        before = (*TABLE, *smem(3, 16, 0), WAIT) if escape else TABLE
        after = (*loop, *image(0)) if escape else loop
        request = work / name
        key = publish(request, vertex(), pixel(THEN, ELSE, before=before, after=after, table=True),
                      root.read_bytes())
        result = subprocess.run([cli, sdk, work / "cache", "gfx1013-container-pair",
                                 "--requests", request, output], capture_output=True, text=True)
        ps = output / f"{key}.ps.cso"
        if escape:
            # A descriptor loaded before the waterfall also dies when the loop overwrites it.
            assert result.returncode and not ps.exists(), (name, result.stdout, result.stderr)
            assert "direct image opcode or descriptor modifiers" in result.stderr, (name, result.stderr)
            print(f"refused {name}")
        else:
            assert result.returncode == 0 and ps.exists(), (name, result.stdout, result.stderr)
            dump = subprocess.check_output([dxc, "-dumpbin", ps], text=True)
            assert "phi " in dump and dump.count("br i1") >= 2, (name, dump)
            spans = NONUNIFORM_SPAN.findall(dump)
            assert len(spans) == 1 and int(spans[0][1]) - int(spans[0][0]) == 1, (name, dump)
            assert dump.count("call %dx.types.ResRet.f32 @dx.op.textureLoad.f32") == 1, (name, dump)
            print(f"translated {name}")


def controls(accepted, refused):
    accepted("salu", pixel(salu(126), salu(125)))
    # Smoke every remaining allowed scalar opcode using ordinary registers and constants.
    rest = tuple(scalar(op, 8, 8, 129) for op in (1, 0xe, 0x10, 0x12, 0x20, 0x22, 0x26, 0x27, 0x28))
    accepted("remaining-salu", pixel((*salu(126), sop1(3, 8, ONE), *rest, vmove(2, 8)), ELSE))
    accepted("smem-descriptor-and-buffer", pixel(
        (*smem(2, 16, 0), WAIT, *smem(8, 6, 16), WAIT, vmove(2, 6)), ELSE,
        before=TABLE, table=True), "rawBufferLoad")
    for label, instruction, intrinsic in (
        ("buffer-dword", 0xe0301000, "rawBufferLoad"),
        ("buffer-format", 0xe0002000, "bufferLoad"),
    ):
        accepted(label, pixel(THEN, (*smem(2, 16, 0), WAIT, *buffer(instruction), WAIT),
                              before=(*TABLE, vmove(8, 128)), table=True), intrinsic)
    accepted("texture-mip", pixel(texture(0), texture(2), before=TABLE, table=True), "textureLoad")
    # v8..v13 hold all explicit address words, including gradients and reference.
    texture_setup = (*TABLE, *SAMPLER, *smem(3, 16, 0), WAIT, *(vmove(r, ONE) for r in range(8, 14)))
    for op, label, intrinsic in (
        (0, "image-load", "textureLoad"), (0x0e, "image-resinfo", "getDimensions"),
        (0x22, "sample-gradient", "sampleGrad"), (0x24, "sample-level", "sampleLevel"),
        (0x27, "sample-zero-lod", "sampleLevel"), (0x2f, "sample-compare-zero-lod", "sampleCmpLevelZero"),
        (0x47, "gather-zero-lod", "textureGather"), (0x4f, "gather-compare-zero-lod", "textureGatherCmp"),
    ):
        accepted(label, pixel(THEN, (*image(op), WAIT), before=texture_setup, table=True), intrinsic)
    accepted("or-restore", pixel(salu(126), ELSE, restore=OR_RESTORE))
    accepted("direct-else", pixel(THEN, salu(125), skip_else=False), branches=1)
    accepted("nested-saveexec-then", pixel((*THEN, *compare_vcc(5.0), *saveexec((vmove(2, TWO),))), ELSE),
             branches=3)
    accepted("nested-saveexec-else", pixel(THEN, (*ELSE, *compare_vcc(1.0), *saveexec((vmove(2, TWO),))),
                                          skip_else=False), branches=2)
    accepted("nested-cmpx", pixel(THEN, (*ELSE, *inner_cmpx(1.0, (vmove(2, TWO),)))), branches=3)
    accepted("nested-readonly", pixel((*THEN, *inner_cmpx(5.0, texture(0))), texture(2),
                                      before=TABLE, table=True), "textureLoad", branches=3)
    accepted("cmpx-ifelse-inside-saveexec", masked_ifelse(), branches=3)
    accepted("nested-stack", pixel((*THEN, *inner_cmpx(4.0, inner_cmpx(5.0, (vmove(2, TWO),), pair=26))), ELSE,
                                   skip_else=False), branches=3)
    # Preinitialize s6 to catch use of its stale incoming value at a boundary.
    defined = (sop1(3, 6, TWO),)
    undefined = "graphics register undefined on an incoming path: "
    for label, then, otherwise, after in (
        ("then-scalar-in-else", salu(126), (vmove(2, 6),), ()),
        ("then-scalar-after-join", salu(126), ELSE, (vmove(2, 6),)),
        ("else-scalar-after-join", THEN, salu(125), (vmove(2, 6),)),
        ("then-scc-in-else", salu(126), (CSELECT, *ELSE), ()),
        ("else-scc-after-join", THEN, salu(125), (CSELECT,)),
        ("then-scalar-in-direct-else", salu(126), (vmove(2, 6),), ()),
        ("nested-scalar-escapes", (*inner_cmpx(5.0, salu(126)), vmove(2, 6)), ELSE, ()),
    ):
        reg = 128 if "scc" in label else 6
        refused(label, pixel(then, otherwise, before=defined, after=after, skip_else="direct" not in label),
                undefined + str(reg))
    for label, op, reason in (
        ("saved-parent", (scalar(0, 5, 128, 128),), REFUSAL),
        ("saved-parent-smem", smem(2, 2, 0), REFUSAL),
        ("exec-source", (scalar(0, 6, 126, 128),), REFUSAL),
        ("exec-destination", (scalar(0, 126, 128, 128),), REFUSAL),
        ("m0-destination", (scalar(0, 124, 128, 128),), REFUSAL),
        ("vcc-destination", (scalar(0, 106, 128, 128),), REFUSAL),
        ("implicit-sample", image(0x20), REFUSAL),
        ("implicit-bias", image(0x25), REFUSAL),
        ("implicit-compare", image(0x28), REFUSAL),
        ("implicit-gather", image(0x40), REFUSAL),
        ("implicit-lod-query", image(0x60), REFUSAL),
        ("image-store", image(8, mask=15), REFUSAL),
        ("image-atomic", image(0x11), REFUSAL),
        ("buffer-store", buffer(0xe0701000), REFUSAL),
        ("buffer-atomic", buffer(0xe0c81000), REFUSAL),
        ("dpp", (0x060000fa, 0xff0c0000), REFUSAL),
        ("lds", (0xd8d80000, 0x02000008), REFUSAL),
        ("varying-readfirstlane", (readfirstlane(6, 0),), "graphics readfirstlane requires a wave-uniform reaching value"),
    ):
        refused(label + "-then", pixel((*op, *THEN), ELSE), reason)
        refused(label + "-else", pixel(THEN, (*op, *ELSE)), reason)
    for arm in ("then", "else"):
        refused("external-branch-" + arm, pixel(THEN, ELSE, entry_arm=arm))
    refused("cross-arm-jump", pixel((*THEN, 0xbf820001), ELSE, skip_else=False))
    refused("wrong-or-pair", pixel(salu(126), ELSE, restore=scalar(0x11, 126, 126, 6)))
    refused("unclosed-inner", pixel((*THEN, *saveexec((vmove(2, TWO),))[:-1]), ELSE))
    refused("inner-crosses-else", pixel((*THEN, *saveexec((vmove(2, TWO),))[:-1]),
                                       (sop1(4, 126, 22), *ELSE)))
    refused("nested-clobbers-parent", pixel((*THEN, *saveexec((vmove(2, TWO),), pair=4)), ELSE))
    refused("nested-clobbers-inner", pixel(THEN, (*ELSE, *inner_cmpx(1.0, (sop1(3, 25, ONE),)))),
            "masked graphics arm overwrites its saved EXEC")
    refused("vcc-escapes", pixel((*compare_vcc(5.0), *THEN), ELSE, after=(0x020404f0,)), undefined + "106")
    # Both arms recreate the same table identity. Even an identical descriptor must expire.
    load = (*smem(3, 16, 0), WAIT)
    refused("descriptor-escapes", pixel((*load, *THEN), (*load, *ELSE), before=(*TABLE, *load),
                                       after=(vmove(8, 128), vmove(9, 128), *image(0)), table=True),
            "direct image opcode or descriptor modifiers")


def draws(draw):
    def one(_):
        return bits(1.0)

    def half(_):
        return bits(0.5)

    def nested_then(x):
        return bits(2.0) if x > 5.0 else one(x)

    def nested_else(x):
        return bits(2.0) if x > 1.0 else half(x)

    for label, limit in (("mixed", LIMIT), ("all-then", -100.0), ("all-else", 100.0)):
        draw(label, pixel(THEN, ELSE, limit=limit), one, half, limit=limit)
    draw("salu", pixel(salu(126), salu(125)), one, half)
    draw("direct-else", pixel(THEN, salu(125), skip_else=False), one, half)
    draw("or-restore", pixel(salu(126), ELSE, restore=OR_RESTORE), one, half)
    draw("inner-saveexec-then", pixel((*THEN, *compare_vcc(5.0), *saveexec((vmove(2, TWO),))), ELSE), nested_then, half)
    draw("inner-saveexec-else", pixel(THEN, (*ELSE, *compare_vcc(1.0), *saveexec((vmove(2, TWO),))),
                                      skip_else=False), one, nested_else)
    draw("cmpx-ifelse-inside-saveexec", masked_ifelse(), one, lambda x: bits(2.0) if x < 1.0 else half(x))
    draw("inner-cmpx", pixel(THEN, (*ELSE, *inner_cmpx(1.0, (vmove(2, TWO),)))), one, nested_else)
    # The readback fixture's mip 1 texels (0,0) and (2,0), red channel.
    draw("texture-mip", pixel(texture(0), texture(2), before=TABLE, table=True, uint=True),
         lambda _: 0x3f803000, lambda _: 0x44006000, texture_draw=True)


def main(cli, raster, sdk, ir_dump, backend):
    dxc = Path(sdk) / "dxc.exe"
    with TemporaryDirectory(dir=Path(cli).resolve().parent) as tmp:
        work = Path(tmp)
        source, ps, expected = (work / name for name in ("pixel.guest", "pixel.cso", "expected.bin"))

        def compile_guest(blob):
            ps.unlink(missing_ok=True)
            source.write_bytes(blob)
            return subprocess.run([cli, sdk, work / "cache", "gfx1013-container-ps", source, ps],
                                  capture_output=True, text=True)

        if backend == "controls":
            counts = [0, 0]

            def accepted(label, blob, intrinsic=None, branches=2):
                result = compile_guest(blob)
                assert result.returncode == 0, (label, result.stdout, result.stderr)
                dxil = subprocess.check_output([dxc, "-dumpbin", ps], text=True)
                ir = subprocess.check_output([ir_dump, source], text=True)
                for module in (ir, dxil):
                    assert module.count("br i1") >= branches and "phi " in module, (label, module)
                    assert "@dx.op.wave" not in module and "@dx.op.deriv" not in module, label
                    if intrinsic:
                        assert "@dx.op." + intrinsic in module, (label, intrinsic, module)
                counts[0] += 1
                print(f"translated {label}")

            def refused(label, blob, reason=REFUSAL):
                result = compile_guest(blob)
                assert result.returncode and not ps.exists() and reason in result.stderr, (label, result.stderr)
                raw = subprocess.run([ir_dump, source], capture_output=True, text=True)
                assert raw.returncode and reason in raw.stderr and not raw.stdout, (label, raw.stderr)
                counts[1] += 1
                print(f"refused {label}")

            controls(accepted, refused)
            check_waterfall_replay(work, cli, sdk, dxc)
            print(f"{counts[0]} accepted DXIL modules and {counts[1]} strict refusals")
            return

        vs, hlsl = work / "vertex.cso", work / "vertex.hlsl"
        hlsl.write_text(VERTEX["full"])
        subprocess.run([dxc, "-T", "vs_6_6", "-Fo", vs, hlsl], check=True)
        counts = [0, 0]

        def draw(label, blob, then, otherwise, *, limit=LIMIT, texture_draw=False):
            result = compile_guest(blob)
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            args = (["--startup-image-load-d16", "rgba32f", vs, ps, expected] if texture_draw else
                    ["--startup-pixel-words", vs, ps, "8", "2", expected])

            def run(pixels):
                expected.write_bytes(b"".join(struct.pack("<4I", *([pixel] * 4)) for pixel in pixels))
                result = subprocess.run([raster, backend, *args], capture_output=True, text=True)
                if result.returncode == 77:
                    print(result.stdout, result.stderr)
                    sys.exit(77)
                return result

            xs = [x + 0.5 for _ in range(2) for x in range(8)]
            pixels = [then(x) if x > limit else otherwise(x) for x in xs]
            result = run(pixels)
            assert result.returncode == 0 and ("all 16 pixels" in result.stdout), (label, result.stdout, result.stderr)
            if not counts[0]:
                print(result.stdout.strip())
            counts[0] += 1
            mutants = {
                "all-then": [then(x) for x in xs],
                "all-else": [otherwise(x) for x in xs],
            }
            if min(xs) <= limit < max(xs):
                mutants["swapped"] = [otherwise(x) if x > limit else then(x) for x in xs]
            checked = 0
            for name, wrong in mutants.items():
                mismatches = [i for i, (want, got) in enumerate(zip(wrong, pixels)) if want != got]
                if not mismatches:  # The corresponding arm already covers the full target.
                    assert name == label
                    continue
                first = mismatches[0]
                result = run(wrong)
                coord = rf"\({first % 8},{first // 8}\)"
                assert result.returncode == 1 and re.search(rf"pixel (mismatch {coord}|{coord} mismatch)", result.stderr), (
                    label, name, result.stdout, result.stderr)
                assert f"{len(mismatches)} of 16 pixels differ" in result.stderr, (label, name, result.stderr)
                counts[1] += 1
                checked += 1
            print(f"draw {label}: 16 pixels matched, {checked} mismatch controls")

        draws(draw)
        print(f"{counts[0]} exact 8x2 draws and {counts[1]} exact mismatch controls")


if __name__ == "__main__":
    main(*sys.argv[1:])
