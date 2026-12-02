"""Index source-built native containers and replay their raw runtime form."""
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

from native_direct_container_check import patched_pixel, publish, signature, signature_rows, vertex, words
from startup_run_ps1_check import OLDER_CACHE, RUN_PS1, run_case


END = 0xbf810000
EMBEDDED_ID = [0xd5800000, 255, 17, 0xd5800000, 255, 23]


def interpolate(attr, channel, op, dst, src):
    return 0xc8000000 | dst << 18 | op << 16 | attr << 10 | channel << 8 | src


def fixed_pixel(program, address, sources, **metadata):
    export = (0xf800180f, sources)
    return (words(*program, *export, END),
            patched_pixel(len(program), program, input_address=address, export=export, **metadata))


def zero_fixed_cases():
    # v2 = 0, v3 = 1. At 0x100/0x300 the entry places float X/XY in v0/v1.
    constants = [0x7e040280, 0x7e0602f2]
    position = ((b"ISG1", signature(b"SV_Position", 1)),)
    for address, sources in ((0, 0x03020203), (2, 0x03020203), (0x100, 0x03020200), (0x300, 0x03020100)):
        yield address, fixed_pixel(constants, address, sources,
                                   input_signature=position if address & 0x300 else ())


def fixed_varying_case(triangle, count, *, raw_variant=False, all_exports=False, producer_mask=15):
    # Send four distinct values through the last allocated PARAM. The exact
    # companions deliberately use TEXCOORD0 for that guest location.
    location = count - 1
    row = min(count, 31)
    vs = [*triangle[:-3], 0x7e280280, 0x7e2a02ff, 0x3e800000, 0x7e2c02f0, 0x7e2e02f2,
          *triangle[-3:-1]]
    for attr in range(count) if all_exports else (location,):
        vs.extend([0xf8000200 | attr << 4 | 15, 0x17161514])
    vs.append(END)
    vertex_signature = signature_rows([(b"SV_Position", 1, 3, 0, 15), (b"TEXCOORD", 0, 3, row, producer_mask)])
    reviewed_vs = vertex(program=vs, extra=((b"OSG1", vertex_signature),), outputs=((6, row, location, 0, 0, 0),))
    program = EMBEDDED_ID.copy()
    for channel in range(4):
        dst = 4 + channel
        program.extend([interpolate(location, channel, 0, dst, 0), interpolate(location, channel, 1, dst, 1)])
    attributes = [(6, row if attr == location else min(attr + 1, 31), 15, attr, 0, 0, 0, 2)
                  for attr in range(count)]
    pixel_signature = ((b"ISG1", signature(b"TEXCOORD", row=row)),)
    raw_ps, reviewed_ps = fixed_pixel(program, 2, 0x07060504, attributes=attributes, input_signature=pixel_signature)
    if raw_variant:
        if all_exports:
            # Preserve one mode per full PARAM. A distinct program still
            # selects the reviewed interface by embedded identifier.
            raw_ps = raw_ps[:24] + words(0xbf800000) + raw_ps[24:]
        else:
            # Read W through flat P0 while X/Y/Z still use center I/J.
            raw_ps = words(*program[:-2], interpolate(location, 3, 2, 7, 2), 0xf800180f, 0x07060504, END)
    return words(*vs), reviewed_vs, raw_ps, reviewed_ps


def fixed_slot57_job(base, name, run, batch, cache, root, raw_vs, reviewed_vs, raw_ps, reviewed_ps, entry,
                     expected=None):
    case = base / name
    case.mkdir()
    library = case / "library"
    library.mkdir()
    (library / "vertex.cdxil").write_bytes(reviewed_vs)
    (library / "pixel.cdxil").write_bytes(reviewed_ps)
    run("--index-graphics-interfaces", library, cache)
    requests, output = case / "requests", case / "output"
    stem = publish(requests, raw_ps, raw_vs, root, slot57_inputs=entry)
    batch(requests, output, expected=expected)
    for suffix in (".vs.cso", ".ps.cso", ".txt"):
        assert (output / (stem + suffix)).exists() == (expected is None), (name, suffix)
    return output, stem


def check_varying_rows(sdk, output, stem, expected):
    for stage in ("vs", "ps"):
        dump = subprocess.check_output([pathlib.Path(sdk) / "dxc.exe", "-dumpbin", output / f"{stem}.{stage}.cso"],
                                       text=True)
        rows = set(re.findall(r"(?m)^;[ \t]+TEXCOORD\s+(\d+)\s+([xyzw]+)\s+(\d+)[ \t]", dump))
        assert rows == {(str(index), mask, str(row)) for index, mask, row in expected[stage]}, (stage, rows)


def main(compiler, sdk):
    def run(*args, expected=None):
        result = subprocess.run([compiler, *args], capture_output=True, text=True)
        if expected is None:
            assert result.returncode == 0, result.stderr
        else:
            assert result.returncode and expected in result.stderr, result.stderr
        return result.stdout

    with tempfile.TemporaryDirectory() as tmp:
        base = pathlib.Path(tmp)
        library, cache, requests = (base / s for s in ("reviewed interfaces", "cache", "requests"))
        library.mkdir()
        # The old raw reader has no PS state for this scalar branch. Exact
        # native programs recover the full stage ABI from the catalog.
        branch = [0xbf008180, 0xbf850002, 0x7e0002f2, 0xbf820001, 0x7e0002f4]
        prefix = EMBEDDED_ID
        program = prefix + branch
        end = 0xbf810000
        vertex_program = [0x7e020b00, 0xf80008cf, 0x01010101, end]
        vs = words(*vertex_program)
        ps = words(*program, 0xf800180f, 0, end)
        pixel_file = library / "pixel.cdxil"
        pixel_file.write_bytes(patched_pixel(len(program), program))
        vertex_file = library / "vertex.cdxil"
        vertex_file.write_bytes(vertex())
        root = b"DXBC" + bytes(16) + words(1,68,1,36) + b"RTS0" + words(24,2,0,24,0,24,0)
        stem = publish(requests, ps, vs, root)
        def batch(folder, output, **kwargs):
            return run(sdk, cache, "gfx1013-container-pair", "--requests", folder, output, **kwargs)
        batch(requests, base / "bare", expected="verified stage interface")
        install = ("--index-graphics-interfaces", library, cache)
        run(*install)
        shell = shutil.which("powershell") or shutil.which("pwsh")
        if sys.platform == "win32" and shell:
            launcher = RUN_PS1.read_text(encoding="utf-8")
            launch_options = dict(work=base, translate=True, switches=["-FakeUser"], absolute_build=True,
                                  cache_files=OLDER_CACHE, interface_corpus=library, interface_compiler=compiler)
            problems = run_case(shell, launcher, 7, **launch_options)
            assert not problems, problems
        for name, hit in (("cold",0), ("warm",1)):
            assert f"frontend_cache_hit={hit}" in batch(requests, base / name)
        run(sdk,cache,"gfx1013-container-pair",vertex_file,base/"vertex.cso",pixel_file,base/"pixel.cso")
        for stage, name in (("vs","vertex"),("ps","pixel")):
            binary = (base / (name+".cso")).read_bytes()
            assert all((base / mode / (stem+"."+stage+".cso")).read_bytes() == binary for mode in ("cold","warm"))
        # A second implementation shares the embedded ID. Exact matches
        # still work, while a third unmatched implementation cannot pick one.
        alternate = prefix + [0xbf800000] + branch
        (library/"alternate.cdxil").write_bytes(patched_pixel(len(alternate),alternate))
        run(*install)
        batch(requests,base/"exact")
        other = base/"other"
        publish(other, words(*prefix,0xbf800000,0xbf800000,*branch,0xf800180f,0,end),vs,root)
        batch(other,base/"ambiguous",expected="ambiguous reviewed graphics interfaces")
        # Workers do not change the catalog, the ambiguous key included.
        def tree(folder):
            root = folder / "interfaces" / "library"
            return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        run("--index-graphics-interfaces", library, base / "one")
        out = run("--index-graphics-interfaces", library, base / "three", "--jobs", "3")
        assert "indexed_graphics_containers=3" in out, out
        assert tree(base / "one") == tree(base / "three")
        run("--index-graphics-interfaces", library, base / "zero", "--jobs", "0", expected="--jobs must be")
        # A failed rebuild must leave the published generation usable.
        (library/"broken.cdxil").write_bytes(b"bad")
        assert subprocess.run([compiler,*install],capture_output=True).returncode
        assert subprocess.run([compiler,*install,"--jobs","3"],capture_output=True).returncode
        if sys.platform == "win32" and shell:
            problems = run_case(shell, launcher, 0, expect_catalog_error=True, **launch_options)
            assert not problems, problems
        batch(requests,base/"retained")

        # Two reflected parameter rows. The fixed PS uses P1/P2 for x
        # and MOV P0 for y of row zero; hardware only allocates that row.
        fixed = base / "fixed"
        fixed.mkdir()
        vp = [0x7e0002f2, 0xf80008cf, 0, 0xf800020f, 0, 0xf800021f, 0, end]
        (fixed / "varying.cdxil").write_bytes(vertex(program=vp))
        template = prefix + [interpolate(0, 0, 0, 4, 0), interpolate(0, 0, 1, 4, 1)]
        attributes = [(6, row, 15, row, 0, 0, row, 2) for row in range(2)]
        (fixed / "smooth.cdxil").write_bytes(patched_pixel(
            len(template), template, input_address=2, attributes=attributes))
        run("--index-graphics-interfaces", fixed, cache)
        for attr, count, error in ((0, 1, None), (1, 2, None),
                                   (1, 1, "interpolation inputs disagree"),
                                   (0, 3, "captured interpolation count")):
            code = words(*template, interpolate(attr, 1, 2, 5, 2), 0xf800180f, 0x05040504, end)
            folder = base / f"fixed-{attr}-{count}"
            publish(folder, code, words(*vp), root, slot57_inputs=(2, count))
            batch(folder, base / f"linked-{attr}-{count}", expected=error)

        # The library PS consumes x only. A fixed variant also reads y,
        # which is valid only when the actual VS exports that channel.
        narrow = [(6, row, 1, row, 0, 0, row, 2) for row in range(2)]
        (fixed / "smooth.cdxil").write_bytes(patched_pixel(
            len(template), template, input_address=2, attributes=narrow))
        code = words(*template, interpolate(0, 1, 0, 5, 0), interpolate(0, 1, 1, 5, 1),
                     0xf800180f, 0x05040504, end)
        for mask in (15, 1):
            producer = vp.copy()
            producer[3] = (producer[3] & ~15) | mask
            (fixed / "varying.cdxil").write_bytes(vertex(program=producer))
            run("--index-graphics-interfaces", fixed, cache)
            folder = base / f"raw-channels-{mask}"
            publish(folder, code, words(*producer), root, slot57_inputs=(2, 1))
            batch(folder, base / f"raw-linked-{mask}", expected=None if mask == 15 else "graphics stages disagree")

        def slot57(name, raw_ps, reviewed_ps, entry, expected=None):
            return fixed_slot57_job(base, name, run, batch, cache, root, vs, vertex(), raw_ps, reviewed_ps, entry,
                                    expected)

        for address, (raw_ps, reviewed_ps) in zero_fixed_cases():
            slot57(f"zero-{address:x}", raw_ps, reviewed_ps, (address, 0))
            if address == 0x100:
                slot57("zero-position-mismatch", raw_ps, reviewed_ps, (0x300, 0),
                       "unsupported fixed pixel entry layout")
        raw_ps, reviewed_ps = fixed_pixel([0x7e0402f2], 0x102, 0x04040404)
        slot57("zero-center-position", raw_ps, reviewed_ps, (0x102, 0), "unsupported fixed pixel entry layout")
        raw_ps, reviewed_ps = fixed_pixel([*prefix, 0x7e0002f2], 2, 0)
        slot57("zero-inexact", raw_ps[:24] + words(0xbf800000) + raw_ps[24:], reviewed_ps, (2, 0),
               "captured interpolation count disagrees with pixel interface")
        # The move initializes v2. Entry address 2 allocates v0/v1, so an export of v4 fails during lowering.
        raw_ps, reviewed_ps = fixed_pixel([0x7e0402f2], 2, 0x04000000)
        slot57("zero-unallocated-vgpr", raw_ps, reviewed_ps, (2, 0),
               "native compute +0x4: unsupported pixel entry VGPR 4")
        # Export center I and the initialized v2 to exercise the zero-count restriction.
        raw_ps, reviewed_ps = fixed_pixel([0x7e0402f2], 2, 0x02000000)
        slot57("zero-barycentrics", raw_ps, reviewed_ps, (2, 0), "raw and reflected interpolation inputs disagree")

        def varying_job(name, fixture, count, expected=None):
            return fixed_slot57_job(base, name, run, batch, cache, root, *fixture, (2, count), expected)

        varying_job("zero-param", fixed_varying_case(vertex_program, 1), 0, "interpolation inputs disagree")
        for count in (8, 32):
            fixture = fixed_varying_case(vertex_program, count)
            output, stem = varying_job(f"exact-{count}", fixture, count)
            check_varying_rows(sdk, output, stem, dict.fromkeys(("vs", "ps"), [(0, "xyzw", min(count, 31))]))
            varying_job(f"exact-location-{count}", fixture, count - 1, "interpolation inputs disagree")
            varying_job(f"count-above-interface-{count}", fixture, count + 1,
                        "captured interpolation count disagrees with pixel interface")
            raw_fixture = fixed_varying_case(vertex_program, count, raw_variant=True)
            output, stem = varying_job(f"raw-{count}", raw_fixture, count)
            packed = [(4 * (count - 1) + ch, mask, 2 if ch == 3 else 1) for ch, mask in enumerate("xyzw")]
            check_varying_rows(sdk, output, stem, dict.fromkeys(("vs", "ps"), packed))
        varying_job("raw-location-32", fixed_varying_case(vertex_program, 32, raw_variant=True), 31,
                    "interpolation inputs disagree")
        narrow_producer = fixed_varying_case(vertex_program, 8, producer_mask=7)
        varying_job("exact-missing-producer-channel", narrow_producer, 8, "graphics stages disagree")

        # Thirty-one full smooth PARAM vectors plus position fill 32 rows.
        # A 32nd full export is refused even though sparse count 32 works.
        full = fixed_varying_case(vertex_program, 31, raw_variant=True, all_exports=True)
        output, stem = varying_job("raw-full-budget", full, 31)
        all_rows = [(4 * attr + ch, mask, attr + 1) for attr in range(31) for ch, mask in enumerate("xyzw")]
        check_varying_rows(sdk, output, stem, {"vs": all_rows, "ps": all_rows[-4:]})
        overflowing = fixed_varying_case(vertex_program, 32, raw_variant=True, all_exports=True)
        varying_job("raw-overflowing-signature", overflowing, 32, "invalid signature register or component mask")

        # An exact VS writes a four-component image through the second
        # guest slot. The serialized root covers just the first slot.
        # The FSSM offset, descriptor width, class and SGPR establish the
        # binding used by the C++ linker and copied to the runtime cache.
        images = base / "images"
        images.mkdir()
        (images / "pixel.cdxil").write_bytes(pixel_file.read_bytes())
        vs_file = images / "store.cdxil"
        op = [0xbe810380, 0xf40c0200, 0xfa000020,
              0x7e000280, 0x7e020280, 0x7e0802f2, 0x7e0a02f2,
              0xf0200f08, 0x80020400, 0xf80008cf, 0, end]
        root_src, root_bin = base / "uav.hlsl", base / "uav.bin"
        root_src.write_text('#define RS "DescriptorTable(UAV(u0))"')
        subprocess.run([pathlib.Path(sdk)/"dxc.exe", "-T", "rootsig_1_1", "-E", "RS",
                        root_src, "-Fo", root_bin], check=True)
        job = base / "image-request"
        publish(job, ps, words(*op), root_bin.read_bytes())
        for kind, width, sgpr, error in (
                (3, 8, 0, None), (0, 8, 0, "disagrees with reflected table record"),
                (3, 4, 0, "disagrees with reflected table record"),
                (3, 8, 1, "no matching user SGPR")):
            vs_file.write_bytes(vertex(program=op, table=True, uses=[(0x300 | kind, 8, 0, 0, width | sgpr << 8)]))
            run("--index-graphics-interfaces", images, cache)
            output = base / f"store-{kind}-{width}-{sgpr}"
            batch(job, output, expected=error)
            if error:
                assert not list(output.glob("*.cso"))
            else:
                assert "frontend_cache_hit=1" in batch(job, base / "warm-store")


if __name__ == "__main__":
    main(*sys.argv[1:])
