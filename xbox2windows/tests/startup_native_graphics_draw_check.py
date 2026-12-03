"""Exercise first-use native graphics translation and a fresh-process cache hit."""
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from native_direct_container_check import patched_pixel, vertex, words
from native_graphics_interface_library_check import fixed_varying_case, zero_fixed_cases
from startup_stream_draw_check import vop1, vop2


def assert_debug_clean(stderr):
    for line in stderr.splitlines():
        if "x2w-d3d12-debug " in line:
            assert " sev=0 " not in line and " sev=1 " not in line, line


def triangle_program():
    code = [vop2(0x1a, 1, 129, 0), vop2(0x1b, 1, 130, 1), vop2(0x1b, 2, 130, 0)]
    for v in (1, 2):
        code.extend([vop1(6, v, 256 + v), vop2(8, v, 244, v), vop2(3, v, 243, v)])
    code.extend([vop1(1, 3, 128), vop1(1, 4, 242), 0xf80008cf, 0x04030201, 0xbf810000])
    return code


CLEAR = bytes((0, 0, 255, 255))


def graphics_env(sdk, cache):
    return dict(os.environ, X2W_SHADER_CACHE=str(cache), X2W_NATIVE_SHADERS=sdk, X2W_D3D12_DEBUG="1",
                X2W_D3D12_RENDER="1", X2W_D3D12_PERMISSIVE="1", X2W_D3D12_LIST_NOOP="1")


def draw_slot57(folder, consumer, sdk, adapter, compiler, entry, raw_vs, reviewed_vs, raw_ps, reviewed_ps):
    folder.mkdir()
    library, cache = folder / "library", folder / "cache"
    library.mkdir()
    cache.mkdir()
    (library / "vertex.cdxil").write_bytes(reviewed_vs)
    (library / "pixel.cdxil").write_bytes(reviewed_ps)
    subprocess.run([compiler, "--index-graphics-interfaces", library, cache], check=True, timeout=45)
    vs, ps, root, pixels = [folder / name for name in ("vs", "ps", "root", "pixels")]
    vs.write_bytes(raw_vs)
    ps.write_bytes(raw_ps)
    address, count = entry
    result = subprocess.run([consumer, vs, ps, root, adapter, pixels, "slot57", f"58:{address:x},5c:{count:x}"],
                            env=dict(graphics_env(sdk, cache), X2W_NATIVE_SHADERS_ONLY="1"),
                            capture_output=True, text=True, timeout=45)
    if result.returncode == 77:
        return None
    assert result.returncode == 0 and "ready=1 cache(frontend,vs,ps)=0,0,0" in result.stderr, result.stderr
    assert "-> drawn;" in result.stderr, result.stderr
    assert [p.read_bytes() for p in cache.glob("*.ps57in")] == [b"PSI1" + words(*entry)]
    for line in result.stderr.splitlines():
        if "x2w-d3d12-debug " in line:
            assert " sev=0 " not in line and " sev=1 " not in line, line
        if "debug layer:" in line:
            print(line)
    print(result.stdout.strip())
    return pixels.read_bytes()


def assert_slot57_pixels(image, color):
    assert len(image) == 8 * 4 * 4
    for y in range(4):
        for x in range(8):
            expected = color(x, y) if x < 4 else tuple(CLEAR)
            pixel = tuple(image[4 * (8 * y + x):4 * (8 * y + x + 1)])
            assert all(abs(a - e) <= (0 < e < 255) for a, e in zip(pixel, expected)), (x, y, pixel, expected)


def check_fixed_entries(folder, consumer, sdk, adapter, compiler):
    triangle = triangle_program()
    reviewed_vs = vertex(program=triangle)
    for address, (raw_ps, reviewed_ps) in zero_fixed_cases():
        image = draw_slot57(folder / f"zero-{address:x}", consumer, sdk, adapter, compiler, (address, 0),
                            words(*triangle), reviewed_vs, raw_ps, reviewed_ps)
        if image is None:
            return 77
        assert_slot57_pixels(image, lambda x, y: (128 if address & 0x100 and x == 0 else 255,
                                                   (128 if y == 0 else 255) if address & 0x200 else 0, 0, 255))
        print(f"{adapter} slot 57 ADDR={address:#x} NUM_INTERP=0: all pixels matched")
    for count in (8, 32):
        for label in ("exact", "raw"):
            fixture = fixed_varying_case(triangle, count, raw_variant=label == "raw")
            image = draw_slot57(folder / f"{label}-{count}", consumer, sdk, adapter, compiler, (2, count), *fixture)
            if image is None:
                return 77
            assert_slot57_pixels(image, lambda x, y: (0, 64, 128, 255))
            print(f"{adapter} slot 57 {label} NUM_INTERP={count}: all pixels matched")
    return 0


def check(folder, consumer, sdk, adapter, compiler):
    cache = folder / "cache"
    cache.mkdir()
    vs, ps, root, pixels = [folder / name for name in ("vs", "ps", "root", "pixels")]
    vs.write_bytes(vertex(program=triangle_program()))
    ps.write_bytes(patched_pixel(2, [vop1(1, 0, 128), vop1(1, 1, 242)], export=(0xf800180f, 0x01000001)))
    env = dict(graphics_env(sdk, cache), X2W_NATIVE_SHADERS_ONLY="0")
    clear = CLEAR
    red = bytes((255, 0, 0, 255))
    args = [consumer, vs, ps, root, adapter, pixels]
    for name, hits in (("cold", "0,0,0"), ("hot", "1,1,1")):
        run = subprocess.run(args, env=env, capture_output=True, text=True, timeout=45)
        if run.returncode == 77:
            return 77
        if run.returncode or f"ready=1 cache(frontend,vs,ps)={hits}" not in run.stderr or "-> drawn;" not in run.stderr:
            raise RuntimeError(run.stderr[-8000:])
        for line in run.stderr.splitlines():
            if "x2w-d3d12-debug " in line:
                assert " sev=0 " not in line and " sev=1 " not in line, line
            if "debug layer:" in line:
                print(line)
        print(run.stdout.strip())
        assert pixels.read_bytes() == (red * 4 + clear * 4) * 4
        print(f"{adapter} {name}: cache={hits}, 16 red and 16 clear pixels")
    twice_env = dict(env, X2W_TEST_DRAW_TWICE="1", X2W_TEST_BUMP_TRANSLATION_REVISION="1")
    run = subprocess.run(args, env=twice_env, capture_output=True, text=True, timeout=45)
    assert run.returncode == 0, run.stderr
    assert run.stderr.count("desktop pipeline for") >= 2, run.stderr[-8000:]
    assert Path(str(pixels) + ".first").read_bytes() == (red * 4 + clear * 4) * 4
    assert pixels.read_bytes() == (red * 4 + clear * 4) * 4
    print(f"{adapter} revision bump: two draws created two PSOs")
    # Publish a verified disk pair, then hold back its ready marker until after the first draw.
    subprocess.run([compiler, "--watch", sdk, cache, cache, "--once"], check=True, timeout=45)
    marker, = cache.glob("req_*.a")
    key = marker.stem.removeprefix("req_")
    manifest = cache / f"{key}.txt"
    published = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in
                 (manifest, manifest.with_suffix(".vs.cso"), manifest.with_suffix(".ps.cso"))}
    published_draw = subprocess.run(args, env=env, capture_output=True, text=True, timeout=45)
    assert published_draw.returncode == 0 and "-> drawn;" in published_draw.stderr, published_draw.stderr
    assert "native graphics " not in published_draw.stderr, published_draw.stderr
    assert pixels.read_bytes() == (red * 4 + clear * 4) * 4
    assert all(path.read_bytes() == expected[0] for path, expected in published.items())
    print(f"{adapter} existing disk pair takes precedence with native enabled")
    # The PSO fault fails only the native candidate's CreateGraphicsPipelineState: the first draw finds no
    # published pair and leaves the target clear, and the retry after publication creates the disk pair's PSO.
    pso_diagnostics = ("candidate pipeline failed 0x80004005 (injected)",
                       f"native graphics {key} no valid published disk pair (looking again later)",
                       f"native graphics {key} published disk pair recovered",
                       f"desktop pipeline for {key}, 1 targets (format 28) -> 0x00000000")
    faults = (
        ("missing DXC", {"X2W_NATIVE_SHADERS": str(folder / "missing-sdk")}, (f"native graphics {key} refused:",)),
        ("manifest", {"X2W_TEST_NATIVE_GRAPHICS_MANIFEST_FAILURE": "1"}, ("unsupported manifest version",)),
        ("root", {"X2W_TEST_NATIVE_GRAPHICS_ROOT_FAILURE": "1"}, ("failed 0x80004005",)),
        ("PSO", {"X2W_TEST_NATIVE_GRAPHICS_PSO_FAILURE": "1"}, pso_diagnostics),
    )
    for fault, override, diagnostics in faults:
        manifest.rename(str(manifest) + ".pending")
        first = Path(str(pixels) + ".first")
        first.unlink(missing_ok=True)
        pixels.unlink()
        fault_env = dict(env, X2W_TEST_PUBLISH_MANIFEST=str(manifest), X2W_NATIVE_SHADERS_ONLY="0", **override)
        run = subprocess.run(args, env=fault_env, capture_output=True, text=True, timeout=45)
        assert run.returncode == 0 and "-> drawn;" in run.stderr, run.stderr[-8000:]
        assert all(diagnostic in run.stderr for diagnostic in diagnostics), run.stderr[-8000:]
        if fault == "PSO":
            assert_debug_clean(run.stderr)
        assert first.read_bytes() == clear * 32
        assert pixels.read_bytes() == (red * 4 + clear * 4) * 4
        assert all(path.read_bytes() == expected[0] and path.stat().st_mtime_ns == expected[1]
                   for path, expected in published.items())
        print(f"{adapter} {fault}: same-process fallback drew 16 red pixels after publication")

    # The published pair alone draws the target when native preparation is disabled.
    pixels.unlink()
    disk_env = {name: value for name, value in env.items() if name != "X2W_NATIVE_SHADERS"}
    run = subprocess.run(args, env=disk_env, capture_output=True, text=True, timeout=45)
    assert run.returncode == 0, run.stderr
    assert "native graphics" not in run.stderr and "-> drawn;" in run.stderr, run.stderr[-8000:]
    assert_debug_clean(run.stderr)
    assert pixels.read_bytes() == (red * 4 + clear * 4) * 4
    print(f"{adapter} disk pair: native disabled, 16 red and 16 clear pixels")

    pso_env = dict(env, X2W_NATIVE_SHADERS_ONLY="0", X2W_TEST_NATIVE_GRAPHICS_PSO_FAILURE="1")
    manifest_pending = Path(str(manifest) + ".pending")

    # Without a published pair, the failed native candidate refuses the draw with a diagnostic.
    manifest.rename(manifest_pending)
    try:
        pixels.unlink(missing_ok=True)
        run = subprocess.run(args, env=pso_env, capture_output=True, text=True, timeout=45)
        assert run.returncode == 0, run.stderr
        assert "candidate pipeline failed 0x80004005 (injected)" in run.stderr, run.stderr[-8000:]
        assert f"native graphics {key} no valid published disk pair" in run.stderr, run.stderr[-8000:]
        assert "-> drawn;" not in run.stderr, run.stderr[-8000:]
        assert pixels.read_bytes() == clear * 32
        print(f"{adapter} missing pair after the PSO fault: refused with a diagnostic, 32 clear pixels")
    finally:
        if manifest_pending.exists():
            manifest_pending.rename(manifest)

    # Native-only mode refuses without touching the pending pair.
    manifest.rename(manifest_pending)
    try:
        pixels.unlink(missing_ok=True)
        only_env = dict(env, X2W_NATIVE_SHADERS_ONLY="1", X2W_TEST_NATIVE_GRAPHICS_PSO_FAILURE="1")
        run = subprocess.run(args, env=only_env, capture_output=True, text=True, timeout=45)
        assert run.returncode == 0, run.stderr
        assert "no published disk pair in native-only mode" in run.stderr, run.stderr[-8000:]
        assert "-> drawn;" not in run.stderr, run.stderr[-8000:]
        assert pixels.read_bytes() == clear * 32
        assert manifest_pending.exists() and not manifest.exists()
        print(f"{adapter} native-only: refused with the pair still pending, 32 clear pixels")
    finally:
        if manifest_pending.exists():
            manifest_pending.rename(manifest)
    assert all(path.read_bytes() == expected[0] and path.stat().st_mtime_ns == expected[1]
               for path, expected in published.items())

    # An RTV variant is a separate published pair. Draw it natively first so the runtime
    # publishes req_<key>.rtv, compile that request, then publish its pair after the failed first draw.
    variant_args = args + ["2"]  # DXGI_FORMAT_R32G32B32A32_FLOAT
    variant_red = bytes.fromhex("0000803f00000000000000000000803f")
    variant_clear = bytes.fromhex("00000000000000000000803f0000803f")
    pixels.unlink(missing_ok=True)
    run = subprocess.run(variant_args, env=env, capture_output=True, text=True, timeout=45)
    assert run.returncode == 0 and "-> drawn;" in run.stderr, run.stderr[-8000:]
    assert "no RTV translation" not in run.stderr, run.stderr[-8000:]
    assert pixels.read_bytes() == variant_red, pixels.read_bytes().hex()
    variant_request, = cache.glob("req_*.rtv")
    variant_key = variant_request.stem.removeprefix("req_")
    subprocess.run([compiler, "--watch", sdk, cache, cache, "--once"], check=True, timeout=45)
    variant_manifest = cache / (variant_key + ".txt")
    variant_published = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in
                         (variant_manifest, variant_manifest.with_suffix(".vs.cso"),
                          variant_manifest.with_suffix(".ps.cso"))}
    variant_pending = Path(str(variant_manifest) + ".pending")
    variant_manifest.rename(variant_pending)
    try:
        first = Path(str(pixels) + ".first")
        first.unlink(missing_ok=True)
        pixels.unlink(missing_ok=True)
        variant_fallback_env = dict(pso_env, X2W_TEST_PUBLISH_MANIFEST=str(variant_manifest))
        run = subprocess.run(variant_args, env=variant_fallback_env, capture_output=True, text=True, timeout=45)
        assert run.returncode == 0, run.stderr
        assert "candidate pipeline failed 0x80004005 (injected)" in run.stderr, run.stderr[-8000:]
        assert f"native graphics {variant_key} no valid published disk pair" in run.stderr, run.stderr[-8000:]
        assert f"native graphics {variant_key} published disk pair recovered" in run.stderr, run.stderr[-8000:]
        assert "-> drawn;" in run.stderr, run.stderr[-8000:]
        assert first.read_bytes() == variant_clear, first.read_bytes().hex()
        assert pixels.read_bytes() == variant_red, pixels.read_bytes().hex()
        assert all(path.read_bytes() == expected[0] and path.stat().st_mtime_ns == expected[1]
                   for path, expected in variant_published.items())
        print(f"{adapter} RTV variant: native attempt failed, then the variant pair published later drew")
    finally:
        if variant_pending.exists():
            variant_pending.rename(variant_manifest)

    held_variant = Path(str(variant_manifest) + ".hold")
    variant_manifest.rename(held_variant)
    try:
        pixels.unlink(missing_ok=True)
        run = subprocess.run(variant_args, env=pso_env, capture_output=True, text=True, timeout=45)
        assert run.returncode == 0, run.stderr
        assert "no valid published disk pair" in run.stderr and "-> drawn;" not in run.stderr, run.stderr[-8000:]
        assert pixels.read_bytes() == variant_clear, pixels.read_bytes().hex()
        assert all(path.read_bytes() == expected[0] and path.stat().st_mtime_ns == expected[1]
                   for path, expected in variant_published.items() if path != variant_manifest)
        print(f"{adapter} RTV variant: a missing manifest refused, 32 clear pixels")
    finally:
        held_variant.rename(variant_manifest)

    # A missing or invalid pair refuses the draw under the disk-first precedence.
    ps_cso = manifest.with_suffix(".ps.cso")
    held_ps = Path(str(ps_cso) + ".hold")
    ps_cso.rename(held_ps)
    try:
        pixels.unlink()
        run = subprocess.run(args, env=pso_env, capture_output=True, text=True, timeout=45)
        assert run.returncode == 0, run.stderr
        assert "-> drawn;" not in run.stderr, run.stderr[-8000:]
        assert pixels.read_bytes() == clear * 32
        print(f"{adapter} missing pair: refused, 32 clear pixels")
    finally:
        held_ps.rename(ps_cso)
    held_manifest = Path(str(manifest) + ".hold")
    manifest.rename(held_manifest)
    manifest.write_text("x2w-manifest 999\n")
    try:
        pixels.unlink()
        run = subprocess.run(args, env=pso_env, capture_output=True, text=True, timeout=45)
        assert run.returncode == 0, run.stderr
        assert "unsupported manifest version" in run.stderr, run.stderr[-8000:]
        assert "-> drawn;" not in run.stderr, run.stderr[-8000:]
        assert pixels.read_bytes() == clear * 32
        print(f"{adapter} invalid pair: refused, 32 clear pixels")
    finally:
        manifest.unlink()
        held_manifest.rename(manifest)
    assert all(path.read_bytes() == expected[0] and path.stat().st_mtime_ns == expected[1]
               for path, expected in published.items())

    # The manifest and vertex blob stay valid, but the pixel blob no longer creates a PSO.
    held_ps = Path(str(ps_cso) + ".hold")
    ps_cso.rename(held_ps)
    invalid_ps = b"not a DXIL container"
    ps_cso.write_bytes(invalid_ps)
    invalid_mtime = ps_cso.stat().st_mtime_ns
    try:
        pixels.unlink()
        run = subprocess.run(args, env=pso_env, capture_output=True, text=True, timeout=45)
        assert run.returncode == 0, run.stderr
        assert "-> drawn;" not in run.stderr, run.stderr[-8000:]
        assert pixels.read_bytes() == clear * 32, pixels.read_bytes().hex()
        assert ps_cso.read_bytes() == invalid_ps and ps_cso.stat().st_mtime_ns == invalid_mtime
        print(f"{adapter} invalid PS blob: disk PSO refused, 32 clear pixels, file unchanged")
    finally:
        ps_cso.unlink()
        held_ps.rename(ps_cso)
    # Native candidate fails, then a valid manifest with an uncreatable PS is published:
    # the retry must load the pair and name the failed disk PSO.
    held_manifest = Path(str(manifest) + ".pso-hold")
    held_ps = Path(str(ps_cso) + ".pso-hold")
    manifest.rename(held_manifest)
    ps_cso.rename(held_ps)
    Path(str(manifest) + ".pending").write_bytes(held_manifest.read_bytes())
    ps_cso.write_bytes(b"not a DXIL container")
    try:
        first = Path(str(pixels) + ".first")
        first.unlink(missing_ok=True)
        pixels.unlink(missing_ok=True)
        fallback_env = dict(pso_env, X2W_TEST_PUBLISH_MANIFEST=str(manifest))
        run = subprocess.run(args, env=fallback_env, capture_output=True, text=True, timeout=45)
        assert run.returncode == 0, run.stderr
        assert "candidate pipeline failed 0x80004005 (injected)" in run.stderr, run.stderr[-8000:]
        assert "published disk pair pipeline failed" in run.stderr, run.stderr[-8000:]
        assert "-> drawn;" not in run.stderr, run.stderr[-8000:]
        assert first.read_bytes() == clear * 32, first.read_bytes().hex()
        assert pixels.read_bytes() == clear * 32, pixels.read_bytes().hex()
        print(f"{adapter} PSO: fallback loaded the pair, then named its failed PSO")
    finally:
        for path in (manifest, Path(str(manifest) + ".pending")):
            if path.exists():
                path.unlink()
        ps_cso.unlink(missing_ok=True)
        held_manifest.rename(manifest)
        held_ps.rename(ps_cso)
    ps.write_bytes(patched_pixel(1, [0xffffffff], export=(0xf800180f, 0x01000001)))
    run = subprocess.run(args, env=env, capture_output=True, text=True, timeout=45)
    assert run.returncode == 0 and "refused:" in run.stderr and "-> drawn;" not in run.stderr, run.stderr
    assert pixels.read_bytes() == clear * 32
    print("unsupported stage: all 32 pixels retain the clear color")
    # The first DWORD is 0.25 in record zero, 1.0 in record one. Its byte-1 window is 0x003e8000.
    records = bytearray(64)
    struct.pack_into("<f", records, 0, 0.25)
    struct.pack_into("<f", records, 16, 1.0)
    env["X2W_TEST_FORMATTED_VIEW"] = f"0:1688:0:{records.hex()}"
    for index, stride in ((1, 16), (1, 8), (0xffffffff, 16)):
        env["X2W_TEST_INDEXED_STRIDE"] = str(stride)
        program = [0xbe810380, 0xf4080200, 0xfa000000, vop1(1, 0, 255), index,
                   0xe0302000, 0x80020000, vop1(1, 1, 128), vop1(1, 2, 242)]
        ps.write_bytes(patched_pixel(len(program), program, table=True, uses=[(0x300, 0, 0, 16, 4)],
                                     export=(0xf800180f, 0x02010100)))
        run = subprocess.run(args, env=env, capture_output=True, text=True, timeout=45)
        assert run.returncode == 0, run.stderr
        for line in run.stderr.splitlines():
            if "x2w-d3d12-debug " in line:
                assert " sev=0 " not in line and " sev=1 " not in line, line
        image = pixels.read_bytes()
        if stride == 8:
            assert "needs stride 16, got 8" in run.stderr and "-> drawn;" not in run.stderr, run.stderr[-7000:]
            assert image == clear * 32
        else:
            assert "-> drawn;" in run.stderr, run.stderr[-7000:]
            color = red if index == 1 else bytes((0, 0, 0, 255))
            assert image == (color * 4 + clear * 4) * 4, (image.hex(), run.stderr[-6000:])
        print(f"{adapter} idxbuf index={index:#x} actual stride={stride}: first RGBA {image[:4].hex()}")
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    check_draw = check
    if args and args[0] == "--fixed-slot57":
        check_draw = check_fixed_entries
        args = args[1:]
    with tempfile.TemporaryDirectory() as directory:
        sys.exit(check_draw(Path(directory), *args))
