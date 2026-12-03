"""Verify the fixed slot-57 runtime path with the source-built mesh pair and CPU rasterizer."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

import startup_mesh57_skeleton_check as fixture


PROBE_BEGIN = "descriptor SRV write probe: begin"
PROBE_FIRST = "descriptor SRV write probe: first buffer view accepted"
PROBE_SECOND = "descriptor SRV write probe: second buffer view accepted"
PROBE_SUCCESS = "descriptor SRV write probe: two buffer views and RTV accepted"


def run_case(directory, consumer, adapter, label, expected, forwarded, scenario=None, stderr_contains=None,
             allow_published=False):
    output = directory / "pixels.bin"
    output.unlink(missing_ok=True)
    env = os.environ.copy()
    env["X2W_TEST_MESH57_EXCHANGE"] = str(directory)
    env.pop("X2W_TEST_MESH57_SCENARIO", None)
    env.pop("X2W_ALLOW_PUBLISHED_MESH57_PAIR", None)
    # The launchers' default is native-only; name it explicitly so an inherited shell
    # setting cannot turn this gate control into the legacy translation route.
    env["X2W_NATIVE_SHADERS_ONLY"] = "1"
    if allow_published:
        env["X2W_ALLOW_PUBLISHED_MESH57_PAIR"] = "1"
    if scenario:
        env["X2W_TEST_MESH57_SCENARIO"] = scenario
    run = subprocess.run([consumer, adapter, "mesh57-runtime"], env=env, capture_output=True, text=True)
    if run.returncode == 77:
        print(run.stdout, end="")
        return 77
    assert not run.returncode, f"{label}: runtime fixture exited {run.returncode}\n{run.stdout}\n{run.stderr}"
    if stderr_contains:
        assert stderr_contains in run.stderr, f"{label}: missing {stderr_contains!r} in stderr\n{run.stderr}"
    actual = output.read_bytes()
    assert len(actual) == len(expected), f"{label}: got {len(actual)} bytes, expected {len(expected)}"
    census = re.search(r"^x2w-render indirect: forwarded: ([^;]+);", run.stdout, re.MULTILINE)
    assert census, f"{label}: missing indirect census\n{run.stdout}"
    assert census[1] == ("dispatchmesh 1" if forwarded else "0"), (
        f"{label}: expected {forwarded} forwarded mesh calls, observed {census[1]!r}\n"
        f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    )
    for index in range(0, len(expected), 4):
        if actual[index:index + 4] != expected[index:index + 4]:
            y, x = divmod(index // 4, fixture.SIDE)
            raise AssertionError(
                f"{label}: pixel ({x}, {y}) expected {expected[index:index + 4].hex()}, "
                f"got {actual[index:index + 4].hex()}\nstdout:\n{run.stdout}\nstderr:\n{run.stderr}"
            )
    print(f"{label}: {len(expected) // 4} pixels matched, {forwarded} forwarded mesh calls, argument guards intact")
    return 0


def publish(directory, consumer, adapter, mesh=fixture.MESH_R1, verify=True):
    directory.mkdir(parents=True, exist_ok=True)
    status, published = fixture.publish_request(directory, consumer, adapter, mesh=mesh)
    if status:
        return status, None
    cache, key, _ = published
    if verify:
        result = fixture.G.translate_request(str(cache), key)
        assert result == "ok", result
    (directory / "root.bin").write_bytes((cache / f"req_{key:016x}.root").read_bytes())
    (directory / "ms.bin").write_bytes(fixture.code(mesh))
    (directory / "ps.bin").write_bytes(fixture.code(fixture.PIXEL))
    return 0, (cache, key)


def descriptor_srv_write_probe(directory, consumer, adapter):
    env = os.environ.copy()
    env["X2W_TEST_MESH57_EXCHANGE"] = str(directory)
    env["X2W_TEST_MESH57_SCENARIO"] = "descriptor-srv-write-probe"
    run = subprocess.run([consumer, adapter, "mesh57-runtime"], env=env, capture_output=True, text=True)
    if run.returncode == 77:
        print(run.stdout, end="")
        return 77
    if run.returncode == 0:
        assert all(marker in run.stdout for marker in (PROBE_BEGIN, PROBE_FIRST, PROBE_SECOND, PROBE_SUCCESS)), (
            f"descriptor SRV write probe returned zero without its full success transcript\n"
            f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
        )
        print(PROBE_SUCCESS)
        return "capable"
    if adapter == "warp" and run.returncode == 2173:
        assert PROBE_BEGIN in run.stdout and PROBE_FIRST in run.stdout and PROBE_SUCCESS not in run.stdout, (
            f"descriptor SRV write probe returned 2173 without proving the first view and stopping before success\n"
            f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
        )
        reached = [marker for marker in (PROBE_BEGIN, PROBE_FIRST, PROBE_SECOND) if marker in run.stdout]
        print("two table entries: skipped after the independent probe returned 2173; "
              f"reached: {', '.join(reached)}")
        return "unsupported"
    raise AssertionError(
        f"descriptor SRV write probe: general failure, exit {run.returncode}\n"
        f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    )


def check(directory, consumer, adapter):
    points, colours, indices = fixture.geometry()
    words = [a | b << 10 | c << 20 for a, b, c in indices]
    clear = bytes((0, 0, 0, 255)) * (fixture.SIDE * fixture.SIDE)
    pixels = b"".join(bytes(pixel) for pixel in fixture.rasterise(points, colours, indices, 12, 4))
    assert pixels != clear

    one = directory / "one"
    status, published = publish(one, consumer, adapter)
    if status:
        return status
    cache, key = published
    (one / "geometry.bin").write_bytes(fixture.buffer(points, colours, words))
    pair = {extension: (cache / f"{key:016x}{extension}").read_bytes()
            for extension in (".ms57.cso", ".ps57.cso", ".ms57.txt")}

    # The same pair on disk must not be read in the default native-only mode, even
    # though the publisher's manifest is complete beside the request.
    status = run_case(one, consumer, adapter, "published pair without opt-in", clear, 0,
                      stderr_contains="mesh group-index exchange shape or entry state is not covered")
    if status:
        return status
    status = run_case(one, consumer, adapter, "published pair with opt-in", pixels, 1,
                      allow_published=True)
    if status:
        return status
    for extension, bytecode in pair.items():
        assert (cache / f"{key:016x}{extension}").read_bytes() == bytecode, (
            f"published pair changed during the gate control: {extension}")

    for stage in ("ms", "ps"):
        artifact = cache / f"{key:016x}.{stage}57.cso"
        bytecode = artifact.read_bytes()
        try:
            artifact.unlink()
            status = run_case(one, consumer, adapter, f"missing {stage}", clear, 0, allow_published=True)
            if status:
                return status
            artifact.write_bytes(bytecode[:-1])
            status = run_case(one, consumer, adapter, f"truncated {stage}", clear, 0, allow_published=True)
            if status:
                return status
        finally:
            artifact.write_bytes(bytecode)
    status = run_case(one, consumer, adapter, "compiled pair restored", pixels, 1, allow_published=True)
    if status:
        return status

    # Source-built descriptor-word table: title heap slot 1 holds a raw V#. The mesh exports a fixed
    # triangle from clip (0, 15/16), (0, 0) and (1, 0); red carries V# word 2, which is
    # (768 - 1) >> 2 = 191, and green is 64 only when V# word 5 is nonzero.
    words_case = directory / "descriptor-words"
    status, published = publish(words_case, consumer, adapter, mesh=fixture.MESH_DESCRIPTOR, verify=False)
    if status:
        return status
    (words_case / "geometry.bin").write_bytes(fixture.buffer(points, colours, words))
    descriptor_pixels = b"".join(bytes(pixel) for pixel in fixture.rasterise(
        [(16, 1), (16, 16), (32, 16)], [(191, 64, 0, 255)], [(0, 1, 2)], 3, 1))
    status = run_case(words_case, consumer, adapter, "descriptor words", descriptor_pixels, 1,
                      "descriptor-words")
    if status:
        return status

    # Without a published pair the native R1 refusal remains the result.
    absent = directory / "absent"
    status, published = publish(absent, consumer, adapter)
    if status:
        return status
    cache, key = published
    (absent / "geometry.bin").write_bytes(fixture.buffer(points, colours, words))
    for extension in (".ms57.cso", ".ps57.cso", ".ms57.txt"):
        (cache / f"{key:016x}{extension}").unlink(missing_ok=True)
    status = run_case(absent, consumer, adapter, "no published pair", clear, 0, allow_published=True,
                      stderr_contains="mesh group-index exchange shape or entry state is not covered")
    if status:
        return status

    # The manifest's span is 388 bytes. A four-byte view must be refused at draw time.
    short = directory / "short"
    status, published = publish(short, consumer, adapter)
    if status:
        return status
    (short / "geometry.bin").write_bytes(fixture.buffer(points, colours, words))
    status = run_case(short, consumer, adapter, "short view", clear, 0, "short-view", allow_published=True)
    if status:
        return status

    # A version 1 manifest is an older publisher result: its reads carry no span.
    old = directory / "old"
    status, published = publish(old, consumer, adapter)
    if status:
        return status
    cache, key = published
    (old / "geometry.bin").write_bytes(fixture.buffer(points, colours, words))
    (cache / f"{key:016x}.ms57.txt").write_text("x2w-manifest 1\nstage ms\n")
    status = run_case(old, consumer, adapter, "old revision manifest", clear, 0, allow_published=True,
                      stderr_contains="published MS57 manifest is not a version 4 mesh manifest")
    if status:
        return status

    # A manifest that sources the entry constants from another root parameter would feed the
    # wrong words into b0: the draw fills it from the profile's constant parameter only.
    foreign = directory / "foreign"
    status, published = publish(foreign, consumer, adapter)
    if status:
        return status
    cache, key = published
    (foreign / "geometry.bin").write_bytes(fixture.buffer(points, colours, words))
    manifest = cache / f"{key:016x}.ms57.txt"
    text = manifest.read_text(encoding="utf-8")
    match = re.search(r"^udsrc 0 rootconst (\d+) 0$", text, re.MULTILINE)
    assert match, text
    other = "1" if match[1] != "1" else "0"
    manifest.write_text(text[:match.start()] + f"udsrc 0 rootconst {other} 0" + text[match.end():],
                        encoding="utf-8")
    status = run_case(foreign, consumer, adapter, "foreign constant", clear, 0, allow_published=True,
                      stderr_contains="published MS57 manifest constant layout differs from the profile")
    if status:
        return status

    # Two table entries: positions and indices come from descriptor 0, colours from
    # descriptor 1 at byte offset 32. The first buffer's colours are red, so aliasing
    # either read to the first record changes the image.
    two = directory / "two"
    status, published = publish(two, consumer, adapter, fixture.MESH_TWO_BUFFERS_R1)
    if status:
        return status
    (two / "geometry.bin").write_bytes(fixture.buffer(points, [(255, 0, 0, 255)] * len(points), words))
    (two / "geometry2.bin").write_bytes(fixture.buffer(points, colours, words))
    capability = descriptor_srv_write_probe(directory, consumer, adapter)
    if capability == 77:
        return 77
    if capability == "unsupported":
        return 0
    assert capability == "capable", f"two table entries: unknown capability result {capability!r}"
    return run_case(two, consumer, adapter, "two table entries", pixels, 1, "two-views",
                    allow_published=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("consumer", type=Path)
    parser.add_argument("dxc")
    parser.add_argument("adapter", choices=("warp", "hardware"))
    args = parser.parse_args()
    dxc_dir = Path(args.dxc)
    if dxc_dir.is_file():
        dxc_dir = dxc_dir.parent
    os.environ["X2W_DXC"] = str(dxc_dir)
    os.environ["X2W_NATIVE_SHADERS"] = str(dxc_dir)
    os.environ.pop("X2W_FXC", None)
    with tempfile.TemporaryDirectory(prefix="mesh57-live-") as work:
        return check(Path(work), args.consumer.resolve(), args.adapter)


if __name__ == "__main__":
    raise SystemExit(main())
