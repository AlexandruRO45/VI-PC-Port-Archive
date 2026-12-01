"""A compute program that compiles but gets no runtime manifest names the reason (#3224).

The root program reads a root CBV and a root SRV (the raw-root fixture): it translates to DXIL, but a
root CBV has no manifest line, so it compiles without a runtime manifest (`SRV kind root_buffer_srv`)
— the CBV at root parameter 1 is what refuses it. The control that still publishes two root lines
uses a pure-SRV root signature (`RootConstants(num32BitConstants=2,b1),SRV(t0),SRV(t1)`) with the same
code, giving `srv 0 buf root 1` and `srv 1 buf root 2`. The other program that compiles without a
runtime manifest is the cube comparison sample: the sampled program of
`startup_compute_dispatch_native_check.py` with its `image_sample_c_lz` dimension patched from 2D to
cube, giving `SRV kind cube_comparison_srv cube`. --requests reports each reason on stdout and leaves
no .fail, so watchers keep retrying the keys; --watch, which refuses the keys, writes the reason to
their .fail.

usage:
  native_compute_manifest_reasons_check.py <compile_dxil> <sdk>
"""
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools" / "startup"))

import gfx2hlsl as G  # noqa: E402
import triage_run  # noqa: E402
from native_compute_clear_check import write_request  # noqa: E402
from native_startup_request_cache_check import (  # noqa: E402
    COMPUTE_GROUP,
    COMPUTE_RSRC2,
    compile_compute_root,
    compute_program_words,
    put_compute_request,
)
from startup_compute_dispatch_native_check import (  # noqa: E402
    sampled_program,
    write_two_srv_root,
)
from startup_compute_translate_check import (  # noqa: E402
    state_a,
    write_request as write_translate_request,
)
import startup_compute_image_store_check as A  # noqa: E402
import startup_gfx2hlsl_image_store_3d1d_check as V  # noqa: E402

# s_load_dwordx8 from the root CBV at s[6:7]; copy the root SRV address s[8:9] to s[2:3]; load from it; s_endpgm.
ROOT_CODE = [0xF40C0403, 0xFA000010, 0xBE820408, 0xF40C0601, 0xFA000030, 0xBF810000]
ROOT_SA = struct.pack("<7I", 0, 0, 0, 32 | (1 << 16), 1 | (1 << 20), 0, 10 << 1)
ROOT_LINES = ("srv 0 buf root 1", "srv 1 buf root 2")
CUBE_REASON = "unsupported startup runtime manifest bindings: SRV kind cube_comparison_srv cube"
ROOT_CBV_REASON = "unsupported startup runtime manifest bindings: SRV kind root_buffer_srv"
STATE = state_a(V.group("volume"), A.RSRC2)


def cube_program():
    """The sampled program with the comparison sample's dimension changed to cube (dim field 1 -> 3)."""
    code = bytearray(sampled_program(False))
    decoded = list(G.decode(bytes(code)))
    targets = [offset for offset, _, name, _ in decoded if name == "image_sample_c_lz"]
    assert len(targets) == 1, decoded
    offset = targets[0]
    word0 = struct.unpack_from("<I", code, offset)[0]
    assert (word0 >> 3) & 7 == 1, "the comparison sample does not start at dim 2D"
    original = bytes(code)
    struct.pack_into("<I", code, offset, word0 | 0x10)
    patched = bytes(code)
    assert sum(1 for a, b in zip(original, patched) if a != b) == 1, "the patch touched more than one byte"
    before = [text for _, _, _, text in decoded]
    after = [text for _, _, _, text in G.decode(patched)]
    assert len(after) == len(before)
    changed = [(b, a) for b, a in zip(before, after) if b != a]
    assert len(changed) == 1, changed
    old, new = changed[0]
    assert old == "image_sample_c_lz v11, v[15:17], s[24:31], s[52:55] dmask:0x1 dim:SQ_RSRC_IMG_2D", old
    # A cube sample takes one more address word (the face) than a 2D sample.
    assert new == "image_sample_c_lz v11, v[15:18], s[24:31], s[52:55] dmask:0x1 dim:SQ_RSRC_IMG_CUBE", new
    return patched


def two_srv_root(directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "compute_root"
    write_two_srv_root(path)
    return path.read_bytes()


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        raise SystemExit(__doc__)
    cli, sdk = Path(argv[0]).resolve(), Path(argv[1])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        src = work / "root.hlsl"
        src.write_text('#define RS "RootConstants(num32BitConstants=2,b1),CBV(b0),SRV(t0)"', encoding="ascii")
        subprocess.run([sdk / "dxc.exe", "-T", "rootsig_1_1", "-E", "RS", "-Fo", work / "root.bin", src], check=True)
        pure_src = work / "pure.hlsl"
        pure_src.write_text('#define RS "RootConstants(num32BitConstants=2,b1),SRV(t0),SRV(t1)"', encoding="ascii")
        subprocess.run([sdk / "dxc.exe", "-T", "rootsig_1_1", "-E", "RS", "-Fo", work / "pure.bin", pure_src],
                       check=True)
        requests = work / "requests"
        requests.mkdir()
        key = write_request(requests, ROOT_CODE, (work / "root.bin").read_bytes(), ROOT_SA).stem[4:]
        # The same code under a pure-SRV root signature: both root descriptors publish.
        pure_key = write_request(requests, ROOT_CODE, (work / "pure.bin").read_bytes(), ROOT_SA).stem[4:]
        control = "%016x" % put_compute_request(
            requests, compute_program_words(), compile_compute_root(sdk, work), state_a(COMPUTE_GROUP, COMPUTE_RSRC2))
        cube_key = "%016x" % write_translate_request(
            requests, cube_program(), STATE, root=two_srv_root(work / "cube-root"))
        watched = work / "watched"
        shutil.copytree(requests, watched)

        # 1. --requests in a live cache: the root program's DXIL is published without its manifest (the
        # root CBV at parameter 1 has no line), the pure-SRV program's DXIL is published with its
        # manifest, the cube program's DXIL is published with a no_manifest reason and no .fail, and a
        # genuine refusal beside them keeps its .fail. The Python watcher's two selections tell the
        # no-manifest keys apart from the refused one: all three are retried by the first pass, only the
        # no-manifest keys by the second.
        live = work / "live"
        shutil.copytree(requests, live)
        broken = compute_program_words()[:-4] + struct.pack("<2I", 0xFFFFFFFF, 0xBF810000)
        refused = "%016x" % put_compute_request(
            live, broken, compile_compute_root(sdk, work), state_a(COMPUTE_GROUP, COMPUTE_RSRC2))
        (live / f"{key}.fail").write_text("stale failure\n", encoding="ascii")
        (live / f"{cube_key}.fail").write_text("stale failure\n", encoding="ascii")
        run = subprocess.run([cli, sdk, work / "frontend", "--jobs", "2", "gfx1013-direct-cs@0", "--requests",
                              live, live], capture_output=True, text=True)
        assert run.returncode == 1 and "requests=5 compiled=4 refused=1" in run.stdout, (run.stdout, run.stderr)
        retry_all = sorted(int(k, 16) for k in (key, cube_key, refused))
        assert G.pending_keys(str(live), False) == retry_all, G.pending_keys(str(live), False)
        assert G.pending_keys(str(live), True) == sorted(int(k, 16) for k in (key, cube_key)), (
            G.pending_keys(str(live), True))
        assert f"no_manifest input=req_{key}.c67 {ROOT_CBV_REASON}\n" in run.stdout, run.stdout
        assert f"no_manifest input=req_{cube_key}.c67 {CUBE_REASON}\n" in run.stdout, run.stdout
        assert run.stdout.count("no_manifest ") == 2, run.stdout
        assert (live / f"{key}.cs.cso").read_bytes().startswith(b"DXBC")
        assert not (live / f"{key}.txt").exists() and not (live / f"{key}.fail").exists()
        assert (live / f"{pure_key}.cs.cso").read_bytes().startswith(b"DXBC")
        assert (live / f"{pure_key}.txt").is_file() and not (live / f"{pure_key}.fail").exists()
        assert all(line in (live / f"{pure_key}.txt").read_text(encoding="utf-8").splitlines() for line in ROOT_LINES), (
            live / f"{pure_key}.txt").read_text(encoding="utf-8")
        assert (live / f"{control}.txt").is_file() and not (live / f"{control}.fail").exists()
        assert (live / f"{cube_key}.cs.cso").read_bytes().startswith(b"DXBC")
        assert not (live / f"{cube_key}.txt").exists() and not (live / f"{cube_key}.fail").exists()
        assert (live / f"{refused}.fail").is_file() and not (live / f"{refused}.cs.cso").exists()

        # 2. --refusals counts the cube program and the root-CBV program with the same texts.
        summary = json.loads(subprocess.run([cli, "--refusals", requests, "--json"], capture_output=True,
                                            text=True, check=True).stdout)["compute"]
        assert summary["examined"] == 4 and summary["no_refusal"] == 2 and summary["refused"] == 2, summary
        assert summary["reasons"] == [{"reason": CUBE_REASON, "count": 1},
                                      {"reason": ROOT_CBV_REASON, "count": 1}], summary

        # 3. --watch writes the same lines, and triage_run.py reports them as fixed categories without the keys.
        watch = subprocess.run([cli, "--watch", sdk, work / "watch_cache", watched, "--once"],
                               capture_output=True, text=True)
        assert watch.returncode == 0 and f"{cube_key}: refused: {CUBE_REASON}" in watch.stdout, (
            watch.stdout, watch.stderr)
        assert f"{key}: refused: {ROOT_CBV_REASON}" in watch.stdout, (watch.stdout, watch.stderr)
        assert f"{pure_key}: compiled compute" in watch.stdout, (watch.stdout, watch.stderr)
        assert f"{control}: compiled compute" in watch.stdout, watch.stdout
        assert (watched / f"{cube_key}.fail").read_text(encoding="ascii") == CUBE_REASON + "\n"
        assert (watched / f"{key}.fail").read_text(encoding="ascii") == ROOT_CBV_REASON + "\n"
        assert not (watched / f"{key}.txt").exists() and not (watched / f"{pure_key}.fail").exists()
        # A watcher refusal is a genuine failure: skipped by the repeated pass, retried by the first.
        assert G.pending_keys(str(watched), True) == [] and G.pending_keys(str(watched), False) == sorted(
            int(k, 16) for k in (key, cube_key)), G.pending_keys(str(watched), False)
        logs = work / "logs"
        logs.mkdir()
        (logs / "stderr.txt").write_text("", encoding="utf-8")
        report = triage_run.triage_run(logs, shader_cache=watched)
        assert "| 1 | `compute: runtime manifest: SRV kind cube_comparison_srv cube` |" in report, report
        assert "| 1 | `compute: runtime manifest: SRV kind root_buffer_srv` |" in report, report
        assert cube_key not in report and key not in report and control not in report and pure_key not in report
    print("compute manifest reasons: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
