"""Publish a single root SRV program natively and dispatch it through the stand-in (#3224).

usage: startup_compute_root_srv_native_check.py <compile_dxil> <startup_stream_consumer>
       <dxc directory> <warp|hardware> [native]
       startup_compute_root_srv_native_check.py compile <compile_dxil> <dxc directory>
       startup_compute_root_srv_native_check.py
           (no arguments: pure-Python controls for the program and its manifest)

The program is the single-root-SRV program of `startup_compute_root_srv_dispatch_check.py`: a
`global_load_dword` from the root SRV at parameter 2 feeds a buffer store through the table UAV.
The native C++ compiler reads descriptor-table entries as 32-byte records, so the program loads
its output UAV descriptor from table byte 32 (`uav_imm=0x20`) and the consumer's
`dispatch-root-srv-records32` mode places it there (`uav 0 table 1 32`); the plain layout's
byte-16 load is refused by the native compiler with "unaligned descriptor table entry". The
native program uses its own full 32-thread wave `NATIVE_GROUP = (8, 4, 1)` instead of the
dispatch check's `(2, 3, 4)`: 24 threads is a partial wave under `WaveSize(32)` and hits the
WARP 1.0.22 `WaveActiveBallot(true)` failure (#3160). With 9 groups of 32 threads the program
covers the same 288 active words, with 32 trailing sentinels, and still matches
`reference(two_srvs=False, offset0=0)`. The Python translator already publishes
`srv 0 buf root 2` for it; this check proves the native `compile_dxil --requests` publisher
does too, and that the published translation dispatches:

1. Before publication the Dispatch is refused with "no translation" and the output is untouched.
2. `compile_dxil --requests` publishes the manifest (`srv 0 buf root 2`, `uav 0 table 1 32`); the
   Dispatch then translates and all 320 output words match the CPU model.
3. The same published translation over the plain layout, which has no descriptor at byte 32, is
   refused when it is bound and every word keeps the sentinel: the record at byte 32 is what was
   bound.
4. Wrong-kind control: the same program with parameter 2 declared as a root CBV compiles to DXIL
   but publishes no manifest (`no_manifest ... SRV kind root_buffer_srv`, no `.txt`, no `.fail`),
   so its Dispatch stays refused with "no translation" and the output is untouched. The native
   translator still accepts a CBV or SRV root descriptor at translate time; the refusal happens at
   manifest publish time, and the runtime's bind-time CBV refusal remains as defense in depth.
5. Unaligned control: the byte-16 program is refused by `compile_dxil --requests` with
   "unaligned descriptor table entry" (no manifest, no DXIL, a `.fail` naming the reason).

The `compile` mode runs steps 2, 4 and 5 without a device. Without 32-lane waves the published
Dispatch is refused by the pipeline-creation capability reason instead and the check exits 77.
Exit 77 also when the adapter is unavailable.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from startup_compute_dispatch_texture_check import clean, lines
from startup_compute_global_load_check import (
    GLOBAL_LOAD_DWORD,
    encode_global,
    encode_mubuf,
    encode_smem,
    encode_sop1,
    encode_sop2,
    encode_sopp,
    encode_vop2,
    encode_vop3a,
)
from startup_compute_request_check import DATA, prepare
from startup_compute_root_srv_dispatch_check import (
    WORDS,
    no_debug_errors,
    reference,
    root_srv_blob,
    run,
)
from startup_compute_translate_check import state_a, write_request
from startup_gfx2hlsl_compute_check import (
    SENTINEL,
    TGID_X,
    TGID_Y,
    TGID_Z,
    tidig,
)
from startup_stream_check import gfx2hlsl as G

MANIFEST_LINES = ("srv 0 buf root 2", "uav 0 table 1 32")
LEGACY_LINES = ("srv 0 buf root 2", "uav 0 table 1 16")
UNALIGNED_REASON = "unaligned descriptor table entry"
ROOT_CBV_REASON = "unsupported startup runtime manifest bindings: SRV kind root_buffer_srv"
CAPABILITY_REFUSALS = (
    "pipeline creation failed (adapter has no 32-lane waves)",
    "pipeline creation failed (adapter shader model below 6.6)",
)
NATIVE_CAPABILITY_REFUSALS = (
    "the adapter has no 32-lane waves",
    "the adapter reports shader model below 6.6",
)

NATIVE_GROUP = (8, 4, 1)


def make_native_program(*, uav_imm=0x20):
    """The single-root-SRV program with a full 32-thread wave.

    Same shape as `startup_compute_root_srv_dispatch_check.make_program` (one root SRV at
    s[8:9], output UAV descriptor loaded from `uav_imm`, two `global_load_dword`s 128 bytes
    apart feeding the `v5 * 33 + v7` mix), but the index math covers a full wave: the local
    index is `x + 8 * y` and the group offset is `(tgid_x + 3 * tgid_y) * 32`, so 9 groups of
    `(8, 4, 1)` write words 0..287 exactly once. TGID_Z is unused (the consumer dispatches
    Z = 1). `rsrc2` keeps the dispatch program's TGID layout (s10-s12).
    """
    gx, gy, gz = 10, 11, 12
    rsrc2 = ((gx << 1) | TGID_X | TGID_Y | TGID_Z | tidig(3))
    code = b"".join([
        encode_sop1(0x03, 16, 7),                                # s_mov_b32 s16, s7
        encode_sop1(0x03, 17, 0x80),                             # s_mov_b32 s17, 0
        encode_smem(0x02, 20, 16, imm=uav_imm),                  # s_load_dwordx4 s[20:23], s[16:17], uav_imm
        encode_sopp(0x0c, 0xc07f),                               # s_waitcnt lgkmcnt(0)
        encode_vop3a(0x143, 3, 256 + 1, 0x80 + 8, 256 + 0),      # v_mad_u32_u24 v3, v1, 8, v0
        encode_sop2(0x26, 24, gy, 0x80 + 3),                     # s_mul_i32 s24, s<gy>, 3
        encode_sop2(0x00, 24, 24, gx),                           # s_add_u32 s24, s24, s<gx>
        encode_sop2(0x26, 24, 24, 0x80 + 32),                    # s_mul_i32 s24, s24, 32
        encode_vop2(0x25, 3, 24, 3),                             # v_add_nc_u32 v3, s24, v3
        encode_vop2(0x1a, 4, 0x80 + 2, 3),                       # v_lshlrev_b32 v4, 2, v3
        encode_global(GLOBAL_LOAD_DWORD, 5, 4, 8, offset=0),     # global_load_dword v5, v4, s[8:9]
        encode_global(GLOBAL_LOAD_DWORD, 7, 4, 8, offset=128),   # global_load_dword v7, v4, s[8:9] offset:128
        encode_vop3a(0x169, 6, 256 + 3, 5, 0),                   # v_mul_lo_u32 v6, v3, s5
        encode_vop2(0x25, 6, 4, 6),                              # v_add_nc_u32 v6, s4, v6
        encode_sopp(0x0c, 0x3f70),                               # s_waitcnt vmcnt(0)
        encode_vop3a(0x169, 5, 256 + 5, 0x80 + 33, 0),           # v_mul_lo_u32 v5, v5, 33
        encode_vop2(0x25, 5, 256 + 5, 7),                        # v_add_nc_u32 v5, v5, v7
        encode_vop2(0x1d, 5, 256 + 5, 6),                        # v_xor_b32 v5, v5, v6
        encode_mubuf(0x1c, 5, 4, 20, offen=True),                # buffer_store_dword v5, v4, s[20:23], 0 offen
        encode_sopp(0x01, 0),                                    # s_endpgm
    ])
    return code, rsrc2


def setup_native_case(directory, *, param2_type=3, adapter="warp", uav_imm=0x20):
    """Like `startup_compute_root_srv_dispatch_check.setup_case` for the native program."""
    cache, env = prepare(directory)
    env.update(X2W_D3D12_LIST_NOOP="1", X2W_D3D12_DEBUG="1")
    if adapter == "hardware":
        env["X2W_TEST_DISPATCH_HARDWARE"] = "1"
    (directory / "compute_root").write_bytes(root_srv_blob(two_srvs=False, param2_type=param2_type))
    env["X2W_TEST_COMPUTE_ROOT"] = str(directory / "compute_root")
    code, rsrc2 = make_native_program(uav_imm=uav_imm)
    (directory / "program").write_bytes(code)
    (directory / "data").write_bytes(DATA)
    (directory / "state").write_bytes(state_a(NATIVE_GROUP, rsrc2))
    return cache, env


def controls():
    # The Python translator still publishes a root-CBV line (the dispatch check's model: Dispatch
    # refuses it at bind time); only the native `compile_dxil` publisher refuses it at publish time.
    for uav_imm, expected in ((0x20, MANIFEST_LINES), (0x10, LEGACY_LINES)):
        code, rsrc2 = make_native_program(uav_imm=uav_imm)
        for param2_type in (3, 2):
            pipe = G.ComputePipeline(code, root_srv_blob(two_srvs=False, param2_type=param2_type), rsrc2, NATIVE_GROUP)
            manifest = pipe.manifest()
            found = [line for line in manifest.splitlines() if line.startswith(("srv ", "uav "))]
            assert found == list(expected), (uav_imm, param2_type, manifest)
    code, rsrc2 = make_native_program(uav_imm=0x20)
    pipe = G.ComputePipeline(code, root_srv_blob(two_srvs=False), rsrc2, NATIVE_GROUP)
    assert "ByteAddressBuffer r0 : register(t0);" in pipe.hlsl_cs()
    assert "[numthreads(8, 4, 1)]" in pipe.hlsl_cs(), pipe.hlsl_cs()
    print("root SRV native controls (32-byte records manifest, root CBV variant, byte-16 layout) passed")


def publish(compile_dxil, sdk, cache):
    return subprocess.run([compile_dxil, sdk, cache.parent / "native", "gfx1013-direct-cs@0",
                           "--requests", cache, cache], capture_output=True, text=True, timeout=60)


def assert_published(result, cache, key, label):
    assert result.returncode == 0 and "requests=1 compiled=1 refused=0" in result.stdout, (
        result.stdout, result.stderr)
    manifest = cache / f"{key:016x}.txt"
    assert manifest.is_file(), result.stdout
    text = manifest.read_text(encoding="utf-8")
    assert all(line in text.splitlines() for line in MANIFEST_LINES), text
    assert (cache / f"{key:016x}.cs.cso").read_bytes().startswith(b"DXBC"), result.stdout
    assert not (cache / f"{key:016x}.fail").exists(), result.stdout
    print(f"{label}: published as `{MANIFEST_LINES[0]}`, `{MANIFEST_LINES[1]}`")


def assert_no_manifest(result, cache, key, reason):
    """A request that compiles to DXIL but publishes no manifest: .cs.cso, no .txt, no .fail."""
    assert result.returncode == 0 and "requests=1 compiled=1 refused=0" in result.stdout, (
        result.stdout, result.stderr)
    assert f"no_manifest input=req_{key:016x}.c67 {reason}\n" in result.stdout, result.stdout
    cso = cache / f"{key:016x}.cs.cso"
    assert cso.is_file() and cso.read_bytes().startswith(b"DXBC"), result.stdout
    assert not (cache / f"{key:016x}.txt").exists() and not (cache / f"{key:016x}.fail").exists(), result.stdout
    print(f"no manifest: `{reason}`")


def assert_refused(result, cache, key, reason):
    assert result.returncode == 1 and "requests=1 compiled=0 refused=1" in result.stdout, (
        result.stdout, result.stderr)
    assert reason in result.stdout + result.stderr, (result.stdout, result.stderr)
    assert not (cache / f"{key:016x}.txt").exists() and not (cache / f"{key:016x}.cs.cso").exists(), result.stdout
    fail = cache / f"{key:016x}.fail"
    assert fail.is_file() and reason in fail.read_text(encoding="utf-8"), result.stdout
    print(f"unaligned: refused as `{reason}`")


def check_compiler(compile_dxil, sdk):
    controls()
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        code, rsrc2 = make_native_program(uav_imm=0x20)
        cache = directory / "srv" / "cache"
        cache.mkdir(parents=True)
        key = write_request(cache, code, state_a(NATIVE_GROUP, rsrc2),
                            root=root_srv_blob(two_srvs=False, param2_type=3))
        assert_published(publish(compile_dxil, sdk, cache), cache, key, "srv")
        # The root-CBV program compiles to DXIL but publishes no manifest.
        cache = directory / "cbv" / "cache"
        cache.mkdir(parents=True)
        key = write_request(cache, code, state_a(NATIVE_GROUP, rsrc2),
                            root=root_srv_blob(two_srvs=False, param2_type=2))
        assert_no_manifest(publish(compile_dxil, sdk, cache), cache, key, ROOT_CBV_REASON)
        # The byte-16 program: the native compiler refuses the unaligned table entry.
        legacy, legacy_rsrc2 = make_native_program(uav_imm=0x10)
        cache = directory / "unaligned" / "cache"
        cache.mkdir(parents=True)
        key = write_request(cache, legacy, state_a(NATIVE_GROUP, legacy_rsrc2),
                            root=root_srv_blob(two_srvs=False))
        assert_refused(publish(compile_dxil, sdk, cache), cache, key, UNALIGNED_REASON)


def check(compile_dxil, consumer, sdk, work, adapter):
    cache, env = setup_native_case(work, adapter=adapter, uav_imm=0x20)
    env.pop("X2W_NATIVE_SHADERS", None)  # Exercise published translations.
    env.pop("X2W_NATIVE_SHADERS_ONLY", None)

    got, result = run(work, consumer, env, "dispatch-root-srv-records32")
    assert got == [SENTINEL] * WORDS
    assert len(lines(result, "Dispatch(3, 3, 1) refused: no translation")) == 1, result.stderr[-3000:]
    key = int(lines(result, "x2w-draw compute request")[0].split()[3], 16)

    assert_published(publish(compile_dxil, sdk, cache), cache, key, "srv")

    expected = reference(two_srvs=False, offset0=0)
    got, result = run(work, consumer, env, "dispatch-root-srv-records32")
    for capability in CAPABILITY_REFUSALS:
        if lines(result, f"not translated: {capability}"):
            assert got == [SENTINEL] * WORDS and len(lines(result, f"Dispatch(3, 3, 1) refused: {capability}")) == 1, (
                result.stderr[-3000:])
            print(f"single root SRV: native DXIL and manifest verified; dispatch skipped ({capability})")
            return False
    assert len(lines(result, "Dispatch(3, 3, 1) translated")) == 1, result.stderr[-3000:]
    debug = clean(result)
    assert got == expected, (sum(a != b for a, b in zip(got, expected)), result.stderr[-3000:])
    print(f"single root SRV: all {len(got)} output words match the CPU model; debug: {debug}")

    # No descriptor at table byte 32: the plain layout leaves byte 32 empty, so the published
    # translation refuses when it is bound and every word keeps the sentinel.
    got, result = run(work, consumer, env, "dispatch-root-srv")
    assert got == [SENTINEL] * WORDS
    refusal = lines(result, "Dispatch(3, 2, 2) refused:")
    assert len(refusal) == 1 and "no translation" not in refusal[0], (refusal, result.stderr[-3000:])
    no_debug_errors(result)
    print("no descriptor at table byte 32 (plain layout) refuses cleanly; the record at byte 32 is what was bound")

    # Wrong root parameter kind control: param 2 declared as root CBV (type 2) instead of root SRV.
    # The native publisher refuses the root CBV at manifest time, so the program compiles to DXIL
    # but publishes no manifest and Dispatch stays refused with "no translation".
    cbv_dir = work / "wrong-kind-cbv"
    cbv_cache, cbv_env = setup_native_case(cbv_dir, param2_type=2, adapter=adapter, uav_imm=0x20)
    cbv_env.pop("X2W_NATIVE_SHADERS", None)
    cbv_env.pop("X2W_NATIVE_SHADERS_ONLY", None)
    got, result = run(cbv_dir, consumer, cbv_env, "dispatch-root-srv-records32")
    assert got == [SENTINEL] * WORDS
    assert len(lines(result, "Dispatch(3, 3, 1) refused: no translation")) == 1, result.stderr[-3000:]
    cbv_key = int(lines(result, "x2w-draw compute request")[0].split()[3], 16)
    assert_no_manifest(publish(compile_dxil, sdk, cbv_cache), cbv_cache, cbv_key, ROOT_CBV_REASON)
    got, result = run(cbv_dir, consumer, cbv_env, "dispatch-root-srv-records32")
    assert got == [SENTINEL] * WORDS
    assert len(lines(result, "Dispatch(3, 3, 1) refused: no translation")) == 1, result.stderr[-3000:]
    no_debug_errors(result)
    print("wrong root parameter kind (root CBV at param 2) compiles without a manifest; Dispatch stays refused")
    return True


def check_live_native(consumer, sdk, work, adapter):
    """Exercise `translate_compute_natively` directly (X2W_NATIVE_SHADERS_ONLY=1, no published manifest)."""
    cache, env = setup_native_case(work, adapter=adapter, uav_imm=0x20)
    env.update(X2W_NATIVE_SHADERS=str(sdk), X2W_NATIVE_SHADERS_ONLY="1")

    expected = reference(two_srvs=False, offset0=0)
    got, result = run(work, consumer, env, "dispatch-root-srv-records32")
    for capability in NATIVE_CAPABILITY_REFUSALS:
        if lines(result, f"not translated natively: {capability}"):
            assert got == [SENTINEL] * WORDS and len(lines(result, "Dispatch(3, 3, 1) refused: no translation")) == 1, (
                result.stderr[-3000:])
            print(f"single root SRV (native): dispatch skipped ({capability})")
            return False
    assert not [p for p in cache.glob("*.txt") if p.name != "revision.txt"] and not list(cache.glob("*.cs.cso")), (
        list(cache.iterdir()))
    assert lines(result, "translated natively: 3 entry values, 1 inputs, 1 outputs (frontend live)"), result.stderr[-3000:]
    assert len(lines(result, "Dispatch(3, 3, 1) translated")) == 1, result.stderr[-3000:]
    debug = clean(result)
    assert got == expected, (sum(a != b for a, b in zip(got, expected)), result.stderr[-3000:])
    print(f"single root SRV (native): all {len(got)} output words match the CPU model; debug: {debug}")

    # Plain layout has no UAV descriptor at table byte 32 -> refused at bind time, not "no translation".
    got, result = run(work, consumer, env, "dispatch-root-srv")
    assert got == [SENTINEL] * WORDS
    refusal = lines(result, "Dispatch(3, 2, 2) refused:")
    assert len(refusal) == 1 and "no translation" not in refusal[0], (refusal, result.stderr[-3000:])
    no_debug_errors(result)
    print("single root SRV (native): plain layout without byte-32 descriptor refuses cleanly")

    # Wrong root parameter kind control: param 2 declared as root CBV (type 2) stays refused natively.
    cbv_dir = work / "wrong-kind-cbv"
    _, cbv_env = setup_native_case(cbv_dir, param2_type=2, adapter=adapter, uav_imm=0x20)
    cbv_env.update(X2W_NATIVE_SHADERS=str(sdk), X2W_NATIVE_SHADERS_ONLY="1")
    got, result = run(cbv_dir, consumer, cbv_env, "dispatch-root-srv-records32")
    assert got == [SENTINEL] * WORDS
    assert lines(result, "not translated natively: view kind 10 is not bound for a natively translated program"), (
        result.stderr[-3000:])
    assert len(lines(result, "Dispatch(3, 3, 1) refused: no translation")) == 1, result.stderr[-3000:]
    no_debug_errors(result)
    print("single root SRV (native): root CBV at param 2 stays refused natively")

    # Unaligned table entry control: byte-16 UAV load stays refused natively.
    unaligned_dir = work / "unaligned-uav"
    _, unaligned_env = setup_native_case(unaligned_dir, adapter=adapter, uav_imm=0x10)
    unaligned_env.update(X2W_NATIVE_SHADERS=str(sdk), X2W_NATIVE_SHADERS_ONLY="1")
    got, result = run(unaligned_dir, consumer, unaligned_env, "dispatch-root-srv-records32")
    assert got == [SENTINEL] * WORDS
    assert lines(result, f"not translated natively: {UNALIGNED_REASON}") or any(
        UNALIGNED_REASON in line for line in lines(result, "not translated natively:")), result.stderr[-3000:]
    assert len(lines(result, "Dispatch(3, 3, 1) refused: no translation")) == 1, result.stderr[-3000:]
    no_debug_errors(result)
    print("single root SRV (native): unaligned byte-16 table entry stays refused natively")
    return True


def main(compile_dxil, consumer, sdk, adapter, native=False):
    with tempfile.TemporaryDirectory() as temporary:
        ok = check_live_native(consumer, sdk, Path(temporary), adapter) if native else check(
            compile_dxil, consumer, sdk, Path(temporary), adapter)
        if not ok:
            label = "startup_compute_root_srv_live_native" if native else "startup_compute_root_srv_native"
            print(f"{label}: SKIP on {adapter} (no 32-lane waves or shader model below 6.6)")
            return 77
    label = "startup_compute_root_srv_live_native" if native else "startup_compute_root_srv_native"
    print(f"{label}: PASS on {adapter}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 1:
        controls()
    elif len(sys.argv) == 4 and sys.argv[1] == "compile":
        check_compiler(sys.argv[2], sys.argv[3])
    elif len(sys.argv) in (5, 6) and sys.argv[4] in ("warp", "hardware") and (len(sys.argv) == 5 or sys.argv[5] == "native"):
        sys.exit(main(*sys.argv[1:5], native=len(sys.argv) == 6))
    else:
        sys.exit(__doc__)
