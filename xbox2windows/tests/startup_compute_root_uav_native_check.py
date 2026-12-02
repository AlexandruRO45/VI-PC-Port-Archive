"""Compile and dispatch a synthetic GLOBAL store through a guest root UAV."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from startup_compute_dispatch_texture_check import clean, lines
from startup_compute_global_load_check import encode_global, encode_sopp, encode_vop2
from startup_compute_request_check import DATA, prepare
from startup_compute_root_srv_dispatch_check import no_debug_errors, run
from startup_compute_translate_check import state_a
from startup_gfx2hlsl_compute_check import SENTINEL, WORDS, tidig


PROGRAM = b"".join((
    encode_vop2(0x1a, 1, 0x82, 0),                            # v_lshlrev_b32 v1, 2, v0
    encode_vop2(0x25, 2, 0x81, 0),                            # v_add_nc_u32 v2, 1, v0
    encode_global(0x1c, 0, 1, 4, data=2),                     # global_store_dword v1, v2, s[4:5]
    encode_global(0x1c, 0, 1, 4, data=2, offset=WORDS * 4 - 16),  # store beyond the raw UAV's bound
    encode_sopp(1, 0),
))
STATE = state_a((32, 1, 1), 6 << 1 | tidig(1))
EXPECTED = [SENTINEL] * 4 + list(range(1, 33)) + [SENTINEL] * (WORDS - 36)
CAPABILITY = (
    "pipeline creation failed (adapter has no 32-lane waves)",
    "pipeline creation failed (adapter shader model below 6.6)",
)
REFUSALS = {
    "unset": "a compute root UAV was not set since the compute root",
    "root-changed": "a compute root UAV was not set since the compute root",
    "reset": "a compute root UAV was not set since the compute root",
    "null": "a compute root UAV has a null address",
    "unaligned": "a compute root UAV address is not 16-byte aligned",
    "unplaced": "a compute root UAV is outside any placed buffer",
    "past-end": "a compute root UAV is outside any placed buffer",
    "copied": "a compute root UAV is in a placed buffer that does not alias title memory",
    "no-access": "a compute root UAV buffer has no unordered access",
    "overlap": "a compute root UAV range overlaps or crosses active placements",
    "partial-dword": "a compute root UAV range is not whole dwords",
}


def root_blob(kind):
    # One v1.1 root descriptor, register 0/space 0, visible to all stages.
    signature = struct.pack("<12I", 2, 1, 24, 0, 48, 0, kind, 0, 36, 0, 0, 0)
    part = b"RTS0" + struct.pack("<I", len(signature)) + signature
    return b"DXBC" + bytes(16) + struct.pack("<4I", 1, 36 + len(part), 1, 36) + part


def setup(work, adapter, kind=4):
    cache, env = prepare(work)
    env.pop("X2W_NATIVE_SHADERS", None)
    env.pop("X2W_NATIVE_SHADERS_ONLY", None)
    env.pop("X2W_TEST_DISPATCH_HARDWARE", None)
    env.update(X2W_D3D12_LIST_NOOP="1", X2W_D3D12_DEBUG="1", X2W_COPIED_OBJECT_UAV="1")
    if adapter == "hardware":
        env["X2W_TEST_DISPATCH_HARDWARE"] = "1"
    env["X2W_TEST_COMPUTE_ROOT"] = str(work / "compute_root")
    (work / "compute_root").write_bytes(root_blob(kind))
    (work / "program").write_bytes(PROGRAM)
    (work / "state").write_bytes(STATE)
    (work / "data").write_bytes(DATA)
    return cache, env


def dispatch(work, consumer, env, mode="same-root"):
    return run(work, consumer, env, f"dispatch-root-uav-{mode}")


def refused(got, result, reason):
    assert got == [SENTINEL] * WORDS, got
    assert len(lines(result, f"Dispatch(1, 1, 1) refused: {reason}")) == 1, result.stderr
    no_debug_errors(result)


def captured_key(result):
    return lines(result, "x2w-draw compute request")[0].split()[3]


def publish(compiler, sdk, cache):
    return subprocess.run([compiler, sdk, cache.parent / "native", "gfx1013-direct-cs@0",
                           "--requests", cache, cache], capture_output=True, text=True, timeout=60)


def check(compiler, consumer, sdk, work, adapter):
    cache, env = setup(work / "published", adapter)
    got, result = dispatch(cache.parent, consumer, env)
    print(next(line for line in result.stdout.splitlines() if line.startswith("adapter=")))
    refused(got, result, "no translation")
    key = captured_key(result)
    translated = publish(compiler, sdk, cache)
    assert translated.returncode == 0 and "requests=1 compiled=1 refused=0" in translated.stdout, translated
    manifest = (cache / f"{key}.txt").read_text(encoding="utf-8")
    assert [line for line in manifest.splitlines() if line.startswith("uav ")] == ["uav 0 root 0"], manifest
    code = (cache / f"{key}.cs.cso").read_bytes()
    assert code.startswith(b"DXBC")
    # Delete only the published results and republish from the populated frontend cache.
    (cache / f"{key}.txt").unlink()
    (cache / f"{key}.cs.cso").unlink()
    warm = publish(compiler, sdk, cache)
    assert warm.returncode == 0 and "frontend_cache_hit=1" in warm.stdout, warm
    assert (cache / f"{key}.txt").read_text(encoding="utf-8") == manifest
    print("cold and warm compiler published uav 0 root 0")

    wrong_cache, wrong_env = setup(work / "wrong-root-type", adapter, kind=3)
    got, wrong = dispatch(wrong_cache.parent, consumer, wrong_env)
    refused(got, wrong, "no translation")
    wrong_key = captured_key(wrong)
    failed = publish(compiler, sdk, wrong_cache)
    assert failed.returncode == 1 and "global store base is not a root UAV" in failed.stdout + failed.stderr, failed
    assert not (wrong_cache / f"{wrong_key}.txt").exists()
    # Supply the valid translation under the wrong signature's key to exercise the independent bind-time check.
    (wrong_cache / f"{wrong_key}.txt").write_text(manifest, encoding="utf-8")
    (wrong_cache / f"{wrong_key}.cs.cso").write_bytes(code)

    got, result = dispatch(cache.parent, consumer, env)
    for capability in CAPABILITY:
        if lines(result, f"Dispatch(1, 1, 1) refused: {capability}"):
            refused(got, result, capability)
            print(f"SKIP {adapter}: {capability}")
            return 77
    assert len(lines(result, "Dispatch(1, 1, 1) translated")) == 1, result.stderr
    assert got == EXPECTED, got
    print(f"published Dispatch matched all {WORDS} words and the buffer guards, debug layer {clean(result)}")
    refused(*dispatch(wrong_cache.parent, consumer, wrong_env),
            "a compute root output is not an unordered access view parameter")
    for mode, reason in REFUSALS.items():
        refused(*dispatch(cache.parent, consumer, env, mode), reason)
    (cache / f"{key}.txt").write_text(manifest.replace("uav 0 root 0", "uav 0 root 4294967296"), encoding="utf-8")
    refused(*dispatch(cache.parent, consumer, env), "an unsupported compute output view")
    print(f"published Dispatch passed {len(REFUSALS) + 2} refusal controls")

    native_cache, native_env = setup(work / "in-process", adapter)
    native_env.update(X2W_NATIVE_SHADERS=sdk, X2W_NATIVE_SHADERS_ONLY="1")
    got, result = dispatch(native_cache.parent, consumer, native_env)
    assert got == EXPECTED, (got, result.stderr)
    assert len(lines(result, "Dispatch(1, 1, 1) translated")) == 1, result.stderr
    assert not (native_cache / f"{captured_key(result)}.txt").exists()
    print(f"in-process Dispatch matched all {WORDS} words and the buffer guards, debug layer {clean(result)}")
    refused(*dispatch(native_cache.parent, consumer, native_env, "unset"), REFUSALS["unset"])
    return 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temporary:
        sys.exit(check(*sys.argv[1:4], Path(temporary), sys.argv[4]))
