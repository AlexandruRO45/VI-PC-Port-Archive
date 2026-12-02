"""Replay source-built frontend pack and check version, input identity and integrity."""
from pathlib import Path
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile

from native_startup_request_cache_check import (compile_compute_root, compute_program_words,
                                               put_compute_request, state_a, COMPUTE_GROUP, COMPUTE_RSRC2)


def pack_keys(data):
    """Record keys of a one-part pack, in file order: 64-byte id, 64-byte checksum, then the 72-byte part header
    [part count][record count][next part id] and [key lo][key hi][64-byte digest][unsupported][size][payload]."""
    at = 128
    total, count = struct.unpack_from("<II", data, at)
    assert total == 1, "expected a single part"
    at += 72
    keys = []
    for _ in range(count):
        lo, hi = struct.unpack_from("<II", data, at)
        (size,) = struct.unpack_from("<I", data, at + 76)
        keys.append(lo | hi << 32)
        at += 80 + size
    assert at == len(data), "trailing pack data"
    return keys


def run(cli, checker, sdk):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        inputs = base / "requests"
        inputs.mkdir()
        root = compile_compute_root(sdk, base)
        code = compute_program_words()
        state = state_a(COMPUTE_GROUP, COMPUTE_RSRC2)
        put_compute_request(inputs, code, root, state)
        put_compute_request(inputs, bytes.fromhex("0000f8d8 00000000 000081bf"), root, state)
        build = [cli, "--prepare-compute-pack", inputs, base / "cache", "0"]
        result = subprocess.run(build, capture_output=True, text=True)
        assert result.returncode == 0 and "prepared=1 unsupported=1 errors=0 internal=0" in result.stdout, result
        pack = base / "cache" / "compute-0.pack"
        subprocess.run([checker, inputs, pack], check=True)
        original = pack.read_bytes()
        for position in (0, 64, len(original) - 1):
            damaged = bytearray(original)
            damaged[position] ^= 1
            pack.write_bytes(damaged)
            rejected = subprocess.run([checker, inputs, pack], capture_output=True, text=True)
            assert rejected.returncode and "damaged compute pack" in rejected.stderr, rejected
        pack.write_bytes(original)
        # Parallel preparation: with more requests than threads, each thread count gives the same pack (records
        # follow the sorted request names, not the order the threads finish in). Each build starts from an empty cache.
        many = base / "many"
        many.mkdir()
        keys = [put_compute_request(many, code, root, state)]
        # The refused program above (ds_append v0; s_endpgm) with destinations v1..v10: ten more keys, all refused.
        for i in range(10):
            keys.append(put_compute_request(many, bytes.fromhex(f"0000f8d8 {i + 1:08x} 000081bf"), root, state))
        packs = {}
        for jobs in ("1", "4", None):
            out = base / f"cache-jobs-{jobs or 'default'}"
            command = [cli, "--prepare-compute-pack", many, out, "0"] + (["--jobs", jobs] if jobs else [])
            built = subprocess.run(command, capture_output=True, text=True)
            assert built.returncode == 0 and "prepared=1 unsupported=10 errors=0" in built.stdout, built
            packs[jobs] = (out / "compute-0.pack").read_bytes()
        assert packs["1"] == packs["4"] == packs[None], "the pack depends on the thread count"
        # Deterministic order check (the comparison above catches a completion-order append only by timing):
        # records follow the sorted request names, and req_<key:016x> names sort as the keys do.
        assert pack_keys(packs["4"]) == sorted(keys), "records do not follow the sorted request names"
        subprocess.run([checker, many, base / "cache-jobs-4" / "compute-0.pack"], check=True)
        bad = subprocess.run([cli, "--prepare-compute-pack", many, base / "cache-bad", "0", "--jobs", "0"],
                             capture_output=True, text=True)
        assert bad.returncode == 1 and "--jobs must be between 1 and 64" in bad.stderr, bad
        # Invalid source remains retryable. Other valid records still publish.
        (inputs / "req_0000000000000000.c67").write_bytes(code)
        result = subprocess.run(build, capture_output=True, text=True)
        assert result.returncode == 1 and "prepared=1 unsupported=1 errors=1" in result.stdout, result
        assert pack.read_bytes() == original


def part_path(pack, n):
    """compute-0.pack -> compute-0.<n>.pack, as the writer names part n."""
    return pack if n == 0 else pack.with_name(f"{pack.stem}.{n}{pack.suffix}")


def read_chain(pack):
    """The version id and the payload of every part. Each file is id(64) + SHA-256 hex(64) + payload."""
    head = pack.read_bytes()
    count = struct.unpack_from("<I", head, 128)[0]
    return head[:64], [part_path(pack, n).read_bytes()[128:] for n in range(count)]


def write_chain(pack, version, payloads, last=bytes(64)):
    """Publish payloads as the writer does: last part first; each part names the next part's id at bytes 8..72."""
    following = last
    for n in reversed(range(len(payloads))):
        payload = bytearray(payloads[n])
        payload[8:72] = following
        checksum = hashlib.sha256(payload).hexdigest().encode()
        following = version if n == 0 else hashlib.sha256(version + checksum).hexdigest().encode()
        part_path(pack, n).write_bytes(following + checksum + payload)


def records(payload):
    """Records after the 72-byte part header: key(8) digest(64) unsupported(4) size(4) payload."""
    out, at = [], 72
    while at < len(payload):
        size = 80 + struct.unpack_from("<I", payload, at + 76)[0]
        out.append(payload[at:at + size])
        at += size
    return out


def with_records(payload, recs):
    return payload[:4] + struct.pack("<I", len(recs)) + payload[8:72] + b"".join(recs)


def refusals(checker, fault_checker, sdk):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        inputs = base / "requests"
        inputs.mkdir()
        root = compile_compute_root(sdk, base)
        state = state_a(COMPUTE_GROUP, COMPUTE_RSRC2)
        code = compute_program_words()
        prepared = [put_compute_request(inputs, prefix + code, root, state)
                    for prefix in (b"", struct.pack("<I", 0xBF800000))]
        # The fault check selects two otherwise valid s_nop prefixes.
        internal = put_compute_request(inputs, struct.pack("<I", 0xBF800001) + code, root, state)
        unprepared = put_compute_request(inputs, struct.pack("<I", 0xBF800002) + code, root, state)
        # Reserved VOPC opcode 0x40 with SDWA source selector 249 and an extension word.
        unknown = put_compute_request(inputs, struct.pack("<2I", 0x7C8000F9, 0) + code, root, state)

        def build(exe, name, jobs):
            cache = base / name
            result = subprocess.run([exe, "--build", inputs, cache, "1048576", str(jobs)],
                                    capture_output=True, text=True)
            pack = cache / "compute-0.pack"
            assert pack.is_file(), result
            _, (payload,) = read_chain(pack)
            by_key = {struct.unpack_from("<Q", rec)[0]: rec for rec in records(payload)}
            return result, by_key, pack.read_bytes()

        for exe, key, reason in ((checker, unknown, "unknown_isa_opcode"), (fault_checker, internal, "internal")):
            result = subprocess.run([exe, "--refusal-code", inputs / f"req_{key:016x}.c67"],
                                    capture_output=True, text=True)
            assert result.returncode == 0 and result.stdout.strip() == reason, result

        result, clean, _ = build(checker, "clean", 1)
        assert result.returncode == 0 and "prepared=4 unsupported=1 errors=0 internal=0" in result.stdout, result
        assert set(clean) == {*prepared, internal, unprepared, unknown}, clean.keys()
        assert struct.unpack_from("<I", clean[unknown], 72) == (1,)
        assert clean[unknown][80:] == b"unknown gfx1013 opcode 64 at byte 0"

        packs = []
        for jobs in (1, 3):
            result, faulty, pack = build(fault_checker, f"forced-{jobs}", jobs)
            assert result.returncode == 1 and "prepared=2 unsupported=1 errors=1 internal=1" in result.stdout, result
            assert result.stderr.strip() == f"unprepared req_{unprepared:016x}.c67: forced pack record failure", result
            assert set(faulty) == {*prepared, internal, unknown}, faulty.keys()
            assert struct.unpack_from("<I", faulty[internal], 72) == (1,)
            assert faulty[internal][80:] == b"internal: forced translation failure"
            for key in (*prepared, unknown):
                assert faulty[key] == clean[key], f"unaffected record changed: {key:016x}"
            packs.append(pack)
        assert packs[0] == packs[1], "the pack depends on the thread count"

        marker = inputs / f"req_{unprepared:016x}.c67"
        marker.rename(marker.with_suffix(".unused"))
        result, _, pack = build(fault_checker, "internal-only", 3)
        assert result.returncode == 1 and "prepared=2 unsupported=1 errors=0 internal=1" in result.stdout, result
        assert not result.stderr and pack == packs[0], result


def parts(cli, checker, sdk):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        inputs = base / "requests"
        inputs.mkdir()
        root = compile_compute_root(sdk, base)
        state = state_a(COMPUTE_GROUP, COMPUTE_RSRC2)
        prepared = put_compute_request(inputs, compute_program_words(), root, state)
        # The refused program of run() (ds_append v0; s_endpgm) with destinations v0..v11: twelve refused keys.
        refused = [put_compute_request(inputs, bytes.fromhex(f"0000f8d8 {i:08x} 000081bf"), root, state)
                   for i in range(12)]
        assert min(refused) < prepared < max(refused), "the prepared record must sit between refused ones"
        total = "prepared=1 unsupported=12"

        def check(*args):
            return subprocess.run([checker, *map(str, args)], capture_output=True, text=True)

        # The unlimited pack through the command line: one part.
        whole = base / "whole" / "compute-0.pack"
        built = subprocess.run([cli, "--prepare-compute-pack", inputs, whole.parent, "0"], capture_output=True, text=True)
        assert built.returncode == 0 and f"{total} errors=0" in built.stdout, built
        version, (single,) = read_chain(whole)
        sizes = [len(r) for r in records(single)]
        # The limit fits the largest record alone. The writer must split as greedy packing in sorted order does.
        limit = 72 + max(sizes)
        expected = [[]]
        for size in sizes:
            if expected[-1] and 72 + sum(expected[-1]) + size > limit:
                expected.append([])
            expected[-1].append(size)
        assert len(expected) >= 3, expected

        pack = base / "split" / "compute-0.pack"
        built = check("--build", inputs, pack.parent, limit)
        assert built.returncode == 0 and f"{total} errors=0" in built.stdout, built

        def names():
            return sorted(f.name for f in pack.parent.glob("compute-0*.pack"))

        assert names() == sorted(part_path(pack, n).name for n in range(len(expected))), names()
        assert read_chain(pack)[0] == version
        payloads = read_chain(pack)[1]
        assert [[len(r) for r in records(x)] for x in payloads] == expected and max(map(len, payloads)) <= limit
        assert b"".join(b"".join(records(x)) for x in payloads) == b"".join(records(single))
        # Every record publishes, each key matches the live frontend and the unlimited pack.
        result = check(inputs, pack)
        assert result.returncode == 0 and f"{total} other=0" in result.stdout, result
        result = check("--same", inputs, pack, whole)
        assert result.returncode == 0 and "same=13" in result.stdout, result
        print(f"{len(payloads)} parts, limit {limit} bytes: {total} errors=0, same lookup results as one part")

        # Only a single record over the limit still fails, and alone.
        result = check("--build", inputs, base / "over", limit - 1)
        assert (result.returncode == 1 and "prepared=0 unsupported=12 errors=1" in result.stdout and
                result.stderr.count("invalid compute pack size") == 1), result

        saved = {n: part_path(pack, n).read_bytes() for n in range(len(payloads))}

        def restore():
            for f in pack.parent.glob("compute-0*.pack"):
                f.unlink()
            for n, data in saved.items():
                part_path(pack, n).write_bytes(data)

        def refused_with(message):
            result = check(inputs, pack)
            assert result.returncode == 1 and result.stderr.strip() == message, (message, result)
            restore()
            assert check(inputs, pack).returncode == 0
            print(f"refused: {message}")

        # The test's own chain writer reproduces the writer's bytes, so the crafted controls differ only as intended.
        write_chain(pack, version, payloads)
        assert all(part_path(pack, n).read_bytes() == data for n, data in saved.items())

        part_path(pack, 1).unlink()
        refused_with("missing, stale or damaged compute pack")
        # A valid part 1 from another pack (one record fewer) in place of this pack's part 1.
        other = base / "other" / "compute-0.pack"
        other.parent.mkdir()
        write_chain(other, version, [payloads[0], with_records(payloads[1], records(payloads[1])[:-1])] + payloads[2:])
        shutil.copyfile(part_path(other, 1), part_path(pack, 1))
        refused_with("missing, stale or damaged compute pack")
        write_chain(pack, version, payloads[:-1] + [with_records(payloads[-1], records(payloads[-1]) + records(payloads[0])[:1])])
        refused_with("invalid compute pack record")
        write_chain(pack, version, [payloads[0], payloads[1] + b"\0"] + payloads[2:])
        refused_with("trailing compute pack data")
        write_chain(pack, version, [payloads[0], struct.pack("<I", len(payloads) + 1) + payloads[1][4:]] + payloads[2:])
        refused_with("invalid compute pack part count")
        write_chain(pack, version, payloads, last=b"0" * 64)
        refused_with("invalid compute pack part")
        # A part past the count, left from an earlier, larger pack: refused; a rebuild removes it.
        extra = part_path(pack, len(payloads))
        shutil.copyfile(part_path(pack, 1), extra)
        result = check(inputs, pack)
        assert result.returncode == 1 and "stale compute pack part" in result.stderr, result
        built = check("--build", inputs, pack.parent, limit)
        assert built.returncode == 0 and not extra.exists() and check(inputs, pack).returncode == 0, built
        print("refused: stale compute pack part; rebuilt")
        # A smaller rebuild in the same cache removes the parts it no longer has.
        built = subprocess.run([cli, "--prepare-compute-pack", inputs, pack.parent, "0"], capture_output=True, text=True)
        assert built.returncode == 0 and names() == ["compute-0.pack"], (built, names())
        assert pack.read_bytes() == whole.read_bytes() and check(inputs, pack).returncode == 0
        print("one-part rebuild removed the other parts")
        # A prepared-1 pack (one file, [count][records]) is stale under prepared-2 and is rebuilt.
        old = base / "old" / "compute-0.pack"
        old.parent.mkdir()
        assert check("--old", whole, old).returncode == 0
        result = check(inputs, old)
        assert result.returncode == 1 and "missing, stale or damaged compute pack" in result.stderr, result
        built = subprocess.run([cli, "--prepare-compute-pack", inputs, old.parent, "0"], capture_output=True, text=True)
        assert built.returncode == 0 and check(inputs, old).returncode == 0, built
        print("refused: prepared-1 pack; rebuilt")


def hardware(cli, consumer, sdk):
    import startup_gfx2hlsl_compute_check as C
    from startup_compute_dispatch_check import dispatch, lines, prepare_case
    from startup_compute_dispatch_native_check import LOAD_X8, LOADS_X4
    from startup_stream_check import gfx2hlsl as G

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cache, env = prepare_case(work, "hardware")
        env.pop("X2W_NATIVE_COMPUTE_PACK", None)
        env["X2W_NATIVE_SHADERS"] = str(sdk)
        code_file = work / "program"
        original = code_file.read_bytes()
        assert original.count(LOAD_X8) == 1
        words, refused = dispatch(work, str(consumer), env, "dispatch")
        assert words == [C.SENTINEL] * C.WORDS and lines(refused, "unaligned descriptor table entry"), refused.stderr
        code_file.write_bytes(original.replace(LOAD_X8, LOADS_X4))
        words, result = dispatch(work, str(consumer), env, "dispatch-records32")
        print(result.stdout, end="")
        if lines(result, "the adapter has no 32-lane waves"):
            print("SKIP: native compute requires a 32-lane wave")
            sys.exit(77)
        assert words == C.expected("A") and lines(result, "outputs (frontend live)"), result.stderr
        build = subprocess.run([cli, "--prepare-compute-pack", cache, work / "pack", "0"], check=True,
                               capture_output=True, text=True)
        assert "prepared=1 unsupported=1 errors=0" in build.stdout, build.stdout
        env["X2W_NATIVE_COMPUTE_PACK"] = str(work / "pack" / "compute-0.pack")
        words, result = dispatch(work, str(consumer), env, "dispatch-records32")
        assert words == C.expected("A") and lines(result, "outputs (frontend prepared)"), result.stderr
        errors = [line for line in lines(result, "x2w-d3d12-debug ") if " sev=0 " in line or " sev=1 " in line]
        assert not errors, errors[0]
        layer = lines(result, "x2w-d3d12 debug layer: ")
        print("Debug layer:", "enabled" if layer and "0x00000000" in layer[0] else "unavailable")
        words, result = dispatch(work, str(consumer), env, "dispatch")
        assert words == [C.SENTINEL] * C.WORDS and lines(result, "refused:"), result.stderr
        env["X2W_D3D12_COMPUTE_OUTPUT_TRACE"] = "1"
        env.pop("X2W_COPIED_OBJECT_UAV", None)
        for mode in ("raw", "structured", "typed", "wrong-slot", "copied", "copied-whole"):
            words, result = dispatch(work, str(consumer), env, f"dispatch-uav-token-{mode}")
            expected = [C.SENTINEL] * C.WORDS
            if mode in ("raw", "structured", "typed"):
                expected[4:-4] = C.expected("A")[:-8]
                assert lines(result, "offset=16 bytes=1248 result=bound"), result.stderr
            elif mode == "wrong-slot":
                assert lines(result, "does not identify a slot-19 UAV"), result.stderr
            else:
                reason = ("an output UAV covers only part of a copied placement" if mode == "copied"
                          else "a whole copied output UAV requires X2W_COPIED_OBJECT_UAV")
                assert lines(result, reason), result.stderr
                assert lines(result, "use=copy-source-attempt") and not lines(result, "use=copy-read-recorded"), result.stderr
                assert lines(result, "use=map-guest-read-request") and lines(result, "x2w-compute-output-submit"), result.stderr
            assert words == expected, (mode, words[:16], expected[:16], result.stderr)
            errors = [line for line in lines(result, "x2w-d3d12-debug ") if " sev=0 " in line or " sev=1 " in line]
            assert not errors, errors[0]
            print(f"slot-19 {mode}: all {len(words)} readback words match")
        # Publish the reference artifact offline. A native refusal must still try the published shader.
        subprocess.run([sys.executable, "-B", G.__file__, "--pending", cache], check=True, capture_output=True,
                       env=dict(os.environ, X2W_DXC=str(sdk / "dxc.exe")))
        code_file.write_bytes(original)
        words, result = dispatch(work, str(consumer), env, "dispatch")
        assert words == C.expected("A") and lines(result, "unaligned descriptor table entry"), result.stderr
        assert lines(result, "Dispatch(3, 2, 2) translated"), result.stderr
        print(f"Direct and prepared dispatch matched {C.WORDS} words. Invalid binding preserved every sentinel.")
        print(f"Prepared refusal followed by published translation matched {C.WORDS} words.")


if __name__ == "__main__":
    if sys.argv[1] == "hardware":
        hardware(*(Path(a).resolve() for a in sys.argv[2:]))
    elif sys.argv[1] == "parts":
        parts(*(Path(a).resolve() for a in sys.argv[2:]))
    elif sys.argv[1] == "refusals":
        refusals(*(Path(a).resolve() for a in sys.argv[2:]))
    else:
        run(*(Path(a).resolve() for a in sys.argv[1:]))
