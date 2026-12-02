"""Direct compute ds_append outside virtual_waves (#3224, #2935).

usage:
  native_compute_ds_append_check.py controls <compile_dxil> <sdk>
  native_compute_ds_append_check.py <warp|hardware> <native_store_replay> <offscreen_check> <sdk>

ds_append (0x3e) atomically adds the active-lane count to the LDS counter at
the encoded offset and returns the old counter value to every lane: the
wave64 path counts both EXEC words and rendezvous both split waves before
the leader appends, then broadcasts through the wave exchange; a native
wave32 (or narrow guest wave64) counts EXEC_LO only and broadcasts with
waveReadLaneAt from lane 0. The wave32 path emits no workgroup barrier, so
a divergent per-wave branch around the append cannot deadlock. ds_consume
(0x3d) stays refused.

The counter address is the static instruction offset only: the lowering
never reads M0, so a nonzero M0 is silently ignored and the counter is
assumed at LDS byte `offset` with M0 == 0 in every direct mode
(virtual_waves, converged wave64, native wave32 / narrow wave64).

The wave32 dispatch runs two waves per group over one counter at LDS word 0:
append A has lane 0 masked off (31 active lanes per wave, the inactive
leader still appends), append B has no active lane (the counter must not
move and the destination keeps its sentinel), and append C sits behind a
divergent s_cbranch_execz so only wave 0 appends (32 lanes). The two waves
race in append A, so each group's pair of broadcast old values is {0, 31}
in an unknown order; the final counter is 94. The wave64 dispatch uses an
asymmetric EXEC (EXEC_LO 0xAAAAAAAA, EXEC_HI 0x55555555, 32 active lanes);
its old value is 0 and its final counter is 32.
"""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from native_compute_clear_check import write_request
from native_dpp_mirror_check import vop2
from native_gather_lod_check import render
from native_scalar_lds_check import ds, scalar, sop1, vmove


ZERO, ONE, NEG_ONE, LITERAL = 128, 129, 193, 255
EXEC_LO, EXEC_HI = 126, 127
GUARD_WORDS, OUTPUT_WORDS = 8, 2064
THREADS, PLANE_BYTES = 64, 512
LDS_WORDS = 128
SENTINEL = 0x69696969
END = 0xBF810000
EXEC64 = 0x55555555AAAAAAAA


def word_index(group, lane, plane):
    # One plane holds both groups (128 words); a group holds 64 lanes.
    return GUARD_WORDS + plane * 2 * THREADS + group * THREADS + lane


def ds_append(dst, offset=0):
    return ds(0x3E, 0, dst=dst, offset=offset)


def store(vgpr, plane):
    return [0xE0701000 | plane * PLANE_BYTES, 0x80080008 | vgpr << 8]


def sopp(op, words, at, target):
    words[at] = 0xBF800000 | op << 16 | ((target - (at + 1)) & 0xFFFF)


def request(work, root, wave_size, threads, words, lds_words=LDS_WORDS):
    z = 1 | (1 << 20 if wave_size == 32 else 0)
    rsrc2 = 0x8A | ((lds_words // 128) << 15)
    sa = struct.pack("<7I", 0, 0, 0, threads | (1 << 16), z, 0, rsrc2)
    return write_request(work, words, root, sa)


def prologue():
    # s20:21 is the root table, s[32:35] the output UAV descriptor, v8 the
    # store byte offset: 256 bytes per group plus 4 bytes per lane.
    return [sop1(3, 20, 4), sop1(3, 21, ZERO),
            0xF4080000 | 32 << 6 | 10, 0xFA000020, 0xBF8CC07F,
            scalar(0x1E, 7, 5, ZERO + 8), vop2(0x1A, 8, ZERO + 2, 0), vop2(0x25, 8, 7, 8)]


def minimal_program():
    # One append and one store, no barrier, for the compile-only IR checks.
    return prologue() + [vmove(1, LITERAL), SENTINEL, *ds_append(1, 0),
                         *store(1, 0), END]


def program_wave32():
    words = prologue()
    words += [vmove(1, LITERAL), SENTINEL, vmove(2, LITERAL), SENTINEL,
              vmove(3, LITERAL), SENTINEL, vmove(10, ZERO), vmove(11, ZERO)]
    # LDS[0] = 0, then every wave meets at the barrier before appending.
    words += [*ds(0x0D, 10, 11, offset=0), 0xBF8A0000]
    # Append A: lane 0 masked off, so the inactive leader still appends 31.
    words += [sop1(3, EXEC_LO, LITERAL), 0xFFFFFFFE, sop1(3, EXEC_HI, ZERO),
              *ds_append(1, 0)]
    # Append B: no active lane, so the counter must not move and v2 keeps its sentinel.
    words += [sop1(3, EXEC_LO, ZERO), *ds_append(2, 0)]
    # Append C: only wave 0 (first lane id below 32) keeps EXEC set; wave 1
    # reaches s_cbranch_execz with EXEC clear and skips the append. If the
    # lowering emitted a workgroup barrier here, wave 0 would wait forever.
    words += [sop1(3, EXEC_LO, NEG_ONE),
              0x7E2C0500,  # v_readfirstlane_b32 s22, v0
              0xBF068016]  # s_cmp_eq_u32 s22, 0
    scc1_at = len(words)
    words.append(0)
    words += [sop1(3, EXEC_LO, ZERO)]
    keep = len(words)
    execz_at = len(words)
    words.append(0)
    words += [*ds_append(3, 0)]
    skip = len(words)
    sopp(5, words, scc1_at, keep)
    sopp(8, words, execz_at, skip)
    words += [sop1(3, EXEC_LO, NEG_ONE), 0xBF8A0000,
              *ds(0x36, 10, dst=11, offset=0),
              *store(1, 0), *store(2, 1), *store(3, 2), *store(11, 3), END]
    return words


def program_wave64():
    words = prologue()
    words += [vmove(1, LITERAL), SENTINEL, vmove(10, ZERO), vmove(11, ZERO),
              *ds(0x0D, 10, 11, offset=0), 0xBF8A0000,
              sop1(3, EXEC_LO, LITERAL), 0xAAAAAAAA,
              sop1(3, EXEC_HI, LITERAL), 0x55555555,
              *ds_append(1, 0),
              sop1(4, EXEC_LO, NEG_ONE), 0xBF8A0000,
              *ds(0x36, 10, dst=11, offset=0),
              *store(1, 0), *store(11, 1), END]
    return words


def expected_wave32(old):
    # old[group][wave]: the broadcast old value append A returned in that wave.
    expected = [SENTINEL] * OUTPUT_WORDS
    for group in range(2):
        for lane in range(THREADS):
            wave = lane // 32
            expected[word_index(group, lane, 0)] = SENTINEL if lane % 32 == 0 else old[group][wave]
            expected[word_index(group, lane, 1)] = SENTINEL
            expected[word_index(group, lane, 2)] = 62 if wave == 0 else SENTINEL
            expected[word_index(group, lane, 3)] = 94
    return expected


def expected_wave64():
    expected = [SENTINEL] * OUTPUT_WORDS
    count = 32
    for group in range(2):
        for lane in range(THREADS):
            active = (EXEC64 >> lane) & 1
            expected[word_index(group, lane, 0)] = 0 if active else SENTINEL
            expected[word_index(group, lane, 1)] = count
    return expected


def compile_dxil(cli, sdk, work, root, label, wave_size, threads, words):
    marker = request(work, root, wave_size, threads, words)
    output = marker.with_suffix(f".{label}.cso")
    result = subprocess.run([cli, sdk, work / "cache", "gfx1013-direct-cs@0", marker, output],
                            capture_output=True, text=True)
    assert result.returncode == 0 and output.is_file(), (label, result.stdout, result.stderr)
    dump = subprocess.run([Path(sdk) / "dxc.exe", "-dumpbin", output],
                          capture_output=True, text=True, check=True).stdout
    return dump


def controls(cli, sdk, work, root):
    # Native wave32: one unaryBits on EXEC_LO, one waveReadLaneAt broadcast,
    # and no workgroup barrier anywhere in the shader. Count the call
    # instructions, not the bare op names: `dxc.exe -dumpbin` also prints a
    # module-level `declare` line per op, so the bare counts are calls + 1.
    dump32 = compile_dxil(cli, sdk, work, root, "wave32", 32, 32, minimal_program())
    assert dump32.count("call i32 @dx.op.unaryBits.i32") == 1, dump32
    assert dump32.count("call i32 @dx.op.waveReadLaneAt.i32") == 1, dump32
    assert "dx.op.barrier" not in dump32, dump32
    # Narrow guest wave64 (32 threads, no wave32 flag) lowers the same way.
    dump_narrow = compile_dxil(cli, sdk, work, root, "narrow", 64, 32, minimal_program())
    assert dump_narrow.count("call i32 @dx.op.unaryBits.i32") == 1, dump_narrow
    assert dump_narrow.count("call i32 @dx.op.waveReadLaneAt.i32") == 1, dump_narrow
    assert "dx.op.barrier" not in dump_narrow, dump_narrow
    # Converged wave64: both EXEC words counted, the old value broadcast
    # through the wave exchange, and the pre-append barrier kept.
    dump64 = compile_dxil(cli, sdk, work, root, "wave64", 64, 64, minimal_program())
    assert dump64.count("call i32 @dx.op.unaryBits.i32") == 2, dump64
    assert dump64.count("call i32 @dx.op.waveReadLaneAt.i32") == 0, dump64
    assert "waveExchange" in dump64, dump64
    assert "dx.op.barrier" in dump64, dump64

    refused = (
        # Bit 16 is refused by the same guard, but the real RDNA2 GDS bit
        # is bit 17 (0x20000): `ds_append v24 offset:12 gds` is 0xd8fa000c.
        # Narrowing (i.a & 0x30000) to either single bit must fail one case.
        ("gds-bit16", 32, 32, [0xD8000000 | 0x3E << 18 | 0x10000, 1 << 24, END],
         LDS_WORDS, "invalid local append counter"),
        ("gds", 32, 32, [0xD8000000 | 0x3E << 18 | 0x20000, 1 << 24, END],
         LDS_WORDS, "invalid local append counter"),
        # A low i.b bit pins (i.b & 0xffffff): every other refusal has
        # i.b == 1 << 24, so dropping that term would pass this case.
        ("low-ib", 32, 32, [0xD8000000 | 0x3E << 18, (1 << 24) | 1, END],
         LDS_WORDS, "invalid local append counter"),
        ("unaligned", 32, 32, [0xD8000000 | 0x3E << 18 | 2, 1 << 24, END],
         LDS_WORDS, "invalid local append counter"),
        ("oob", 32, 32, [0xD8000000 | 0x3E << 18 | 512, 1 << 24, END],
         LDS_WORDS, "invalid local append counter"),
        ("consume", 32, 32, [0xD8000000 | 0x3D << 18, 1 << 24, END],
         LDS_WORDS, "unsupported local DS opcode 61"),
        ("no-lds", 32, 32, [0xD8000000 | 0x3E << 18, 1 << 24, END],
         0, "LDS instruction without allocation"),
    )
    for label, wave_size, threads, words, lds_words, error in refused:
        marker = request(work, root, wave_size, threads, words, lds_words)
        output = marker.with_suffix(f".refused-{label}.cso")
        result = subprocess.run([cli, sdk, work / "cache", "gfx1013-direct-cs@0", marker, output],
                                capture_output=True, text=True)
        assert result.returncode != 0 and error in result.stdout + result.stderr, (
            label, result.stdout, result.stderr)
        assert not output.exists(), output

    print("compiled ds_append in wave32, narrow wave64 and converged wave64 "
          "(wave32: unaryBits x1, waveReadLaneAt x1, no barrier; wave64: "
          "unaryBits x2, waveExchange, barrier kept); 7 invalid forms "
          "refused")
    return 0


def run_dispatch(replay, sdk, work, root, label, wave_size, threads, words):
    marker = request(work, root, wave_size, threads, words)
    output = work / f"{label}.bin"
    result = subprocess.run([replay, sdk, marker, work / "cache", "0", output, "--direct"])
    if result.returncode == 77:
        return 77, None
    result.check_returncode()
    return 0, list(struct.unpack(f"<{OUTPUT_WORDS}I", output.read_bytes()))


def check_wave32(replay, sdk, work, root):
    status, actual = run_dispatch(replay, sdk, work, root, "wave32", 32, THREADS, program_wave32())
    if status == 77:
        return 77
    # Append A: each wave's active lanes share one broadcast old value; the
    # two waves raced, so each group's pair is {0, 31} in an unknown order.
    old = {}
    for group in range(2):
        pair = []
        for wave in range(2):
            values = {actual[word_index(group, wave * 32 + lane, 0)] for lane in range(1, 32)}
            assert len(values) == 1, (group, wave, values)
            pair.append(values.pop())
        assert sorted(pair) == [0, 31], (group, pair)
        old[group] = pair
        for wave in range(2):
            assert actual[word_index(group, wave * 32, 0)] == SENTINEL, (group, wave)
    expected = expected_wave32(old)
    assert actual == expected, [(i, actual[i], expected[i]) for i, (a, b) in
                                enumerate(zip(actual, expected)) if a != b][:10]
    print("wave32: two waves appended 31 each (old values {0, 31}), count==0 "
          "append left the counter alone, divergent execz append added 32 "
          "in wave 0 only, final counter 94")
    return 0


def check_wave64(replay, sdk, work, root):
    status, actual = run_dispatch(replay, sdk, work, root, "wave64", 64, THREADS, program_wave64())
    if status == 77:
        return 77
    expected = expected_wave64()
    assert actual == expected, [(i, actual[i], expected[i]) for i, (a, b) in
                                enumerate(zip(actual, expected)) if a != b][:10]
    print("wave64: asymmetric EXEC (16 + 16 lanes) appended 32, old value 0 "
          "on every active lane, final counter 32")
    return 0


def run_adapter(replay, renderer, sdk, work, root, adapter):
    wave = render(renderer, adapter, '--shader-wave32')
    assert wave.returncode == 0, wave.stdout + wave.stderr
    for check in (check_wave32, check_wave64):
        status = check(replay, sdk, work, root)
        if status == 77:
            return 77
    print(f"native_compute_ds_append: PASS on {adapter}")
    return 0


def main(*argv):
    mode = argv[0] if argv else ""
    if mode == "controls":
        if len(argv) != 3:
            raise SystemExit("usage: native_compute_ds_append_check.py controls <compile_dxil> <sdk>")
    elif mode in ("warp", "hardware"):
        if len(argv) != 4:
            raise SystemExit("usage: native_compute_ds_append_check.py <warp|hardware> "
                             "<native_store_replay> <offscreen_check> <sdk>")
    else:
        raise SystemExit("usage: native_compute_ds_append_check.py controls <compile_dxil> <sdk> | "
                         "native_compute_ds_append_check.py <warp|hardware> "
                         "<native_store_replay> <offscreen_check> <sdk>")
    # controls takes <compile_dxil> <sdk>; warp/hardware take
    # <native_store_replay> <offscreen_check> <sdk>.
    sdk = argv[2] if mode == "controls" else argv[3]
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        shader = work / "root.hlsl"
        shader.write_text('#define SIG "DescriptorTable(UAV(u0,numDescriptors=8))"')
        root = work / "root.bin"
        subprocess.run([Path(sdk) / "dxc.exe", "-T", "rootsig_1_1", "-E", "SIG",
                        "-Fo", root, shader], check=True)
        root = root.read_bytes()
        if mode == "controls":
            return controls(argv[1], argv[2], work, root)
        return run_adapter(argv[1], argv[2], argv[3], work, root, mode)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
