"""Compile source-built partial-wave requests and compare raw UAVs with a CPU reference."""
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from native_compute_clear_check import write_request
from native_direct_container_check import words
from native_lane_access_check import readfirstlane, readlane, vop2, writelane
from native_scalar_lds_check import ds, sop1, vmove


END, BARRIER = 0xBF810000, 0xBF8A0000
EXEC, VCC, ZERO = 126, 106, 128
SENTINEL, CAPACITY = 0xC5C5C5C5, 320
FULL = 0xFFFFFFFF
DIRECT = "gfx1013-direct-cs@0"


def request(work, root, shape, width, code, *, lds=False):
    x, y, z = shape
    axes = 2 if z > 1 else int(y > 1)
    # s4 is the descriptor table, s5 holds TG_SIZE_EN. Use one LDS block if needed.
    flags = 0x40A | axes << 11 | int(lds) << 15
    state = words(0, 0, 0, x | y << 16, z | int(width == 32) << 20, 0, flags)
    return write_request(work, [*code, END], root, state)


def setup(shape, fields):
    x, y, z = shape
    code = [sop1(3, 20, 4), sop1(3, 21, ZERO), 0xF408080A, 0xFA000020]
    # v0 = x + X * (y + Y * z), v8 = byte address of the lane's output.
    if z > 1:
        code += [vop2(0xB, 2, ZERO + y, 2), vop2(0x25, 1, 258, 1)]
    if y > 1 or z > 1:
        code += [vop2(0xB, 1, ZERO + x, 1), vop2(0x25, 0, 257, 0)]
    return code + [vop2(0xB, 8, ZERO + fields * 4, 0)]


def store(slot, vgpr):
    return [0xE0701000 | 4 * slot, 0x80080008 | vgpr << 8]


def alu(shape):
    return setup(shape, 1) + [vop2(0x1D, 3, ZERO + 23, 0), *store(0, 3)]


def lds_reverse(shape):
    count = math.prod(shape)
    return setup(shape, 1) + [
        sop1(3, 10, 255), count - 1,          # v9 = byte address of the reversed thread
        vop2(0x26, 9, 10, 0), vop2(0x1A, 9, ZERO + 2, 9),
        *ds(0x0D, 8, 0), BARRIER, *ds(0x36, 9, dst=3), *store(0, 3),
    ]


def mbcnt(op, dst, mask, addend):
    return [0xD4000000 | op << 16 | dst, mask | addend << 9]


def masks32(shape, *, mutant=False):
    code = [sop1(3, EXEC, 193)] if mutant else []
    return code + setup(shape, 4) + [
        sop1(0xF, 10, EXEC), vmove(3, 10), *store(0, 3),
        *mbcnt(0x365, 3, EXEC, ZERO), *store(1, 3),
        # Deliberately set all raw EXEC bits before balloting. Padding must
        # remain ineligible even after the scalar instruction.
        sop1(3, EXEC, 193),
        vop2(0x1B, 4, ZERO + 1, 0), 0x7D840880,  # v_cmp_eq_u32 0, v4
        vmove(3, ZERO + 1), vop2(1, 3, ZERO, 3), *store(2, 3),
        sop1(0x3C, 12, VCC),                     # s_and_saveexec_b32
        0x7DAA0080,                              # v_cmpx_ne_u32 0, v0
        sop1(0xF, 10, EXEC), vmove(3, 10), *store(3, 3),
        sop1(3, EXEC, 12),
    ]


def entry_masks(shape):
    return setup(shape, 3) + [
        vmove(3, EXEC), *store(0, 3), vmove(3, EXEC + 1), *store(1, 3),
        vmove(3, 5), *store(2, 3),
    ]


def exchange64(shape):
    return setup(shape, 3) + [
        *mbcnt(0x365, 3, EXEC, ZERO), *mbcnt(0x366, 3, EXEC + 1, 259), *store(0, 3),
        # Ballot across both halves with raw EXEC set to all ones. The scalar
        # count must exclude physical padding, including a fully padded half.
        sop1(4, EXEC, 193), 0x7D8A0080,  # v_cmp_ne_u32 0, v0
        sop1(0x10, 10, VCC), vmove(3, 10), *store(1, 3),
        readfirstlane(10, 0), vmove(3, 10), *store(2, 3),
    ]


def lanes32(shape):
    # EXEC is empty during the write and read. Lane 1 exists in every wave.
    return setup(shape, 1) + [
        vmove(3, 256), sop1(3, EXEC, ZERO), *writelane(3, ZERO + 42, ZERO + 1),
        *readlane(10, 3, ZERO + 1), sop1(3, EXEC, 193), vmove(3, 10), *store(0, 3),
    ]


def lanes64(shape):
    return setup(shape, 2) + [
        # Lane 35 is the last valid lane in the guest tail. The read
        # has to return it to the lower half of the same guest wave.
        vmove(3, 256), *writelane(3, ZERO + 42, ZERO + 35),
        *readlane(10, 3, ZERO + 35), vmove(3, 10), *store(0, 3),
        # Lane 63 exists in the full wave. The tail has no valid EXEC
        # bits here, so it must use the existing empty-EXEC fallback.
        sop1(3, 12, ZERO), sop1(3, 13, 255), 0x80000000, sop1(4, EXEC, 12),
        readfirstlane(10, 0), sop1(4, EXEC, 193), vmove(3, 10), *store(1, 3),
    ]


def dpp(shape):
    # Swap adjacent lanes inside each quad (quad_perm:[1,0,3,2]).
    return setup(shape, 1) + [vmove(3, ZERO), vop2(0x1C, 3, 250, 3), 0xFF00B100, *store(0, 3)]


def cases():
    for shape in ((48, 1, 1), (70, 1, 1), (10, 5, 1), (5, 5, 2)):
        n = math.prod(shape)
        yield "alu", shape, 32, alu(shape), [[i ^ 23] for i in range(n)]
    for shape in ((48, 1, 1), (70, 1, 1)):
        n = math.prod(shape)
        expected = []
        for i in range(n):
            base = i // 32 * 32
            count = min(32, n - base)
            selected = i != 0 and i % 2 == 0
            expected.append([count, i % 32, int(i % 2 == 0),
                             (count + 1) // 2 - int(base == 0) if selected else SENTINEL])
        yield "masks", shape, 32, masks32(shape), expected
        if n == 48:
            yield "full_exec_control", shape, 32, masks32(shape, mutant=True), expected
    shape = (70, 1, 1)
    yield "lane_access", shape, 32, lanes32(shape), [[42]] * math.prod(shape)
    yield "entry_masks", shape, 32, entry_masks(shape), [
        [(1 << min(32, 70 - i // 32 * 32)) - 1, 0, 3 | (i // 32) << 6 | int(i < 32) << 31]
        for i in range(70)
    ]
    shape = (48, 1, 1)
    yield "quad_dpp", shape, 32, dpp(shape), [[i ^ 1] for i in range(48)]
    for width, shape in ((32, (70, 1, 1)), (64, (100, 1, 1))):
        n = math.prod(shape)
        yield "lds", shape, width, lds_reverse(shape), [[n - 1 - i] for i in range(n)]
    for n in (80, 96, 100):
        shape = (n, 1, 1)
        masks, exchange = [], []
        for i in range(n):
            wave, lane = divmod(i, 64)
            count = min(64, n - 64 * wave)
            mask = (1 << count) - 1
            masks.append([mask & FULL, mask >> 32, 2 | wave << 6 | int(not wave) << 31])
            exchange.append([lane, count - int(not wave), wave * 64])
        yield "entry_masks", shape, 64, entry_masks(shape), masks
        yield "exchange", shape, 64, exchange64(shape), exchange
    shape = (100, 1, 1)
    yield "lane_access", shape, 64, lanes64(shape), [[42, 63 if i < 64 else 64] for i in range(100)]


def compile_case(cli, sdk, work, marker, output, profile=DIRECT):
    return subprocess.run([cli, sdk, work / "cache", profile, marker, output],
                          capture_output=True, text=True, timeout=30)


def refusals(cli, sdk, work, root):
    for width, n, code, reason, profile in (
        (32, 48, alu((48, 1, 1)), "partial final wave in multi-wave group", "gfx1013-compute-wave32@0"),
        (32, 70, [vmove(3, ZERO), *readlane(10, 3, ZERO + 6)], "lane read/write needs full waves", DIRECT),
        (64, 80, [vmove(3, ZERO), *readlane(10, 3, ZERO + 16)], "lane read/write needs full waves", DIRECT),
        (64, 96, [vmove(3, ZERO), sop1(3, 10, ZERO), *writelane(3, ZERO, 10)],
         "lane read/write needs full waves", DIRECT),
        (64, 96, [0xBF880001, readfirstlane(10, 0)], "partial wave64 requires converged group control flow", DIRECT),
        (32, 48, [0xBF880001, BARRIER], "partial final wave barrier requires converged group control flow", DIRECT),
        (64, 96, ds(0x3E, 0, dst=3), "ds_append is unsupported with a partial final wave", DIRECT),
        (32, 70, ds(0x35, 0, dst=3), "DS lane permutation is unsupported with a partial final wave", DIRECT),
        (32, 70, ds(0xB3, 0, dst=3), "DS lane permutation is unsupported with a partial final wave", DIRECT),
        (32, 70, dpp((70, 1, 1)), "DPP quad_perm needs a thread count divisible by four", DIRECT),
    ):
        marker = request(work, root, (n, 1, 1), width, code, lds=True)
        output = work / "refused.cso"
        result = compile_case(cli, sdk, work, marker, output, profile)
        assert result.returncode and reason in result.stderr and not output.exists(), (
            width, n, reason, result.stdout, result.stderr)


def manifest(cli, sdk, work, root):
    live = work / "runtime"
    live.mkdir()
    shape = (10, 5, 1)
    marker = request(live, root, shape, 32, alu(shape))
    result = subprocess.run([cli, sdk, work / "cache", DIRECT, "--requests", live, live],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0 and "requests=1 compiled=1 refused=0" in result.stdout, (
        result.stdout, result.stderr)
    key = marker.stem[4:]
    lines = (live / f"{key}.txt").read_text(encoding="ascii").splitlines()
    assert "group 10 5 1" in lines and (live / f"{key}.cs.cso").is_file(), lines
    print("Runtime manifest published with the original 10x5x1 guest dimensions")


def main(cli, sdk, *gpu):
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        dxc = Path(sdk) / "dxc.exe"
        source, root_file = work / "root.hlsl", work / "root.bin"
        source.write_text('#define SIG "DescriptorTable(UAV(u0,numDescriptors=8))"', encoding="ascii")
        subprocess.run([dxc, "-T", "rootsig_1_1", "-E", "SIG", "-Fo", root_file, source], check=True, timeout=30)
        root = root_file.read_bytes()
        if gpu:
            renderer, adapter = gpu
            probe = subprocess.run([renderer, adapter, "--shader-wave32"], timeout=30)
            if probe.returncode == 77:
                return 77
            probe.check_returncode()
        else:
            refusals(cli, sdk, work, root)
            manifest(cli, sdk, work, root)
        for test, shape, width, code, rows in cases():
            name = f"{test}-wave{width}-{shape[0]}x{shape[1]}x{shape[2]}"
            marker = request(work, root, shape, width, code, lds=test == "lds")
            shader = work / f"{name}.cso"
            result = compile_case(cli, sdk, work, marker, shader)
            assert result.returncode == 0 and shader.is_file(), (name, result.stdout, result.stderr)
            if gpu:
                expected = [word for row in rows for word in row]
                assert len(expected) < CAPACITY
                case = work / "expected.bin"
                case.write_bytes(words(1, *expected, *([SENTINEL] * (CAPACITY - len(expected)))))
                result = subprocess.run([renderer, adapter, "--compute-store-sized-case", shader, case],
                                        capture_output=True, text=True, timeout=30)
                if test == "full_exec_control":
                    assert result.returncode and "word=128 expected=00000010 actual=00000020" in result.stderr, (
                        name, result.stdout, result.stderr)
                    print(f"{name}: caught full EXEC at the first tail word")
                else:
                    assert result.returncode == 0 and "compared_words=320 mismatches=0" in result.stdout, (
                        name, result.stdout, result.stderr)
                    print(f"{name}: {len(expected)} output words and {CAPACITY - len(expected)} guards matched")
            else:
                dump = subprocess.check_output([dxc, "-dumpbin", shader], text=True, timeout=30)
                host_threads = (math.prod(shape) + width - 1) // width * width
                assert f"; NumThreads=({host_threads},1,1)" in dump, name
                if test == "lds":
                    assert "@lds" in dump and "dx.op.barrier" in dump, name
                if test == "exchange":
                    assert "@waveExchange" in dump and "dx.op.waveActiveBallot" in dump, name
                if test == "masks" and width == 32:
                    assert "dx.op.waveActiveBallot" in dump and "dx.op.unaryBits.i32" in dump, name
                print(f"{name}: padded DXIL shape and required instructions validated")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
