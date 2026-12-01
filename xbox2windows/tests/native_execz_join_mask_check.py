"""Compile and replay an EXECZ join that masks a conditional SGPR pair."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from native_scalar_lds_check import scalar, sop1, vmove
from native_wave64_exec_salu_check import (
    END, EXEC, GROUP_STRIDE_WORDS, GUARD_WORDS, OUTPUT_WORDS, SENTINEL,
    ZERO, compile_request, request,
)


MOV_B32, MOV_B64 = 3, 4
AND_B32, AND_B64, OR_B64, CSELECT_B32 = 0x0E, 0x0F, 0x11, 0x0A
PAIR, SAVED_EXEC, SCC = 16, 10, 26
PLANE_WORDS = 2 * GROUP_STRIDE_WORDS
EXEC_LO, EXEC_HI = 0x3C, 0x2A
PAIR_LO, PAIR_HI = 0x15, 0x18
# (guest wave size, local threads, low EXEC word for group 1)
PROFILES = ((64, 64, EXEC_LO), (64, 64, 0), (32, 32, EXEC_LO), (64, 32, EXEC_LO))


def store(vgpr, plane):
    return [0xE0701000 | (4 * PLANE_WORDS * plane), 0x80080008 | vgpr << 8]


def program(wave_size, threads, exec_lo, case="and"):
    split_wave = wave_size == 64 and threads == 64
    # s4 is the UAV table, s5 is group.x, and v0 is local.x.
    # Compute every lane's address before narrowing EXEC.
    code = [
        sop1(MOV_B32, 20, 4), sop1(MOV_B32, 21, ZERO),
        0xF408080A, 0xFA000020,  # s_load_dwordx4 s[32:35], s[20:21], 0x20
        scalar(0x1E, 7, 5, ZERO + 9),  # s_lshl_b32 s7, s5, 9
        0x34100082,  # v_lshlrev_b32 v8, 2, v0
        0x4A101007,  # v_add_nc_u32 v8, s7, v8
        sop1(MOV_B64, SAVED_EXEC, EXEC),
        0xBF068005,  # s_cmp_eq_u32 s5, 0
        scalar(CSELECT_B32, 8, ZERO, ZERO + exec_lo),
    ]
    if split_wave:
        code += [scalar(CSELECT_B32, 9, ZERO, ZERO + EXEC_HI), sop1(MOV_B64, EXEC, 8)]
    else:
        code += [sop1(MOV_B32, EXEC, 8)]  # Keep the initialized zero EXEC_HI.
        if wave_size == 64:
            # CMPX clears the artificial high word without narrowing lanes 0..31 further.
            code += [sop1(MOV_B32, EXEC + 1, ZERO + 1), 0x7DAA00A0]  # v_cmpx_ne_u32 32, v0
    if case == "live-exec-hi":
        code += [sop1(MOV_B32, EXEC + 1, ZERO + 1)]
    if case == "symbolic-on-skip":
        code += [sop1(MOV_B32, PAIR, 4)]  # s16 otherwise denotes a descriptor table.

    pair = PAIR + (case == "unaligned-source")
    block = [sop1(MOV_B32, pair, ZERO + PAIR_LO)]
    if case != "missing-high":
        block += [sop1(MOV_B32, pair + 1, ZERO + PAIR_HI)]
    if case == "extra-edge":
        code += [0xBF840000 | (1 + len(block))]  # SCC0 can also jump straight to the join.
    branch = {"scc-skip": 0xBF850000, "execnz-skip": 0xBF890000}.get(case, 0xBF880000)
    code += [branch | len(block), *block]
    if case == "restored-exec":
        code += [sop1(MOV_B64, EXEC, SAVED_EXEC)]

    read_pc = 4 * len(code)
    op = OR_B64 if case == "or" else AND_B64
    dst = 25 if case == "unaligned-destination" else EXEC
    mask = SAVED_EXEC if case == "wrong-mask" else EXEC
    # Cover both commuted forms. EXEC is also the destination on valid cases.
    srcs = (mask, pair) if split_wave and case != "wrong-mask" else (pair, mask)
    code += [scalar(op, dst, *srcs)]
    if case == "later-use":
        read_pc = 4 * len(code)
        code += [scalar(AND_B32, 24, pair, ZERO + 1)]
    code += [
        0xBF8CC07F,  # s_waitcnt lgkmcnt(0)
        *store(0, 0),  # Only the surviving lanes store their original local IDs.
        sop1(MOV_B64, 24, EXEC),
        scalar(CSELECT_B32, SCC, ZERO + 1, ZERO),
        sop1(MOV_B64, EXEC, SAVED_EXEC),
    ]
    for plane, src in enumerate((24, 25, SCC), start=1):
        code += [vmove(1, src), *store(1, plane)]
    return code + [END], read_pc, pair


def expected_words(threads, exec_lo):
    expected = [SENTINEL] * OUTPUT_WORDS
    for group in range(2):
        lo = (exec_lo & PAIR_LO) if group else 0
        hi = (EXEC_HI & PAIR_HI) if group and threads == 64 else 0
        for lane in range(threads):
            index = GUARD_WORDS + group * GROUP_STRIDE_WORDS + lane
            if (lo | (hi << 32)) & (1 << lane):
                expected[index] = lane
            for plane, value in enumerate((lo, hi, int(bool(lo | hi))), start=1):
                expected[index + plane * PLANE_WORDS] = value
    return expected


def controls(cli, sdk, work, root):
    cache = work / "cache"
    for wave_size, threads, exec_lo in PROFILES:
        code, _, _ = program(wave_size, threads, exec_lo)
        marker = request(work, root, wave_size, threads, code)
        output, result = compile_request(cli, sdk, cache, marker)
        assert result.returncode == 0 and output.read_bytes().startswith(b"DXBC"), (
            wave_size, threads, exec_lo, result.stdout, result.stderr)
    for case in (
        "or", "wrong-mask", "missing-high", "scc-skip", "execnz-skip", "extra-edge",
        "symbolic-on-skip", "restored-exec", "later-use", "unaligned-source",
        "unaligned-destination", "live-exec-hi",
    ):
        wave_size = 32 if case == "live-exec-hi" else 64
        code, pc, pair = program(wave_size, wave_size, EXEC_LO, case)
        marker = request(work, root, wave_size, wave_size, code)
        output, result = compile_request(cli, sdk, cache, marker)
        error = f"native compute +0x{pc:x}: unbound numeric SGPR s{pair}"
        assert result.returncode and error in result.stdout + result.stderr, (
            case, error, result.stdout, result.stderr)
        assert not output.exists(), (case, output)
        print(f"{case}: {error}")
    return 0


def readback(replay, sdk, work, root, adapter):
    mode = "--direct-warp" if adapter == "warp" else "--direct"
    for wave_size, threads, exec_lo in PROFILES:
        code, _, _ = program(wave_size, threads, exec_lo)
        marker = request(work, root, wave_size, threads, code)
        output = marker.with_suffix(".bin")
        result = subprocess.run([replay, sdk, marker, work / "cache", "0", output, mode])
        if result.returncode == 77:
            return 77
        result.check_returncode()
        actual = struct.unpack(f"<{OUTPUT_WORDS}I", output.read_bytes())
        for index, (got, want) in enumerate(zip(actual, expected_words(threads, exec_lo))):
            assert got == want, (adapter, wave_size, threads, exec_lo, index, hex(got), hex(want))
        print(f"{adapter} wave{wave_size}, {threads} threads, initial low mask {exec_lo:#x}: both groups matched")
    return 0


def main(mode, cli, replay, sdk):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        source, root_file = work / "root.hlsl", work / "root.bin"
        source.write_text('#define SIG "DescriptorTable(UAV(u0,numDescriptors=8))"')
        subprocess.run([Path(sdk) / "dxc.exe", "-T", "rootsig_1_1", "-E", "SIG",
                        "-Fo", root_file, source], check=True)
        root = root_file.read_bytes()
        if mode == "controls":
            return controls(cli, sdk, work, root)
        return readback(replay, sdk, work, root, mode)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
