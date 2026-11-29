"""Compile and replay s_quadmask_b64 with VCC as destination and VCC/EXEC as 64-bit sources."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from native_scalar_lds_check import scalar, sop1, vmove
from native_wave64_exec_salu_check import (
    END, EXEC, GROUP_STRIDE_WORDS, GUARD_WORDS, NEG_ONE, OUTPUT_WORDS,
    SENTINEL, VCC, ZERO, compile_request, request,
)


QUADMASK_B64 = 0x2D
MOV_B32, MOV_B64, LITERAL = 3, 4, 255
M0, SCC_OUT = 124, 26
MASK32, MASK64 = (1 << 32) - 1, (1 << 64) - 1
PLANE_WORDS = 2 * GROUP_STRIDE_WORDS
# (label, source register, source lo, source hi, destination register).
# out_lo packs quadmask32(lo) in bits 0..7 and quadmask32(hi) in bits 8..15;
# out_hi is always 0 and SCC = (out_lo != 0).
CASES = (
    ("exec_zero", EXEC, 0x00000000, 0x00000000, 24),
    ("exec_lo_quad0", EXEC, 0x00000001, 0x00000000, 24),
    ("exec_hi_quad8", EXEC, 0x00000000, 0x00000001, 24),
    ("exec_mixed", EXEC, 0x01020408, 0x10204080, 24),
    ("exec_all", EXEC, 0xFFFFFFFF, 0xFFFFFFFF, 24),
    ("vcc_zero", VCC, 0x00000000, 0x00000000, 24),
    ("vcc_low_only", VCC, 0x80000000, 0x00000000, 24),
    ("vcc_high_only", VCC, 0x00000000, 0x80000000, 24),
    ("vcc_mixed", VCC, 0x0F00F00F, 0xF00FF00F, 24),
    ("dst_vcc_exec", EXEC, 0x00000001, 0x00000001, VCC),
    ("dst_vcc_vcc", VCC, 0x01020408, 0x10204080, VCC),
    ("dst_vcc_exec_zero", EXEC, 0x00000000, 0x00000000, VCC),
)
# Wave32 hardware replay is a subset: the mixed EXEC case and the in-place
# VCC case, which cover both mask sources and the overlap-safe destination.
WAVE32_HARDWARE = ("exec_mixed", "dst_vcc_vcc")


def set_scc(value):
    # s_cmp_eq_u32 0, 0 (SCC = 1) or s_cmp_eq_u32 0, 1 (SCC = 0).
    return 0xBF060000 | (ZERO + (1 - value)) << 8 | ZERO


def move_pair(dst, bits):
    return [sop1(MOV_B32, dst, LITERAL), bits & MASK32,
            sop1(MOV_B32, dst + 1, LITERAL), bits >> 32]


def store(vgpr, plane):
    return [0xE0701000 | (4 * PLANE_WORDS * plane), 0x80080008 | vgpr << 8]


def quadmask32(x, all_bits=False):
    out = 0
    for q in range(8):
        nib = (x >> (4 * q)) & 0xF
        if (nib == 0xF) if all_bits else (nib != 0):
            out |= 1 << q
    return out


def program(wave_size, case):
    _, src, lo, hi, dst = case
    out_lo = quadmask32(lo) | (quadmask32(hi) << 8)
    # Prepare every lane's address before narrowing EXEC. The shader uses
    # the same two-group UAV layout as the wave64 EXEC SALU fixture.
    if wave_size == 64:
        words = [sop1(MOV_B64, EXEC, NEG_ONE)]
    else:
        # Explicitly enable all 32 lanes and seed the tracked upper word.
        words = [sop1(3, EXEC, NEG_ONE), sop1(3, EXEC + 1, ZERO + 1)]
    words += [
        sop1(3, 20, 4), sop1(3, 21, ZERO),
        0xF408080A, 0xFA000020,  # s_load_dwordx4 s[32:35], s[20:21], 0x20
        scalar(0x1E, 7, 5, ZERO + 9),  # s_lshl_b32 s7, s5, 9
        0x34100082,  # v_lshlrev_b32 v8, 2, v0
        0x4A101007,  # v_add_nc_u32 v8, s7, v8
    ]
    # Populate the 64-bit source pair, then prime SCC opposite to the
    # expected result so the quadmask must write SCC itself.
    words += move_pair(src, (hi << 32) | lo)
    words += [set_scc(0 if out_lo else 1)]
    words += [sop1(QUADMASK_B64, dst, src)]
    words += [scalar(0x0A, SCC_OUT, ZERO + 1, ZERO)]  # s_cselect_b32 s26, 1, 0
    # EXEC may have been narrowed by the source pair, so restore all lanes
    # before the vector stores (as in the s_not_b64 template). In wave32
    # this widens EXEC_HI to all ones, which only enables lanes that do
    # not exist.
    words += [sop1(MOV_B64, EXEC, NEG_ONE)]
    # Store the destination pair and SCC. Only SGPR sources go through
    # vmove: a bare VGPR index would encode an unbound SGPR instead.
    for sgpr, plane in ((dst, 0), (dst + 1, 1), (SCC_OUT, 2)):
        words += [vmove(1, sgpr), *store(1, plane)]
    return words + [END]


def expected_words(wave_size, case, all_bits=False, ignore_hi=False,
                   swap_halves=False, scc_zero=False):
    _, _, lo, hi, _ = case
    qlo = quadmask32(lo, all_bits=all_bits)
    qhi = 0 if ignore_hi else quadmask32(hi, all_bits=all_bits)
    if swap_halves:
        qlo, qhi = qhi, qlo
    out_lo = qlo | (qhi << 8)
    scc = 0 if scc_zero else int(out_lo != 0)
    expected = [SENTINEL] * OUTPUT_WORDS
    for group in range(2):
        for lane in range(wave_size):
            index = GUARD_WORDS + group * GROUP_STRIDE_WORDS + lane
            expected[index] = out_lo
            expected[index + PLANE_WORDS] = 0
            expected[index + 2 * PLANE_WORDS] = scc
    return expected


def controls(cli, sdk, work, root):
    cache = work / "cache"
    failures = []
    for wave_size in (32, 64):
        for case in CASES:
            marker = request(work, root, wave_size, wave_size, program(wave_size, case))
            output, result = compile_request(cli, sdk, cache, marker)
            if result.returncode or not output.is_file():
                failures.append((wave_size, case[0], result.stdout, result.stderr))
    assert not failures, failures

    prefix = [sop1(MOV_B32, 23, ZERO), sop1(MOV_B32, M0, ZERO), set_scc(1)]
    refusals = [
        (sop1(QUADMASK_B64, EXEC, 24), "invalid s_quadmask_b64 destination"),
        (sop1(QUADMASK_B64, M0, 24), "invalid s_quadmask_b64 destination"),
        (sop1(QUADMASK_B64, 23, 24), "invalid s_quadmask_b64 destination"),
        (sop1(QUADMASK_B64, 24, M0), "invalid s_quadmask_b64 source"),
        (sop1(QUADMASK_B64, 24, 23), "invalid s_quadmask_b64 source"),
    ]
    for instruction, error in refusals:
        marker = request(work, root, 64, 64, prefix + [instruction, END])
        output, result = compile_request(cli, sdk, cache, marker)
        assert result.returncode and error in result.stderr, (error, result.stdout, result.stderr)
        assert not output.exists(), output

    # Reference mutants must each alter the expected words.
    baseline = [expected_words(wave_size, case)
                for wave_size in (32, 64) for case in CASES]
    for label, flags in (
        ("all-bits quadmask", {"all_bits": True}),
        ("ignore high dword", {"ignore_hi": True}),
        ("swapped halves", {"swap_halves": True}),
        ("SCC always zero", {"scc_zero": True}),
    ):
        mutant = [expected_words(wave_size, case, **flags)
                  for wave_size in (32, 64) for case in CASES]
        assert mutant != baseline, label
    print("Wave32 and wave64 compile controls and invalid operand refusals passed; "
          "4 reference mutants differ")
    return 0


def hardware(replay, sdk, work, root):
    hardware_cases = [(64, case) for case in CASES]
    hardware_cases += [(32, case) for case in CASES if case[0] in WAVE32_HARDWARE]
    for wave_size, case in hardware_cases:
        marker = request(work, root, wave_size, wave_size, program(wave_size, case))
        output = work / f"wave{wave_size}_{case[0]}.bin"
        result = subprocess.run([replay, sdk, marker, work / "cache", "0", output, "--direct"])
        if result.returncode == 77:
            return 77
        result.check_returncode()
        actual = struct.unpack(f"<{OUTPUT_WORDS}I", output.read_bytes())
        for index, (got, want) in enumerate(zip(actual, expected_words(wave_size, case))):
            assert got == want, (wave_size, case[0], index, hex(got), hex(want))
        print(f"wave{wave_size} {case[0]}: both groups and guards matched")
    return 0


def main(mode, tool, sdk):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        shader, root_file = work / "root.hlsl", work / "root.bin"
        shader.write_text('#define SIG "DescriptorTable(UAV(u0,numDescriptors=8))"')
        subprocess.run([Path(sdk) / "dxc.exe", "-T", "rootsig_1_1", "-E", "SIG",
                        "-Fo", root_file, shader], check=True)
        return {"controls": controls, "hardware": hardware}[mode](tool, sdk, work, root_file.read_bytes())


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
