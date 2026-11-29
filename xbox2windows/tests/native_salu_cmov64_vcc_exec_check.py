"""Direct compute s_cmov_b64 with VCC/EXEC sources (#3224, #2935)."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from native_compute_clear_check import write_request
from native_dpp_mirror_check import vop2
from native_scalar_lds_check import scalar, sop1, vmove


CMOV64, CSELECT32 = 0x06, 0x0A
ZERO, ONE, NEG_ONE, VCC, EXEC, M0, FLOAT_ONE, LITERAL = 128, 129, 193, 106, 126, 124, 242, 255
MASK32 = (1 << 32) - 1
GUARD_WORDS, OUTPUT_WORDS = 8, 2064
SENTINEL = 0x69696969
DST, SCC_REG = 24, 30
SRC_VCC = (0x89ABCDEF, 0x01234567)
SRC_EXEC = (0x12345678, 0x80000001)
OLD_PAIR = (0xCAFEBABE, 0xDEADBEEF)


def set_pair(base, words):
    return [sop1(3, base, LITERAL), words[0], sop1(3, base + 1, LITERAL), words[1]]


def set_mask(reg, words):
    return set_pair(reg, words)


def set_scc(value):
    # s_cmp_eq_u32 0, (0 for true, 1 for false)
    return 0xBF060080 | (ZERO if value else ONE) << 8


def request(work, root, wave_size, threads, words):
    z = 1 | (1 << 20 if wave_size == 32 else 0)
    sa = struct.pack("<7I", 0, 0, 0, threads | (1 << 16), z, 0, 0x8A)
    return write_request(work, words, root, sa)


def enable_exec(wave_size):
    # Enable every lane. Wave64 starts EXEC_HI at zero in the narrow model.
    if wave_size == 64:
        return [sop1(4, EXEC, NEG_ONE)]
    return [sop1(3, EXEC, NEG_ONE), sop1(3, EXEC + 1, ZERO + 1)]


def program(wave_size, source, dst_kind, scc, src_pair, old_pair):
    """One dispatch: s_cmov_b64 from a VCC/EXEC source, D = SCC ? S0 : D.

    The destination is an SGPR pair or VCC itself. All of old_lo, old_hi,
    new_lo and new_hi are read before either destination word is written,
    so in-place s_cmov_b64 vcc, vcc and s_cmov_b64 vcc, exec keep their
    original input values. EXEC is restored to all ones before the vector
    readback stores, since a narrowed EXEC would disable lanes.
    """
    reg = VCC if source == "vcc" else EXEC
    dst = VCC if dst_kind == "vcc" else DST
    # Two 32-lane groups in wave32, two 64-lane groups in wave64, with
    # 8 bytes per lane and one result word plus one SCC word per lane.
    shift = 9 if wave_size == 64 else 8
    words = enable_exec(wave_size)
    words += [sop1(3, 20, 4), sop1(3, 21, ZERO),
              0xF4080000 | 32 << 6 | 10, 0xFA000020,
              scalar(0x1E, 7, 5, 128 + shift), vop2(0x1A, 8, 131, 0), vop2(0x25, 8, 7, 8)]
    if dst == reg:
        # In-place vcc, vcc: the destination and the source are the same
        # register, so there is only one value to set.
        words += set_mask(reg, src_pair)
    else:
        words += set_pair(dst, old_pair)
        words += set_mask(reg, src_pair)
    words += [set_scc(scc), sop1(CMOV64, dst, reg),
              scalar(CSELECT32, SCC_REG, ONE, ZERO)]
    words += enable_exec(wave_size)
    plane_bytes = 16 * wave_size
    planes = ((dst, dst + 1), (SCC_REG, ZERO))
    for plane, (lo_sgpr, hi_sgpr) in enumerate(planes):
        words += [vmove(2, lo_sgpr), vmove(3, hi_sgpr),
                  0xE0741000 | plane * plane_bytes, 0x80080208]
    return words + [0xBF810000]


def eval_cmov(scc, src_pair, old_pair, *, inverted=False, unconditional=False,
              swapped=False, old_hi=False, clobber_scc=False):
    cond = (1 - scc) if inverted else (1 if unconditional else scc)
    if cond:
        lo, hi = src_pair
        if swapped:
            lo, hi = hi, lo
        if old_hi:
            hi = old_pair[1]
        result = (lo, hi)
    else:
        result = old_pair
    out_scc = (1 - scc) if clobber_scc else scc
    return result, out_scc


def cases():
    # (label, wave_size, source, dst_kind, scc, src_pair, old_pair)
    wave64 = (
        ("vcc sgpr SCC=0", "vcc", "sgpr", 0, SRC_VCC, OLD_PAIR),
        ("vcc sgpr SCC=1", "vcc", "sgpr", 1, SRC_VCC, OLD_PAIR),
        ("exec sgpr SCC=0", "exec", "sgpr", 0, SRC_EXEC, OLD_PAIR),
        ("exec sgpr SCC=1", "exec", "sgpr", 1, SRC_EXEC, OLD_PAIR),
        ("vcc inplace SCC=0", "vcc", "vcc", 0, SRC_VCC, SRC_VCC),
        ("vcc inplace SCC=1", "vcc", "vcc", 1, SRC_VCC, SRC_VCC),
        ("exec inplace SCC=0", "exec", "vcc", 0, SRC_EXEC, OLD_PAIR),
        ("exec inplace SCC=1", "exec", "vcc", 1, SRC_EXEC, OLD_PAIR),
    )
    for label, source, dst_kind, scc, src_pair, old_pair in wave64:
        yield (f"wave64 {label}", 64, source, dst_kind, scc, src_pair, old_pair)
    wave32 = (
        ("vcc sgpr SCC=1", "vcc", "sgpr", 1, SRC_VCC, OLD_PAIR),
        ("exec sgpr SCC=0", "exec", "sgpr", 0, SRC_EXEC, OLD_PAIR),
        ("vcc inplace SCC=0", "vcc", "vcc", 0, SRC_VCC, SRC_VCC),
        ("exec inplace SCC=1", "exec", "vcc", 1, SRC_EXEC, OLD_PAIR),
    )
    for label, source, dst_kind, scc, src_pair, old_pair in wave32:
        yield (f"wave32 {label}", 32, source, dst_kind, scc, src_pair, old_pair)


def full_reference(**mutant_flags):
    return [eval_cmov(scc, src_pair, old_pair, **mutant_flags)
            for _, _, _, _, scc, src_pair, old_pair in cases()]


def controls(cli, sdk, work, root):
    # Compile s_cmov_b64 from both VCC and EXEC sources, including the
    # in-place VCC form, and check the DXIL selects on SCC.
    for label, source, dst_kind, scc in (("vcc", "vcc", "sgpr", 1),
                                         ("exec", "exec", "sgpr", 1),
                                         ("inplace", "exec", "vcc", 1)):
        marker = request(work, root, 64, 64,
                         program(64, source, dst_kind, scc,
                                 SRC_VCC if source == "vcc" else SRC_EXEC, OLD_PAIR))
        output = marker.with_suffix(f".{label}.cso")
        result = subprocess.run([cli, sdk, work / "cache", "gfx1013-direct-cs@0", marker, output],
                                capture_output=True, text=True)
        assert result.returncode == 0 and output.is_file(), (label, result.stdout, result.stderr)
        dump = subprocess.run([Path(sdk) / "dxc.exe", "-dumpbin", output],
                              capture_output=True, text=True, check=True).stdout
        assert "select i1" in dump, (label, dump)

    refused = (
        ([sop1(CMOV64, EXEC, 22), 0xBF810000], "invalid s_cmov_b64 destination"),
        ([sop1(CMOV64, 25, 22), 0xBF810000], "invalid s_cmov_b64 destination"),
        ([sop1(CMOV64, M0, 22), 0xBF810000], "invalid s_cmov_b64 destination"),
        ([sop1(CMOV64, 24, M0), 0xBF810000], "invalid s_cmov_b64 source"),
        ([sop1(CMOV64, 24, 23), 0xBF810000], "invalid s_cmov_b64 source"),
        ([sop1(CMOV64, 24, FLOAT_ONE), 0xBF810000], "invalid s_cmov_b64 source"),
        ([sop1(CMOV64, 24, 127), 0xBF810000], "invalid s_cmov_b64 source"),
        ([sop1(CMOV64, 24, VCC + 1), 0xBF810000], "invalid s_cmov_b64 source"),
    )
    for n, (words, error) in enumerate(refused):
        m = request(work, root, 64, 64, words)
        o = m.with_suffix(f".refused{n}.cso")
        r = subprocess.run([cli, sdk, work / "cache", "gfx1013-direct-cs@0", m, o],
                           capture_output=True, text=True)
        assert r.returncode and error in r.stderr, (error, r.stdout, r.stderr)
        assert not o.exists(), o

    baseline = full_reference()
    for label, flags in (
        ("inverted SCC", {"inverted": True}),
        ("unconditional move", {"unconditional": True}),
        ("swapped halves", {"swapped": True}),
        ("old high word", {"old_hi": True}),
        ("clobbered SCC", {"clobber_scc": True}),
    ):
        assert full_reference(**flags) != baseline, label

    print("compiled s_cmov_b64 from VCC and EXEC sources (including in-place VCC); "
          "8 invalid destination/source forms refused; 5 reference mutants differ")
    return 0


def hardware(replay, sdk, work, root):
    for name, wave_size, source, dst_kind, scc, src_pair, old_pair in cases():
        result_words, out_scc = eval_cmov(scc, src_pair, old_pair)
        marker = request(work, root, wave_size, wave_size,
                         program(wave_size, source, dst_kind, scc, src_pair, old_pair))
        output = work / "out.bin"
        result = subprocess.run([replay, sdk, marker, work / "cache", "0", output, "--direct"])
        if result.returncode == 77:
            return 77
        result.check_returncode()
        actual = struct.unpack(f"<{OUTPUT_WORDS}I", output.read_bytes())
        group_stride = 2 * wave_size
        plane_stride = 4 * wave_size
        expected = [SENTINEL] * OUTPUT_WORDS
        for group in range(2):
            for lane in range(wave_size):
                base = GUARD_WORDS + group_stride * group + 2 * lane
                for plane, words in enumerate((result_words, (out_scc, 0))):
                    expected[base + plane * plane_stride] = words[0]
                    expected[base + plane * plane_stride + 1] = words[1]
        assert list(actual) == expected, (name,
                                          [(i, actual[i], expected[i]) for i, (a, b) in
                                           enumerate(zip(actual, expected)) if a != b][:10])
        print(f"{name}: result words, preserved SCC and guards matched")
    return 0


def main(mode, tool, sdk):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        shader = work / "root.hlsl"
        shader.write_text('#define SIG "DescriptorTable(UAV(u0,numDescriptors=8))"')
        root = work / "root.bin"
        subprocess.run([Path(sdk) / "dxc.exe", "-T", "rootsig_1_1", "-E", "SIG",
                        "-Fo", root, shader], check=True)
        return {"controls": controls, "hardware": hardware}[mode](tool, sdk, work, root.read_bytes())


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
