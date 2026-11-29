"""Direct compute s_bitset0_b64 and s_bitset1_b64 with a VCC destination (#3224, #2935)."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from native_compute_clear_check import write_request
from native_dpp_mirror_check import vop2
from native_scalar_lds_check import scalar, sop1, vmove


S_BITSET0_B32, S_BITSET0_B64, S_BITSET1_B32, S_BITSET1_B64 = 0x1B, 0x1C, 0x1D, 0x1E
CSELECT32, OR_B32, LSHL_B32 = 0x0A, 0x10, 0x1E
ZERO, ONE, NEG_ONE, VCC, EXEC, M0, LITERAL = 128, 129, 193, 106, 126, 124, 255
MASK32 = (1 << 32) - 1
GUARD_WORDS, OUTPUT_WORDS = 8, 2064
SENTINEL = 0x69696969
IDX, SCC0, SCC1, SCC_PACK = 27, 22, 23, 30


def set_pair(base, words):
    return [sop1(3, base, LITERAL), words[0], sop1(3, base + 1, LITERAL), words[1]]


def set_mask(reg, lo, hi):
    return set_pair(reg, (lo, hi))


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


def prologue(wave_size):
    # Two 32-lane groups in wave32, two 64-lane groups in wave64, with
    # 8 bytes per lane and one result word plus one SCC word per lane.
    shift = 9 if wave_size == 64 else 8
    return (enable_exec(wave_size)
            + [sop1(3, 20, 4), sop1(3, 21, ZERO),
               0xF4080000 | 32 << 6 | 10, 0xFA000020,
               scalar(0x1E, 7, 5, 128 + shift), vop2(0x1A, 8, 131, 0), vop2(0x25, 8, 7, 8)])


def program(wave_size, lo, hi, idx, idx_kind, scc0, scc1):
    """One dispatch: bitset0 then bitset1 on VCC from the same initial value.

    VCC is reset between the two ops so each reads the original pair. Each
    result is stored to its own plane as soon as it is produced (via vmove
    from VCC, as in the in-place VCC planes of the shift64 test), and the
    packed SCC word (bit 0 = bitset0 SCC, bit 1 = bitset1 SCC) is plane 2.
    Bitset leaves SCC alone, so the captured bits must equal scc0/scc1.
    """
    words = prologue(wave_size)
    words += set_mask(VCC, lo, hi)
    if idx_kind == "sgpr":
        words += [sop1(3, IDX, LITERAL), idx]
        idx_enc, extra = IDX, []
    elif idx_kind == "inline":
        idx_enc, extra = ZERO + idx, []
    else:  # literal
        idx_enc, extra = LITERAL, [idx]
    plane_bytes = 16 * wave_size
    words += [set_scc(scc0), sop1(S_BITSET0_B64, VCC, idx_enc), *extra,
              scalar(CSELECT32, SCC0, ONE, ZERO),
              vmove(2, VCC), vmove(3, VCC + 1),
              0xE0741000 | 0 * plane_bytes, 0x80080208]
    # Reset VCC so bitset1 starts from the same initial pair.
    words += set_mask(VCC, lo, hi)
    words += [set_scc(scc1), sop1(S_BITSET1_B64, VCC, idx_enc), *extra,
              scalar(CSELECT32, SCC1, ONE, ZERO),
              vmove(2, VCC), vmove(3, VCC + 1),
              0xE0741000 | 1 * plane_bytes, 0x80080208]
    # EXEC was never narrowed as a source; restore it before the vector stores.
    words += enable_exec(wave_size)
    # Pack the two SCC bits: word = scc0 | (scc1 << 1).
    words += [scalar(LSHL_B32, SCC_PACK, SCC1, ONE),
              scalar(OR_B32, SCC_PACK, SCC_PACK, SCC0),
              vmove(2, SCC_PACK), vmove(3, ZERO),
              0xE0741000 | 2 * plane_bytes, 0x80080208]
    return words + [0xBF810000]


def cases():
    # (label, wave_size, lo, hi, idx, idx_kind, scc0, scc1)
    wave64 = (
        ("lo bit 0", 0x00000000, 0x00000000, 0, "sgpr", 1, 0),
        ("lo bit 31", 0xFFFFFFFF, 0x00000000, 31, "inline", 0, 1),
        ("hi bit 32", 0x89ABCDEF, 0x01234567, 32, "sgpr", 1, 1),
        ("hi bit 63", 0x89ABCDEF, 0x01234567, 63, "inline", 0, 0),
        ("wrapped bit 64", 0x00000002, 0x00000000, 64, "literal", 1, 0),
        ("wrapped bit 65", 0x00000002, 0x00000000, 65, "sgpr", 0, 1),
        ("wrapped bit 96", 0x00000000, 0x00000001, 96, "sgpr", 1, 0),
        ("wrapped bit 127", 0x00000000, 0x00000000, 127, "literal", 0, 1),
        ("mixed bit 28", 0xA0000000, 0x0000000B, 28, "inline", 1, 1),
        ("all-ones bit 5", 0xFFFFFFFF, 0xFFFFFFFF, 5, "sgpr", 0, 0),
        ("zero hi bit 40", 0x00000000, 0x00000000, 40, "sgpr", 1, 0),
        ("lo bit 7 literal", 0x12345678, 0x9ABCDEF0, 7, "literal", 0, 1),
    )
    for label, lo, hi, idx, idx_kind, scc0, scc1 in wave64:
        yield (f"wave64 {label}", 64, lo, hi, idx, idx_kind, scc0, scc1)
    wave32 = (
        ("lo bit 0", 0x00000000, 0x00000000, 0, "sgpr", 1, 0),
        ("hi bit 63", 0x89ABCDEF, 0x01234567, 63, "inline", 0, 1),
        ("wrapped bit 96", 0x00000000, 0x00000001, 96, "sgpr", 1, 1),
        ("mixed bit 28", 0xA0000000, 0x0000000B, 28, "literal", 0, 0),
    )
    for label, lo, hi, idx, idx_kind, scc0, scc1 in wave32:
        yield (f"wave32 {label}", 32, lo, hi, idx, idx_kind, scc0, scc1)


def eval_case(lo, hi, idx, scc0, scc1, *, swap=False, ignore_bit5=False,
              no_wrap=False, drop_other_half=False, scc_from_result=False):
    def op(value_lo, value_hi, set_bit):
        bit = idx & 31 if ignore_bit5 else idx & 63
        if no_wrap and idx >= 64:
            return value_lo, value_hi
        if bit < 32:
            lo_out = (value_lo | (1 << bit)) if set_bit else (value_lo & ~(1 << bit))
            hi_out = 0 if drop_other_half else value_hi
        else:
            hi_out = (value_hi | (1 << (bit - 32))) if set_bit else (value_hi & ~(1 << (bit - 32)))
            lo_out = 0 if drop_other_half else value_lo
        return lo_out & MASK32, hi_out & MASK32

    results = [op(lo, hi, swap), op(lo, hi, not swap)]
    if scc_from_result:
        scc_word = int(results[0] != (0, 0)) | (int(results[1] != (0, 0)) << 1)
    else:
        scc_word = scc0 | (scc1 << 1)
    return results, scc_word


def refused_programs():
    # Prime the bit-index SGPR so only the invalid destination triggers
    # refusal: the guard runs before any operand is read, but a bound index
    # keeps the refusal reason unambiguous.
    init = [sop1(3, IDX, ZERO)]
    error = "bitset requires a general scalar destination or aligned pair"
    return [
        (init + [sop1(S_BITSET0_B64, EXEC, IDX), 0xBF810000], error),
        (init + [sop1(S_BITSET1_B64, EXEC, IDX), 0xBF810000], error),
        (init + [sop1(S_BITSET0_B64, M0, IDX), 0xBF810000], error),
        (init + [sop1(S_BITSET1_B64, M0, IDX), 0xBF810000], error),
        (init + [sop1(S_BITSET0_B64, 23, IDX), 0xBF810000], error),
        (init + [sop1(S_BITSET1_B64, 105, IDX), 0xBF810000], error),
        (init + [sop1(S_BITSET0_B32, VCC, IDX), 0xBF810000], error),
        (init + [sop1(S_BITSET1_B32, VCC, IDX), 0xBF810000], error),
    ]


def full_reference(**mutant_flags):
    out = []
    for _, _, lo, hi, idx, _, scc0, scc1 in cases():
        out.append(eval_case(lo, hi, idx, scc0, scc1, **mutant_flags))
    return out


def controls(cli, sdk, work, root):
    # Compile one program per bit-index form (SGPR, inline, literal) and one
    # wave32 program, and check the DXIL uses only pure 32-bit integer ops:
    # or (set), and (clear) and xor (mask complement) on i32, no i64 ops.
    for wave_size, lo, hi, idx, idx_kind, scc0, scc1 in (
            (64, 0x00000000, 0x00000000, 0, "sgpr", 1, 0),
            (64, 0xA0000000, 0x0000000B, 28, "inline", 1, 1),
            (64, 0x00000002, 0x00000000, 64, "literal", 1, 0),
            (32, 0x89ABCDEF, 0x01234567, 63, "inline", 0, 1)):
        marker = request(work, root, wave_size, wave_size,
                         program(wave_size, lo, hi, idx, idx_kind, scc0, scc1))
        output = marker.with_suffix(f".wave{wave_size}-{idx_kind}.cso")
        result = subprocess.run([cli, sdk, work / "cache", "gfx1013-direct-cs@0", marker, output],
                                capture_output=True, text=True)
        assert result.returncode == 0 and output.is_file(), (idx_kind, result.stdout, result.stderr)
        dump = subprocess.run([Path(sdk) / "dxc.exe", "-dumpbin", output],
                              capture_output=True, text=True, check=True).stdout
        for forbidden in ("icmp eq i64", "icmp ne i64", "lshr i64", "shl i64"):
            assert forbidden not in dump, (idx_kind, forbidden, dump)
        for required in ("or i32", "and i32", "xor i32"):
            assert required in dump, (idx_kind, required, dump)

    for n, (words, error) in enumerate(refused_programs()):
        m = request(work, root, 64, 64, words)
        o = m.with_suffix(f".refused{n}.cso")
        r = subprocess.run([cli, sdk, work / "cache", "gfx1013-direct-cs@0", m, o],
                           capture_output=True, text=True)
        assert r.returncode and error in r.stderr, (error, r.stdout, r.stderr)
        assert not o.exists(), o

    baseline = full_reference()
    for label, flags in (
        ("set for clear", {"swap": True}),
        ("ignore bit 5", {"ignore_bit5": True}),
        ("no wrap past 63", {"no_wrap": True}),
        ("other half dropped", {"drop_other_half": True}),
        ("SCC from result", {"scc_from_result": True}),
    ):
        assert full_reference(**flags) != baseline, label

    print("compiled s_bitset0_b64 and s_bitset1_b64 with a VCC destination "
          "(SGPR, inline and literal bit indices, wave64 and wave32); "
          "8 invalid destination forms refused; 5 reference mutants differ")
    return 0


def hardware(replay, sdk, work, root):
    for name, wave_size, lo, hi, idx, idx_kind, scc0, scc1 in cases():
        results, scc_word = eval_case(lo, hi, idx, scc0, scc1)
        marker = request(work, root, wave_size, wave_size,
                         program(wave_size, lo, hi, idx, idx_kind, scc0, scc1))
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
                for plane, words in enumerate((*results, (scc_word, 0))):
                    expected[base + plane * plane_stride] = words[0]
                    expected[base + plane * plane_stride + 1] = words[1]
        assert list(actual) == expected, (name,
                                          [(i, actual[i], expected[i]) for i, (a, b) in
                                           enumerate(zip(actual, expected)) if a != b][:10])
        print(f"{name}: bitset0/bitset1 results, preserved SCC and guards matched")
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
