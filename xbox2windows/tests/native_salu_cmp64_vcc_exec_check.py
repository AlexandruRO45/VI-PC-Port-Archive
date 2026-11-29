"""Direct compute 64-bit SOPC comparisons and bit tests with VCC/EXEC sources (#3224, #2935)."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from native_compute_clear_check import write_request
from native_dpp_mirror_check import vop2
from native_scalar_lds_check import scalar, sop1, vmove


S_BITCMP0_B64, S_BITCMP1_B64, S_CMP_EQ_U64, S_CMP_LG_U64 = 0x0E, 0x0F, 0x12, 0x13
CSELECT32, OR_B32, LSHL_B32 = 0x0A, 0x10, 0x1E
ZERO, ONE, NEG_ONE, VCC, EXEC, M0, FLOAT_ONE, LITERAL = 128, 129, 193, 106, 126, 124, 242, 255
NULL = 125
MASK32 = (1 << 32) - 1
GUARD_WORDS, OUTPUT_WORDS = 8, 2064
SENTINEL = 0x69696969
PAIR = (0x89ABCDEF, 0x01234567)
LITERAL_VALUE = 0x80000001
SCC_EQ, SCC_LG, SCC_BIT0, SCC_BIT1, SCC_PACK = 24, 25, 26, 28, 30
IDX_SGPR = 27


def sopc(op, a, b):
    return 0xBF000000 | (op << 16) | (b << 8) | a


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


def b_words(b_kind, b_lo, b_hi):
    if b_kind == "lit":
        return (LITERAL_VALUE, 0)
    if b_kind == "null":
        return (0, 0)
    if b_kind == "inline":
        return (MASK32, MASK32)
    return (b_lo, b_hi)


def eval_scc(a_lo, a_hi, b_lo, b_hi, idx0, idx1, b_kind=None, *,
             low_word_only_cmp=False, high_word_only_cmp=False,
             zero_ext_neg_inline=False, sign_ext_lit=False,
             ignore_bit5_bitcmp=False, inverted_bitcmp=False):
    a0, a1 = a_lo & MASK32, a_hi & MASK32
    b0, b1 = b_lo & MASK32, b_hi & MASK32
    if zero_ext_neg_inline and b_kind == "inline":
        b1 = 0
    if sign_ext_lit and b_kind == "lit" and (b0 & 0x80000000):
        b1 = MASK32
    if low_word_only_cmp:
        eq = a0 == b0
    elif high_word_only_cmp:
        eq = a1 == b1
    else:
        eq = (a0, a1) == (b0, b1)
    val64 = a0 | (a1 << 32)
    eff0 = (idx0 & 31) if ignore_bit5_bitcmp else (idx0 & 63)
    eff1 = (idx1 & 31) if ignore_bit5_bitcmp else (idx1 & 63)
    bit0 = (val64 >> eff0) & 1
    bit1 = (val64 >> eff1) & 1
    scc_bit0 = int(bit0 == 0)
    scc_bit1 = int(bit1 == 1)
    if inverted_bitcmp:
        scc_bit0, scc_bit1 = scc_bit1, scc_bit0
    sccs = (int(eq), int(not eq), scc_bit0, scc_bit1)
    return sum(bit << i for i, bit in enumerate(sccs))


def program(wave_size, source, lo, hi, b_kind, b_lo, b_hi, idx0, idx1):
    """One dispatch: all four SOPC ops from one VCC/EXEC source value.

    Two planes: the preserved s[22:23] pair (the `pair` B operand when
    b_kind is 'pair', PAIR otherwise) and the packed SCC word
    (bit 0 = eq, bit 1 = lg, bit 2 = bitcmp0, bit 3 = bitcmp1) plus a zero word.
    """
    a_reg = VCC if source == "vcc" else EXEC
    b0, b1 = b_words(b_kind, b_lo, b_hi)
    scc_word = eval_scc(lo, hi, b0, b1, idx0, idx1, b_kind)
    eq, lg, bit0, bit1 = ((scc_word >> i) & 1 for i in range(4))
    # Two 32-lane groups in wave32, two 64-lane groups in wave64, with
    # 8 bytes per lane and one result word plus one SCC word per lane.
    shift = 9 if wave_size == 64 else 8
    words = enable_exec(wave_size)
    words += [sop1(3, 20, 4), sop1(3, 21, ZERO),
              0xF4080000 | 32 << 6 | 10, 0xFA000020,
              scalar(0x1E, 7, 5, 128 + shift), vop2(0x1A, 8, 131, 0), vop2(0x25, 8, 7, 8)]
    if b_kind == "pair":
        words += set_pair(22, (b_lo, b_hi))
        b_enc = 22
    else:
        words += set_pair(22, PAIR)
        if b_kind in ("vcc", "exec"):
            b_reg = VCC if b_kind == "vcc" else EXEC
            words += set_mask(b_reg, b_lo, b_hi)
            b_enc = b_reg
        elif b_kind == "lit":
            b_enc = LITERAL
        elif b_kind == "null":
            b_enc = NULL
        else:  # inline -1
            b_enc = NEG_ONE
    words += set_mask(a_reg, lo, hi)
    for op, expected, scc_reg in ((S_CMP_EQ_U64, eq, SCC_EQ), (S_CMP_LG_U64, lg, SCC_LG)):
        words += [set_scc(1 - expected), sopc(op, a_reg, b_enc)]
        if b_enc == LITERAL:
            words.append(LITERAL_VALUE)
        words += [scalar(CSELECT32, scc_reg, ONE, ZERO)]
    for op, idx, expected, scc_reg in ((S_BITCMP0_B64, idx0, bit0, SCC_BIT0),
                                       (S_BITCMP1_B64, idx1, bit1, SCC_BIT1)):
        if idx > 64:
            words += [sop1(3, IDX_SGPR, LITERAL), idx]
            idx_enc = IDX_SGPR
        else:
            idx_enc = ZERO + idx
        words += [set_scc(1 - expected), sopc(op, a_reg, idx_enc),
                  scalar(CSELECT32, scc_reg, ONE, ZERO)]
    # EXEC may have been narrowed as a source; restore it before the vector stores.
    words += enable_exec(wave_size)
    # Pack the four SCC bits: word = eq | (lg << 1) | (bitcmp0 << 2) | (bitcmp1 << 3).
    words += [scalar(LSHL_B32, SCC_PACK, SCC_LG, ONE),
              scalar(OR_B32, SCC_PACK, SCC_PACK, SCC_EQ),
              scalar(LSHL_B32, SCC_BIT0, SCC_BIT0, ZERO + 2),
              scalar(OR_B32, SCC_PACK, SCC_PACK, SCC_BIT0),
              scalar(LSHL_B32, SCC_BIT1, SCC_BIT1, ZERO + 3),
              scalar(OR_B32, SCC_PACK, SCC_PACK, SCC_BIT1)]
    plane_bytes = 16 * wave_size
    planes = ((22, 23), (SCC_PACK, ZERO))
    for plane, (lo_sgpr, hi_sgpr) in enumerate(planes):
        words += [vmove(2, lo_sgpr), vmove(3, hi_sgpr),
                  0xE0741000 | plane * plane_bytes, 0x80080208]
    return words + [0xBF810000]


def cases():
    # (label, wave_size, source, lo, hi, b_kind, b_lo, b_hi, idx0, idx1)
    wave64 = (
        ("vcc vs pair equal", "vcc", 0x89ABCDEF, 0x01234567, "pair", 0x89ABCDEF, 0x01234567, 0, 63),
        ("vcc vs pair hi differs", "vcc", 0x89ABCDEF, 0x01234567, "pair", 0x89ABCDEF, 0x01234568, 31, 32),
        ("vcc vs pair lo differs", "vcc", 0x89ABCDEF, 0x01234567, "pair", 0x89ABCDEE, 0x01234567, 0, 63),
        ("vcc vs exec equal", "vcc", 0x89ABCDEF, 0x01234567, "exec", 0x89ABCDEF, 0x01234567, 32, 63),
        ("exec vs vcc lo differs", "exec", 0x89ABCDEF, 0x01234567, "vcc", 0x89ABCDEE, 0x01234567, 0, 32),
        ("exec vs literal equal", "exec", 0x80000001, 0, "lit", None, None, 31, 32),
        ("exec vs literal sext hi", "exec", 0x80000001, MASK32, "lit", None, None, 31, 63),
        ("vcc vs inline -1 equal", "vcc", MASK32, MASK32, "inline", None, None, 0, 63),
        ("vcc vs inline -1 hi-only", "vcc", MASK32, 0, "inline", None, None, 32, 63),
        ("exec vs null", "exec", 1, 0, "null", None, None, 0, 32),
        ("vcc cross-word bit 32 set", "vcc", 0, 1, "pair", 0, 0, 32, 63),
        ("exec bit 63 set", "exec", 0, 0x80000000, "pair", 0, 0, 63, 63),
        ("vcc wrapped bit 65", "vcc", 2, 0, "pair", 0, 0, 65, 96),
        ("exec wrapped bit 96", "exec", 0, 1, "pair", 0, 0, 96, 65),
    )
    for label, source, lo, hi, b_kind, b_lo, b_hi, idx0, idx1 in wave64:
        yield (f"wave64 {label}", 64, source, lo, hi, b_kind, b_lo, b_hi, idx0, idx1)
    wave32 = (
        ("vcc vs pair equal", "vcc", 0x89ABCDEF, 0x01234567, "pair", 0x89ABCDEF, 0x01234567, 0, 63),
        ("exec vs literal equal", "exec", 0x80000001, 0, "lit", None, None, 31, 32),
        ("vcc vs exec equal", "vcc", 0x89ABCDEF, 0x01234567, "exec", 0x89ABCDEF, 0x01234567, 32, 63),
        ("exec cross-word bit 32 set", "exec", 0, 1, "pair", 0, 0, 32, 63),
        ("vcc wrapped bit 65", "vcc", 2, 0, "pair", 0, 0, 65, 96),
    )
    for label, source, lo, hi, b_kind, b_lo, b_hi, idx0, idx1 in wave32:
        yield (f"wave32 {label}", 32, source, lo, hi, b_kind, b_lo, b_hi, idx0, idx1)


def refused_programs():
    # Prime s[22:25] and M0 so only the invalid operand triggers refusal:
    # an unprimed SGPR/M0 is refused as unbound by require_numeric before
    # pair_high or the bit-index check runs.
    init = set_pair(22, (0, 0)) + [sop1(3, 24, ZERO), sop1(3, 25, ZERO), sop1(3, M0, ZERO)]
    return [
        (init + [sopc(S_CMP_EQ_U64, M0, 24), 0xBF810000], "unsupported wave64 scalar pair"),
        (init + [sopc(S_CMP_LG_U64, 22, M0), 0xBF810000], "unsupported wave64 scalar pair"),
        (init + [sopc(S_CMP_EQ_U64, 23, 24), 0xBF810000], "unaligned scalar mask pair"),
        (init + [sopc(S_CMP_LG_U64, 22, FLOAT_ONE), 0xBF810000], "unsupported wave64 scalar pair"),
        (init + [sopc(S_BITCMP0_B64, 22, VCC), 0xBF810000], "invalid s_bitcmp0_b64 bit index"),
        (init + [sopc(S_BITCMP1_B64, 22, EXEC), 0xBF810000], "invalid s_bitcmp1_b64 bit index"),
        (init + [sopc(S_BITCMP0_B64, 22, M0), 0xBF810000], "invalid s_bitcmp0_b64 bit index"),
        (init + [sopc(S_BITCMP1_B64, 22, FLOAT_ONE), 0xBF810000], "invalid s_bitcmp1_b64 bit index"),
    ]


def full_reference(**mutant_flags):
    out = []
    for _, _, _, lo, hi, b_kind, b_lo, b_hi, idx0, idx1 in cases():
        b0, b1 = b_words(b_kind, b_lo, b_hi)
        out.append(eval_scc(lo, hi, b0, b1, idx0, idx1, b_kind, **mutant_flags))
    return out


def controls(cli, sdk, work, root):
    # Compile all four ops from both VCC and EXEC sources and check the
    # DXIL contains only pure 32-bit integer ops.
    for source, (lo, hi) in (("vcc", (0x80000001, 0x00000010)),
                             ("exec", (0x89ABCDEF, 0x81234567))):
        marker = request(work, root, 64, 64,
                         program(64, source, lo, hi, "pair", 0x89ABCDEF, 0x01234567, 0, 63))
        output = marker.with_suffix(f".{source}.cso")
        result = subprocess.run([cli, sdk, work / "cache", "gfx1013-direct-cs@0", marker, output],
                                capture_output=True, text=True)
        assert result.returncode == 0 and output.is_file(), (source, result.stdout, result.stderr)
        dump = subprocess.run([Path(sdk) / "dxc.exe", "-dumpbin", output],
                              capture_output=True, text=True, check=True).stdout
        for forbidden in ("icmp eq i64", "icmp ne i64", "lshr i64", "shl i64"):
            assert forbidden not in dump, (source, forbidden, dump)
        for required in ("icmp eq i32", "icmp ne i32", "lshr i32"):
            assert required in dump, (source, required, dump)
    # Compile the VCC-vs-EXEC form as well.
    marker = request(work, root, 64, 64,
                     program(64, "vcc", 0x89ABCDEF, 0x01234567, "exec", 0x89ABCDEF, 0x01234567, 32, 63))
    output = marker.with_suffix(".vcc-vs-exec.cso")
    result = subprocess.run([cli, sdk, work / "cache", "gfx1013-direct-cs@0", marker, output],
                            capture_output=True, text=True)
    assert result.returncode == 0 and output.is_file(), (result.stdout, result.stderr)

    refused = refused_programs()
    for n, (words, error) in enumerate(refused):
        m = request(work, root, 64, 64, words)
        o = m.with_suffix(f".refused{n}.cso")
        r = subprocess.run([cli, sdk, work / "cache", "gfx1013-direct-cs@0", m, o],
                           capture_output=True, text=True)
        assert r.returncode and error in r.stderr, (error, r.stdout, r.stderr)
        assert not o.exists(), o

    baseline = full_reference()
    for label, flags in (
        ("low word only cmp", {"low_word_only_cmp": True}),
        ("high word only cmp", {"high_word_only_cmp": True}),
        ("zero-extended negative inline", {"zero_ext_neg_inline": True}),
        ("sign-extended literal", {"sign_ext_lit": True}),
        ("ignore bit 5 in bitcmp", {"ignore_bit5_bitcmp": True}),
        ("inverted bitcmp", {"inverted_bitcmp": True}),
    ):
        assert full_reference(**flags) != baseline, label

    print("compiled s_cmp_eq_u64, s_cmp_lg_u64, s_bitcmp0_b64 and s_bitcmp1_b64 from VCC "
          "and EXEC sources (including VCC vs EXEC); 8 invalid operand forms refused; "
          "6 reference mutants differ")
    return 0


def hardware(replay, sdk, work, root):
    for name, wave_size, source, lo, hi, b_kind, b_lo, b_hi, idx0, idx1 in cases():
        b0, b1 = b_words(b_kind, b_lo, b_hi)
        scc_word = eval_scc(lo, hi, b0, b1, idx0, idx1, b_kind)
        expected_pair = (b_lo, b_hi) if b_kind == "pair" else PAIR
        marker = request(work, root, wave_size, wave_size,
                         program(wave_size, source, lo, hi, b_kind, b_lo, b_hi, idx0, idx1))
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
                for plane, words in enumerate((expected_pair, (scc_word, 0))):
                    expected[base + plane * plane_stride] = words[0]
                    expected[base + plane * plane_stride + 1] = words[1]
        assert list(actual) == expected, (name,
                                          [(i, actual[i], expected[i]) for i, (a, b) in
                                           enumerate(zip(actual, expected)) if a != b][:10])
        print(f"{name}: preserved pair, packed SCC and guards matched")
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
