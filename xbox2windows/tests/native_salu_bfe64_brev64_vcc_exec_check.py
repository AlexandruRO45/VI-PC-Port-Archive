"""Direct compute s_brev_b64, s_bfe_u64 and s_bfe_i64 with VCC destination and VCC/EXEC sources (#3224, #2935)."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from native_compute_clear_check import write_request
from native_dpp_mirror_check import vop2
from native_scalar_lds_check import scalar, sop1, vmove


S_BREV_B64 = 0x0C
S_BFE_U64, S_BFE_I64 = 0x29, 0x2A
CSELECT32, OR_B32, LSHL_B32 = 0x0A, 0x10, 0x1E
ZERO, ONE, NEG_ONE, VCC, EXEC, M0, FLOAT_ONE, LITERAL = 128, 129, 193, 106, 126, 124, 242, 255
MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1
GUARD_WORDS, OUTPUT_WORDS = 8, 2064
SENTINEL = 0x69696969
CTRL = 26
DST_BREV, DST_BFE_U, DST_BFE_I = 24, 28, 30
SCC_BREV, SCC_BFE_U, SCC_BFE_I, SCC_PACK = 22, 23, 36, 37


def rev32(w):
    return int(f"{w & MASK32:032b}"[::-1], 2)


def bfe64_oracle(x, ctrl, signed):
    off = ctrl & 63
    wd = min((ctrl >> 16) & 127, 64 - off)
    field = (x >> off) & ((1 << wd) - 1)
    if signed and 0 < wd < 64 and ((field >> (wd - 1)) & 1):
        field |= MASK64 ^ ((1 << wd) - 1)
    return 0 if (signed and wd == 0) else field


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


def eval_bfe(lo, hi, ctrl, signed, *, unsigned_for_signed=False,
             width_zero_passthrough=False, scc_low_only=False, ignore_offset_bit5=False):
    val = ((hi & MASK32) << 32) | (lo & MASK32)
    eff_ctrl = ctrl
    if ignore_offset_bit5:
        eff_ctrl = (ctrl & ~0x3F) | (ctrl & 0x1F)
    out = bfe64_oracle(val, eff_ctrl, signed and not unsigned_for_signed)
    if width_zero_passthrough and ((eff_ctrl >> 16) & 127) == 0:
        out = val
    words = (out & MASK32, (out >> 32) & MASK32)
    scc = int(words[0] != 0) if scc_low_only else int(out != 0)
    return words, scc


def eval_case(lo, hi, ctrl, brev_scc, *, brev_no_swap=False, unsigned_for_signed=False,
              width_zero_passthrough=False, scc_low_only=False, ignore_offset_bit5=False):
    brev_words = (rev32(lo), rev32(hi)) if brev_no_swap else (rev32(hi), rev32(lo))
    results = [(brev_words, brev_scc)]
    for signed in (False, True):
        results.append(eval_bfe(lo, hi, ctrl, signed,
                                unsigned_for_signed=unsigned_for_signed,
                                width_zero_passthrough=width_zero_passthrough,
                                scc_low_only=scc_low_only,
                                ignore_offset_bit5=ignore_offset_bit5))
    scc_word = sum(scc << i for i, (_, scc) in enumerate(results))
    return [words for words, _ in results], scc_word


def program(wave_size, source, lo, hi, ctrl, brev_scc, inplace=None):
    """One dispatch: brev, bfe_u64 and bfe_i64 from one VCC/EXEC source value.

    `inplace` names the op ('brev', 'bfe_u' or 'bfe_i') that writes back to
    VCC itself; it runs last so the other two ops still read the original
    source value. Four planes: brev result, bfe_u result, bfe_i result,
    packed SCC word (bit 0 = brev SCC, bit 1 = bfe_u SCC, bit 2 = bfe_i SCC)
    plus a zero word.
    """
    reg = VCC if source == 'vcc' else EXEC
    words = prologue(wave_size)
    words += set_mask(reg, lo, hi)
    words += [sop1(3, CTRL, LITERAL), ctrl]
    order = ['brev', 'bfe_u', 'bfe_i']
    if inplace:
        order = [op for op in order if op != inplace] + [inplace]
    for op in order:
        if op == 'brev':
            dst = VCC if inplace == 'brev' else DST_BREV
            words += [set_scc(brev_scc), sop1(S_BREV_B64, dst, reg),
                      scalar(CSELECT32, SCC_BREV, ONE, ZERO)]
        else:
            signed = op == 'bfe_i'
            opcode = S_BFE_I64 if signed else S_BFE_U64
            dst = VCC if inplace == op else (DST_BFE_I if signed else DST_BFE_U)
            _, scc = eval_bfe(lo, hi, ctrl, signed)
            words += [set_scc(1 - scc), scalar(opcode, dst, reg, CTRL),
                      scalar(CSELECT32, SCC_BFE_I if signed else SCC_BFE_U, ONE, ZERO)]
    # EXEC may have been narrowed as a source; restore it before the vector stores.
    words += enable_exec(wave_size)
    # Pack the three SCC bits: word = brev | (bfe_u << 1) | (bfe_i << 2).
    words += [scalar(LSHL_B32, SCC_PACK, SCC_BFE_U, ONE),
              scalar(OR_B32, SCC_PACK, SCC_PACK, SCC_BREV),
              scalar(LSHL_B32, SCC_BFE_I, SCC_BFE_I, ZERO + 2),
              scalar(OR_B32, SCC_PACK, SCC_PACK, SCC_BFE_I)]
    plane_bytes = 16 * wave_size
    planes = (
        (DST_BREV if inplace != 'brev' else VCC, DST_BREV + 1 if inplace != 'brev' else VCC + 1),
        (DST_BFE_U if inplace != 'bfe_u' else VCC, DST_BFE_U + 1 if inplace != 'bfe_u' else VCC + 1),
        (DST_BFE_I if inplace != 'bfe_i' else VCC, DST_BFE_I + 1 if inplace != 'bfe_i' else VCC + 1),
        (SCC_PACK, ZERO),
    )
    # Only SGPR sources go through vmove: a bare VGPR index would encode an
    # unbound SGPR instead (Task 1/5 repair).
    for plane, (lo_sgpr, hi_sgpr) in enumerate(planes):
        words += [vmove(2, lo_sgpr), vmove(3, hi_sgpr),
                  0xE0741000 | plane * plane_bytes, 0x80080208]
    return words + [0xBF810000]


def cases():
    # (label, wave_size, source, lo, hi, ctrl, brev_scc, inplace)
    wave64 = (
        ("vcc mixed", 'vcc', 0x89ABCDEF, 0x01234567, (16 << 16) | 8, 1, None),
        ("vcc zero", 'vcc', 0x00000000, 0x00000000, (0 << 16) | 0, 0, None),
        ("vcc all-ones", 'vcc', 0xFFFFFFFF, 0xFFFFFFFF, (64 << 16) | 0, 1, None),
        ("vcc cross-word", 'vcc', 0xA0000000, 0x0000000B, (8 << 16) | 28, 0, None),
        ("vcc sign-ext", 'vcc', 0x80000000, 0x00000008, (8 << 16) | 28, 1, None),
        ("vcc past-msb neg", 'vcc', 0x00000000, 0x80000000, (32 << 16) | 40, 0, None),
        ("vcc width-clamp", 'vcc', 0x12345678, 0x80000001, (127 << 16) | 0, 1, None),
        ("exec mixed", 'exec', 0x89ABCDEF, 0x01234567, (16 << 16) | 8, 0, None),
        ("exec hi-only", 'exec', 0x00000000, 0x00000010, (40 << 16) | 0, 1, None),
        ("exec zero-width", 'exec', 0xFFFFFFFF, 0xFFFFFFFF, (0 << 16) | 12, 0, None),
        ("vcc inplace brev", 'vcc', 0x12345678, 0x80000001, (8 << 16) | 32, 1, 'brev'),
        ("vcc inplace bfe_u", 'vcc', 0xA0000000, 0x0000000B, (8 << 16) | 28, 0, 'bfe_u'),
    )
    for label, source, lo, hi, ctrl, brev_scc, inplace in wave64:
        yield (f"wave64 {label}", 64, source, lo, hi, ctrl, brev_scc, inplace)
    wave32 = (
        ("vcc mixed", 'vcc', 0x89ABCDEF, 0x01234567, (16 << 16) | 8, 1, None),
        ("exec past-msb neg", 'exec', 0x00000000, 0x80000000, (32 << 16) | 40, 0, None),
        ("vcc inplace bfe_i", 'vcc', 0x80000000, 0x00000008, (8 << 16) | 28, 1, 'bfe_i'),
        ("exec zero-width", 'exec', 0xFFFFFFFF, 0xFFFFFFFF, (0 << 16) | 12, 1, None),
    )
    for label, source, lo, hi, ctrl, brev_scc, inplace in wave32:
        yield (f"wave32 {label}", 32, source, lo, hi, ctrl, brev_scc, inplace)


def full_reference(**mutant_flags):
    out = []
    for _, _, _, lo, hi, ctrl, brev_scc, _ in cases():
        out.append(eval_case(lo, hi, ctrl, brev_scc, **mutant_flags))
    return out


def controls(cli, sdk, work, root):
    # Compile all three ops from both VCC and EXEC sources and check the
    # DXIL contains the brev unary op and the three 64-bit shift ops.
    for source in ('vcc', 'exec'):
        marker = request(work, root, 64, 64,
                         program(64, source, 0x80000001, 0x00000010, (16 << 16) | 8, 1))
        output = marker.with_suffix(f".{source}.cso")
        result = subprocess.run([cli, sdk, work / 'cache', 'gfx1013-direct-cs@0', marker, output],
                                capture_output=True, text=True)
        assert result.returncode == 0 and output.is_file(), (source, result.stdout, result.stderr)
        dump = subprocess.run([Path(sdk) / 'dxc.exe', '-dumpbin', output],
                              capture_output=True, text=True, check=True).stdout
        for insn in ('@dx.op.unary.i32(i32 30,', 'shl i64', 'lshr i64', 'ashr i64'):
            assert insn in dump, (source, insn, dump)
    # Compile the in-place VCC forms as well.
    for inplace in ('brev', 'bfe_u', 'bfe_i'):
        marker = request(work, root, 64, 64,
                         program(64, 'vcc', 0x12345678, 0, (8 << 16) | 32, 1, inplace=inplace))
        output = marker.with_suffix(f".inplace-{inplace}.cso")
        result = subprocess.run([cli, sdk, work / 'cache', 'gfx1013-direct-cs@0', marker, output],
                                capture_output=True, text=True)
        assert result.returncode == 0 and output.is_file(), (inplace, result.stdout, result.stderr)

    refused = (
        ([sop1(S_BREV_B64, EXEC, 22), 0xBF810000], 'invalid s_brev_b64 destination'),
        ([sop1(S_BREV_B64, M0, 22), 0xBF810000], 'invalid s_brev_b64 destination'),
        ([scalar(S_BFE_U64, 25, 22, CTRL), 0xBF810000], 'invalid s_bfe_u64 destination'),
        ([scalar(S_BFE_U64, 24, 23, CTRL), 0xBF810000], 'invalid s_bfe_u64 source'),
        ([scalar(S_BFE_I64, 24, M0, CTRL), 0xBF810000], 'invalid s_bfe_i64 source'),
        ([scalar(S_BFE_U64, 24, EXEC + 1, CTRL), 0xBF810000], 'invalid s_bfe_u64 source'),
        ([scalar(S_BFE_U64, 24, 22, VCC), 0xBF810000], 'invalid s_bfe_u64 source'),
        ([scalar(S_BFE_U64, 24, 22, FLOAT_ONE), 0xBF810000], 'invalid s_bfe_u64 source'),
    )
    for n, (words, error) in enumerate(refused):
        m = request(work, root, 64, 64, words)
        o = m.with_suffix(f".refused{n}.cso")
        r = subprocess.run([cli, sdk, work / 'cache', 'gfx1013-direct-cs@0', m, o],
                           capture_output=True, text=True)
        assert r.returncode and error in r.stderr, (error, r.stdout, r.stderr)
        assert not o.exists(), o

    baseline = full_reference()
    for label, flags in (
        ('brev no word swap', {'brev_no_swap': True}),
        ('unsigned for signed', {'unsigned_for_signed': True}),
        ('width-zero passthrough', {'width_zero_passthrough': True}),
        ('SCC from low word only', {'scc_low_only': True}),
    ):
        assert full_reference(**flags) != baseline, label

    print('compiled s_brev_b64, s_bfe_u64 and s_bfe_i64 from VCC and EXEC sources '
          '(including in-place VCC); 8 invalid operand/destination forms refused; '
          '4 reference mutants differ')
    return 0


def hardware(replay, sdk, work, root):
    for name, wave_size, source, lo, hi, ctrl, brev_scc, inplace in cases():
        results, scc_word = eval_case(lo, hi, ctrl, brev_scc)
        marker = request(work, root, wave_size, wave_size,
                         program(wave_size, source, lo, hi, ctrl, brev_scc, inplace))
        output = work / 'out.bin'
        result = subprocess.run([replay, sdk, marker, work / 'cache', '0', output, '--direct'])
        if result.returncode == 77:
            return 77
        result.check_returncode()
        actual = struct.unpack(f'<{OUTPUT_WORDS}I', output.read_bytes())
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
        print(f'{name}: results, packed SCC and guards matched')
    return 0


def main(mode, tool, sdk):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        shader = work / 'root.hlsl'
        shader.write_text('#define SIG "DescriptorTable(UAV(u0,numDescriptors=8))"')
        root = work / 'root.bin'
        subprocess.run([Path(sdk) / 'dxc.exe', '-T', 'rootsig_1_1', '-E', 'SIG',
                        '-Fo', root, shader], check=True)
        return {'controls': controls, 'hardware': hardware}[mode](tool, sdk, work, root.read_bytes())


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
