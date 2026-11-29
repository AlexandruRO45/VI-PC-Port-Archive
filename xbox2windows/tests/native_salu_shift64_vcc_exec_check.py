"""Direct compute 64-bit scalar shifts with VCC/EXEC sources (#3224, #2935)."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from native_compute_clear_check import write_request
from native_dpp_mirror_check import vop2
from native_scalar_lds_check import scalar, sop1, vmove


LSHL64, LSHR64, ASHR64 = 0x1F, 0x21, 0x23
CSELECT32, OR_B32, LSHL_B32 = 0x0A, 0x10, 0x1E
ZERO, ONE, NEG_ONE, VCC, EXEC, M0, FLOAT_ONE, LITERAL = 128, 129, 193, 106, 126, 124, 242, 255
MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1
GUARD_WORDS, OUTPUT_WORDS = 8, 2064
SENTINEL = 0x69696969
DST_LSHL, DST_LSHR, DST_ASHR = 24, 26, 28
SCC_LSHL, SCC_LSHR, SCC_ASHR, SCC_PACK = 30, 31, 22, 23
OPS = ((LSHL64, 'lshl'), (LSHR64, 'lshr'), (ASHR64, 'ashr'))
DST_OF = {LSHL64: DST_LSHL, LSHR64: DST_LSHR, ASHR64: DST_ASHR}
SCC_OF = {LSHL64: SCC_LSHL, LSHR64: SCC_LSHR, ASHR64: SCC_ASHR}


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


def program(wave_size, source, lo, hi, amount, inplace=None):
    """One dispatch: all three shifts from one VCC/EXEC source value.

    `inplace` names the op ('lshl' or 'lshr') that writes back to VCC itself;
    it runs last so the other two ops still read the original source value.
    Four planes: lshl result, lshr result, ashr result, packed SCC word
    (bit 0 = lshl SCC, bit 1 = lshr SCC, bit 2 = ashr SCC) plus a zero word.
    """
    reg = VCC if source == 'vcc' else EXEC
    # Two 32-lane groups in wave32, two 64-lane groups in wave64, with
    # 8 bytes per lane and one result word plus one SCC word per lane.
    shift = 9 if wave_size == 64 else 8
    words = enable_exec(wave_size)
    words += [sop1(3, 20, 4), sop1(3, 21, ZERO),
              0xF4080000 | 32 << 6 | 10, 0xFA000020,
              scalar(0x1E, 7, 5, 128 + shift), vop2(0x1A, 8, 131, 0), vop2(0x25, 8, 7, 8)]
    words += set_mask(reg, lo, hi)
    ordered = [op for op, name in OPS if name != inplace] + [op for op, name in OPS if name == inplace]
    name_of = dict(OPS)
    for op in ordered:
        res, scc = eval_shift(op, lo, hi, amount)
        dst = VCC if name_of[op] == inplace else DST_OF[op]
        words += [set_scc(1 - scc), scalar(op, dst, reg, ZERO + amount),
                  scalar(CSELECT32, SCC_OF[op], ONE, ZERO)]
    # EXEC may have been narrowed as a source; restore it before the vector stores.
    words += enable_exec(wave_size)
    # Pack the three SCC bits: word = scc_lshl | (scc_lshr << 1) | (scc_ashr << 2).
    words += [scalar(LSHL_B32, SCC_PACK, SCC_LSHR, ONE),
              scalar(OR_B32, SCC_PACK, SCC_PACK, SCC_LSHL),
              scalar(LSHL_B32, SCC_ASHR, SCC_ASHR, ZERO + 2),
              scalar(OR_B32, SCC_PACK, SCC_PACK, SCC_ASHR)]
    plane_bytes = 16 * wave_size
    planes = (
        (DST_OF[LSHL64] if inplace != 'lshl' else VCC, DST_OF[LSHL64] + 1 if inplace != 'lshl' else VCC + 1),
        (DST_OF[LSHR64] if inplace != 'lshr' else VCC, DST_OF[LSHR64] + 1 if inplace != 'lshr' else VCC + 1),
        (DST_OF[ASHR64], DST_OF[ASHR64] + 1),
        (SCC_PACK, ZERO),
    )
    for plane, (lo_sgpr, hi_sgpr) in enumerate(planes):
        words += [vmove(2, lo_sgpr), vmove(3, hi_sgpr),
                  0xE0741000 | plane * plane_bytes, 0x80080208]
    return words + [0xBF810000]


def eval_shift(op, lo, hi, amount, *, logical_ashr=False, scc_low_only=False,
               mask_amount=True, signed_lshr=False):
    val = ((hi & MASK32) << 32) | (lo & MASK32)
    shift = amount & 63 if mask_amount else amount
    if op == LSHL64:
        res = (val << shift) & MASK64
    elif op == LSHR64 or logical_ashr:
        res = val >> shift if not signed_lshr else (val - (1 << 64) if (val >> 63) else val) >> shift
        res &= MASK64
    else:
        signed_val = val - (1 << 64) if (val >> 63) else val
        res = (signed_val >> shift) & MASK64
    words = (res & MASK32, (res >> 32) & MASK32)
    scc = int(words[0] != 0) if scc_low_only else int(any(words))
    return words, scc


def cases():
    values_vcc = {
        0: (0x89ABCDEF, 0x81234567),
        1: (0, 0),
        31: (MASK32, MASK32),
        32: (0x12345678, 0),
        63: (0, 0x89ABCDEF),
        64: (0, 0x80000000),
    }
    values_exec = {
        0: (1, 0),
        1: (0x80000000, 0),
        31: (0, 1),
        32: (0xFFFFFFFE, MASK32),
        63: (0, 0x80000000),
        64: (0x89ABCDEF, 0x81234567),
    }
    values = {'vcc': values_vcc, 'exec': values_exec}
    for wave_size, amounts in ((64, (0, 1, 31, 32, 63, 64)), (32, (0, 32, 64))):
        for source in ('vcc', 'exec'):
            for amount in amounts:
                lo, hi = values[source][amount]
                inplace = None
                if wave_size == 64 and source == 'vcc' and amount == 1:
                    inplace = 'lshl'
                elif wave_size == 64 and source == 'vcc' and amount == 32:
                    inplace = 'lshr'
                yield (f'wave{wave_size} {source} amount={amount}'
                       + (f' inplace {inplace}' if inplace else ''),
                       wave_size, source, lo, hi, amount, inplace)


def full_reference(**mutant_flags):
    out = []
    for _, _, source, lo, hi, amount, _ in cases():
        results = [eval_shift(op, lo, hi, amount, **mutant_flags) for op, _ in OPS]
        scc_word = sum(scc << i for i, (_, scc) in enumerate(results))
        out.append(([words for words, _ in results], scc_word))
    return out


def controls(cli, sdk, work, root):
    # Compile all three shifts from both VCC and EXEC sources and check the
    # DXIL contains the three 64-bit shift ops.
    for source, (lo, hi) in (('vcc', (0x80000001, 0x00000010)),
                             ('exec', (0x89ABCDEF, 0x81234567))):
        marker = request(work, root, 64, 64, program(64, source, lo, hi, 5))
        output = marker.with_suffix(f'.{source}.cso')
        result = subprocess.run([cli, sdk, work / 'cache', 'gfx1013-direct-cs@0', marker, output],
                                capture_output=True, text=True)
        assert result.returncode == 0 and output.is_file(), (source, result.stdout, result.stderr)
        dump = subprocess.run([Path(sdk) / 'dxc.exe', '-dumpbin', output],
                              capture_output=True, text=True, check=True).stdout
        for insn in ('shl i64', 'lshr i64', 'ashr i64'):
            assert insn in dump, (source, insn, dump)
    # Compile the in-place VCC form as well.
    marker = request(work, root, 64, 64, program(64, 'vcc', 0x12345678, 0, 1, inplace='lshl'))
    output = marker.with_suffix('.inplace.cso')
    result = subprocess.run([cli, sdk, work / 'cache', 'gfx1013-direct-cs@0', marker, output],
                            capture_output=True, text=True)
    assert result.returncode == 0 and output.is_file(), (result.stdout, result.stderr)

    refused = (
        ([scalar(LSHL64, EXEC, 22, ONE), 0xBF810000], 'invalid s_lshl_b64 destination'),
        ([scalar(LSHR64, 25, 22, ONE), 0xBF810000], 'invalid s_lshr_b64 destination'),
        ([scalar(ASHR64, 24, 23, ONE), 0xBF810000], 'invalid s_ashr_i64 source'),
        ([scalar(LSHL64, 24, M0, ONE), 0xBF810000], 'invalid s_lshl_b64 source'),
        ([scalar(LSHR64, 24, FLOAT_ONE, ONE), 0xBF810000], 'invalid s_lshr_b64 source'),
        ([scalar(ASHR64, 24, 22, FLOAT_ONE), 0xBF810000], 'invalid s_ashr_i64 source'),
        ([scalar(LSHL64, 24, 22, VCC), 0xBF810000], 'invalid s_lshl_b64 source'),
        ([scalar(LSHL64, 24, 22, M0), 0xBF810000], 'invalid s_lshl_b64 source'),
        ([scalar(ASHR64, 24, EXEC + 1, ONE), 0xBF810000], 'invalid s_ashr_i64 source'),
        ([scalar(LSHR64, 24, 22, EXEC), 0xBF810000], 'invalid s_lshr_b64 source'),
    )
    for n, (words, error) in enumerate(refused):
        m = request(work, root, 64, 64, words)
        o = m.with_suffix(f'.refused{n}.cso')
        r = subprocess.run([cli, sdk, work / 'cache', 'gfx1013-direct-cs@0', m, o],
                           capture_output=True, text=True)
        assert r.returncode and error in r.stderr, (error, r.stdout, r.stderr)
        assert not o.exists(), o

    baseline = full_reference()
    for label, flags in (
        ('logical ashr', {'logical_ashr': True}),
        ('SCC from low word only', {'scc_low_only': True}),
        ('unmasked shift amount', {'mask_amount': False}),
        ('signed lshr', {'signed_lshr': True}),
    ):
        assert full_reference(**flags) != baseline, label

    print('compiled s_lshl_b64, s_lshr_b64 and s_ashr_i64 from VCC and EXEC sources '
          '(including in-place VCC); 10 invalid operand/destination forms refused; '
          '4 reference mutants differ')
    return 0


def hardware(replay, sdk, work, root):
    for name, wave_size, source, lo, hi, amount, inplace in cases():
        results = [eval_shift(op, lo, hi, amount) for op, _ in OPS]
        scc_word = sum(scc << i for i, (_, scc) in enumerate(results))
        results = [words for words, _ in results]
        marker = request(work, root, wave_size, wave_size,
                         program(wave_size, source, lo, hi, amount, inplace))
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
