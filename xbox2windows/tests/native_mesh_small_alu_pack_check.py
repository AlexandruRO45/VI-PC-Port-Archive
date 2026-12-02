"""Mesh small ALU forms and v_pack_b32_f16 constant sources in the direct DXIL path.

  native_mesh_small_alu_pack_check.py COMPILE_DXIL DXC_BIN_DIR

Each case is a source-built gfx1013 mesh program compiled with compile_dxil (gfx1013-raw-ms) and dumped with
dxc -dumpbin. No GPU is used. The checks cover:

- v_pack_b32_f16 with constant sources: an inline float reads its binary16 encoding, an inline integer its value
  truncated to 16 bits and a literal its low 16 bits; abs clears bit 15, then neg toggles it. The exported word is
  evaluated from the emitted integer IR and compared bit for bit.
- v_cmpx_<pred>_f32 for the 14 fcmp predicates, with ordered and unordered NaN behavior.
- s_cmpk_<op>_{i32,u32}: SIMM16 zero-extended for u32, sign-extended for i32, SCC driving s_cselect_b32.
- s_bcnt0/1_i32_b32: the DXIL countbits result and SCC = (D != 0).
- v_min_f32 (DXIL FMin) and v_bfi_b32 ((S0 & S1) | (~S0 & S2)).
- Uniformity: a result from uniform sources needs no v_readfirstlane broadcast; one varying source does.
- Fail-closed controls: unsupported modifiers, encodings, special operands, undefined registers and a register
  written only under a narrowed EXEC.
"""
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from native_direct_mesh_check import (TRIANGLE_LAYOUT, _sop1, _v_mov_b32, _vopc, assert_cmpx_ne,
                                      assert_export_column, assert_position_x, assert_readfirstlane_broadcast,
                                      triangle, v_cmpx_words)

VALUE = r'%[\w.]+'
HALF_INLINE = {240: 0x3800, 241: 0xb800, 242: 0x3c00, 243: 0xbc00, 244: 0x4000, 245: 0xc000, 246: 0x4400,
               247: 0xc400, 248: 0x3118}


def vop3(op, dst, s0, s1, s2=0, opsel=0, absm=0, neg=0, clamp=0, omod=0):
    return [0xD4000000 | op << 16 | clamp << 15 | opsel << 11 | absm << 8 | dst,
            s0 | s1 << 9 | s2 << 18 | omod << 27 | neg << 29]


def vop2(op, dst, src0, vsrc1):
    return (op & 0x3F) << 25 | (dst & 0xFF) << 17 | (vsrc1 & 0xFF) << 9 | (src0 & 0x1FF)


def sopk(op, sdst, simm):
    return 0xB0000000 | op << 23 | sdst << 16 | (simm & 0xFFFF)


def s_mov_literal(dst, value):
    return [_sop1(3, dst, 255), value & 0xFFFFFFFF]


def ir_i32(value):
    """An i32 constant as the dumped IR may spell it: unsigned or two's complement."""
    value &= 0xFFFFFFFF
    signed = value - (1 << 32) if value & 0x80000000 else value
    return '(?:%d|%d)' % (value, signed) if signed != value else str(value)


def pack(dst, s0, s1, **mods):
    return vop3(0x311, dst, s0, s1, **mods)


def raw_x(program, body):
    """POS0.x carries the raw bits of v1, which body computes. v2 = v0 >> 1 stays the y input."""
    return program[:5] + program[6:7] + body + program[8:]


def half_value(source, literal=0):
    if source in HALF_INLINE:
        return HALF_INLINE[source]
    if 128 <= source <= 192:
        return source - 128
    if 193 <= source <= 208:
        return (192 - source) & 0xFFFF
    if source == 255:
        return literal & 0xFFFF
    raise ValueError(source)


def pack_reference(s0, s1, absm=0, neg=0, literal=0, neg_first=False):
    out = 0
    for j, source in enumerate((s0, s1)):
        h = half_value(source, literal)
        if neg_first and neg >> j & 1:
            h ^= 0x8000
        if absm >> j & 1:
            h &= 0x7FFF
        if not neg_first and neg >> j & 1:
            h ^= 0x8000
        out |= h << 16 * j
    return out


def evaluate_column(text, column):
    """Evaluate the integer IR feeding one POS0 column. Every leaf must be a constant."""
    defs = {}
    for line in text.splitlines():
        m = re.match(r'\s*(%[\w.]+) = (.*?)\s*(?:;.*)?$', line)
        if m:
            defs[m.group(1)] = m.group(2)

    def value(token):
        if not token.startswith('%'):
            return int(token) & 0xFFFFFFFF
        expr = defs[token]
        m = re.fullmatch(r'(and|or|xor|shl|lshr|add|sub) i32 (\S+), (\S+)', expr)
        if m:
            a, b = value(m.group(2)), value(m.group(3))
            return {'and': a & b, 'or': a | b, 'xor': a ^ b, 'shl': a << b, 'lshr': a >> b,
                    'add': a + b, 'sub': a - b}[m.group(1)] & 0xFFFFFFFF
        m = re.fullmatch(r'bitcast (?:i32|float) (\S+) to (?:i32|float)', expr)
        if m:
            return value(m.group(1))
        raise AssertionError('not a constant integer chain: %s = %s' % (token, expr))

    store = re.search(rf'call void @dx\.op\.storeVertexOutput\.f32\(i32 171, i32 \d+, i32 0, i8 {column}, '
                      rf'float ({VALUE}),', text)
    assert store, text
    return value(store.group(1))


def assert_scc_select(text, compare):
    """SCC from one icmp selects 1 or 0 through s_cselect_b32 into POS0.x."""
    cond = re.search(rf'(?P<cond>{VALUE}) = {compare}\n', text)
    assert cond, (compare, text)
    scc = re.search(rf'(?P<scc>{VALUE}) = zext i1 {re.escape(cond["cond"])} to i32\n', text)
    assert scc, text
    take = re.search(rf'(?P<take>{VALUE}) = icmp ne i32 {re.escape(scc["scc"])}, 0\n', text)
    assert take, text
    assert_position_x(text, rf'select i1 {re.escape(take["take"])}, i32 1, i32 0')


def assert_no_broadcast(text):
    assert 'meshReadFirstLane' not in text and 'waveReadLaneFirst' not in text, text


def main():
    compiler, sdk = map(Path, sys.argv[1:])
    counts = {}

    def count(group):
        counts[group] = counts.get(group, 0) + 1

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = root / 'fixture.m57'
        raw.with_suffix('.mslayout').write_text(TRIANGLE_LAYOUT)

        def run(name, words, expected=None):
            raw.write_bytes(struct.pack('<%dI' % len(words), *words))
            out = root / (name + '.dxil')
            result = subprocess.run([compiler, sdk, root / 'cache', 'gfx1013-raw-ms', raw, out],
                                    capture_output=True, text=True)
            if expected is not None:
                assert result.returncode and expected in result.stderr and not out.exists(), \
                    (name, expected, result.stdout, result.stderr)
                count('refusals')
                return ''
            assert result.returncode == 0, (name, result.stderr)
            return subprocess.check_output([sdk / 'dxc.exe', '-dumpbin', out], text=True)

        program = triangle()

        # --- v_pack_b32_f16 constant sources -------------------------------------------------------------
        pack_cases = [
            # (s0, s1, abs, neg, literal)
            (128, 128, 0, 0, 0),             # integer 0 twice: +0.0 halves
            (242, 243, 0, 0, 0),             # 1.0, -1.0
            (240, 241, 0, 0, 0),             # 0.5, -0.5
            (248, 244, 0, 0, 0),             # 1/(2*pi), 2.0
            (246, 247, 0, 0, 0),             # 4.0, -4.0
            (129, 193, 0, 0, 0),             # integers 1 and -1: 0x0001 and 0xffff, not 1.0 and -1.0
            (192, 208, 0, 0, 0),             # integers 64 and -16: 0x0040 and 0xfff0
            (255, 242, 0, 0, 0x12345678),    # literal: its low half 0x5678
            (243, 255, 0, 0, 0xBEEF3C01),    # literal as src1: 0x3c01
            (243, 242, 1, 2, 0),             # |-1.0|, -(1.0)
            (128, 128, 3, 3, 0),             # abs then neg of +0: -0.0 in both halves
            (193, 241, 1, 1, 0),             # -(|0xffff|) = 0xffff; |-0.5| = 0.5
            (255, 129, 1, 3, 0xFFFFFFFF),    # literal 0xffff: abs then neg gives 0xffff; neg of 1 gives 0x8001
        ]
        for s0, s1, absm, neg, literal in pack_cases:
            words = pack(1, s0, s1, absm=absm, neg=neg) + ([literal] if 255 in (s0, s1) else [])
            text = run('pack-%d-%d-%d-%d' % (s0, s1, absm, neg), raw_x(program, words))
            want = pack_reference(s0, s1, absm, neg, literal)
            got = evaluate_column(text, 0)
            assert got == want, (s0, s1, absm, neg, hex(got), hex(want))
            # Pure integer bit operations: no float conversion or compare reaches the packed word.
            assert not re.search(r'legacyF16ToF32|legacyF32ToF16|fptrunc|fpext', text), text
            # Control: neg before abs must give a different word wherever both act.
            if absm & neg:
                assert got != pack_reference(s0, s1, absm, neg, literal, neg_first=True), (s0, s1, absm, neg)
            count('v_pack_b32_f16 constant')
        # A constant beside a VGPR, and a VGPR's high half through op_sel.
        text = run('pack-vgpr-high', raw_x(program, pack(1, 242, 256, opsel=2)))
        high = re.search(rf'(?P<shift>{VALUE}) = lshr i32 (?P<v>{VALUE}), 16\n\s*(?P<half>{VALUE}) = and i32 '
                         rf'(?P=shift), 65535\n', text)
        assert high, text
        moved = re.search(rf'(?P<moved>{VALUE}) = shl i32 {re.escape(high["half"])}, 16\n\s*'
                          rf'(?P<word>{VALUE}) = or i32 15360, (?P=moved)\n', text)
        assert moved, text
        count('v_pack_b32_f16 constant')
        # The bits travel unchanged into POS0.x.
        assert re.search(rf'{VALUE} = bitcast i32 {re.escape(moved["word"])} to float', text), text

        pack_refusals = [
            ('opsel-src0-inline', pack(1, 242, 256, opsel=1), 'high-half op_sel on a constant source'),
            ('opsel-src1-integer', pack(1, 256, 129, opsel=2), 'high-half op_sel on a constant source'),
            ('opsel-literal', pack(1, 256, 255, opsel=2) + [0x3C00BC00], 'high-half op_sel on a constant source'),
            ('scc-source', pack(1, 253, 256), 'unsupported v_pack_b32_f16 constant source'),
            ('vccz-source', pack(1, 256, 251), 'unsupported v_pack_b32_f16 constant source'),
            ('execz-source', pack(1, 252, 256), 'unsupported v_pack_b32_f16 constant source'),
            ('reserved-source', pack(1, 209, 256), 'unsupported v_pack_b32_f16 constant source'),
            ('lds-direct-source', pack(1, 254, 256), 'unsupported v_pack_b32_f16 constant source'),
            ('clamp', pack(1, 242, 256, clamp=1), 'unsupported v_pack_b32_f16 clamp or omod'),
            ('omod', pack(1, 242, 256, omod=1), 'unsupported v_pack_b32_f16 clamp or omod'),
            ('dst-opsel', pack(1, 242, 256, opsel=8), 'destination or third-source modifier'),
            ('src2-opsel', pack(1, 242, 256, opsel=4), 'destination or third-source modifier'),
            ('src2-abs', pack(1, 242, 256, absm=4), 'destination or third-source modifier'),
            ('src2-neg', pack(1, 242, 256, neg=4), 'destination or third-source modifier'),
            ('undefined-vgpr', pack(1, 265, 242), 'unproven mesh entry register 265'),
        ]
        for name, words, why in pack_refusals:
            run('pack-' + name, raw_x(program, words), why)

        # --- v_cmpx_<pred>_f32 ----------------------------------------------------------------------------
        half = (_v_mov_b32(2, 240),)              # v2 = 0.5
        nan = (_v_mov_b32(2, 255), 0x7FC00000)    # v2 = quiet NaN
        predicates = [(0x11, 'lt', 'olt'), (0x12, 'eq', 'oeq'), (0x13, 'le', 'ole'), (0x14, 'gt', 'ogt'),
                      (0x15, 'lg', 'one'), (0x16, 'ge', 'oge'), (0x17, 'o', 'ord'), (0x18, 'u', 'uno'),
                      (0x19, 'nge', 'ult'), (0x1A, 'nlg', 'ueq'), (0x1B, 'ngt', 'ule'), (0x1C, 'nle', 'ugt'),
                      (0x1D, 'neq', 'une'), (0x1E, 'nlt', 'uge')]
        for opcode, name, fcmp in predicates:
            for case, prepare in (('half', half), ('nan', nan)):
                text = run(f'cmpx-{name}-{case}', v_cmpx_words(program, [_vopc(opcode, 242, 2)], prepare))
                assert_cmpx_ne(text, rf'fcmp {fcmp} float {VALUE}, {VALUE}')
                # Ordered predicates drop a NaN lane from EXEC; unordered ones keep it. No other fcmp appears.
                other = 'u' if fcmp[0] == 'o' else 'o'
                assert not re.search(rf'fcmp {other}\w+ float', text), (name, text)
                count('v_cmpx_*_f32')
        # The e64 forms of eq and neq narrow EXEC the same way.
        for opcode, name, fcmp in ((0x12, 'eq', 'oeq'), (0x1D, 'neq', 'une')):
            text = run(f'cmpx-{name}-e64', v_cmpx_words(program, vop3(opcode, 106, 242, 258), half))
            assert_cmpx_ne(text, rf'fcmp {fcmp} float {VALUE}, {VALUE}')
            count('v_cmpx_*_f32')
        # Float modifiers, clamp, constant predicates and class stay refused.
        state = 'unsupported mesh instruction or EXEC state: '
        for name, words, why in (
            ('eq-abs', vop3(0x12, 106, 242, 258, absm=2), state + 'v_cmpx_eq_f32'),
            ('neq-neg', vop3(0x1D, 106, 242, 258, neg=1), state + 'v_cmpx_neq_f32'),
            ('eq-clamp', vop3(0x12, 106, 242, 258, clamp=1), state + 'v_cmpx_eq_f32'),
            ('f', [_vopc(0x10, 242, 2)], state + 'v_cmpx_f_f32'),
            ('tru', [_vopc(0x1F, 242, 2)], state + 'v_cmpx_tru_f32'),
            ('class', [_vopc(0x98, 242, 2)], state + 'v_cmpx_class_f32'),
            ('eq-undefined', [_vopc(0x12, 242, 9)], 'unproven mesh entry register 265'),
        ):
            run('cmpx-' + name, v_cmpx_words(program, words, half), why)

        # --- s_cmpk_<op>_{i32,u32} ------------------------------------------------------------------------
        def cmpk_words(op, simm, left=5, sdst=20):
            return (program[:5] + s_mov_literal(20, left) + [sopk(op, sdst, simm), 0x85168081, 0x7E020216] +
                    program[6:])  # s_cselect_b32 s22, 1, 0; v_mov_b32 v1, s22

        cmpk = [(3, 'eq_i32', 'eq'), (4, 'lg_i32', 'ne'), (5, 'gt_i32', 'sgt'), (6, 'ge_i32', 'sge'),
                (7, 'lt_i32', 'slt'), (8, 'le_i32', 'sle'), (9, 'eq_u32', 'eq'), (10, 'lg_u32', 'ne'),
                (11, 'gt_u32', 'ugt'), (12, 'ge_u32', 'uge'), (13, 'lt_u32', 'ult'), (14, 'le_u32', 'ule')]
        for op, name, predicate in cmpk:
            signed = name.endswith('i32')
            for simm in (7, 0x8000, 0xFFFF):
                # i32 sign-extends SIMM16 (0x8000 -> -32768, 0xffff -> -1); u32 zero-extends it.
                extended = (simm - 0x10000 if simm & 0x8000 else simm) & 0xFFFFFFFF if signed else simm
                text = run(f'cmpk-{name}-{simm:x}', cmpk_words(op, simm))
                assert_scc_select(text, rf'icmp {predicate} i32 5, {ir_i32(extended)}')
                # The other extension must not appear in the compare.
                wrong = simm if signed else (simm - 0x10000 if simm & 0x8000 else simm) & 0xFFFFFFFF
                if wrong != extended:
                    assert not re.search(rf'icmp {predicate} i32 5, {ir_i32(wrong)}\n', text), (name, simm)
                count('s_cmpk_*')
        for name, sdst in (('vcc-lo', 106), ('vcc-hi', 107), ('m0', 124), ('exec-lo', 126), ('exec-hi', 127)):
            run('cmpk-' + name, cmpk_words(11, 7, sdst=sdst), 'mesh SOPK compare of a special register')
        run('cmpk-unbound', cmpk_words(3, 7, sdst=90), 'unbound numeric SGPR s90')

        # --- s_bcnt0/1_i32_b32 ----------------------------------------------------------------------------
        def bcnt_words(op, src, extra=(), dst=21):
            # D -> POS0.x and SCC (through s_cselect_b32 s22, 1, 0) -> POS0.y.
            return (program[:5] + list(extra) + [_sop1(op, dst, src), 0x85168081, 0x7E020215, 0x7E040216] +
                    program[7:])

        for op, name in ((0x0F, 'bcnt1'), (0x0D, 'bcnt0')):
            for case, src, extra, operand in (('sgpr', 20, s_mov_literal(20, 0x00F0F0F1), '15790321'),
                                              ('inline', 135, (), '7')):
                text = run(f's-{name}-{case}', bcnt_words(op, src, extra))
                if name == 'bcnt0':
                    inverted = re.search(rf'(?P<inv>{VALUE}) = xor i32 {operand}, {ir_i32(0xFFFFFFFF)}\n', text)
                    assert inverted, text
                    operand = re.escape(inverted['inv'])
                result = re.search(rf'(?P<d>{VALUE}) = call i32 @dx\.op\.unaryBits\.i32\(i32 31, i32 {operand}\)',
                                   text)
                assert result, text
                d = re.escape(result['d'])
                nonzero = re.search(rf'(?P<nz>{VALUE}) = icmp ne i32 {d}, 0\n\s*(?P<scc>{VALUE}) = zext i1 '
                                    rf'(?P=nz) to i32\n', text)
                assert nonzero, text
                take = re.search(rf'(?P<take>{VALUE}) = icmp ne i32 {re.escape(nonzero["scc"])}, 0\n', text)
                assert take, text
                chosen = re.search(rf'(?P<c>{VALUE}) = select i1 {re.escape(take["take"])}, i32 1, i32 0\n', text)
                assert chosen, text
                assert_export_column(text, result['d'], 0)
                assert_export_column(text, chosen['c'], 1)
                count('s_bcnt*_i32_b32')
        for name, words, why in (
            ('exec', bcnt_words(0x0F, 126), 'mesh scalar bit count of a special register'),
            ('vcc', bcnt_words(0x0F, 106), 'mesh scalar bit count of a special register'),
            ('m0', bcnt_words(0x0D, 124), 'mesh scalar bit count of a special register'),
            ('to-vcc', bcnt_words(0x0F, 20, s_mov_literal(20, 1), dst=106), 'mesh scalar write to VCC'),
            ('to-exec', bcnt_words(0x0F, 20, s_mov_literal(20, 1), dst=126), 'mesh scalar write to EXEC'),
            ('unbound', bcnt_words(0x0F, 90), 'unbound numeric SGPR s90'),
        ):
            run('s-bcnt-' + name, words, why)

        # --- v_min_f32 ------------------------------------------------------------------------------------
        text = run('v-min-f32-e32', raw_x(program, [vop2(0x0F, 1, 242, 2)]))
        fmin = re.search(rf'(?P<r>{VALUE}) = call float @dx\.op\.binary\.f32\(i32 36, float (?P<a>{VALUE}), '
                         rf'float (?P<b>{VALUE})\)', text)
        assert fmin and 'dx.op.binary.f32(i32 35' not in text, text
        assert re.search(rf'{re.escape(fmin["a"])} = bitcast i32 1065353216 to float', text), text
        bits = re.search(rf'(?P<bits>{VALUE}) = bitcast float {re.escape(fmin["r"])} to i32', text)
        assert bits, text
        assert re.search(rf'{VALUE} = bitcast i32 {re.escape(bits["bits"])} to float', text), text
        count('v_min_f32')
        # VOP3 abs on src0 and neg on src1 are sign-bit operations before FMin.
        text = run('v-min-f32-abs-neg', raw_x(program, vop3(0x10F, 1, 256, 258, absm=1, neg=2)))
        absolute = re.search(rf'(?P<a>{VALUE}) = and i32 {VALUE}, 2147483647\n', text)
        negated = re.search(rf'(?P<b>{VALUE}) = xor i32 {VALUE}, {ir_i32(0x80000000)}\n', text)
        assert absolute and negated and 'dx.op.binary.f32(i32 36' in text, text
        count('v_min_f32')
        # Under a narrowed EXEC the result merges with the old v1 per lane.
        # s_mov_b64 s[22:23], exec; v_cmpx_eq_f32 1.0, v2; s_cbranch_execz +1; v_min_f32 v1, -0.5, v2;
        # s_mov_b64 exec, s[22:23]
        body = [0xBE96047E, _vopc(0x12, 242, 2), 0xBF880001, vop2(0x0F, 1, 241, 2), 0xBEFE0416]
        text = run('v-min-f32-narrowed', program[:7] + list(half) + body + program[7:])
        pred = re.search(rf'(?P<p>{VALUE}) = fcmp oeq float {VALUE}, {VALUE}\n', text)
        result = re.search(rf'(?P<r>{VALUE}) = call float @dx\.op\.binary\.f32\(i32 36,', text)
        assert pred and result, text
        min_bits = re.search(rf'(?P<bits>{VALUE}) = bitcast float {re.escape(result["r"])} to i32\n', text)
        assert min_bits, text
        assert re.search(rf'{VALUE} = select i1 {re.escape(pred["p"])}, i32 {re.escape(min_bits["bits"])}, '
                         rf'i32 {VALUE}\n', text), text
        count('v_min_f32')
        for name, words, why in (
            ('clamp', vop3(0x10F, 1, 242, 258, clamp=1), 'unsupported mesh v_min_f32 operand modifiers'),
            ('omod', vop3(0x10F, 1, 242, 258, omod=1), 'unsupported mesh v_min_f32 operand modifiers'),
            ('opsel', vop3(0x10F, 1, 242, 258, opsel=1), 'unsupported mesh v_min_f32 operand modifiers'),
            ('dpp', [vop2(0x0F, 1, 250, 2), 0xFF00B100], 'unsupported mesh v_min_f32 operand modifiers'),
            ('sdwa', [vop2(0x0F, 1, 249, 2), 0x06060600], 'unsupported mesh v_min_f32 operand modifiers'),
            ('undefined', [vop2(0x0F, 1, 242, 9)], 'unproven mesh entry register 265'),
        ):
            run('v-min-f32-' + name, raw_x(program, words), why)
        # A VGPR written only under a narrowed EXEC has no value on the other lanes after the restore.
        partial = [0xBE96047E, _vopc(0x12, 242, 2), 0xBF880001, vop2(0x0F, 9, 241, 2), 0xBEFE0416,
                   _v_mov_b32(1, 265)]
        run('v-min-f32-partial-read', program[:7] + list(half) + partial + program[7:],
            'graphics register undefined on an incoming path: 265')

        # --- v_bfi_b32 ------------------------------------------------------------------------------------
        bfi_inputs = [(0x0F0F0F0F, 0x12345678, 0x9ABCDEF0), (0xFFFF0000, 0xDEADBEEF, 0x01234567),
                      (0, 0xFFFFFFFF, 0x13579BDF), (0xFFFFFFFF, 0x2468ACE0, 0)]
        for a, b, c in bfi_inputs:
            words = s_mov_literal(20, a) + s_mov_literal(21, b) + s_mov_literal(22, c) + vop3(0x14A, 1, 20, 21, 22)
            text = run('v-bfi-b32-%08x' % a, raw_x(program, words))
            got = evaluate_column(text, 0)
            want = (a & b) | (~a & c & 0xFFFFFFFF)
            assert got == want, (hex(a), hex(b), hex(c), hex(got), hex(want))
            # Control: swapping the selected sources must give a different word for these inputs.
            assert got != (a & c) | (~a & b & 0xFFFFFFFF) or b == c, hex(a)
            count('v_bfi_b32')
        # Inline constants and a VGPR selector.
        text = run('v-bfi-b32-vgpr', raw_x(program, vop3(0x14A, 1, 256, 133, 131)))
        # The emission order of the two terms is not fixed, so each is found by its operands.
        keep = re.search(rf'(?P<keep>{VALUE}) = and i32 (?P<sel>{VALUE}), 5\n', text)
        assert keep, text
        inv = re.search(rf'(?P<inv>{VALUE}) = xor i32 {re.escape(keep["sel"])}, {ir_i32(0xFFFFFFFF)}\n', text)
        assert inv, text
        other = re.search(rf'(?P<other>{VALUE}) = and i32 {re.escape(inv["inv"])}, 3\n', text)
        assert other, text
        selected = re.search(rf'(?P<r>{VALUE}) = or i32 {re.escape(keep["keep"])}, {re.escape(other["other"])}\n',
                             text)
        assert selected, text
        assert re.search(rf'{VALUE} = bitcast i32 {re.escape(selected["r"])} to float', text), text
        count('v_bfi_b32')
        for name, words, why in (
            ('abs', vop3(0x14A, 1, 256, 133, 131, absm=1), 'direct ALU operand modifiers'),
            ('neg', vop3(0x14A, 1, 256, 133, 131, neg=4), 'direct ALU operand modifiers'),
            ('clamp', vop3(0x14A, 1, 256, 133, 131, clamp=1), 'unsupported mesh v_bfi_b32 operand modifiers'),
            ('omod', vop3(0x14A, 1, 256, 133, 131, omod=2), 'unsupported mesh v_bfi_b32 operand modifiers'),
            ('opsel', vop3(0x14A, 1, 256, 133, 131, opsel=2), 'unsupported mesh v_bfi_b32 operand modifiers'),
            ('undefined', vop3(0x14A, 1, 256, 133, 265), 'unproven mesh entry register 265'),
            ('unbound-sgpr', vop3(0x14A, 1, 90, 133, 256), 'unbound numeric SGPR s90'),
        ):
            run('v-bfi-b32-' + name, raw_x(program, words), why)

        # --- Uniformity through v_readfirstlane_b32 -------------------------------------------------------
        # Uniform sources prove the VGPR result uniform: v_readfirstlane_b32 reads it without a broadcast.
        # One varying source (v0, the lane index) requires the group-shared broadcast.
        def readfirstlane(body):
            return (program[:7] + s_mov_literal(20, 0x3C00BC00) + s_mov_literal(21, 0x0F0F0F0F) + body +
                    [0x7E240506, 0x7E020C12] + program[8:])  # v_readfirstlane_b32 s18, v6; v_cvt_f32_u32 v1, s18

        uniform_cases = [
            ('pack-constants', pack(6, 242, 243)),
            ('pack-sgpr-high', pack(6, 20, 244, opsel=1)),
            ('min-sgpr', vop3(0x10F, 6, 20, 242)),
            ('bfi-sgprs', vop3(0x14A, 6, 21, 20, 133)),
        ]
        varying_cases = [
            ('pack-vgpr', pack(6, 242, 256)),
            ('min-vgpr', vop3(0x10F, 6, 20, 256)),
            ('bfi-vgpr-selector', vop3(0x14A, 6, 256, 20, 21)),
            ('bfi-vgpr-src2', vop3(0x14A, 6, 21, 20, 256)),
        ]
        for name, body in uniform_cases:
            assert_no_broadcast(run('uniform-' + name, readfirstlane(body)))
            count('uniformity')
        for name, body in varying_cases:
            assert_readfirstlane_broadcast(run('varying-' + name, readfirstlane(body)), 64)
            count('uniformity')

    print('native_mesh_small_alu_pack: ' + ', '.join('%s %d' % item for item in counts.items()))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main()
