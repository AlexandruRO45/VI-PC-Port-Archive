"""v_cmp_*/v_cmpx_*_f64 and v_cmp/cmpx_class_f64 in the direct compute path (#3518 follow-up).

  native_cmp_f64_check.py model
  native_cmp_f64_check.py ir <native_compute_ir_dump>
  native_cmp_f64_check.py controls <compile_dxil> <sdk bin dir>
  native_cmp_f64_check.py hardware <native_store_replay> <sdk bin dir>

The lowering uses 32-bit integer operations only: each operand is mapped to an unsigned two-word key
(negative values invert both words, non-negative values set the sign bit, and both signed zeros map to
the same key), so the 16 predicates reduce to unsigned 32-bit comparisons, and the class test reduces to
a 10-bit mask built from the sign, exponent and fraction fields. No double, no 64-bit integer and no
float comparison is emitted, matching the v_min_f64 / v_max_f64 / v_ldexp_f64 follow-ups to #3518 and
the `cmp_f64` / `f64_comparison` reference in tools/pixel_aot.py. The VOPC words were assembled by
hand from the GFX10 encoding (v_cmp_*_f64 = 0x20 + predicate, v_cmpx_*_f64 = 0x30 + predicate,
v_cmp_class_f64 = 0xA8, v_cmpx_class_f64 = 0xB8); the prologue and store words follow
native_minmax_f64_check.py, the EXEC dance follows native_vopc_cmp64_check.py and the wave64 request
follows native_smem_vcc_wave64_check.py.

The `model` mode is pure Python and runs on Linux: it cross-checks every predicate against Python float
semantics and every class bit against a float classifier over boundary values, checks abs/neg modifiers,
round-trips the word builders through decoders, and pins ten self-mutations of the reference helpers.
The `ir` mode dumps every form through the IR dumper and asserts the module contains no double, no i64
and no fcmp, that the ballot and integer key-comparison idioms are present, and that the store addresses
are the expected contiguous range. The IR interpreter cannot value-check a ballot (it models
`waveActiveBallot` as all-ones), so values are verified by the `model` and `hardware` modes, not here.
The `hardware` mode runs real compute dispatches and compares every stored word against the reference.
"""
from pathlib import Path
import math
import random
import re
import struct
import subprocess
import sys
import tempfile
import zlib

import native_f16_alu_check as F
from native_compute_clear_check import write_request
from native_direct_container_check import pack as container_pack, words as container_words
from native_dpp_mirror_check import vop2
from native_dpp_quad_check import request
from native_scalar_lds_check import scalar, sop1, vmove

PREDICATES = ['f', 'lt', 'eq', 'le', 'gt', 'lg', 'ge', 'o', 'u',
              'nge', 'nlg', 'ngt', 'nle', 'neq', 'nlt', 'tru']
CMP_OP = {p: 0x20 + i for i, p in enumerate(PREDICATES)}
CMPX_OP = {p: 0x30 + i for i, p in enumerate(PREDICATES)}
CLASS_CMP, CLASS_CMPX = 0xA8, 0xB8

POS_ZERO = 0x0000000000000000
NEG_ZERO = 0x8000000000000000
ONE = 0x3FF0000000000000
NEG_ONE = 0xBFF0000000000000
HALF = 0x3FE0000000000000
NEG_HALF = 0xBFE0000000000000
TWO = 0x4000000000000000
FOUR = 0x4010000000000000
MIN_SUB = 0x0000000000000001
MAX_SUB = 0x000FFFFFFFFFFFFF
NEG_MIN_SUB = 0x8000000000000001
NEG_MAX_SUB = 0x800FFFFFFFFFFFFF
SMALLEST_NORMAL = 0x0010000000000000
DBL_MAX = 0x7FEFFFFFFFFFFFFF
NEG_DBL_MAX = 0xFFEFFFFFFFFFFFFF
INF = 0x7FF0000000000000
NINF = 0xFFF0000000000000
QNAN = 0x7FF8000000001234
NEG_QNAN = 0xFFF8000000001234
SNAN = 0x7FF0000000000001
NEG_SNAN = 0xFFF0000000000001
# NaNs whose high word alone distinguishes them: a sNaN with payload bits above bit 51
# (magnitude > 0x7FF00000) and a qNaN with a zero low word. The first WIN-VERIFY round caught
# the lowering misclassifying both as normal (an `eq` test against 0x7FF00000); see the fix
# note in docs/experiments/native-direct-cmp-f64.md.
SNAN_HI_PAYLOAD = 0x7FF4000000000000
QNAN_ZERO_LO = 0x7FF8000000000000
HI_EQ_A = 0x3FF0000000000001
HI_EQ_B = 0x3FF0000000000000
HI_EQ_NEG_A = 0xBFF0000000000002
HI_EQ_NEG_B = 0xBFF0000000000001

VALUES = [POS_ZERO, NEG_ZERO, ONE, NEG_ONE, HALF, TWO, FOUR, MIN_SUB, MAX_SUB,
          NEG_MIN_SUB, NEG_MAX_SUB, SMALLEST_NORMAL, DBL_MAX, NEG_DBL_MAX, INF, NINF,
          QNAN, NEG_QNAN, SNAN, NEG_SNAN, SNAN_HI_PAYLOAD, QNAN_ZERO_LO, HI_EQ_A, HI_EQ_B,
          HI_EQ_NEG_A, HI_EQ_NEG_B]
# Inline binary64 constants 240..247 and integer 0 (128): (low word, high word).
INLINE_F64 = {128: (0, 0), 240: (0, 0x3FE00000), 241: (0, 0xBFE00000),
              242: (0, 0x3FF00000), 243: (0, 0xBFF00000), 244: (0, 0x40000000),
              245: (0, 0xC0000000), 246: (0, 0x40100000), 247: (0, 0xC0100000)}
INLINE_VALUE = {k: lo | hi << 32 for k, (lo, hi) in INLINE_F64.items()}

PROLOGUE = [0xBE940304, 0xBE950380, 0xF408080A, 0xFA000020, 0x8F078C05, 0x34100087, 0x4A101007, 0xBF8CC07F]
# Wave64: the same prologue with the lane shift 7 -> 6, so each lane owns 16 words.
WAVE64_PROLOGUE = [0xBE940304, 0xBE950380, 0xF408080A, 0xFA000020, 0x8F078C05, 0x34100086, 0x4A101007, 0xBF8CC07F]
SENTINEL = 0x69696969
GUARD_WORDS = 8
OUTPUT_WORDS = 2064
MASK32 = 0xFFFFFFFF
OLD_VCC = 0xAAAAAAAA


def to_float(bits):
    return struct.unpack('<d', struct.pack('<Q', bits & 0xFFFFFFFFFFFFFFFF))[0]


def split(bits):
    return bits & 0xFFFFFFFF, (bits >> 32) & 0xFFFFFFFF


def is_nan(lo, hi, mutation=None):
    mag = hi & 0x7FFFFFFF
    if mutation == 'nan_includes_inf':
        return mag >= 0x7FF00000
    return mag > 0x7FF00000 or (mag == 0x7FF00000 and lo != 0)


def key64(lo, hi, mutation=None):
    # Both signed zeros share the key (0, 0x80000000); negative values invert both words,
    # non-negative values set the sign bit. Unsigned comparison of the keys orders the values.
    if mutation != 'no_zero_canonical' and (lo | (hi & 0x7FFFFFFF)) == 0:
        return 0, 0x80000000
    if mutation == 'sign_inverted':
        if hi & 0x80000000:
            return lo, hi | 0x80000000
        return (~lo) & 0xFFFFFFFF, (~hi) & 0xFFFFFFFF
    if hi & 0x80000000:
        return (~lo) & 0xFFFFFFFF, (~hi) & 0xFFFFFFFF
    if mutation == 'key_no_sign_bit':
        return lo, hi
    return lo, hi | 0x80000000


def lt64(a_lo, a_hi, b_lo, b_hi, mutation=None):
    ka_lo, ka_hi = key64(a_lo, a_hi, mutation)
    kb_lo, kb_hi = key64(b_lo, b_hi, mutation)
    if mutation == 'low_first':
        if ka_lo != kb_lo:
            return ka_lo < kb_lo
        return ka_hi < kb_hi
    if ka_hi != kb_hi:
        return ka_hi < kb_hi
    return ka_lo < kb_lo


def eq64(a_lo, a_hi, b_lo, b_hi, mutation=None):
    ka = key64(a_lo, a_hi, mutation)
    kb = key64(b_lo, b_hi, mutation)
    if mutation == 'eq_hi_only':
        return ka[1] == kb[1]
    return ka == kb


def predicate(op, a, b, mutation=None):
    a_lo, a_hi = split(a)
    b_lo, b_hi = split(b)
    ordered = not is_nan(a_lo, a_hi, mutation) and not is_nan(b_lo, b_hi, mutation)
    lt = lt64(a_lo, a_hi, b_lo, b_hi, mutation)
    eq = eq64(a_lo, a_hi, b_lo, b_hi, mutation)
    if op == 'f':
        return False
    if op == 'tru':
        return True
    if op == 'lt':
        return ordered and lt
    if op == 'eq':
        return ordered and eq
    if op == 'le':
        return ordered and not lt64(b_lo, b_hi, a_lo, a_hi, mutation)
    if op == 'gt':
        return ordered and lt64(b_lo, b_hi, a_lo, a_hi, mutation)
    if op == 'lg':
        return ordered and not eq
    if op == 'ge':
        return ordered and not lt
    if op == 'o':
        return ordered
    if op == 'u':
        return not ordered
    if op == 'nge':
        return not (ordered and not lt)
    if op == 'nlg':
        return not (ordered and not eq)
    if op == 'ngt':
        return not (ordered and lt64(b_lo, b_hi, a_lo, a_hi, mutation))
    if op == 'nle':
        return not (ordered and not lt64(b_lo, b_hi, a_lo, a_hi, mutation))
    if op == 'neq':
        return not (ordered and eq)
    if op == 'nlt':
        return not (ordered and lt)
    raise ValueError('unknown predicate ' + op)


def class64(lo, hi, mutation=None):
    mag = hi & 0x7FFFFFFF
    neg = (hi & 0x80000000) != 0
    if mag > 0x7FF00000 or (mag == 0x7FF00000 and lo != 0):
        quiet = (hi & 0x00080000) != 0
        if mutation == 'quiet_inverted':
            quiet = not quiet
        return 0x2 if quiet else 0x1
    inf = 0x7FF00001 if mutation == 'inf_bound' else 0x7FF00000
    if mag == inf:
        return 0x4 if neg else 0x200
    if mag == 0 and lo == 0:
        if mutation == 'zero_swapped':
            return 0x40 if neg else 0x20
        return 0x20 if neg else 0x40
    sub = 0x00080000 if mutation == 'subnormal_bound' else 0x00100000
    if mag < sub:
        return 0x10 if neg else 0x80
    return 0x8 if neg else 0x100


def apply_mod(bits, kind):
    lo, hi = split(bits)
    if kind == 'abs':
        hi &= 0x7FFFFFFF
    elif kind == 'neg':
        hi ^= 0x80000000
    return lo | (hi << 32)


def apply_mods(a, b, neg=0, abs_mask=0):
    if neg & 1:
        a = apply_mod(a, 'neg')
    if neg & 2:
        b = apply_mod(b, 'neg')
    if abs_mask & 1:
        a = apply_mod(a, 'abs')
    if abs_mask & 2:
        b = apply_mod(b, 'abs')
    return a, b


REL = {'lt': lambda a, b: a < b, 'eq': lambda a, b: a == b, 'le': lambda a, b: a <= b,
       'gt': lambda a, b: a > b, 'lg': lambda a, b: a != b, 'ge': lambda a, b: a >= b}
NEGATED = {'nge': 'ge', 'nlg': 'lg', 'ngt': 'gt', 'nle': 'le', 'neq': 'eq', 'nlt': 'lt'}


def float_predicate(op, fa, fb):
    if op == 'f':
        return False
    if op == 'tru':
        return True
    ordered = not (math.isnan(fa) or math.isnan(fb))
    if op == 'o':
        return ordered
    if op == 'u':
        return not ordered
    if op in REL:
        return ordered and REL[op](fa, fb)
    return not (ordered and REL[NEGATED[op]](fa, fb))


def float_class(bits):
    x = to_float(bits)
    hi = bits >> 32
    if math.isnan(x):
        return 0x2 if hi & 0x00080000 else 0x1
    if math.isinf(x):
        return 0x4 if x < 0 else 0x200
    if x == 0.0:
        return 0x20 if math.copysign(1.0, x) < 0 else 0x40
    if abs(x) < 2.2250738585072014e-308:
        return 0x10 if x < 0 else 0x80
    return 0x8 if x < 0 else 0x100


def model_table(mutation=None):
    rows = []
    for a in VALUES:
        for b in VALUES:
            for op in PREDICATES:
                rows.append(predicate(op, a, b, mutation))
    for v in VALUES:
        rows.append(class64(*split(v), mutation))
    return tuple(rows)


def vopc_e32(opcode, src0, vgpr):
    return 0x7C000000 | (opcode << 17) | (vgpr << 9) | src0


def vopc_e64(opcode, sdst, src0, src1, abs_mask=0, neg=0, clamp=0, omod=0, opsel=0):
    return [0xD4000000 | (opcode << 16) | ((abs_mask & 7) << 8) | ((opsel & 15) << 11) |
            ((clamp & 1) << 15) | (sdst & 255),
            (src0 & 511) | ((src1 & 511) << 9) | ((omod & 3) << 27) | ((neg & 7) << 29)]


def decode_e32(word):
    assert (word >> 31) == 0 and ((word >> 25) & 0x3F) == 0x3E, hex(word)
    return (word >> 17) & 0xFF, word & 0x1FF, (word >> 9) & 0xFF


def decode_e64(w0, w1):
    assert (w0 >> 26) == 0x35, hex(w0)
    return ((w0 >> 16) & 0x3FF, w0 & 0xFF, (w0 >> 8) & 7, (w0 >> 11) & 15,
            bool(w0 & 0x8000), w1 & 0x1FF, (w1 >> 9) & 0x1FF,
            (w1 >> 27) & 3, w1 >> 29)


def run_model():
    canonical = model_table()
    for a in VALUES:
        for b in VALUES:
            fa, fb = to_float(a), to_float(b)
            for op in PREDICATES:
                got = predicate(op, a, b)
                want = float_predicate(op, fa, fb)
                assert got == want, (hex(a), hex(b), op, got, want)
    for v in VALUES:
        got = class64(*split(v))
        want = float_class(v)
        assert got == want, (hex(v), hex(got), hex(want))
    for v in (NEG_ONE, ONE, NEG_ZERO, POS_ZERO, NEG_HALF, TWO):
        for op in ('eq', 'lt', 'ge'):
            assert predicate(op, apply_mod(v, 'abs'), ONE) == float_predicate(op, abs(to_float(v)), 1.0)
            assert predicate(op, apply_mod(v, 'neg'), ONE) == float_predicate(op, -to_float(v), 1.0)
        assert class64(*split(apply_mod(v, 'neg'))) == float_class(apply_mod(v, 'neg'))
    for op in PREDICATES:
        assert decode_e32(vopc_e32(CMP_OP[op], 258, 6)) == (CMP_OP[op], 258, 6)
        assert decode_e64(*vopc_e64(CMPX_OP[op], 126, 258, 260, abs_mask=2, neg=1)) == \
            (CMPX_OP[op], 126, 2, 0, 0, 258, 260, 0, 1)
    assert decode_e32(vopc_e32(CLASS_CMP, 258, 9)) == (CLASS_CMP, 258, 9)
    assert decode_e64(*vopc_e64(CLASS_CMPX, 126, 258, 265)) == (CLASS_CMPX, 126, 0, 0, 0, 258, 265, 0, 0)
    for mutation in ('no_zero_canonical', 'sign_inverted', 'nan_includes_inf',
                     'low_first', 'quiet_inverted', 'zero_swapped', 'key_no_sign_bit',
                     'eq_hi_only', 'inf_bound', 'subnormal_bound'):
        assert model_table(mutation) != canonical, mutation
    print(f'native_cmp_f64 model: {len(canonical)} predicate/class rows match float semantics; '
          'the word builders round-trip; ten reference mutations differ')


def sweep(count=60, seed=3518):
    rng = random.Random(seed)
    values = [NEG_ZERO, POS_ZERO, QNAN, INF, NINF, 1, (1 << 63) | 1]
    out = []
    for _ in range(count):
        a = rng.choice(values) if rng.random() < 0.2 else rng.getrandbits(64)
        if rng.random() < 0.4:
            b = a ^ rng.getrandbits(32)            # the same high word: only the low words differ
        elif rng.random() < 0.2:
            b = a ^ (1 << 63)                      # the same magnitude with the other sign
        else:
            b = rng.choice(values) if rng.random() < 0.2 else rng.getrandbits(64)
        out.append((a, b))
    return out

CASES = [
    (POS_ZERO, NEG_ZERO),
    (NEG_ZERO, POS_ZERO),
    (QNAN, ONE),
    (ONE, QNAN),
    (SNAN, QNAN),
    (QNAN, SNAN),
    (INF, ONE),
    (ONE, INF),
    (INF, NINF),
    (MIN_SUB, MAX_SUB),
    (NEG_MIN_SUB, MIN_SUB),
    (SMALLEST_NORMAL, MAX_SUB),
    (HI_EQ_A, HI_EQ_B),        # the high words are equal; only the low words order them
    (HI_EQ_NEG_A, HI_EQ_NEG_B),
    (DBL_MAX, NEG_DBL_MAX),
    (HALF, NEG_HALF),
]
EXTRA = [(NEG_ZERO, NEG_ZERO), (QNAN, QNAN), (INF, INF),
         (NEG_QNAN, ONE), (TWO, FOUR), (FOUR, TWO)]
SGPR_CASES = [(INF, NINF), (MIN_SUB, MAX_SUB), (POS_ZERO, NEG_ZERO), (HI_EQ_A, HI_EQ_B)]
INLINE_CASES = [(128, NEG_ZERO), (240, ONE), (241, ONE), (242, NEG_ONE), (243, HALF),
                (244, TWO), (245, TWO), (246, FOUR), (247, NEG_HALF)]
MOD_CASES = [(NEG_ONE, ONE), (ONE, NEG_ONE)]


def setup_operands(code, a, b):
    for vgpr, value in ((2, a), (4, b), (6, b)):
        code += F.mov(vgpr, value & 0xFFFFFFFF)
        code += F.mov(vgpr + 1, (value >> 32) & 0xFFFFFFFF)


def _ir_store_vcc(code, offset):
    code.append(vmove(10, 106))
    code += F.store(offset, 10)
    return offset + 4


def _ir_store_exec(code, offset):
    code.append(vmove(10, 126))
    code += F.store(offset, 10)
    return offset + 4


def _ir_part1(code, offset, cases):
    # Part 1: every case through all 16 e32 predicates.
    for a, b in cases:
        setup_operands(code, a, b)
        for op in PREDICATES:
            code.append(vopc_e32(CMP_OP[op], 258, 6))
            offset = _ir_store_vcc(code, offset)
    return offset


def _ir_part2(code, offset, cases):
    # Part 2: cases through e64, class and cmpx forms.
    for a, b in cases:
        setup_operands(code, a, b)
        for op in PREDICATES:
            code += vopc_e64(CMP_OP[op], 106, 258, 260)
            offset = _ir_store_vcc(code, offset)
        code += F.mov(9, 0x3FF)
        code.append(vopc_e32(CLASS_CMP, 258, 9))
        offset = _ir_store_vcc(code, offset)
        code += vopc_e64(CLASS_CMP, 106, 258, 265)
        offset = _ir_store_vcc(code, offset)
        code.append(vopc_e32(CMPX_OP['lt'], 258, 6))
        offset = _ir_store_exec(code, offset)
        code += [sop1(3, 126, 193)]
        code += vopc_e64(CMPX_OP['eq'], 126, 258, 260)
        offset = _ir_store_exec(code, offset)
        code += [sop1(3, 126, 193)]
        code += vopc_e64(CLASS_CMPX, 126, 258, 265)
        offset = _ir_store_exec(code, offset)
        code += [sop1(3, 126, 193)]
    return offset


def _ir_part3(code, offset):
    # Part 3: SGPR pairs, inline constants and modifiers (e64 only).
    for a, b in SGPR_CASES:
        code += [sop1(3, 24, 255), a & 0xFFFFFFFF, sop1(3, 25, 255), (a >> 32) & 0xFFFFFFFF,
                 sop1(3, 26, 255), b & 0xFFFFFFFF, sop1(3, 27, 255), (b >> 32) & 0xFFFFFFFF]
        for op in ('lt', 'eq', 'tru'):
            code += vopc_e64(CMP_OP[op], 106, 24, 26)
            offset = _ir_store_vcc(code, offset)
    for src0, b in INLINE_CASES:
        setup_operands(code, 0, b)
        for op in ('lt', 'eq'):
            code += vopc_e64(CMP_OP[op], 106, src0, 260)
            offset = _ir_store_vcc(code, offset)
    for a, b in MOD_CASES:
        setup_operands(code, a, b)
        code += vopc_e64(CMP_OP['eq'], 106, 258, 260, neg=1)
        offset = _ir_store_vcc(code, offset)
        code += vopc_e64(CMP_OP['eq'], 106, 258, 260, abs_mask=2)
        offset = _ir_store_vcc(code, offset)
        code += vopc_e64(CMP_OP['lt'], 106, 258, 260, neg=1, abs_mask=2)
        offset = _ir_store_vcc(code, offset)
        code += F.mov(9, 0x3FF)
        code += vopc_e64(CLASS_CMP, 106, 258, 265, neg=1)
        offset = _ir_store_vcc(code, offset)
    return offset


def wave64_container(code_bytes):
    """A wave64 compute container matching F.compute_container's s4/0x8a layout.

    The descriptor table is s4 and the group id is s5 (matching the .c67 preamble),
    with 64 threads and the wave32 flag clear. container_compute binds the table at s0
    instead, so the preamble's descriptor load at +0x8 fails with 'direct descriptor
    address outside bound table'.
    """
    body = bytearray(256)
    struct.pack_into('<Q', body, 0, 6)
    for offset in (8, 16, 24, 32, 40, 48, 72):
        struct.pack_into('<Q', body, offset, 0xDEADBEEFDEADBEEF)
    record = 112
    struct.pack_into('<Q', body, 96, record)
    struct.pack_into('<Q', body, record + 40, len(body))
    struct.pack_into('<I', body, record + 56, 1)
    body.extend(container_words(3, 0, 1, 0, 4))
    struct.pack_into('<QQ', body, record, len(body), len(code_bytes))
    struct.pack_into('<I', body, record + 20, 0)
    struct.pack_into('<II', body, record + 76, 512, 4)
    struct.pack_into('<IIII', body, record + 120, 0x8a, 64, 1, 1)
    body.extend(code_bytes)
    return container_pack(body)


def _dxbc_body(data):
    """The FSSM body inside a single-chunk DXBC container built by container_pack."""
    assert data[:4] == b'DXBC'
    nchunks = struct.unpack_from('<I', data, 28)[0]
    offsets = struct.unpack_from(f'<{nchunks}I', data, 32)
    chunk = offsets[0]
    assert data[chunk:chunk + 4] == b'DXIL'
    size = struct.unpack_from('<I', data, chunk + 4)[0]
    payload = data[chunk + 8:chunk + 8 + size]
    assert payload[24:28] == b'XDAT'
    blob_len = struct.unpack_from('<I', payload, 44)[0]
    blob = payload[48:48 + blob_len]
    assert blob[:4] == b'XBCH'
    clen, rlen = struct.unpack_from('<QQ', blob, 8)
    raw = zlib.decompress(blob[24:24 + clen])
    assert raw[:4] == b'FSSM' and len(raw) == rlen
    return raw[16:]


def ir_program(cases, sweep_cases, exec_init=None):
    # The full program (Parts 1+2+3). The wave32 run is 1,812 stores, over the 1,024-store
    # F.store limit, so ir() dumps it in chunks; the wave64 program (no sweep) is 852
    # stores and fits in one dump.
    if exec_init is None:
        exec_init = sop1(3, 126, 193)
    code = list(F.preamble())
    code += [exec_init]  # the preamble leaves EXEC at lane 0; set up every lane
    offset = _ir_part1(code, 0, cases + sweep_cases)
    offset = _ir_part2(code, offset, cases)
    offset = _ir_part3(code, offset)
    code.append(0xBF810000)
    return code, offset // 4


def ir_chunks(cases, sweep_cases):
    # F.store masks offsets to 12 bits, so a dump with more than 1,024 stores wraps
    # offsets >= 4096 back onto 0 and F.interpret returns duplicate addresses. Split the
    # wave32 program into dumps of <= 1,024 stores: the e32 sweep in two chunks of <= 64
    # cases, and Parts 2+3 in their own dump.
    all_cases = cases + sweep_cases
    for name, chunk in (('e32a', all_cases[:64]), ('e32b', all_cases[64:])):
        code = list(F.preamble())
        code += [sop1(3, 126, 193)]
        offset = _ir_part1(code, 0, chunk)
        code.append(0xBF810000)
        assert offset // 4 <= 1024, offset
        yield name, code, offset // 4
    code = list(F.preamble())
    code += [sop1(3, 126, 193)]
    offset = _ir_part2(code, 0, cases)
    offset = _ir_part3(code, offset)
    code.append(0xBF810000)
    assert offset // 4 <= 1024, offset
    yield 'e64', code, offset // 4


def ir(dumper):
    cases = CASES + EXTRA
    # The value path is present in every chunk; the class path (and its uge pin) only in
    # the e64 chunk.
    value_needles = ('waveActiveBallot', 'icmp ult i32', 'icmp eq i32', 'select i1', '2146435072')
    class_needles = ('1048576', '524288')
    total = 0
    nchunks = 0
    for name, code, nstores in ir_chunks(cases, sweep()):
        assert nstores <= 1024, nstores
        with tempfile.TemporaryDirectory() as temp:
            run = F.dump(dumper, Path(temp), code, f'cmp-f64-{name}')
            assert run.returncode == 0, run.stderr
            text = run.stdout
            # The module metadata carries the DXIL shader-flags bitmask as `i64 524304` (the
            # DoublePrecision and Int64 bits are both clear), so scope the i64/fcmp checks to the
            # @main() body; 'double' is still checked over the whole module.
            body = text.split('define void @main()')[1].split('\n}')[0]
            assert 'double' not in text and 'i64 ' not in body and 'fcmp' not in body, text[:400]
            for needle in value_needles:
                assert needle in text, needle
            if name == 'e64':
                for needle in class_needles:
                    assert needle in text, needle
                # The class test must compare the magnitude with >= 0x7FF00000, not ==: a quiet
                # NaN whose high-word payload bits make the magnitude larger still has an
                # all-ones exponent. Mutating that `uge` back to `eq` drops this line, so check
                # the exact comparison (the `ugt` in is_nan and the `eq` in is_inf use the
                # same constant).
                assert re.search(r'icmp uge i32 \S+, 2146435072', text), 'NaN/Inf uge'
            stores = sorted(F.interpret(text))
        assert [addr for addr, _ in stores] == [4 * k for k in range(nstores)], stores[:4]
        total += nstores
        nchunks += 1
    # The same program as a wave64 container must lower too, and must use the exchange.
    # Without the sweep it is 852 stores, so it fits in one dump. EXEC is set with the
    # 64-bit form: sop1(3, 126, 193) is s_mov_b32 and only sets EXEC_LO, leaving lanes
    # 32..63 inactive.
    code64, nstores64 = ir_program(cases, [], exec_init=sop1(4, 126, 193))
    assert nstores64 <= 1024, nstores64
    container = wave64_container(container_words(*code64))
    body = _dxbc_body(container)
    # Pin the container layout: the descriptor table is s4 (not s0), the wave32 flag is
    # clear, and the group is 64 threads with 5 user SGPRs (group.x at s5). Reverting any
    # of these reintroduces the +0x8 'direct descriptor address outside bound table' error.
    assert body[256:276] == container_words(3, 0, 1, 0, 4), 'table at s4'
    assert struct.unpack_from('<I', body, 132)[0] == 0, 'wave64 flag'
    assert struct.unpack_from('<IIII', body, 232) == (0x8a, 64, 1, 1), 'wave64 group'
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'cmp-f64-wave64.cdx'
        path.write_bytes(container)
        run64 = subprocess.run([dumper, str(path)], capture_output=True, text=True)
        assert run64.returncode == 0, run64.stderr
        body64 = run64.stdout.split('define void @main()')[1].split('\n}')[0]
        assert 'double' not in run64.stdout and 'i64 ' not in body64 and 'fcmp' not in body64
        assert '@waveExchange' in run64.stdout, 'wave64 exchange'
    print(f'native_cmp_f64 IR: {total} ballot stores at contiguous addresses in wave32 across '
          f'{nchunks} dumps; the wave64 container lowers with the exchange and no double, i64 or fcmp')
    return 0


def positive_program():
    code = list(F.preamble())
    code += [sop1(3, 126, 193)]
    offset = 0

    def store_vcc():
        nonlocal code, offset
        code.append(vmove(10, 106))
        code += F.store(offset, 10)
        offset += 4

    def store_exec():
        nonlocal code, offset
        code.append(vmove(10, 126))
        code += F.store(offset, 10)
        offset += 4
        code += [sop1(3, 126, 193)]

    for a, b in ((POS_ZERO, NEG_ZERO), (QNAN, ONE)):
        setup_operands(code, a, b)
        for op in PREDICATES:
            code.append(vopc_e32(CMP_OP[op], 258, 6))
            store_vcc()
            code += vopc_e64(CMP_OP[op], 106, 258, 260)
            store_vcc()
            code.append(vopc_e32(CMPX_OP[op], 258, 6))
            store_exec()
            code += vopc_e64(CMPX_OP[op], 126, 258, 260)
            store_exec()
        code += F.mov(9, 0x3FF)
        code.append(vopc_e32(CLASS_CMP, 258, 9))
        store_vcc()
        code += vopc_e64(CLASS_CMP, 106, 258, 265)
        store_vcc()
        code.append(vopc_e32(CLASS_CMPX, 258, 9))
        store_exec()
        code += vopc_e64(CLASS_CMPX, 126, 258, 265)
        store_exec()
    code.append(0xBF810000)
    return code


REFUSED = [
    ('clamp', vopc_e64(CMP_OP['lt'], 106, 258, 260, clamp=1),
     'unsupported v_cmp_lt_f64 stage or operand modifiers'),
    ('omod', vopc_e64(CMP_OP['lt'], 106, 258, 260, omod=1),
     'unsupported v_cmp_lt_f64 stage or operand modifiers'),
    ('op_sel', vopc_e64(CMP_OP['lt'], 106, 258, 260, opsel=1),
     'unsupported v_cmp_lt_f64 stage or operand modifiers'),
    ('class neg on src1', vopc_e64(CLASS_CMP, 106, 258, 265, neg=2),
     'unsupported v_cmp_class_f64 stage or operand modifiers'),
    ('class abs on src1', vopc_e64(CLASS_CMP, 106, 258, 265, abs_mask=2),
     'unsupported v_cmp_class_f64 stage or operand modifiers'),
    ('abs on src2', vopc_e64(CMP_OP['lt'], 106, 258, 260, abs_mask=4),
     'unsupported v_cmp_lt_f64 stage or operand modifiers'),
    ('VCC pair source', vopc_e64(CMP_OP['lt'], 106, 106, 260),
     'v_cmp_lt_f64 requires 64-bit binary64 sources'),
    ('inline constant 239', vopc_e64(CMP_OP['lt'], 106, 239, 260),
     'v_cmp_lt_f64 requires 64-bit binary64 sources'),
    ('literal source', vopc_e64(CMP_OP['lt'], 106, 255, 260) + [0x3FF00000],
     'v_cmp_lt_f64 requires 64-bit binary64 sources'),
    ('inline integer 129', vopc_e64(CMP_OP['lt'], 106, 129, 260),
     'v_cmp_lt_f64 requires 64-bit binary64 sources'),
    ('inline 1/(2pi)', vopc_e64(CMP_OP['lt'], 106, 248, 260),
     'v_cmp_lt_f64 requires 64-bit binary64 sources'),
    ('odd SGPR pair', vopc_e64(CMP_OP['lt'], 106, 21, 260),
     'v_cmp_lt_f64 requires 64-bit binary64 sources'),
    ('v255 source', [vopc_e32(CMP_OP['lt'], 511, 6)],
     'v_cmp_lt_f64 requires 64-bit binary64 sources'),
    # An unconditional s_denorm_mode refuses at the mode write itself, with the binary16
    # message, before the v_cmp is reached; the conditional forms reach the v_cmp with an
    # unknown MODE and refuse with the binary64 message (as in native_ldexp_f64_check.py
    # and native_minmax_f64_check.py).
    ('flushing MODE', [0xBFA50000] + vopc_e64(CMP_OP['lt'], 106, 258, 260),
     'rounding or denormal mode'),
    ('conditional MODE', [0xBF840001, 0xBFA5000F] + vopc_e64(CMP_OP['lt'], 106, 258, 260),
     'unsupported binary64 rounding or denormal mode'),
    ('conditional MODE cmpx', [0xBF840001, 0xBFA5000F] + vopc_e64(CMPX_OP['lt'], 126, 258, 260),
     'unsupported binary64 rounding or denormal mode'),
    ('SDWA subword', [0x7C420CF9, 0],
     'unsupported v_cmp_lt_f64 stage or operand modifiers'),
]


def compile_program(cli, sdk, work, root, code, suffix):
    marker = request(work, root, code)
    output = marker.with_suffix(suffix)
    return subprocess.run([cli, sdk, work / 'cache', 'gfx1013-direct-cs@0', marker, output],
                          capture_output=True, text=True), output


def controls(cli, sdk, work, root):
    result, output = compile_program(cli, sdk, work, root, positive_program(), '.cso')
    assert result.returncode == 0 and output.is_file(), (result.stdout, result.stderr)
    dump = subprocess.run([Path(sdk) / 'dxc.exe', '-dumpbin', output], capture_output=True, text=True, check=True).stdout
    body = dump.split('define void @main()')[1].split('\n}')[0]
    assert 'double' not in dump and 'i64 ' not in body and 'fcmp' not in body, dump
    for needle in ('waveActiveBallot', 'icmp ult i32', 'icmp eq i32', '2146435072', '1048576', '524288'):
        assert needle in dump, needle
    # Same NaN/Inf pin as in ir(): the compiled module must keep the `uge` against
    # 0x7FF00000 (mutating it back to `eq` drops this line).
    assert re.search(r'icmp uge i32 \S+, 2146435072', dump), 'NaN/Inf uge in dumpbin'
    for n, (label, words, why) in enumerate(REFUSED):
        result, out = compile_program(cli, sdk, work, root, list(PROLOGUE) + words + [0xBF810000],
                                      f'.refused{n}.cso')
        assert result.returncode != 0 and why in result.stdout + result.stderr, (label, result.stdout, result.stderr)
        assert not out.exists(), out
    canonical = model_table()
    for mutation in ('no_zero_canonical', 'sign_inverted', 'nan_includes_inf',
                     'low_first', 'quiet_inverted', 'zero_swapped', 'key_no_sign_bit',
                     'eq_hi_only', 'inf_bound', 'subnormal_bound'):
        assert model_table(mutation) != canonical, mutation
    print('compiled all 34 binary64 compare/class forms with 32-bit integer operations only; '
          '17 forms are refused; the ten reference mutations differ')
    return 0


HW_CASES = [
    (POS_ZERO, NEG_ZERO),
    (QNAN, ONE),
    (ONE, QNAN),
    (INF, NINF),
    (MIN_SUB, MAX_SUB),
    (NEG_ONE, ONE),
    (HI_EQ_A, HI_EQ_B),
    (TWO, FOUR),
]
PRED_GROUPS = [PREDICATES[i:i + 4] for i in range(0, 16, 4)]
E64_CASES = [
    ('vgpr', POS_ZERO, NEG_ZERO, 0, 0),
    ('vgpr', QNAN, ONE, 0, 0),
    ('sgpr', INF, NINF, 0, 0),
    ('sgpr', MIN_SUB, MAX_SUB, 0, 0),
    ('inline', 240, ONE, 0, 0),
    ('inline', 128, NEG_ZERO, 0, 0),
    ('mod', NEG_ONE, ONE, 1, 2),
    ('mod', ONE, NEG_ONE, 2, 1),
]
# The class dispatch stores one word per combo in a 32-word row, so this list is capped at
# 16 values. SMALLEST_NORMAL and NEG_DBL_MAX are dropped: they are normals whose class bits
# are already covered by ONE and NEG_ONE (the subnormal/normal boundary stays pinned from
# the subnormal side by MAX_SUB/NEG_MAX_SUB and exhaustively by the model cross-check).
CLASS_VALUES = [SNAN, QNAN, NEG_SNAN, NEG_QNAN, SNAN_HI_PAYLOAD, QNAN_ZERO_LO, INF, NINF,
                ONE, NEG_ONE, MIN_SUB, NEG_MIN_SUB, MAX_SUB, NEG_MAX_SUB, POS_ZERO, NEG_ZERO]
CMPX_CASES = [
    ('lt', POS_ZERO, NEG_ZERO), ('lt', QNAN, ONE), ('lt', INF, NINF), ('lt', HI_EQ_A, HI_EQ_B),
    ('eq', POS_ZERO, NEG_ZERO), ('eq', QNAN, ONE), ('eq', INF, NINF), ('eq', HI_EQ_A, HI_EQ_B),
]
CMPX_U_TRU = [
    ('u', POS_ZERO, NEG_ZERO), ('u', QNAN, ONE), ('u', INF, NINF), ('u', HI_EQ_A, HI_EQ_B),
    ('tru', POS_ZERO, NEG_ZERO), ('tru', QNAN, ONE), ('tru', INF, NINF), ('tru', HI_EQ_A, HI_EQ_B),
]
CMPX_CLASS = [
    (SNAN, 0x001), (QNAN, 0x002), (INF, 0x200), (NINF, 0x004),
    (POS_ZERO, 0x040), (NEG_ZERO, 0x020), (MIN_SUB, 0x080), (NEG_MIN_SUB, 0x010),
]


def hw_e32(group):
    code = [sop1(3, 126, 193)] + list(PROLOGUE)
    for index, (a, b) in enumerate(HW_CASES):
        setup_operands(code, a, b)
        for slot, op in enumerate(group):
            code.append(vopc_e32(CMP_OP[op], 258, 6))
            code.append(vmove(10, 106))
            code += F.store(16 * index + 4 * slot, 10)
    code.append(0xBF810000)
    expected = [SENTINEL] * OUTPUT_WORDS
    for lane in range(64):
        base = GUARD_WORDS + lane * 32
        for index, (a, b) in enumerate(HW_CASES):
            for slot, op in enumerate(group):
                expected[base + 4 * index + slot] = MASK32 if predicate(op, a, b) else 0
    return code, expected


def e64_case_words(code, form, a, b):
    if form == 'sgpr':
        code += [sop1(3, 24, 255), a & 0xFFFFFFFF, sop1(3, 25, 255), (a >> 32) & 0xFFFFFFFF,
                 sop1(3, 26, 255), b & 0xFFFFFFFF, sop1(3, 27, 255), (b >> 32) & 0xFFFFFFFF]
        return 24, 26
    if form == 'inline':
        setup_operands(code, 0, b)
        return a, 260
    setup_operands(code, a, b)
    return 258, 260


def e64_case_value(form, a, b, neg, abs_mask):
    if form == 'inline':
        a = INLINE_VALUE[a]
    return apply_mods(a, b, neg, abs_mask)


def hw_e64(group, cases=E64_CASES):
    code = [sop1(3, 126, 193)] + list(PROLOGUE)
    for index, (form, a, b, neg, abs_mask) in enumerate(cases):
        src0, src1 = e64_case_words(code, form, a, b)
        for slot, op in enumerate(group):
            code += vopc_e64(CMP_OP[op], 106, src0, src1, neg=neg, abs_mask=abs_mask)
            code.append(vmove(10, 106))
            code += F.store(16 * index + 4 * slot, 10)
    code.append(0xBF810000)
    expected = [SENTINEL] * OUTPUT_WORDS
    for lane in range(64):
        base = GUARD_WORDS + lane * 32
        for index, (form, a, b, neg, abs_mask) in enumerate(cases):
            x, y = e64_case_value(form, a, b, neg, abs_mask)
            for slot, op in enumerate(group):
                expected[base + 4 * index + slot] = MASK32 if predicate(op, x, y) else 0
    return code, expected


# Every inline binary64 constant 240..247, value-checked on hardware (the ir program
# covers admission; this dispatch pins each table entry's value).
E64_INLINE_CASES = [
    ('inline', 240, ONE, 0, 0),
    ('inline', 241, ONE, 0, 0),
    ('inline', 242, NEG_ONE, 0, 0),
    ('inline', 243, HALF, 0, 0),
    ('inline', 244, TWO, 0, 0),
    ('inline', 245, TWO, 0, 0),
    ('inline', 246, FOUR, 0, 0),
    ('inline', 247, NEG_HALF, 0, 0),
]


def hw_class():
    combos = []
    for v in CLASS_VALUES:
        combos.append((v, 0x3FF))
        combos.append((v, class64(*split(v))))
    code = [sop1(3, 126, 193)] + list(PROLOGUE)
    for slot, (v, mask) in enumerate(combos):
        code += F.mov(2, v & 0xFFFFFFFF) + F.mov(3, (v >> 32) & 0xFFFFFFFF)
        code += F.mov(9, mask)
        code.append(vopc_e32(CLASS_CMP, 258, 9))
        code.append(vmove(10, 106))
        code += F.store(4 * slot, 10)
    code.append(0xBF810000)
    expected = [SENTINEL] * OUTPUT_WORDS
    for lane in range(64):
        base = GUARD_WORDS + lane * 32
        for slot, (v, mask) in enumerate(combos):
            expected[base + slot] = MASK32 if class64(*split(v)) & mask else 0
    return code, expected


def cmpx_bit(item, is_class):
    if is_class:
        v, mask = item
        return (class64(*split(v)) & mask) != 0
    op, a, b = item
    return predicate(op, a, b)


def hw_cmpx(items, is_class=False):
    bits = [cmpx_bit(item, is_class) for item in items]
    code = [sop1(3, 126, 193)] + list(PROLOGUE)
    for index, item in enumerate(items):
        code += [sop1(3, 106, 255), OLD_VCC]
        if is_class:
            v, mask = item
            code += F.mov(2, v & 0xFFFFFFFF) + F.mov(3, (v >> 32) & 0xFFFFFFFF)
            code += F.mov(9, mask)
            code.append(vopc_e32(CLASS_CMPX, 258, 9))
        else:
            op, a, b = item
            setup_operands(code, a, b)
            code.append(vopc_e32(CMPX_OP[op], 258, 6))
        code += [sop1(3, 14, 126)]            # copy EXEC to s14
        code += [sop1(3, 126, 193)]           # restore EXEC to all ones
        code.append(vmove(2, 14))             # the EXEC mask
        code.append(vmove(9, 170))            # 42
        code += [vop2(1, 4, 145, 9)]            # v4 = VCC ? 42 : 17 (VCC is still OLD_VCC)
        code += [sop1(3, 106, 14)]            # VCC = the EXEC mask
        code += [vop2(1, 3, 145, 9)]            # v3 = VCC ? 42 : 17 (now the EXEC mask)
        code += [vop2(0x16, 5, 135, 8)]         # v5 = v8 >> 7 = the flat lane index
        for slot, vgpr in enumerate((2, 3, 4, 5)):
            code += F.store(16 * index + 4 * slot, vgpr)
    code.append(0xBF810000)
    expected = [SENTINEL] * OUTPUT_WORDS
    for group in range(2):
        for lane in range(32):
            base = GUARD_WORDS + (group * 32 + lane) * 32
            old_bit = (OLD_VCC >> lane) & 1
            for index, bit in enumerate(bits):
                expected[base + 4 * index + 0] = MASK32 if bit else 0
                expected[base + 4 * index + 1] = 42 if bit else 17
                expected[base + 4 * index + 2] = 42 if old_bit else 17
                expected[base + 4 * index + 3] = group * 32 + lane
    return code, expected


def hw_lane():
    code = [sop1(3, 126, 193)] + list(PROLOGUE)
    # s10 = group.x + 7 (the pivot), s11 = group.x + 1 (the high word); v6 = lane, v7 = s11.
    code += [scalar(0, 10, 5, 135), scalar(0, 11, 5, 129), vmove(6, 256), vmove(7, 11)]
    code.append(vopc_e32(CMP_OP['lt'], 10, 6))
    code.append(vmove(2, 106))
    code.append(vmove(9, 170))
    code += [vop2(1, 4, 145, 9)]
    code += [vop2(1, 3, 145, 9)]
    code += [vop2(0x16, 5, 135, 8)]
    for slot, vgpr in enumerate((2, 4, 3, 5)):
        code += F.store(4 * slot, vgpr)
    code.append(0xBF810000)
    expected = [SENTINEL] * OUTPUT_WORDS
    for group in range(2):
        mask = 0
        for lane in range(32):
            a = ((group + 1) << 32) | (group + 7)
            b = ((group + 1) << 32) | lane
            if predicate('lt', a, b):
                mask |= 1 << lane
        for lane in range(32):
            base = GUARD_WORDS + (group * 32 + lane) * 32
            bit = (mask >> lane) & 1
            expected[base + 0] = mask
            expected[base + 1] = 42 if bit else 17
            expected[base + 2] = 42 if bit else 17
            expected[base + 3] = group * 32 + lane
    return code, expected


def hw_wave64():
    code = [sop1(4, 126, 193)] + list(WAVE64_PROLOGUE)
    a, b = POS_ZERO, NEG_ZERO
    setup_operands(code, a, b)
    slot = 0
    for op in ('lt', 'eq', 'u', 'tru'):
        code.append(vopc_e32(CMP_OP[op], 258, 6))
        code.append(vmove(10, 106))
        code += F.store(4 * slot, 10)
        slot += 1
        code.append(vmove(11, 107))
        code += F.store(4 * slot, 11)
        slot += 1
    # A v_cmpx writes its mask to EXEC, so the following stores would be predicated off
    # when the mask is zero. Save EXEC to s[14:15] and restore it to all ones first, as
    # hw_cmpx() does with s14, then store the saved mask. The lt mask is all zeros
    # (+0.0 < -0.0 is false) and the eq mask is all ones (+0.0 == -0.0), so the two cases
    # prove both extremes of the 64-lane cmpx mask.
    code.append(vopc_e32(CMPX_OP['lt'], 258, 6))
    code += [sop1(4, 14, 126)]            # save EXEC to s[14:15]
    code += [sop1(4, 126, 193)]           # restore EXEC to all ones
    code.append(vmove(10, 14))
    code += F.store(4 * slot, 10)
    slot += 1
    code.append(vmove(11, 15))
    code += F.store(4 * slot, 11)
    slot += 1
    code.append(vopc_e32(CMPX_OP['eq'], 258, 6))
    code += [sop1(4, 14, 126)]            # save the all-ones EXEC mask
    code += [sop1(4, 126, 193)]           # restore EXEC to all ones
    code.append(vmove(10, 14))
    code += F.store(4 * slot, 10)
    slot += 1
    code.append(vmove(11, 15))
    code += F.store(4 * slot, 11)
    slot += 1
    code += F.mov(9, 0x3FF)
    code.append(vopc_e32(CLASS_CMP, 258, 9))
    code.append(vmove(10, 106))
    code += F.store(4 * slot, 10)
    slot += 1
    code.append(vmove(11, 107))
    code += F.store(4 * slot, 11)
    slot += 1
    code.append(vmove(9, 170))
    code += [vop2(1, 12, 145, 9)]
    code += F.store(4 * slot, 12)
    slot += 1
    code += [vop2(0x16, 5, 134, 8)]             # v5 = v8 >> 6 = the flat lane index
    code += F.store(4 * slot, 5)
    slot += 1
    code.append(0xBF810000)
    assert slot <= 16
    class_bit = (class64(*split(a)) & 0x3FF) != 0
    expected = [SENTINEL] * OUTPUT_WORDS
    for group in range(2):
        for lane in range(64):
            base = GUARD_WORDS + (group * 64 + lane) * 16
            slot = 0
            for op in ('lt', 'eq', 'u', 'tru'):
                mask = MASK32 if predicate(op, a, b) else 0
                expected[base + slot] = mask
                slot += 1
                expected[base + slot] = mask
                slot += 1
            mask = MASK32 if predicate('lt', a, b) else 0
            expected[base + slot] = mask
            slot += 1
            expected[base + slot] = mask
            slot += 1
            mask = MASK32 if predicate('eq', a, b) else 0
            expected[base + slot] = mask
            slot += 1
            expected[base + slot] = mask
            slot += 1
            mask = MASK32 if class_bit else 0
            expected[base + slot] = mask
            slot += 1
            expected[base + slot] = mask
            slot += 1
            expected[base + slot] = 42 if class_bit else 17
            slot += 1
            expected[base + slot] = group * 64 + lane
            slot += 1
    return code, expected


def request64(work, root, program):
    # .sa dword 4 bit 20 is clear, so each 64-thread group is one guest wave64.
    # 5 user SGPRs, like request(): the wave64 prologue reads group.x from s5, and with
    # 7 user SGPRs group.x would shift to s7 and s5 would be unbound.
    sa = struct.pack("<7I", 0, 0, 0, 64 | 1 << 16, 1, 0, 0x80 | 5 << 1)
    return write_request(work, program, root, sa)


def hardware(replay, sdk, work, root):
    runs = []
    for group in PRED_GROUPS:
        runs.append((hw_e32(group), False))
        runs.append((hw_e64(group), False))
    runs.append((hw_class(), False))
    runs.append((hw_cmpx(CMPX_CASES), False))
    runs.append((hw_cmpx(CMPX_U_TRU), False))
    runs.append((hw_cmpx(CMPX_CLASS, is_class=True), False))
    runs.append((hw_lane(), False))
    runs.append((hw_wave64(), True))
    # Appended last so the earlier dispatch numbers (class = 8, wave64 = 13) are unchanged.
    runs.append((hw_e64(PRED_GROUPS[0], E64_INLINE_CASES), False))
    for n, ((code, expected), wave64) in enumerate(runs):
        marker = request64(work, root, code) if wave64 else request(work, root, code)
        output = work / f'out{n}.bin'
        result = subprocess.run([replay, sdk, marker, work / 'cache', '0', output, '--direct'])
        if result.returncode == 77:
            return 77
        result.check_returncode()
        actual = list(struct.unpack(f'<{OUTPUT_WORDS}I', output.read_bytes()))
        if actual != expected:
            bad = [(i, hex(x), hex(y)) for i, (x, y) in enumerate(zip(actual, expected)) if x != y][:10]
            raise AssertionError(f'dispatch {n}: {bad}')
    print(f'v_cmp/cmpx_*_f64 and v_cmp/cmpx_class_f64: {len(runs)} dispatches, '
          f'all {OUTPUT_WORDS} words matched in each')
    return 0


def main(mode, tool=None, sdk=None):
    if mode == 'model':
        run_model()
        return 0
    if mode == 'ir':
        return ir(tool)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        shader = work / 'root.hlsl'
        shader.write_text('#define SIG "DescriptorTable(UAV(u0,numDescriptors=8))"')
        root = work / 'root.bin'
        subprocess.run([Path(sdk) / 'dxc.exe', '-T', 'rootsig_1_1', '-E', 'SIG', '-Fo', root, shader], check=True)
        return {'controls': controls, 'hardware': hardware}[mode](tool, sdk, work, root.read_bytes())


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
