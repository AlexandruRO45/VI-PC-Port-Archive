"""v_ceil_f64, v_floor_f64, v_trunc_f64 and v_rndne_f64 in the direct compute path (#3518 follow-up).

  native_round_f64_check.py model
  native_round_f64_check.py ir <native_compute_ir_dump>
  native_round_f64_check.py controls <compile_dxil> <sdk bin dir>
  native_round_f64_check.py hardware <native_store_replay> <sdk bin dir>

The lowering rounds binary64 register pairs with pure 32-bit integer operations only, following the
v_*_f16 rounding shape (an exponent-selected result: passthrough at exp >= 1075, a signed zero or one
below 1023, and a truncated base plus a rounding carry in between): no DXIL double, no i64, no fcmp, and
neither DoublePrecisionFloatShaderOps nor Int64ShaderOps. The fractional bits sit in lo (exp 1044..1074),
straddle the word boundary (exp 1043, frac = lo, half = 0x80000000) or split across hi and lo
(exp 1023..1042); a carry into the high word is plain integer addition, which also carries a mantissa into
the exponent (1.9999... rounds to 2.0). NaN payloads pass unchanged (exp >= 1075), so the IR compares
bit-for-bit; hardware compares NaNs by class in case it quiets sNaNs. The VOP1 words were assembled with
LLVM 15.0.7 (clang -cc1as, gfx1013); VOP3 opcodes are 0x180 + the VOP1 opcode.

The model cross-checks the bit-level round_f64 against Python's math.ceil/floor/trunc and an exact
Fraction round-to-nearest-even, and each self-mutation of the model must differ from the canonical table.
"""
from fractions import Fraction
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
from native_dpp_quad_check import request
from native_direct_container_check import pack as container_pack, words as container_words
from native_lane_access_check import writelane
from native_scalar_lds_check import scalar, sop1, vmove

# VOP1 opcodes (tools/disasm_rdna2.py); the VOP3 form is 0x180 + opcode.
OPS = {'ceil': 0x18, 'floor': 0x1a, 'trunc': 0x17, 'rndne': 0x19}
NAMES = {'ceil': 'v_ceil_f64', 'floor': 'v_floor_f64', 'trunc': 'v_trunc_f64', 'rndne': 'v_rndne_f64'}
SENTINEL = 0x69696969
GUARD_WORDS = 8
OUTPUT_WORDS = 2064

VALUES = sorted({
    0x0000000000000000, 0x8000000000000000,  # +-0.0
    0x0000000000000001, 0x8000000000000001,  # +-MIN_SUB
    0x000FFFFFFFFFFFFF, 0x800FFFFFFFFFFFFF,  # +-MAX_SUB
    0x0010000000000000, 0x8010000000000000,  # +-smallest normal
    0x0010000000000001, 0x8010000000000001,  # +-smallest normal + 1ulp
    0x3FDFFFFFFFFFFFFF, 0xBFDFFFFFFFFFFFFF,  # +-(0.5 - 1ulp)
    0x3FE0000000000000, 0xBFE0000000000000,  # +-0.5
    0x3FE0000000000001, 0xBFE0000000000001,  # +-(0.5 + 1ulp)
    0x3FE8000000000000, 0xBFE8000000000000,  # +-0.75
    0x3FEFFFFFFFFFFFFF, 0xBFEFFFFFFFFFFFFF,  # +-(1 - 1ulp)
    0x3FF0000000000000, 0xBFF0000000000000,  # +-1.0
    0x3FF0000000000001, 0xBFF0000000000001,  # +-1.0 + 1ulp
    0x3FF4000000000000, 0xBFF4000000000000,  # +-1.25
    0x3FF8000000000000, 0xBFF8000000000000,  # +-1.5
    0x3FFFFFFFFFFFFFFF, 0xBFFFFFFFFFFFFFFF,  # +-1.9999... (ceil/rndne carry into the exponent: 2.0)
    0x4000000000000000, 0xC000000000000000,  # +-2.0
    0x4008000000000000, 0xC008000000000000,  # +-3.0
    0x4010000000000000, 0xC010000000000000,  # +-4.0
    0x4050000000000000, 0xC050000000000000,  # +-64.0
    0x4059000000000000, 0xC059000000000000,  # +-100.0
    0x4090020000000000, 0xC090020000000000,  # +-1024.5 (hi-range tie, frac_bits_hi 10)
    0x4090020000000001, 0xC090020000000001,  # +-1024.5 + 1ulp (just above the tie)
    0x409001FFFFFFFFFF, 0xC09001FFFFFFFFFF,  # +-1024.5 - 1ulp (just below the tie)
    0x40F0000000000000, 0xC0F0000000000000,  # +-65536.0
    # exp = 1042 (2^19, frac_bits_hi = 1, unit_hi = 2, half_hi = 1)
    0x4120000000000000, 0xC120000000000000,  # +-2^19
    0x4120000000000001, 0xC120000000000001,  # +-2^19 + 1ulp (frac only in lo)
    0x4120000100000000, 0xC120000100000000,  # +-2^19 + 0.5 exactly (tie, base even -> stay)
    0x4120000300000000, 0xC120000300000000,  # +-2^19 + 1.5 (tie, base odd -> round up)
    0x4120000100000001, 0xC120000100000001,  # +-2^19 + 0.5 + 1ulp (just above half)
    0x412FFFFFFFFFFFFF, 0xC12FFFFFFFFFFFFF,  # +-2^20 - 1ulp (carry into the exponent on ceil)
    # exp = 1043 (frac_bits = 32, word boundary: frac = lo, half = 0x80000000)
    0x4130000000000000, 0xC130000000000000,  # +-2^20
    0x4130000000000001, 0xC130000000000001,  # +-2^20 + 1ulp (frac only in lo)
    0x413000007FFFFFFF, 0xC13000007FFFFFFF,  # +-2^20 + (0.5 - 1ulp)
    0x4130000080000000, 0xC130000080000000,  # +-2^20 + 0.5 exactly (tie; hi even -> stay)
    0x4130000180000000, 0xC130000180000000,  # +-2^20 + 1.5 (tie; hi odd -> round up)
    0x4130000080000001, 0xC130000080000001,  # +-2^20 + 0.5 + 1ulp
    0x413FFFFFFFFFFFFF, 0xC13FFFFFFFFFFFFF,  # +-2^21 - 1ulp
    # exp = 1044 (frac_bits = 31, unit_lo = 0x80000000, lo carry into hi)
    0x4140000000000000, 0xC140000000000000,  # +-2^21
    0x4140000080000000, 0xC140000080000000,  # +-2^21 + 2^20 (base_lo == 0x80000000, frac 0)
    0x4148000080000001, 0xC148000080000001,  # frac 1 with base_lo 0x80000000 -> +0x80000000 wraps, carry
    0x41480000C0000000, 0xC1480000C0000000,  # rndne tie, base odd -> round up with carry
    0x4140000040000000, 0xC140000040000000,  # rndne tie, base even -> stay
    0x41480000C0000001, 0xC1480000C0000001,  # above half with base_lo 0x80000000 -> carry
    0x414FFFFFFFFFFFFF, 0xC14FFFFFFFFFFFFF,  # +-2^22 - 1ulp
    # exp = 1074 (frac_bits = 1, unit_lo = 2, base_lo = 0xFFFFFFFE + 2 wraps)
    0x4320000000000000, 0xC320000000000000,  # +-2^51
    0x432FFFFFFFFFFFFE, 0xC32FFFFFFFFFFFFE,  # +-2^52 - 2 (frac 0)
    0x432FFFFFFFFFFFFF, 0xC32FFFFFFFFFFFFF,  # +-2^52 - 1 (rndne tie, odd -> 2^52 with carry)
    # exp >= 1075: passthrough
    0x4330000000000000, 0xC330000000000000,  # +-2^52
    0x4330000000000001, 0xC330000000000001,  # +-2^52 + 1
    0x4340000000000000, 0xC340000000000000,  # +-2^53
    0x4340000000000001, 0xC340000000000001,  # +-2^53 + 2
    0x7FEFFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF,  # +-DBL_MAX
    0x7FF0000000000000, 0xFFF0000000000000,  # +-Inf
    0x7FF8000000000000, 0xFFF8000000000000,  # +-qNaN
    0x7FF4000000000000, 0xFFF4000000000000,  # +-sNaN
    0x7FF8000000001234, 0xFFF0000000000001,  # qNaN with payload / sNaN with lo payload
})

# Inline binary64 constants 240..247 (lo = 0) and 128 (+0.0), as (source, value).
INLINE_CASES = [(128, 0x0000000000000000),
                (240, 0x3FE0000000000000), (241, 0xBFE0000000000000),
                (242, 0x3FF0000000000000), (243, 0xBFF0000000000000),
                (244, 0x4000000000000000), (245, 0xC000000000000000),
                (246, 0x4010000000000000), (247, 0xC010000000000000)]
# SGPR pair s[2:3] cases for the ir e64 chunk and the hardware e64 program.
SGPR_CASES = [0x3FF8000000000000, 0xBFF8000000000000, 0x4120000100000000, 0x4130000080000000]
# Modifier cases: (value, kind) with kind abs/neg/absneg on S0. The absneg case
# verifies abs applies before neg (-|x|).
MOD_CASES = [(0xBFF8000000000000, 'abs'), (0x3FF8000000000000, 'neg'),
             (0xBFE0000000000001, 'abs'), (0x3FE0000000000001, 'neg'),
             (0xBFF8000000000000, 'absneg')]


def to_float(bits):
    return struct.unpack('<d', struct.pack('<Q', bits))[0]


def to_bits(value):
    return struct.unpack('<Q', struct.pack('<d', value))[0]


def is_nan(bits):
    return (bits >> 52) & 0x7FF == 0x7FF and bits & ((1 << 52) - 1)


def round_f64(bits, op, mutation=None):
    """Bit-level rounding, transcribing the lowering's exponent cases. The model mode cross-checks it
    against float_ref; each mutation flips one boundary so the audit can pin the guard it kills."""
    sign = bits & (1 << 63)
    neg = sign != 0
    exp = (bits >> 52) & 0x7FF
    lo = bits & 0xFFFFFFFF
    hi = bits >> 32
    if exp >= (1076 if mutation == 'big' else 1075):
        return bits
    if exp < (1024 if mutation == 'small' else 1023):
        nz = (hi & 0x7FFFFFFF) != 0 if mutation == 'nz_lo' else ((hi & 0x7FFFFFFF) | lo) != 0
        if op == 'trunc':
            out = sign | 0x3FF0000000000000 if mutation == 'trunc_sub' else sign
        elif op == 'floor':
            out = (sign | 0x3FF0000000000000
                   if (nz and (not neg if mutation == 'floor_sign' else neg)) else sign)
        elif op == 'ceil':
            out = (sign | 0x3FF0000000000000
                   if (nz and (neg if mutation == 'ceil_sign' else not neg)) else sign)
        else:
            mag = bits & 0x7FFFFFFFFFFFFFFF
            above = mag >= 0x3FE0000000000000 if mutation == 'rndne_half' else mag > 0x3FE0000000000000
            out = sign | 0x3FF0000000000000 if above else sign
        return out & 0x7FFFFFFFFFFFFFFF if mutation == 'sign_lose' else out
    if exp >= 1044:  # frac_bits 1..31 inside lo
        frac_bits = (1074 if mutation == 'lo_unit' else 1075) - exp
        unit = 1 << frac_bits
        mask = unit - 1
        half = unit >> 1
        frac = lo & mask
        base = bits & (~mask & 0xFFFFFFFFFFFFFFFF)
        if op == 'trunc':
            return base
        if op == 'floor':
            inc = neg and frac != 0
        elif op == 'ceil':
            inc = (not neg) and frac != 0
        else:
            base_lo = lo & (~mask & 0xFFFFFFFF)
            if mutation == 'lo_half':
                inc = frac >= half
            elif mutation == 'lo_even':
                inc = frac > half or (frac == half and (base_lo & unit) == 0)
            else:
                inc = frac > half or (frac == half and (base_lo & unit) != 0)
        if not inc:
            return base
        if mutation == 'lo_carry':
            # Drop the carry: the low word wraps but the high word is not incremented.
            return (hi << 32) | (((base & 0xFFFFFFFF) + unit) & 0xFFFFFFFF)
        return (base + unit) & 0xFFFFFFFFFFFFFFFF
    if exp == 1043:  # frac = lo, half = 0x80000000, integer LSB is hi bit 0
        if op == 'trunc':
            return hi << 32
        half = 0x80000001 if mutation == 'mid_half' else 0x80000000
        if op == 'floor':
            inc = neg and lo != 0
        elif op == 'ceil':
            inc = (not neg) and lo != 0
        else:
            even = (hi & 2) != 0 if mutation == 'mid_even' else (hi & 1) != 0
            inc = lo > half or (lo == half and even)
        return ((hi + 1) << 32) & 0xFFFFFFFFFFFFFFFF if inc else hi << 32
    # 1023 <= exp <= 1042: frac_bits_hi 1..20, fraction split across hi and lo
    frac_bits_hi = (1042 if mutation == 'hi_unit' else 1043) - exp
    unit_hi = 1 << frac_bits_hi
    mask_hi = unit_hi - 1
    half_hi = unit_hi >> 1
    frac_hi = hi & mask_hi
    base_hi = hi & (~mask_hi & 0xFFFFFFFF)
    if op == 'trunc':
        return base_hi << 32
    if op == 'floor':
        inc = neg and (frac_hi != 0 or lo != 0)
    elif op == 'ceil':
        inc = (not neg) and (frac_hi != 0 or lo != 0)
    else:
        if mutation == 'hi_sticky':
            inc = frac_hi > half_hi or (frac_hi == half_hi and (base_hi & unit_hi) != 0)
        elif mutation == 'hi_half':
            inc = frac_hi >= half_hi or (frac_hi == half_hi and lo != 0)
        elif mutation == 'hi_even':
            inc = (frac_hi > half_hi or (frac_hi == half_hi and lo != 0) or
                   (frac_hi == half_hi and lo == 0 and (base_hi & unit_hi) == 0))
        else:
            inc = (frac_hi > half_hi or (frac_hi == half_hi and lo != 0) or
                   (frac_hi == half_hi and lo == 0 and (base_hi & unit_hi) != 0))
    return ((base_hi + unit_hi) << 32) & 0xFFFFFFFFFFFFFFFF if inc else base_hi << 32


def float_ref(bits, op):
    """Independent reference: Python floats plus an exact Fraction round-to-nearest-even.
    NaN and Inf pass through unchanged, like the lowering's exp >= 1075 case."""
    if is_nan(bits) or ((bits >> 52) & 0x7FF == 0x7FF):
        return bits
    x = to_float(bits)
    sign = bits & (1 << 63)
    if op == 'trunc':
        out = float(math.trunc(x))
    elif op == 'floor':
        out = float(math.floor(x))
    elif op == 'ceil':
        out = float(math.ceil(x))
    else:
        exact = Fraction(x)
        below = math.floor(exact)
        frac = exact - below
        if frac < Fraction(1, 2):
            pick = below
        elif frac > Fraction(1, 2):
            pick = below + 1
        else:
            pick = below if below % 2 == 0 else below + 1
        out = float(pick)
    # Python's int->float loses a zero's sign; IEEE keeps the input sign on a zero result.
    return sign if out == 0.0 else to_bits(out)


def model_table(mutation=None):
    rows = []
    for v in VALUES:
        for op in ('ceil', 'floor', 'trunc', 'rndne'):
            rows.append(round_f64(v, op, mutation))
    for v in VALUES:
        for op in ('ceil', 'floor', 'trunc', 'rndne'):
            for kind in ('abs', 'neg'):
                w = v & 0x7FFFFFFFFFFFFFFF if kind == 'abs' else v ^ (1 << 63)
                rows.append(round_f64(w, op, mutation))
    return tuple(rows)


MUTATIONS = ('big', 'small', 'nz_lo', 'rndne_half', 'trunc_sub', 'floor_sign', 'ceil_sign', 'sign_lose',
             'lo_unit', 'lo_half', 'lo_even', 'lo_carry', 'mid_half', 'mid_even',
             'hi_unit', 'hi_half', 'hi_sticky', 'hi_even')


def run_model():
    for v in VALUES:
        for op in ('ceil', 'floor', 'trunc', 'rndne'):
            got, want = round_f64(v, op), float_ref(v, op)
            assert got == want or (is_nan(got) and is_nan(want)), (hex(v), op, hex(got), hex(want))
    for v in VALUES:
        for op in ('ceil', 'floor', 'trunc', 'rndne'):
            for kind in ('abs', 'neg'):
                w = v & 0x7FFFFFFFFFFFFFFF if kind == 'abs' else v ^ (1 << 63)
                got, want = round_f64(w, op), float_ref(w, op)
                assert got == want or (is_nan(got) and is_nan(want)), (hex(v), op, kind, hex(got), hex(want))
    canonical = model_table()
    for mutation in MUTATIONS:
        assert model_table(mutation) != canonical, mutation
    print(f'native_round_f64 model: {len(VALUES)} values x 4 ops x abs/neg matched math/Fraction; '
          f'{len(MUTATIONS)} self-mutations killed')
    return 0


def vop1(op, vdst, src0):
    return 0x7E000000 | ((vdst & 0xFF) << 17) | ((op & 0xFF) << 9) | (src0 & 0x1FF)


def vop3_unary(op, vdst, src0, *, abs_mask=0, neg=0, clamp=0, omod=0, opsel=0):
    w0 = (0xD4000000 | (((0x180 + op) & 0x3FF) << 16) | ((clamp & 1) << 15) |
          ((opsel & 0xF) << 11) | ((abs_mask & 7) << 8) | (vdst & 0xFF))
    w1 = ((neg & 7) << 29) | ((omod & 3) << 27) | (src0 & 0x1FF)
    return [w0, w1]


def setup_pair(code, value):
    code += F.mov(2, value & 0xFFFFFFFF) + F.mov(3, (value >> 32) & 0xFFFFFFFF)


def setup_sgpr_pair(code, value):
    code += F.smov(2, value & 0xFFFFFFFF) + F.smov(3, (value >> 32) & 0xFFFFFFFF)


def sweep(count=100, seed=3518):
    """Seeded extra IR cases: random doubles across every exponent, both signs."""
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        exp = rng.randrange(0, 2047)
        mant = rng.randrange(1 << 52)
        value = (exp << 52) | mant
        if rng.random() < 0.5:
            value |= 1 << 63
        out.append(value)
    return out


def _ir_e32(code, offset, values, want):
    # Every value through all four ops in e32, VGPR pair v[2:3] -> v[10:11].
    for value in values:
        setup_pair(code, value)
        for op in ('ceil', 'floor', 'trunc', 'rndne'):
            code.append(vop1(OPS[op], 10, 258))
            code += F.store(offset, 10) + F.store(offset + 4, 11)
            offset += 8
            result = round_f64(value, op)
            want += [result & 0xFFFFFFFF, result >> 32]
    return offset


def _ir_e64(code, offset, want):
    # SGPR pairs, inline constants and S0 abs/neg through all four ops in e64.
    for value in SGPR_CASES:
        setup_sgpr_pair(code, value)
        for op in ('ceil', 'floor', 'trunc', 'rndne'):
            code += vop3_unary(OPS[op], 10, 2)
            code += F.store(offset, 10) + F.store(offset + 4, 11)
            offset += 8
            result = round_f64(value, op)
            want += [result & 0xFFFFFFFF, result >> 32]
    for src, value in INLINE_CASES:
        for op in ('ceil', 'floor', 'trunc', 'rndne'):
            code += vop3_unary(OPS[op], 10, src)
            code += F.store(offset, 10) + F.store(offset + 4, 11)
            offset += 8
            result = round_f64(value, op)
            want += [result & 0xFFFFFFFF, result >> 32]
    for value, kind in MOD_CASES:
        setup_pair(code, value)
        if kind == 'abs':
            effective = value & 0x7FFFFFFFFFFFFFFF
        elif kind == 'neg':
            effective = value ^ (1 << 63)
        else:  # absneg: abs applies before neg, giving -|x|
            effective = (value & 0x7FFFFFFFFFFFFFFF) ^ (1 << 63)
        for op in ('ceil', 'floor', 'trunc', 'rndne'):
            code += vop3_unary(OPS[op], 10, 258, abs_mask=1 if kind in ('abs', 'absneg') else 0,
                               neg=1 if kind in ('neg', 'absneg') else 0)
            code += F.store(offset, 10) + F.store(offset + 4, 11)
            offset += 8
            result = round_f64(effective, op)
            want += [result & 0xFFFFFFFF, result >> 32]
    return offset


def ir_chunks():
    # F.store masks offsets to 12 bits, so a dump with more than 1,024 stores wraps
    # offsets >= 4096 back onto 0 and F.interpret returns duplicate addresses. Split
    # the wave32 program into dumps of <= 1,024 stores: the boundary values plus the
    # seeded sweep in two e32 chunks, and the e64 forms in their own dump.
    all_values = VALUES + sweep()
    half = (len(all_values) + 1) // 2
    for name, values in (('e32a', all_values[:half]), ('e32b', all_values[half:])):
        code = list(F.preamble()) + [sop1(3, 126, 193)]
        want = []
        offset = _ir_e32(code, 0, values, want)
        code.append(0xBF810000)
        assert offset // 4 <= 1024, offset
        yield name, code, want
    code = list(F.preamble()) + [sop1(3, 126, 193)]
    want = []
    offset = _ir_e64(code, 0, want)
    code.append(0xBF810000)
    assert offset // 4 <= 1024, offset
    yield 'e64', code, want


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


def ir(dumper):
    # The value path is present in every chunk; the rounding constants only in the
    # e64 chunk's needles. The module metadata carries the DXIL shader-flags bitmask
    # as `i64 524304` (the DoublePrecision and Int64 bits are both clear), so scope
    # the i64/fcmp checks to the @main() body; 'double' is checked over the whole module.
    total = 0
    nchunks = 0
    for name, code, want in ir_chunks():
        assert len(want) <= 1024, name
        with tempfile.TemporaryDirectory() as temp:
            run = F.dump(dumper, Path(temp), code, f'round-f64-{name}')
            assert run.returncode == 0, run.stderr
            text = run.stdout
            body = text.split('define void @main()')[1].split('\n}')[0]
            assert 'double' not in text and 'i64 ' not in body and 'fcmp' not in body, text[:400]
            for needle in ('icmp uge i32', 'icmp ult i32', 'select i1', '1072693248', '3220176896'):
                assert needle in text, needle
            stores = sorted(F.interpret(text))
        assert [addr for addr, _ in stores] == [4 * k for k in range(len(want))], stores[:4]
        bad = [(k, hex(got), hex(w)) for k, ((_, got), w) in enumerate(zip(stores, want)) if got != w]
        assert not bad, bad[:8]
        total += len(want)
        nchunks += 1
    # The same boundary values as a wave64 container must lower too. Pure per-lane VALU
    # ops like v_*_f64 never emit @waveExchange, and wave64 lowers the EXEC setup with
    # @dx.op.waveActiveOp.i32, which F.interpret() does not implement, so check the dump
    # text only: it lowers, has the wave64 thread count, and carries no double, i64 or
    # fcmp in @main(), and no exchange. EXEC is set with the 64-bit form: sop1(3, 126, 193)
    # is s_mov_b32 and only sets EXEC_LO, leaving lanes 32..63 inactive.
    code64 = list(F.preamble()) + [sop1(4, 126, 193)]
    want64 = []
    offset64 = _ir_e32(code64, 0, VALUES, want64)
    code64.append(0xBF810000)
    assert offset64 // 4 <= 1024, offset64
    container = wave64_container(container_words(*code64))
    body = _dxbc_body(container)
    assert body[256:276] == container_words(3, 0, 1, 0, 4), 'table at s4'
    assert struct.unpack_from('<I', body, 132)[0] == 0, 'wave64 flag'
    assert struct.unpack_from('<IIII', body, 232) == (0x8a, 64, 1, 1), 'wave64 group'
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'round-f64-wave64.cdx'
        path.write_bytes(container)
        run64 = subprocess.run([dumper, str(path)], capture_output=True, text=True)
        assert run64.returncode == 0, run64.stderr
        assert '{i32 64, i32 1, i32 1}' in run64.stdout, run64.stdout[:400]
        body64 = run64.stdout.split('define void @main()')[1].split('\n}')[0]
        assert 'double' not in run64.stdout and 'i64 ' not in body64 and 'fcmp' not in body64
        assert '@waveExchange' not in run64.stdout, 'no exchange for per-lane VALU ops'
        for needle in ('icmp uge i32', '1072693248', '3220176896'):
            assert needle in run64.stdout, needle
    print(f'native_round_f64 IR: {total} words at contiguous addresses in wave32 across {nchunks} dumps; '
          f'the wave64 container lowers with no double, i64, fcmp or exchange')
    return 0


def expected_word(value, op, *, ties_away=False, flush=False):
    """Expected word for one (value, op); the ties-away and flushing variants must differ."""
    if flush and (value >> 52) & 0x7FF == 0 and value & ((1 << 52) - 1):
        value = value & (1 << 63)  # a flushed subnormal rounds as a signed zero
    if ties_away and op == 'rndne':
        if is_nan(value) or ((value >> 52) & 0x7FF == 0x7FF):
            return value
        x = to_float(value)
        exact = Fraction(x)
        below = math.floor(exact)
        frac = exact - below
        if frac < Fraction(1, 2):
            pick = below
        elif frac > Fraction(1, 2):
            pick = below + 1
        else:
            pick = below + 1 if x >= 0 else below
        out = float(pick)
        return (value & (1 << 63)) if out == 0.0 else to_bits(out)
    return round_f64(value, op)


PROLOGUE = [0xBE940304, 0xBE950380, 0xF408080A, 0xFA000020, 0x8F078C05, 0x34100087, 0x4A101007, 0xBF8CC07F]

# Four hardware programs, each four cases x four ops = 32 words per lane.
HW_MAIN = [0x3FDFFFFFFFFFFFFF, 0x3FE0000000000000, 0x3FE0000000000001, 0xBFE0000000000000]
HW_BOUNDARY = [0x4120000100000000, 0x4130000080000000, 0x4148000080000001, 0x432FFFFFFFFFFFFF]
HW_SPECIAL = [0x8000000000000000, 0x0000000000000001, 0x7FF0000000000000, 0x7FF8000000000000]
# The e64 program: SGPR pair 1.5, inline 240 (0.5), abs(-1.5), neg(1.5).
HW_E64 = [(0x3FF8000000000000, 'sgpr'), (0x3FE0000000000000, 'inline'),
          (0xBFF8000000000000, 'abs'), (0x3FF8000000000000, 'neg')]


def hw_program(tag):
    code = list(PROLOGUE)
    if tag == 'e64':
        for index, (value, form) in enumerate(HW_E64):
            if form == 'sgpr':
                code += F.smov(2, value & 0xFFFFFFFF) + F.smov(3, (value >> 32) & 0xFFFFFFFF)
                ops = [vop3_unary(OPS[op], 10, 2) for op in ('ceil', 'floor', 'trunc', 'rndne')]
            elif form == 'inline':
                ops = [vop3_unary(OPS[op], 10, 240) for op in ('ceil', 'floor', 'trunc', 'rndne')]
            elif form == 'abs':
                code += F.mov(2, value & 0xFFFFFFFF) + F.mov(3, (value >> 32) & 0xFFFFFFFF)
                ops = [vop3_unary(OPS[op], 10, 258, abs_mask=1) for op in ('ceil', 'floor', 'trunc', 'rndne')]
            else:
                code += F.mov(2, value & 0xFFFFFFFF) + F.mov(3, (value >> 32) & 0xFFFFFFFF)
                ops = [vop3_unary(OPS[op], 10, 258, neg=1) for op in ('ceil', 'floor', 'trunc', 'rndne')]
            for slot, words in enumerate(ops):
                code += words
                for half in range(2):
                    code += [0xE0701000 | (32 * index + 8 * slot + 4 * half),
                             0x80080008 | (10 + half) << 8]
    else:
        cases = {'main': HW_MAIN, 'boundary': HW_BOUNDARY, 'special': HW_SPECIAL}[tag]
        for index, value in enumerate(cases):
            code += [0x7E0402FF, value & 0xFFFFFFFF, 0x7E0602FF, (value >> 32) & 0xFFFFFFFF]
            for slot, op in enumerate(('ceil', 'floor', 'trunc', 'rndne')):
                code += [vop1(OPS[op], 10, 258)]
                for half in range(2):
                    code += [0xE0701000 | (32 * index + 8 * slot + 4 * half),
                             0x80080008 | (10 + half) << 8]
    return code + [0xBF810000]


def hw_reference(tag, **mutation):
    expected = [SENTINEL] * OUTPUT_WORDS
    if tag == 'e64':
        cases = []
        for value, form in HW_E64:
            if form == 'abs':
                effective = value & 0x7FFFFFFFFFFFFFFF
            elif form == 'neg':
                effective = value ^ (1 << 63)
            else:
                effective = value
            cases.append(effective)
    else:
        cases = {'main': HW_MAIN, 'boundary': HW_BOUNDARY, 'special': HW_SPECIAL}[tag]
    for lane in range(64):
        base = GUARD_WORDS + lane * 32
        for index, value in enumerate(cases):
            for slot, op in enumerate(('ceil', 'floor', 'trunc', 'rndne')):
                result = expected_word(value, op, **mutation)
                at = base + 8 * index + 2 * slot
                expected[at:at + 2] = [result & 0xFFFFFFFF, result >> 32]
    return expected


def matches(actual, expected):
    """A NaN pair matches any expected NaN pair; every other word, guards included, matches exactly."""
    k = 0
    while k < OUTPUT_WORDS:
        if k >= GUARD_WORDS and (k - GUARD_WORDS) % 2 == 0 and expected[k] != SENTINEL:
            want, got = expected[k] | expected[k + 1] << 32, actual[k] | actual[k + 1] << 32
            if not (got == want or (is_nan(got) and is_nan(want))):
                return False
            k += 2
        else:
            if actual[k] != expected[k]:
                return False
            k += 1
    return True


def compile_program(cli, sdk, work, root, code, suffix):
    marker = request(work, root, code)
    output = marker.with_suffix(suffix)
    return subprocess.run([cli, sdk, work / 'cache', 'gfx1013-direct-cs@0', marker, output],
                          capture_output=True, text=True), output


# An SDWA-encoded rounding op refuses in the decoder, which has no SDWA profile for
# these ops, so its message is the decoder's 'unimplemented direct SDWA operand profile'.
REFUSED = [
    ('clamp', vop3_unary(OPS['ceil'], 10, 258, clamp=1),
     'unsupported v_ceil_f64 stage or operand modifiers'),
    ('omod', vop3_unary(OPS['ceil'], 10, 258, omod=1),
     'unsupported v_ceil_f64 stage or operand modifiers'),
    ('op_sel', vop3_unary(OPS['rndne'], 10, 258, opsel=1),
     'unsupported v_rndne_f64 stage or operand modifiers'),
    ('neg on S1', vop3_unary(OPS['floor'], 10, 258, neg=2),
     'unsupported v_floor_f64 stage or operand modifiers'),
    ('abs on S1', vop3_unary(OPS['floor'], 10, 258, abs_mask=2),
     'unsupported v_floor_f64 stage or operand modifiers'),
    ('abs on S2', vop3_unary(OPS['trunc'], 10, 258, abs_mask=4),
     'unsupported v_trunc_f64 stage or operand modifiers'),
    ('src1 present', F.vop3(OPS['ceil'], 10, 258, 260, unary=True),
     'unsupported v_ceil_f64 stage or operand modifiers'),
    ('SDWA subword', [vop1(OPS['ceil'], 10, 249), 0], 'unimplemented direct SDWA operand profile'),
    ('literal S0', vop3_unary(OPS['trunc'], 10, 255) + [0x3FF00000],
     'v_trunc_f64 requires 64-bit register pairs for S0 and D'),
    ('inline integer 129', vop3_unary(OPS['floor'], 10, 129),
     'v_floor_f64 requires 64-bit register pairs for S0 and D'),
    ('inline 239', vop3_unary(OPS['ceil'], 10, 239),
     'v_ceil_f64 requires 64-bit register pairs for S0 and D'),
    ('inline 248', vop3_unary(OPS['rndne'], 10, 248),
     'v_rndne_f64 requires 64-bit register pairs for S0 and D'),
    ('odd SGPR pair', vop3_unary(OPS['trunc'], 10, 21),
     'v_trunc_f64 requires 64-bit register pairs for S0 and D'),
    ('VCC pair source', vop3_unary(OPS['ceil'], 10, 106),
     'v_ceil_f64 requires 64-bit register pairs for S0 and D'),
    ('v255 source', [vop1(OPS['floor'], 10, 511)],
     'v_floor_f64 requires 64-bit register pairs for S0 and D'),
    ('odd dst v255', [vop1(OPS['trunc'], 511, 258)],
     'v_trunc_f64 requires 64-bit register pairs for S0 and D'),
    # An unconditional s_denorm_mode refuses at the mode write itself, with the binary16
    # message, before the rounding op is reached; the conditional form reaches the op with
    # an unknown MODE and refuses with the binary64 message (as in native_ldexp_f64_check.py
    # and native_minmax_f64_check.py).
    ('flushing MODE', [0xBFA50000] + vop3_unary(OPS['ceil'], 10, 258), 'rounding or denormal mode'),
    ('conditional MODE', [0xBF840001, 0xBFA5000F] + vop3_unary(OPS['ceil'], 10, 258),
     'unsupported binary64 rounding or denormal mode'),
    # A symbolic lane spilled into v10 or v11 refuses ANY numeric vector write to that
    # VGPR: write() checks compute_state->has_spill(r) on the state BEFORE
    # clear_vector_spills runs, so the pair write refuses on the spilled half. These
    # pin that both vector_write(i.dst) and vector_write(i.dst + 1) execute write().
    ('spill v10 ceil', writelane(10, 32, 128) + [vop1(OPS['ceil'], 10, 258)],
     'write to a VGPR holding symbolic lanes: v10'),
    ('spill v11 ceil', writelane(11, 32, 128) + [vop1(OPS['ceil'], 10, 258)],
     'write to a VGPR holding symbolic lanes: v11'),
    ('spill v10 floor', writelane(10, 32, 128) + [vop1(OPS['floor'], 10, 258)],
     'write to a VGPR holding symbolic lanes: v10'),
    ('spill v11 floor', writelane(11, 32, 128) + [vop1(OPS['floor'], 10, 258)],
     'write to a VGPR holding symbolic lanes: v11'),
    ('spill v10 trunc', writelane(10, 32, 128) + [vop1(OPS['trunc'], 10, 258)],
     'write to a VGPR holding symbolic lanes: v10'),
    ('spill v11 trunc', writelane(11, 32, 128) + [vop1(OPS['trunc'], 10, 258)],
     'write to a VGPR holding symbolic lanes: v11'),
    ('spill v10 rndne', writelane(10, 32, 128) + [vop1(OPS['rndne'], 10, 258)],
     'write to a VGPR holding symbolic lanes: v10'),
    ('spill v11 rndne', writelane(11, 32, 128) + [vop1(OPS['rndne'], 10, 258)],
     'write to a VGPR holding symbolic lanes: v11'),
]


def controls(cli, sdk, work, root):
    for tag in ('main', 'boundary', 'special', 'e64'):
        result, output = compile_program(cli, sdk, work, root, hw_program(tag), f'.{tag}.cso')
        assert result.returncode == 0 and output.is_file(), (tag, result.stdout, result.stderr)
        dump = subprocess.run([Path(sdk) / 'dxc.exe', '-dumpbin', output], capture_output=True,
                              text=True, check=True).stdout
        body = dump.split('define void @main()')[1].split('\n}')[0]
        assert 'double' not in dump and 'i64 ' not in body and 'fcmp' not in body, dump
        for needle in ('1072693248', '-1074790400', '1071644672', '2147483648'):
            assert needle in dump, (tag, needle)
    for n, (label, words, why) in enumerate(REFUSED):
        code = list(PROLOGUE) + words + [0xBF810000]
        result, out = compile_program(cli, sdk, work, root, code, f'.refused{n}.cso')
        assert result.returncode != 0 and why in result.stdout + result.stderr, (label, result.stdout, result.stderr)
        assert not out.exists(), out
    assert hw_reference('main', ties_away=True) != hw_reference('main'), 'ties away'
    assert hw_reference('special', flush=True) != hw_reference('special'), 'flushing'
    print('compiled v_ceil/floor/trunc/rndne_f64 e32 and e64 with 32-bit integer operations only; '
          f'{len(REFUSED)} forms are refused; the ties-away and flushing references differ')
    return 0


def hardware(replay, sdk, work, root):
    for tag in ('main', 'boundary', 'special', 'e64'):
        sub = work / tag
        sub.mkdir(exist_ok=True)
        marker = request(sub, root, hw_program(tag))
        output = sub / 'out.bin'
        result = subprocess.run([replay, sdk, marker, work / 'cache', '0', output, '--direct'])
        if result.returncode == 77:
            return 77
        result.check_returncode()
        actual = list(struct.unpack(f'<{OUTPUT_WORDS}I', output.read_bytes()))
        expected = hw_reference(tag)
        if not matches(actual, expected):
            raise AssertionError([(i, hex(x), hex(y)) for i, (x, y) in enumerate(zip(actual, expected))
                                  if x != y][:10])
        print(f'v_round_f64 {tag}: all {OUTPUT_WORDS} words matched (NaN by class)')
    return 0


def main(mode, tool=None, sdk=None):
    if mode == 'model':
        return run_model()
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
