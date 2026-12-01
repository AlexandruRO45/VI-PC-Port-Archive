"""v_fract_f64 in the direct compute path (#3518 follow-up).

  native_fract_f64_check.py model
  native_fract_f64_check.py ir <native_compute_ir_dump>
  native_fract_f64_check.py controls <compile_dxil> <sdk bin dir>
  native_fract_f64_check.py hardware <native_store_replay> <sdk bin dir>

The lowering splits a binary64 register pair with pure 32-bit integer operations only, following the
v_fract_f16 clamp and the v_ldexp_f64 subnormal normalizer: no DXIL double, no i64, no fcmp, and
neither DoublePrecisionFloatShaderOps nor Int64ShaderOps. fract(x) = x - floor(x) is always in
[0, 1): NaN is quieted, +-Inf gives +qNaN, +-0.0 and |x| >= 2^52 give +0.0, a positive |x| < 1 passes
unchanged, and a negative |x| < 1 gives RNE(1 - |x|) clamped strictly below 1.0
(0x3FEFFFFFFFFFFFFF). In between, the fractional bits are normalized by the same 6-step shift search
as v_ldexp_f64 ({32, 16, 8, 4, 2, 1}, every shift amount a constant in [0, 31]); a negative fraction
first takes the exact 64-bit unit-minus-fraction. The VOP1 words were assembled with LLVM 15.0.7
(clang -cc1as, gfx1013); VOP3 opcodes are 0x180 + the VOP1 opcode.

The model cross-checks the bit-level fract_f64 against an independent exact Fraction reference
(RNE to the nearest double, clamped below 1.0), and each self-mutation of the model must differ from
the canonical table. An SGPR destination is not encodable for VOP1/VOP3 (the decoder always maps
VDST to 256 + vdst), so the destination guard's SGPR half is defense in depth; the encodable half
is pinned by the v255 destination refusal.
"""
import math
import random
import struct
import subprocess
import sys
import tempfile
import zlib
from fractions import Fraction
from pathlib import Path

import native_f16_alu_check as F
from native_dpp_quad_check import request
from native_direct_container_check import pack as container_pack, words as container_words
from native_lane_access_check import writelane
from native_scalar_lds_check import sop1

# VOP1 opcode (tools/disasm_rdna2.py); the VOP3 form is 0x180 + opcode.
OP = 0x3E
NAME = 'v_fract_f64'
SENTINEL = 0x69696969
GUARD_WORDS = 8
WORDS_PER_LANE = 32
OUTPUT_WORDS = 2064
CLAMP = 0x3FEFFFFFFFFFFFFF

VALUES = sorted({
    0x0000000000000000, 0x8000000000000000,  # +-0.0
    0x0000000000000001, 0x8000000000000001,  # +-MIN_SUB
    0x0008000000000000, 0x8008000000000000,  # +-2^-55
    0x0010000000000000, 0x8010000000000000,  # +-2^-54 (RNE tie: 1 - |x| rounds to 1.0, clamped)
    0x0010000000000001, 0x8010000000000001,  # +-(2^-54 + 1ulp)
    0x0020000000000000, 0x8020000000000000,  # +-2^-53
    0x0030000000000000, 0x8030000000000000,  # +-(2^-53 + 2^-54)
    0x0020000000000001, 0x8020000000000001,  # +-(2^-53 + 1ulp)
    0x3FDFFFFFFFFFFFFF, 0xBFDFFFFFFFFFFFFF,  # +-(0.5 - 2^-54)
    0x3FDFFFFFFFFFFFFE, 0xBFDFFFFFFFFFFFFE,  # +-(0.5 - 2^-53)
    0x3FE0000000000000, 0xBFE0000000000000,  # +-0.5
    0x3FE0000000000001, 0xBFE0000000000001,  # +-(0.5 + 1ulp)
    0x3FE8000000000000, 0xBFE8000000000000,  # +-0.75
    0x3FEFFFFFFFFFFFFF, 0xBFEFFFFFFFFFFFFF,  # +-(1 - 1ulp)
    0x3FF0000000000000, 0xBFF0000000000000,  # +-1.0
    0x3FF4000000000000, 0xBFF4000000000000,  # +-1.25
    0x3FF8000000000000, 0xBFF8000000000000,  # +-1.5
    0x3FF0000000000001, 0xBFF0000000000001,  # +-(1 + 2^-52)
    0x4120000000000000, 0xC120000000000000,  # +-2^19 (exp 1042)
    0x4120000000000001, 0xC120000000000001,  # +-2^19 + 1ulp (fraction only in lo)
    0x4120000100000000, 0xC120000100000000,  # +-2^19 + 0.5 (exp 1042, fraction in hi)
    0x4130000000000000, 0xC130000000000000,  # +-2^20 (exp 1043, word boundary)
    0x4130000080000000, 0xC130000080000000,  # +-2^20 + 0.5 (exp 1043)
    0x4130000000000001, 0xC130000000000001,  # +-2^20 + 1ulp
    0x4140000000000000, 0xC140000000000000,  # +-2^21 (exp 1044)
    0x4140000040000000, 0xC140000040000000,  # +-2^21 + 0.25 (exp 1044, masked lo)
    0x4140000000000001, 0xC140000000000001,  # +-2^21 + 1ulp
    0x432FFFFFFFFFFFFF, 0xC32FFFFFFFFFFFFF,  # +-(2^52 - 1)
    0x432FFFFFFFFFFFFE, 0xC32FFFFFFFFFFFFE,  # +-(2^52 - 0.5)
    0x4330000000000000, 0xC330000000000000,  # +-2^52
    0x7FEFFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF,  # +-DBL_MAX
    0x7FF0000000000000, 0xFFF0000000000000,  # +-Inf
    0x7FF8000000000000, 0xFFF8000000000000,  # +-qNaN
    0x7FF4000000000000, 0xFFF4000000000000,  # +-sNaN
    0x7FF8000000001234, 0xFFF8000000001234,  # +-qNaN with payload
    0x7FF0000000000001, 0xFFF0000000000001,  # +-sNaN with lo payload
    0x3CB4000000000000, 0xBCB4000000000000,  # +-(2^-52 + 2^-54): RNE tie with an even quotient
})

# Inline binary64 constants 240..247 (lo = 0) and 128 (+0.0), as (source, value).
INLINE_CASES = [(128, 0x0000000000000000),
                (240, 0x3FE0000000000000), (241, 0xBFE0000000000000),
                (242, 0x3FF0000000000000), (243, 0xBFF0000000000000),
                (244, 0x4000000000000000), (245, 0xC000000000000000),
                (246, 0x4010000000000000), (247, 0xC010000000000000)]
# SGPR pair s[2:3] cases for the ir e64 chunk and the hardware e64 program.
SGPR_CASES = [0x3FF8000000000000, 0xBFF8000000000000, 0x0000000000000001, 0x7FF8000000001234]
# Modifier cases: (value, kind) with kind abs/neg/absneg on S0. The absneg case
# verifies abs applies before neg (-|x|).
MOD_CASES = [(0xBFF8000000000000, 'abs'), (0x3FF8000000000000, 'neg'),
             (0xBFE0000000000001, 'abs'), (0x3FE0000000000001, 'neg'),
             (0xBFF8000000000000, 'absneg'), (0x8000000000000001, 'absneg')]


def to_float(bits):
    return struct.unpack('<d', struct.pack('<Q', bits))[0]


def to_bits(value):
    return struct.unpack('<Q', struct.pack('<d', value))[0]


def is_nan(bits):
    return (bits >> 52) & 0x7FF == 0x7FF and bits & ((1 << 52) - 1)


def apply_mod(bits, kind, mutation=None):
    """Abs then neg on bit 63, as the lowering does; the absneg mutation swaps the order."""
    if kind == 'abs':
        return bits & 0x7FFFFFFFFFFFFFFF
    if kind == 'neg':
        return bits ^ (1 << 63)
    if kind == 'absneg':
        if mutation == 'absneg':
            return (bits ^ (1 << 63)) & 0x7FFFFFFFFFFFFFFF  # neg then abs = |x|
        return (bits & 0x7FFFFFFFFFFFFFFF) ^ (1 << 63)  # abs then neg = -|x|
    return bits


def normalize53(n):
    """Shift n left until bit 52 is set, counting the steps; the lowering's 6-step search."""
    steps = 0
    for k in (32, 16, 8, 4, 2, 1):
        if n < (1 << (53 - k)):
            n <<= k
            steps += k
    return n, steps


def fract_f64(bits, mutation=None):
    """Bit-level fract, transcribing the lowering's exponent cases. The model mode cross-checks it
    against float_ref; each mutation flips one boundary so the audit can pin the guard it kills."""
    sign = bits & (1 << 63)
    neg = sign != 0
    exp = (bits >> 52) & 0x7FF
    lo = bits & 0xFFFFFFFF
    hi = bits >> 32
    mag_hi = hi & 0x7FFFFFFF
    field_hi = hi & 0xFFFFF
    if exp == 2047:
        if mutation == 'inf_nan':
            return 0
        if (bits & ((1 << 52) - 1)) != 0:
            return bits | (1 << 51)  # quieted NaN
        return 0x7FF8000000000000  # +qNaN
    if ((mag_hi | lo) == 0) or exp >= 1075:
        if mutation == 'neg_zero':
            return sign  # a signed zero instead of +0.0
        return 0
    if exp < 1023:
        if not neg:
            if mutation == 'pos_neg':
                return bits | (1 << 63)
            return bits
        if exp < 970:
            if mutation == 'clamp':
                # Uncapped: RNE(1 - |x|) is 1.0 here (|x| <= 2^-54 rounds to even, which is 1.0).
                return to_bits(1.0 - to_float(bits & 0x7FFFFFFFFFFFFFFF))
            if mutation == 'tiny_round':
                return 0x3FEFFFFFFFFFFFFE
            return CLAMP
        if exp <= 1021:
            m = ((0x100000 | field_hi) << 32) | lo  # the 53-bit significand
            r = 1022 - exp
            q = m >> r
            rb = (m >> (r - 1)) & 1
            sticky = (m & ((1 << (r - 1)) - 1)) != 0
            if mutation == 'rndne_tie':
                up = rb == 1  # ties away from zero instead of to even
            else:
                up = rb == 1 and (sticky or (q & 1))
            R = q + (1 if up else 0)
            S = (1 << 53) - R
            return ((0x3FE00000 | ((S >> 32) & 0xFFFFF)) << 32) | (S & 0xFFFFFFFF)
        # exp == 1022: the exact diff (0x00100000, 0) - (field, lo) normalized left.
        D = (1 << 52) - ((field_hi << 32) | lo)
        norm, steps = normalize53(D)
        biased = (1023 if mutation == 'exp1022' else 1022) - steps
        return ((biased << 20) | ((norm >> 32) & 0xFFFFF)) << 32 | (norm & 0xFFFFFFFF)
    # 1023 <= exp <= 1074: the bottom 1075 - exp fractional bits.
    fb = 1075 - exp
    F = (bits & ((1 << 52) - 1)) & ((1 << fb) - 1)
    if F == 0:
        if mutation == 'int_zero':
            return bits
        return 0
    if neg:
        U = 1 << fb
        if mutation == 'unit_hi' and fb > 32:
            U = 1 << (fb - 1)
        if mutation == 'unit_lo' and fb <= 32:
            U = 1 << (fb - 1)
        D = F if mutation == 'neg_sub' else U - F
    else:
        D = F
        if mutation == 'pos_neg':
            D = (1 << fb) - F
    norm, steps = normalize53(D)
    biased = exp - steps
    return ((biased << 20) | ((norm >> 32) & 0xFFFFF)) << 32 | (norm & 0xFFFFFFFF)


def float_ref(bits, *, cap=True):
    """Independent reference: the exact Fraction fract, correctly rounded to the nearest double
    (Python's float() of a Fraction is correctly rounded, ties to even), clamped strictly below
    1.0 unless cap is False; NaN is quieted, +-Inf gives +qNaN."""
    if is_nan(bits):
        return bits | (1 << 51)
    if ((bits >> 52) & 0x7FF) == 0x7FF:
        return 0x7FF8000000000000
    x = Fraction(to_float(bits))
    diff = x - math.floor(x)
    out = float(diff)
    b = to_bits(out)
    if b == 0:
        return 0  # +0.0
    return min(b, CLAMP) if cap else b


def model_table(mutation=None):
    rows = []
    for v in VALUES:
        for kind in ('plain', 'abs', 'neg', 'absneg'):
            rows.append(fract_f64(apply_mod(v, kind, mutation), mutation))
    return tuple(rows)


MUTATIONS = ('clamp', 'neg_zero', 'tiny_round', 'rndne_tie', 'exp1022', 'int_zero',
             'neg_sub', 'unit_hi', 'unit_lo', 'pos_neg', 'inf_nan', 'absneg')


def run_model():
    for v in VALUES:
        for kind in ('plain', 'abs', 'neg', 'absneg'):
            w = apply_mod(v, kind)
            got, want = fract_f64(w), float_ref(w)
            assert got == want or (is_nan(got) and is_nan(want)), (hex(v), kind, hex(got), hex(want))
    canonical = model_table()
    for mutation in MUTATIONS:
        assert model_table(mutation) != canonical, mutation
    print(f'native_fract_f64 model: {len(VALUES)} values x abs/neg/absneg matched the Fraction '
          f'reference; {len(MUTATIONS)} self-mutations killed')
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
    # Every value through the op in e32, VGPR pair v[2:3] -> v[10:11].
    for value in values:
        setup_pair(code, value)
        code.append(vop1(OP, 10, 258))
        code += F.store(offset, 10) + F.store(offset + 4, 11)
        offset += 8
        result = fract_f64(value)
        want += [result & 0xFFFFFFFF, result >> 32]
    return offset


def _ir_e64(code, offset, want):
    # SGPR pairs, inline constants and S0 abs/neg/abs+neg in e64.
    for value in SGPR_CASES:
        setup_sgpr_pair(code, value)
        code += vop3_unary(OP, 10, 2)
        code += F.store(offset, 10) + F.store(offset + 4, 11)
        offset += 8
        result = fract_f64(value)
        want += [result & 0xFFFFFFFF, result >> 32]
    for src, value in INLINE_CASES:
        code += vop3_unary(OP, 10, src)
        code += F.store(offset, 10) + F.store(offset + 4, 11)
        offset += 8
        result = fract_f64(value)
        want += [result & 0xFFFFFFFF, result >> 32]
    for value, kind in MOD_CASES:
        setup_pair(code, value)
        effective = apply_mod(value, kind)
        code += vop3_unary(OP, 10, 258,
                           abs_mask=1 if kind in ('abs', 'absneg') else 0,
                           neg=1 if kind in ('neg', 'absneg') else 0)
        code += F.store(offset, 10) + F.store(offset + 4, 11)
        offset += 8
        result = fract_f64(effective)
        want += [result & 0xFFFFFFFF, result >> 32]
    return offset


def ir_chunks():
    # F.store masks offsets to 12 bits, so a dump with more than 1,024 stores wraps
    # offsets >= 4096 back onto 0 and F.interpret returns duplicate addresses. The
    # boundary values plus the seeded sweep fit one e32 dump (2 stores per value);
    # the e64 forms get their own dump.
    all_values = VALUES + sweep()
    code = list(F.preamble()) + [sop1(3, 126, 193)]
    want = []
    offset = _ir_e32(code, 0, all_values, want)
    code.append(0xBF810000)
    assert offset // 4 <= 1024, offset
    yield 'e32', code, want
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
    # The value path is present in every chunk. The module metadata carries the DXIL shader-flags
    # bitmask as `i64 524304` (the DoublePrecision and Int64 bits are both clear), so scope the
    # i64/fcmp checks to the @main() body; 'double' is checked over the whole module. dxc -dumpbin
    # prints high-bit i32 constants in signed decimal, so the controls check the signed forms.
    total = 0
    nchunks = 0
    for name, code, want in ir_chunks():
        assert len(want) <= 1024, name
        with tempfile.TemporaryDirectory() as temp:
            run = F.dump(dumper, Path(temp), code, f'fract-f64-{name}')
            assert run.returncode == 0, run.stderr
            text = run.stdout
            body = text.split('define void @main()')[1].split('\n}')[0]
            assert 'double' not in text and 'i64 ' not in body and 'fcmp' not in body, text[:400]
            for needle in ('1072693247', '1071644672', '2146959360', '2097152', '1048575',
                           '2147483648'):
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
        path = Path(temp) / 'fract-f64-wave64.cdx'
        path.write_bytes(container)
        run64 = subprocess.run([dumper, str(path)], capture_output=True, text=True)
        assert run64.returncode == 0, run64.stderr
        assert '{i32 64, i32 1, i32 1}' in run64.stdout, run64.stdout[:400]
        body64 = run64.stdout.split('define void @main()')[1].split('\n}')[0]
        assert 'double' not in run64.stdout and 'i64 ' not in body64 and 'fcmp' not in body64
        assert '@waveExchange' not in run64.stdout, 'no exchange for per-lane VALU ops'
        for needle in ('1072693247', '1071644672', '2146959360', '2097152'):
            assert needle in run64.stdout, needle
    print(f'native_fract_f64 IR: {total} words at contiguous addresses in wave32 across {nchunks} dumps; '
          f'the wave64 container lowers with no double, i64, fcmp or exchange')
    return 0


def expected_word(value, *, trunc=False, flush=False, uncapped=False):
    """Expected word for one value; the truncating, flushing and uncapped variants must differ."""
    if flush and (value >> 52) & 0x7FF == 0 and value & ((1 << 52) - 1):
        value = value & (1 << 63)  # a flushed subnormal fracts as a signed zero
    if trunc:
        x = Fraction(to_float(value))
        out = float(x - math.trunc(x))
        return (value & (1 << 63)) if out == 0.0 else to_bits(out)
    if uncapped:
        return float_ref(value, cap=False)
    return fract_f64(value)


PROLOGUE = [0xBE940304, 0xBE950380, 0xF408080A, 0xFA000020, 0x8F078C05, 0x34100087, 0x4A101007, 0xBF8CC07F]

# Four hardware programs, each four cases x two words, one case per 32-byte stride.
HW_MAIN = [0x3FDFFFFFFFFFFFFF, 0xBFE0000000000000, 0x8000000000000001, 0x3FE0000000000001]
HW_BOUNDARY = [0x8030000000000000, 0x4120000100000000, 0x4140000040000000, 0x432FFFFFFFFFFFFF]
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
                words = vop3_unary(OP, 10, 2)
            elif form == 'inline':
                words = vop3_unary(OP, 10, 240)
            elif form == 'abs':
                code += F.mov(2, value & 0xFFFFFFFF) + F.mov(3, (value >> 32) & 0xFFFFFFFF)
                words = vop3_unary(OP, 10, 258, abs_mask=1)
            else:
                code += F.mov(2, value & 0xFFFFFFFF) + F.mov(3, (value >> 32) & 0xFFFFFFFF)
                words = vop3_unary(OP, 10, 258, neg=1)
            code += words
            for half in range(2):
                code += [0xE0701000 | (32 * index + 4 * half),
                         0x80080008 | (10 + half) << 8]
    else:
        cases = {'main': HW_MAIN, 'boundary': HW_BOUNDARY, 'special': HW_SPECIAL}[tag]
        for index, value in enumerate(cases):
            code += [0x7E0402FF, value & 0xFFFFFFFF, 0x7E0602FF, (value >> 32) & 0xFFFFFFFF]
            code += [vop1(OP, 10, 258)]
            for half in range(2):
                code += [0xE0701000 | (32 * index + 4 * half),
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
        base = GUARD_WORDS + lane * WORDS_PER_LANE
        for index, value in enumerate(cases):
            result = expected_word(value, **mutation)
            at = base + 8 * index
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


# An SDWA-encoded fract op refuses in the decoder, which has no SDWA profile for
# this op, so its message is the decoder's 'unimplemented direct SDWA operand profile'.
# dxc -dumpbin formats high-bit i32 constants in signed decimal: the sign bit prints as
# -2147483648 and 0xFFFFFFFF as -1.
REFUSED = [
    ('clamp', vop3_unary(OP, 10, 258, clamp=1),
     'unsupported v_fract_f64 stage or operand modifiers'),
    ('omod', vop3_unary(OP, 10, 258, omod=1),
     'unsupported v_fract_f64 stage or operand modifiers'),
    ('op_sel', vop3_unary(OP, 10, 258, opsel=1),
     'unsupported v_fract_f64 stage or operand modifiers'),
    ('neg on S1', vop3_unary(OP, 10, 258, neg=2),
     'unsupported v_fract_f64 stage or operand modifiers'),
    ('abs on S1', vop3_unary(OP, 10, 258, abs_mask=2),
     'unsupported v_fract_f64 stage or operand modifiers'),
    ('abs on S2', vop3_unary(OP, 10, 258, abs_mask=4),
     'unsupported v_fract_f64 stage or operand modifiers'),
    ('src1 present', F.vop3(OP, 10, 258, 260, unary=True),
     'unsupported v_fract_f64 stage or operand modifiers'),
    ('SDWA subword', [vop1(OP, 10, 249), 0], 'unimplemented direct SDWA operand profile'),
    ('literal S0', vop3_unary(OP, 10, 255) + [0x3FF00000],
     'v_fract_f64 requires 64-bit register pairs for S0 and D'),
    ('inline integer 129', vop3_unary(OP, 10, 129),
     'v_fract_f64 requires 64-bit register pairs for S0 and D'),
    ('inline 239', vop3_unary(OP, 10, 239),
     'v_fract_f64 requires 64-bit register pairs for S0 and D'),
    ('inline 248', vop3_unary(OP, 10, 248),
     'v_fract_f64 requires 64-bit register pairs for S0 and D'),
    ('odd SGPR pair', vop3_unary(OP, 10, 21),
     'v_fract_f64 requires 64-bit register pairs for S0 and D'),
    ('VCC pair source', vop3_unary(OP, 10, 106),
     'v_fract_f64 requires 64-bit register pairs for S0 and D'),
    ('v255 source', [vop1(OP, 10, 511)],
     'v_fract_f64 requires 64-bit register pairs for S0 and D'),
    ('odd dst v255', [vop1(OP, 511, 258)],
     'v_fract_f64 requires 64-bit register pairs for S0 and D'),
    # An unconditional s_denorm_mode refuses at the mode write itself, with the binary16
    # message, before the fract op is reached; the conditional form reaches the op with
    # an unknown MODE and refuses with the binary64 message (as in native_ldexp_f64_check.py
    # and native_minmax_f64_check.py).
    ('flushing MODE', [0xBFA50000] + vop3_unary(OP, 10, 258), 'rounding or denormal mode'),
    ('conditional MODE', [0xBF840001, 0xBFA5000F] + vop3_unary(OP, 10, 258),
     'unsupported binary64 rounding or denormal mode'),
    # A symbolic lane spilled into v10 or v11 refuses ANY numeric vector write to that
    # VGPR: write() checks compute_state->has_spill(r) on the state BEFORE
    # clear_vector_spills runs, so the pair write refuses on the spilled half. These
    # pin that both vector_write(i.dst) and vector_write(i.dst + 1) execute write().
    ('spill v10', writelane(10, 32, 128) + [vop1(OP, 10, 258)],
     'write to a VGPR holding symbolic lanes: v10'),
    ('spill v11', writelane(11, 32, 128) + [vop1(OP, 10, 258)],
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
        for needle in ('1072693247', '1071644672', '2146959360', '2097152', '-2147483648'):
            assert needle in dump, (tag, needle)
    for n, (label, words, why) in enumerate(REFUSED):
        code = list(PROLOGUE) + words + [0xBF810000]
        result, out = compile_program(cli, sdk, work, root, code, f'.refused{n}.cso')
        assert result.returncode != 0 and why in result.stdout + result.stderr, (label, result.stdout, result.stderr)
        assert not out.exists(), out
    assert hw_reference('boundary', trunc=True) != hw_reference('boundary'), 'truncating'
    assert hw_reference('special', flush=True) != hw_reference('special'), 'flushing'
    assert hw_reference('main', uncapped=True) != hw_reference('main'), 'uncapped'
    print('compiled v_fract_f64 e32 and e64 with 32-bit integer operations only; '
          f'{len(REFUSED)} forms are refused; the truncating, flushing and uncapped references differ')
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
        print(f'v_fract_f64 {tag}: all {OUTPUT_WORDS} words matched (NaN by class)')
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
