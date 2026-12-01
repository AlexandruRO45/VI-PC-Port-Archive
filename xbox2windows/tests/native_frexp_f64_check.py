"""v_frexp_exp_i32_f64 and v_frexp_mant_f64 in the direct compute path (#3518 follow-up).

  native_frexp_f64_check.py model
  native_frexp_f64_check.py ir <native_compute_ir_dump>
  native_frexp_f64_check.py controls <compile_dxil> <sdk bin dir>
  native_frexp_f64_check.py hardware <native_store_replay> <sdk bin dir>

The lowering splits a binary64 register pair with pure 32-bit integer operations only, following the
v_frexp_*_f32 shape and the v_ldexp_f64 subnormal normalizer: no DXIL double, no i64, no fcmp, and
neither DoublePrecisionFloatShaderOps nor Int64ShaderOps. The exponent op writes one 32-bit VGPR
(v255 allowed); the mantissa op writes a 64-bit VGPR pair. Zero, Inf and NaN keep the exponent 0 and
pass the mantissa unchanged (after abs/neg); a normal input has exp - 1022 and a mantissa with biased
exponent 1022 (0x3FE00000); a subnormal is normalized by the same 6-step shift search as v_ldexp_f64
({32, 16, 8, 4, 2, 1}, every shift amount a constant in [0, 31]), giving 1 - steps - 1022. NaN
payloads pass unchanged, so the IR compares bit-for-bit; hardware compares mantissa NaN pairs by class
in case it quiets sNaNs, while exponent words compare exactly (NaN gives 0). The VOP1 words were
assembled with LLVM 15.0.7 (clang -cc1as, gfx1013); VOP3 opcodes are 0x180 + the VOP1 opcode.

The model cross-checks the bit-level frexp_f64 against Python's math.frexp, and each self-mutation of
the model must differ from the canonical table. An SGPR destination is not encodable for VOP1/VOP3
(the decoder always maps VDST to 256 + vdst), so the destination guard's SGPR half is defense in
depth; the encodable half is pinned by the v255 mantissa refusal and the v255 exponent acceptance.
"""
import math
import random
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import native_f16_alu_check as F
from native_direct_container_check import pack as container_pack, words as container_words
from native_dpp_quad_check import request
from native_lane_access_check import writelane
from native_scalar_lds_check import sop1

# VOP1 opcodes (tools/disasm_rdna2.py); the VOP3 form is 0x180 + opcode.
OPS = {'exp': 0x3C, 'mant': 0x3D}
NAMES = {'exp': 'v_frexp_exp_i32_f64', 'mant': 'v_frexp_mant_f64'}
SENTINEL = 0x69696969
GUARD_WORDS = 8
WORDS_PER_LANE = 32
OUTPUT_WORDS = 2064

VALUES = sorted({
    0x0000000000000000, 0x8000000000000000,  # +-0.0
    0x0000000000000001, 0x8000000000000001,  # +-MIN_SUB 2^-1074, exp -1073
    0x0000000000000002, 0x8000000000000002,  # +-2^-1073, lo-only subnormal
    0x0000000000000003, 0x8000000000000003,  # +-3 * 2^-1074 (odd normalizer steps: 51)
    0x0000000000000005, 0x8000000000000005,  # +-5 * 2^-1074
    0x0000000000000007, 0x8000000000000007,  # +-7 * 2^-1074
    0x00000000000000FF, 0x80000000000000FF,  # +-lo-only subnormal
    0x00000000001FFFFF, 0x80000000001FFFFF,  # +-2097151 * 2^-1074 (k=32 boundary, low side)
    0x0000000000200000, 0x8000000000200000,  # +-2097152 * 2^-1074 (k=32 exact boundary)
    0x0000000000200001, 0x8000000000200001,  # +-2097153 * 2^-1074 (just above the boundary)
    0x000000007FFFFFFF, 0x800000007FFFFFFF,  # +-lo-only subnormal near 2^-1043
    0x0000000080000000, 0x8000000080000000,  # +-2^-1043 (lo-only, M = 2^31)
    0x00000000FFFFFFFF, 0x80000000FFFFFFFF,  # +-largest lo-only subnormal
    0x0000000100000000, 0x8000000100000000,  # +-cross-word subnormal (M = 2^32)
    0x0000000200000000, 0x8000000200000000,  # +-cross-word subnormal (M = 2^33)
    0x0000008000000000, 0x8000008000000000,  # +-subnormal (M = 2^39)
    0x0008000000000000, 0x8008000000000000,  # +-2^-1023 (M = 2^51)
    0x000FFFFFFFFFFFFF, 0x800FFFFFFFFFFFFF,  # +-MAX_SUB
    0x0010000000000000, 0x8010000000000000,  # +-MIN_NORM 2^-1022
    0x0010000000000001, 0x8010000000000001,  # +-MIN_NORM + 1ulp
    0x0010000000000002, 0x8010000000000002,  # +-MIN_NORM + 2ulp
    0x0020000000000000, 0x8020000000000000,  # +-2^-1021
    0x3FDFFFFFFFFFFFFF, 0xBFDFFFFFFFFFFFFF,  # +-(0.5 - 1ulp)
    0x3FE0000000000000, 0xBFE0000000000000,  # +-0.5
    0x3FE0000000000001, 0xBFE0000000000001,  # +-(0.5 + 1ulp)
    0x3FE8000000000000, 0xBFE8000000000000,  # +-0.75
    0x3FEFFFFFFFFFFFFF, 0xBFEFFFFFFFFFFFFF,  # +-(1 - 1ulp)
    0x3FF0000000000000, 0xBFF0000000000000,  # +-1.0
    0x3FF0000000000001, 0xBFF0000000000001,  # +-1.0 + 1ulp
    0x3FF8000000000000, 0xBFF8000000000000,  # +-1.5
    0x4000000000000000, 0xC000000000000000,  # +-2.0
    0x4008000000000000, 0xC008000000000000,  # +-3.0
    0x4010000000000000, 0xC010000000000000,  # +-4.0
    0x4059000000000000, 0xC059000000000000,  # +-100.0
    0x4120000000000000, 0xC120000000000000,  # +-2^19
    0x42E0000000000000, 0xC2E0000000000000,  # +-2^40
    0x4320000000000000, 0xC320000000000000,  # +-2^51
    0x4330000000000000, 0xC330000000000000,  # +-2^52
    0x4340000000000000, 0xC340000000000000,  # +-2^53
    0x7FEFFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF,  # +-DBL_MAX
    0x7FF0000000000000, 0xFFF0000000000000,  # +-Inf
    0x7FF8000000000000, 0xFFF8000000000000,  # +-qNaN
    0x7FF4000000000000, 0xFFF4000000000000,  # +-sNaN
    0x7FF8000000001234, 0xFFF8000000001234,  # +-qNaN with payload
    0x7FF0000000000001, 0xFFF0000000000001,  # +-sNaN with lo payload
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


def frexp_f64(bits, op, mutation=None):
    """Bit-level frexp, transcribing the lowering's keep rules and 6-step normalizer. The model
    mode cross-checks it against float_ref; each mutation flips one boundary so the audit can pin
    the guard it kills."""
    sign = bits & (1 << 63)
    exp = (bits >> 52) & 0x7FF
    lo = bits & 0xFFFFFFFF
    hi = bits >> 32
    keep = exp == 2047 or (bits & 0x7FFFFFFFFFFFFFFF) == 0
    if mutation == 'no_keep':
        keep = False
    # Normalize a subnormal 52-bit mantissa: shift it left until bit 52 (bit 20 of the high
    # word) is set, counting the shifts in steps. Same search as v_ldexp_f64.
    mh, ml, steps = hi & 0xFFFFF, 0 if mutation == 'lo_drop' else lo, 0
    for k in (32, 16, 8, 4, 2, 1):
        if k == 32:
            low = mh == 0 and ml < (2097151 if mutation == 'k32' else 2097152)
        else:
            low = mh < (1 << (21 - k))
        if mutation == 'k1' and k == 1:
            low = False
        if low:
            if k == 32:
                mh, ml = ml, 0
            else:
                mh, ml = ((mh << k) | (ml >> (32 - k))) & 0xFFFFFFFF, (ml << k) & 0xFFFFFFFF
            steps += k
    if op == 'exp':
        if keep:
            return 0
        if exp == 0:
            e = -steps - 1022 if mutation == 'sub1' else (53 - steps) - 1074
            return e & 0xFFFFFFFF
        return (exp - (1023 if mutation == 'bias1023' else 1022)) & 0xFFFFFFFF
    if keep:
        if mutation == 'nan_canon' and exp == 2047 and bits & ((1 << 52) - 1):
            return sign | 0x7FF8000000000000
        return bits
    if exp == 0:
        field_hi = mh if mutation == 'mask' else mh & 0xFFFFF
        field_lo = ml
    else:
        field_hi = hi & 0xFFFFF
        field_lo = lo
    biased = 0x3FF00000 if mutation == 'mant1023' else 0x3FE00000
    out_hi = (0 if mutation == 'sign' else hi & 0x80000000) | biased | field_hi
    return ((out_hi & 0xFFFFFFFF) << 32) | field_lo


def float_ref(bits, op):
    """Independent reference: Python's math.frexp for finite nonzero values; zero, Inf and NaN
    keep the exponent 0 and pass the mantissa unchanged."""
    if is_nan(bits) or ((bits >> 52) & 0x7FF == 0x7FF) or (bits & 0x7FFFFFFFFFFFFFFF) == 0:
        return 0 if op == 'exp' else bits
    m, e = math.frexp(to_float(bits))
    if op == 'exp':
        return e & 0xFFFFFFFF
    return to_bits(m)


def model_table(mutation=None):
    rows = []
    for v in VALUES:
        for op in ('exp', 'mant'):
            for kind in ('plain', 'abs', 'neg', 'absneg'):
                rows.append(frexp_f64(apply_mod(v, kind, mutation), op, mutation))
    return tuple(rows)


MUTATIONS = ('bias1023', 'sub1', 'k32', 'k1', 'mant1023', 'nan_canon', 'sign', 'no_keep',
             'mask', 'lo_drop', 'absneg')


def run_model():
    for v in VALUES:
        for op in ('exp', 'mant'):
            for kind in ('plain', 'abs', 'neg', 'absneg'):
                w = apply_mod(v, kind)
                got, want = frexp_f64(w, op), float_ref(w, op)
                assert got == want or (is_nan(got) and is_nan(want)), (hex(v), op, kind, hex(got), hex(want))
    canonical = model_table()
    for mutation in MUTATIONS:
        assert model_table(mutation) != canonical, mutation
    print(f'native_frexp_f64 model: {len(VALUES)} values x 2 ops x abs/neg/absneg matched math.frexp; '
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


def _store_both(code, offset, op):
    # The exponent op writes one word to v10; the mantissa op writes v[10:11].
    if op == 'exp':
        code += F.store(offset, 10)
        return offset + 4
    code += F.store(offset, 10) + F.store(offset + 4, 11)
    return offset + 8


def _want_both(want, value, op):
    if op == 'exp':
        want.append(frexp_f64(value, 'exp'))
    else:
        result = frexp_f64(value, 'mant')
        want += [result & 0xFFFFFFFF, result >> 32]


def _ir_e32(code, offset, values, want):
    # Every value through both ops in e32, VGPR pair v[2:3] -> exp v10, mant v[10:11].
    for value in values:
        setup_pair(code, value)
        for op in ('exp', 'mant'):
            code.append(vop1(OPS[op], 10, 258))
            offset = _store_both(code, offset, op)
            _want_both(want, value, op)
    return offset


def _ir_e64(code, offset, want):
    # SGPR pairs, inline constants, S0 abs/neg/abs+neg and the v255 exponent destination.
    for value in SGPR_CASES:
        setup_sgpr_pair(code, value)
        for op in ('exp', 'mant'):
            code += vop3_unary(OPS[op], 10, 2)
            offset = _store_both(code, offset, op)
            _want_both(want, value, op)
    for src, value in INLINE_CASES:
        for op in ('exp', 'mant'):
            code += vop3_unary(OPS[op], 10, src)
            offset = _store_both(code, offset, op)
            _want_both(want, value, op)
    for value, kind in MOD_CASES:
        setup_pair(code, value)
        effective = apply_mod(value, kind)
        for op in ('exp', 'mant'):
            code += vop3_unary(OPS[op], 10, 258,
                               abs_mask=1 if kind in ('abs', 'absneg') else 0,
                               neg=1 if kind in ('neg', 'absneg') else 0)
            offset = _store_both(code, offset, op)
            _want_both(want, effective, op)
    # v255 is a legal exponent destination (one 32-bit VGPR); the mantissa op refuses it.
    setup_pair(code, SGPR_CASES[0])
    code += vop3_unary(OPS['exp'], 255, 258)
    code += F.store(offset, 255)
    offset += 4
    want.append(frexp_f64(SGPR_CASES[0], 'exp'))
    return offset


def ir_chunks():
    # F.store masks offsets to 12 bits, so a dump with more than 1,024 stores wraps
    # offsets >= 4096 back onto 0 and F.interpret returns duplicate addresses. The
    # boundary values plus the seeded sweep fit one e32 dump (3 stores per value);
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
            run = F.dump(dumper, Path(temp), code, f'frexp-f64-{name}')
            assert run.returncode == 0, run.stderr
            text = run.stdout
            body = text.split('define void @main()')[1].split('\n}')[0]
            assert 'double' not in text and 'i64 ' not in body and 'fcmp' not in body, text[:400]
            for needle in ('1071644672', '-1022', '-1074', '2097152', '2147483648'):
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
        path = Path(temp) / 'frexp-f64-wave64.cdx'
        path.write_bytes(container)
        run64 = subprocess.run([dumper, str(path)], capture_output=True, text=True)
        assert run64.returncode == 0, run64.stderr
        assert '{i32 64, i32 1, i32 1}' in run64.stdout, run64.stdout[:400]
        body64 = run64.stdout.split('define void @main()')[1].split('\n}')[0]
        assert 'double' not in run64.stdout and 'i64 ' not in body64 and 'fcmp' not in body64
        assert '@waveExchange' not in run64.stdout, 'no exchange for per-lane VALU ops'
        for needle in ('1071644672', '-1022', '-1074', '2097152'):
            assert needle in run64.stdout, needle
    # v_frexp_exp_i32_f64 v10, v[2:3] succeeds with a symbolic lane spill in v11: the exponent
    # op writes only v10, so write() never touches the spilled v11. (The writelane emits no
    # IR of its own for an identity spill source with a constant lane; it only records the
    # spill in the analysis state, and the mantissa op over the same spill refuses instead.)
    value = 0x3FF8000000000000  # 1.5 -> exp 1
    code = list(F.preamble()) + [sop1(3, 126, 193)]
    code += writelane(11, 32, 128)
    setup_pair(code, value)
    code.append(vop1(OPS['exp'], 10, 258))
    code += F.store(0, 10)
    code.append(0xBF810000)
    with tempfile.TemporaryDirectory() as temp:
        run = F.dump(dumper, Path(temp), code, 'frexp-f64-spill')
        assert run.returncode == 0, run.stderr
        stores = sorted(F.interpret(run.stdout))
    assert [addr for addr, _ in stores] == [0], stores
    assert stores[0][1] == frexp_f64(value, 'exp'), stores
    print(f'native_frexp_f64 IR: {total} words at contiguous addresses in wave32 across {nchunks} dumps; '
          f'the wave64 container lowers with no double, i64, fcmp or exchange; the exponent op writes '
          f'past a spill in v11')
    return 0


def expected_word(value, op, *, flush=False):
    """Expected word for one (value, op); the flushing variant must differ."""
    if flush and (value >> 52) & 0x7FF == 0 and value & ((1 << 52) - 1):
        value = value & (1 << 63)  # a flushed subnormal frexps as a signed zero
    return frexp_f64(value, op)


PROLOGUE = [0xBE940304, 0xBE950380, 0xF408080A, 0xFA000020, 0x8F078C05, 0x34100087, 0x4A101007, 0xBF8CC07F]

# Four hardware programs, each four cases x (1 exp word + 2 mantissa words) = 12 words per lane.
HW_MAIN = [0x3FDFFFFFFFFFFFFF, 0x3FE0000000000000, 0x3FE0000000000001, 0xBFE0000000000000]
HW_BOUNDARY = [0x0000000000000001, 0x0000000000200000, 0x000FFFFFFFFFFFFF, 0x0010000000000000]
HW_SPECIAL = [0x8000000000000000, 0x7FF0000000000000, 0x7FF8000000000000, 0x7FF4000000000001]
# The e64 program: SGPR pair 1.5, inline 240 (0.5), abs(-1.5), neg(1.5).
HW_E64 = [(0x3FF8000000000000, 'sgpr'), (0x3FE0000000000000, 'inline'),
          (0xBFF8000000000000, 'abs'), (0x3FF8000000000000, 'neg')]


def _hw_store(code, offset, reg):
    # buffer_store_dword: the store offset is a byte offset into the lane's 128-byte region.
    code += [0xE0701000 | offset, 0x80080008 | (reg & 0xFF) << 8]


def _hw_ops(code, index, ops):
    # Each case stores 3 words: the exponent word, then the mantissa pair. The per-case stride
    # is 12 bytes (4 bytes * 3 words), so no two stores in a lane overlap.
    for slot, words in enumerate(ops):
        code += words
        if slot == 0:
            _hw_store(code, 12 * index, 10)
        else:
            _hw_store(code, 12 * index + 4, 10)
            _hw_store(code, 12 * index + 8, 11)


def hw_program(tag):
    code = list(PROLOGUE)
    if tag == 'e64':
        for index, (value, form) in enumerate(HW_E64):
            if form == 'sgpr':
                code += F.smov(2, value & 0xFFFFFFFF) + F.smov(3, (value >> 32) & 0xFFFFFFFF)
                ops = [vop3_unary(OPS[op], 10, 2) for op in ('exp', 'mant')]
            elif form == 'inline':
                ops = [vop3_unary(OPS[op], 10, 240) for op in ('exp', 'mant')]
            elif form == 'abs':
                code += F.mov(2, value & 0xFFFFFFFF) + F.mov(3, (value >> 32) & 0xFFFFFFFF)
                ops = [vop3_unary(OPS[op], 10, 258, abs_mask=1) for op in ('exp', 'mant')]
            else:
                code += F.mov(2, value & 0xFFFFFFFF) + F.mov(3, (value >> 32) & 0xFFFFFFFF)
                ops = [vop3_unary(OPS[op], 10, 258, neg=1) for op in ('exp', 'mant')]
            _hw_ops(code, index, ops)
    else:
        cases = {'main': HW_MAIN, 'boundary': HW_BOUNDARY, 'special': HW_SPECIAL}[tag]
        for index, value in enumerate(cases):
            code += [0x7E0402FF, value & 0xFFFFFFFF, 0x7E0602FF, (value >> 32) & 0xFFFFFFFF]
            _hw_ops(code, index, [[vop1(OPS[op], 10, 258)] for op in ('exp', 'mant')])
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
            at = base + 3 * index
            expected[at] = expected_word(value, 'exp', **mutation)
            result = expected_word(value, 'mant', **mutation)
            expected[at + 1:at + 3] = [result & 0xFFFFFFFF, result >> 32]
    return expected


def matches(actual, expected):
    """Exponent words match exactly (zero/Inf/NaN give 0); mantissa pairs match by class for
    NaNs and exactly otherwise; guards and unused lane words stay SENTINEL."""
    k = 0
    while k < OUTPUT_WORDS:
        if GUARD_WORDS <= k < GUARD_WORDS + 64 * WORDS_PER_LANE:
            slot = (k - GUARD_WORDS) % WORDS_PER_LANE
            if slot < 12 and slot % 3 == 1:  # low word of a mantissa pair
                want, got = expected[k] | expected[k + 1] << 32, actual[k] | actual[k + 1] << 32
                if not (got == want or (is_nan(got) and is_nan(want))):
                    return False
                k += 2
                continue
        if actual[k] != expected[k]:
            return False
        k += 1
    return True


def compile_program(cli, sdk, work, root, code, suffix):
    marker = request(work, root, code)
    output = marker.with_suffix(suffix)
    return subprocess.run([cli, sdk, work / 'cache', 'gfx1013-direct-cs@0', marker, output],
                          capture_output=True, text=True), output


# An SDWA-encoded frexp op refuses in the decoder, which has no SDWA profile for
# these ops, so its message is the decoder's 'unimplemented direct SDWA operand profile'.
# dxc -dumpbin formats high-bit i32 constants in signed decimal: the sign bit prints as
# -2147483648 and the exponent immediates as -1022 and -1074.
REFUSED = [
    ('clamp exp', vop3_unary(OPS['exp'], 10, 258, clamp=1),
     'unsupported v_frexp_exp_i32_f64 stage or operand modifiers'),
    ('clamp mant', vop3_unary(OPS['mant'], 10, 258, clamp=1),
     'unsupported v_frexp_mant_f64 stage or operand modifiers'),
    ('omod', vop3_unary(OPS['exp'], 10, 258, omod=1),
     'unsupported v_frexp_exp_i32_f64 stage or operand modifiers'),
    ('op_sel', vop3_unary(OPS['mant'], 10, 258, opsel=1),
     'unsupported v_frexp_mant_f64 stage or operand modifiers'),
    ('neg on S1', vop3_unary(OPS['exp'], 10, 258, neg=2),
     'unsupported v_frexp_exp_i32_f64 stage or operand modifiers'),
    ('abs on S1', vop3_unary(OPS['mant'], 10, 258, abs_mask=2),
     'unsupported v_frexp_mant_f64 stage or operand modifiers'),
    ('abs on S2', vop3_unary(OPS['exp'], 10, 258, abs_mask=4),
     'unsupported v_frexp_exp_i32_f64 stage or operand modifiers'),
    ('src1 present', F.vop3(OPS['exp'], 10, 258, 260, unary=True),
     'unsupported v_frexp_exp_i32_f64 stage or operand modifiers'),
    ('SDWA subword', [vop1(OPS['exp'], 10, 249), 0], 'unimplemented direct SDWA operand profile'),
    ('literal S0 exp', vop3_unary(OPS['exp'], 10, 255) + [0x3FF00000],
     'v_frexp_exp_i32_f64 requires a 64-bit register pair for S0'),
    ('literal S0 mant', vop3_unary(OPS['mant'], 10, 255) + [0x3FF00000],
     'v_frexp_mant_f64 requires a 64-bit register pair for S0'),
    ('inline integer 129', vop3_unary(OPS['mant'], 10, 129),
     'v_frexp_mant_f64 requires a 64-bit register pair for S0'),
    ('inline 239', vop3_unary(OPS['exp'], 10, 239),
     'v_frexp_exp_i32_f64 requires a 64-bit register pair for S0'),
    ('inline 248', vop3_unary(OPS['mant'], 10, 248),
     'v_frexp_mant_f64 requires a 64-bit register pair for S0'),
    ('odd SGPR pair', vop3_unary(OPS['exp'], 10, 21),
     'v_frexp_exp_i32_f64 requires a 64-bit register pair for S0'),
    ('VCC pair source', vop3_unary(OPS['mant'], 10, 106),
     'v_frexp_mant_f64 requires a 64-bit register pair for S0'),
    ('v255 source', [vop1(OPS['exp'], 10, 511)],
     'v_frexp_exp_i32_f64 requires a 64-bit register pair for S0'),
    ('v255 dst mant', [vop1(OPS['mant'], 511, 258)],
     'v_frexp_mant_f64 requires a 64-bit VGPR destination pair'),
    # An unconditional s_denorm_mode refuses at the mode write itself, with the binary16
    # message, before the frexp op is reached; the conditional form reaches the op with
    # an unknown MODE and refuses with the binary64 message (as in native_ldexp_f64_check.py
    # and native_minmax_f64_check.py).
    ('flushing MODE', [0xBFA50000] + vop3_unary(OPS['exp'], 10, 258), 'rounding or denormal mode'),
    ('conditional MODE', [0xBF840001, 0xBFA5000F] + vop3_unary(OPS['mant'], 10, 258),
     'unsupported binary64 rounding or denormal mode'),
    # A symbolic lane spilled into v10 refuses ANY numeric vector write to that VGPR, for
    # both ops; one spilled into v11 refuses only the mantissa op, which writes v[10:11].
    # write() checks compute_state->has_spill(r) on the state BEFORE clear_vector_spills
    # runs, so the pair write refuses on the spilled half.
    ('spill v10 exp', writelane(10, 32, 128) + [vop1(OPS['exp'], 10, 258)],
     'write to a VGPR holding symbolic lanes: v10'),
    ('spill v10 mant', writelane(10, 32, 128) + [vop1(OPS['mant'], 10, 258)],
     'write to a VGPR holding symbolic lanes: v10'),
    ('spill v11 mant', writelane(11, 32, 128) + [vop1(OPS['mant'], 10, 258)],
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
        for needle in ('1071644672', '-1022', '-1074', '-2147483648', '2097152'):
            assert needle in dump, (tag, needle)
    for n, (label, words, why) in enumerate(REFUSED):
        code = list(PROLOGUE) + words + [0xBF810000]
        result, out = compile_program(cli, sdk, work, root, code, f'.refused{n}.cso')
        assert result.returncode != 0 and why in result.stdout + result.stderr, (label, result.stdout, result.stderr)
        assert not out.exists(), out
    # Positive control for the spill asymmetry: the exponent op over a spill in v11 compiles,
    # because it writes only v10.
    code = list(PROLOGUE) + writelane(11, 32, 128) + [vop1(OPS['exp'], 10, 258)] + F.store(0, 10) + [0xBF810000]
    result, out = compile_program(cli, sdk, work, root, code, '.spill-exp-ok.cso')
    assert result.returncode == 0 and out.is_file(), (result.stdout, result.stderr)
    assert hw_reference('boundary', flush=True) != hw_reference('boundary'), 'flushing'
    print('compiled v_frexp_exp_i32_f64/mant_f64 e32 and e64 with 32-bit integer operations only; '
          f'{len(REFUSED)} forms are refused; the exponent op writes past a spill in v11; the '
          f'flushing reference differs')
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
        print(f'v_frexp_f64 {tag}: all {OUTPUT_WORDS} words matched (mantissa NaN by class, exponent exact)')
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
