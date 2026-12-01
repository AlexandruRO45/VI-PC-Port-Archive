"""v_ldexp_f64 in the direct compute path (#3518 follow-up).

  native_ldexp_f64_check.py ir <native_compute_ir_dump>
  native_ldexp_f64_check.py controls <compile_dxil> <sdk bin dir>
  native_ldexp_f64_check.py hardware <native_store_replay> <sdk bin dir>

The lowering applies tools/pixel_aot.py's ldexp32 rules to binary64 with pure 32-bit integer operations: zero, Inf
and NaN pass unchanged, a subnormal S0 is normalized, a result below the normal range rounds to nearest even, and S1
is a signed integer clamped to [-4096, 4096]. The references do not transcribe that algorithm: each is the exact
value S0 * 2^S1 rounded once to binary64 by Python's correctly rounded integer division, which keeps subnormals and
overflows to Inf. The VOP3 words were assembled with LLVM 15.0.7 (clang -cc1as, gfx1013). The prologue has the
instructions of native_dpp_quad_check.py with the shift amounts 7 and 12, so v8 = 128 * lane and s7 = 4096 * group
(32 words per lane), and the store words follow native_lane_access_check.py.

Each case sets the pair S0 = v[2:3] and S1 = v4 by v_mov literals and stores both words of v_ldexp_f64 S0, S1 and
v_ldexp_f64 -|S0|, S1; every lane of two groups stores all cases. Flushing, truncating, half-away-from-zero and
wrapping-exponent references must each differ from the expected words. The ir mode runs the same cases and a seeded sweep
of 232 more through native_f16_alu_check's IR interpreter (lane 0) and compares every stored word with the exact
references.
"""
from fractions import Fraction
from pathlib import Path
import math
import struct
import subprocess
import sys
import tempfile

import native_f16_alu_check as F
from native_dpp_quad_check import request

CASES = [
    (0x3FF0000000000000, 3),            # 1.0 * 2^3
    (0x0000000000000001, 1074),         # the smallest subnormal, normalized: 1.0
    (0x000FFFFFFFFFFFFF, 1),            # the largest subnormal doubled: a normal value
    (0x3FF8000000000000, -1074),        # 1.5 * 2^-1074: a tie between 1 and 2 ulp, rounds to even 2
    (0x3FF0000000000000, -1075),        # 2^-1075: a tie between 0 and 1 ulp, rounds to even 0
    (0x3FF0000000000001, -1075),        # just above that tie: the sticky bits round up to 1 ulp
    (0x7FF4000000000001, 5),            # a NaN with a payload passes unchanged
    (0x7FEFFFFFFFFFFFFF, 0x7FFFFFFF),   # DBL_MAX * 2^huge: Inf, and -Inf for -|S0|
]
PROLOGUE = [0xBE940304, 0xBE950380, 0xF408080A, 0xFA000020, 0x8F078C05, 0x34100087, 0x4A101007, 0xBF8CC07F]
# v_ldexp_f64 v[10:11], v[2:3], v4 / v_ldexp_f64 v[12:13], -|v[2:3]|, v4
OPS = [(0xD568000A, 0x00020902, 10), (0xD568010C, 0x20020902, 12)]
REFUSED = [
    ('clamp', [0xD568800A, 0x00020902], 'unsupported v_ldexp_f64 stage or operand modifiers'),
    ('omod', [0xD568000A, 0x08020902], 'unsupported v_ldexp_f64 stage or operand modifiers'),
    ('neg on S1', [0xD568000A, 0x40020902], 'unsupported v_ldexp_f64 stage or operand modifiers'),
    ('literal S0', [0xD568000A, 0x000208FF, 0x3FF00000], 'v_ldexp_f64 requires 64-bit register pairs'),
    ('flushing MODE', [0xBFA50000, 0xD568000A, 0x00020902], 'rounding or denormal mode'),
]
SENTINEL = 0x69696969
GUARD_WORDS = 8
OUTPUT_WORDS = 2064


def to_float(bits):
    return struct.unpack('<d', struct.pack('<Q', bits))[0]


def to_bits(value):
    return struct.unpack('<Q', struct.pack('<d', value))[0]


def signed(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x & 0x80000000 else x


def is_nan(bits):
    return (bits >> 52) & 0x7FF == 0x7FF and bits & ((1 << 52) - 1)


def ldexp64(bits, delta, flush=False, rounding='even', wrap=False):
    sign = bits & (1 << 63)
    if (bits >> 52) & 0x7FF == 0x7FF or not bits & ~(1 << 63):
        return bits
    if flush and (bits >> 52) & 0x7FF == 0:
        return sign
    delta = signed(delta)
    if wrap:  # the biased exponent plus S1 in 32-bit arithmetic, without the clamp
        exponent = (bits >> 52) & 0x7FF
        if signed(exponent + delta) <= -60:
            return sign
    # Every |S1| above 4096 overflows or underflows like 4096 itself, so the exact value uses the clamped S1.
    exact = Fraction(to_float(bits)) * Fraction(2) ** max(-4096, min(4096, delta))
    if rounding == 'even':
        try:
            out = to_bits(float(exact))
        except OverflowError:
            out = sign | 0x7FF0000000000000
    else:
        magnitude = abs(exact)
        try:
            near = float(magnitude)
        except OverflowError:
            return sign | 0x7FF0000000000000
        lower = near if Fraction(near) <= magnitude else math.nextafter(near, 0.0)
        upper = math.nextafter(lower, math.inf)
        if rounding == 'down' or Fraction(lower) == magnitude:
            pick = lower
        else:  # half away from zero
            pick = upper if magnitude - Fraction(lower) >= Fraction(upper) - magnitude else lower
        out = sign | to_bits(pick)
    if flush and (out >> 52) & 0x7FF == 0:
        out = sign
    return out


def program(code_ops=OPS):
    code = list(PROLOGUE)
    for index, (a, b) in enumerate(CASES):
        code += [0x7E0402FF, a & 0xFFFFFFFF, 0x7E0602FF, a >> 32, 0x7E0802FF, b & 0xFFFFFFFF]
        for w0, w1, _ in code_ops:
            code += [w0, w1]
        for slot, (_, _, vgpr) in enumerate(code_ops):
            for half in range(2):
                code += [0xE0701000 | (16 * index + 8 * slot + 4 * half), 0x80080008 | (vgpr + half) << 8]
    return code + [0xBF810000]


def reference(**mutation):
    expected = [SENTINEL] * OUTPUT_WORDS
    for lane in range(64):
        base = GUARD_WORDS + lane * 32
        for index, (a, b) in enumerate(CASES):
            for slot, source in enumerate((a, a | (1 << 63))):
                value = ldexp64(source, b, **mutation)
                at = base + 4 * index + 2 * slot
                expected[at:at + 2] = [value & 0xFFFFFFFF, value >> 32]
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


# IR-only edge cases. 0x3FF00001FFFFFFFF * 2^-1023 shifts the significand right by one: the low word of the quotient
# is 0xFFFFFFFF, the round bit is set and the quotient is odd, so rounding carries into the high word.
# 0x001FFFFFFFFFFFFF * 2^-1 is a tie whose rounding carries into the exponent field: the smallest normal 2^-1022.
EXTRA = [(0x3FF00001FFFFFFFF, (-1023) & 0xFFFFFFFF), (0x000FFFFFFFFFFFFF, (-1) & 0xFFFFFFFF),
         (0x001FFFFFFFFFFFFF, (-1) & 0xFFFFFFFF)]


def sweep(count=232, seed=3518):
    """Seeded extra IR cases: subnormal, tiny and huge S0 with S1 near the overflow and underflow edges."""
    import random
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        kind = rng.randrange(4)
        if kind == 0:
            a = rng.randrange(1, 1 << 52)                                    # a subnormal
        elif kind == 1:
            a = rng.randrange(1, 60) << 52 | rng.randrange(1 << 52)          # a tiny normal
        elif kind == 2:
            a = rng.randrange(1990, 2047) << 52 | rng.randrange(1 << 52)     # a huge normal
        else:
            a = rng.randrange(1, 2047) << 52 | rng.choice((0, 1, (1 << 51), (1 << 52) - 1, rng.randrange(1 << 52)))
        a |= rng.randrange(2) << 63
        b = rng.choice((rng.randrange(-1200, 1200), rng.randrange(-2200, -900), rng.randrange(900, 2200),
                        rng.choice((-5000, 5000, -(1 << 31), (1 << 31) - 1))))
        out.append((a, b & 0xFFFFFFFF))
    return out


def ir(dumper):
    code = F.preamble()
    want = []
    for index, (a, b) in enumerate(CASES + EXTRA + sweep()):
        code += F.mov(2, a) + F.mov(3, a >> 32) + F.mov(4, b)
        for slot, (w0, w1, vgpr) in enumerate(OPS):
            code += [w0, w1] + F.store(16 * index + 8 * slot, vgpr) + F.store(16 * index + 8 * slot + 4, vgpr + 1)
        for source in (a, a | (1 << 63)):
            value = ldexp64(source, b)
            want += [value & 0xFFFFFFFF, value >> 32]
    code += [0xBF810000]
    with tempfile.TemporaryDirectory() as temp:
        run = F.dump(dumper, Path(temp), code, 'ldexp-f64')
        assert run.returncode == 0, run.stderr
        stores = sorted(F.interpret(run.stdout))
    assert [addr for addr, _ in stores] == [4 * k for k in range(len(want))], stores[:4]
    bad = [(k, hex(got), hex(w)) for k, ((_, got), w) in enumerate(zip(stores, want)) if got != w]
    assert not bad, bad[:8]
    print(f'native_ldexp_f64 IR: {len(want)} words of {len(CASES) + len(EXTRA) + len(sweep())} cases matched the exact references '
          'bit for bit')
    return 0


def compile_program(cli, sdk, work, root, code, suffix):
    marker = request(work, root, code)
    output = marker.with_suffix(suffix)
    return subprocess.run([cli, sdk, work / 'cache', 'gfx1013-direct-cs@0', marker, output],
                          capture_output=True, text=True), output


def controls(cli, sdk, work, root):
    result, output = compile_program(cli, sdk, work, root, program(), '.cso')
    assert result.returncode == 0 and output.is_file(), (result.stdout, result.stderr)
    dump = subprocess.run([Path(sdk) / 'dxc.exe', '-dumpbin', output], capture_output=True, text=True, check=True).stdout
    # Integer operations only: no double type, no 64-bit integer and no float operation.
    body = dump.split('define void @main()')[1].split('\n}')[0]
    assert 'double' not in dump and 'i64 ' not in body and 'fmul' not in dump, dump
    assert 'shl i32' in dump and 'lshr i32' in dump, dump
    for n, (label, words, why) in enumerate(REFUSED):
        code = list(PROLOGUE) + words + [0xBF810000]
        result, out = compile_program(cli, sdk, work, root, code, f'.refused{n}.cso')
        assert result.returncode != 0 and why in result.stdout + result.stderr, (label, result.stdout, result.stderr)
        assert not out.exists(), out
    expected = reference()
    for label, mutation in (('flushing', {'flush': True}), ('truncating', {'rounding': 'down'}),
                            ('half away from zero', {'rounding': 'away'}), ('wrapping exponent', {'wrap': True})):
        assert reference(**mutation) != expected, label
    print('compiled v_ldexp_f64 and its -|S0| form with 32-bit integer operations only; five forms are refused; the '
          'flushing, truncating, half-away and wrapping-exponent references differ')
    return 0


def hardware(replay, sdk, work, root):
    marker = request(work, root, program())
    output = work / 'out.bin'
    result = subprocess.run([replay, sdk, marker, work / 'cache', '0', output, '--direct'])
    if result.returncode == 77:
        return 77
    result.check_returncode()
    actual = list(struct.unpack(f'<{OUTPUT_WORDS}I', output.read_bytes()))
    expected = reference()
    if not matches(actual, expected):
        raise AssertionError([(i, hex(x), hex(y)) for i, (x, y) in enumerate(zip(actual, expected)) if x != y][:10])
    print('v_ldexp_f64: all 2064 words matched (NaN by class)')
    return 0


def main(mode, tool, sdk=None):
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
