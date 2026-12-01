"""v_min_f64 and v_max_f64 in the direct compute path (#3518 follow-up).

  native_minmax_f64_check.py ir <native_compute_ir_dump>
  native_minmax_f64_check.py controls <compile_dxil> <sdk bin dir>
  native_minmax_f64_check.py hardware <native_store_replay> <sdk bin dir>

The lowering uses 32-bit integer operations only and the rules the f32 forms are checked against in
tests/shader_signed_zero_minmax_check.py (reference_word): a NaN operand is ignored in favour of the number, -0 orders
below +0. Two NaNs give a NaN: the f32 reference has no such case, so returning the first operand quieted is this
lowering's assumption (gfx2hlsl.py also models NaN quieting without a measurement). The references sort the numeric
operands by value and then by sign of zero, as that check does. The VOP3 words were assembled with LLVM 15.0.7
(clang -cc1as, gfx1013). The prologue and store words follow native_ldexp_f64_check.py (32 words per lane, six
words per case).

Each case sets the pairs S0 = v[2:3] and S1 = v[4:5] by v_mov literals and stores both words of v_min_f64,
v_max_f64 and v_min_f64 -S0, |S1|. The ir mode runs those cases, IR-only edge cases and a seeded sweep through
native_f16_alu_check's IR interpreter (lane 0) and compares every word, NaN included. The hardware mode compares NaN
results by class. References that order -0 equal to +0, prefer a NaN, or compare only the high words must each
differ from the expected words.
"""
from pathlib import Path
import math
import random
import struct
import subprocess
import sys
import tempfile

import native_f16_alu_check as F
from native_dpp_quad_check import request

NEG_ZERO, POS_ZERO, QNAN, NEG_ONE = 1 << 63, 0, 0x7FF8000000001234, 0xBFF0000000000000
CASES = [
    (POS_ZERO, NEG_ZERO),               # min is -0 and max +0, also when +0 comes first
    (QNAN, NEG_ONE),
    (0x3FF0000000000001, 0x3FF0000000000000),   # the high words are equal; only the low words order them
    (0x0000000000000003, 0x8000000000000005),   # subnormals of both signs
    (0x7FF4000000000000, QNAN),         # two NaNs: a NaN result (compared by class in the readback)
]
EXTRA = [(NEG_ZERO, POS_ZERO), (NEG_ONE, QNAN), (QNAN, 0x7FF0000000000001), (0xFFF0000000000000, 0x7FEFFFFFFFFFFFFF),
         (0xBFF0000000000001, 0xBFF0000000000002), (0x7FF0000000000000, 0x7FF0000000000000)]
PROLOGUE = [0xBE940304, 0xBE950380, 0xF408080A, 0xFA000020, 0x8F078C05, 0x34100087, 0x4A101007, 0xBF8CC07F]
# v_min_f64 v[10:11], v[2:3], v[4:5] / v_max_f64 v[12:13], ... / v_min_f64 v[14:15], -v[2:3], |v[4:5]|
OPS = [(0xD566000A, 0x00020902, 10, 'min', False), (0xD567000C, 0x00020902, 12, 'max', False),
       (0xD566020E, 0x20020902, 14, 'min', True)]
REFUSED = [
    ('clamp', [0xD567800A, 0x00020902], 'unsupported v_max_f64 stage or operand modifiers'),
    ('omod', [0xD566000A, 0x08020902], 'unsupported v_min_f64 stage or operand modifiers'),
    ('literal source', [0xD566000A, 0x000208FF, 0x3FF00000], 'v_min_f64 requires 64-bit register pair sources'),
    ('flushing MODE', [0xBFA50000, 0xD566000A, 0x00020902], 'rounding or denormal mode'),
]
SENTINEL = 0x69696969
GUARD_WORDS = 8
OUTPUT_WORDS = 2064


def to_float(bits):
    return struct.unpack('<d', struct.pack('<Q', bits))[0]


def is_nan(bits):
    return (bits >> 52) & 0x7FF == 0x7FF and bits & ((1 << 52) - 1)


def pick(kind, a, b, zero_equal=False, prefer_nan=False, high_only=False):
    numbers = [w for w in (a, b) if not is_nan(w)]
    if prefer_nan and len(numbers) < 2:
        return next(w for w in (a, b) if is_nan(w)) | (1 << 51)
    if not numbers:
        return a | (1 << 51)
    if len(numbers) == 1:
        return numbers[0]
    if high_only:
        a, b = a & ~0xFFFFFFFF, b & ~0xFFFFFFFF
        numbers = [a, b]
    # Sort by value, then -0 before +0, as shader_signed_zero_minmax_check.reference_word does. The sort is stable,
    # so equal values keep the order (S0, S1).
    ordered = sorted(numbers, key=lambda w: (to_float(w), 0 if zero_equal else w != 1 << 63))
    return ordered[0] if kind == 'min' else ordered[-1]


def results(a, b, **mutation):
    out = []
    for _, _, _, kind, modified in OPS:
        x, y = (a ^ (1 << 63), b & ~(1 << 63)) if modified else (a, b)
        out.append(pick(kind, x, y, **mutation))
    return out


def sweep(count=150, seed=3518):
    rng = random.Random(seed)
    values = [NEG_ZERO, POS_ZERO, QNAN, 0x7FF0000000000000, 0xFFF0000000000000, 1, (1 << 63) | 1]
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


def program(cases=CASES, prologue=PROLOGUE, store=None):
    code = list(prologue)
    for index, (a, b) in enumerate(cases):
        for vgpr, value in ((2, a), (4, b)):
            code += [0x7E0002FF | vgpr << 17, value & 0xFFFFFFFF, 0x7E0002FF | (vgpr + 1) << 17, value >> 32]
        for w0, w1, _, _, _ in OPS:
            code += [w0, w1]
        for slot, (_, _, vgpr, _, _) in enumerate(OPS):
            for half in range(2):
                offset = 24 * index + 8 * slot + 4 * half
                code += (F.store(offset, vgpr + half) if store else
                         [0xE0701000 | offset, 0x80080008 | (vgpr + half) << 8])
    return code + [0xBF810000]


def reference(**mutation):
    expected = [SENTINEL] * OUTPUT_WORDS
    for lane in range(64):
        base = GUARD_WORDS + lane * 32
        for index, case in enumerate(CASES):
            for slot, value in enumerate(results(*case, **mutation)):
                at = base + 6 * index + 2 * slot
                expected[at:at + 2] = [value & 0xFFFFFFFF, value >> 32]
    return expected


def matches(actual, expected):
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


def ir(dumper):
    cases = CASES + EXTRA + sweep()
    code = program(cases, F.preamble(), store=True)
    want = []
    for case in cases:
        for value in results(*case):
            want += [value & 0xFFFFFFFF, value >> 32]
    with tempfile.TemporaryDirectory() as temp:
        run = F.dump(dumper, Path(temp), code, 'minmax-f64')
        assert run.returncode == 0, run.stderr
        stores = sorted(F.interpret(run.stdout))
    assert [addr for addr, _ in stores] == [4 * k for k in range(len(want))], stores[:4]
    bad = [(k, hex(got), hex(w)) for k, ((_, got), w) in enumerate(zip(stores, want)) if got != w]
    assert not bad, bad[:8]
    print(f'native_minmax_f64 IR: {len(want)} words of {len(cases)} cases matched bit for bit')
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
    body = dump.split('define void @main()')[1].split('\n}')[0]
    assert 'double' not in dump and 'i64 ' not in body and 'fcmp' not in body, dump
    for n, (label, words, why) in enumerate(REFUSED):
        result, out = compile_program(cli, sdk, work, root, list(PROLOGUE) + words + [0xBF810000], f'.refused{n}.cso')
        assert result.returncode != 0 and why in result.stdout + result.stderr, (label, result.stdout, result.stderr)
        assert not out.exists(), out
    expected = reference()
    for label, mutation in (('zeros equal', {'zero_equal': True}), ('NaN preferred', {'prefer_nan': True}),
                            ('high words only', {'high_only': True})):
        assert reference(**mutation) != expected, label
    print('compiled v_min_f64, v_max_f64 and a modified v_min_f64 with 32-bit integer operations only; four forms '
          'are refused; the zero-equal, NaN-preferring and high-word-only references differ')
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
    print('v_min_f64 and v_max_f64: all 2064 words matched (NaN by class)')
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
