"""Evaluate the DXIL feeding POS0.x for mesh median and base-2 exponentiation."""
from functools import lru_cache
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from native_direct_mesh_check import TRIANGLE_LAYOUT, triangle
from native_mesh_small_alu_pack_check import raw_x, vop3


VALUE = r'%[\w.]+'
EXP = 0x25
MED3 = 0x157


def exp_e32(src):
    return 0x7E000000 | (1 << 17) | (EXP << 9) | src


def float_word(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def word_float(word):
    return struct.unpack('<f', struct.pack('<I', word))[0]


def export_word(ir):
    """Interpret the small, constant-input instruction graph reaching POS0.x."""
    defs = dict(re.findall(rf'^\s*({VALUE}) = ([^;\n]+)', ir, re.M))
    out = re.search(r'call void @dx\.op\.storeVertexOutput\.f32\(i32 171, i32 \d+, '
                    rf'i32 0, i8 0, float ({VALUE}),', ir)
    assert out, ir

    @lru_cache(None)
    def evaluate(token):
        if not token.startswith('%'):
            return int(token) & 0xFFFFFFFF
        expr = defs[token].strip()
        if match := re.fullmatch(r'bitcast (?:i32|float) (\S+) to (?:i32|float)', expr):
            return evaluate(match[1])
        if match := re.fullmatch(r'(and|xor) i32 (\S+), (\S+)', expr):
            a, b = evaluate(match[2]), evaluate(match[3])
            return a & b if match[1] == 'and' else a ^ b
        if match := re.fullmatch(r'or i1 (\S+), (\S+)', expr):
            return evaluate(match[1]) or evaluate(match[2])
        if match := re.fullmatch(r'fcmp uno float (\S+), (\S+)', expr):
            return any(math.isnan(word_float(evaluate(src))) for src in match.groups())
        if match := re.fullmatch(r'select i1 (\S+), float (\S+), float (\S+)', expr):
            return evaluate(match[2] if evaluate(match[1]) else match[3])
        if match := re.fullmatch(r'call float @dx\.op\.binary\.f32\(i32 (35|36), float (\S+), float (\S+)\)', expr):
            a, b = evaluate(match[2]), evaluate(match[3])
            av, bv = word_float(a), word_float(b)
            if math.isnan(av):
                return b
            if math.isnan(bv):
                return a
            key = lambda word: (word_float(word), word != 0x80000000)
            return (max if match[1] == '35' else min)(a, b, key=key)
        if match := re.fullmatch(r'call float @dx\.op\.unary\.f32\(i32 21, float (\S+)\)', expr):
            return float_word(2.0 ** word_float(evaluate(match[1])))
        raise AssertionError((token, expr, ir))

    return evaluate(out[1])


def main():
    compiler, sdk = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = root / 'fixture.m57'
        raw.with_suffix('.mslayout').write_text(TRIANGLE_LAYOUT, encoding='ascii')

        def run(name, body, refusal=None):
            words = raw_x(triangle(), body)
            raw.write_bytes(struct.pack(f'<{len(words)}I', *words))
            out = root / f'{name}.dxil'
            result = subprocess.run([compiler, sdk, root / 'cache', 'gfx1013-raw-ms', raw, out],
                                    capture_output=True, text=True)
            if refusal:
                assert result.returncode and refusal in result.stderr and not out.exists(), (name, result.stderr)
                return None
            assert result.returncode == 0, (name, result.stderr)
            ir = subprocess.check_output([sdk / 'dxc.exe', '-dumpbin', out], text=True)
            return export_word(ir)

        nan = 0x7FC00001
        # Inline sources are -1, 2 and 4. Literal NaN can occupy any one
        # position or be shared by multiple operands of the same instruction.
        for name, args, literal, want in (
            ('median', (246, 243, 244), [], 2.0),
            ('nan-src0', (255, 246, 244), [nan], 2.0),
            ('nan-src1', (244, 255, 243), [nan], -1.0),
            ('nan-src2', (246, 243, 255), [nan], -1.0),
            ('two-nans', (255, 246, 255), [nan], 4.0),
            ('three-nans', (255, 255, 255), [nan], math.nan),
            ('infinity', (255, 243, 244), [float_word(math.inf)], 2.0),
        ):
            got = run(name, vop3(MED3, 1, *args) + literal)
            assert (math.isnan(word_float(got)) if math.isnan(want) else got == float_word(want)), (name, got, want)
        assert run('median-abs-neg', vop3(MED3, 1, 243, 244, 246, absm=1, neg=2)) == float_word(1.0)

        for name, body, want in (
            ('exp-vop1', [exp_e32(244)], 4.0),
            ('exp-vop3', vop3(0x180 + EXP, 1, 245, 0), 0.25),
            ('exp-vop3-abs-neg', vop3(0x180 + EXP, 1, 245, 0, absm=1, neg=1), 0.25),
            ('exp-negative-zero', [exp_e32(255), 0x80000000], 1.0),
            ('exp-negative-infinity', [exp_e32(255), float_word(-math.inf)], 0.0),
            ('exp-positive-infinity', [exp_e32(255), float_word(math.inf)], math.inf),
        ):
            assert run(name, body) == float_word(want), name

        for opcode, name, sources in ((MED3, 'v_med3_f32', (242, 244, 246)),
                                      (0x180 + EXP, 'v_exp_f32', (242, 0))):
            for mod in ('clamp', 'omod', 'opsel'):
                run(f'{name}-{mod}', vop3(opcode, 1, *sources, **{mod: 1}),
                    f'unsupported mesh {name} operand modifiers')
        run('exp-unused-src', vop3(0x180 + EXP, 1, 242, 244), 'unsupported mesh v_exp_f32 unused operands')
        run('exp-unused-neg', vop3(0x180 + EXP, 1, 242, 0, neg=2), 'unsupported mesh v_exp_f32 unused operands')
        run('median-undefined', vop3(MED3, 1, 300, 244, 246), 'unproven mesh entry register 300')
        run('exp-undefined', [exp_e32(300)], 'unproven mesh entry register 300')
    print('Mesh median and exponent validated DXIL for 14 cases and 10 refusal controls')


if __name__ == '__main__':
    main()
