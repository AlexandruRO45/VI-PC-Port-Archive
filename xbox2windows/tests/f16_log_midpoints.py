"""Generate the binary16 log2 corrections for the DXIL Log error window.

DXIL Log (dx.op.unary.f32, opcode 23) follows the SM4 log contract: on
[0.5, 2] the absolute error is at most 2^-21, and outside that interval the
relative error is at most 2^-21. A host value that far from the exact log2
can cross a binary16 rounding midpoint only when the exact value lies within
that window of the midpoint, so the C++ emitter selects the correctly rounded
half for exactly those inputs. Every other positive finite input keeps the
Log result rounded by packed_half_rne. Special values (+-0, +-inf, negative
nonzero, NaN) are handled by explicit selects in the emitter, not here.

The exact values use a 90-digit reference, as in tests/f16_exp_midpoints.py.
A float64 screen first discards inputs whose distance to the nearest
midpoint exceeds the window by more than 1e-9, far above float64 log2 error,
so only near-midpoint candidates need the Decimal evaluation.
"""
import math
import re
import struct
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import cache
from pathlib import Path


def floor_log2(value):
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    return exponent - (value < Fraction(2) ** exponent)


def _window(operand, value):
    """The SM4 Log error bound for this input, as a Fraction."""
    if Fraction(1, 2) <= Fraction(operand) <= 2:
        return Fraction(2) ** -21
    return abs(value) * Fraction(2) ** -21


@cache
def log_f16_midpoints():
    entries = {}
    with localcontext() as context:
        context.prec = 90
        ln2 = Decimal(2).ln()
        for bits in range(0x10000):
            if bits & 0x8000:
                continue
            if bits & 0x7fff >= 0x7c00:
                continue
            operand = struct.unpack('<e', struct.pack('<H', bits))[0]
            if operand <= 0:
                continue
            approx = math.log2(operand)
            if approx == 0:
                # log2(1) is exactly +0, one half of the smallest subnormal
                # ULP below the first midpoint, so it is inside the window.
                assert bits == 0x3c00
                entries[bits] = 0
                continue
            binade = math.floor(math.log2(abs(approx)))
            ulp = 2.0 ** (max(binade, -14) - 10)
            lower = math.floor(approx / ulp) * ulp
            distance = abs(approx - (lower + ulp / 2))
            window = 2.0 ** -21 if 0.5 <= operand <= 2 else abs(approx) * 2.0 ** -21
            if distance >= window + 1e-9:
                continue
            value = Fraction(Decimal(operand).ln() / ln2)
            assert value != 0
            exact_binade = floor_log2(abs(value))
            exact_ulp = Fraction(2) ** (max(exact_binade, -14) - 10)
            exact_lower = (value // exact_ulp) * exact_ulp
            midpoint = exact_lower + exact_ulp / 2
            exact_distance = abs(value - midpoint)
            assert exact_distance != 0  # No binary16 log2 is an exact midpoint.
            if exact_distance <= _window(operand, value):
                rounded = exact_lower if value < midpoint else exact_lower + exact_ulp
                result = struct.unpack('<H', struct.pack('<e', float(rounded)))[0]
                entries[bits] = result
    return entries


def check_cpp_table():
    source = Path(__file__).resolve().parents[1] / 'src' / 'gfx1013_direct_compute.inl'
    array = re.search(r'log_f16_midpoints\[\]\s*\{(.*?)\};',
                      source.read_text(encoding='utf-8'), re.DOTALL)
    assert array, 'missing C++ log_f16_midpoints array'
    pairs = re.findall(r'\{\s*(0x[0-9a-f]+),\s*(0x[0-9a-f]+)\s*\}', array[1])
    parsed = [(int(source, 16), int(result, 16)) for source, result in pairs]
    assert len(parsed) == 73 and parsed == list(log_f16_midpoints().items()), parsed


if __name__ == '__main__':
    check_cpp_table()
    print('f16_log_midpoints: %d entries match the C++ table' % len(log_f16_midpoints()))
