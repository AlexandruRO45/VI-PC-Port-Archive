"""Remaining lowered VOP1/VOP2 SDWA profiles in direct compute."""
import math
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import native_f16_alu_check as fixture
from native_direct_container_check import patched_pixel
from native_dpp_quad_check import request
from native_sdwa_f16_check import SCALAR

DWORD, WORD_0, WORD_1 = 6, 4, 5
PAD, PRESERVE = 0, 2
CLAMP = 1 << 13
MASK = 0xFFFFFFFF
OLD = 0xA55A1357
SDWA_REFUSAL = "unimplemented direct SDWA operand profile"
COMPUTE_PROLOGUE = [
    0xBE940304, 0xBE950380, 0xF408080A, 0xFA000020,
    0x8F078C05, 0x34100087, 0x4A101007, 0xBF8CC07F,
]
OUTPUT_WORDS = 2064
ROW_WORDS = 32


def fbits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


# The 32-bit patterns constant32() materializes for the inline float
# constants 240..248, in encoding order.
F32_INLINE = {
    240: 0x3F000000, 241: 0xBF000000, 242: 0x3F800000, 243: 0xBF800000,
    244: 0x40000000, 245: 0xC0000000, 246: 0x40800000, 247: 0xC0800000,
    248: 0x3E22F983,
}


def fvalue(bits):
    return struct.unpack("<f", struct.pack("<I", bits & MASK))[0]


def profile(name, opcode, unary, a, b=0, src0=DWORD, src1=None, dst=DWORD, unused=PAD, dst_mod=0,
            reg1=2, scalar1=False):
    if src1 is None:
        src1 = 0 if unary else DWORD
    return {
        "name": name, "opcode": opcode, "unary": unary, "a": a, "b": b,
        "src0": src0, "src1": src1, "dst": dst, "unused": unused, "dst_mod": dst_mod,
        "reg1": reg1, "scalar1": scalar1,
    }


PROFILES = (
    profile("v_sub_co_ci_u32", 0x29, False, 0xFFFE0003, 0x0004FFFD, WORD_0, WORD_1),
    profile("v_subrev_co_ci_u32", 0x2A, False, 0xFFFE0003, 0x0004FFFD, WORD_0, WORD_1),
    profile("v_mul_i32_i24", 0x09, False, 0xFFFE0003, 0x0004FFFD,
            WORD_1 | 8, WORD_0 | 8, WORD_1, PRESERVE),
    profile("v_mul_hi_i32_i24", 0x0A, False, 0xFF800001, 0x007FFFFE),
    profile("v_mul_hi_u32_u24", 0x0C, False, 0xFF800001, 0x007FFFFE),
    profile("v_ffbh_u32", 0x39, True, 0x1234FEDC, src0=WORD_1),
    profile("v_ffbl_b32", 0x3A, True, 0x1234FEDC, src0=WORD_0),
    profile("v_ffbh_i32", 0x3B, True, 0x00008001, src0=WORD_0 | 8),
    profile("v_sat_pk_u8_i16", 0x62, True, 0x0100FF00),
    profile("v_sin_f32", 0x35, True, fbits(0.25)),
    profile("v_cos_f32", 0x36, True, fbits(-0.25), src0=DWORD | 0x20),
    profile("v_mul_legacy_f32", 0x07, False, fbits(-1.5), fbits(2.0),
            src0=DWORD | 0x20, src1=DWORD | 0x10),
)

# Binary16 / binary32 rounding and conversion profiles admitted by the
# direct-sdwa-profiles change. Each entry pins its source pick, modifiers
# and destination placement against the independent model in expected_f16().
# The high half of each source word holds a different value so a wrong pick
# changes the result; NaN inputs are the canonical 0x7e00 so a kept NaN
# matches bit-for-bit.
NEW_PROFILES = (
    profile("v_floor_f16", 0x5B, True, 0x3C004400, src0=WORD_0, dst=WORD_0, unused=PRESERVE),
    profile("v_ceil_f16", 0x5C, True, 0x40003E00, src0=WORD_0, dst=WORD_1),
    profile("v_trunc_f16", 0x5D, True, 0xBC00C400, src0=WORD_0 | 0x10, dst=WORD_0),
    profile("v_rndne_f16", 0x5E, True, 0x38003E00, src0=WORD_0, dst=WORD_1, unused=PRESERVE),
    profile("v_fract_f16", 0x5F, True, 0x44003E80, src0=WORD_0, dst=WORD_0),
    profile("v_fract_f16", 0x5F, True, 0x00007C00, src0=WORD_0, dst=WORD_0, dst_mod=CLAMP),
    profile("v_frexp_mant_f16", 0x59, True, 0x00014400, src0=WORD_0, dst=WORD_1, unused=PRESERVE),
    profile("v_frexp_exp_i16_f16", 0x5A, True, 0x00014400, src0=WORD_0, dst=WORD_0),
    profile("v_frexp_exp_i16_f16", 0x5A, True, 0x44000001, src0=WORD_0, dst=WORD_1),
    profile("v_cvt_f16_u16", 0x50, True, 0xFFFF0000, src0=WORD_1 | 8, dst=WORD_0),
    profile("v_cvt_f16_i16", 0x51, True, 0x0000FFFF, src0=WORD_0 | 8, dst=WORD_1, unused=PRESERVE),
    profile("v_cvt_u16_f16", 0x52, True, 0x3C00C400, src0=WORD_0 | 0x20, dst=WORD_1),
    profile("v_cvt_i16_f16", 0x53, True, 0x4000C400, src0=WORD_0 | 0x10, dst=WORD_0, unused=PRESERVE),
    profile("v_cvt_norm_i16_f16", 0x63, True, 0x3C003800, src0=WORD_0, dst=WORD_0),
    profile("v_cvt_norm_u16_f16", 0x64, True, 0x0000BC00, src0=WORD_0 | 0x20, dst=WORD_1, unused=PRESERVE),
    profile("v_max_f16", 0x39, False, 0x44003C00, 0x4000C400, src0=WORD_0, src1=WORD_1,
            dst=WORD_1, unused=PRESERVE, dst_mod=CLAMP),
    profile("v_min_f16", 0x3A, False, 0x00007E00, 0x00004000, src0=WORD_0, src1=WORD_0, dst=WORD_0),
    profile("v_ldexp_f16", 0x3B, False, 0x00003C00, 0x00020000, src0=WORD_0, src1=WORD_1, dst=WORD_0),
    profile("v_ldexp_f16", 0x3B, False, 0x00003C00, 0x00000064, src0=WORD_0, src1=WORD_0,
            dst=WORD_1, unused=PRESERVE),
    profile("v_frexp_mant_f32", 0x40, True, fbits(12.0), src0=DWORD, dst=DWORD),
    profile("v_frexp_exp_i32_f32", 0x3F, True, fbits(-12.0), src0=DWORD | 0x20, dst=DWORD),
    # A WORD_1 source pick reads only the high half of the f32 word, so the
    # picked value is a subnormal: reverting subword() in the frexp handler
    # would read 12.0 instead. The exp case also negates the picked word.
    profile("v_frexp_mant_f32", 0x40, True, fbits(12.0), src0=WORD_1, dst=DWORD),
    profile("v_frexp_exp_i32_f32", 0x3F, True, fbits(-12.0), src0=WORD_1 | 0x10, dst=DWORD),
    # A WORD destination keeps only the result's low half, with the other
    # half preserved: reverting place_subword() would write the full 32-bit
    # result instead.
    profile("v_frexp_mant_f32", 0x40, True, 0x41412345, src0=DWORD, dst=WORD_1, unused=PRESERVE),
    profile("v_frexp_exp_i32_f32", 0x3F, True, fbits(-12.0), src0=DWORD | 0x20, dst=WORD_0, unused=PRESERVE),
    profile("v_cvt_flr_i32_f32", 0x0D, True, fbits(-2.5), src0=DWORD, dst=DWORD),
    profile("v_cvt_rpi_i32_f32", 0x0C, True, fbits(2.5), src0=DWORD | 0x10, dst=DWORD),
    profile("v_cvt_off_f32_i4", 0x0E, True, 0x000000FB, src0=0 | 8, dst=DWORD),
)

# Review follow-ups to the 24 profiles above, in a third program because the
# hardware layout allows at most 32 slots per program: max/min with a
# non-canonical NaN payload and with signed zeros, and v_ldexp_f16 with an
# inline float constant as the int16 src1. The ldexp cases set scalar1 so
# src1 reads the inline constant (code 242, 1.0) with the SCALAR bit, as the
# scalar-source fixture does.
EXTRA_PROFILES = (
    profile("v_max_f16", 0x39, False, 0x00007C01, 0x00004000, src0=WORD_0, src1=WORD_0, dst=WORD_0),
    profile("v_min_f16", 0x3A, False, 0x00007C01, 0x0000FC01, src0=WORD_0, src1=WORD_0, dst=WORD_0),
    profile("v_max_f16", 0x39, False, 0x00000000, 0x00008000, src0=WORD_0, src1=WORD_0, dst=WORD_0),
    profile("v_min_f16", 0x3A, False, 0x00000000, 0x00008000, src0=WORD_0, src1=WORD_0, dst=WORD_0),
    # Inline 242 is 1.0: its f32 pattern 0x3F800000 reads delta 0 from WORD_0
    # (result 1.0) and delta 16256, clamped to 64, from WORD_1 (result +inf).
    # Reading the binary16 pattern 0x3C00 instead would give +inf in both.
    profile("v_ldexp_f16", 0x3B, False, 0x00003C00, 0, src0=WORD_0, src1=WORD_0, dst=WORD_0,
            reg1=242, scalar1=True),
    profile("v_ldexp_f16", 0x3B, False, 0x00003C00, 0, src0=WORD_0, src1=WORD_1, dst=WORD_0,
            reg1=242, scalar1=True),
)

ALL_PROGRAMS = (PROFILES, NEW_PROFILES, EXTRA_PROFILES)


def pick16(value, control):
    """The 16-bit half a 16-bit SDWA source picks, with abs/neg applied."""
    selector = control & 7
    if selector == WORD_0:
        half = value & 0xFFFF
    elif selector == WORD_1:
        half = (value >> 16) & 0xFFFF
    elif selector == DWORD:
        half = value & 0xFFFF
    else:
        half = (value >> (8 * selector)) & 0xFF
    if control & 0x20:
        half &= 0x7FFF
    if control & 0x10:
        half ^= 0x8000
    return half & 0xFFFF


def clamp16(result):
    """The integer clamp the binary16 lowerings apply: NaN or a negative
    value gives +0, a value above 1.0 gives 1.0."""
    if (result & 0x7FFF) > 0x7C00 or result & 0x8000:
        return 0
    return 0x3C00 if result > 0x3BFF else result


def clamp_f32(result):
    """The integer clamp the binary32 lowerings apply, on f32 bits."""
    if (result & 0x7FFFFFFF) > 0x7F800000 or result & 0x80000000:
        return 0
    return 0x3F800000 if result > 0x3F800000 else result


def _frexp_f16_steps(mantissa):
    """Mirror the C++ denormal normalization loop over {8, 4, 2, 1}."""
    x, steps = mantissa, 0
    for k in (8, 4, 2, 1):
        if x < (1 << (11 - k)):
            x <<= k
            steps += k
    return x, steps


def _frexp_f32_steps(mantissa):
    x, steps = mantissa, 0
    for k in (16, 8, 4, 2, 1):
        if x < (1 << (24 - k)):
            x <<= k
            steps += k
    return x, steps


def _round_half_even(value):
    """Round an exact Fraction to the nearest integer, ties to even."""
    n = value.numerator // value.denominator
    rem = value - n
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n % 2 == 1):
        n += 1
    return n


def expected_f16(item):
    """Independent model for the binary16 / binary32 profiles in
    NEW_PROFILES. Returns the full-width result before destination
    placement, which expected() applies."""
    name = item["name"]
    half = pick16(item["a"], item["src0"])
    if name in ("v_floor_f16", "v_ceil_f16", "v_trunc_f16", "v_rndne_f16"):
        if half & 0x7FFF == 0 or ((half >> 10) & 0x1F) == 31:
            value = half
        else:
            x = fixture.M.h2f(half)
            y = {"v_floor_f16": math.floor, "v_ceil_f16": math.ceil,
                 "v_trunc_f16": math.trunc, "v_rndne_f16": round}[name](x)
            value = struct.unpack("<H", struct.pack("<e", float(y)))[0]
        return clamp16(value) if item["dst_mod"] & CLAMP else value
    if name == "v_fract_f16":
        if (half & 0x7FFF) >= 0x7C00:
            return 0 if item["dst_mod"] & CLAMP else 0x7E00
        diff = fixture.M.h2f(half) - math.floor(fixture.M.h2f(half))
        h = fixture.packed_half_rne(fbits(diff))
        return 0x3BFF if h == 0x3C00 else h
    if name == "v_frexp_mant_f16":
        sign, exp, mant = half & 0x8000, (half >> 10) & 0x1F, half & 0x3FF
        if exp == 31 or (half & 0x7FFF) == 0:
            value = half
        else:
            frac = _frexp_f16_steps(mant)[0] & 0x3FF if exp == 0 else mant
            value = sign | 0x3800 | frac
        return clamp16(value) if item["dst_mod"] & CLAMP else value
    if name == "v_frexp_exp_i16_f16":
        exp, mant = (half >> 10) & 0x1F, half & 0x3FF
        if exp == 31 or (half & 0x7FFF) == 0:
            return 0
        e = (1 - _frexp_f16_steps(mant)[1]) if exp == 0 else exp
        return (e - 14) & 0xFFFF
    if name in ("v_cvt_f16_u16", "v_cvt_f16_i16"):
        signed = name == "v_cvt_f16_i16"
        number = half - 0x10000 if signed and half & 0x8000 else half
        value = fixture.packed_half_rne(fbits(float(number)))
        return clamp16(value) if item["dst_mod"] & CLAMP else value
    if name in ("v_cvt_u16_f16", "v_cvt_i16_f16"):
        signed = name == "v_cvt_i16_f16"
        x = fixture.M.h2f(half)
        if fixture.M.is_nan(half):
            return 0
        if signed:
            if x < -32768.0:
                return 0x8000
            if x >= 32768.0:
                return 0x7FFF
            return int(x) & 0xFFFF
        if x < 0.0:
            return 0
        if x >= 65536.0:
            return 0xFFFF
        return int(x) & 0xFFFF
    if name in ("v_cvt_norm_i16_f16", "v_cvt_norm_u16_f16"):
        signed = name == "v_cvt_norm_i16_f16"
        sign, mag = half & 0x8000, half & 0x7FFF
        if fixture.M.is_nan(half) or mag == 0:
            return 0
        x = fixture.M.h2f(half)
        if signed:
            q = 32767 if mag >= 0x3C00 else _round_half_even(Fraction(abs(x)) * 32767)
            return (-q & 0xFFFF) if sign else q
        if sign:
            return 0
        if mag >= 0x3C00:
            return 0xFFFF
        return _round_half_even(Fraction(x) * 65535)
    if name in ("v_max_f16", "v_min_f16"):
        other = pick16(item["b"], item["src1"])

        def key(bits):
            return (-1 - (bits & 0x7FFF)) if bits & 0x8000 else bits

        if fixture.M.is_nan(half) and fixture.M.is_nan(other):
            value = 0x7E00
        elif fixture.M.is_nan(half):
            value = other
        elif fixture.M.is_nan(other):
            value = half
        elif name == "v_min_f16":
            value = half if key(half) < key(other) else other
        else:
            value = half if key(half) > key(other) else other
        return clamp16(value) if item["dst_mod"] & CLAMP else value
    if name == "v_ldexp_f16":
        # src1 is a signed int16 taken from the low half of the materialized
        # 32-bit source word: a register value, or an inline float constant's
        # f32 pattern when scalar1 marks an inline source. The pick applies
        # before the sign extension, as subword(operand32) does.
        word = F32_INLINE[item["reg1"]] if item["scalar1"] else item["b"]
        delta = selected(word, item["src1"]) & 0xFFFF
        delta = delta - 0x10000 if delta & 0x8000 else delta
        delta = max(-64, min(64, delta))
        if ((half >> 10) & 0x1F) == 31 or (half & 0x7FFF) == 0:
            value = half
        else:
            y = math.ldexp(fixture.M.h2f(half), delta)
            if math.isinf(y) or abs(y) > 3.402823466e38:
                value = (half & 0x8000) | 0x7C00
            else:
                value = fixture.packed_half_rne(fbits(y))
        return clamp16(value) if item["dst_mod"] & CLAMP else value
    bits32 = selected(item["a"], item["src0"])
    if name in ("v_frexp_mant_f32", "v_frexp_exp_i32_f32"):
        sign, exp, mant = bits32 & 0x80000000, (bits32 >> 23) & 0xFF, bits32 & 0x7FFFFF
        if exp == 255 or (bits32 & 0x7FFFFFFF) == 0:
            return bits32 if name == "v_frexp_mant_f32" else 0
        if name == "v_frexp_exp_i32_f32":
            e = (1 - _frexp_f32_steps(mant)[1]) if exp == 0 else exp
            return (e - 126) & 0xFFFFFFFF
        frac = _frexp_f32_steps(mant)[0] & 0x7FFFFF if exp == 0 else mant
        value = sign | 0x3F000000 | frac
        return clamp_f32(value) if item["dst_mod"] & CLAMP else value
    if name in ("v_cvt_flr_i32_f32", "v_cvt_rpi_i32_f32"):
        x = fvalue(bits32)
        if name == "v_cvt_rpi_i32_f32":
            x = fvalue(fbits(x + 0.5))  # f32 add, as the lowering does
        if math.isnan(x):
            return 0
        try:
            y = math.floor(x)
        except OverflowError:
            return 0x7FFFFFFF if x > 0 else 0x80000000
        if y >= 2147483648:
            return 0x7FFFFFFF
        if y < -2147483648:
            return 0x80000000
        return int(y) & 0xFFFFFFFF
    if name == "v_cvt_off_f32_i4":
        nibble = (bits32 & 0xF) ^ 8
        nibble -= 8
        return fbits(nibble * 0.0625)
    raise AssertionError(name)


def sdwa_instruction(item, *, src0=None, src1=None, dst=None, unused=None, reg0=1):
    src0 = item["src0"] if src0 is None else src0
    src1 = item["src1"] if src1 is None else src1
    dst = item["dst"] if dst is None else dst
    unused = item["unused"] if unused is None else unused
    # A scalar src1 (SGPR or inline constant) carries the SCALAR bit so the
    # decoder reads the raw code instead of a VGPR number.
    if item["scalar1"]:
        src1 |= SCALAR
    ext = reg0 | (dst << 8) | (unused << 11) | item["dst_mod"] | (src0 << 16) | (src1 << 24)
    if item["unary"]:
        return fixture.vop1(item["opcode"], 4, 249) + [ext]
    return fixture.vop2(item["opcode"], 4, 249, item["reg1"]) + [ext]


def selected(value, control):
    selector = control & 7
    shift = {0: 0, 1: 8, 2: 16, 3: 24, WORD_0: 0, WORD_1: 16, DWORD: 0}[selector]
    width = 8 if selector < 4 else 16 if selector in (WORD_0, WORD_1) else 32
    result = (value >> shift) & ((1 << width) - 1)
    if control & 8 and width < 32 and result & (1 << (width - 1)):
        result |= MASK ^ ((1 << width) - 1)
    if control & 0x20:
        result &= 0x7FFFFFFF
    if control & 0x10:
        result ^= 0x80000000
    return result & MASK


def signed24(value):
    value &= 0xFFFFFF
    return value - 0x1000000 if value & 0x800000 else value


def signed16(value):
    value &= 0xFFFF
    return value - 0x10000 if value & 0x8000 else value


def first_high(value):
    return 32 - value.bit_length() if value else MASK


def expected(item):
    a = selected(item["a"], item["src0"])
    b = selected(item["b"], item["src1"])
    name = item["name"]
    if name in {entry["name"] for entry in NEW_PROFILES + EXTRA_PROFILES}:
        value = expected_f16(item)
    elif name == "v_sub_co_ci_u32":
        value = a - b
    elif name == "v_subrev_co_ci_u32":
        value = b - a
    elif name == "v_mul_i32_i24":
        value = signed24(a) * signed24(b)
    elif name == "v_mul_hi_i32_i24":
        value = (signed24(a) * signed24(b)) >> 32
    elif name == "v_mul_hi_u32_u24":
        value = ((a & 0xFFFFFF) * (b & 0xFFFFFF)) >> 32
    elif name == "v_ffbh_u32":
        value = first_high(a)
    elif name == "v_ffbl_b32":
        value = (a & -a).bit_length() - 1 if a else MASK
    elif name == "v_ffbh_i32":
        value = first_high(a ^ (MASK if a & 0x80000000 else 0))
    elif name == "v_sat_pk_u8_i16":
        lo = max(0, min(255, signed16(a)))
        hi = max(0, min(255, signed16(a >> 16)))
        value = lo | (hi << 8)
    elif name == "v_sin_f32":
        value = fbits(math.sin(2.0 * math.pi * fvalue(a)))
    elif name == "v_cos_f32":
        turns = fvalue(a)
        value = fbits(0.0) if turns == 0.25 else fbits(math.cos(2.0 * math.pi * turns))
    elif name == "v_mul_legacy_f32":
        value = fbits(fvalue(a) * fvalue(b))
    else:
        raise AssertionError(name)
    value &= MASK
    if item["dst"] == DWORD:
        return value
    shift = 16 if item["dst"] == WORD_1 else 0
    mask = 0xFFFF << shift
    other = OLD & ~mask if item["unused"] == PRESERVE else 0
    return other | ((value & 0xFFFF) << shift)


def emit_profiles(code, profiles):
    for slot, item in enumerate(profiles):
        code += fixture.mov(1, item["a"]) + fixture.mov(2, item["b"])
        code += fixture.mov(4, OLD)
        if item["name"] in ("v_sub_co_ci_u32", "v_subrev_co_ci_u32"):
            code += [fixture.sop1(3, 106, 128)]  # VCC input = zero
        code += sdwa_instruction(item)
        code += fixture.store(4 * slot, 4)
    return code + [0xBF810000]


def program(profiles=PROFILES):
    return emit_profiles(list(COMPUTE_PROLOGUE), profiles)


def ir_program(profiles=PROFILES):
    return emit_profiles(fixture.preamble()[:7], profiles)


def refused_program(instruction):
    return fixture.preamble()[:7] + instruction + [0xBF810000]


def refusal_cases():
    first = PROFILES[0]
    bad_source = sdwa_instruction(first, src0=7)
    bad_destination = sdwa_instruction(PROFILES[2], dst=7)
    unsupported = sdwa_instruction(profile("v_sqrt_f64", 0x44, True, 0))
    # Per-operand rules for the new profiles: the float/int distinction is
    # per source, and integer destinations refuse omod and clamp.
    ldexp = profile("v_ldexp_f16", 0x3B, False, 0, 0, src0=WORD_0, src1=DWORD, dst=WORD_0)
    floor = profile("v_floor_f16", 0x5B, True, 0, src0=WORD_0, dst=WORD_0)
    return (
        (bad_source, "invalid SDWA source modifier"),
        (bad_destination, "unsupported SDWA destination modifier"),
        (unsupported, SDWA_REFUSAL),
        (sdwa_instruction(ldexp, src1=DWORD | 0x10), "invalid SDWA source modifier"),
        (sdwa_instruction(ldexp, src0=DWORD | 8), "invalid SDWA source modifier"),
        (sdwa_instruction(profile("v_cvt_f16_u16", 0x50, True, 0, src0=WORD_0 | 0x10, dst=WORD_0)),
         "invalid SDWA source modifier"),
        (sdwa_instruction(profile("v_cvt_u16_f16", 0x52, True, 0, src0=WORD_0, dst=WORD_0,
                                   dst_mod=1 << 14)), "unsupported SDWA destination modifier"),
        (sdwa_instruction(profile("v_cvt_u16_f16", 0x52, True, 0, src0=WORD_0, dst=WORD_0,
                                   dst_mod=CLAMP)), "unsupported SDWA destination modifier"),
        (sdwa_instruction(floor, src0=1), "invalid SDWA source modifier"),
        (sdwa_instruction(floor, unused=1), "unsupported SDWA destination modifier"),
        (sdwa_instruction(profile("v_max_f16", 0x39, False, 0, 0, src0=WORD_0, src1=WORD_1,
                                   dst=DWORD)), "unsupported SDWA destination modifier"),
        (sdwa_instruction(profile("v_frexp_exp_i32_f32", 0x3F, True, 0, dst_mod=CLAMP)),
         "unsupported SDWA destination modifier"),
        (sdwa_instruction(profile("v_floor_f16", 0x5B, True, 0, src0=DWORD | 0x80, dst=WORD_0), reg0=255),
         "literal is unavailable in SDWA"),
        (sdwa_instruction(profile("v_fmac_f32", 0x2B, False, 0, 0)), SDWA_REFUSAL),
        # v_sin_f16/v_cos_f16 are admitted by the SDWA path since #3300; the
        # separate native_sin_cos_f16 suite pins their positive forms.
    )


def run_ir(compute_dumper, pixel_dumper):
    with tempfile.TemporaryDirectory(prefix="x2w_sdwa_profiles_ir_") as tmp:
        work = Path(tmp)
        for profiles, needles in (
                (PROFILES, ("sub i32", "mul i32", "unaryBits.i32", "@dx.op.unary.f32(i32 13,",
                            "@dx.op.unary.f32(i32 12,", "fmul float")),
                (NEW_PROFILES, ("legacyF16ToF32", "fptosi", "sitofp", "uitofp")),
                # The review program has no conversion op, so it checks for
                # the max/min key comparison and the ldexp delta extension.
                (EXTRA_PROFILES, ("icmp sgt i32", "icmp slt i32", "ashr i32"))):
            code = ir_program(profiles)
            result = fixture.dump(compute_dumper, work, code, "profiles")
            assert result.returncode == 0, result.stderr
            ir = result.stdout
            for needle in needles:
                assert needle in ir, (needle, ir)
            assert ir.count("rawBufferStore.i32") >= len(profiles), ir.count("rawBufferStore.i32")

            for item in profiles:
                graphics = work / (item["name"] + ".dxbc")
                graphics.write_bytes(patched_pixel(prefix=sdwa_instruction(item)))
                result = subprocess.run([pixel_dumper, graphics], capture_output=True, text=True)
                assert result.returncode != 0 and SDWA_REFUSAL in result.stderr, (
                    item["name"], result.returncode, result.stderr)
        for index, (instruction, why) in enumerate(refusal_cases()):
            result = fixture.dump(compute_dumper, work, refused_program(instruction), f"refused-{index}")
            assert result.returncode != 0 and why in result.stderr, (why, result.returncode, result.stderr)
    print(f"direct-compute SDWA IR: {sum(len(p) for p in ALL_PROGRAMS)} profiles admitted; "
          f"{len(refusal_cases())} malformed/unsupported controls and all graphics profiles refused")


def compile_request(compiler, sdk, work, root, code, label):
    marker = request(work, root, code)
    output = work / (label + ".cso")
    result = subprocess.run([compiler, sdk, work / "cache", "gfx1013-direct-cs@0", marker, output],
                            capture_output=True, text=True)
    return result, output


def make_root_signature(work, sdk):
    source, root = work / "root.hlsl", work / "root.bin"
    source.write_text('#define SIG "DescriptorTable(UAV(u0,numDescriptors=8))"')
    subprocess.run([Path(sdk) / "dxc.exe", "-T", "rootsig_1_1", "-E", "SIG", "-Fo", root, source],
                   check=True)
    return root.read_bytes()


def run_dxil(compiler, sdk):
    with tempfile.TemporaryDirectory(prefix="x2w_sdwa_profiles_dxil_") as tmp:
        work = Path(tmp)
        root = make_root_signature(work, sdk)
        for index, profiles in enumerate(ALL_PROGRAMS):
            label = ("profiles", "profiles-f16", "profiles-review")[index]
            result, output = compile_request(compiler, sdk, work, root, program(profiles), label)
            assert result.returncode == 0 and output.is_file(), (result.stdout, result.stderr)
            if index == 0:
                dump = subprocess.run([Path(sdk) / "dxc.exe", "-dumpbin", output],
                                      capture_output=True, text=True, check=True).stdout
                for needle in ("dx.op.unaryBits.i32", "dx.op.unary.f32", "fmul"):
                    assert needle in dump, (needle, dump)
        for index, (instruction, why) in enumerate(refusal_cases()):
            result, output = compile_request(
                compiler, sdk, work, root, refused_program(instruction), f"refused-{index}")
            assert result.returncode != 0 and why in result.stderr, (why, result.stdout, result.stderr)
            assert not output.exists(), output
    print(f"direct-compute SDWA DXIL: {sum(len(p) for p in ALL_PROGRAMS)} profiles compiled; "
          f"{len(refusal_cases())} invalid/unsupported controls rejected")
    return 0


def same_result(got, want, item):
    if item["name"] in ("v_sin_f32", "v_cos_f32", "v_mul_legacy_f32"):
        return math.isclose(fvalue(got), fvalue(want), rel_tol=0.0, abs_tol=2e-6)
    return got == want


def run_hardware(replay, sdk):
    with tempfile.TemporaryDirectory(prefix="x2w_sdwa_profiles_gpu_") as tmp:
        work = Path(tmp)
        root = make_root_signature(work, sdk)
        total = 0
        for index, profiles in enumerate(ALL_PROGRAMS):
            code = program(profiles)
            marker = request(work, root, code)
            output = work / f"readback-{index}.bin"
            result = subprocess.run([replay, sdk, marker, work / "cache", "0", output, "--direct"])
            if result.returncode == 77:
                return 77
            result.check_returncode()
            actual = struct.unpack(f"<{OUTPUT_WORDS}I", output.read_bytes())
            wanted = [fixture.SENTINEL] * OUTPUT_WORDS
            expected_by_index = {}
            for lane in range(64):
                base = 8 + lane * ROW_WORDS
                for slot, item in enumerate(profiles):
                    wanted[base + slot] = expected(item)
                    expected_by_index[base + slot] = (wanted[base + slot], item)
            mismatches = []
            for index_in_readback, (got, want) in enumerate(zip(actual, wanted)):
                if got != want and not (
                        index_in_readback in expected_by_index
                        and same_result(got, *expected_by_index[index_in_readback])):
                    mismatches.append((index_in_readback, got, want))
            assert not mismatches, [(i, hex(g), hex(w)) for i, g, w in mismatches[:8]]
            total += len(profiles)
    print(f"direct-compute SDWA hardware: {total} results and all guards matched")
    return 0


def main(argv):
    mode = argv[0]
    if mode == "ir" and len(argv) == 3:
        run_ir(argv[1], argv[2])
        return 0
    if mode == "dxil" and len(argv) == 3:
        return run_dxil(argv[1], argv[2])
    if mode == "hardware" and len(argv) == 3:
        return run_hardware(argv[1], argv[2])
    raise SystemExit("usage: native_sdwa_profiles_check.py ir COMPUTE_DUMPER PIXEL_DUMPER | "
                     "dxil COMPILE_DXIL SDK_BIN | hardware STORE_REPLAY SDK_BIN")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
