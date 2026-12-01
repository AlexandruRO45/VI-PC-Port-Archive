#!/usr/bin/env python3
"""Unit and mutation tests for x2w::decode_local_data and
x2w::expand_gfx1013_compute (Refs #1149).

src/gfx1013_compute_ir.cpp decodes local DS instructions into a
LocalDataAccess (RMW atomics, sub-DWORD reads/writes, b64/b96/b128
and read2/write2 pairs with exact byte_offset/data_register values)
and expands #pragma x2w_lds / #pragma x2w_vop2 lines in HLSL text
into the lowered form (halfword odd-address skip guards, d16/d16_hi
bitfields preserving the rest of dst, VOP2 literal and inline
constants, all 7 VOP2 opcodes). Unlike the D3D12 checks, this one is
portable C++17 (tests/gfx1013_compute_ir_check.cpp plus
src/gfx1013_compute_ir.cpp only), so this no-arg check (Linux CI)
does more than audit the contract: it compiles and runs the real
C++ check with g++ -std=c++17, and it compiles each of the five
CMake mutation copies the same way and runs its control case,
which must fail. It also runs a mutation audit on a Python
transliteration of the decoder and the expander: every case must
match its expectation under the correct model, and each of the 8
targeted mutations must be killed by its designated control case
(5 are the CMake controls; 3 more pin guards the fragment does not
mutate).

Two cases pin their clause alone, so the matching mutant is
killable at all. refuse_read_b64_dst_overflow uses dst 255 with
count 2: without the >256 check the read is accepted, so only the
dropped clause refuses it. expand_vop2_inline_negative uses
src0 193 and 208: without the 192u - src0 mapping the literals
come out as 1u and 16u instead of the two's-complement patterns
4294967295u and 4294967280u.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/gfx1013_compute_ir_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^gfx1013_compute_ir' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "gfx1013_compute_ir.cpp"
CPP = ROOT / "tests" / "gfx1013_compute_ir_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "gfx1013_compute_ir.cmake"
DOC = ROOT / "docs" / "experiments" / "gfx1013-compute-ir.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "gfx1013_compute_ir.txt"


def ds(op, offset):
    return 0xD8000000 | (op << 18) | offset


def ops(addr, data0, data1, dst):
    return (dst << 24) | (data1 << 16) | (data0 << 8) | addr


def vop2(opcode, dst, src1, src0):
    return (opcode << 25) | (dst << 17) | (src1 << 9) | src0


def hex8(word, upper=False):
    return f"{word:08{'X' if upper else 'x'}}"


def lds(op, offset, addr, data0, data1, dst, upper=False):
    return "#pragma x2w_lds " + hex8(ds(op, offset), upper) + " " + hex8(
        ops(addr, data0, data1, dst), upper)


def vop2_line(opcode, dst, src1, src0, literal=None, upper=False):
    line = "#pragma x2w_vop2 " + hex8(vop2(opcode, dst, src1, src0), upper)
    if literal is not None:
        line += " " + hex8(literal, upper)
    return line


def exp(**kw):
    base = {"atomic_ir": None, "atomic_hlsl": None, "subtract": False,
            "compare_exchange": False, "read": False, "count": 1,
            "pair_words": 0, "stride64": False, "return_old": False,
            "store_bits": 0, "read_bits": 0, "read_signed": False,
            "read_d16": False, "read_destination_shift": 0}
    base.update(kw)
    return base


# name: (op, offset, addr, data0, data1, dst, expected fields,
#        byte offsets or None, data registers or None).
DECODE = {
    "valid_atomic_add": (0x00, 0x10, 5, 10, 0, 0, exp(atomic_ir="add", atomic_hlsl="Add"), None, None),
    "valid_atomic_add_return_old": (0x20, 0x10, 5, 10, 0, 12, exp(atomic_ir="add", atomic_hlsl="Add", return_old=True), None, None),
    "valid_atomic_sub": (0x01, 0x10, 5, 10, 0, 0, exp(atomic_ir="add", atomic_hlsl="Add", subtract=True), None, None),
    "valid_atomic_sub_return_old": (0x21, 0x10, 5, 10, 0, 12, exp(atomic_ir="add", atomic_hlsl="Add", subtract=True, return_old=True), None, None),
    "valid_atomic_umin": (0x07, 0x10, 5, 10, 0, 0, exp(atomic_ir="umin", atomic_hlsl="Min"), None, None),
    "valid_atomic_umin_return_old": (0x27, 0x10, 5, 10, 0, 12, exp(atomic_ir="umin", atomic_hlsl="Min", return_old=True), None, None),
    "valid_atomic_umax": (0x08, 0x10, 5, 10, 0, 0, exp(atomic_ir="umax", atomic_hlsl="Max"), None, None),
    "valid_atomic_umax_return_old": (0x28, 0x10, 5, 10, 0, 12, exp(atomic_ir="umax", atomic_hlsl="Max", return_old=True), None, None),
    "valid_atomic_and": (0x09, 0x10, 5, 10, 0, 0, exp(atomic_ir="and", atomic_hlsl="And"), None, None),
    "valid_atomic_and_return_old": (0x29, 0x10, 5, 10, 0, 12, exp(atomic_ir="and", atomic_hlsl="And", return_old=True), None, None),
    "valid_atomic_or": (0x0A, 0x10, 5, 10, 0, 0, exp(atomic_ir="or", atomic_hlsl="Or"), None, None),
    "valid_atomic_or_return_old": (0x2A, 0x10, 5, 10, 0, 12, exp(atomic_ir="or", atomic_hlsl="Or", return_old=True), None, None),
    "valid_atomic_xor": (0x0B, 0x10, 5, 10, 0, 0, exp(atomic_ir="xor", atomic_hlsl="Xor"), None, None),
    "valid_atomic_xor_return_old": (0x2B, 0x10, 5, 10, 0, 12, exp(atomic_ir="xor", atomic_hlsl="Xor", return_old=True), None, None),
    "valid_atomic_xchg": (0x2D, 0x10, 5, 10, 0, 12, exp(atomic_ir="xchg", atomic_hlsl="Exchange", return_old=True), None, None),
    "valid_atomic_cmp_xchg": (0x30, 0x10, 5, 10, 11, 12, exp(compare_exchange=True, return_old=True), None, None),
    "valid_read_b32": (0x36, 0x10, 5, 0, 0, 10, exp(read=True), None, None),
    "valid_read_i8": (0x39, 0x10, 5, 0, 0, 10, exp(read=True, read_bits=8, read_signed=True), None, None),
    "valid_read_u8": (0x3A, 0x10, 5, 0, 0, 10, exp(read=True, read_bits=8), None, None),
    "valid_read_i16": (0x3B, 0x10, 5, 0, 0, 10, exp(read=True, read_bits=16, read_signed=True), None, None),
    "valid_read_u16": (0x3C, 0x10, 5, 0, 0, 10, exp(read=True, read_bits=16), None, None),
    "valid_read_u16_d16": (0xA6, 0x10, 5, 0, 0, 10, exp(read=True, read_bits=16, read_d16=True), None, None),
    "valid_read_u16_d16_hi": (0xA7, 0x10, 5, 0, 0, 10, exp(read=True, read_bits=16, read_d16=True, read_destination_shift=16), None, None),
    "valid_read_b64": (0x76, 0x10, 5, 0, 0, 10, exp(read=True, count=2), None, None),
    "valid_read_b96": (0xFE, 0x10, 5, 0, 0, 10, exp(read=True, count=3), None, None),
    "valid_read_b128": (0xFF, 0x10, 5, 0, 0, 10, exp(read=True, count=4), None, None),
    "valid_write_b32": (0x0D, 0x10, 5, 10, 0, 0, exp(), None, None),
    "valid_write_b8": (0x1E, 0x10, 5, 10, 0, 0, exp(store_bits=8), None, None),
    "valid_write_b16": (0x1F, 0x10, 5, 10, 0, 0, exp(store_bits=16), None, None),
    "valid_write_b64": (0x4D, 0x10, 5, 10, 0, 0, exp(count=2), None, None),
    "valid_write_b96": (0xDE, 0x10, 5, 10, 0, 0, exp(count=3), None, None),
    "valid_write_b128": (0xDF, 0x10, 5, 10, 0, 0, exp(count=4), None, None),
    "valid_write2_pair1": (0x0E, 0x0302, 5, 10, 11, 0, exp(pair_words=1, count=2), [8, 12], [10, 11]),
    "valid_write2_pair1_stride64": (0x0F, 0x0302, 5, 10, 11, 0, exp(pair_words=1, count=2, stride64=True), [512, 768], [10, 11]),
    "valid_read2_pair1": (0x37, 0x0302, 5, 0, 0, 10, exp(pair_words=1, count=2, read=True), [8, 12], [0, 0]),
    "valid_read2_pair1_stride64": (0x38, 0x0302, 5, 0, 0, 10, exp(pair_words=1, count=2, read=True, stride64=True), [512, 768], [0, 0]),
    "valid_write2_pair2": (0x4E, 0x0201, 5, 10, 20, 0, exp(pair_words=2, count=4), [8, 12, 16, 20], [10, 11, 20, 21]),
    "valid_write2_pair2_stride64": (0x4F, 0x0201, 5, 10, 20, 0, exp(pair_words=2, count=4, stride64=True), [512, 516, 1024, 1028], [10, 11, 20, 21]),
    "valid_read2_pair2": (0x77, 0x0201, 5, 0, 0, 10, exp(pair_words=2, count=4, read=True), [8, 12, 16, 20], [0, 1, 0, 1]),
    "valid_read2_pair2_stride64": (0x78, 0x0201, 5, 0, 0, 10, exp(pair_words=2, count=4, read=True, stride64=True), [512, 516, 1024, 1028], [0, 1, 0, 1]),
}

# name: (instruction word, operands, expected refusal substring).
DECODE_REFUSALS = {
    "refuse_gds_bit_set": (0xD8020000 | (0x36 << 18) | 0x10, ops(5, 0, 0, 10),
                           "expected a local DS instruction with GDS clear"),
    "refuse_bad_mask": (0xD4000000 | (0x36 << 18) | 0x10, ops(5, 0, 0, 10),
                        "expected a local DS instruction with GDS clear"),
    "refuse_unsupported_opcode_3e": (ds(0x3E, 0x10), ops(5, 0, 0, 10),
                                     "unsupported local DS opcode 62"),
    "refuse_read_b64_dst_overflow": (ds(0x76, 0x10), ops(5, 0, 0, 255),
                                     "invalid local DS register tuple"),
    "refuse_read_nonzero_data0": (ds(0x36, 0x10), ops(5, 1, 0, 10),
                                  "invalid local DS register tuple"),
    "refuse_read_nonzero_data1": (ds(0x36, 0x10), ops(5, 0, 1, 10),
                                  "invalid local DS register tuple"),
    "refuse_write_unexpected_dst": (ds(0x0D, 0x10), ops(5, 10, 0, 5),
                                    "invalid local DS register tuple"),
    "refuse_atomic_unexpected_dst": (ds(0x00, 0x10), ops(5, 10, 0, 5),
                                     "invalid local DS register tuple"),
    "refuse_write_unexpected_data1": (ds(0x0D, 0x10), ops(5, 10, 7, 0),
                                      "invalid local DS register tuple"),
    "refuse_write_b64_data0_overflow": (ds(0x4D, 0x10), ops(5, 255, 0, 0),
                                        "invalid local DS register tuple"),
    "refuse_write2_pair2_data1_overflow": (ds(0x4E, 0x10), ops(5, 10, 255, 0),
                                           "invalid local DS register tuple"),
}

READ_B32_EXPANDED = "if (exec & 1u) { uint ds_addr = v5; v10 = lds[(ds_addr + 16u) >> 2]; }"

# name: list of checks ("exact", input, expected) / ("contains", input,
# needle) / ("not_contains", input, needle) / ("refusal", input, substring).
EXPAND = {
    "expand_lds_lowercase": [("exact", lds(0x36, 0x10, 5, 0, 0, 10), READ_B32_EXPANDED)],
    "expand_lds_uppercase": [("exact", lds(0x36, 0x10, 5, 0, 0, 10, upper=True), READ_B32_EXPANDED)],
    "expand_lds_crlf_no_trailing_newline": [
        ("exact", lds(0x36, 0x10, 5, 0, 0, 10) + "\r\nplain\r\nlast",
         READ_B32_EXPANDED + "\nplain\r\nlast")],
    "expand_store_b16_odd_guard": [
        ("contains", lds(0x1F, 0, 5, 10, 0, 0), "if ((ds_addr & 1u) == 0u) { "),
        ("contains", lds(0x1F, 0, 5, 10, 0, 0), "(v10 & 65535u) << shift")],
    "expand_store_b8_no_guard": [
        ("not_contains", lds(0x1E, 0, 5, 10, 0, 0), "if ((ds_addr & 1u) == 0u) { "),
        ("contains", lds(0x1E, 0, 5, 10, 0, 0), "(v10 & 255u) << shift")],
    "expand_read_u16_odd_guard": [
        ("contains", lds(0x3C, 0, 5, 0, 0, 10), "if ((ds_addr & 1u) == 0u) { "),
        ("contains", lds(0x3C, 0, 5, 0, 0, 10), "field &= 65535u; "),
        ("contains", lds(0x3C, 0, 5, 0, 0, 10), "v10 = field; ")],
    "expand_read_i8_sign_extend": [
        ("contains", lds(0x39, 0, 5, 0, 0, 10), "field = asuint(asint(field << 24u) >> 24u); ")],
    "expand_read_u16_d16": [
        ("contains", lds(0xA6, 0, 5, 0, 0, 10), "v10 = (v10 & 4294901760u) | (field << 0u); ")],
    "expand_read_u16_d16_hi": [
        ("contains", lds(0xA7, 0, 5, 0, 0, 10), "v10 = (v10 & 65535u) | (field << 16u); ")],
    "expand_vop2_8digit": [
        ("exact", vop2_line(3, 5, 7, 256 + 2),
         "if (exec & 1u) v5 = asuint(asfloat(v2) + asfloat(v7));")],
    "expand_vop2_literal": [
        ("exact", vop2_line(3, 5, 7, 255, 0x3F800000),
         "if (exec & 1u) v5 = asuint(asfloat(1065353216u) + asfloat(v7));")],
    "expand_vop2_literal_uppercase": [
        ("exact", vop2_line(3, 5, 7, 255, 0x3F800000, upper=True),
         "if (exec & 1u) v5 = asuint(asfloat(1065353216u) + asfloat(v7));")],
    "expand_vop2_inline_constants": [
        ("exact", vop2_line(3, 5, 7, 128) + "\n" + vop2_line(3, 5, 7, 192),
         "if (exec & 1u) v5 = asuint(asfloat(0u) + asfloat(v7));\n"
         "if (exec & 1u) v5 = asuint(asfloat(64u) + asfloat(v7));")],
    "expand_vop2_inline_negative": [
        ("exact", vop2_line(3, 5, 7, 193) + "\n" + vop2_line(3, 5, 7, 208),
         "if (exec & 1u) v5 = asuint(asfloat(4294967295u) + asfloat(v7));\n"
         "if (exec & 1u) v5 = asuint(asfloat(4294967280u) + asfloat(v7));")],
    "expand_vop2_opcodes": [
        ("exact", "\n".join(vop2_line(op, 5, 7, 256 + 2) for op in (3, 4, 5, 8, 11, 26, 37)),
         "if (exec & 1u) v5 = asuint(asfloat(v2) + asfloat(v7));\n"
         "if (exec & 1u) v5 = asuint(asfloat(v2) - asfloat(v7));\n"
         "if (exec & 1u) v5 = asuint(asfloat(v7) - asfloat(v2));\n"
         "if (exec & 1u) v5 = asuint(asfloat(v2) * asfloat(v7));\n"
         "if (exec & 1u) v5 = (v2 & 0xffffffu) * (v7 & 0xffffffu);\n"
         "if (exec & 1u) v5 = v7 << (v2 & 31u);\n"
         "if (exec & 1u) v5 = v2 + v7;")],
    "expand_vop2_leading_space": [
        ("exact", "  " + vop2_line(3, 5, 7, 256 + 2),
         "if (exec & 1u) v5 = asuint(asfloat(v2) + asfloat(v7));")],
    "expand_atomic_add_return_old": [
        ("exact", lds(0x20, 0x10, 5, 10, 0, 12),
         "if (exec & 1u) { uint ds_addr = v5; InterlockedAdd(lds[(ds_addr + 16u) >> 2], v10, v12); }")],
    "expand_cmp_xchg": [
        ("exact", lds(0x30, 0x10, 5, 10, 11, 12),
         "if (exec & 1u) { uint ds_addr = v5; InterlockedCompareExchange(lds[(ds_addr + 16u) >> 2], v10, v11, v12); }")],
    "expand_write2_pair1": [
        ("exact", lds(0x0E, 0x0302, 5, 10, 11, 0),
         "if (exec & 1u) { uint ds_addr = v5; lds[(ds_addr + 8u) >> 2] = v10; lds[(ds_addr + 12u) >> 2] = v11; }")],
    "expand_passthrough": [("exact", "plain line\nsecond line", "plain line\nsecond line")],
    "refuse_unknown_pragma": [("refusal", "#pragma x2w_foo 12345678", "unknown native compute pragma")],
    "refuse_lds_bad_length": [("refusal", "#pragma x2w_lds d8d80010", "invalid native compute instruction length")],
    "refuse_vop2_bad_length": [("refusal", "#pragma x2w_vop2 060a0f021", "invalid native compute instruction length")],
    "refuse_vop2_bad_separator": [("refusal", "#pragma x2w_vop2 060a0f02x3f800000", "invalid native compute instruction length")],
    "refuse_invalid_compute_word_vop2": [("refusal", "#pragma x2w_vop2 zzzzzzzz", "invalid compute word")],
    "refuse_invalid_compute_word_lds": [("refusal", "#pragma x2w_lds zzzzzzzz 0a000005", "invalid compute word")],
    "refuse_vop2_literal_missing": [
        ("refusal", vop2_line(3, 5, 7, 255), "invalid VOP2 word or literal length")],
    "refuse_vop2_literal_unexpected": [
        ("refusal", vop2_line(3, 5, 7, 256 + 2, 0x3F800000), "invalid VOP2 word or literal length")],
    "refuse_vop2_word31": [
        ("refusal", vop2_line(3, 5, 7, 256 + 2)[:-8] + hex8(vop2(3, 5, 7, 256 + 2) | 0x80000000),
         "invalid VOP2 word or literal length")],
    "refuse_vop2_source_zero": [
        ("refusal", vop2_line(3, 5, 7, 0), "unsupported VOP2 source")],
    "refuse_vop2_source_209": [
        ("refusal", vop2_line(3, 5, 7, 209), "unsupported VOP2 source")],
    "refuse_vop2_unsupported_opcode": [
        ("refusal", vop2_line(0, 5, 7, 256 + 2), "unsupported VOP2 opcode")],
}

CASES = list(DECODE) + list(DECODE_REFUSALS) + list(EXPAND)

# name: (source anchor, replacement, control case, model flags to drop).
# Each anchor must occur exactly once in gfx1013_compute_ir.cpp, and
# the fragment must apply exactly this replacement for the first five.
# The last three are model-only mutations pinning guards the fragment
# does not mutate.
MUTATIONS = [
    ("gds_mask", "if ((instruction & 0xfc030000u) != 0xd8000000u)", "if (false)",
     "refuse_gds_bit_set", {"gds_check": False}),
    ("unsupported_opcode", 'throw UnsupportedComputeShader("unsupported local DS opcode " + std::to_string(op));',
     "break;", "refuse_unsupported_opcode_3e", {"opcode_check": False}),
    ("register_tuple", "dst + access.count > 256", "dst + access.count > 257",
     "refuse_read_b64_dst_overflow", {"tuple_check": False}),
    ("vop2_opcode", 'throw std::runtime_error("unsupported VOP2 opcode");', 'expr = "0u";',
     "refuse_vop2_unsupported_opcode", {"vop2_opcode_check": False}),
    ("inline_negative", "192u - src0", "src0 - 192u",
     "expand_vop2_inline_negative", {"inline_neg_check": False}),
    ("literal_length", "(src0 == 255) != literal.has_value()", "false",
     "refuse_vop2_literal_missing", {"literal_check": False}),
    ("vop2_source", 'throw std::runtime_error("unsupported VOP2 source");', 'a = "0u";',
     "refuse_vop2_source_zero", {"vop2_source_check": False}),
    ("unknown_pragma", 'throw std::runtime_error("unknown native compute pragma");',
     "output.append(line);", "refuse_unknown_pragma", {"unknown_pragma_check": False}),
]

CMAKE_MUTATIONS = MUTATIONS[:5]

MUTANT_TARGETS = (
    "gfx1013_compute_ir_gds_mask_mut",
    "gfx1013_compute_ir_unsupported_opcode_mut",
    "gfx1013_compute_ir_register_tuple_mut",
    "gfx1013_compute_ir_vop2_opcode_mut",
    "gfx1013_compute_ir_inline_negative_mut",
)

# Built from fragments so no drive-letter or Unix home path literal appears
# in this file.
_USER_PATH = re.compile("".join(
    (r"[A-Za-z]:", r"[/\\]", "Us", "ers", r"[/\\]", "|", "/", "ho", "me", r"/")))

DEFAULT_FLAGS = {"gds_check": True, "opcode_check": True, "tuple_check": True,
                 "vop2_opcode_check": True, "inline_neg_check": True,
                 "literal_check": True, "vop2_source_check": True,
                 "unknown_pragma_check": True}


def byte_offset(access, element):
    if not access["pair_words"]:
        return access["offset"] + 4 * element
    encoded = (access["offset"] >> (8 * (element // access["pair_words"]))) & 255
    return 4 * (encoded * access["pair_words"] * (64 if access["stride64"] else 1)
                + element % access["pair_words"])


def data_register(access, element):
    if access["pair_words"] and element >= access["pair_words"]:
        return access["data1"] + element - access["pair_words"]
    return access["data0"] + element


def decode(instruction, operands, flags=None):
    """Transliteration of x2w::decode_local_data."""
    flags = {**DEFAULT_FLAGS, **(flags or {})}
    if flags["gds_check"] and (instruction & 0xFC030000) != 0xD8000000:
        raise RuntimeError("expected a local DS instruction with GDS clear")
    op = (instruction >> 18) & 255
    offset = instruction & 65535
    access = {"offset": offset, "address": operands & 255,
              "data0": (operands >> 8) & 255, "data1": (operands >> 16) & 255,
              "destination": operands >> 24, "count": 1, "pair_words": 0,
              "read": False, "stride64": False, "return_old": False,
              "atomic_ir": None, "atomic_hlsl": None, "subtract": False,
              "compare_exchange": False, "store_bits": 0, "read_bits": 0,
              "read_destination_shift": 0, "read_signed": False, "read_d16": False}
    if op in (0x00, 0x20, 0x01, 0x21):
        access["atomic_ir"] = "add"
        access["atomic_hlsl"] = "Add"
        access["subtract"] = (op & 1) != 0
    elif op in (0x07, 0x27):
        access["atomic_ir"] = "umin"
        access["atomic_hlsl"] = "Min"
    elif op in (0x08, 0x28):
        access["atomic_ir"] = "umax"
        access["atomic_hlsl"] = "Max"
    elif op in (0x09, 0x29):
        access["atomic_ir"] = "and"
        access["atomic_hlsl"] = "And"
    elif op in (0x0A, 0x2A):
        access["atomic_ir"] = "or"
        access["atomic_hlsl"] = "Or"
    elif op in (0x0B, 0x2B):
        access["atomic_ir"] = "xor"
        access["atomic_hlsl"] = "Xor"
    elif op == 0x2D:
        access["atomic_ir"] = "xchg"
        access["atomic_hlsl"] = "Exchange"
    elif op == 0x30:
        access["compare_exchange"] = True
    elif op == 0x36:
        access["read"] = True
    elif op in (0x39, 0x3A, 0x3B, 0x3C):
        access["read"] = True
        access["read_bits"] = 8 if op <= 0x3A else 16
        access["read_signed"] = (op & 1) != 0
    elif op in (0xA6, 0xA7):
        access["read"] = True
        access["read_bits"] = 16
        access["read_d16"] = True
        access["read_destination_shift"] = 16 if op == 0xA7 else 0
    elif op == 0x76:
        access["read"] = True
        access["count"] = 2
    elif op == 0xFE:
        access["read"] = True
        access["count"] = 3
    elif op == 0xFF:
        access["read"] = True
        access["count"] = 4
    elif op == 0x0D:
        pass
    elif op == 0x1E:
        access["store_bits"] = 8
    elif op == 0x1F:
        access["store_bits"] = 16
    elif op == 0x4D:
        access["count"] = 2
    elif op == 0xDE:
        access["count"] = 3
    elif op == 0xDF:
        access["count"] = 4
    elif op in (0x0E, 0x0F, 0x37, 0x38, 0x4E, 0x4F, 0x77, 0x78):
        access["pair_words"] = 2 if op >= 0x40 else 1
        access["count"] = 2 * access["pair_words"]
        access["read"] = (op & 0x3F) >= 0x37
        access["stride64"] = (op & 0x3F) in (0x0F, 0x38)
    else:
        if flags["opcode_check"]:
            raise RuntimeError(f"unsupported local DS opcode {op}")
    access["return_old"] = access["compare_exchange"] or bool(access["atomic_ir"] and op >= 0x20)
    first_width = access["pair_words"] if access["pair_words"] else access["count"]
    bound = 257 if not flags["tuple_check"] else 256
    if access["read"]:
        bad = (access["data0"] or access["data1"]
               or access["destination"] + access["count"] > bound)
    else:
        bad = ((not access["return_old"] and access["destination"])
               or (not access["compare_exchange"] and not access["pair_words"] and access["data1"])
               or access["data0"] + first_width > 256
               or access["data1"] + access["pair_words"] > 256)
    if bad:
        raise RuntimeError("invalid local DS register tuple")
    return access


def lower_lds(instruction, operands, flags=None):
    """Transliteration of lower_lds() in gfx1013_compute_ir.cpp."""
    access = decode(instruction, operands, flags)
    out = f"if (exec & 1u) {{ uint ds_addr = v{access['address']}; "
    if access["store_bits"]:
        mask = f"{(1 << access['store_bits']) - 1}u"
        out += f"ds_addr += {access['offset']}u; "
        if access["store_bits"] == 16:
            out += "if ((ds_addr & 1u) == 0u) { "
        out += (f"uint shift = (ds_addr & 3u) << 3u; "
                f"uint clear_mask = ~({mask} << shift); "
                f"uint insert_bits = (v{access['data0']} & {mask}) << shift; "
                f"uint word_index = ds_addr >> 2u; "
                f"uint observed = lds[word_index]; uint old_word; "
                f"[allow_uav_condition] do {{ old_word = observed; "
                f"uint replacement = (old_word & clear_mask) | insert_bits; "
                f"InterlockedCompareExchange(lds[word_index], old_word, replacement, observed); "
                f"}} while (observed != old_word); ")
        if access["store_bits"] == 16:
            out += "} "
        return out + "}"
    if access["read_bits"]:
        out += f"ds_addr += {access['offset']}u; "
        if access["read_bits"] == 16:
            out += "if ((ds_addr & 1u) == 0u) { "
        out += "uint field = lds[ds_addr >> 2u] >> ((ds_addr & 3u) << 3u); "
        mask = (1 << access["read_bits"]) - 1
        shift = f"{32 - access['read_bits']}u"
        dst = f"v{access['destination']}"
        if access["read_signed"]:
            out += f"field = asuint(asint(field << {shift}) >> {shift}); "
        else:
            out += f"field &= {mask}u; "
        if access["read_d16"]:
            bit = access["read_destination_shift"]
            out += (f"{dst} = ({dst} & {~(mask << bit) & 0xFFFFFFFF}u) | "
                    f"(field << {bit}u); ")
        else:
            out += f"{dst} = field; "
        if access["read_bits"] == 16:
            out += "} "
        return out + "}"
    for i in range(access["count"]):
        location = f"lds[(ds_addr + {byte_offset(access, i)}u) >> 2]"
        reg = f"v{access['destination'] + i if access['read'] else data_register(access, i)}"
        if access["compare_exchange"]:
            out += (f"InterlockedCompareExchange({location}, {reg}, "
                    f"v{access['data1']}, v{access['destination']}); ")
        elif access["atomic_ir"]:
            value = f"(0u - {reg})" if access["subtract"] else reg
            out += f"Interlocked{access['atomic_hlsl']}({location}, {value}"
            if access["return_old"]:
                out += f", v{access['destination']}"
            out += "); "
        else:
            out += f"{reg} = {location}; " if access["read"] else f"{location} = {reg}; "
    return out + "}"


def lower_vop2(word, literal, flags=None):
    """Transliteration of lower_vop2() in gfx1013_compute_ir.cpp."""
    flags = {**DEFAULT_FLAGS, **(flags or {})}
    src0 = word & 511
    if flags["literal_check"] and ((word >> 31) or (src0 == 255) != (literal is not None)):
        raise RuntimeError("invalid VOP2 word or literal length")
    if src0 >= 256:
        a = f"v{src0 - 256}"
    elif literal is not None:
        a = f"{literal}u"
    elif 128 <= src0 <= 192:
        a = f"{src0 - 128}u"
    elif 193 <= src0 <= 208:
        a = f"{(192 - src0) & 0xFFFFFFFF if flags['inline_neg_check'] else src0 - 192}u"
    elif flags["vop2_source_check"]:
        raise RuntimeError("unsupported VOP2 source")
    else:
        a = "0u"
    b = f"v{(word >> 9) & 255}"
    dst = f"v{(word >> 17) & 255}"
    opcode = word >> 25
    if opcode == 3:
        expr = f"asuint(asfloat({a}) + asfloat({b}))"
    elif opcode == 4:
        expr = f"asuint(asfloat({a}) - asfloat({b}))"
    elif opcode == 5:
        expr = f"asuint(asfloat({b}) - asfloat({a}))"
    elif opcode == 8:
        expr = f"asuint(asfloat({a}) * asfloat({b}))"
    elif opcode == 11:
        expr = f"({a} & 0xffffffu) * ({b} & 0xffffffu)"
    elif opcode == 26:
        expr = f"{b} << ({a} & 31u)"
    elif opcode == 37:
        expr = f"{a} + {b}"
    elif flags["vop2_opcode_check"]:
        raise RuntimeError("unsupported VOP2 opcode")
    else:
        expr = "0u"
    return f"if (exec & 1u) {dst} = {expr};"


_HEX = re.compile(r"^[0-9a-fA-F]+$")


def parse_word(token):
    if not _HEX.match(token):
        raise RuntimeError("invalid compute word")
    return int(token, 16)


def expand(source, flags=None):
    """Transliteration of x2w::expand_gfx1013_compute."""
    flags = {**DEFAULT_FLAGS, **(flags or {})}
    output = ""
    pos = 0
    while pos < len(source):
        end = source.find("\n", pos)
        if end == -1:
            end = len(source)
        line = source[pos:end]
        first = next((i for i, c in enumerate(line) if c not in " \t"), None)
        trimmed = "" if first is None else line[first:]
        is_ds = trimmed.startswith("#pragma x2w_lds ")
        if is_ds or trimmed.startswith("#pragma x2w_vop2 "):
            # "#pragma x2w_lds " is 16 characters, "#pragma x2w_vop2 " 17.
            args = trimmed[16:] if is_ds else trimmed[17:]
            if args.endswith("\r"):
                args = args[:-1]
            if (len(args) != 17 or args[8] != " ") and (is_ds or len(args) != 8):
                raise RuntimeError("invalid native compute instruction length")
            instruction = parse_word(args[0:8])
            second = parse_word(args[9:17]) if len(args) == 17 else None
            output += lower_lds(instruction, second, flags) if is_ds else lower_vop2(
                instruction, second, flags)
        else:
            if trimmed.startswith("#pragma x2w_"):
                if flags["unknown_pragma_check"]:
                    raise RuntimeError("unknown native compute pragma")
                output += line
            output += line
        if end < len(source):
            output += "\n"
        pos = end + 1
    return output


def decode_outcome(name, flags=None):
    """(is_valid, access_or_None, message_or_None) for a decode case."""
    if name in DECODE:
        op, offset, addr, data0, data1, dst, _expected, _o, _r = DECODE[name]
        try:
            return True, decode(ds(op, offset), ops(addr, data0, data1, dst), flags), None
        except RuntimeError as error:
            return False, None, str(error)
    instruction, operands, _expected = DECODE_REFUSALS[name]
    try:
        return True, decode(instruction, operands, flags), None
    except RuntimeError as error:
        return False, None, str(error)


def expand_outcome(name, flags=None):
    """(is_valid, output_or_None, message_or_None) for an expand case."""
    checks = EXPAND[name]
    # Every check in one case shares the same input; run the first.
    text = checks[0][1]
    try:
        return True, expand(text, flags), None
    except RuntimeError as error:
        return False, None, str(error)


def run_cpp(binary, args):
    result = subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=60)
    return result


def main():
    errors = []
    source = SOURCE.read_text(encoding="utf-8")
    cpp = CPP.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    if len(CASES) != 83 or len(set(CASES)) != 83:
        errors.append(f"expected 83 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The source keeps the contract the C++ check relies on.
    for needle in ("(instruction & 0xfc030000u) != 0xd8000000u",
                   "expected a local DS instruction with GDS clear",
                   "unsupported local DS opcode ", "invalid local DS register tuple",
                   "unknown native compute pragma", "invalid native compute instruction length",
                   "invalid compute word", "invalid VOP2 word or literal length",
                   "unsupported VOP2 source", "unsupported VOP2 opcode",
                   "192u - src0", "if ((ds_addr & 1u) == 0u)",
                   "read_destination_shift", "byte_offset", "data_register",
                   "pair_words", "stride64", "return_old", "compare_exchange",
                   "0xfc030000", "0xd8000000"):
        if needle not in source:
            errors.append(f"src/gfx1013_compute_ir.cpp lost contract line {needle!r}")

    # The C++ check calls both functions directly and fails loudly.
    for needle in ('#include "gfx1013_compute_ir.h"', "decode_local_data",
                   "expand_gfx1013_compute", "FAIL: %s:", "#include <initializer_list>",
                   "0xff", "0x3e", "4294967295u", "4294967280u", "1065353216u",
                   "InterlockedCompareExchange", "byte_offset", "data_register",
                   "vop2(", "lds_line(", "0xd8000000u | (static_cast<std::uint32_t>(op) << 18)"):
        if needle not in cpp:
            errors.append(f"tests/gfx1013_compute_ir_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/gfx1013_compute_ir_check.cpp does not dispatch case {name!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if _USER_PATH.search(text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all five controls.
    for needle in ("add_executable(gfx1013_compute_ir_check",
                   "src/gfx1013_compute_ir.cpp",
                   "target_compile_features(gfx1013_compute_ir_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/gfx1013_compute_ir.cpp",
                   "gfx1013_compute_ir_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/gfx1013_compute_ir.cmake is missing {needle!r}")
    if "target_link_libraries(gfx1013_compute_ir_check" in fragment:
        errors.append("tests/cmake/gfx1013_compute_ir.cmake must not link a Windows library: the check is portable")
    for name in CASES + ["all"]:
        if f"gfx1013_compute_ir_{name}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_compute_ir.cmake does not register test gfx1013_compute_ir_{name}")
    for target in ("gfx1013_compute_ir_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_compute_ir.cmake does not define executable {target}")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control, _flags in MUTATIONS:
        if source.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {source.count(anchor)} times in gfx1013_compute_ir.cpp, expected exactly once")
    for name, anchor, replacement, control, _flags in CMAKE_MUTATIONS:
        escaped = lambda text: text.replace('"', '\\"')
        call = f'string(REPLACE "{escaped(anchor)}" "{escaped(replacement)}"'
        if call not in fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"gfx1013_compute_ir_{name}_mut"
        flat = re.sub(r"\s+", " ", fragment)
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("decode_local_data", "expand_gfx1013_compute", "valid_atomic_cmp_xchg",
                   "valid_read_u16_d16_hi", "valid_read_b128", "valid_write2_pair2_stride64",
                   "refuse_gds_bit_set", "refuse_unsupported_opcode_3e",
                   "refuse_read_b64_dst_overflow", "refuse_write2_pair2_data1_overflow",
                   "expand_vop2_inline_negative", "expand_vop2_opcodes",
                   "refuse_vop2_unsupported_opcode", "refuse_unknown_pragma",
                   "gds_mask_mut", "unsupported_opcode_mut", "register_tuple_mut",
                   "vop2_opcode_mut", "inline_negative_mut",
                   "ctest --preset dev --no-tests=error -R '^gfx1013_compute_ir'"):
        if needle not in doc:
            errors.append(f"docs/experiments/gfx1013-compute-ir.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/gfx1013-compute-ir.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/gfx1013_compute_ir_meta_check.py":
        errors.append("tests/checks/python-linux/gfx1013_compute_ir.txt must list exactly this check")

    # Model: every case matches its expectation under the correct function.
    for name, (_op, _off, _a, _d0, _d1, _dst, expected, offsets, registers) in DECODE.items():
        valid, access, message = decode_outcome(name)
        if not valid:
            errors.append(f"model: decode case {name} unexpectedly refused: {message!r}")
            continue
        for key, wanted in expected.items():
            if access[key] != wanted:
                errors.append(f"model: decode case {name} field {key} is {access[key]!r}, expected {wanted!r}")
        if offsets is not None:
            for i, wanted in enumerate(offsets):
                if byte_offset(access, i) != wanted:
                    errors.append(f"model: decode case {name} byte_offset({i}) is {byte_offset(access, i)}, expected {wanted}")
            for i, wanted in enumerate(registers):
                if data_register(access, i) != wanted:
                    errors.append(f"model: decode case {name} data_register({i}) is {data_register(access, i)}, expected {wanted}")
    for name, (_instruction, _operands, expected) in DECODE_REFUSALS.items():
        valid, _access, message = decode_outcome(name)
        if valid or expected not in (message or ""):
            errors.append(f"model: decode case {name} returned valid={valid} message={message!r}, expected refusal containing {expected!r}")
    for name, checks in EXPAND.items():
        valid, output, message = expand_outcome(name)
        for kind, _text, wanted in checks:
            if kind == "exact":
                if not valid or output != wanted:
                    errors.append(f"model: expand case {name} returned valid={valid} output={output!r}, expected {wanted!r}")
            elif kind == "contains":
                if not valid or wanted not in (output or ""):
                    errors.append(f"model: expand case {name} output does not contain {wanted!r}: {output!r}")
            elif kind == "not_contains":
                if not valid or wanted in (output or ""):
                    errors.append(f"model: expand case {name} output unexpectedly contains {wanted!r}: {output!r}")
            elif kind == "refusal":
                if valid or wanted not in (message or ""):
                    errors.append(f"model: expand case {name} returned valid={valid} message={message!r}, expected refusal containing {wanted!r}")

    # Real C++ check: compile and run it with g++ on Linux.
    compiler = shutil.which("g++")
    if compiler is None:
        errors.append("g++ is not available to compile the real C++ check")
    else:
        with tempfile.TemporaryDirectory(prefix="gfx1013_compute_ir_") as tmp:
            binary = Path(tmp) / "gfx1013_compute_ir_check"
            built = subprocess.run(
                [compiler, "-std=c++17", f"-I{ROOT / 'src'}", "-Wall", "-Wextra",
                 "-o", str(binary), str(CPP), str(SOURCE)],
                capture_output=True, text=True, timeout=120)
            # The source itself carries a pre-existing
            # -Wmissing-field-initializers warning in decode_local_data;
            # only errors in the check fail the build here.
            if built.returncode != 0 or not binary.exists():
                errors.append(f"real C++ check failed to compile: {built.stderr.strip()}")
            else:
                if "gfx1013_compute_ir_check.cpp" in built.stderr:
                    errors.append(f"real C++ check has warnings in the check file: {built.stderr.strip()}")
                ran = run_cpp(binary, [])
                if ran.returncode != 0 or "PASS: gfx1013_compute_ir: 83/83 cases passed" not in ran.stdout:
                    errors.append(f"real C++ check failed: rc={ran.returncode} stdout={ran.stdout!r} stderr={ran.stderr!r}")

                # Real C++ mutation audit: each CMake mutant must fail
                # its control case when compiled with g++.
                killed = 0
                for name, anchor, replacement, control, _flags in CMAKE_MUTATIONS:
                    mutated = source.replace(anchor, replacement)
                    if mutated == source or source.count(anchor) != 1:
                        errors.append(f"real C++ mutation {name}: anchor replacement did not apply exactly once")
                        continue
                    mutated_path = Path(tmp) / f"gfx1013_compute_ir_{name}.cpp"
                    mutated_path.write_text(mutated, encoding="utf-8")
                    mutant_binary = Path(tmp) / f"gfx1013_compute_ir_{name}_mut"
                    mutant_built = subprocess.run(
                        [compiler, "-std=c++17", f"-I{ROOT / 'src'}", "-o", str(mutant_binary),
                         str(CPP), str(mutated_path)],
                        capture_output=True, text=True, timeout=120)
                    if mutant_built.returncode != 0:
                        errors.append(f"real C++ mutation {name} failed to compile: {mutant_built.stderr.strip()}")
                        continue
                    outcome = run_cpp(mutant_binary, [control])
                    if outcome.returncode == 0:
                        errors.append(f"real C++ mutation {name} survived: control case {control} passed")
                    else:
                        killed += 1
                if killed != 5:
                    errors.append(f"real C++ mutation audit killed {killed}/5, expected 5/5")

    # Model mutation audit: each mutant must flip exactly its control case.
    model_killed = 0
    for name, _anchor, _replacement, control, flags in MUTATIONS:
        if control in DECODE or control in DECODE_REFUSALS:
            valid, access, message = decode_outcome(control, flags)
            if control in DECODE:
                _op, _off, _a, _d0, _d1, _dst, expected, offsets, registers = DECODE[control]
                flipped = (not valid or any(access[key] != wanted for key, wanted in expected.items())
                           if valid else True)
                if offsets is not None and valid:
                    flipped = flipped or any(byte_offset(access, i) != wanted for i, wanted in enumerate(offsets))
            else:
                expected = DECODE_REFUSALS[control][2]
                flipped = valid or expected not in (message or "")
        else:
            valid, output, message = expand_outcome(control, flags)
            checks = EXPAND[control]
            flipped = False
            for kind, _text, wanted in checks:
                if kind == "exact":
                    flipped = flipped or (not valid or output != wanted)
                elif kind == "contains":
                    flipped = flipped or (not valid or wanted not in (output or ""))
                elif kind == "not_contains":
                    flipped = flipped or (not valid or wanted in (output or ""))
                elif kind == "refusal":
                    flipped = flipped or (valid or wanted not in (message or ""))
        if not flipped:
            errors.append(f"model mutation {name} survived: control case {control} still returns its expectation")
        else:
            model_killed += 1

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: gfx1013 compute ir: {len(CASES)} cases, 5/5 real C++ mutations killed, "
          f"{model_killed}/{len(MUTATIONS)} model mutations killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
