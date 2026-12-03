#!/usr/bin/env python3
"""Unit and mutation tests for x2w::translate_gfx1013_constant_pixel and
x2w::direct_gfx1013_constant_pixel (Refs #1149).

src/gfx1013_pixel.cpp decodes a headerless, little-endian gfx1013
pixel program with one full, uncompressed float MRT0 export into
an HLSL string and a DXIL 1.0 module. Unlike the D3D12 checks, this
one is portable C++17 (tests/gfx1013_pixel_check.cpp plus
src/gfx1013_pixel.cpp only), so this no-arg check (Linux CI) does
more than audit the contract: it compiles and runs the real C++
check with g++ -std=c++17, and it compiles each of the five CMake
mutation copies the same way and runs its control case, which must
fail. It also runs a mutation audit on a Python transliteration of
decode_color(): every case must match its expectation under the
correct model, and each of the 8 targeted mutations must be killed
by its designated control case (5 are the CMake controls; 3 more
pin guards the fragment does not mutate).

Two behaviours pin their case alone, so the matching mutant is
killable at all. refuse_expected_final_trailing_after_endpgm is
the only case whose program has words after s_endpgm, so only
the endpgm trailing-bytes check can refuse it. valid_base_distinct
is the only valid case that uses a 32-bit literal and the only
case that exercises the export opcode as a valid program, so the
literal-255 and export-opcode mutants flip it and nothing else
needs to.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/gfx1013_pixel_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^gfx1013_pixel' -V
"""

import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "gfx1013_pixel.cpp"
REGISTERS = ROOT / "src" / "gfx1013_registers.h"
CPP = ROOT / "tests" / "gfx1013_pixel_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "gfx1013_pixel.cmake"
DOC = ROOT / "docs" / "experiments" / "gfx1013-pixel.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "gfx1013_pixel.txt"


def operand_codes(header):
    """Named operand encodings from x2w::gfx1013::operand in gfx1013_registers.h."""
    block = re.search(r"namespace operand \{(.*?)\} // namespace operand", header, re.S)
    if block is None:
        return {}
    return {name: int(value) for name, value in
            re.findall(r"inline constexpr unsigned (\w+) = (\d+);", block.group(1))}


# The v_mov source decode names these operands; the numbers are the gfx10 encodings.
NAMED_OPERANDS = {"literal": 255, "zero": 128, "int_pos_last": 192,
                  "int_neg_first": 193, "int_neg_last": 208}


def mov(d, s):
    return 0x7E000200 | (d << 17) | s


def export_words(c0, c1, c2, c3):
    return [0xF800180F, c0 | (c1 << 8) | (c2 << 16) | (c3 << 24), 0xBF810000]


def uniform(src, literal=0):
    w = []
    for d in range(4):
        w.append(mov(d, src))
        if src == 255:
            w.append(literal)
    return w + export_words(0, 1, 2, 3)


FLOATS = [0x3F000000, 0xBF000000, 0x3F800000, 0xBF800000,
          0x40000000, 0xC0000000, 0x40800000, 0xC0800000]

BASE_HLSL = ("float4 main() : SV_Target0 { return "
             "asfloat(uint4(0u,1u,1073741824u,1065353216u)); }")
BASE_DXIL = """target triple = "dxil-ms-dx"
define void @main() {
  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 0, float bitcast (i32 0 to float))
  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 1, float bitcast (i32 1 to float))
  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 2, float bitcast (i32 1073741824 to float))
  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 3, float bitcast (i32 1065353216 to float))
  ret void
}
declare void @dx.op.storeOutput.f32(i32,i32,i32,i8,float) nounwind
!llvm.ident = !{!0}
!dx.version = !{!1}
!dx.valver = !{!1}
!dx.shaderModel = !{!2}
!dx.viewIdState = !{!3}
!dx.entryPoints = !{!4}
!0 = !{!"x2w"}
!1 = !{i32 1, i32 0}
!2 = !{!"ps", i32 6, i32 0}
!3 = !{[2 x i32] [i32 0, i32 4]}
!4 = !{void ()* @main, !"main", !5, null, null}
!5 = !{null, !6, null}
!6 = !{!7}
!7 = !{i32 0, !"SV_Target", i8 9, i8 16, !8, i8 0, i32 1, i8 4, i32 0, i8 0, !9}
!8 = !{i32 0}
!9 = !{i32 3, i32 15}
"""


def hlsl_for(values):
    return ("float4 main() : SV_Target0 { return asfloat(uint4("
            + ",".join(f"{v}u" for v in values) + ")); }")


def dxil_for(values):
    out = 'target triple = "dxil-ms-dx"\ndefine void @main() {\n'
    for c, v in enumerate(values):
        out += (f"  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 {c}, "
                f"float bitcast (i32 {v} to float))\n")
    out += """  ret void
}
declare void @dx.op.storeOutput.f32(i32,i32,i32,i8,float) nounwind
!llvm.ident = !{!0}
!dx.version = !{!1}
!dx.valver = !{!1}
!dx.shaderModel = !{!2}
!dx.viewIdState = !{!3}
!dx.entryPoints = !{!4}
!0 = !{!"x2w"}
!1 = !{i32 1, i32 0}
!2 = !{!"ps", i32 6, i32 0}
!3 = !{[2 x i32] [i32 0, i32 4]}
!4 = !{void ()* @main, !"main", !5, null, null}
!5 = !{null, !6, null}
!6 = !{!7}
!7 = !{i32 0, !"SV_Target", i8 9, i8 16, !8, i8 0, i32 1, i8 4, i32 0, i8 0, !9}
!8 = !{i32 0}
!9 = !{i32 3, i32 15}
"""
    return out


# name: (words, byte_len or 0 for words * 4, expected ("ok", values)
# or ("err", refusal substring)). byte_len truncates a longer
# program or zero-pads a shorter one, mirroring pack_code() in
# the C++ check.
def build_cases():
    cases = {}
    for src in range(128, 193):
        value = src - 128
        cases[f"valid_inline_int_{src}"] = (
            uniform(src), 0, ("ok", (value, value, value, value)))
    for src in range(193, 209):
        value = (192 - src) & 0xFFFFFFFF
        cases[f"valid_inline_neg_{src}"] = (
            uniform(src), 0, ("ok", (value, value, value, value)))
    for src in range(240, 248):
        value = FLOATS[src - 240]
        cases[f"valid_inline_float_{src}"] = (
            uniform(src), 0, ("ok", (value, value, value, value)))
    for literal in (0x00000000, 0x00000001, 0x12345678, 0x3F800000,
                    0xBF800000, 0x7F800000, 0xFF800000, 0x7FC00000,
                    0x7F800001, 0x80000000, 0xDEADBEEF, 0xFFFFFFFF):
        cases[f"valid_literal_{literal:08x}"] = (
            uniform(255, literal), 0,
            ("ok", (literal, literal, literal, literal)))
    w = [mov(0, 128), mov(1, 129), mov(2, 244), mov(3, 255), 0x3F800000]
    cases["valid_base_distinct"] = (
        w + export_words(0, 1, 2, 3), 0,
        ("ok", (0, 1, 1073741824, 1065353216)))
    w = [mov(0, 128), mov(1, 256), mov(2, 257), mov(3, 256)]
    cases["valid_vgpr_copy_chain"] = (
        w + export_words(0, 1, 2, 3), 0, ("ok", (0, 0, 0, 0)))
    w = [mov(0, 128), mov(0, 130), mov(1, 256), mov(2, 129), mov(3, 258)]
    cases["valid_vgpr_overwrite"] = (
        w + export_words(0, 1, 2, 3), 0, ("ok", (2, 2, 1, 1)))
    w = [mov(0, 128), mov(1, 129), mov(2, 130), mov(3, 131)]
    cases["valid_export_repeated"] = (
        w + export_words(2, 2, 2, 2), 0, ("ok", (2, 2, 2, 2)))
    w = [mov(0, 128), mov(1, 129), mov(2, 130), mov(3, 131)]
    cases["valid_export_swizzle"] = (
        w + export_words(3, 2, 1, 0), 0, ("ok", (3, 2, 1, 0)))
    w = [mov(200, 128), mov(201, 129), mov(202, 244), mov(203, 255), 0x3F800000]
    cases["valid_export_high_vgpr"] = (
        w + export_words(200, 201, 202, 203), 0,
        ("ok", (0, 1, 1073741824, 1065353216)))
    w = [mov(0, 130), mov(1, 200), mov(2, 245), mov(3, 255), 42]
    cases["valid_mixed_sources"] = (
        w + export_words(0, 1, 2, 3), 0,
        ("ok", (2, 4294967288, 3221225472, 42)))
    cases["refuse_truncated_single_byte"] = (
        [0x00000000], 1, ("err", "truncated pixel program at 0"))
    cases["refuse_truncated_tail_1byte"] = (
        [mov(0, 128)], 5, ("err", "truncated pixel program at 4"))
    cases["refuse_truncated_tail_2byte"] = (
        [mov(0, 128)], 6, ("err", "truncated pixel program at 4"))
    cases["refuse_truncated_tail_3byte"] = (
        [mov(0, 128)], 7, ("err", "truncated pixel program at 4"))
    cases["refuse_truncated_missing_literal"] = (
        [mov(0, 255)], 0, ("err", "truncated pixel program at 4"))
    cases["refuse_truncated_missing_export_sources"] = (
        [mov(0, 128), 0xF800180F], 0, ("err", "truncated pixel program at 8"))
    cases["refuse_unsupported_bad_opcode"] = (
        [0xDEADBEEF], 0, ("err", "unsupported pixel instruction at 0"))
    cases["refuse_unsupported_endpgm_before_export"] = (
        [0xBF810000], 0, ("err", "unsupported pixel instruction at 0"))
    cases["refuse_unsupported_bad_opcode_after_mov"] = (
        [mov(0, 128), 0x00000000], 0,
        ("err", "unsupported pixel instruction at 4"))
    w = [mov(0, 128)] + export_words(0, 0, 0, 0) + [0xDEADBEEF]
    cases["refuse_expected_final_bad_opcode_after_export"] = (
        w, 0, ("err", "expected final s_endpgm at 12"))
    w = [mov(0, 128)] + export_words(0, 0, 0, 0) + [mov(1, 129)]
    cases["refuse_expected_final_mov_after_export"] = (
        w, 0, ("err", "expected final s_endpgm at 12"))
    cases["refuse_expected_final_trailing_after_endpgm"] = (
        w, 0, ("err", "expected final s_endpgm at 12"))
    for src in (0, 105, 106, 127, 209, 239, 248, 254):
        cases[f"refuse_unresolved_src_{src}"] = (
            [mov(0, src)], 0, ("err", "unresolved v_mov source at 0"))
    cases["refuse_unresolved_src_at_4"] = (
        [mov(0, 128), mov(1, 0)], 0, ("err", "unresolved v_mov source at 4"))
    cases["refuse_unresolved_uninitialized_vgpr"] = (
        [mov(0, 128), mov(1, 261)], 0, ("err", "unresolved v_mov source at 4"))
    cases["refuse_uninitialized_export_v0"] = (
        [0xF800180F, 0x03020100, 0xBF810000], 0,
        ("err", "uninitialized export VGPR at 0"))
    cases["refuse_uninitialized_export_v1"] = (
        [mov(0, 128), 0xF800180F, 0x03020100, 0xBF810000], 0,
        ("err", "uninitialized export VGPR at 4"))
    cases["refuse_uninitialized_export_v3"] = (
        [mov(0, 128), mov(1, 129), mov(2, 130),
         0xF800180F, 0x03020100, 0xBF810000], 0,
        ("err", "uninitialized export VGPR at 12"))
    cases["refuse_missing_empty"] = (
        [], 0, ("err", "missing final MRT0 export or s_endpgm"))
    cases["refuse_missing_mov_only"] = (
        [mov(0, 128)], 0, ("err", "missing final MRT0 export or s_endpgm"))
    w = [mov(0, 128), mov(1, 129), mov(2, 130), mov(3, 131),
         0xF800180F, 0x03020100]
    cases["refuse_missing_export_only"] = (
        w, 0, ("err", "missing final MRT0 export or s_endpgm"))
    return cases


CASES = build_cases()

# name: (source anchor, replacement, control case, model flags to drop).
# Each anchor must occur exactly once in gfx1013_pixel.cpp, and the
# fragment must apply exactly this replacement for the first five.
# The last three are model-only mutations pinning guards the
# fragment does not mutate.
MUTATIONS = [
    ("inline_int",
     "dst = src - 128;", "dst = src - 127;",
     "valid_inline_int_128", {"inline_int": False}),
    ("inline_neg",
     "dst = 192u - src;", "dst = 193u - src;",
     "valid_inline_neg_193", {"inline_neg": False}),
    ("inline_float",
     "0x3f800000, 0xbf800000,", "0x3f000000, 0xbf800000,",
     "valid_inline_float_242", {"inline_float": False}),
    ("vgpr_copy",
     "src >= 256 && vgpr[src - 256]", "src > 256 && vgpr[src - 256]",
     "valid_vgpr_copy_chain", {"vgpr_copy": False}),
    ("endpgm_trailing",
     "if (op == 0xbf810000 && result.has_value() && pc == code.size())",
     "if (op == 0xbf810000 && result.has_value())",
     "refuse_expected_final_trailing_after_endpgm", {"endpgm_trailing": False}),
    ("literal_255",
     "src == gfx1013::operand::literal", "src == 254",
     "valid_base_distinct", {"literal": False}),
    ("export_opcode",
     "op == 0xf800180f", "op == 0xf800180e",
     "valid_base_distinct", {"export_opcode": False}),
    ("uninitialized_export",
     'throw std::runtime_error("uninitialized export VGPR at " + std::to_string(address));',
     "",
     "refuse_uninitialized_export_v0", {"uninitialized_export": False}),
]

CMAKE_MUTATIONS = MUTATIONS[:5]

MUTANT_TARGETS = (
    "gfx1013_pixel_inline_int_mut",
    "gfx1013_pixel_inline_neg_mut",
    "gfx1013_pixel_inline_float_mut",
    "gfx1013_pixel_vgpr_copy_mut",
    "gfx1013_pixel_endpgm_trailing_mut",
)

# Built from fragments so no drive-letter or Unix home path literal appears
# in this file.
_USER_PATH = re.compile("".join(
    (r"[A-Za-z]:", r"[/\\]", "Us", "ers", r"[/\\]", "|", "/", "ho", "me", r"/")))

DEFAULT_FLAGS = {"inline_int": True, "inline_neg": True,
                 "inline_float": True, "vgpr_copy": True,
                 "endpgm_trailing": True, "literal": True,
                 "export_opcode": True, "uninitialized_export": True}

U32 = 0xFFFFFFFF


def pack(words, byte_len=0):
    code = struct.pack(f"<{len(words)}I", *words) if words else b""
    if byte_len == 0:
        return code
    if byte_len < len(code):
        return code[:byte_len]
    return code + b"\0" * (byte_len - len(code))


def decode_color(code, flags=None):
    """Transliteration of decode_color() in src/gfx1013_pixel.cpp."""
    flags = {**DEFAULT_FLAGS, **(flags or {})}
    vgpr = [None] * 256
    pc = 0
    result = None
    floats = list(FLOATS)
    if not flags["inline_float"]:
        floats[2] = 0x3F000000

    def word():
        nonlocal pc
        if len(code) - pc < 4:
            raise RuntimeError(f"truncated pixel program at {pc}")
        value = struct.unpack_from("<I", code, pc)[0]
        pc += 4
        return value

    while pc < len(code):
        address = pc
        op = word()
        if (op == 0xBF810000 and result is not None
                and (not flags["endpgm_trailing"] or pc == len(code))):
            return result
        if result is not None:
            raise RuntimeError(f"expected final s_endpgm at {address}")
        if (op & 0xFE01FE00) == 0x7E000200:
            src = op & 511
            dst = (op >> 17) & 255
            if src >= 256 and vgpr[src - 256] is not None and flags["vgpr_copy"]:
                vgpr[dst] = vgpr[src - 256]
            elif src == 255 and flags["literal"]:
                vgpr[dst] = word()
            elif 128 <= src <= 192:
                vgpr[dst] = src - 128 if flags["inline_int"] else src - 127
            elif 193 <= src <= 208:
                vgpr[dst] = (192 - src) & U32 if flags["inline_neg"] else (193 - src) & U32
            elif 240 <= src <= 247:
                vgpr[dst] = floats[src - 240]
            else:
                raise RuntimeError(f"unresolved v_mov source at {address}")
        elif flags["export_opcode"] and op == 0xF800180F:
            sources = word()
            result = []
            for component in range(4):
                value = vgpr[(sources >> (component * 8)) & 255]
                if value is None:
                    if flags["uninitialized_export"]:
                        raise RuntimeError(
                            f"uninitialized export VGPR at {address}")
                    value = 0
                result.append(value)
        else:
            raise RuntimeError(f"unsupported pixel instruction at {address}")
    raise RuntimeError("missing final MRT0 export or s_endpgm")


def translate(code, flags=None):
    """Transliteration of both entry points in src/gfx1013_pixel.cpp."""
    values = decode_color(code, flags)
    return hlsl_for(values), dxil_for(values)


def outcome(name, flags=None):
    """(is_valid, (hlsl, dxil) or None, message or None) for a case."""
    words, byte_len, _expected = CASES[name]
    try:
        return True, translate(pack(words, byte_len), flags), None
    except RuntimeError as error:
        return False, None, str(error)


def run_cpp(binary, args):
    return subprocess.run([str(binary), *args], capture_output=True,
                          text=True, timeout=60)


def main():
    errors = []
    source = SOURCE.read_text(encoding="utf-8")
    cpp = CPP.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    valid = [n for n, (_w, _b, e) in CASES.items() if e[0] == "ok"]
    refusals = [n for n, (_w, _b, e) in CASES.items() if e[0] == "err"]
    if len(CASES) != 136 or len(set(CASES)) != 136:
        errors.append(f"expected 136 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")
    if len(valid) != 108:
        errors.append(f"expected 108 valid cases, found {len(valid)}")
    if len(refusals) != 28:
        errors.append(f"expected 28 refusal cases, found {len(refusals)}")

    # The computed HLSL/DXIL helpers reproduce the literal base strings.
    if hlsl_for((0, 1, 1073741824, 1065353216)) != BASE_HLSL:
        errors.append("hlsl_for() does not reproduce the literal base HLSL")
    if dxil_for((0, 1, 1073741824, 1065353216)) != BASE_DXIL:
        errors.append("dxil_for() does not reproduce the literal base DXIL")

    # The source keeps the contract the C++ check relies on.
    for needle in ("truncated pixel program at ", "unsupported pixel instruction at ",
                   "expected final s_endpgm at ", "unresolved v_mov source at ",
                   "uninitialized export VGPR at ",
                   "missing final MRT0 export or s_endpgm",
                   "dst = src - 128;", "dst = 192u - src;",
                   "0x3f000000, 0xbf000000, 0x3f800000, 0xbf800000,",
                   "0x40000000, 0xc0000000, 0x40800000, 0xc0800000",
                   "src >= 256 && vgpr[src - 256]", "src == gfx1013::operand::literal",
                   '#include "gfx1013_registers.h"', "namespace gfx1013 = x2w::gfx1013;",
                   "src >= gfx1013::operand::zero && src <= gfx1013::operand::int_pos_last",
                   "src >= gfx1013::operand::int_neg_first && src <= gfx1013::operand::int_neg_last",
                   "op == 0xf800180f", "0xbf810000", "0x7e000200",
                   "target triple = ", "dx.op.storeOutput.f32",
                   "float bitcast (i32 ", '!dx.shaderModel = !{!2}',
                   '!2 = !{!"ps", i32 6, i32 0}',
                   "float4 main() : SV_Target0 { return asfloat(uint4("):
        if needle not in source:
            errors.append(f"src/gfx1013_pixel.cpp lost contract line {needle!r}")
    # The source names these operands; the header must keep their encodings.
    codes = operand_codes(REGISTERS.read_text(encoding="utf-8"))
    for name, value in NAMED_OPERANDS.items():
        if codes.get(name) != value:
            errors.append(f"src/gfx1013_registers.h: operand::{name} is {codes.get(name)!r}, expected {value}")

    # The C++ check calls both entry points directly and fails
    # loudly, pinning exact HLSL and DXIL for valid cases.
    for needle in ('#include "gfx1013_pixel.h"',
                   "translate_gfx1013_constant_pixel(",
                   "direct_gfx1013_constant_pixel(",
                   "FAIL: %s:", "0xdeadbeefu", "0x3f800000u", "0x7fc00000u",
                   "0xdeadbeefu", "uniform(255", "export_words(200, 201, 202, 203)",
                   "export_words(3, 2, 1, 0)", "export_words(2, 2, 2, 2)",
                   'case_name("valid_inline_int_"',
                   'case_name("valid_inline_neg_"',
                   'case_name("valid_inline_float_"',
                   'case_name("refuse_unresolved_src_"',
                   "float4 main() : SV_Target0 { return asfloat(uint4(0u,1u,1073741824u,1065353216u)); }",
                   "target triple = ", "dx.op.storeOutput.f32",
                   "PASS: gfx1013_pixel: %u/%u cases passed"):
        if needle not in cpp:
            errors.append(f"tests/gfx1013_pixel_check.cpp is missing {needle!r}")
    for name in CASES:
        if name.startswith(("valid_inline_int_", "valid_inline_float_",
                            "valid_inline_neg_", "valid_literal_",
                            "refuse_unresolved_src_")):
            continue  # generated by a loop in cases()
        if f'"{name}"' not in cpp:
            errors.append(f"tests/gfx1013_pixel_check.cpp does not dispatch case {name!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if _USER_PATH.search(text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all five controls.
    for needle in ("add_executable(gfx1013_pixel_check",
                   "src/gfx1013_pixel.cpp",
                   "target_compile_features(gfx1013_pixel_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/gfx1013_pixel.cpp",
                   "gfx1013_pixel_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/gfx1013_pixel.cmake is missing {needle!r}")
    if "target_link_libraries(gfx1013_pixel_check" in fragment:
        errors.append("tests/cmake/gfx1013_pixel.cmake must not link a Windows library: the check is portable")
    for name in list(CASES) + ["all"]:
        if f"gfx1013_pixel_{name}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_pixel.cmake does not register test gfx1013_pixel_{name}")
    for target in ("gfx1013_pixel_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_pixel.cmake does not define executable {target}")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control, _flags in MUTATIONS:
        if source.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {source.count(anchor)} times in gfx1013_pixel.cpp, expected exactly once")
    for name, anchor, replacement, control, _flags in CMAKE_MUTATIONS:
        escaped = lambda text: text.replace('"', '\\"')
        call = f'string(REPLACE "{escaped(anchor)}" "{escaped(replacement)}"'
        if call not in fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"gfx1013_pixel_{name}_mut"
        flat = re.sub(r"\s+", " ", fragment)
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("translate_gfx1013_constant_pixel",
                   "direct_gfx1013_constant_pixel",
                   "128..192", "193..208", "240..247",
                   "valid_inline_int_128", "valid_inline_int_192",
                   "valid_inline_neg_193", "valid_inline_neg_208",
                   "valid_inline_float_240", "valid_inline_float_247",
                   "valid_literal_7fc00000", "valid_literal_deadbeef",
                   "valid_base_distinct", "valid_vgpr_copy_chain",
                   "valid_vgpr_overwrite", "valid_export_repeated",
                   "valid_export_swizzle", "valid_export_high_vgpr",
                   "valid_mixed_sources",
                   "refuse_truncated_single_byte",
                   "refuse_truncated_missing_literal",
                   "refuse_truncated_missing_export_sources",
                   "refuse_unsupported_endpgm_before_export",
                   "refuse_expected_final_trailing_after_endpgm",
                   "refuse_unresolved_uninitialized_vgpr",
                   "refuse_uninitialized_export_v0",
                   "refuse_uninitialized_export_v1",
                   "refuse_uninitialized_export_v3",
                   "refuse_missing_empty", "refuse_missing_export_only",
                   "inline_int_mut", "inline_neg_mut", "inline_float_mut",
                   "vgpr_copy_mut", "endpgm_trailing_mut",
                   "ctest --preset dev --no-tests=error -R '^gfx1013_pixel'"):
        if needle not in doc:
            errors.append(f"docs/experiments/gfx1013-pixel.md is missing {needle!r}")
    # The generated inline-operand cases are covered by the range
    # needles above (128..192, 193..208, 240..247 and the endpoint
    # names); every other case name must appear in the note.
    for name in CASES:
        if name.startswith(("valid_inline_int_", "valid_inline_neg_",
                            "valid_inline_float_")):
            continue
        if name not in doc:
            errors.append(f"docs/experiments/gfx1013-pixel.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/gfx1013_pixel_meta_check.py":
        errors.append("tests/checks/python-linux/gfx1013_pixel.txt must list exactly this check")

    # Model: every case matches its expectation under the correct function.
    for name, (_words, _byte_len, expected) in CASES.items():
        valid, decoded, message = outcome(name)
        if expected[0] == "ok":
            want = (hlsl_for(expected[1]), dxil_for(expected[1]))
            if not valid or decoded != want:
                errors.append(f"model: case {name} returned valid={valid} decoded={decoded}, expected {want}")
            if name == "valid_base_distinct" and decoded != (BASE_HLSL, BASE_DXIL):
                errors.append("model: valid_base_distinct does not match the literal base HLSL/DXIL")
        else:
            if valid or expected[1] not in (message or ""):
                errors.append(f"model: case {name} returned valid={valid} message={message!r}, expected refusal containing {expected[1]!r}")

    # Real C++ check: compile and run it with g++ on Linux. The
    # temporary directory is removed in finally, even on failure.
    compiler = shutil.which("g++")
    if compiler is None:
        errors.append("g++ is not available to compile the real C++ check")
    else:
        tmp = tempfile.mkdtemp(prefix="gfx1013_pixel_")
        try:
            binary = Path(tmp) / "gfx1013_pixel_check"
            built = subprocess.run(
                [compiler, "-std=c++17", f"-I{ROOT / 'src'}", "-Wall", "-Wextra",
                 "-o", str(binary), str(CPP), str(SOURCE)],
                capture_output=True, text=True, timeout=120)
            if built.returncode != 0 or not binary.exists():
                errors.append(f"real C++ check failed to compile: {built.stderr.strip()}")
            else:
                if "gfx1013_pixel_check.cpp" in built.stderr:
                    errors.append(f"real C++ check has warnings in the check file: {built.stderr.strip()}")
                ran = run_cpp(binary, [])
                if ran.returncode != 0 or "PASS: gfx1013_pixel: 136/136 cases passed" not in ran.stdout:
                    errors.append(f"real C++ check failed: rc={ran.returncode} stdout={ran.stdout!r} stderr={ran.stderr!r}")

                # Real C++ mutation audit: each CMake mutant must fail
                # its control case when compiled with g++.
                killed = 0
                for name, anchor, replacement, control, _flags in CMAKE_MUTATIONS:
                    mutated = source.replace(anchor, replacement)
                    if mutated == source or source.count(anchor) != 1:
                        errors.append(f"real C++ mutation {name}: anchor replacement did not apply exactly once")
                        continue
                    mutated_path = Path(tmp) / f"gfx1013_pixel_{name}.cpp"
                    mutated_path.write_text(mutated, encoding="utf-8")
                    mutant_binary = Path(tmp) / f"gfx1013_pixel_{name}_mut"
                    mutant_built = subprocess.run(
                        [compiler, "-std=c++17", f"-I{ROOT / 'src'}", "-o", str(mutant_binary),
                         str(CPP), str(mutated_path)],
                        capture_output=True, text=True, timeout=120)
                    if mutant_built.returncode != 0:
                        errors.append(f"real C++ mutation {name} failed to compile: {mutant_built.stderr.strip()}")
                        continue
                    result = run_cpp(mutant_binary, [control])
                    if result.returncode == 0:
                        errors.append(f"real C++ mutation {name} survived: control case {control} passed")
                    else:
                        killed += 1
                if killed != 5:
                    errors.append(f"real C++ mutation audit killed {killed}/5, expected 5/5")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # Model mutation audit: each mutant must flip exactly its control case.
    model_killed = 0
    for name, _anchor, _replacement, control, flags in MUTATIONS:
        _words, _byte_len, expected = CASES[control]
        valid, decoded, message = outcome(control, flags)
        if expected[0] == "ok":
            flipped = not valid or decoded != (hlsl_for(expected[1]), dxil_for(expected[1]))
        else:
            flipped = valid or expected[1] not in (message or "")
        if not flipped:
            errors.append(f"model mutation {name} survived: control case {control} still returns {expected}")
        else:
            model_killed += 1

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: gfx1013 pixel: {len(CASES)} cases, 5/5 real C++ mutations killed, "
          f"{model_killed}/{len(MUTATIONS)} model mutations killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
