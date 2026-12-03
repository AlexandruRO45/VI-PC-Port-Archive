#!/usr/bin/env python3
"""Unit and mutation tests for x2w::gfx1013::instruction (Refs #1149).

src/gfx1013_isa.cpp decodes one gfx1013 instruction at byte pc in a
code buffer: it classifies the 20 forms (VOP1/VOP2/VOPC, SOP1/SOP2/
SOPC/SOPP/SOPK, VINTRP, VOP3P, VOP3, DS, FLAT/SCRATCH/GLOBAL, MUBUF,
MTBUF, MIMG, SMEM, EXP), works out the opcode, the word count and
the name from src/gfx1013_isa_tables.inl, and refuses a misaligned
or truncated instruction, a reserved FLAT segment, an unknown
6-bit format or an unknown opcode. This check is portable C++17
(tests/gfx1013_isa_check.cpp plus src/gfx1013_isa.cpp only), so this
no-arg check (Linux CI) does more than audit the contract: it
compiles and runs the real C++ check with g++ -std=c++17, and it
compiles each of the five CMake mutation copies the same way and
runs its control case, which must fail. It also runs a mutation
audit on a Python transliteration of instruction(): every case
must match its expectation under the correct model, and each of
the 8 targeted mutations must be killed by its designated control
case (5 are the CMake controls; 3 more pin guards the fragment
does not mutate).

Two cases pin their clause alone, so the matching mutant is
killable at all. refuse_flat_reserved_segment uses segment 3 with
opcode 12: without the segment == 3 throw the word decodes as a
global load instead of refusing, so only the dropped clause
refuses it. valid_mtbuf_bit3 uses a second word with bit 21 set:
without the ((word(1) >> 18) & 8) term the opcode comes out as 0
instead of 8, so only the dropped term changes the name.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/gfx1013_isa_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^gfx1013_isa' -V
"""

import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "gfx1013_isa.cpp"
REGISTERS = ROOT / "src" / "gfx1013_registers.h"
TABLES = ROOT / "src" / "gfx1013_isa_tables.inl"
CPP = ROOT / "tests" / "gfx1013_isa_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "gfx1013_isa.cmake"
DOC = ROOT / "docs" / "experiments" / "gfx1013-isa.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "gfx1013_isa.txt"


def _tables():
    text = TABLES.read_text(encoding="utf-8")
    tables = {}
    for match in re.finditer(
            r"constexpr const char\* (\w+)_names\[\] = \{(.*?)\};", text, re.S):
        tables[match.group(1)] = [
            token.strip('"') if token.startswith('"') else None
            for token in re.findall(r'"[^"]*"|nullptr', match.group(2))]
    return tables


TABLES_BY_FORM = _tables()


def lookup(form, index):
    if form == "exp":
        return "exp"
    table = TABLES_BY_FORM[form]
    return table[index] if index < len(table) and table[index] else ""


def vop1(op, src):
    return (63 << 25) | (op << 9) | src


def vop2(op, src):
    return (op << 25) | src


def vopc(op, src):
    return (62 << 25) | (op << 17) | src


def sop1(op, src):
    return (0x17D << 23) | (op << 8) | src


def sop2(op, src0, src1=0):
    return ((0x100 | op) << 23) | (src1 << 8) | src0


def sopc(op, src0, src1=0):
    return (0x17E << 23) | (op << 16) | (src1 << 8) | src0


def sopp(op):
    return (0x17F << 23) | (op << 16)


def sopk(op, imm=0):
    return ((0x160 | op) << 23) | imm


def vintrp(op):
    return (0x32 << 26) | (op << 16)


def vop3p(op):
    return (0x33 << 26) | (op << 16)


def vop3(op):
    return (0x35 << 26) | (op << 16)


def ds(op):
    return (0x36 << 26) | (op << 18)


def flat(segment, op):
    return (0x37 << 26) | (op << 18) | (segment << 14)


def mubuf(op):
    return (0x38 << 26) | (op << 18)


def mtbuf(low3):
    return (0x3A << 26) | (low3 << 16)


def mimg(op, bit0=0, nsa=0):
    return (0x3C << 26) | (op << 18) | (nsa << 1) | bit0


def smem(op):
    return (0x3D << 26) | (op << 18)


def exp_word():
    return 0x3E << 26


def unknown(top):
    return top << 26


LITERAL = 0x12345678

# name: (words, pc, byte_len or 0 for words * 4, expected
# (form, opcode, size, name) or refusal substring).
CASES = {
    "valid_vop1_mov": ([vop1(1, 0)], 0, 0, ("vop1", 1, 4, "v_mov_b32")),
    "valid_vop2_add": ([vop2(3, 0)], 0, 0, ("vop2", 3, 4, "v_add_f32")),
    "valid_vopc_cmp": ([vopc(0, 0)], 0, 0, ("vopc", 0, 4, "v_cmp_f_f32")),
    "valid_sop1_mov": ([sop1(3, 0)], 0, 0, ("sop1", 3, 4, "s_mov_b32")),
    "valid_sop2_add": ([sop2(0, 0)], 0, 0, ("sop2", 0, 4, "s_add_u32")),
    "valid_sopc_cmp": ([sopc(0, 0)], 0, 0, ("sopc", 0, 4, "s_cmp_eq_i32")),
    "valid_sopp_endpgm": ([sopp(1)], 0, 0, ("sopp", 1, 4, "s_endpgm")),
    "valid_sopk_movk": ([sopk(0, 0x1234)], 0, 0, ("sopk", 0, 4, "s_movk_i32")),
    "valid_vintrp_p1": ([vintrp(0)], 0, 0, ("vintrp", 0, 4, "v_interp_p1_f32")),
    "valid_vop3p_pk_add": ([vop3p(15), 0], 0, 0, ("vop3p", 15, 8, "v_pk_add_f16")),
    "valid_vop3_native": ([vop3(0x202), 0], 0, 0, ("vop3", 0x202, 8, "v_interp_mov_f32")),
    "valid_vop3_fallback_vopc": ([vop3(1), 0], 0, 0, ("vop3", 1, 8, "v_cmp_lt_f32")),
    "valid_vop3_fallback_vop2": ([vop3(0x103), 0], 0, 0, ("vop3", 0x103, 8, "v_add_f32")),
    "valid_vop3_fallback_vop1": ([vop3(0x181), 0], 0, 0, ("vop3", 0x181, 8, "v_mov_b32")),
    "valid_ds_add": ([ds(0), 0], 0, 0, ("ds", 0, 8, "ds_add_u32")),
    "valid_flat_load": ([flat(0, 12), 0], 0, 0, ("flat", 12, 8, "flat_load_dword")),
    "valid_scratch_load": ([flat(1, 12), 0], 0, 0, ("scratch", 12, 8, "scratch_load_dword")),
    "valid_global_load": ([flat(2, 12), 0], 0, 0, ("global", 12, 8, "global_load_dword")),
    "valid_mubuf_load": ([mubuf(12), 0], 0, 0, ("mubuf", 12, 8, "buffer_load_dword")),
    "valid_mtbuf_load": ([mtbuf(0), 0], 0, 0, ("mtbuf", 0, 8, "tbuffer_load_format_x")),
    "valid_mtbuf_bit3": ([mtbuf(0), 0x00200000], 0, 0, ("mtbuf", 8, 8, "tbuffer_load_format_d16_x")),
    "valid_mimg_load": ([mimg(0), 0], 0, 0, ("mimg", 0, 8, "image_load")),
    "valid_mimg_bit7": ([mimg(0, 1, 0), 0], 0, 0, ("mimg", 128, 8, "image_msaa_load")),
    "valid_mimg_nsa1": ([mimg(0, 0, 1), 0, 0], 0, 0, ("mimg", 0, 12, "image_load")),
    "valid_mimg_nsa2": ([mimg(0, 0, 2), 0, 0, 0], 0, 0, ("mimg", 0, 16, "image_load")),
    "valid_mimg_nsa3": ([mimg(0, 0, 3), 0, 0, 0, 0], 0, 0, ("mimg", 0, 20, "image_load")),
    "valid_smem_load": ([smem(0), 0], 0, 0, ("smem", 0, 8, "s_load_dword")),
    "valid_exp": ([exp_word(), 0], 0, 0, ("exp", 0, 8, "exp")),
    "valid_vop1_ext_233": ([vop1(1, 233), LITERAL], 0, 0, ("vop1", 1, 8, "v_mov_b32")),
    "valid_vop1_ext_234": ([vop1(1, 234), LITERAL], 0, 0, ("vop1", 1, 8, "v_mov_b32")),
    "valid_vop1_ext_249": ([vop1(1, 249), LITERAL], 0, 0, ("vop1", 1, 8, "v_mov_b32")),
    "valid_vop1_ext_250": ([vop1(1, 250), LITERAL], 0, 0, ("vop1", 1, 8, "v_mov_b32")),
    "valid_vop1_ext_255": ([vop1(1, 255), LITERAL], 0, 0, ("vop1", 1, 8, "v_mov_b32")),
    "valid_vop2_ext_233": ([vop2(3, 233), LITERAL], 0, 0, ("vop2", 3, 8, "v_add_f32")),
    "valid_vop2_ext_234": ([vop2(3, 234), LITERAL], 0, 0, ("vop2", 3, 8, "v_add_f32")),
    "valid_vop2_ext_249": ([vop2(3, 249), LITERAL], 0, 0, ("vop2", 3, 8, "v_add_f32")),
    "valid_vop2_ext_250": ([vop2(3, 250), LITERAL], 0, 0, ("vop2", 3, 8, "v_add_f32")),
    "valid_vop2_ext_255": ([vop2(3, 255), LITERAL], 0, 0, ("vop2", 3, 8, "v_add_f32")),
    "valid_vopc_ext_233": ([vopc(0, 233), LITERAL], 0, 0, ("vopc", 0, 8, "v_cmp_f_f32")),
    "valid_vopc_ext_234": ([vopc(0, 234), LITERAL], 0, 0, ("vopc", 0, 8, "v_cmp_f_f32")),
    "valid_vopc_ext_249": ([vopc(0, 249), LITERAL], 0, 0, ("vopc", 0, 8, "v_cmp_f_f32")),
    "valid_vopc_ext_250": ([vopc(0, 250), LITERAL], 0, 0, ("vopc", 0, 8, "v_cmp_f_f32")),
    "valid_vopc_ext_255": ([vopc(0, 255), LITERAL], 0, 0, ("vopc", 0, 8, "v_cmp_f_f32")),
    "valid_vop2_madmk": ([vop2(32, 0), 0x3F800000], 0, 0, ("vop2", 32, 8, "v_madmk_f32")),
    "valid_vop2_madak": ([vop2(33, 0), 0x3F800000], 0, 0, ("vop2", 33, 8, "v_madak_f32")),
    "valid_vop2_fmamk": ([vop2(44, 0), 0x3F800000], 0, 0, ("vop2", 44, 8, "v_fmamk_f32")),
    "valid_vop2_fmaak": ([vop2(45, 0), 0x3F800000], 0, 0, ("vop2", 45, 8, "v_fmaak_f32")),
    "valid_sop1_src255": ([sop1(3, 255), LITERAL], 0, 0, ("sop1", 3, 8, "s_mov_b32")),
    "valid_sop2_src0_255": ([sop2(0, 255, 0), LITERAL], 0, 0, ("sop2", 0, 8, "s_add_u32")),
    "valid_sop2_src1_255": ([sop2(0, 0, 255), LITERAL], 0, 0, ("sop2", 0, 8, "s_add_u32")),
    "valid_sopc_src0_255": ([sopc(0, 255, 0), LITERAL], 0, 0, ("sopc", 0, 8, "s_cmp_eq_i32")),
    "valid_sopc_src1_255": ([sopc(0, 0, 255), LITERAL], 0, 0, ("sopc", 0, 8, "s_cmp_eq_i32")),
    "valid_sopk_setreg_imm32": ([sopk(21, 0x1234), 0xDEADBEEF], 0, 0, ("sopk", 21, 8, "s_setreg_imm32_b32")),
    "valid_vop3_literal_src0": ([vop3(0x202), 255, LITERAL], 0, 0, ("vop3", 0x202, 12, "v_interp_mov_f32")),
    "valid_vop3_literal_src1": ([vop3(0x202), 255 << 9, LITERAL], 0, 0, ("vop3", 0x202, 12, "v_interp_mov_f32")),
    "valid_vop3_literal_src2": ([vop3(0x202), 255 << 18, LITERAL], 0, 0, ("vop3", 0x202, 12, "v_interp_mov_f32")),
    "valid_vop3p_literal_src0": ([vop3p(15), 255, LITERAL], 0, 0, ("vop3p", 15, 12, "v_pk_add_f16")),
    "valid_vop3p_literal_src1": ([vop3p(15), 255 << 9, LITERAL], 0, 0, ("vop3p", 15, 12, "v_pk_add_f16")),
    "valid_vop3p_literal_src2": ([vop3p(15), 255 << 18, LITERAL], 0, 0, ("vop3p", 15, 12, "v_pk_add_f16")),
    "valid_pc_offset_vop1": ([sopp(1), vop1(1, 0)], 4, 0, ("vop1", 1, 4, "v_mov_b32")),
    "valid_pc_offset_mimg_nsa2": ([sopp(1), mimg(0, 0, 2), 0, 0, 0], 4, 0, ("mimg", 0, 16, "image_load")),
    "valid_pc_offset_vop3_literal": ([sopp(1), vop3(0x202), 255, LITERAL], 4, 0, ("vop3", 0x202, 12, "v_interp_mov_f32")),
    "refuse_pc_misaligned_1": ([vop1(1, 0)], 1, 0, "truncated or misaligned gfx1013 instruction at byte 1"),
    "refuse_pc_misaligned_2": ([vop1(1, 0)], 2, 0, "truncated or misaligned gfx1013 instruction at byte 2"),
    "refuse_pc_misaligned_6": ([vop1(1, 0), vop1(1, 0)], 6, 0, "truncated or misaligned gfx1013 instruction at byte 6"),
    "refuse_empty_code": ([], 0, 0, "truncated or misaligned gfx1013 instruction at byte 0"),
    "refuse_short_code": ([vop1(1, 0)], 0, 3, "truncated or misaligned gfx1013 instruction at byte 0"),
    "refuse_truncated_vop3": ([vop3(0x202)], 0, 0, "truncated or misaligned gfx1013 instruction at byte 0"),
    "refuse_truncated_vop2_src255": ([vop2(3, 255)], 0, 0, "truncated or misaligned gfx1013 instruction at byte 0"),
    "refuse_truncated_vop1_src255": ([vop1(1, 255)], 0, 0, "truncated or misaligned gfx1013 instruction at byte 0"),
    "refuse_truncated_sop1_src255": ([sop1(3, 255)], 0, 0, "truncated or misaligned gfx1013 instruction at byte 0"),
    "refuse_truncated_mimg_nsa1": ([mimg(0, 0, 1), 0], 0, 0, "truncated or misaligned gfx1013 instruction at byte 0"),
    "refuse_truncated_mtbuf": ([mtbuf(0)], 0, 0, "truncated or misaligned gfx1013 instruction at byte 0"),
    "refuse_flat_reserved_segment": ([flat(3, 12), 0], 0, 0, "reserved FLAT segment at byte 0"),
    "refuse_flat_reserved_segment_pc8": ([sopp(1), sopp(1), flat(3, 12), 0], 8, 0, "reserved FLAT segment at byte 8"),
    "refuse_unknown_format_39": ([unknown(0x39), 0], 0, 0, "unknown gfx1013 instruction format at byte 0"),
    "refuse_unknown_format_3b": ([unknown(0x3B), 0], 0, 0, "unknown gfx1013 instruction format at byte 0"),
    "refuse_unknown_format_3f": ([unknown(0x3F), 0], 0, 0, "unknown gfx1013 instruction format at byte 0"),
    "refuse_unknown_format_30_pc4": ([sopp(1), unknown(0x30), 0], 4, 0, "unknown gfx1013 instruction format at byte 4"),
    "refuse_unknown_vop3": ([vop3(0x200), 0], 0, 0, "unknown gfx1013 opcode 512 at byte 0"),
    "refuse_unknown_vopc_sdwa": ([vopc(0x40, 249), 0], 0, 0, "unknown gfx1013 opcode 64 at byte 0"),
}

# name: (source anchor, replacement, control case, model flags to drop).
# Each anchor must occur exactly once in gfx1013_isa.cpp, and the
# fragment must apply exactly this replacement for the first five.
# The last three are model-only mutations pinning guards the fragment
# does not mutate.
MUTATIONS = [
    ("mtbuf_bit3", " | ((word(1) >> 18) & 8)", "",
     "valid_mtbuf_bit3", {"mtbuf_bit3": False}),
    ("mimg_nsa", "count += (a >> 1) & 3;", "count += 0;",
     "valid_mimg_nsa3", {"mimg_nsa": False}),
    ("vop3_fallback", "if (form == Form::vop3 && name.empty()) {", "if (false) {",
     "valid_vop3_fallback_vop2", {"vop3_fallback": False}),
    ("vop2_madmk", 'name.find("madmk") != name.npos || ', "",
     "valid_vop2_madmk", {"vop2_madmk": False}),
    ("flat_segment", "if (segment == 3)", "if (false)",
     "refuse_flat_reserved_segment", {"flat_segment": False}),
    ("ext_src255", "src == 233 || src == 234 || src == 249 || src == 250 || src == operand::literal",
     "src == 233 || src == 234 || src == 249 || src == 250",
     "valid_vop1_ext_255", {"ext_src255": False}),
    ("sopk_setreg", 'count += lookup(form, op) == "s_setreg_imm32_b32";', "count += false;",
     "valid_sopk_setreg_imm32", {"sopk_setreg": False}),
    ("vop3_literal", "count += ((b & 511) == operand::literal || ((b >> 9) & 511) == operand::literal ||\n"
                     "                      ((b >> 18) & 511) == operand::literal);",
     "count += 0;", "valid_vop3_literal_src0", {"vop3_literal": False}),
]

CMAKE_MUTATIONS = MUTATIONS[:5]

MUTANT_TARGETS = (
    "gfx1013_isa_mtbuf_bit3_mut",
    "gfx1013_isa_mimg_nsa_mut",
    "gfx1013_isa_vop3_fallback_mut",
    "gfx1013_isa_vop2_madmk_mut",
    "gfx1013_isa_flat_segment_mut",
)

# Built from fragments so no drive-letter or Unix home path literal appears
# in this file.
_USER_PATH = re.compile("".join(
    (r"[A-Za-z]:", r"[/\\]", "Us", "ers", r"[/\\]", "|", "/", "ho", "me", r"/")))

DEFAULT_FLAGS = {"mtbuf_bit3": True, "mimg_nsa": True, "vop3_fallback": True,
                 "vop2_madmk": True, "flat_segment": True, "ext_src255": True,
                 "sopk_setreg": True, "vop3_literal": True}


def operand_codes(header):
    """Named operand encodings from x2w::gfx1013::operand in gfx1013_registers.h."""
    block = re.search(r"namespace operand \{(.*?)\} // namespace operand", header, re.S)
    if block is None:
        return {}
    return {name: int(value) for name, value in
            re.findall(r"inline constexpr unsigned (\w+) = (\d+);", block.group(1))}


def pack(words, byte_len=0):
    code = struct.pack(f"<{len(words)}I", *words) if words else b""
    return code[:byte_len] if byte_len else code


def decode(code, pc, flags=None):
    """Transliteration of x2w::gfx1013::instruction."""
    flags = {**DEFAULT_FLAGS, **(flags or {})}

    def word(index):
        at = pc + 4 * index
        if (pc & 3) or at > len(code) or len(code) - at < 4:
            raise RuntimeError(
                f"truncated or misaligned gfx1013 instruction at byte {pc}")
        return struct.unpack_from("<I", code, at)[0]

    a = word(0)
    top = a >> 26
    major = a >> 25
    count = 1
    if not (a >> 31):
        form = "vop1" if major == 63 else "vopc" if major == 62 else "vop2"
        op = (a >> 9) & 255 if form == "vop1" else (a >> 17) & 255 if form == "vopc" else major
        src = a & 511
        ext = src in ((233, 234, 249, 250, 255) if flags["ext_src255"]
                      else (233, 234, 249, 250))
        if form == "vop2":
            name = lookup(form, op)
            wanted = ("madmk", "madak", "fmamk", "fmaak") if flags["vop2_madmk"] \
                else ("madak", "fmamk", "fmaak")
            ext = ext or any(part in name for part in wanted)
        count += ext
    elif (a >> 30) == 2:
        switch = a >> 23
        if switch == 0x17D:
            form = "sop1"
            op = (a >> 8) & 255
            count += (a & 255) == 255
        elif switch == 0x17E:
            form = "sopc"
            op = (a >> 16) & 127
            count += (a & 255) == 255 or ((a >> 8) & 255) == 255
        elif switch == 0x17F:
            form = "sopp"
            op = (a >> 16) & 127
        elif (a >> 28) == 11:
            form = "sopk"
            op = (a >> 23) & 31
            count += flags["sopk_setreg"] and lookup(form, op) == "s_setreg_imm32_b32"
        else:
            form = "sop2"
            op = (a >> 23) & 127
            count += (a & 255) == 255 or ((a >> 8) & 255) == 255
    else:
        count = 2
        if top == 0x32:
            form = "vintrp"
            op = (a >> 16) & 3
            count = 1
        elif top in (0x33, 0x35):
            form = "vop3p" if top == 0x33 else "vop3"
            op = (a >> 16) & (127 if top == 0x33 else 1023)
            b = word(1)
            if flags["vop3_literal"]:
                count += (b & 511) == 255 or ((b >> 9) & 511) == 255 or ((b >> 18) & 511) == 255
        elif top == 0x36:
            form = "ds"
            op = (a >> 18) & 255
        elif top == 0x37:
            segment = (a >> 14) & 3
            if flags["flat_segment"] and segment == 3:
                raise RuntimeError(f"reserved FLAT segment at byte {pc}")
            form = "flat" if segment == 0 else "scratch" if segment == 1 else "global"
            op = (a >> 18) & 127
        elif top == 0x38:
            form = "mubuf"
            op = (a >> 18) & 255
        elif top == 0x3A:
            form = "mtbuf"
            op = ((a >> 16) & 7) | (((word(1) >> 18) & 8) if flags["mtbuf_bit3"] else 0)
        elif top == 0x3C:
            form = "mimg"
            op = ((a >> 18) & 127) | ((a & 1) << 7)
            count += ((a >> 1) & 3) if flags["mimg_nsa"] else 0
        elif top == 0x3D:
            form = "smem"
            op = (a >> 18) & 255
        elif top == 0x3E:
            form = "exp"
            op = 0
        else:
            raise RuntimeError(f"unknown gfx1013 instruction format at byte {pc}")
    word(count - 1)
    name = lookup(form, op)
    if flags["vop3_fallback"] and form == "vop3" and not name:
        if op < 0x100:
            name = lookup("vopc", op)
        elif op < 0x140:
            name = lookup("vop2", op - 0x100)
        elif 0x180 <= op < 0x200:
            name = lookup("vop1", op - 0x180)
    if not name:
        raise RuntimeError(f"unknown gfx1013 opcode {op} at byte {pc}")
    return (form, op, 4 * count, name)


def outcome(name, flags=None):
    """(is_valid, decoded_or_None, message_or_None) for a case."""
    words, pc, byte_len, _expected = CASES[name]
    try:
        return True, decode(pack(words, byte_len), pc, flags), None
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

    if len(CASES) != 81 or len(set(CASES)) != 81:
        errors.append(f"expected 81 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The source keeps the contract the C++ check relies on.
    for needle in ("truncated or misaligned gfx1013 instruction at byte ",
                   "reserved FLAT segment at byte ",
                   "unknown gfx1013 instruction format at byte ",
                   '#include "gfx1013_registers.h"',
                   "src == 233 || src == 234 || src == 249 || src == 250 || src == operand::literal",
                   "count += (a & 255) == operand::literal;",
                   "count += (a & 255) == operand::literal || ((a >> 8) & 255) == operand::literal;",
                   '"madmk"', '"madak"', '"fmamk"', '"fmaak"',
                   'lookup(form, op) == "s_setreg_imm32_b32"',
                   "((b & 511) == operand::literal", "((word(1) >> 18) & 8)",
                   "count += (a >> 1) & 3;", "segment == 3",
                   "if (form == Form::vop3 && name.empty())",
                   "op < 0x100", "op < 0x140", "op >= 0x180 && op < 0x200"):
        if needle not in source:
            errors.append(f"src/gfx1013_isa.cpp lost contract line {needle!r}")
    # The source names the literal operand; the header must keep its encoding.
    literal = operand_codes(REGISTERS.read_text(encoding="utf-8")).get("literal")
    if literal != 255:
        errors.append(f"src/gfx1013_registers.h: operand::literal is {literal!r}, expected 255")

    # The C++ check calls instruction() directly and fails loudly.
    for needle in ('#include "gfx1013_isa.h"', "instruction(",
                   "FAIL: %s:", "#include <initializer_list>",
                   "0x12345678u", "0x00200000u", "0xdeadbeefu",
                   "vop1_word(1, 255)", "vop2_word(32, 0)", "sopk_word(21, 0x1234)",
                   "vop3_word(0x202)", "vop3_word(0x103)", "vop3_word(0x181)",
                   "vop3_word(0x200)", "flat_word(3, 12)", "unknown_word(0x39)",
                   "mimg_word(0, 0, 3)", "mtbuf_word(0)"):
        if needle not in cpp:
            errors.append(f"tests/gfx1013_isa_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/gfx1013_isa_check.cpp does not dispatch case {name!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if _USER_PATH.search(text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all five controls.
    for needle in ("add_executable(gfx1013_isa_check",
                   "src/gfx1013_isa.cpp",
                   "target_compile_features(gfx1013_isa_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/gfx1013_isa.cpp",
                   "gfx1013_isa_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/gfx1013_isa.cmake is missing {needle!r}")
    if "target_link_libraries(gfx1013_isa_check" in fragment:
        errors.append("tests/cmake/gfx1013_isa.cmake must not link a Windows library: the check is portable")
    for name in list(CASES) + ["all"]:
        if f"gfx1013_isa_{name}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_isa.cmake does not register test gfx1013_isa_{name}")
    for target in ("gfx1013_isa_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_isa.cmake does not define executable {target}")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control, _flags in MUTATIONS:
        if source.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {source.count(anchor)} times in gfx1013_isa.cpp, expected exactly once")
    for name, anchor, replacement, control, _flags in CMAKE_MUTATIONS:
        escaped = lambda text: text.replace('"', '\\"')
        call = f'string(REPLACE "{escaped(anchor)}" "{escaped(replacement)}"'
        if call not in fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"gfx1013_isa_{name}_mut"
        flat = re.sub(r"\s+", " ", fragment)
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("instruction(", "valid_vop3_fallback_vop2", "valid_vop3_fallback_vop1",
                   "refuse_unknown_vop3", "refuse_unknown_vopc_sdwa", "valid_mtbuf_bit3", "valid_mimg_nsa3",
                   "valid_mimg_bit7", "valid_vop2_madmk", "valid_sopk_setreg_imm32",
                   "valid_vop3_literal_src0", "valid_pc_offset_vop1",
                   "refuse_flat_reserved_segment", "refuse_unknown_format_39",
                   "refuse_truncated_mimg_nsa1", "refuse_empty_code",
                   "mtbuf_bit3_mut", "mimg_nsa_mut", "vop3_fallback_mut",
                   "vop2_madmk_mut", "flat_segment_mut",
                   "ctest --preset dev --no-tests=error -R '^gfx1013_isa'"):
        if needle not in doc:
            errors.append(f"docs/experiments/gfx1013-isa.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/gfx1013-isa.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/gfx1013_isa_meta_check.py":
        errors.append("tests/checks/python-linux/gfx1013_isa.txt must list exactly this check")

    # Model: every case matches its expectation under the correct function.
    for name, (_words, _pc, _byte_len, expected) in CASES.items():
        valid, decoded, message = outcome(name)
        if isinstance(expected, tuple):
            if not valid or decoded != expected:
                errors.append(f"model: case {name} returned valid={valid} decoded={decoded}, expected {expected}")
        else:
            if valid or expected not in (message or ""):
                errors.append(f"model: case {name} returned valid={valid} message={message!r}, expected refusal containing {expected!r}")

    # Real C++ check: compile and run it with g++ on Linux.
    compiler = shutil.which("g++")
    if compiler is None:
        errors.append("g++ is not available to compile the real C++ check")
    else:
        with tempfile.TemporaryDirectory(prefix="gfx1013_isa_") as tmp:
            binary = Path(tmp) / "gfx1013_isa_check"
            built = subprocess.run(
                [compiler, "-std=c++17", f"-I{ROOT / 'src'}", "-Wall", "-Wextra",
                 "-o", str(binary), str(CPP), str(SOURCE)],
                capture_output=True, text=True, timeout=120)
            if built.returncode != 0 or not binary.exists():
                errors.append(f"real C++ check failed to compile: {built.stderr.strip()}")
            else:
                if "gfx1013_isa_check.cpp" in built.stderr:
                    errors.append(f"real C++ check has warnings in the check file: {built.stderr.strip()}")
                ran = run_cpp(binary, [])
                total = len(CASES)
                if ran.returncode != 0 or f"PASS: gfx1013_isa: {total}/{total} cases passed" not in ran.stdout:
                    errors.append(f"real C++ check failed: rc={ran.returncode} stdout={ran.stdout!r} stderr={ran.stderr!r}")

                # Real C++ mutation audit: each CMake mutant must fail
                # its control case when compiled with g++.
                killed = 0
                for name, anchor, replacement, control, _flags in CMAKE_MUTATIONS:
                    mutated = source.replace(anchor, replacement)
                    if mutated == source or source.count(anchor) != 1:
                        errors.append(f"real C++ mutation {name}: anchor replacement did not apply exactly once")
                        continue
                    mutated_path = Path(tmp) / f"gfx1013_isa_{name}.cpp"
                    mutated_path.write_text(mutated, encoding="utf-8")
                    mutant_binary = Path(tmp) / f"gfx1013_isa_{name}_mut"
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

    # Model mutation audit: each mutant must flip exactly its control case.
    model_killed = 0
    for name, _anchor, _replacement, control, flags in MUTATIONS:
        _words, _pc, _byte_len, expected = CASES[control]
        valid, decoded, message = outcome(control, flags)
        if isinstance(expected, tuple):
            flipped = not valid or decoded != expected
        else:
            flipped = valid or expected not in (message or "")
        if not flipped:
            errors.append(f"model mutation {name} survived: control case {control} still returns {expected}")
        else:
            model_killed += 1

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: gfx1013 isa: {len(CASES)} cases, 5/5 real C++ mutations killed, "
          f"{model_killed}/{len(MUTATIONS)} model mutations killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
