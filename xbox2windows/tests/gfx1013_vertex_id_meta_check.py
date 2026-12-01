#!/usr/bin/env python3
"""Unit and mutation tests for x2w::translate_gfx1013_vertex_id and
x2w::translate_gfx1013_buffered_vertex (Refs #1149).

src/gfx1013_vertex_id.cpp translates synthetic gfx1013 vertex
programs to HLSL: the unbuffered form takes SV_VertexID in v0 and
exports POS0/PARAM0, and the buffered form adds a vertex-buffer
table in s[0:1], a base vertex in s2, root tables in s8/s9, scalar
loads, vertex loads and a PARAM1 export. Unlike the D3D12 checks,
this one is portable C++17 (tests/gfx1013_vertex_id_check.cpp plus
src/gfx1013_vertex_id.cpp only), so this no-arg check (Linux CI)
does more than audit the contract: it compiles and runs the real
C++ check with g++ -std=c++17, and it compiles each of the five
CMake mutation copies the same way and runs its control case,
which must fail. It also runs a mutation audit on a Python
transliteration of the translator: every case must match its
expectation under the correct model, and each of the 7 targeted
mutations must be killed by its designated control case (5 are
the CMake controls; 2 more pin guards the fragment does not
mutate).

Two cases pin their clause alone, so the matching mutant is
killable at all. refuse_unresolved_root_table uses offset 16,
which only the offset % 32 clause refuses, and
refuse_unsupported_fma_modifiers_unbuffered uses negation bit 29,
which only the unbuffered 0xf8000000 mask refuses (the buffered
0x18000000 mask allows it).

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/gfx1013_vertex_id_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^gfx1013_vertex_id' -V
"""

import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "gfx1013_vertex_id.cpp"
CPP = ROOT / "tests" / "gfx1013_vertex_id_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "gfx1013_vertex_id.cmake"
DOC = ROOT / "docs" / "experiments" / "gfx1013-vertex-id.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "gfx1013_vertex_id.txt"


def w(word):
    return struct.pack("<I", word & 0xFFFFFFFF)


def vmov(dst, src0):
    return 0x7E000200 | (dst << 17) | src0


def vcvt(dst, src0):
    return 0x7E000A00 | (dst << 17) | src0


def vop2(opcode, dst, src1, src0):
    return (opcode << 25) | (dst << 17) | (src1 << 9) | src0


def smov(dst, src):
    return 0xBE800300 | (dst << 16) | src


def smov64(dst, src):
    return 0xBE800400 | (dst << 16) | src


def sload(opcode, base, dest):
    return opcode | (dest << 6) | (base // 2)


def load_vertex_args(res, dest, addr):
    return 0x80000000 | (res << 16) | (dest << 8) | addr


def sources(a, b, c, d):
    return a | (b << 8) | (c << 16) | (d << 24)


def words(*values):
    return b"".join(w(v) for v in values)


def export_pos():
    return words(0xF80008CF, sources(1, 2, 3, 4))


def export_param0(mask):
    return words(0xF8000200 | mask, sources(1, 2, 3, 4))


def export_param1(mask):
    return words(0xF8000210 | mask, sources(1, 2, 3, 4))


def endpgm():
    return words(0xBF810000)


def finish():
    return words(vmov(4, 128)) + export_pos() + export_param0(15) + endpgm()


def minimal_unbuffered():
    return words(vmov(1, 256), vmov(2, 128), vmov(3, 128)) + finish()


def prologue_vb():
    return words(0x9380FF00 | (1 << 16) | 1, 0x80000,
                 sload(0xF4080000, 0, 12), 0xFA000000)


def prologue_table0():
    return (prologue_vb() + words(smov(10, 9), smov(9, 128),
                                  sload(0xF4080000, 8, 20), 0xFA000000))


def prologue_tables():
    return (prologue_table0() + words(smov(8, 10),
                                      sload(0xF4080000, 8, 24), 0xFA000000 | 32))


# name: (program bytes, buffered, kind, expected).
# kind "contains": expected is (hlsl needles, binding needles, absent).
# kind "refusal": expected is the exact "<reason> at vertex byte <addr>".
CASES = {
    "valid_unbuffered_minimal": (minimal_unbuffered(), False, "contains",
        (["uint ud0; uint ud1; uint ud2; ", "uint r0 = vid;",
          "o.pos = float4(asfloat(r0), asfloat(r1), asfloat(r2), asfloat(r3));",
          "if (!ud0) return vertex(vid);"], [], ["uint ud3;"])),
    "valid_inline_ints": (words(vmov(1, 128), vmov(2, 192), vmov(3, 255),
                                0x3F800000, vmov(4, 240))
                          + export_pos() + export_param0(15) + endpgm(),
                          False, "contains",
        (["uint r0 = 0u;", "uint r1 = 64u;", "uint r2 = 1065353216u;",
          "uint r3 = 1056964608u;"], [], [])),
    "valid_negative_ints": (words(vmov(1, 193), vmov(2, 208), vmov(3, 200),
                                  vmov(4, 128))
                            + export_pos() + export_param0(15) + endpgm(),
                            False, "contains",
        (["uint r0 = 4294967295u;", "uint r1 = 4294967280u;",
          "uint r2 = 4294967288u;"], [], [])),
    "valid_float_constants": (b"".join(w(vmov(1 + i, 240 + i)) for i in range(8))
                              + export_pos() + export_param0(15) + endpgm(),
                              False, "contains",
        (["uint r0 = 1056964608u;", "uint r1 = 3204448256u;",
          "uint r2 = 1065353216u;", "uint r3 = 3212836864u;",
          "uint r4 = 1073741824u;", "uint r5 = 3221225472u;",
          "uint r6 = 1082130432u;", "uint r7 = 3229614080u;"], [], [])),
    "valid_v_mov_cvt": (words(vmov(1, 256), vcvt(2, 257), vmov(3, 128)) + finish(),
                        False, "contains",
        (["uint r0 = vid;", "asuint(float(asint(r0)))"], [], [])),
    "valid_v_lshl_and": (words(vmov(1, 128), vmov(2, 129), vop2(26, 3, 2, 257),
                                vop2(27, 4, 2, 257))
                         + export_pos() + export_param0(15) + endpgm(),
                         False, "contains",
        (["r1 << (r0 & 31u)", "r0 & r1"], [], [])),
    "valid_fma_unbuffered": (words(0xD54B0000 | 1,
                                   128 | (129 << 9) | (130 << 18),
                                   vmov(2, 128), vmov(3, 128)) + finish(),
                             False, "contains",
        (["asuint(mad(asfloat(0u), asfloat(1u), asfloat(2u)))"], [], [])),
    "valid_export_disabled_lanes": (
        words(vmov(1, 256), vmov(2, 128), vmov(3, 128), vmov(4, 128))
        + export_pos() + words(0xF8000200 | 5, sources(1, 128, 3, 128)) + endpgm(),
        False, "contains",
        (["o.param0 = float4(asfloat(r0), 0.0, asfloat(r2), 0.0);"], [], [])),
    "valid_prefetch_priority": (words(0xBFA00000, 0xBF8F0001) + minimal_unbuffered(),
                                False, "contains", (["uint r0 = vid;"], [], [])),
    "valid_param1_absent": (minimal_unbuffered(), False, "contains",
        (["float4 param0 : PARAM0;"], [], ["PARAM1", "param1"])),
    "valid_export_param0_mask1": (
        words(vmov(1, 256), vmov(2, 128), vmov(3, 128), vmov(4, 128))
        + export_pos() + words(0xF8000200 | 1, sources(1, 128, 128, 128)) + endpgm(),
        False, "contains",
        (["o.param0 = float4(asfloat(r0), 0.0, 0.0, 0.0);"], [], [])),
    "valid_buffered_ud3_cbuffer": (
        prologue_vb() + words(0xE0342000 | 8, load_vertex_args(3, 2, 0),
                              vmov(1, 256)) + finish(),
        True, "contains",
        (["uint ud0; uint ud1; uint ud2; uint ud3; ", "vid * ud3 + 8u",
          "uint r0 = vid * ud3 + 8u;", "uint r1 = b0.Load(r0+0u);",
          "uint r2 = b0.Load(r0+4u);"], ["srv 0 buf vb 0\n"], [])),
    "valid_s_mov_b32_ud1": (words(smov(10, 2), smov(11, 128), vmov(1, 10),
                                  vmov(2, 11), vmov(3, 128)) + finish(),
                            True, "contains",
        (["uint r0 = ud1;", "uint r1 = 0u;"], [], [])),
    "valid_s_mov_b64_pair": (
        prologue_table0() + words(smov64(30, 20), smov64(32, 22),
                                  sload(0xF4280000, 30, 40), 0xFA000000,
                                  vmov(1, 40), vmov(2, 128), vmov(3, 128)) + finish(),
        True, "contains",
        (["uint r0 = b0.Load(0u);"], ["srv 0 buf table 0 0\n"], [])),
    "valid_s_or_vertex_high": (
        prologue_vb() + words(0xE0342000 | 8, load_vertex_args(3, 2, 0),
                              vmov(1, 256)) + finish(),
        True, "contains", (["vid * ud3 + 8u"], ["srv 0 buf vb 0\n"], [])),
    "valid_s_load_table0": (
        prologue_table0() + words(sload(0xF4280000, 20, 30), 0xFA000000 | 16,
                                  vmov(1, 30), vmov(2, 128), vmov(3, 128)) + finish(),
        True, "contains",
        (["uint r0 = b0.Load(16u);", "uint r1 = b0.Load(20u);",
          "uint r2 = b0.Load(24u);", "uint r3 = b0.Load(28u);"],
         ["srv 0 buf table 0 0\n"], [])),
    "valid_s_load_table1_offset32": (
        prologue_tables() + words(sload(0xF4280000, 24, 30), 0xFA000000,
                                  vmov(1, 30), vmov(2, 128), vmov(3, 128)) + finish(),
        True, "contains",
        (["uint r0 = b0.Load(0u);"], ["srv 0 buf table 1 32\n"], [])),
    "valid_s_load_dwordx16": (
        prologue_table0() + words(sload(0xF4300000, 20, 40), 0xFA000000,
                                  vmov(1, 55), vmov(2, 128), vmov(3, 128)) + finish(),
        True, "contains",
        (["uint r0 = b0.Load(0u);", "uint r15 = b0.Load(60u);",
          "uint r16 = r15;"], ["srv 0 buf table 0 0\n"], [])),
    "valid_vertex_tbuffer_2dword": (
        prologue_vb() + words(0xE0342000 | 8, load_vertex_args(3, 2, 0),
                              vmov(1, 256)) + finish(),
        True, "contains",
        (["uint r0 = vid * ud3 + 8u;", "uint r1 = b0.Load(r0+0u);",
          "uint r2 = b0.Load(r0+4u);"], ["srv 0 buf vb 0\n"], [])),
    "valid_vertex_buffer_3dword": (
        prologue_vb() + words(0xE03C2000 | 12, load_vertex_args(3, 2, 0),
                              vmov(1, 256)) + finish(),
        True, "contains",
        (["uint r0 = vid * ud3 + 12u;", "uint r1 = b0.Load(r0+0u);",
          "uint r2 = b0.Load(r0+4u);", "uint r3 = b0.Load(r0+8u);"],
         ["srv 0 buf vb 0\n"], [])),
    "valid_v_rsqrt": (words(vmov(1, 256), 0x7E005C00 | (2 << 17) | 257,
                            vmov(3, 128)) + finish(),
                      True, "contains", (["asuint(rsqrt(asfloat(r0)))"], [], [])),
    "valid_d503_add_neg": (words(0xD5030000 | 1,
                                 128 | (129 << 9) | (1 << 29) | (1 << 30),
                                 vmov(2, 128), vmov(3, 128)) + finish(),
                           True, "contains",
        (["asuint(-asfloat(0u) + -asfloat(1u))"], [], [])),
    "valid_vop2_all": (
        words(vmov(1, 128), vmov(2, 129), vop2(3, 3, 2, 257), vop2(4, 4, 2, 257),
              vop2(5, 5, 2, 257), vop2(8, 6, 2, 257), vop2(37, 7, 2, 257),
              vmov(8, 130), vop2(43, 8, 2, 257))
        + export_pos() + export_param0(15) + endpgm(),
        True, "contains",
        (["asuint(asfloat(r0) + asfloat(r1))", "asuint(asfloat(r0) - asfloat(r1))",
          "asuint(asfloat(r1) - asfloat(r0))", "asuint(asfloat(r0) * asfloat(r1))",
          "r0 + r1", "mad(asfloat(r0),asfloat(r1),asfloat(r7))"], [], [])),
    "valid_param1_present": (
        prologue_vb() + words(0xE0342000 | 8, load_vertex_args(3, 2, 0),
                              vmov(1, 256), vmov(4, 128))
        + export_pos() + export_param0(15) + export_param1(15) + endpgm(),
        True, "contains",
        (["float4 param1 : PARAM1; ",
          "o.param1 = float4(asfloat(r3), asfloat(r1),",
          "o.param1 = a.param1 + c.param1 - b.param1;"],
         ["srv 0 buf vb 0\n"], [])),
    "valid_buffered_fma_neg": (words(0xD54B0000 | 1,
                                     128 | (129 << 9) | (130 << 18)
                                     | (1 << 29) | (1 << 30) | (1 << 31),
                                     vmov(2, 128), vmov(3, 128)) + finish(),
                               True, "contains",
        (["asuint(mad(-asfloat(0u), -asfloat(1u), -asfloat(2u)))"], [], [])),
    "valid_clause_waitcnt": (words(0xBFA10000, 0xBF8C0000, vmov(1, 256),
                                   vmov(2, 128), vmov(3, 128)) + finish(),
                             True, "contains", (["uint r0 = vid;"], [], [])),
    "refuse_truncated_instruction": (words(vmov(1, 255)), False, "refusal",
        "truncated instruction at vertex byte 0"),
    "refuse_undefined_vgpr": (words(vmov(1, 261)), False, "refusal",
        "undefined VGPR at vertex byte 0"),
    "refuse_unresolved_scalar_input": (words(vmov(1, 3)), True, "refusal",
        "unresolved scalar input at vertex byte 0"),
    "refuse_unsupported_input_selector_248": (words(vmov(1, 248)), False, "refusal",
        "unsupported input selector at vertex byte 0"),
    "refuse_unsupported_input_selector_254": (words(vmov(1, 254)), False, "refusal",
        "unsupported input selector at vertex byte 0"),
    "refuse_invalid_buffer_descriptor_range": (
        prologue_vb() + words(0xE0342000 | 8, load_vertex_args(31, 2, 0)),
        True, "refusal", "invalid buffer descriptor range at vertex byte 16"),
    "refuse_unexpected_buffer_descriptor": (
        prologue_table0() + words(0xE0342000 | 8, load_vertex_args(5, 2, 0)),
        True, "refusal", "unexpected buffer descriptor at vertex byte 32"),
    "refuse_overwritten_buffer_descriptor": (
        prologue_table0() + words(smov(21, 2), sload(0xF4280000, 20, 30), 0xFA000000),
        True, "refusal", "overwritten buffer descriptor at vertex byte 36"),
    "refuse_unsupported_scalar_load_offset": (
        words(sload(0xF4080000, 0, 12), 0xFA000001), True, "refusal",
        "unsupported scalar load offset at vertex byte 0"),
    "refuse_scalar_load_register_range": (
        words(sload(0xF4080000, 0, 100), 0xFA000000), True, "refusal",
        "scalar load register range at vertex byte 0"),
    "refuse_expected_vertex_stream_zero": (
        prologue_vb() + words(sload(0xF4080000, 0, 12), 0xFA000000 | 32),
        True, "refusal", "expected vertex stream zero at vertex byte 16"),
    "refuse_unresolved_root_table": (
        words(smov(9, 128), sload(0xF4080000, 8, 20), 0xFA000000 | 16),
        True, "refusal", "unresolved root table at vertex byte 4"),
    "refuse_unsupported_vertex_load_operands": (
        prologue_vb() + words(0xE0342000 | 8,
                              0x40000000 | (3 << 16) | (2 << 8) | 0),
        True, "refusal", "unsupported vertex load operands at vertex byte 16"),
    "refuse_vertex_load_destination_range": (
        prologue_vb() + words(0xE0342000 | 8, load_vertex_args(3, 255, 0)),
        True, "refusal", "vertex load destination range at vertex byte 16"),
    "refuse_invalid_scalar_destination": (words(smov(102, 2)), True, "refusal",
        "invalid scalar destination at vertex byte 0"),
    "refuse_unsupported_scalar_pair": (words(smov64(30, 50)), True, "refusal",
        "unsupported scalar pair at vertex byte 0"),
    "refuse_unsupported_scalar_move": (words(smov(10, 50)), True, "refusal",
        "unsupported scalar move at vertex byte 0"),
    "refuse_unsupported_vertex_address_high_word": (
        words(0x9380FF00 | (1 << 16) | 1, 0x0), True, "refusal",
        "unsupported vertex address high word at vertex byte 0"),
    "refuse_unsupported_add_modifiers": (
        words(0xD5030000 | 1, 128 | (129 << 9) | (1 << 18)), True, "refusal",
        "unsupported add modifiers at vertex byte 0"),
    "refuse_unsupported_fma_modifiers_buffered": (
        words(0xD54B0000 | 1, 128 | (129 << 9) | (130 << 18) | (1 << 27)),
        True, "refusal", "unsupported FMA modifiers at vertex byte 0"),
    "refuse_unsupported_fma_modifiers_unbuffered": (
        words(0xD54B0000 | 1, 128 | (129 << 9) | (130 << 18) | (1 << 29)),
        False, "refusal", "unsupported FMA modifiers at vertex byte 0"),
    "refuse_duplicate_vertex_export": (
        words(vmov(1, 256), vmov(2, 128), vmov(3, 128), vmov(4, 128))
        + export_pos() + export_pos(),
        False, "refusal", "duplicate vertex export at vertex byte 24"),
    "refuse_unexpected_disabled_export_operand": (
        words(vmov(1, 256), vmov(2, 128), vmov(3, 128), vmov(4, 128))
        + export_pos() + words(0xF8000200 | 5, sources(1, 1, 3, 128)),
        False, "refusal", "unexpected disabled export operand at vertex byte 24"),
    "refuse_incomplete_exports": (
        words(vmov(1, 256), vmov(2, 128), vmov(3, 128), vmov(4, 128))
        + export_pos() + endpgm(),
        False, "refusal",
        "incomplete exports or trailing instructions at vertex byte 24"),
    "refuse_trailing_instructions": (minimal_unbuffered() + words(vmov(1, 256)),
                                     False, "refusal",
        "incomplete exports or trailing instructions at vertex byte 32"),
    "refuse_unsupported_vertex_instruction": (words(vop2(3, 3, 2, 257)), False, "refusal",
        "unsupported vertex instruction at vertex byte 0"),
    "refuse_missing_endpgm": (
        words(vmov(1, 256), vmov(2, 128), vmov(3, 128), vmov(4, 128))
        + export_pos() + export_param0(15),
        False, "refusal", "missing endpgm at vertex byte 24"),
    "refuse_param1_unbuffered": (
        words(vmov(1, 256), vmov(2, 128), vmov(3, 128), vmov(4, 128))
        + export_pos() + export_param0(15) + export_param1(15),
        False, "refusal", "unsupported vertex instruction at vertex byte 32"),
}

# name: (source anchor, replacement, control case, model flags to drop).
MUTATIONS = [
    ("overwritten_buffer_descriptor",
     "if (part.kind != Kind::desc || part.table != first.table || part.offset != first.offset + 4 * i)",
     "if (false)", "refuse_overwritten_buffer_descriptor",
     {"overwritten_check": False}),
    ("unresolved_root_table", " || offset % 32", "",
     "refuse_unresolved_root_table", {"root_table_offset_check": False}),
    ("fma_modifiers", "args & (buffered ? 0x18000000u : 0xf8000000u)",
     "args & 0x18000000u", "refuse_unsupported_fma_modifiers_unbuffered",
     {"fma_unbuffered_mask": False}),
    ("disabled_export",
     'if (reg != 128) fail("unexpected disabled export operand");',
     'if (false) fail("unexpected disabled export operand");',
     "refuse_unexpected_disabled_export_operand", {"disabled_export_check": False}),
    ("trailing_instructions",
     "if (!position || !parameters[0] || pc != code.size())",
     "if (!position || !parameters[0])", "refuse_trailing_instructions",
     {"trailing_check": False}),
    ("vertex_stream_zero", "if (offset || high != Kind::vb_high)",
     "if (high != Kind::vb_high)", "refuse_expected_vertex_stream_zero",
     {"vertex_stream_zero_check": False}),
    ("scalar_pair",
     "if (dest + 1 >= scalars.size() || src + 1 >= scalars.size() || src % 2 || dest % 2 ||\n                    scalars[src].kind == Kind::undefined || scalars[src + 1].kind == Kind::undefined)",
     "if (false)", "refuse_unsupported_scalar_pair", {"scalar_pair_check": False}),
]

CMAKE_MUTATIONS = MUTATIONS[:5]

MUTANT_TARGETS = (
    "gfx1013_vertex_id_overwritten_buffer_descriptor_mut",
    "gfx1013_vertex_id_unresolved_root_table_mut",
    "gfx1013_vertex_id_fma_modifiers_mut",
    "gfx1013_vertex_id_disabled_export_mut",
    "gfx1013_vertex_id_trailing_instructions_mut",
)

# Built from fragments so no drive-letter or Unix home path literal appears
# in this file.
_USER_PATH = re.compile("".join(
    (r"[A-Za-z]:", r"[/\\]", "Us", "ers", r"[/\\]", "|", "/", "ho", "me", r"/")))

DEFAULT_FLAGS = {"overwritten_check": True, "root_table_offset_check": True,
                 "fma_unbuffered_mask": True, "disabled_export_check": True,
                 "trailing_check": True, "vertex_stream_zero_check": True,
                 "scalar_pair_check": True}

CONSTANTS = [0x3F000000, 0xBF000000, 0x3F800000, 0xBF800000,
             0x40000000, 0xC0000000, 0x40800000, 0xC0800000]


def scalar(kind, table=0, offset=0, value=""):
    return {"kind": kind, "table": table, "offset": offset, "value": value}


class VertexProgram:
    """Transliteration of VertexProgram in gfx1013_vertex_id.cpp."""

    def __init__(self, code, buffered, flags=None):
        self.code = code
        self.pc = 0
        self.address = 0
        self.values = [""] * 256
        self.literal = None
        self.position = False
        self.parameters = [False, False]
        self.buffered = buffered
        self.flags = {**DEFAULT_FLAGS, **(flags or {})}
        self.scalars = [scalar("undefined") for _ in range(102)]
        self.buffers = []
        self.declarations = ""
        self.bindings = ""
        self.next = 0
        self.body = ""
        self.values[0] = "vid"
        self.scalars[0] = scalar("vb_table", -1)
        self.scalars[1] = scalar("vb_tagged_high")
        self.scalars[2] = scalar("value", 0, 0, "ud1")
        self.scalars[8] = scalar("table", 0)
        self.scalars[9] = scalar("table", 1)

    def fail(self, reason):
        raise RuntimeError(f"{reason} at vertex byte {self.address}")

    def read(self):
        if len(self.code) - self.pc < 4:
            self.fail("truncated instruction")
        word = struct.unpack_from("<I", self.code, self.pc)[0]
        self.pc += 4
        return word

    def operand(self, selector):
        if selector >= 256:
            value = self.values[selector - 256]
            if not value:
                self.fail("undefined VGPR")
            return value
        if self.buffered and selector < len(self.scalars):
            entry = self.scalars[selector]
            if entry["kind"] == "zero_high":
                return "0u"
            if entry["kind"] != "value":
                self.fail("unresolved scalar input")
            return entry["value"]
        if 128 <= selector <= 192:
            bits = selector - 128
        elif 193 <= selector <= 208:
            bits = (192 - selector) & 0xFFFFFFFF
        elif 240 <= selector <= 247:
            bits = CONSTANTS[selector - 240]
        elif selector == 255:
            if self.literal is None:
                self.literal = self.read()
            bits = self.literal
        else:
            self.fail("unsupported input selector")
        return f"{bits}u"

    def temporary(self, expression):
        name = f"r{self.next}"
        self.next += 1
        self.body += f"    uint {name} = {expression};\n"
        return name

    def assign(self, reg, expression):
        self.values[reg] = self.temporary(expression)

    def buffer(self, base, vertex):
        if base + 4 > len(self.scalars):
            self.fail("invalid buffer descriptor range")
        first = self.scalars[base]
        if first["kind"] != "desc" or (first["table"] < 0) != vertex:
            self.fail("unexpected buffer descriptor")
        for i in range(1, 4):
            part = self.scalars[base + i]
            if self.flags["overwritten_check"] and (
                    part["kind"] != "desc" or part["table"] != first["table"]
                    or part["offset"] != first["offset"] + 4 * i):
                self.fail("overwritten buffer descriptor")
        ident = (first["table"], first["offset"])
        reg = 0
        for entry in self.buffers:
            if entry == ident:
                break
            reg += 1
        number = str(reg)
        if reg == len(self.buffers):
            self.buffers.append(ident)
            self.declarations += f"ByteAddressBuffer b{number} : register(t{number});\n"
            self.bindings += ("srv " + number + " buf " +
                              ("vb 0" if vertex else
                               f"table {first['table']} {first['offset']}") + "\n")
        return "b" + number

    def scalar_load(self, op):
        base = (op & 63) * 2
        dest = (op >> 6) & 127
        offset_word = self.read()
        if (offset_word & 0xFFF00003) != 0xFA000000:
            self.fail("unsupported scalar load offset")
        offset = offset_word & 0xFFFFF
        opcode = op & ~0x1FFF
        count = 16 if opcode == 0xF4300000 else 4
        if base + 1 >= len(self.scalars) or dest + count > len(self.scalars):
            self.fail("scalar load register range")
        if opcode == 0xF4080000:
            pointer = self.scalars[base]
            high = self.scalars[base + 1]["kind"]
            if pointer["kind"] == "vb_table":
                if self.flags["vertex_stream_zero_check"] and offset:
                    self.fail("expected vertex stream zero")
                if high != "vb_high":
                    self.fail("expected vertex stream zero")
            elif pointer["kind"] != "table" or high != "zero_high" or \
                    (self.flags["root_table_offset_check"] and offset % 32):
                self.fail("unresolved root table")
            for i in range(count):
                self.scalars[dest + i] = scalar("desc", pointer["table"], offset + 4 * i)
        else:
            resource = self.buffer(base, False)
            for i in range(count):
                self.scalars[dest + i] = scalar(
                    "value", 0, 0,
                    self.temporary(f"{resource}.Load({offset + 4 * i}u)"))

    def load_vertex(self, op):
        args = self.read()
        if (args & 0xFFE00000) != 0x80000000:
            self.fail("unsupported vertex load operands")
        resource = self.buffer(((args >> 16) & 31) * 4, True)
        count = 3 if (op & 0xFFFFF000) == 0xE03C2000 else 2
        dest = (args >> 8) & 255
        if dest + count > len(self.values):
            self.fail("vertex load destination range")
        address = self.temporary(
            self.operand(256 + (args & 255)) + " * ud3 + " + str(op & 4095) + "u")
        for i in range(count):
            self.assign(dest + i, f"{resource}.Load({address}+{4 * i}u)")

    def buffer_instruction(self, op):
        dest = (op >> 16) & 127
        src = op & 255
        if (op & 0xFF80FF00) in (0xBE800300, 0xBE800400):
            if dest >= len(self.scalars):
                self.fail("invalid scalar destination")
            if ((op >> 8) & 255) == 4:
                if self.flags["scalar_pair_check"] and (
                        dest + 1 >= len(self.scalars) or src + 1 >= len(self.scalars)
                        or src % 2 or dest % 2
                        or self.scalars[src]["kind"] == "undefined"
                        or self.scalars[src + 1]["kind"] == "undefined"):
                    self.fail("unsupported scalar pair")
                low = self.scalars[src]
                high = self.scalars[src + 1]
                self.scalars[dest] = low
                self.scalars[dest + 1] = high
            elif src == 128:
                self.scalars[dest] = scalar("zero_high")
            elif src < len(self.scalars) and self.scalars[src]["kind"] != "undefined":
                self.scalars[dest] = self.scalars[src]
            else:
                self.fail("unsupported scalar move")
        elif (op & 0xFF80FF00) == 0x9380FF00:
            if self.read() != 0x80000 or dest >= len(self.scalars) or \
                    src >= len(self.scalars) or \
                    self.scalars[src]["kind"] != "vb_tagged_high":
                self.fail("unsupported vertex address high word")
            self.scalars[dest] = scalar("vb_high")
        elif (op & ~0x1FFF) in (0xF4080000, 0xF4280000, 0xF4300000):
            self.scalar_load(op)
        elif (op & 0xFFFFF000) in (0xE03C2000, 0xE0342000):
            self.load_vertex(op)
        elif (op & 0xFE01FE00) == 0x7E005C00:
            self.assign((op >> 17) & 255,
                        "asuint(rsqrt(asfloat(" + self.operand(op & 511) + ")))")
        elif (op & 0xFFFFFF00) == 0xD5030000:
            args = self.read()
            if args & 0x9FFC0000:
                self.fail("unsupported add modifiers")
            a = self.operand(args & 511)
            b = self.operand((args >> 9) & 511)
            self.assign(op & 255,
                        "asuint(" + ("-" if (args >> 29) & 1 else "") + "asfloat(" + a + ") + " +
                        ("-" if (args >> 30) & 1 else "") + "asfloat(" + b + "))")
        elif op >> 25 in (3, 4, 5, 8, 37, 43):
            d = (op >> 17) & 255
            a = self.operand(op & 511)
            b = self.operand(256 + ((op >> 9) & 255))
            if op >> 25 == 37:
                self.assign(d, a + " + " + b)
            else:
                a = "asfloat(" + a + ")"
                b = "asfloat(" + b + ")"
                if op >> 25 == 5:
                    a, b = b, a
                if op >> 25 == 43:
                    value = "mad(" + a + "," + b + ",asfloat(" + \
                        self.operand(256 + d) + "))"
                else:
                    value = a + (" * " if op >> 25 == 8 else
                                 " + " if op >> 25 == 3 else " - ") + b
                self.assign(d, "asuint(" + value + ")")
        else:
            return (op >> 16) in (0xBFA1, 0xBF8C)
        return True

    def export_value(self, pos, mask, param=0):
        if (self.position if pos else self.parameters[param]):
            self.fail("duplicate vertex export")
        sources_word = self.read()
        vector = ""
        for i in range(4):
            if i:
                vector += ", "
            reg = (sources_word >> (8 * i)) & 255
            if mask & (1 << i):
                vector += "asfloat(" + self.operand(256 + reg) + ")"
            else:
                if self.flags["disabled_export_check"] and reg != 128:
                    self.fail("unexpected disabled export operand")
                vector += "0.0"
        self.body += ("    o.pos" if pos else f"    o.param{param}") + \
            " = float4(" + vector + ");\n"
        if pos:
            self.position = True
        else:
            self.parameters[param] = True

    def translate(self):
        while self.pc < len(self.code):
            self.address = self.pc
            self.literal = None
            op = self.read()
            if op == 0xBF810000:
                if not self.position or not self.parameters[0] or \
                        (self.flags["trailing_check"] and self.pc != len(self.code)):
                    self.fail("incomplete exports or trailing instructions")
                param1 = "float4 param1 : PARAM1; " if self.parameters[1] else ""
                hlsl = (self.declarations +
                        "cbuffer entry : register(b0) { uint ud0; uint ud1; uint ud2; " +
                        ("uint ud3; " if self.buffered else "") + "};\n" +
                        "struct Out { float4 param0 : PARAM0; " + param1 +
                        "float4 pos : SV_Position; };\n" +
                        "Out vertex(uint vid) {\n    Out o;\n" + self.body +
                        "    return o;\n}\n" +
                        "Out main(uint vid : SV_VertexID) {\n" +
                        "    if (!ud0) return vertex(vid);\n" +
                        "    uint first = (vid / 6) * 3, corner = vid % 6;\n" +
                        "    if (corner < 3) return vertex(first + corner);\n" +
                        "    if (corner == 3) return vertex(first);\n" +
                        "    if (corner == 4) return vertex(first + 2);\n" +
                        "    Out a = vertex(first), b = vertex(first + 1), c = vertex(first + 2), o;\n" +
                        "    o.pos = a.pos + c.pos - b.pos;\n" +
                        "    o.param0 = a.param0 + c.param0 - b.param0;\n" +
                        ("    o.param1 = a.param1 + c.param1 - b.param1;\n"
                         if self.parameters[1] else "") +
                        "    return o;\n}\n")
                return hlsl, self.bindings
            if (op >> 16) == 0xBFA0 or (op & ~3) == 0xBF8F0000:
                continue
            if self.buffered and self.buffer_instruction(op):
                continue
            if (op & 0xFE01FE00) in (0x7E000200, 0x7E000A00):
                value = self.operand(op & 511)
                if (op & 0x1FE00) == 0xA00:
                    value = "asuint(float(asint(" + value + ")))"
                self.assign((op >> 17) & 255, value)
            elif op >> 25 in (26, 27):
                a = self.operand(op & 511)
                b = self.operand(256 + ((op >> 9) & 255))
                self.assign((op >> 17) & 255,
                            b + " << (" + a + " & 31u)" if op >> 25 == 26 else a + " & " + b)
            elif (op & 0xFFFFFF00) == 0xD54B0000:
                args = self.read()
                mask = 0x18000000 if self.buffered or not self.flags["fma_unbuffered_mask"] \
                    else 0xF8000000
                if args & mask:
                    self.fail("unsupported FMA modifiers")
                a = self.operand(args & 511)
                b = self.operand((args >> 9) & 511)
                c = self.operand((args >> 18) & 511)

                def neg(v, bit):
                    return ("-asfloat(" if (args >> bit) & 1 else "asfloat(") + v + ")"

                self.assign(op & 255,
                            "asuint(mad(" + neg(a, 29) + ", " + neg(b, 30) + ", " +
                            neg(c, 31) + "))")
            elif op == 0xF80008CF:
                self.export_value(True, 15)
            elif (op & ~15) == 0xF8000200 and (op & 15):
                self.export_value(False, op & 15)
            elif self.buffered and (op & ~15) == 0xF8000210 and (op & 15):
                self.export_value(False, op & 15, 1)
            else:
                self.fail("unsupported vertex instruction")
        self.fail("missing endpgm")


def translate(code, buffered, flags=None):
    return VertexProgram(code, buffered, flags).translate()


def outcome(name, flags=None):
    """(is_valid, (hlsl, bindings) or None, message or None) for a case."""
    program, buffered, _kind, _expected = CASES[name]
    try:
        return True, translate(program, buffered, flags), None
    except RuntimeError as error:
        return False, None, str(error)


def run_cpp(binary, args):
    return subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=60)


def main():
    errors = []
    source = SOURCE.read_text(encoding="utf-8")
    cpp = CPP.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    if len(CASES) != 54 or len(set(CASES)) != 54:
        errors.append(f"expected 54 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The source keeps the contract the C++ check relies on.
    for needle in ("translate_gfx1013_vertex_id", "translate_gfx1013_buffered_vertex",
                   "truncated instruction", "undefined VGPR", "unresolved scalar input",
                   "unsupported input selector", "invalid buffer descriptor range",
                   "unexpected buffer descriptor", "overwritten buffer descriptor",
                   "unsupported scalar load offset", "scalar load register range",
                   "expected vertex stream zero", "unresolved root table",
                   "unsupported vertex load operands", "vertex load destination range",
                   "invalid scalar destination", "unsupported scalar pair",
                   "unsupported scalar move", "unsupported vertex address high word",
                   "unsupported add modifiers", "unsupported FMA modifiers",
                   "duplicate vertex export", "unexpected disabled export operand",
                   "incomplete exports or trailing instructions",
                   "unsupported vertex instruction", "missing endpgm",
                   "0x18000000u", "0xf8000000u", "0x9380ff00", "0x80000",
                   "0xf4080000", "0xf4280000", "0xf4300000", "0xe0342000", "0xe03c2000",
                   "0xd54b0000", "0xd5030000", "0xf80008cf", "0xf8000210",
                   "offset % 32", "pc != code.size()", "if (reg != 128)"):
        if needle not in source:
            errors.append(f"src/gfx1013_vertex_id.cpp lost contract line {needle!r}")

    # The C++ check calls both functions directly and fails loudly.
    for needle in ('#include "gfx1013_vertex_id.h"', "translate_gfx1013_vertex_id",
                   "translate_gfx1013_buffered_vertex", "FAIL: %s:",
                   "#include <initializer_list>", "0xbf810000", "0xfa000000",
                   "0x9380ff00", "0xe0342000", "0xe03c2000", "4294967295u", "4294967280u",
                   "1065353216u", "3229614080u", "srv 0 buf vb 0", "table 1 32"):
        if needle not in cpp:
            errors.append(f"tests/gfx1013_vertex_id_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/gfx1013_vertex_id_check.cpp does not dispatch case {name!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if _USER_PATH.search(text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all five controls.
    for needle in ("add_executable(gfx1013_vertex_id_check",
                   "src/gfx1013_vertex_id.cpp",
                   "target_compile_features(gfx1013_vertex_id_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/gfx1013_vertex_id.cpp",
                   "gfx1013_vertex_id_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/gfx1013_vertex_id.cmake is missing {needle!r}")
    if "target_link_libraries(gfx1013_vertex_id_check" in fragment:
        errors.append("tests/cmake/gfx1013_vertex_id.cmake must not link a Windows library: the check is portable")
    for name in list(CASES) + ["all"]:
        if f"gfx1013_vertex_id_{name}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_vertex_id.cmake does not register test gfx1013_vertex_id_{name}")
    for target in ("gfx1013_vertex_id_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_vertex_id.cmake does not define executable {target}")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control, _flags in MUTATIONS:
        if source.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {source.count(anchor)} times in gfx1013_vertex_id.cpp, expected exactly once")
    for name, anchor, replacement, control, _flags in CMAKE_MUTATIONS:
        escaped = lambda text: text.replace('"', '\\"')
        call = f'string(REPLACE "{escaped(anchor)}" "{escaped(replacement)}"'
        flat_fragment = re.sub(r"\s+", " ", fragment)
        if call not in flat_fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"gfx1013_vertex_id_{name}_mut"
        flat = flat_fragment
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("translate_gfx1013_vertex_id", "translate_gfx1013_buffered_vertex",
                   "valid_inline_ints", "valid_negative_ints", "valid_float_constants",
                   "valid_v_mov_cvt", "valid_v_lshl_and", "valid_fma_unbuffered",
                   "valid_export_disabled_lanes", "valid_prefetch_priority",
                   "valid_param1_absent", "valid_buffered_ud3_cbuffer",
                   "valid_s_mov_b32_ud1", "valid_s_mov_b64_pair",
                   "valid_s_or_vertex_high", "valid_s_load_table0",
                   "valid_s_load_table1_offset32", "valid_s_load_dwordx16",
                   "valid_vertex_tbuffer_2dword", "valid_vertex_buffer_3dword",
                   "valid_v_rsqrt", "valid_d503_add_neg", "valid_vop2_all",
                   "valid_param1_present", "valid_buffered_fma_neg",
                   "valid_clause_waitcnt", "refuse_truncated_instruction",
                   "refuse_undefined_vgpr", "refuse_unresolved_scalar_input",
                   "refuse_unsupported_input_selector_248",
                   "refuse_unsupported_input_selector_254",
                   "refuse_invalid_buffer_descriptor_range",
                   "refuse_unexpected_buffer_descriptor",
                   "refuse_overwritten_buffer_descriptor",
                   "refuse_unsupported_scalar_load_offset",
                   "refuse_scalar_load_register_range",
                   "refuse_expected_vertex_stream_zero",
                   "refuse_unresolved_root_table",
                   "refuse_unsupported_vertex_load_operands",
                   "refuse_vertex_load_destination_range",
                   "refuse_invalid_scalar_destination", "refuse_unsupported_scalar_pair",
                   "refuse_unsupported_scalar_move",
                   "refuse_unsupported_vertex_address_high_word",
                   "refuse_unsupported_add_modifiers",
                   "refuse_unsupported_fma_modifiers_buffered",
                   "refuse_unsupported_fma_modifiers_unbuffered",
                   "refuse_duplicate_vertex_export",
                   "refuse_unexpected_disabled_export_operand",
                   "refuse_incomplete_exports", "refuse_trailing_instructions",
                   "refuse_unsupported_vertex_instruction", "refuse_missing_endpgm",
                   "overwritten_buffer_descriptor_mut", "unresolved_root_table_mut",
                   "fma_modifiers_mut", "disabled_export_mut", "trailing_instructions_mut",
                   "ctest --preset dev --no-tests=error -R '^gfx1013_vertex_id'"):
        if needle not in doc:
            errors.append(f"docs/experiments/gfx1013-vertex-id.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/gfx1013-vertex-id.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/gfx1013_vertex_id_meta_check.py":
        errors.append("tests/checks/python-linux/gfx1013_vertex_id.txt must list exactly this check")

    # Model: every case matches its expectation under the correct function.
    for name, (_program, _buffered, kind, expected) in CASES.items():
        valid, result, message = outcome(name)
        if kind == "contains":
            needles, binding_needles, absent = expected
            if not valid:
                errors.append(f"model: case {name} unexpectedly refused: {message!r}")
                continue
            hlsl, bindings = result
            for needle in needles:
                if needle not in hlsl:
                    errors.append(f"model: case {name} HLSL does not contain {needle!r}:\n{hlsl}")
            for needle in binding_needles:
                if needle not in bindings:
                    errors.append(f"model: case {name} bindings do not contain {needle!r}: {bindings!r}")
            for needle in absent:
                if needle in hlsl:
                    errors.append(f"model: case {name} HLSL unexpectedly contains {needle!r}:\n{hlsl}")
        else:
            if valid or message != expected:
                errors.append(f"model: case {name} returned valid={valid} message={message!r}, expected refusal {expected!r}")

    # Real C++ check: compile and run it with g++ on Linux.
    compiler = shutil.which("g++")
    if compiler is None:
        errors.append("g++ is not available to compile the real C++ check")
    else:
        with tempfile.TemporaryDirectory(prefix="gfx1013_vertex_id_") as tmp:
            binary = Path(tmp) / "gfx1013_vertex_id_check"
            built = subprocess.run(
                [compiler, "-std=c++17", f"-I{ROOT / 'src'}", "-Wall", "-Wextra",
                 "-o", str(binary), str(CPP), str(SOURCE)],
                capture_output=True, text=True, timeout=120)
            # The source itself carries pre-existing
            # -Wmissing-field-initializers warnings in VertexProgram;
            # only errors in the check fail the build here.
            if built.returncode != 0 or not binary.exists():
                errors.append(f"real C++ check failed to compile: {built.stderr.strip()}")
            else:
                if "gfx1013_vertex_id_check.cpp" in built.stderr:
                    errors.append(f"real C++ check has warnings in the check file: {built.stderr.strip()}")
                ran = run_cpp(binary, [])
                if ran.returncode != 0 or "PASS: gfx1013_vertex_id: 54/54 cases passed" not in ran.stdout:
                    errors.append(f"real C++ check failed: rc={ran.returncode} stdout={ran.stdout!r} stderr={ran.stderr!r}")

                # Real C++ mutation audit: each CMake mutant must fail
                # its control case when compiled with g++.
                killed = 0
                for name, anchor, replacement, control, _flags in CMAKE_MUTATIONS:
                    mutated = source.replace(anchor, replacement)
                    if mutated == source or source.count(anchor) != 1:
                        errors.append(f"real C++ mutation {name}: anchor replacement did not apply exactly once")
                        continue
                    mutated_path = Path(tmp) / f"gfx1013_vertex_id_{name}.cpp"
                    mutated_path.write_text(mutated, encoding="utf-8")
                    mutant_binary = Path(tmp) / f"gfx1013_vertex_id_{name}_mut"
                    mutant_built = subprocess.run(
                        [compiler, "-std=c++17", f"-I{ROOT / 'src'}", "-o", str(mutant_binary),
                         str(CPP), str(mutated_path)],
                        capture_output=True, text=True, timeout=120)
                    if mutant_built.returncode != 0:
                        errors.append(f"real C++ mutation {name} failed to compile: {mutant_built.stderr.strip()}")
                        continue
                    outcome_run = run_cpp(mutant_binary, [control])
                    if outcome_run.returncode == 0:
                        errors.append(f"real C++ mutation {name} survived: control case {control} passed")
                    else:
                        killed += 1
                if killed != 5:
                    errors.append(f"real C++ mutation audit killed {killed}/5, expected 5/5")

    # Model mutation audit: each mutant must flip exactly its control case.
    model_killed = 0
    for name, _anchor, _replacement, control, flags in MUTATIONS:
        _program, _buffered, kind, expected = CASES[control]
        valid, _result, message = outcome(control, flags)
        flipped = valid or message != expected
        if not flipped:
            errors.append(f"model mutation {name} survived: control case {control} still returns its expectation")
        else:
            model_killed += 1

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: gfx1013 vertex id: {len(CASES)} cases, 5/5 real C++ mutations killed, "
          f"{model_killed}/{len(MUTATIONS)} model mutations killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
