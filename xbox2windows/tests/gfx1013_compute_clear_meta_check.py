#!/usr/bin/env python3
"""Refusal and mutation tests for x2w::replay_group_clear (Refs #1149).

src/gfx1013_compute_clear.cpp replays a group-clear compute program from
a synthetic req_<key>.c67 request: it checks the entry offset alignment
and the 256-thread group layout, deserializes the two-table root
signature, and walks the code word by word, refusing every guard the
loop pins (s_mov, s_load_dwordx4, s_and_b32, v_lshrrev_b64, v_mbcnt_lo/hi,
buffer_store_format_d16_x) before sorting and deduping the clears it
found. It needs Windows (D3D12), so no Linux host can compile or run
the C++ check (tests/gfx1013_compute_clear_check.cpp). This no-arg
check (Linux CI) audits the contract instead: the C++ check, the CMake
fragment that registers it and its five mutation controls
(tests/cmake/gfx1013_compute_clear.cmake), the note
(docs/experiments/gfx1013-compute-clear.md), and the Linux list entry.
It then runs a mutation audit on a Python transliteration of
replay_group_clear(): every case must match its expectation under the
correct model, and each of the 8 targeted mutations must be killed by
its designated control case (5 are the CMake controls; 3 more pin
guards the CMake fragment does not mutate).

Two cases pin their clause alone, so the matching mutant is killable
at all. refuse_entry_offset_unaligned uses offset 2: without the %4
check the replay reads a misaligned first word and refuses at byte 2
instead of "unaligned entry offset", so the pinned message still
fails. refuse_store_offset_16 uses a descriptor at offset 16: without
the %32 check the store is accepted, so only the dropped clause
refuses it.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/gfx1013_compute_clear_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^gfx1013_compute_clear' -V
"""

import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "gfx1013_compute_clear.cpp"
REGISTERS = ROOT / "src" / "gfx1013_registers.h"
CPP = ROOT / "tests" / "gfx1013_compute_clear_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "gfx1013_compute_clear.cmake"
DOC = ROOT / "docs" / "experiments" / "gfx1013-compute-clear.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "gfx1013_compute_clear.txt"


def named_codes(header, space):
    """Named codes from x2w::gfx1013::<space> in gfx1013_registers.h."""
    block = re.search(rf"namespace {space} \{{(.*?)\}} // namespace {space}", header, re.S)
    if block is None:
        return {}
    return {name: int(value) for name, value in
            re.findall(r"inline constexpr unsigned (\w+) = (\d+);", block.group(1))}


# The replay names these codes; the numbers are the gfx10 encodings.
NAMED_CODES = {("reg", "sgpr_count"): 128, ("operand", "zero"): 128,
               ("operand", "vgpr_base"): 256}


def mov(dst, src):
    return 0xBE800300 | (dst << 16) | src


def load(dst, half, off):
    return [0xF4080000 | (dst << 6) | half, 0xFA000000 | off]


def sand(dst, src, lit):
    return [0x8700FF00 | (dst << 16) | src, lit]


def lshr(dst, imm):
    return [0xD7000000 | dst, imm]


def mbcnt_lo(dst, src):
    return [0xD7650000 | dst, 193 | (src << 9)]


def mbcnt_hi(dst, vec):
    return [0xD7660000 | dst, 193 | ((256 + vec) << 9)]


def store(res, binv=8, zerov=10):
    return [0xE2102000, 0x80000000 | (res << 16) | (zerov << 8) | binv]


def store_desc(dst, binv=8, zerov=10):
    return store(dst // 4, binv, zerov)


def prefix():
    return [mov(20, 4), mov(21, 128), *load(32, 10, 96), *load(36, 10, 32),
            *sand(24, 6, 0xFC0), *lshr(10, 0x10080), *mbcnt_lo(7, 24),
            *mbcnt_hi(8, 7), 0xBF8CC07F]


def base():
    return prefix() + [*store_desc(32), *store_desc(36), *store_desc(32), 0xBF810000]


def with_word(words, index, value):
    changed = list(words)
    changed[index] = value
    return changed


def default_sa():
    return [0, 0, 0, 32 | (8 << 16), 1 | (1 << 20), 0, (6 << 1) | (1 << 10)]


def sa_with(index, value):
    sa = default_sa()
    sa[index] = value
    return sa


TABLES = ["table", "table"]

# name: (words, sa, root params or None for an invalid root blob,
#        entry offset, expected bindings or refusal substring).
# Root params are "table", "cbv" or "srv" per root parameter.
CASES = {
    "valid_sorted_dedup": (base(), default_sa(), TABLES, 0, [(0, 32), (0, 96)]),
    "valid_two_parameters": (
        [mov(20, 4), mov(21, 128), mov(22, 5), mov(23, 128),
         *load(32, 10, 96), *load(36, 10, 32), *load(40, 11, 64),
         *sand(24, 6, 0xFC0), *lshr(10, 0x10080), *mbcnt_lo(7, 24),
         *mbcnt_hi(8, 7), 0xBF8CC07F,
         *store_desc(36), *store_desc(40), *store_desc(32), 0xBF810000],
        default_sa(), TABLES, 0, [(0, 32), (0, 96), (1, 64)]),
    "valid_entry_offset": ([0xBF810000] + base(), default_sa(), TABLES, 4, [(0, 32), (0, 96)]),
    "valid_noop_words": (
        [0xBFA00000, 0xBFA10000, mov(20, 4), mov(21, 128), 0xBF8CC07F,
         *load(32, 10, 96), *load(36, 10, 32), *sand(24, 6, 0xFC0),
         *lshr(10, 0x10080), *mbcnt_lo(7, 24), *mbcnt_hi(8, 7), 0xBF8CC07F,
         *store_desc(32), *store_desc(36), *store_desc(32), 0xBF810000],
        default_sa(), TABLES, 0, [(0, 32), (0, 96)]),
    "valid_descriptor_rewrite": (
        [mov(20, 4), mov(21, 128), *load(32, 10, 96), mov(33, 128),
         *load(32, 10, 32), *load(36, 10, 96), *sand(24, 6, 0xFC0),
         *lshr(10, 0x10080), *mbcnt_lo(7, 24), *mbcnt_hi(8, 7), 0xBF8CC07F,
         *store_desc(32), *store_desc(36), 0xBF810000],
        default_sa(), TABLES, 0, [(0, 32), (0, 96)]),
    "refuse_entry_offset_unaligned": (base(), default_sa(), TABLES, 2, "unaligned entry offset"),
    "refuse_group_not_256": (base(), sa_with(4, 2 | (1 << 20)), TABLES, 0,
                             "unsupported group-clear entry layout"),
    "refuse_group_zero_dim": (base(), sa_with(3, 0 | (8 << 16)), TABLES, 0,
                              "unsupported group-clear entry layout"),
    "refuse_sa24_wrong": (base(), sa_with(6, 0), TABLES, 0, "unsupported group-clear entry layout"),
    "refuse_root_invalid": (base(), default_sa(), None, 0, "invalid compute root signature"),
    "refuse_root_one_param": (base(), default_sa(), ["table"], 0, "expected two descriptor tables"),
    "refuse_root_three_params": (base(), default_sa(), ["table"] * 3, 0,
                                 "expected two descriptor tables"),
    "refuse_root_cbv_param": (base(), default_sa(), ["cbv", "table"], 0,
                              "compute parameter is not a descriptor table"),
    "refuse_root_srv_param": (base(), default_sa(), ["table", "srv"], 0,
                              "compute parameter is not a descriptor table"),
    "refuse_mov_bad_dst": ([mov(102, 4), 0xBF810000], default_sa(), TABLES, 0,
                           "unsupported group-clear operand or instruction at byte 0"),
    "refuse_mov_unknown_src": ([mov(20, 10), 0xBF810000], default_sa(), TABLES, 0,
                               "unsupported group-clear operand or instruction at byte 0"),
    "refuse_mov_descriptor_src": (
        [mov(20, 4), mov(21, 128), *load(32, 10, 96), mov(20, 32), 0xBF810000],
        default_sa(), TABLES, 0, "unsupported group-clear operand or instruction at byte 16"),
    "refuse_load_unaligned_dst": (
        [mov(20, 4), mov(21, 128), *load(33, 10, 96), 0xBF810000],
        default_sa(), TABLES, 0, "unsupported group-clear operand or instruction at byte 8"),
    "refuse_load_dst_too_high": (
        [mov(20, 4), mov(21, 128), *load(100, 10, 96), 0xBF810000],
        default_sa(), TABLES, 0, "unsupported group-clear operand or instruction at byte 8"),
    "refuse_load_bad_imm": (
        [mov(20, 4), mov(21, 128), 0xF4080000 | (32 << 6) | 10, 0xFB000000 | 96, 0xBF810000],
        default_sa(), TABLES, 0, "unsupported group-clear operand or instruction at byte 8"),
    "refuse_load_non_table": (
        [mov(20, 4), mov(21, 128), *load(32, 3, 96), 0xBF810000],
        default_sa(), TABLES, 0, "unsupported group-clear operand or instruction at byte 8"),
    "refuse_load_nonzero_hi": (
        [mov(20, 4), mov(21, 6), *load(32, 10, 96), 0xBF810000],
        default_sa(), TABLES, 0, "unsupported group-clear operand or instruction at byte 8"),
    "refuse_s_and_wrong_literal": (with_word(base(), 7, 0xFC1), default_sa(), TABLES, 0,
                                   "unsupported group-clear operand or instruction at byte 24"),
    "refuse_s_and_non_tg_size_src": (
        with_word(base(), 6, 0x8700FF00 | (24 << 16) | 4), default_sa(), TABLES, 0,
        "unsupported group-clear operand or instruction at byte 24"),
    "refuse_lshr_wrong_imm": (with_word(base(), 9, 0x10081), default_sa(), TABLES, 0,
                              "unsupported group-clear operand or instruction at byte 32"),
    "refuse_lshr_dst_255": (with_word(base(), 8, 0xD70000FF), default_sa(), TABLES, 0,
                            "unsupported group-clear operand or instruction at byte 32"),
    "refuse_mbcnt_lo_wrong_operands": (with_word(base(), 11, 192), default_sa(), TABLES, 0,
                                       "unsupported group-clear operand or instruction at byte 40"),
    "refuse_mbcnt_lo_wrong_src": (with_word(base(), 11, 193 | (6 << 9)), default_sa(), TABLES, 0,
                                  "unsupported group-clear operand or instruction at byte 40"),
    "refuse_mbcnt_hi_wrong_operands": (with_word(base(), 13, 192), default_sa(), TABLES, 0,
                                       "unsupported group-clear operand or instruction at byte 48"),
    "refuse_mbcnt_hi_wrong_src": (
        with_word(base(), 13, 193 | ((256 + 10) << 9)), default_sa(), TABLES, 0,
        "unsupported group-clear operand or instruction at byte 48"),
    "refuse_store_wrong_args": (
        prefix() + [0xE2102000, 0x40000000 | (8 << 16) | (10 << 8) | 8, 0xBF810000],
        default_sa(), TABLES, 0, "unsupported group-clear operand or instruction at byte 60"),
    "refuse_store_offset_16": (
        [mov(20, 4), mov(21, 128), *load(32, 10, 96), *load(36, 10, 16),
         *sand(24, 6, 0xFC0), *lshr(10, 0x10080), *mbcnt_lo(7, 24),
         *mbcnt_hi(8, 7), 0xBF8CC07F, *store_desc(36), 0xBF810000],
        default_sa(), TABLES, 0, "unsupported group-clear operand or instruction at byte 60"),
    "refuse_store_non_descriptor": (
        prefix() + store(1, 8, 10) + [0xBF810000],
        default_sa(), TABLES, 0, "unsupported group-clear operand or instruction at byte 60"),
    "refuse_store_wrong_bin": (
        prefix() + store(8, 7, 10) + [0xBF810000],
        default_sa(), TABLES, 0, "unsupported group-clear operand or instruction at byte 60"),
    "refuse_store_wrong_zero": (
        prefix() + store(8, 8, 7) + [0xBF810000],
        default_sa(), TABLES, 0, "unsupported group-clear operand or instruction at byte 60"),
    "refuse_zero_clears": ([0xBF810000], default_sa(), TABLES, 0, "compute program has no clears"),
    "refuse_truncated": ([mov(20, 4)], default_sa(), TABLES, 0, "truncated compute request"),
    "refuse_truncated_load_imm": (
        [mov(20, 4), mov(21, 128), 0xF4080000 | (32 << 6) | 10],
        default_sa(), TABLES, 0, "truncated compute request"),
}

# name: (source anchor, replacement, control case, model flags to drop).
# Each anchor must occur exactly once in gfx1013_compute_clear.cpp, and
# the fragment must apply exactly this replacement; the model flags
# mirror it. The first five are the CMake controls; the last three are
# model-only mutations pinning guards the fragment does not mutate.
MUTATIONS = [
    ("entry_offset", "if(entry_offset%4)", "if(entry_offset%2)",
     "refuse_entry_offset_unaligned", {"entry_check": False}),
    ("sa24", " || read<uint32_t>(sa,24)!=((6u<<1)|(1u<<10))", "",
     "refuse_sa24_wrong", {"sa24_check": False}),
    ("s_and_literal", "word()==0xfc0", "word()!=0xfc0",
     "refuse_s_and_wrong_literal", {"sand_literal_check": False}),
    ("store_offset", " && !(resource.offset%32)", " && (resource.offset%32)",
     "refuse_store_offset_16", {"store_offset_check": False}),
    ("empty_stores", "if(stores.empty())", "if(stores.size()>1)",
     "refuse_zero_clears", {"empty_check": False}),
    ("load_imm", "(imm&0xfff00000)==0xfa000000", "true",
     "refuse_load_bad_imm", {"load_imm_check": False}),
    ("mbcnt_hi_src", "vector[source-gfx1013::operand::vgpr_base].kind==Kind::low_count", "true",
     "refuse_mbcnt_hi_wrong_src", {"mbcnt_hi_src_check": False}),
    ("store_bin", "vector[args&255].kind==Kind::bin", "true",
     "refuse_store_wrong_bin", {"store_bin_check": False}),
]

CMAKE_MUTATIONS = MUTATIONS[:5]

MUTANT_TARGETS = (
    "gfx1013_compute_clear_entry_offset_mut",
    "gfx1013_compute_clear_sa24_mut",
    "gfx1013_compute_clear_s_and_literal_mut",
    "gfx1013_compute_clear_store_offset_mut",
    "gfx1013_compute_clear_empty_stores_mut",
)

# Built from fragments so no drive-letter or Unix home path literal appears
# in this file.
_USER_PATH = re.compile("".join(
    (r"[A-Za-z]:", r"[/\\]", "Us", "ers", r"[/\\]", "|", "/", "ho", "me", r"/")))


def expected_hlsl(bindings, x=32, y=8, z=1):
    hlsl = ""
    for i in range(len(bindings)):
        hlsl += f"RWBuffer<uint> out{i} : register(u{i});\n"
    hlsl += f"[numthreads({x},{y},{z})]\nvoid main(uint bin:SV_GroupIndex){{\n"
    for i in range(len(bindings)):
        hlsl += f"out{i}[bin]=0;\n"
    hlsl += "}\n"
    return hlsl


def replay(words, sa, root, entry, *, entry_check=True, sa24_check=True,
           sand_literal_check=True, store_offset_check=True, empty_check=True,
           load_imm_check=True, mbcnt_hi_src_check=True, store_bin_check=True):
    """Transliteration of x2w::replay_group_clear over word lists.

    Root params are "table"/"cbv"/"srv" per root parameter, or None for
    an invalid root blob. Every refusal mirrors the C++ order, including
    the short-circuit reads: an s_and_b32 or v_lshrrev_b64 literal is
    only consumed once its destination and source have passed.
    """
    if entry_check and entry % 4:
        raise RuntimeError("unaligned entry offset")
    x = sa[3] & 0xFFFF
    y = sa[3] >> 16
    z = sa[4] & 0xFFFF
    if (not x or not y or not z or x * y * z != 256
            or (sa24_check and sa[6] != ((6 << 1) | (1 << 10)))):
        raise RuntimeError("unsupported group-clear entry layout")
    if root is None:
        raise RuntimeError("invalid compute root signature")
    if len(root) != 2:
        raise RuntimeError("expected two descriptor tables")
    scalar = {}
    vector = {}

    def write_scalar(reg, value):
        base = reg & ~3
        if scalar.get(base, ("unknown",))[0] == "descriptor":
            scalar[base] = ("unknown",)
        scalar[reg] = value

    for i, param in enumerate(root):
        if param != "table":
            raise RuntimeError("compute parameter is not a descriptor table")
        scalar[4 + i] = ("table", i)
    scalar[6] = ("tg_size",)
    code = struct.pack(f"<{len(words)}I", *words)
    pc = entry

    def word():
        nonlocal pc
        if pc + 4 > len(code):
            raise RuntimeError("truncated compute request")
        value = struct.unpack_from("<I", code, pc)[0]
        pc += 4
        return value

    stores = []
    while True:
        at = pc
        op = word()

        def require(ok):
            if not ok:
                raise RuntimeError(
                    f"unsupported group-clear operand or instruction at byte {at}")

        if op == 0xBF810000:
            break
        if (op >> 16) in (0xBFA0, 0xBFA1) or op == 0xBF8CC07F:
            continue
        if (op & 0xFF80FF00) == 0xBE800300:
            source = op & 255
            require(((op >> 16) & 127) < 102 and (source == 128 or source < 102))
            require(source == 128 or scalar.get(source, ("unknown",))[0] not in
                    ("descriptor", "unknown"))
            write_scalar((op >> 16) & 127,
                         ("zero",) if source == 128 else scalar[source])
        elif (op & ~0x1FFF) == 0xF4080000:
            base = (op & 63) * 2
            dst = (op >> 6) & 127
            imm = word()
            require(((imm & 0xFFF00000) == 0xFA000000 or not load_imm_check)
                    and dst + 3 < 102 and not (dst % 4)
                    and scalar.get(base, ("unknown",))[0] == "table"
                    and scalar.get(base + 1, ("unknown",))[0] == "zero")
            table = scalar[base]
            for reg in range(dst, dst + 4):
                scalar[reg] = ("unknown",)
            scalar[dst] = ("descriptor", table[1], imm & 0xFFFFF)
        elif (op & 0xFF80FF00) == 0x8700FF00:
            dst = (op >> 16) & 127
            src = op & 255
            if not (dst < 102 and src < 102
                    and scalar.get(src, ("unknown",))[0] == "tg_size"):
                require(False)
            literal = word()
            require(literal == 0xFC0 or not sand_literal_check)
            write_scalar(dst, ("wave_base",))
        elif (op & 0xFFFFFF00) == 0xD7000000:
            dst = op & 255
            if dst >= 255:
                require(False)
            require(word() == 0x10080)
            vector[dst] = vector[dst + 1] = ("zero",)
        elif (op >> 8) in (0xD76500, 0xD76600):
            operands = word()
            require((operands & 0xFFFC01FF) == 193)
            source = (operands >> 9) & 511
            low = (op >> 8) == 0xD76500
            if low:
                require(source < 128
                        and scalar.get(source, ("unknown",))[0] == "wave_base")
            else:
                require(source >= 256 and (vector.get(source - 256, ("unknown",))[0] == "low_count"
                                           or not mbcnt_hi_src_check))
            vector[op & 255] = ("low_count",) if low else ("bin",)
        elif op == 0xE2102000:
            args = word()
            require((args & 0xFFE00000) == 0x80000000)
            resource = scalar.get(((args >> 16) & 31) * 4, ("unknown",))
            require((vector.get(args & 255, ("unknown",))[0] == "bin"
                     or not store_bin_check)
                    and vector.get((args >> 8) & 255, ("unknown",))[0] == "zero"
                    and resource[0] == "descriptor"
                    and (not (resource[2] % 32) or not store_offset_check))
            stores.append(resource)
        else:
            require(False)
    if empty_check and not stores:
        raise RuntimeError("compute program has no clears")
    stores.sort(key=lambda value: (value[1], value[2]))
    bindings = []
    for value in stores:
        if bindings and value[1] == bindings[-1][0] and value[2] == bindings[-1][1]:
            continue
        bindings.append((value[1], value[2]))
    return bindings, expected_hlsl(bindings, x, y, z)


def outcome(name, **flags):
    """(is_valid, bindings_or_None, message_or_None) for a case."""
    words, sa, root, entry, _expected = CASES[name]
    try:
        bindings, hlsl = replay(words, sa, root, entry, **flags)
        return True, bindings, hlsl
    except RuntimeError as error:
        return False, None, str(error)


def fail(message):
    print(f"FAIL: {message}", file=sys.stderr)
    return 1


def main():
    errors = []
    source = SOURCE.read_text(encoding="utf-8")
    cpp = CPP.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    # The source keeps the contract the C++ check relies on.
    for needle in ("unaligned entry offset", "unsupported group-clear entry layout",
                   "invalid compute root signature", "expected two descriptor tables",
                   "compute parameter is not a descriptor table",
                   "compute program has no clears", "truncated compute request",
                   "unsupported group-clear operand or instruction at byte ",
                   "((6u<<1)|(1u<<10))", "0xfc0", "0x10080", "0xe2102000", "0xbf810000",
                   "resource.offset%32", "if(stores.empty())", "Kind::descriptor",
                   "Kind::tg_size", "Kind::wave_base", "Kind::low_count", "Kind::bin",
                   '#include "gfx1013_registers.h"',
                   "std::array<Value,gfx1013::reg::sgpr_count> scalar{};",
                   "source==gfx1013::operand::zero?Value{Kind::zero}:scalar[source]",
                   "source<gfx1013::reg::sgpr_count && scalar[source].kind==Kind::wave_base",
                   "source>=gfx1013::operand::vgpr_base &&"):
        if needle not in source:
            errors.append(f"src/gfx1013_compute_clear.cpp lost contract line {needle!r}")
    # The source names these codes; the header must keep their encodings.
    header = REGISTERS.read_text(encoding="utf-8")
    for (space, name), value in NAMED_CODES.items():
        found = named_codes(header, space).get(name)
        if found != value:
            errors.append(f"src/gfx1013_registers.h: {space}::{name} is {found!r}, expected {value}")

    # The C++ check builds synthetic requests, serializes the root
    # signature, calls the replay directly, and fails loudly.
    for needle in ('#include "gfx1013_compute_clear.h"',
                   '#include "shader_compute_request.h"',
                   "D3D12SerializeVersionedRootSignature", "replay_group_clear",
                   "x2w-startup-shader-29cs", "req_%016llx.c67", "FAIL: %s:",
                   "#include <initializer_list>", "remove_all",
                   "no dxc.exe is needed", "0xbf8cc07f", "0xbf810000",
                   "RWBuffer<uint> out0 : register(u0);",
                   "RWBuffer<uint> out2 : register(u2);",
                   "[numthreads(32,8,1)]", "32u | (8u << 16)", "mov_word(20, 4)",
                   "mov_word(33, 128)", "load_words(40, 11, 64)"):
        if needle not in cpp:
            errors.append(f"tests/gfx1013_compute_clear_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/gfx1013_compute_clear_check.cpp does not dispatch case {name!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if _USER_PATH.search(text):
            errors.append(f"{label} must have zero personal paths")
    # The fragment registers the binary, every case, and all five controls.
    for needle in ("add_executable(gfx1013_compute_clear_check",
                   "src/gfx1013_compute_clear.cpp src/shader_compute_request.cpp",
                   "target_compile_features(gfx1013_compute_clear_check PRIVATE cxx_std_17)",
                   "target_link_libraries(gfx1013_compute_clear_check PRIVATE d3d12)",
                   "CMAKE_CONFIGURE_DEPENDS src/gfx1013_compute_clear.cpp",
                   "gfx1013_compute_clear_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/gfx1013_compute_clear.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"gfx1013_compute_clear_{name}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_compute_clear.cmake does not register test gfx1013_compute_clear_{name}")
    for target in ("gfx1013_compute_clear_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_compute_clear.cmake does not define executable {target}")
        if f"target_link_libraries({target} PRIVATE d3d12)" not in fragment:
            errors.append(f"tests/cmake/gfx1013_compute_clear.cmake does not link {target} against d3d12")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each CMake mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control, _flags in CMAKE_MUTATIONS:
        if source.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {source.count(anchor)} times in gfx1013_compute_clear.cpp, expected exactly once")
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"gfx1013_compute_clear_{name}_mut"
        flat = re.sub(r"\s+", " ", fragment)
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("replay_group_clear", "valid_sorted_dedup", "valid_two_parameters",
                   "valid_entry_offset", "valid_noop_words", "valid_descriptor_rewrite",
                   "refuse_entry_offset_unaligned", "refuse_group_not_256",
                   "refuse_group_zero_dim", "refuse_sa24_wrong", "refuse_root_invalid",
                   "refuse_root_one_param", "refuse_root_three_params",
                   "refuse_root_cbv_param", "refuse_root_srv_param", "refuse_mov_bad_dst",
                   "refuse_mov_unknown_src", "refuse_mov_descriptor_src",
                   "refuse_load_unaligned_dst", "refuse_load_dst_too_high",
                   "refuse_load_bad_imm", "refuse_load_non_table", "refuse_load_nonzero_hi",
                   "refuse_s_and_wrong_literal", "refuse_s_and_non_tg_size_src",
                   "refuse_lshr_wrong_imm", "refuse_lshr_dst_255",
                   "refuse_mbcnt_lo_wrong_operands", "refuse_mbcnt_lo_wrong_src",
                   "refuse_mbcnt_hi_wrong_operands", "refuse_mbcnt_hi_wrong_src",
                   "refuse_store_wrong_args", "refuse_store_offset_16",
                   "refuse_store_non_descriptor", "refuse_store_wrong_bin",
                   "refuse_store_wrong_zero", "refuse_zero_clears", "refuse_truncated",
                   "refuse_truncated_load_imm", "entry_offset_mut", "sa24_mut",
                   "s_and_literal_mut", "store_offset_mut", "empty_stores_mut",
                   "ctest --preset dev --no-tests=error -R '^gfx1013_compute_clear'"):
        if needle not in doc:
            errors.append(f"docs/experiments/gfx1013-compute-clear.md is missing {needle!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/gfx1013_compute_clear_meta_check.py":
        errors.append("tests/checks/python-linux/gfx1013_compute_clear.txt must list exactly this check")

    # Model: every case matches its expectation under the correct function.
    for name, (_words, _sa, _root, _entry, expected) in CASES.items():
        valid, bindings, message = outcome(name)
        if isinstance(expected, list):
            if not valid or bindings != expected or message != expected_hlsl(expected):
                errors.append(f"model: case {name} returned valid={valid} bindings={bindings} "
                              f"hlsl={message!r}, expected bindings={expected}")
        else:
            if valid or expected not in (message or ""):
                errors.append(f"model: case {name} returned valid={valid} message={message!r}, "
                              f"expected refusal containing {expected!r}")

    # Mutation audit: each mutant must flip exactly its control case.
    killed = 0
    for name, _anchor, _replacement, control, flags in MUTATIONS:
        _words, _sa, _root, _entry, expected = CASES[control]
        valid, bindings, message = outcome(control, **flags)
        if isinstance(expected, list):
            flipped = not valid or bindings != expected
        else:
            flipped = valid or expected not in (message or "")
        if not flipped:
            errors.append(f"mutation {name} survived: control case {control} still returns {expected}")
        else:
            killed += 1

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: gfx1013 compute clear: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
