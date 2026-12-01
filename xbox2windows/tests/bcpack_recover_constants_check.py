#!/usr/bin/env python3
"""Unit, boundary, CLI/refusal and mutation tests for tools/bcpack_recover_constants.py (Refs #1149).

The script under test reproduces BCPack format constants with chosen
synthetic lane streams: it parses the BC6H wire descriptors from the
pinned public DirectXTex BC6HBC7.cpp, queries the development oracle
(BCPack.dll plus the source-built bridge) for BC1/BC2/BC6H lane streams,
and writes the recovered tables as a C++ header. The source itself is
unchanged by this change; only tests are added.

The script has no parse_bytes/parse_ints/extract_array helpers and no
probability-step recovery: those belong to other files. What this suite
covers is the script as it actually stands -- its constants, the
interleave/split lane helpers, colour/unpack6 field decoding, the
wire-descriptor parser with its pinned SHA-256 gate, the initializer
and write_tables emitters, the oracle query path, the real CLI, and a
full main() pipeline run.

Loading the script directly would run its top level: argparse with
four required arguments, two ctypes CDLL loads, and
wire_descriptors() against the pinned (unbundled) BC6HBC7.cpp. So the
suite loads it in isolation instead: it parses the real source with
ast, executes only the import statements, the N/PER/LINE/BC6_BITS
assignments and the function definitions, and injects fakes for the
rest (args, DESC, enc/dec/encoder, and -- for the positive parser
cases only -- a hashlib stub that reports the pinned digest, so the
SHA-256 gate itself stays testable separately as a refusal). Every
mutation below is applied to a real copy of the script and loaded the
same way, so there are no model-only mutants. Temporary directories
are registered in _TEMPDIRS and removed in the finally block of
main(), whether the run passes or fails.

--mutate <name> follows the CTest WILL_FAIL TRUE convention used by
the C++ checks: it runs the control case against the mutated copy and
exits non-zero when the control catches the mutation (killed), and
exits 0 when the control still passes (survived). The plain run
exits 0 only when every case passes and every mutation is killed.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/bcpack_recover_constants_check.py
/tmp/pe-env/bin/python -B tests/bcpack_recover_constants_check.py <case>
/tmp/pe-env/bin/python -B tests/bcpack_recover_constants_check.py --mutate <name>
/tmp/pe-env/bin/python -B tests/bcpack_recover_constants_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution awaits Windows verification:

ctest --preset dev --no-tests=error -R '^bcpack_recover_constants' -V
"""

import ast
import contextlib
import ctypes as c
import io
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tools" / "bcpack_recover_constants.py"
SOURCE_TEXT = SOURCE.read_text(encoding="utf-8")
PINNED_SHA = "187434fab12351df0f875ae09390981034e8479159a6f4aaaf0904f007182b8a"
PINNED_REV = "a8e5dbf42909aeeb9fcf9c2ae399ae3c06737379"

COUNT = 0
_TEMPDIRS = []


def check(condition, label):
    global COUNT
    COUNT += 1
    if not condition:
        raise AssertionError(f"bcpack_recover_constants: {label}")


def expect_error(func, exc_type, substring, label):
    """Run func(); it must raise exc_type whose message holds substring."""
    try:
        func()
    except exc_type as exc:
        check(substring in str(exc), f"{label}: {exc!r} lacks {substring!r}")
        return
    except Exception as exc:  # a different failure is still a failure
        raise AssertionError(
            f"{label}: expected {exc_type.__name__} containing "
            f"{substring!r}, got {type(exc).__name__}: {exc}") from exc
    raise AssertionError(
        f"{label}: expected {exc_type.__name__} containing {substring!r}")


def make_tempdir():
    tmp = tempfile.TemporaryDirectory()
    _TEMPDIRS.append(tmp)
    return Path(tmp.name)


# ------------------------------------------------------------ isolated load

def load_source(text, args=None, desc=None, enc=None, dec=None,
                encoder=None, stub_sha=False):
    """Exec only the imports, constants and functions of the script.

    The top level (argparse, CDLL loads, DESC = wire_descriptors()) is
    never executed. Callers inject whatever the functions under test
    need through the keyword arguments.
    """
    tree = ast.parse(text)
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            keep.append(node)
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("N", "PER", "LINE", "BC6_BITS")):
            keep.append(node)
        elif isinstance(node, ast.FunctionDef):
            keep.append(node)
    module = types.ModuleType("bcpack_recover_constants_isolated")
    exec(compile(ast.Module(body=keep, type_ignores=[]),
                 str(SOURCE), "exec"), module.__dict__)
    if args is not None:
        module.args = args
    if desc is not None:
        module.DESC = desc
    if enc is not None:
        module.enc = enc
    if dec is not None:
        module.dec = dec
    if encoder is not None:
        module.encoder = encoder
    if stub_sha:
        module.hashlib = _FakeHashlib()
    return module


class _PinnedDigest:
    def hexdigest(self):
        return PINNED_SHA


class _FakeHashlib:
    """Reports the pinned digest so the parser past the SHA-256 gate runs.

    Only the positive wire-descriptor cases use this. The gate itself
    is covered separately, with the real hashlib, by wire_sha_refusal.
    """

    def sha256(self, data):
        return _PinnedDigest()


def default_args(ref=None, output=None, goldens=None):
    return SimpleNamespace(
        sdk=Path("BCPack.dll"), bridge=Path("bcpack_oracle_bridge.dll"),
        bc6_reference=ref if ref is not None else Path("BC6HBC7.cpp"),
        output=output if output is not None else Path("out.inl"),
        storage_goldens=goldens)


# ------------------------------------------------------- synthetic fixtures

def make_desc():
    """Synthetic BC6H wire descriptors: 15 modes, endpoint fields first.

    Each mode holds the twelve endpoint fields (RW/RX/RY/RZ, GW/GX/GY/GZ,
    BW/BX/BY/BZ) at bit positions 0..11 with one stored bit each, and
    ("M", 0) filler elsewhere. Modes 1..10 keep 82 pairs, modes 11..14
    keep 65, matching the lengths wire_descriptors() itself produces.
    """
    desc = [[]]
    fields = [("RW", 0), ("RX", 1), ("RY", 2), ("RZ", 3),
              ("GW", 0), ("GX", 1), ("GY", 2), ("GZ", 3),
              ("BW", 0), ("BX", 1), ("BY", 2), ("BZ", 3)]
    for mode in range(1, 15):
        pairs = [("M", 0)] * (82 if mode <= 10 else 65)
        for i, (field, bit) in enumerate(fields):
            pairs[i] = (field, bit)
        desc.append(pairs)
    return desc


def mode_block(mode, pairs):
    body = "\n".join("    {%s, %d}," % (field, bit) for field, bit in pairs)
    return "{ // Mode %d\n%s\n}," % (mode, body)


def wire_text(modes=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)):
    """Synthetic BC6HBC7.cpp fragment with one block per mode in modes.

    Modes 13/14 carry RW/GW/BW high bits out of order, so the parser's
    ascending sort is observable.
    """
    blocks = []
    for mode in modes:
        pairs = [("M", 0)] * 82
        if mode in (13, 14):
            pairs[0] = ("RW", 12)
            pairs[1] = ("RW", 10)
            pairs[2] = ("RW", 11)
            pairs[3] = ("GW", 11)
            pairs[4] = ("GW", 10)
            pairs[5] = ("BW", 10)
            pairs[6] = ("BW", 12)
        blocks.append(mode_block(mode, pairs))
    return ("// synthetic DirectXTex fragment\n"
            "const D3DX_BC6H::ModeDescriptor D3DX_BC6H::ms_aDesc[] = {\n"
            + "\n".join(blocks)
            + "\n};\n// Mode, Partitions, Transformed, IndexPrec\n"
            + "// tail\n")


def write_ref(text):
    root = make_tempdir()
    ref = root / "BC6HBC7.cpp"
    ref.write_text(text, encoding="utf-8")
    return ref


def make_tables(mod):
    """Synthetic tables dict shaped like the one main() builds."""
    ranks = [[i % 4, (i + 1) % 4, 0, 0] for i in range(256)]
    rows12 = [{"ep": [0, 1, 2, 3, 4, 5], "ix": [0] * 16}
              for _ in range(255)]
    rows2 = [{"alpha": [8] * 16, "ep": [0, 1, 2, 3, 4, 5], "ix": [0] * 16}
             for _ in range(255)]
    rows6 = [{"ep": [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]],
              "ix": [0] * 16} for _ in range(255)]
    wire = [[]]
    for mode in range(1, 15):
        row = [("M", 0)] * 82
        if mode == 1:
            row[0] = ("M", 0)
            row[1] = ("D", 3)
            row[2] = ("RW", 5)
            row[3] = ("GX", 7)
            row[4] = ("BZ", 2)
        wire.append(row)
    return {"bc1_ranks": ranks, "bc2_ranks": ranks,
            "bc1_dictionary": rows12, "bc2_dictionary": rows2,
            "bc6_dictionary": rows6, "bc6_bits": mod.BC6_BITS,
            "bc6_wire": wire}


# ------------------------------------------------------------- oracle fakes

CANNED = {1: b"\x00" * 8, 2: b"\x00" * 16, 6: b"\x00" * 16}


def fake_enc(fmt, symbols, per, packed, size):
    return 32


def fake_dec(fmt, ptr, size, packed, n):
    addr = ptr if isinstance(ptr, int) else c.addressof(ptr)
    canned = CANNED[fmt]
    block = canned if size <= len(canned) else canned + b"\x00" * (size - len(canned))
    c.memmove(addr, block, size)
    return 0


def corrupt_dec(fmt, ptr, size, packed, n):
    """Overwrite the leading guard bytes query() must refuse."""
    addr = ptr if isinstance(ptr, int) else c.addressof(ptr)
    c.memmove(addr - 16, b"\x00" * (size + 16), size + 16)
    return 0


class _FakeStorageSymbols:
    def __call__(self, fmt, symbols, count):
        return 128


class _FakeEncoder:
    def __init__(self):
        self.storage_symbols = _FakeStorageSymbols()


# ------------------------------------------------------------------- cases

def test_constants(mod=None):
    if mod is None:
        mod = load_source(SOURCE_TEXT)
    check(mod.N == {1: 12, 2: 15, 3: 12, 4: 12, 5: 12, 6: 16, 7: 16},
          f"N {mod.N}")
    check(mod.PER == {1: 1, 2: 2, 3: 2, 4: 1, 5: 2, 6: 2, 7: 2},
          f"PER {mod.PER}")
    check(mod.LINE == [0, 3, 1, 2], f"LINE {mod.LINE}")
    check(mod.BC6_BITS == [[0] * 4, [10, 5, 5, 5], [7, 6, 6, 6],
                           [11, 5, 4, 4], [11, 4, 5, 4], [11, 4, 4, 5],
                           [9, 5, 5, 5], [8, 6, 5, 5], [8, 5, 6, 5],
                           [8, 5, 5, 6], [6, 6, 6, 6], [10, 10, 10, 10],
                           [11, 9, 9, 9], [12, 8, 8, 8], [16, 4, 4, 4]],
          f"BC6_BITS {mod.BC6_BITS}")


def test_interleave_split(mod=None):
    if mod is None:
        mod = load_source(SOURCE_TEXT)
    check(mod.interleave(0xF, 0) == 0x55, "interleave(0xF, 0) is 0x55")
    check(mod.interleave(0, 0xF) == 0xAA, "interleave(0, 0xF) is 0xAA")
    check(mod.interleave(0xF, 0xF) == 0xFF, "interleave(0xF, 0xF) is 0xFF")
    check(mod.interleave(0, 0) == 0, "interleave(0, 0) is 0")
    check(mod.interleave(0x1F, 0) == 0x55,
          "interleave keeps only the low 4 bits of each lane")
    check(mod.split(0x55) == [0xF, 0], "split(0x55) is [0xF, 0]")
    check(mod.split(0xAA) == [0, 0xF], "split(0xAA) is [0, 0xF]")
    check(mod.split(0) == [0, 0], "split(0) is [0, 0]")
    for a in range(16):
        for b in range(16):
            check(mod.split(mod.interleave(a, b)) == [a, b],
                  f"split/interleave round trip for ({a}, {b})")


def test_colour(mod=None):
    if mod is None:
        mod = load_source(SOURCE_TEXT)
    a = (5 << 11) | (7 << 5) | 9
    b = (1 << 11) | (2 << 5) | 3
    word = 1 | (2 << 2) | (3 << 4)
    raw = (a.to_bytes(2, "little") + b.to_bytes(2, "little")
           + word.to_bytes(4, "little"))
    check(mod.colour(raw) == ([5, 7, 9, 1, 2, 3],
                              [3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
          f"colour {mod.colour(raw)}")
    check(mod.colour(b"\x00" * 8) == ([0] * 6, [0] * 16),
          "colour of zero bytes is all zeros")
    check(mod.colour(b"\xff" * 8) == ([31, 63, 31, 31, 63, 31], [2] * 16),
          "colour of 0xff bytes is max endpoints and all indices 2")


def test_unpack6(mod=None):
    if mod is None:
        mod = load_source(SOURCE_TEXT, desc=make_desc())
    word = 0xFFF | (1 << 82)
    ep, ix = mod.unpack6(word.to_bytes(16, "little"), 2)
    check(ep == [[33280, 33280, 33280], [34816, 34816, 34816],
                [36864, 36864, 36864], [40960, 40960, 40960]],
          f"unpack6 mode 2 endpoints {ep}")
    check(ix == [40960] + [32768] * 15, f"unpack6 mode 2 indices {ix}")
    word11 = 0xFFF | (1 << 65)
    ep11, ix11 = mod.unpack6(word11.to_bytes(16, "little"), 11)
    check(ep11 == [[32832, 32832, 32832], [32896, 32896, 32896],
                  [0, 0, 0], [0, 0, 0]],
          f"unpack6 mode 11 endpoints {ep11}")
    check(ix11 == [36864] + [32768] * 15, f"unpack6 mode 11 indices {ix11}")
    ep14, _ = mod.unpack6(word11.to_bytes(16, "little"), 14)
    check(ep14[2] == [0, 0, 0] and ep14[3] == [0, 0, 0],
          "unpack6 mode > 10 leaves endpoints 2 and 3 at zero")
    ep0, ix0 = mod.unpack6(b"\x00" * 16, 0)
    check(ep0 == [[0x8000] * 3] * 4 and ix0 == [0x8000] * 16,
          "unpack6 mode 0 (empty descriptor, zero bits) is all 0x8000")
    expect_error(lambda: mod.unpack6(b"\x00" * 16, 15), IndexError, "",
                 "unpack6 mode 15 is out of range")


def test_wire_sha_refusal(mod=None):
    if mod is None:
        ref = write_ref(wire_text())
        mod = load_source(SOURCE_TEXT, args=default_args(ref=ref))
    expect_error(mod.wire_descriptors, ValueError,
                 "DirectXTex reference does not match pinned " + PINNED_REV,
                 "wire_descriptors SHA-256 refusal")


def test_wire_markers_refusal(mod=None):
    if mod is None:
        ref = write_ref("// no descriptor table here\n")
        mod = load_source(SOURCE_TEXT, args=default_args(ref=ref),
                          stub_sha=True)
    expect_error(mod.wire_descriptors, IndexError, "",
                 "wire_descriptors without ms_aDesc marker")
    ref = write_ref("// also no descriptor table here\n")
    mod2 = load_source(SOURCE_TEXT, args=default_args(ref=ref),
                       stub_sha=True)
    expect_error(mod2.wire_descriptors, IndexError, "",
                 "wire_descriptors without ms_aDesc marker (second file)")


def test_wire_parse(mod=None):
    if mod is None:
        ref = write_ref(wire_text())
        mod = load_source(SOURCE_TEXT, args=default_args(ref=ref),
                          stub_sha=True)
    desc = mod.wire_descriptors()
    check(len(desc) == 15, f"wire_descriptors returns 15 modes, got {len(desc)}")
    check(len(desc[1]) == 82, "mode 1 keeps 82 pairs")
    check(len(desc[10]) == 82, "mode 10 keeps 82 pairs")
    check(len(desc[11]) == 65, "mode 11 keeps 65 pairs")
    check(len(desc[12]) == 65, "mode 12 keeps 65 pairs")
    check(len(desc[14]) == 65, "mode 14 keeps 65 pairs")
    check(desc[1][:3] == [("M", 0)] * 3, "mode 1 filler pairs are M/0")
    check([b for f, b in desc[13] if f == "RW"] == [10, 11, 12],
          "mode 13 RW high bits are sorted ascending")
    check([b for f, b in desc[13] if f == "GW"] == [10, 11],
          "mode 13 GW high bits are sorted ascending")
    check([b for f, b in desc[13] if f == "BW"] == [10, 12],
          "mode 13 BW high bits are sorted ascending")
    check([b for f, b in desc[14] if f == "RW"] == [10, 11, 12],
          "mode 14 RW high bits are sorted ascending")


def test_wire_parse_refusals(mod=None):
    if mod is None:
        mod = load_source(SOURCE_TEXT, stub_sha=True)
    ref = write_ref(
        "// synthetic DirectXTex fragment\n"
        "const D3DX_BC6H::ModeDescriptor D3DX_BC6H::ms_aDesc[] = {\n"
        + mode_block(1, [("M", 0)] * 81)
        + "\n};\n// Mode, Partitions, Transformed, IndexPrec\n")
    mod.args = default_args(ref=ref)
    expect_error(mod.wire_descriptors, AssertionError, "",
                 "wire_descriptors with 81 pairs in mode 1")
    ref = write_ref(
        "// synthetic DirectXTex fragment\n"
        "const D3DX_BC6H::ModeDescriptor D3DX_BC6H::ms_aDesc[] = {\n"
        + mode_block(2, [("M", 0)] * 82)
        + "\n};\n// Mode, Partitions, Transformed, IndexPrec\n")
    mod.args = default_args(ref=ref)
    expect_error(mod.wire_descriptors, AssertionError, "",
                 "wire_descriptors with mode 2 first")
    ref = write_ref(wire_text(modes=tuple(range(1, 14))))
    mod.args = default_args(ref=ref)
    expect_error(mod.wire_descriptors, AssertionError, "",
                 "wire_descriptors with only 13 modes")
    ref = write_ref(
        "// synthetic DirectXTex fragment\n"
        "const D3DX_BC6H::ModeDescriptor D3DX_BC6H::ms_aDesc[] = {\n"
        "};\n// Mode, Partitions, Transformed, IndexPrec\n")
    mod.args = default_args(ref=ref)
    expect_error(mod.wire_descriptors, AssertionError, "",
                 "wire_descriptors with no mode blocks")


def test_initializer(mod=None):
    if mod is None:
        mod = load_source(SOURCE_TEXT)
    check(mod.initializer([[1, 2], [3]]) == "{ { 1, 2 }, { 3 } }",
          "initializer nests lists")
    check(mod.initializer([1, 2, 3]) == "{ 1, 2, 3 }",
          "initializer joins scalars")
    check(mod.initializer([]) == "{  }", "initializer of [] is '{  }'")
    check(mod.initializer([[[1]]]) == "{ { { 1 } } }",
          "initializer nests three levels")
    check(mod.initializer([-1, 255]) == "{ -1, 255 }",
          "initializer keeps negative and 255 values")


def test_write_tables(mod=None):
    if mod is None:
        mod = load_source(SOURCE_TEXT)
    root = make_tempdir()
    out = root / "out.inl"
    mod.write_tables(make_tables(mod), out)
    text = out.read_text(encoding="utf-8")
    check("\r" not in text, "write_tables emits LF newlines only")
    check(text.endswith("};\n"), "write_tables ends with '};\\n'")
    for line in ("// BCPack format constants reconstructed with synthetic lane streams.",
                 "// No SDK binaries or title data are embedded. See docs/experiments/bcpack-standalone.md.",
                 "// BC6H wire descriptors adapt the MIT-licensed Microsoft DirectXTex BC6HBC7.cpp.",
                 "// Copyright (c) Microsoft Corporation. All rights reserved.",
                 "// SPDX-License-Identifier: MIT",
                 "struct Bc1FullState { uint8_t ep[6]; uint8_t ix[16]; };",
                 "struct Bc2State { uint8_t alpha[16]; uint8_t ep[6]; uint8_t ix[16]; };",
                 "struct Bc6State { uint16_t ep[4][3]; uint16_t ix[16]; };",
                 "struct Bc6WireBit { uint8_t field; uint8_t bit; };",
                 "inline constexpr uint8_t BC1_POSITION_RANK[256][4] = {",
                 "inline constexpr uint8_t BC2_POSITION_RANK[256][4] = {",
                 "inline constexpr Bc1FullState BC1_FULL_DICTIONARY[255] = {",
                 "inline constexpr Bc2State BC2_FULL_DICTIONARY[255] = {",
                 "inline constexpr Bc6State BC6_DICTIONARY[255] = {",
                 "inline constexpr uint8_t BC6_ENDPOINT_BITS[15][4] = {",
                 "// 0 = mode bit, 1 = partition bit; 2 + 3 * endpoint + channel = endpoint bit.",
                 "inline constexpr Bc6WireBit BC6_WIRE[14][82] = {"):
        check(line in text, f"write_tables is missing {line!r}")
    check("    { 0, 1, 0, 0 }," in text, "write_tables first rank row")
    check("    { 10, 5, 5, 5 }," in text, "write_tables mode 1 endpoint bits")
    check("    { { 0, 1, 2, 3, 4, 5 }, { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } },"
          in text, "write_tables first BC1 dictionary row")
    check("        { 0, 0 }, { 1, 3 }, { 2, 5 }, { 6, 7 }, { 13, 2 }, { 0, 0 }, { 0, 0 }, { 0, 0 }, { 0, 0 }, { 0, 0 },"
          in text, "write_tables first BC6 wire chunk pins M/D/RW/GX/BZ fields")
    lines = text.splitlines()
    rank_head = lines.index("inline constexpr uint8_t BC1_POSITION_RANK[256][4] = {")
    check(lines[rank_head + 1:rank_head + 257][-1].endswith("},"),
          "write_tables emits 256 BC1 rank rows")
    check(lines.count("    { // Mode 1") == 1, "write_tables emits Mode 1 once")


def test_query(mod=None):
    if mod is None:
        mod = load_source(SOURCE_TEXT, desc=make_desc(), enc=fake_enc,
                          dec=fake_dec)
    seen = []

    def recording_enc(fmt, symbols, per, packed, size):
        seen.append((fmt, list(symbols), per))
        return fake_enc(fmt, symbols, per, packed, size)

    mod.enc = recording_enc
    check(mod.query(1, ep=3, ix=5, rank=7) == b"\x00" * 8,
          "query fmt 1 returns the oracle block")
    check(seen[-1] == (1, [3, 5, 0, 0, 0, 0, 0, 0, 7, 7, 7, 7], 1),
          f"query fmt 1 lane symbols {seen[-1]}")
    check(mod.query(2, ep=0, ix=0, rank=9) == b"\x00" * 16,
          "query fmt 2 returns the oracle block")
    check(seen[-1] == (2, [0] * 26 + [9] * 4, 2),
          f"query fmt 2 lane symbols {seen[-1]}")
    check(mod.query(6, ep=4, ix=2, mode=14) == b"\x00" * 16,
          "query fmt 6 returns the oracle block")
    check(seen[-1][0] == 6 and seen[-1][1][:4] == [2, 0, 0, 1]
          and seen[-1][1][30] == 13 and seen[-1][2] == 2,
          f"query fmt 6 lane symbols {seen[-1]}")
    check(mod.query(1, ep=0, ix=0) == b"\x00" * 8,
          "query defaults are ep 0, ix 0, mode 11, rank 0")
    mod.enc = lambda *args: 0
    expect_error(lambda: mod.query(1), AssertionError, "encode",
                 "query refuses a zero-length encode")
    mod.enc = fake_enc
    mod.dec = lambda *args: -1
    expect_error(lambda: mod.query(1), AssertionError, "0xffffffff",
                 "query refuses a negative oracle result")


def test_query_sentinel(mod=None):
    if mod is None:
        mod = load_source(SOURCE_TEXT, desc=make_desc(), enc=fake_enc,
                          dec=corrupt_dec)
    expect_error(lambda: mod.query(1), AssertionError, "",
                 "query refuses oracle output that overwrites the guard bytes")


def test_cli(mod=None):
    def run(argv):
        return subprocess.run([sys.executable, "-B", str(SOURCE)] + argv,
                              capture_output=True, text=True, timeout=60)

    result = run(["--help"])
    check(result.returncode == 0, f"CLI --help exits 0, got {result.returncode}")
    for needle in ("--sdk", "--bridge", "--bc6-reference", "--output",
                   "Reproduce BCPack format constants"):
        check(needle in result.stdout, f"CLI --help mentions {needle!r}")
    result = run([])
    check(result.returncode == 2, f"CLI with no args exits 2, got {result.returncode}")
    check("the following arguments are required" in result.stderr
          and "--sdk" in result.stderr and "--output" in result.stderr,
          "CLI with no args names the required arguments")
    result = run(["--sdk", "BCPack.dll"])
    check(result.returncode == 2
          and "the following arguments are required" in result.stderr
          and "--bridge" in result.stderr,
          "CLI with only --sdk names the remaining required arguments")
    result = run(["--sdk", "BCPack.dll", "--bridge", "bridge.dll",
                  "--bc6-reference", "BC6HBC7.cpp", "--output", "out.inl",
                  "--bogus"])
    check(result.returncode == 2 and "unrecognized arguments: --bogus"
          in result.stderr, "CLI refuses an unknown argument")
    root = make_tempdir()
    result = run(["--sdk", str(root / "missing.dll"),
                  "--bridge", str(root / "missing-bridge.dll"),
                  "--bc6-reference", str(root / "missing.cpp"),
                  "--output", str(root / "out.inl")])
    check(result.returncode == 1
          and ("FileNotFoundError" in result.stderr or "OSError" in result.stderr),
          f"CLI with a missing oracle DLL exits 1 with FileNotFoundError or OSError: {result.stderr[-200:]}")


def _run_main(tmp, goldens):
    out = tmp / "out.inl"
    gold = tmp / "gold.h" if goldens else None
    mod = load_source(SOURCE_TEXT, desc=make_desc(), enc=fake_enc,
                      dec=fake_dec, encoder=_FakeEncoder(),
                      args=default_args(output=out, goldens=gold))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod.main()
    return out, gold, buf.getvalue()


def test_main_pipeline(mod=None):
    root = make_tempdir()
    out, gold, stdout = _run_main(root, goldens=True)
    for line in ("BC1: 256 quadrant ranks and 255 predictor entries recovered",
                 "BC2: 256 quadrant ranks and 255 predictor entries recovered",
                 "BC6H: 255 predictor entries recovered"):
        check(line in stdout, f"main prints {line!r}")
    text = out.read_text(encoding="utf-8")
    check(out.stat().st_size > 100000, "main writes a full-size table file")
    for needle in ("inline constexpr uint8_t BC1_POSITION_RANK[256][4] = {",
                   "inline constexpr Bc1FullState BC1_FULL_DICTIONARY[255] = {",
                   "inline constexpr Bc2State BC2_FULL_DICTIONARY[255] = {",
                   "inline constexpr Bc6State BC6_DICTIONARY[255] = {",
                   "inline constexpr uint8_t BC6_ENDPOINT_BITS[15][4] = {",
                   "inline constexpr Bc6WireBit BC6_WIRE[14][82] = {"):
        check(needle in text, f"main output contains {needle!r}")
    gold_text = gold.read_text(encoding="utf-8")
    check("BC2_STORAGE_EXPECTED[64]" in gold_text,
          "main storage goldens contain BC2")
    check("BC6_STORAGE_EXPECTED[64]" in gold_text,
          "main storage goldens contain BC6")
    check("// GDK 1.2603.3.0 golden BC blocks from random_symbols(fmt,4,0x7700+fmt)."
          in gold_text, "main storage goldens header")


def test_main_no_goldens(mod=None):
    root = make_tempdir()
    out, gold, stdout = _run_main(root, goldens=False)
    check(gold is None and out.exists(), "main without goldens still writes tables")
    check("BC6H: 255 predictor entries recovered" in stdout,
          "main without goldens still reports BC6H")


# ------------------------------------------------------------------ cases

CASES = (
    "constants",
    "interleave_split",
    "colour",
    "unpack6",
    "wire_sha_refusal",
    "wire_markers_refusal",
    "wire_parse",
    "wire_parse_refusals",
    "initializer",
    "write_tables",
    "query",
    "query_sentinel",
    "cli",
    "main_pipeline",
    "main_no_goldens",
)

_TESTS = {
    "constants": test_constants,
    "interleave_split": test_interleave_split,
    "colour": test_colour,
    "unpack6": test_unpack6,
    "wire_sha_refusal": test_wire_sha_refusal,
    "wire_markers_refusal": test_wire_markers_refusal,
    "wire_parse": test_wire_parse,
    "wire_parse_refusals": test_wire_parse_refusals,
    "initializer": test_initializer,
    "write_tables": test_write_tables,
    "query": test_query,
    "query_sentinel": test_query_sentinel,
    "cli": test_cli,
    "main_pipeline": test_main_pipeline,
    "main_no_goldens": test_main_no_goldens,
}


# -------------------------------------------------------------- mutations

def _control_sha(mod):
    test_wire_sha_refusal(mod)


def _control_interleave(mod):
    test_interleave_split(mod)


def _control_colour(mod):
    test_colour(mod)


def _control_unpack6(mod):
    test_unpack6(mod)


def _control_wire_sort(mod):
    test_wire_parse(mod)


def _control_write_tables(mod):
    test_write_tables(mod)


def _control_query_sentinel(mod):
    test_query_sentinel(mod)


# name, anchor (exactly once in tools/bcpack_recover_constants.py),
# replacement, control, loader kwargs for the mutated module.
MUTATIONS = [
    ("sha_gate_inverted",
     'hashlib.sha256(source).hexdigest() !=',
     'hashlib.sha256(source).hexdigest() ==',
     _control_sha, {}),
    ("interleave_swapped",
     "((a>>k&1)<<(2*k)) | ((b>>k&1)<<(2*k+1))",
     "((b>>k&1)<<(2*k)) | ((a>>k&1)<<(2*k+1))",
     _control_interleave, {}),
    ("line_order_changed",
     "LINE = [0, 3, 1, 2]",
     "LINE = [0, 1, 3, 2]",
     _control_colour, {}),
    ("unpack6_bias_dropped",
     "((value-(1<<(bits-1))) << (16-bits))&65535",
     "(value << (16-bits))&65535",
     _control_unpack6, {"desc": make_desc()}),
    ("wire_sort_dropped",
     "sorted(pairs[i][1] for i in positions)",
     "[pairs[i][1] for i in positions]",
     _control_wire_sort, {}),
    ("bc6_wire_field_scaled",
     "2+3*'WXYZ'.index(f[1])+'RGB'.index(f[0])",
     "2+2*'WXYZ'.index(f[1])+'RGB'.index(f[0])",
     _control_write_tables, {}),
    ("query_sentinel_dropped",
     "assert out.raw[:16] == b'\\xa5'*16 and out.raw[-16:] == b'\\xa5'*16",
     "assert True",
     _control_query_sentinel,
     {"desc": make_desc(), "enc": fake_enc, "dec": corrupt_dec}),
]


def load_mutated(name, anchor, replacement, overrides):
    check(SOURCE_TEXT.count(anchor) == 1,
          f"mutation {name}: anchor is not unique in bcpack_recover_constants.py")
    mutated = SOURCE_TEXT.replace(anchor, replacement, 1)
    check(mutated != SOURCE_TEXT,
          f"mutation {name}: replacement changed nothing")
    kwargs = dict(overrides)
    if name in ("sha_gate_inverted", "wire_sort_dropped"):
        kwargs["args"] = default_args(ref=write_ref(wire_text()))
    if name == "wire_sort_dropped":
        kwargs["stub_sha"] = True
    return load_source(mutated, **kwargs)


def run_mutations(names=None):
    """Run controls against mutated copies; return the killed names.

    A control that raises (an AssertionError) means the mutant did not
    pass it, so the mutation is killed. A control that returns
    normally means the mutation survived.
    """
    wanted = MUTATIONS if names is None else [
        item for item in MUTATIONS if item[0] in names]
    check(len(wanted) == len(names or MUTATIONS),
          f"unknown mutation name in {names}")
    killed = []
    survived = []
    for name, anchor, replacement, control, overrides in wanted:
        module = load_mutated(name, anchor, replacement, overrides)
        try:
            control(module)
        except AssertionError:
            killed.append(name)
        else:
            survived.append(name)
    check(not survived, f"mutations survived: {survived}")
    return killed


def run_all_tests():
    for name in CASES:
        _TESTS[name]()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if args and args[0] == "--mutate":
            if len(args) != 2 or args[1] not in [item[0] for item in MUTATIONS]:
                print("usage: bcpack_recover_constants_check.py [--mutate <name>]")
                print("mutations: " + ", ".join(item[0] for item in MUTATIONS))
                return 2
            name, anchor, replacement, control, overrides = [
                item for item in MUTATIONS if item[0] == args[1]][0]
            module = load_mutated(name, anchor, replacement, overrides)
            try:
                control(module)
            except AssertionError as exc:
                print(f"bcpack_recover_constants: mutation {name} killed: {exc}",
                      file=sys.stderr)
                return 1
            print(f"bcpack_recover_constants: mutation {name} SURVIVED",
                  file=sys.stderr)
            return 0
        if len(args) == 1 and args[0] in _TESTS:
            _TESTS[args[0]]()
            print(f"bcpack_recover_constants: case {args[0]} PASS")
            return 0
        if args:
            print("usage: bcpack_recover_constants_check.py [--mutate <name>] [<case>]")
            print("cases: " + ", ".join(CASES))
            return 2
        run_all_tests()
        killed = run_mutations()
        print(f"bcpack_recover_constants: {COUNT} cases, "
              f"{len(killed)}/{len(MUTATIONS)} mutations killed PASS")
        return 0
    finally:
        for tmp in _TEMPDIRS:
            tmp.cleanup()


if __name__ == "__main__":
    sys.exit(main())
