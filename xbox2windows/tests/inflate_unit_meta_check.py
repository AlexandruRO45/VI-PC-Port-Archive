#!/usr/bin/env python3
"""Portable tests for x2w_inflate (Refs #1149).

src/startup_stubs/inflate.h is a small zlib (RFC 1950) / deflate
(RFC 1951) decoder for the DirectStorage stand-in: a bit reader,
canonical Huffman construction and decoding, a match copier,
stored / fixed / dynamic block decoders, Adler-32, and the zlib
framing in inflate_zlib_ex / inflate_zlib. It needs no device or
graphics API: it is plain C++17, and the check
(tests/inflate_unit_check.cpp) includes only that header. This
no-arg check (Linux CI) audits the contract and then executes it
natively: it compiles and runs the real C++ check (all 14 cases,
each also run on its own) and compiles and runs every
CMake-anchored header mutation against its pinned control case,
expecting each mutant to fail loudly (killed). The C++ and
meta-check mutation sets are 1:1: every mutation listed here is
compiled against a real C++ copy, with no model-only mutation.
Temporary directories are removed in a finally block.

The meta check also parses the hand-built dynamic RLE block in
the C++ check (its code-length sequence must use the repeat
symbols 16, 17 and 18 and produce the pinned code lengths) and
cross-checks the embedded zlib streams against CPython's zlib:
the stored, fixed, dynamic and multi-block streams must decode
to their expected outputs, and the three dynamic-error streams
must be refused.

Compiler note: real compiles run whenever g++ is present (Linux);
on a host without g++ the check tries cl (MSVC) instead, and the
PASS line names the compiler that ran. If neither compiler is
present, the check fails and names both, rather than silently
skipping the native execution.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/inflate_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^inflate_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "inflate.h"
CPP = ROOT / "tests" / "inflate_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "inflate_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "inflate-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "inflate_unit.txt"

CASES = (
    "bits",
    "construct",
    "copy_match",
    "stored",
    "fixed",
    "dynamic",
    "dynamic_rle",
    "dynamic_errors",
    "multi_block",
    "adler32",
    "corrupt_stream",
    "insufficient_output",
    "bad_checksum",
    "zlib_wrapper",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in inflate.h, and the fragment must apply
# exactly this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("fdict_flag",
     "|| (input[1] & 0x20)",
     "|| false",
     "corrupt_stream"),
    ("fcheck_mod",
     "((input[0] << 8) | input[1]) % 31 != 0",
     "((input[0] << 8) | input[1]) % 31 != 1",
     "corrupt_stream"),
    ("stored_nlen",
     "(length ^ check) != 0xFFFF",
     "((length ^ check) != 0xFFFF && false)",
     "stored"),
    ("oversubscribed_huffman",
     "if (left < 0) return false;",
     "if (left < 0) (void)left;",
     "construct"),
    ("dynamic_eob_required",
     "if (lengths[256] == 0) return false;",
     "if (lengths[256] == 0) return true;",
     "dynamic_errors"),
    ("reserved_block_type",
     "type == 2 ? dynamic_block(s) : false;",
     "type == 2 ? dynamic_block(s) : true;",
     "stored"),
    ("adler_modulo",
     "a %= 65521;",
     "a %= 65519;",
     "adler32"),
]

MUTANT_TARGETS = tuple(f"inflate_unit_{name}_mut" for name, *_ in MUTATIONS)

# Matches a drive-letter user path or a Unix home path in a document.
# The pattern is built from fragments so this file itself contains no
# user-path literal for the privacy scan to trip on.
_USER_PATH = (
    r"(?i)[a-z]:[/\\]" "us" "ers" r"[/\\]"
    "|" "/" "ho" "me" r"/[a-z0-9_.-]+"
)


def hex_array(text, name):
    match = re.search(name + r"\[\] = \{(.*?)\};", text, re.S)
    if match is None:
        return None
    return bytes(int(value, 16) for value in re.findall(r"0x[0-9a-fA-F]+", match.group(1)))


class BitReader:
    """Deflate bit order: fields least significant bit first."""

    def __init__(self, data):
        self.value = int.from_bytes(data, "little")
        self.pos = 0

    def get(self, count):
        result = (self.value >> self.pos) & ((1 << count) - 1)
        self.pos += count
        return result


def canonical(lengths):
    table, code = {}, 0
    for size in range(1, 16):
        for symbol, length in enumerate(lengths):
            if length == size:
                table[size, code] = symbol
                code += 1
        code <<= 1
    return table


def parse_dynamic_rle(raw):
    """Parse the hand-built dynamic block and return the decoded
    code lengths and the repeat symbols its sequence used."""
    reader = BitReader(raw)
    assert reader.get(1) == 1, "dynamic RLE block must be final"
    assert reader.get(2) == 2, "dynamic RLE block must be type 2"
    nlen, ndist, ncode = reader.get(5) + 257, reader.get(5) + 1, reader.get(4) + 4
    order = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
    code_lengths = [0] * 19
    for i in range(ncode):
        code_lengths[order[i]] = reader.get(3)
    table = canonical(code_lengths)
    lengths, used = [], set()
    while len(lengths) < nlen + ndist:
        size = code = 0
        while (size, code) not in table:
            code, size = code << 1 | reader.get(1), size + 1
        symbol = table[size, code]
        used.add(symbol)
        if symbol < 16:
            lengths.append(symbol)
        elif symbol == 16:
            lengths += [lengths[-1]] * (3 + reader.get(2))
        elif symbol == 17:
            lengths += [0] * (3 + reader.get(3))
        else:
            lengths += [0] * (11 + reader.get(7))
    return lengths, used, nlen, ndist


def compile_check(cxx, kind, include_dirs, binary):
    if kind == "cl":
        command = [cxx, "/nologo", "/std:c++17", "/W4", "/EHsc"]
        for include in include_dirs:
            command += [f"/I{include}"]
        command += [str(CPP), f"/Fe:{binary}"]
    else:
        command = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror"]
        for include in include_dirs:
            command += ["-I", str(include)]
        command += [str(CPP), "-o", str(binary)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        return f"{kind} failed: {' '.join(command)}\n{result.stdout}{result.stderr}"
    return None


def find_compiler():
    cxx = shutil.which("g++")
    if cxx is not None:
        return cxx, "g++"
    cxx = shutil.which("cl")
    if cxx is not None:
        return cxx, "cl"
    return None, None


def main():
    errors = []
    header = HEADER.read_text(encoding="utf-8")
    cpp = CPP.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    if len(CASES) != 14 or len(set(CASES)) != 14:
        errors.append(f"expected 14 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("inline std::uint32_t bits(Stream& s, int need)",
                   "inline bool construct(Huffman& h, const std::uint8_t* lengths, int n)",
                   "inline void copy_match(unsigned char* out, std::size_t distance, std::size_t length)",
                   "inline bool stored(Stream& s)",
                   "inline bool fixed_block(Stream& s)",
                   "inline bool dynamic_block(Stream& s)",
                   "inline bool inflate_raw(Stream& s)",
                   "inline std::uint32_t adler32(const unsigned char* data, std::size_t size)",
                   "inline InflateStatus inflate_zlib_ex(",
                   "inline bool inflate_zlib(",
                   "if (left < 0) return false;",
                   "if ((length ^ check) != 0xFFFF",
                   "if (lengths[256] == 0) return false;",
                   "type == 2 ? dynamic_block(s) : false;",
                   "a %= 65521;",
                   "b %= 65521;",
                   "(input[1] & 0x20)",
                   "% 31 != 0"):
        if needle not in header:
            errors.append(f"src/startup_stubs/inflate.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "startup_stubs/inflate.h"', '"--case"',
                   "PASS: inflate_unit: %d/%d cases passed",
                   "inflate_raw", "inflate_zlib_ex", "inflate_zlib", "adler32",
                   "copy_match", "construct", "stored", "bits", "decode",
                   "kAdler123456789", "0x091E01DE",
                   "dynamic_rle", "dynamic_errors", "multi_block",
                   "corrupt_stream", "insufficient_output", "bad_checksum"):
        if needle not in cpp:
            errors.append(f"tests/inflate_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/inflate_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "CreateDevice", "psapi", "__int128",
                   "unistd.h", "pthread.h"):
        if banned in cpp:
            errors.append(f"tests/inflate_unit_check.cpp must stay portable, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The embedded streams agree with CPython's zlib, and the
    # dynamic-error streams are refused by it too.
    streams = {
        "kStoredZlib": (b"Hello, stored!", "stored"),
        "kFixedLitZlib": (b"abcdefghij", "fixed literal"),
        "kFixedMatchZlib": (b"ABCD" * 5, "fixed match"),
        "kDynamicRleZlib": (b"ABABA", "dynamic RLE"),
        "kMultiBlockZlib": (b"ABCD", "multi-block"),
        "kSyncFlushZlib": (b"hello world hello world", "sync flush"),
    }
    for name, (expected, label) in streams.items():
        stream = hex_array(cpp, name)
        if stream is None:
            errors.append(f"tests/inflate_unit_check.cpp does not define stream {name}")
            continue
        try:
            decoded = zlib.decompress(stream)
        except zlib.error as error:
            errors.append(f"stream {name} ({label}) is not valid zlib: {error}")
            continue
        if decoded != expected:
            errors.append(f"stream {name} ({label}) decodes to {decoded!r}, expected {expected!r}")
    words = b" ".join([b"the quick brown fox jumps over the lazy dog"] * 200)
    dynamic_words = hex_array(cpp, "kDynamicWordsZlib")
    if dynamic_words is None:
        errors.append("tests/inflate_unit_check.cpp does not define stream kDynamicWordsZlib")
    elif zlib.decompress(dynamic_words) != words:
        errors.append("stream kDynamicWordsZlib does not decode to the repeated phrase")
    elif (dynamic_words[2] >> 1) & 3 != 2:
        errors.append("stream kDynamicWordsZlib is not a dynamic block")
    raw_streams = {
        "kDist1Raw": (b"A" * 21, "distance 1"),
        "kDist8Raw": (b"abcdefgh" * 3, "distance 8"),
        "kDist3Raw": (b"abc" * 4, "distance 3"),
        "kDynamicRleRaw": (b"ABABA", "dynamic RLE raw"),
        "kMultiBlockRaw": (b"ABCD", "multi-block raw"),
    }
    for name, (expected, label) in raw_streams.items():
        stream = hex_array(cpp, name)
        if stream is None:
            errors.append(f"tests/inflate_unit_check.cpp does not define stream {name}")
            continue
        try:
            decoded = zlib.decompress(stream, -15)
        except zlib.error as error:
            errors.append(f"raw stream {name} ({label}) is not valid deflate: {error}")
            continue
        if decoded != expected:
            errors.append(f"raw stream {name} ({label}) decodes to {decoded!r}, expected {expected!r}")
    for name in ("kDynErrSym16Raw", "kDynErrRepeatRaw", "kDynErrNoEobRaw"):
        stream = hex_array(cpp, name)
        if stream is None:
            errors.append(f"tests/inflate_unit_check.cpp does not define stream {name}")
            continue
        try:
            zlib.decompress(stream, -15)
            errors.append(f"raw stream {name} must be refused by zlib but was accepted")
        except zlib.error:
            pass

    # The hand-built dynamic RLE block really uses 16, 17 and 18
    # and pins the intended code lengths.
    raw_rle = hex_array(cpp, "kDynamicRleRaw")
    if raw_rle is not None:
        try:
            lengths, used, nlen, ndist = parse_dynamic_rle(raw_rle)
        except AssertionError as error:
            errors.append(f"dynamic RLE block does not parse: {error}")
            lengths, used, nlen, ndist = [], set(), 0, 0
        else:
            if nlen != 258 or ndist != 2:
                errors.append(f"dynamic RLE block has nlen={nlen} ndist={ndist}, expected 258 and 2")
            if not {16, 17, 18} <= used:
                errors.append(f"dynamic RLE block uses repeat symbols {sorted(used)}, expected 16, 17 and 18")
            pinned = {65: 3, 66: 3, 67: 3, 68: 3, 69: 3, 256: 2, 257: 3}
            for symbol, length in pinned.items():
                if symbol >= len(lengths) or lengths[symbol] != length:
                    errors.append(f"dynamic RLE block gives symbol {symbol} length "
                                  f"{lengths[symbol] if symbol < len(lengths) else 'missing'}, expected {length}")
            if len(lengths) > 258 and lengths[258] != 1:
                errors.append("dynamic RLE block gives distance code 0 a length other than 1")

    # The fragment registers the binary, every case, and all seven controls.
    for needle in ("add_executable(inflate_unit_check",
                   "target_compile_features(inflate_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/inflate.h",
                   "inflate_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/inflate_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"inflate_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/inflate_unit.cmake does not register test inflate_unit_{name}")
    for target in ("inflate_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/inflate_unit.cmake does not define executable {target}")
        if target != "inflate_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 7:
        errors.append(f"expected 7 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/inflate.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/inflate.h")
        if f"inflate_unit_{name}/startup_stubs/inflate.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in inflate.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"inflate_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("bits", "construct", "copy_match", "stored", "fixed", "dynamic",
                   "adler32", "corrupt_stream", "insufficient_output", "bad_checksum",
                   "fdict_flag_mut", "fcheck_mod_mut", "stored_nlen_mut",
                   "oversubscribed_huffman_mut", "dynamic_eob_required_mut",
                   "reserved_block_type_mut", "adler_modulo_mut",
                   "ctest --preset dev --no-tests=error -R '^inflate_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/inflate-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/inflate-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/inflate_unit_meta_check.py":
        errors.append("tests/checks/python-linux/inflate_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution: the real test, then every mutant. The compiler
    # is g++ when present, cl otherwise; neither means no native run.
    cxx, kind = find_compiler()
    if cxx is None:
        print("FAIL: no C++ compiler found (neither g++ nor cl); "
              "cannot execute the inflate unit test", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="inflate_unit_"))
    try:
        binary = tmp / f"inflate_unit_check{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "14/14 cases passed" not in result.stdout:
            print(f"FAIL: real test failed (rc={result.returncode}):\n{result.stdout}{result.stderr}",
                  file=sys.stderr)
            return 1
        for name in CASES:
            result = subprocess.run([str(binary), name], capture_output=True, text=True, timeout=60)
            if result.returncode != 0:
                print(f"FAIL: real test case {name} failed (rc={result.returncode}):\n{result.stdout}{result.stderr}",
                      file=sys.stderr)
                return 1

        killed = 0
        for name, anchor, replacement, control in MUTATIONS:
            mutated = header.replace(anchor, replacement, 1)
            if mutated == header:
                print(f"FAIL: mutation {name}: anchor {anchor!r} did not change the header", file=sys.stderr)
                return 1
            mut_dir = tmp / f"inflate_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "inflate.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"inflate_unit_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [tmp / f"inflate_unit_{name}", ROOT / "src"],
                                  mut_binary)
            if error is not None:
                print(f"FAIL: {error}", file=sys.stderr)
                return 1
            result = subprocess.run([str(mut_binary), control], capture_output=True, text=True, timeout=60)
            if result.returncode == 0 or "FAIL:" not in result.stderr:
                print(f"FAIL: mutation {name} survived: control case {control} returned "
                      f"{result.returncode}:\n{result.stdout}{result.stderr}", file=sys.stderr)
                return 1
            killed += 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"PASS: inflate_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
