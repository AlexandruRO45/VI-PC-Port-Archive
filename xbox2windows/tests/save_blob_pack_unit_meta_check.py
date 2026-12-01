#!/usr/bin/env python3
"""Portable tests for x2w_save_pack (Refs #1149).

src/startup_stubs/save_blob_pack.h packs XGameSave blob reads into a
caller buffer: one 24-byte Blob record per piece (payload pointer at
offset 16), then each name, a NUL and the payload, with the records
pointing into that same buffer. bytes_needed() has two overloads (a
PieceSize array and a vector<Piece>) and refuses payloads over
UINT32_MAX and totals that do not fit in size_t, leaving out
unchanged; write() serializes the pieces into a buffer sized by
bytes_needed(). It needs no device or graphics API: it is plain C++17,
and the check (tests/save_blob_pack_unit_check.cpp) includes only
that header. This no-arg check (Linux CI) audits the contract and
then executes it natively with g++ -std=c++17 -Wall -Wextra -Werror:
it compiles and runs the real C++ check (all 22 cases, each also run
on its own) and compiles and runs every CMake-anchored header
mutation against its pinned control case, expecting each mutant to
fail loudly (killed). The C++ and meta-check mutation sets are 1:1:
every mutation listed here is compiled against a real C++ copy, with
no model-only mutation. Temporary directories are removed in a finally
block.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/save_blob_pack_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^save_blob_pack_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "save_blob_pack.h"
CPP = ROOT / "tests" / "save_blob_pack_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "save_blob_pack_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "save-blob-pack-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "save_blob_pack_unit.txt"

CASES = (
    "layout_blob",
    "layout_blob_info",
    "sizes_empty_null",
    "sizes_empty_pointer",
    "sizes_exact_formula",
    "sizes_count_overflow",
    "sizes_null_nonzero",
    "sizes_data_u32_max_accepted",
    "sizes_data_u32_plus_one_refused",
    "sizes_name_boundary_rejected",
    "sizes_name_boundary_exact_fit",
    "sizes_extra_overflow_by_one",
    "sizes_data_size_max_refused",
    "sizes_multi_piece_cumulative_overflow",
    "sizes_vector_empty",
    "sizes_vector_exact_formula",
    "sizes_vector_matches_piece_sizes",
    "write_empty",
    "write_single_empty_name_zero_payload",
    "write_single_binary_payload",
    "write_multi_piece",
    "write_name_embedded_nul",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in save_blob_pack.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("u32_cap",
     "if (data_bytes > UINT32_MAX) return false;",
     "if (data_bytes > SIZE_MAX) return false;",
     "sizes_data_u32_plus_one_refused"),
    ("name_nul_guard",
     "if (name_bytes >= SIZE_MAX - data_bytes) return false;",
     "if (name_bytes > SIZE_MAX - data_bytes) return false;",
     "sizes_name_boundary_rejected"),
    ("extra_overflow_guard",
     "if (extra > SIZE_MAX - bytes) return false;",
     "if (extra >= SIZE_MAX - bytes) return false;",
     "sizes_name_boundary_exact_fit"),
    ("write_nul",
     "cursor[piece.name.size()] = 0;",
     "cursor[piece.name.size()] = 1;",
     "write_single_binary_payload"),
    ("write_info_size",
     "records[i].info = {name, static_cast<std::uint32_t>(piece.bytes.size())};",
     "records[i].info = {name, static_cast<std::uint32_t>(piece.bytes.size() + 1)};",
     "write_single_binary_payload"),
    ("add_accumulate",
     "bytes += extra;",
     "bytes = extra;",
     "sizes_exact_formula"),
]

MUTANT_TARGETS = tuple(f"save_blob_pack_unit_{name}_mut" for name, *_ in MUTATIONS)

# Matches a drive-letter user path or a Unix home path in a document.
# The pattern is built from fragments so this file itself contains no
# user-path literal for the privacy scan to trip on.
_USER_PATH = (
    r"(?i)[a-z]:[/\\]" "us" "ers" r"[/\\]"
    "|" "/" "ho" "me" r"/[a-z0-9_.-]+"
)


def compile_check(cxx, include_dirs, binary):
    command = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror"]
    for include in include_dirs:
        command += ["-I", str(include)]
    command += [str(CPP), "-o", str(binary)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        return f"g++ failed: {' '.join(command)}\n{result.stdout}{result.stderr}"
    return None


def main():
    errors = []
    header = HEADER.read_text(encoding="utf-8")
    cpp = CPP.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    if len(CASES) != 22 or len(set(CASES)) != 22:
        errors.append(f"expected 22 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("static_assert(sizeof(Blob) == 24 && offsetof(Blob, data) == 16",
                   "if (data_bytes > UINT32_MAX) return false;",
                   "if (name_bytes >= SIZE_MAX - data_bytes) return false;",
                   "const std::size_t extra = name_bytes + 1 + data_bytes;",
                   "if (extra > SIZE_MAX - bytes) return false;",
                   "bytes += extra;",
                   "if (count > SIZE_MAX / sizeof(Blob)) return false;",
                   "if (count && !sizes) return false;",
                   "std::size_t bytes = count * sizeof(Blob);",
                   "std::size_t bytes = pieces.size() * sizeof(Blob);",
                   "cursor[piece.name.size()] = 0;",
                   "records[i].info = {name, static_cast<std::uint32_t>(piece.bytes.size())};",
                   "records[i].data = cursor;",
                   "if (pieces.empty()) return;"):
        if needle not in header:
            errors.append(f"src/startup_stubs/save_blob_pack.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "startup_stubs/save_blob_pack.h"', '"--case"',
                   "PASS: save_blob_pack_unit: %d/%d cases passed",
                   "UINT32_MAX", "SIZE_MAX", "offsetof", "alignof",
                   "write_single_binary_payload", "write_name_embedded_nul",
                   "sizes_name_boundary_exact_fit", "0xA5"):
        if needle not in cpp:
            errors.append(f"tests/save_blob_pack_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/save_blob_pack_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi"):
        if banned in cpp:
            errors.append(f"tests/save_blob_pack_unit_check.cpp must stay portable, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(save_blob_pack_unit_check",
                   "target_compile_features(save_blob_pack_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/save_blob_pack.h",
                   "save_blob_pack_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/save_blob_pack_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"save_blob_pack_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/save_blob_pack_unit.cmake does not register test save_blob_pack_unit_{name}")
    for target in ("save_blob_pack_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/save_blob_pack_unit.cmake does not define executable {target}")
        if target != "save_blob_pack_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/save_blob_pack.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/save_blob_pack.h")
        if f"save_blob_pack_unit_{name}/startup_stubs/save_blob_pack.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in save_blob_pack.h, expected exactly once")
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"save_blob_pack_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("save_blob_pack", "layout_blob", "sizes_exact_formula",
                   "sizes_data_u32_plus_one_refused",
                   "sizes_name_boundary_rejected",
                   "sizes_name_boundary_exact_fit",
                   "write_single_binary_payload", "write_name_embedded_nul",
                   "u32_cap_mut", "name_nul_guard_mut",
                   "extra_overflow_guard_mut", "write_nul_mut",
                   "write_info_size_mut", "add_accumulate_mut",
                   "ctest --preset dev --no-tests=error -R '^save_blob_pack_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/save-blob-pack-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/save-blob-pack-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/save_blob_pack_unit_meta_check.py":
        errors.append("tests/checks/python-linux/save_blob_pack_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution with g++: the real test, then every mutant.
    # The temporary directory is removed in the finally block below.
    cxx = shutil.which("g++")
    if cxx is None:
        print("FAIL: g++ not found; cannot execute the save blob pack unit test on Linux", file=sys.stderr)
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="save_blob_pack_unit_"))
    try:
        binary = tmp / "save_blob_pack_unit_check"
        error = compile_check(cxx, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "22/22 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"save_blob_pack_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "save_blob_pack.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"save_blob_pack_unit_{name}_mut"
            error = compile_check(cxx, [tmp / f"save_blob_pack_unit_{name}", ROOT / "src"], mut_binary)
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

    print(f"PASS: save_blob_pack_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed (g++)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
