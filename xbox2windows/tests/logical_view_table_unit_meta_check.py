#!/usr/bin/env python3
"""Portable tests for x2w_startup::ViewTable (Refs #1149).

src/startup_stubs/logical_view_table.h bounds the window of
title-owned descriptor memory that a logical GPU handle resolves
to, the 12-byte records a draw may read from it, and the sampled
neighbours of one such record. It needs no device or loader: it
is plain C++17, and the check
(tests/logical_view_table_unit_check.cpp) includes only that
header. This no-arg check (Linux CI) audits the contract and
then executes it natively with g++ -std=c++17 -Wall -Wextra
-Wpedantic -Werror (on a host without g++ the check tries cl
(MSVC) instead): it compiles and runs the real C++ check (all
11 cases, each also run on its own) and compiles and runs every
CMake-anchored header mutation against its pinned control case,
expecting each mutant to fail loudly (killed). The C++ and
meta-check mutation sets are 1:1: every mutation listed here is
compiled against a real C++ copy, with no model-only mutation.
Temporary directories are removed in a finally block.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/logical_view_table_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^logical_view_table_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "logical_view_table.h"
CPP = ROOT / "tests" / "logical_view_table_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "logical_view_table_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "logical-view-table-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "logical_view_table_unit.txt"

CASES = (
    "record_zero_address",
    "record_bounds",
    "record_overflow",
    "neighbor_zero_increment",
    "neighbor_underflow_overflow",
    "neighbor_bounds_readable",
    "neighbor_valid_words",
    "resolve_zero_fields",
    "resolve_cpu_overflow",
    "resolve_handle_offset",
    "resolve_valid_narrowing",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in logical_view_table.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
# neighbor_underflow and neighbor_zero_inc share one anchor (the
# sampled_table_neighbor guard); they differ in the replacement, so
# each is still a distinct single anchored edit.
MUTATIONS = [
    ("record_overflow",
     "return address && offset <= bytes && size <= bytes - offset ? address + offset : 0;",
     "return address && offset <= bytes && size <= bytes ? address + offset : 0;",
     "record_overflow"),
    ("neighbor_underflow",
     "if (!increment || (!next && offset < increment) || (next && offset > UINT64_MAX - increment)) return result;",
     "if (!increment || (!next && offset <= increment) || (next && offset > UINT64_MAX - increment)) return result;",
     "neighbor_underflow_overflow"),
    ("neighbor_zero_inc",
     "if (!increment || (!next && offset < increment) || (next && offset > UINT64_MAX - increment)) return result;",
     "if ((!next && offset < increment) || (next && offset > UINT64_MAX - increment)) return result;",
     "neighbor_zero_increment"),
    ("resolve_cpu_overflow",
     "if (!gpu || !cpu || !stride || cpu > UINT64_MAX - bytes || handle < gpu) return {};",
     "if (!gpu || !cpu || !stride || handle < gpu) return {};",
     "resolve_cpu_overflow"),
    ("resolve_align_mod",
     "if (offset >= bytes || offset % stride) return {};",
     "if (offset >= bytes) return {};",
     "resolve_handle_offset"),
    ("resolve_narrow_bytes",
     "return {cpu + offset, bytes - offset};",
     "return {cpu + offset, bytes};",
     "resolve_valid_narrowing"),
]

MUTANT_TARGETS = tuple(f"logical_view_table_unit_{name}_mut" for name, *_ in MUTATIONS)

# Matches a drive-letter user path or a Unix home path in a document.
# The pattern is built from fragments so this file itself contains no
# user-path literal for the privacy scan to trip on.
_USER_PATH = (
    r"(?i)[a-z]:[/\\]" "us" "ers" r"[/\\]"
    "|" "/" "ho" "me" r"/[a-z0-9_.-]+"
)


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

    if len(CASES) != 11 or len(set(CASES)) != 11:
        errors.append(f"expected 11 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("struct ViewTable {",
                   "std::uint64_t record(std::uint64_t offset, std::uint64_t size) const",
                   "return address && offset <= bytes && size <= bytes - offset ? address + offset : 0;",
                   "struct SampledTableNeighbor {",
                   "if (!increment || (!next && offset < increment) || (next && offset > UINT64_MAX - increment)) return result;",
                   "const auto neighbor_offset = next ? offset + increment : offset - increment;",
                   "const std::uint64_t bytes = std::uint64_t{count} * stride;",
                   "if (!gpu || !cpu || !stride || cpu > UINT64_MAX - bytes || handle < gpu) return {};",
                   "if (offset >= bytes || offset % stride) return {};",
                   "return {cpu + offset, bytes - offset};"):
        if needle not in header:
            errors.append(f"src/startup_stubs/logical_view_table.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable
    # and purely in-memory (no temporary files, no lambdas).
    for needle in ('#include "startup_stubs/logical_view_table.h"', '"--case"',
                   "PASS: logical_view_table_unit: %d/%d cases passed",
                   "static constexpr", "ReadableProbe", "memcpy",
                   "record_zero_address", "record_bounds", "record_overflow",
                   "neighbor_zero_increment", "neighbor_underflow_overflow",
                   "neighbor_bounds_readable", "neighbor_valid_words",
                   "resolve_zero_fields", "resolve_cpu_overflow",
                   "resolve_handle_offset", "resolve_valid_narrowing"):
        if needle not in cpp:
            errors.append(f"tests/logical_view_table_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/logical_view_table_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi",
                   "std::filesystem", "tmpfile", "fopen"):
        if banned in cpp:
            errors.append(f"tests/logical_view_table_unit_check.cpp must stay portable and in-memory, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(logical_view_table_unit_check",
                   "target_compile_features(logical_view_table_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/logical_view_table.h",
                   "logical_view_table_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/logical_view_table_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"logical_view_table_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/logical_view_table_unit.cmake does not register test logical_view_table_unit_{name}")
    for target in ("logical_view_table_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/logical_view_table_unit.cmake does not define executable {target}")
        if target != "logical_view_table_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/logical_view_table.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/logical_view_table.h")
        if f"logical_view_table_unit_{name}/startup_stubs/logical_view_table.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in logical_view_table.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"logical_view_table_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("logical_view_table", "record_zero_address", "record_bounds",
                   "record_overflow", "neighbor_zero_increment",
                   "neighbor_underflow_overflow", "neighbor_bounds_readable",
                   "neighbor_valid_words", "resolve_zero_fields",
                   "resolve_cpu_overflow", "resolve_handle_offset",
                   "resolve_valid_narrowing", "record_overflow_mut",
                   "neighbor_underflow_mut", "neighbor_zero_inc_mut",
                   "resolve_cpu_overflow_mut", "resolve_align_mod_mut",
                   "resolve_narrow_bytes_mut",
                   "ctest --preset dev --no-tests=error -R '^logical_view_table_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/logical-view-table-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/logical-view-table-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/logical_view_table_unit_meta_check.py":
        errors.append("tests/checks/python-linux/logical_view_table_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution: the real test, then every mutant. The compiler
    # is g++ when present, cl otherwise; neither means no native run.
    # The temporary directory is removed in the finally block below.
    cxx, kind = find_compiler()
    if cxx is None:
        print("FAIL: no C++ compiler found (neither g++ nor cl); "
              "cannot execute the logical view table unit test", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="logical_view_table_unit_"))
    try:
        binary = tmp / f"logical_view_table_unit_check{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "11/11 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"logical_view_table_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "logical_view_table.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"logical_view_table_unit_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [tmp / f"logical_view_table_unit_{name}", ROOT / "src"], mut_binary)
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

    print(f"PASS: logical_view_table_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
