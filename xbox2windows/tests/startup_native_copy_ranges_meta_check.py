#!/usr/bin/env python3
"""Portable tests for x2w_startup::NativeCopyRanges (Refs #1149).

src/startup_stubs/native_copy_ranges.h is a union of disjoint half-open
offsets (add / cpu_write / coverage) used by the native recording path,
and it needs no device or graphics API: it is plain C++17 over
std::uint64_t. This no-arg check (Linux CI) audits the contract and then
executes it natively with g++ -std=c++17 -Wall -Wextra -Werror (on a host
without g++ the check tries cl (MSVC) instead): it compiles and runs the
real C++ test (tests/startup_native_copy_ranges_check.cpp, all 6 cases)
and compiles and runs every CMake-anchored header mutation against its
pinned control case, expecting each mutant to fail loudly (killed).

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/startup_native_copy_ranges_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^startup_native_copy_ranges' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "native_copy_ranges.h"
CPP = ROOT / "tests" / "startup_native_copy_ranges_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "startup_native_copy_ranges.cmake"
DOC = ROOT / "docs" / "experiments" / "startup-native-copy-ranges.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "startup_native_copy_ranges.txt"

CASES = (
    "empty_and_inverted",
    "adjacent_coalesce",
    "bridge_multi_spans",
    "split_middle",
    "boundary_coverage",
    "diff_fuzz",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in native_copy_ranges.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("add_left", "row.end < start", "row.end <= start", "adjacent_coalesce"),
    ("add_right", "last->begin <= end", "last->begin < end", "bridge_multi_spans"),
    ("cpu_write_split", "spans.insert(it, {end, old.end}); return;", "return;", "split_middle"),
    ("coverage_gap", "s.end <= start", "s.end < start", "boundary_coverage"),
    ("coverage_left", "row->begin <= begin", "row->begin < begin", "boundary_coverage"),
    ("coverage_empty", "if (begin >= end) return CopyCoverage::none;",
     "if (begin > end) return CopyCoverage::none;", "empty_and_inverted"),
    ("cpu_write_left_trim", "it->begin = end;", "it->begin = begin;", "split_middle"),
    ("cpu_write_split_begin", "spans.insert(it, {end, old.end}); return;",
     "spans.insert(it, {begin, old.end}); return;", "split_middle"),
    ("coverage_full",
     "return row->begin <= begin && end <= row->end ? CopyCoverage::full : CopyCoverage::partial;",
     "return row->begin <= begin ? CopyCoverage::full : CopyCoverage::partial;",
     "boundary_coverage"),
]

MUTANT_TARGETS = tuple(f"startup_native_copy_ranges_{name}_mut" for name, *_ in MUTATIONS)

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
        command = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror"]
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

    # The header keeps the contract the C++ check relies on.
    for needle in ("CopyCoverage", "struct NativeCopyRanges", "row.end < start",
                   "last->begin <= end", "spans.insert(it, {end, old.end}); return;",
                   "s.end <= start", "row->begin <= begin",
                   "if (begin >= end) return CopyCoverage::none;",
                   "it->begin = end;",
                   "return row->begin <= begin && end <= row->end ? CopyCoverage::full : CopyCoverage::partial;"):
        if needle not in header:
            errors.append(f"native_copy_ranges.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "startup_stubs/native_copy_ranges.h"', '"--case"',
                   "1500", "kMax", "splitmix64", "FAIL: %s:"):
        if needle not in cpp:
            errors.append(f"tests/startup_native_copy_ranges_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/startup_native_copy_ranges_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi"):
        if banned in cpp:
            errors.append(f"tests/startup_native_copy_ranges_check.cpp must stay portable, found {banned!r}")

    # The fragment registers the binary, every case, and all nine controls.
    for needle in ("add_executable(startup_native_copy_ranges_check",
                   "target_compile_features(startup_native_copy_ranges_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/native_copy_ranges.h",
                   "startup_native_copy_ranges_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/startup_native_copy_ranges.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"startup_native_copy_ranges_{name}" not in fragment:
            errors.append(f"tests/cmake/startup_native_copy_ranges.cmake does not register test startup_native_copy_ranges_{name}")
    for target in ("startup_native_copy_ranges_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/startup_native_copy_ranges.cmake does not define executable {target}")
        if target != "startup_native_copy_ranges_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 9:
        errors.append(f"expected 9 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in native_copy_ranges.h, expected exactly once")
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"startup_native_copy_ranges_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in fragment:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("NativeCopyRanges", "1500", "UINT64_MAX", "empty_and_inverted",
                   "adjacent_coalesce", "bridge_multi_spans", "split_middle",
                   "boundary_coverage", "diff_fuzz",
                   "startup_native_copy_ranges_cpu_write_left_trim_mut",
                   "startup_native_copy_ranges_cpu_write_split_begin_mut",
                   "startup_native_copy_ranges_coverage_full_mut",
                   "ctest --preset dev --no-tests=error -R '^startup_native_copy_ranges'"):
        if needle not in doc:
            errors.append(f"docs/experiments/startup-native-copy-ranges.md is missing {needle!r}")
    if re.search(_USER_PATH, doc):
        errors.append("docs/experiments/startup-native-copy-ranges.md must have zero personal paths")

    if LIST.read_text(encoding="utf-8").strip() != "tests/startup_native_copy_ranges_meta_check.py":
        errors.append("tests/checks/python-linux/startup_native_copy_ranges.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution: the real test, then every mutant. The compiler
    # is g++ when present, cl otherwise; neither means no native run.
    cxx, kind = find_compiler()
    if cxx is None:
        print("FAIL: no C++ compiler found (neither g++ nor cl); "
              "cannot execute the native copy ranges test on Linux", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    with tempfile.TemporaryDirectory(prefix="native_copy_ranges_") as tmp:
        tmp = Path(tmp)
        binary = tmp / f"startup_native_copy_ranges_check{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "6/6 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"mut_{name}"
            (mut_dir / "startup_stubs").mkdir(parents=True)
            (mut_dir / "startup_stubs" / "native_copy_ranges.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"startup_native_copy_ranges_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [mut_dir, ROOT / "src"], mut_binary)
            if error is not None:
                print(f"FAIL: {error}", file=sys.stderr)
                return 1
            result = subprocess.run([str(mut_binary), control], capture_output=True, text=True, timeout=60)
            if result.returncode == 0 or "FAIL:" not in result.stderr:
                print(f"FAIL: mutation {name} survived: control case {control} returned "
                      f"{result.returncode}:\n{result.stdout}{result.stderr}", file=sys.stderr)
                return 1
            killed += 1

    print(f"PASS: startup native copy ranges: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
