#!/usr/bin/env python3
"""Portable tests for x2w_startup::clear_size_class and ClearCensus (Refs #1149).

src/startup_stubs/clear_census.h is the per-frame clear census behind the
render clear log (src/startup_stubs/d3d12_xs_device.cpp): size classes
round a dimension up to a power of two, and the census dedups clears by
shape, counts repeats, caps at 128 shapes, and reports either the
periodic delta (only_if_changed) or the full shutdown report. It needs no
device or graphics API: it is plain C++17, so this no-arg check (Linux CI)
audits the contract and then executes it natively with g++ -std=c++17: it
compiles and runs the real C++ test
(tests/startup_clear_census_check.cpp, all 4 cases) and compiles and runs
every CMake-anchored header mutation against its pinned control case,
expecting each mutant to fail loudly (killed).

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/startup_clear_census_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^startup_clear_census' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "clear_census.h"
CPP = ROOT / "tests" / "startup_clear_census_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "startup_clear_census.cmake"
DOC = ROOT / "docs" / "experiments" / "startup-clear-census.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "startup_clear_census.txt"

CASES = (
    "size_class_bounds",
    "dedup_and_fields",
    "capacity_overflow",
    "periodic_vs_forced",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in clear_census.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("size_class", "size ? size - 1 : 0", "size ? size : 0", "size_class_bounds"),
    ("dedup_bits", " && bits == other.bits", "", "dedup_and_fields"),
    ("capacity_no_advance", "entries_[used_++] = {key, frame};",
     "entries_[used_] = {key, frame};", "capacity_overflow"),
    ("overflow_count", "++overflow_", "++total_", "capacity_overflow"),
    ("periodic_gate", "total_ == reported_", "total_ != reported_", "periodic_vs_forced"),
    ("entry_delta", "entry.calls == entry.reported", "entry.calls != entry.reported",
     "periodic_vs_forced"),
]

MUTANT_TARGETS = tuple(f"startup_clear_census_{name}_mut" for name, *_ in MUTATIONS)

# Matches a drive-letter user path or a Unix home path in a document.
# The pattern is built from fragments so this file itself contains no
# user-path literal for the privacy scan to trip on.
_USER_PATH = (
    r"(?i)[a-z]:[/\\]" "us" "ers" r"[/\\]"
    "|" "/" "ho" "me" r"/[a-z0-9_.-]+"
)


def compile_check(cxx, include_dirs, binary):
    command = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra"]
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

    # The header keeps the contract the C++ check relies on.
    for needle in ("enum class ClearKind", "clear_size_class", "class ClearCensus",
                   "x2w-render clear census: total %llu; shapes %u (overflow calls %llu)",
                   "x2w-render clear %s fmt=%u dim=%u size_log2=%ux%ux%u ",
                   "size ? size - 1 : 0", " && bits == other.bits",
                   "entries_[used_++] = {key, frame};", "++overflow_",
                   "total_ == reported_", "entry.calls == entry.reported"):
        if needle not in header:
            errors.append(f"clear_census.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "startup_stubs/clear_census.h"', '"--case"',
                   "FAIL: %s:", "128", "only_if_changed",
                   "x2w-render clear census: total %llu; shapes %u (overflow calls %llu)"):
        if needle not in cpp:
            errors.append(f"tests/startup_clear_census_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/startup_clear_census_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi"):
        if banned in cpp:
            errors.append(f"tests/startup_clear_census_check.cpp must stay portable, found {banned!r}")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(startup_clear_census_check",
                   "target_compile_features(startup_clear_census_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/clear_census.h",
                   "startup_clear_census_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/startup_clear_census.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"startup_clear_census_{name}" not in fragment:
            errors.append(f"tests/cmake/startup_clear_census.cmake does not register test startup_clear_census_{name}")
    for target in ("startup_clear_census_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/startup_clear_census.cmake does not define executable {target}")
        if target != "startup_clear_census_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in clear_census.h, expected exactly once")
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"startup_clear_census_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in fragment:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("ClearCensus", "clear_size_class", "128",
                   "size_class_bounds", "dedup_and_fields", "capacity_overflow",
                   "periodic_vs_forced",
                   "ctest --preset dev --no-tests=error -R '^startup_clear_census'"):
        if needle not in doc:
            errors.append(f"docs/experiments/startup-clear-census.md is missing {needle!r}")
    if re.search(_USER_PATH, doc):
        errors.append("docs/experiments/startup-clear-census.md must have zero personal paths")

    if LIST.read_text(encoding="utf-8").strip() != "tests/startup_clear_census_meta_check.py":
        errors.append("tests/checks/python-linux/startup_clear_census.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution with g++: the real test, then every mutant.
    cxx = shutil.which("g++")
    if cxx is None:
        print("FAIL: g++ not found; cannot execute the native clear census test on Linux", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(prefix="clear_census_") as tmp:
        tmp = Path(tmp)
        binary = tmp / "startup_clear_census_check"
        error = compile_check(cxx, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "4/4 cases passed" not in result.stdout:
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
            (mut_dir / "startup_stubs" / "clear_census.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"startup_clear_census_{name}_mut"
            error = compile_check(cxx, [mut_dir, ROOT / "src"], mut_binary)
            if error is not None:
                print(f"FAIL: {error}", file=sys.stderr)
                return 1
            result = subprocess.run([str(mut_binary), control], capture_output=True, text=True, timeout=60)
            if result.returncode == 0 or "FAIL:" not in result.stderr:
                print(f"FAIL: mutation {name} survived: control case {control} returned "
                      f"{result.returncode}:\n{result.stdout}{result.stderr}", file=sys.stderr)
                return 1
            killed += 1

    print(f"PASS: startup clear census: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed (g++)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
