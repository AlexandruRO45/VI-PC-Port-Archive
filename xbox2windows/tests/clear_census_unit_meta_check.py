#!/usr/bin/env python3
"""Portable tests for x2w_startup::clear_size_class, ClearKey, and
ClearCensus (Refs #1149).

src/startup_stubs/clear_census.h is the per-frame clear census
behind the render clear log: size classes round a dimension up
to a power of two, the census dedups clears by shape, counts
repeats, caps at 128 shapes, and reports either the periodic
delta (only_if_changed) or the full report. It needs no device
or loader: it is plain C++17, and the check
(tests/clear_census_unit_check.cpp) includes only that header.
This no-arg check (Linux CI) audits the contract and then
executes it natively with g++ -std=c++17 -Wall -Wextra
-Wpedantic -Werror (on a host without g++ the check tries cl
(MSVC) instead): it compiles and runs the real C++ check (all
12 cases, each also run on its own) and compiles and runs every
CMake-anchored header mutation against its pinned control case,
expecting each mutant to fail loudly (killed). The C++ and
meta-check mutation sets are 1:1: every mutation listed here is
compiled against a real C++ copy, with no model-only mutation.
Temporary directories are removed in a finally block.

This suite re-pins the contract of
tests/startup_clear_census_check.cpp at finer granularity (one
CTest test per boundary, direct ClearKey operator== assertions
for every field, exact literal report lines, size classes at
the 2^32 boundary, and a re-note of an overflowed shape); that
check is untouched.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/clear_census_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^clear_census_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "clear_census.h"
CPP = ROOT / "tests" / "clear_census_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "clear_census_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "clear-census-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "clear_census_unit.txt"

CASES = (
    "size_class_zero_one",
    "size_class_small",
    "size_class_pow2",
    "size_class_pow2_plus1",
    "size_class_max",
    "key_equality",
    "note_merge_first_frame",
    "note_cap_overflow",
    "report_empty",
    "report_delta_only_if_changed",
    "report_always",
    "report_kind_names_formats",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in clear_census.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
# report_watermark and report_entry_skip share one control case
# (report_delta_only_if_changed); they differ in the replacement, so
# each is still a distinct single anchored edit.
MUTATIONS = [
    ("size_class",
     "size ? size - 1 : 0",
     "size ? size : 0",
     "size_class_zero_one"),
    ("key_bits",
     " && bits == other.bits",
     "",
     "key_equality"),
    ("note_merge",
     "++entries_[i].calls;",
     "entries_[i].calls = 1;",
     "note_merge_first_frame"),
    ("overflow",
     "if (used_ == entries_.size()) ++overflow_;",
     "if (used_ == entries_.size()) {}",
     "note_cap_overflow"),
    ("report_watermark",
     "if (only_if_changed) reported_ = total_;",
     "if (!only_if_changed) reported_ = total_;",
     "report_delta_only_if_changed"),
    ("report_entry_skip",
     "if (only_if_changed && entry.calls == entry.reported) continue;",
     "if (only_if_changed) continue;",
     "report_delta_only_if_changed"),
]

MUTANT_TARGETS = tuple(f"clear_census_unit_{name}_mut" for name, *_ in MUTATIONS)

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

    if len(CASES) != 12 or len(set(CASES)) != 12:
        errors.append(f"expected 12 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("enum class ClearKind { rtv, dsv, uav_uint, uav_float };",
                   "bool operator==(const ClearKey& other) const",
                   "depth_class == other.depth_class && bits == other.bits;",
                   "for (auto n = size ? size - 1 : 0; n; n >>= 1) ++result;",
                   "if (entries_[i].key == key) {",
                   "++entries_[i].calls;",
                   "if (used_ == entries_.size()) ++overflow_;",
                   "if (!total_ || (only_if_changed && total_ == reported_)) return;",
                   "if (only_if_changed) reported_ = total_;",
                   "if (only_if_changed && entry.calls == entry.reported) continue;",
                   "x2w-render clear census: total %llu; shapes %u (overflow calls %llu)",
                   "x2w-render clear %s fmt=%u dim=%u size_log2=%ux%ux%u "):
        if needle not in header:
            errors.append(f"src/startup_stubs/clear_census.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable
    # and purely in-memory (no temporary files, no lambdas holding
    # shared constants).
    for needle in ('#include "startup_stubs/clear_census.h"', '"--case"',
                   "PASS: clear_census_unit: %d/%d cases passed",
                   "static constexpr", "Sink",
                   "size_class_zero_one", "size_class_small", "size_class_pow2",
                   "size_class_pow2_plus1", "size_class_max",
                   "key_equality", "note_merge_first_frame", "note_cap_overflow",
                   "report_empty", "report_delta_only_if_changed",
                   "report_always", "report_kind_names_formats",
                   "x2w-render clear census: total 4; shapes 4 (overflow calls 0)"):
        if needle not in cpp:
            errors.append(f"tests/clear_census_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/clear_census_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi",
                   "std::filesystem", "tmpfile", "fopen"):
        if banned in cpp:
            errors.append(f"tests/clear_census_unit_check.cpp must stay portable and in-memory, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(clear_census_unit_check",
                   "target_compile_features(clear_census_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/clear_census.h",
                   "clear_census_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/clear_census_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"clear_census_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/clear_census_unit.cmake does not register test clear_census_unit_{name}")
    for target in ("clear_census_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/clear_census_unit.cmake does not define executable {target}")
        if target != "clear_census_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/clear_census.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/clear_census.h")
        if f"clear_census_unit_{name}/startup_stubs/clear_census.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in clear_census.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"clear_census_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("clear_census", "size_class_zero_one", "size_class_small",
                   "size_class_pow2", "size_class_pow2_plus1", "size_class_max",
                   "key_equality", "note_merge_first_frame", "note_cap_overflow",
                   "report_empty", "report_delta_only_if_changed",
                   "report_always", "report_kind_names_formats",
                   "clear_census_unit_size_class_mut",
                   "clear_census_unit_key_bits_mut",
                   "clear_census_unit_note_merge_mut",
                   "clear_census_unit_overflow_mut",
                   "clear_census_unit_report_watermark_mut",
                   "clear_census_unit_report_entry_skip_mut",
                   "ctest --preset dev --no-tests=error -R '^clear_census_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/clear-census-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/clear-census-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/clear_census_unit_meta_check.py":
        errors.append("tests/checks/python-linux/clear_census_unit.txt must list exactly this check")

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
              "cannot execute the clear census unit test", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="clear_census_unit_"))
    try:
        binary = tmp / f"clear_census_unit_check{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "12/12 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"clear_census_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "clear_census.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"clear_census_unit_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [tmp / f"clear_census_unit_{name}", ROOT / "src"], mut_binary)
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

    print(f"PASS: clear_census_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
