#!/usr/bin/env python3
"""Portable tests for x2w_startup::IndirectCrossListCopy (Refs #1149).

src/startup_stubs/indirect_cross_list_copy.h is the cross-list copy
tracker: record() files byte ranges per (list, resource), insert()
coalesces overlapping and adjacent intervals, reset() drops one
list's pending ranges, submit() merges a list's pending ranges into
the committed set, recording_covers() sweeps the pending and
committed ranges together, covers() reads only the committed set,
and forget_resource() erases one resource from both stores. It needs
no device or graphics API: it is plain C++17 over std::mutex,
std::unordered_map and std::vector, and the check
(tests/indirect_cross_list_unit_check.cpp) includes only that header.
This no-arg check (Linux CI) audits the contract and then executes it
natively with g++ -std=c++17 -Wall -Wextra -Werror -pthread: it
compiles and runs the real C++ check (all 30 cases, each also run on
its own) and compiles and runs every CMake-anchored header mutation
against its pinned control case, expecting each mutant to fail loudly
(killed). The C++ and meta-check mutation sets are 1:1: every
mutation listed here is compiled against a real C++ copy, with no
model-only mutation. Temporary directories are removed in a finally
block.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/indirect_cross_list_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^indirect_cross_list_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "indirect_cross_list_copy.h"
CPP = ROOT / "tests" / "indirect_cross_list_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "indirect_cross_list_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "indirect-cross-list-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "indirect_cross_list_unit.txt"

CASES = (
    "record_ignored_zero_resource",
    "record_ignored_zero_bytes",
    "record_overflow_refused",
    "record_exact_fit_max",
    "record_adjacent_coalesce",
    "record_overlap_coalesce",
    "record_contained_coalesce",
    "record_reverse_order_coalesce",
    "record_separated_gap",
    "record_bridging_coalesce",
    "record_duplicate",
    "reset_drops_only_list",
    "submit_merges_pending",
    "submit_leaves_other_pending",
    "submit_unknown_list_noop",
    "submit_after_reset_noop",
    "recording_covers_pending_committed_sweep",
    "recording_covers_gap_and_short_end",
    "recording_covers_zero_bytes_and_overflow",
    "recording_covers_wrong_resource_or_list",
    "recording_covers_committed_only",
    "recording_covers_overlap_across_stores",
    "covers_committed_only",
    "covers_span_needs_coalescing",
    "covers_zero_bytes_overflow_and_short_end",
    "forget_resource_both_stores",
    "forget_resource_reuse_clean",
    "forget_resource_pending_not_resubmitted",
    "enabled_truth_table",
    "concurrency_contention",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in indirect_cross_list_copy.h, and the fragment must apply
# exactly this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("record_zero_resource",
     "if (!resource || !bytes || bytes > std::numeric_limits<std::uint64_t>::max() - offset) return;",
     "if (false || !bytes || bytes > std::numeric_limits<std::uint64_t>::max() - offset) return;",
     "record_ignored_zero_resource"),
    ("insert_adjacent",
     "while (it != ranges.end() && it->end < value.begin) ++it;",
     "while (it != ranges.end() && it->end <= value.begin) ++it;",
     "record_adjacent_coalesce"),
    ("insert_min_begin",
     "value.begin = std::min(value.begin, it->begin);",
     "value.begin = it->begin;",
     "record_contained_coalesce"),
    ("reset_clears_all",
     "void reset(List list) { std::lock_guard<std::mutex> lock(mutex_); pending_.erase(list); }",
     "void reset(List list) { std::lock_guard<std::mutex> lock(mutex_); (void)list; pending_.clear(); }",
     "reset_drops_only_list"),
    ("submit_no_merge",
     "for (const auto& range : resource.second) insert(committed_[resource.first], range);",
     "for (const auto& range : resource.second) static_cast<void>(range);",
     "submit_merges_pending"),
    ("covers_exact_end",
     "if (range.begin <= offset && range.end >= offset + bytes) return true;",
     "if (range.begin <= offset && range.end > offset + bytes) return true;",
     "covers_committed_only"),
]

MUTANT_TARGETS = tuple(f"indirect_cross_list_unit_{name}_mut" for name, *_ in MUTATIONS)

# Matches a drive-letter user path or a Unix home path in a document.
# The pattern is built from fragments so this file itself contains no
# user-path literal for the privacy scan to trip on.
_USER_PATH = (
    r"(?i)[a-z]:[/\\]" "us" "ers" r"[/\\]"
    "|" "/" "ho" "me" r"/[a-z0-9_.-]+"
)


def compile_check(cxx, include_dirs, binary):
    command = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread"]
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

    if len(CASES) != 30 or len(set(CASES)) != 30:
        errors.append(f"expected 30 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("if (!resource || !bytes || bytes > std::numeric_limits<std::uint64_t>::max() - offset) return;",
                   "if (!bytes || bytes > std::numeric_limits<std::uint64_t>::max() - offset) return false;",
                   "while (it != ranges.end() && it->end < value.begin) ++it;",
                   "while (it != ranges.end() && it->begin <= value.end) {",
                   "value.begin = std::min(value.begin, it->begin);",
                   "value.end = std::max(value.end, it->end);",
                   "void reset(List list) { std::lock_guard<std::mutex> lock(mutex_); pending_.erase(list); }",
                   "if (found == pending_.end()) return;",
                   "for (const auto& range : resource.second) insert(committed_[resource.first], range);",
                   "if (range.begin > offset) return false;",
                   "offset = std::max(offset, range.end);",
                   "committed_.erase(resource);",
                   "for (auto& list : pending_) list.second.erase(resource);",
                   "if (range.begin <= offset && range.end >= offset + bytes) return true;",
                   "return copy_ranges && cross_list;",
                   "std::lock_guard<std::mutex> lock(mutex_);"):
        if needle not in header:
            errors.append(f"src/startup_stubs/indirect_cross_list_copy.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "startup_stubs/indirect_cross_list_copy.h"', '"--case"',
                   "PASS: indirect_cross_list_unit: %d/%d cases passed",
                   "std::thread", "std::atomic", "recording_covers",
                   "forget_resource", "indirect_cross_list_enabled",
                   "kMax", "concurrency_contention"):
        if needle not in cpp:
            errors.append(f"tests/indirect_cross_list_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/indirect_cross_list_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi"):
        if banned in cpp:
            errors.append(f"tests/indirect_cross_list_unit_check.cpp must stay portable, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(indirect_cross_list_unit_check",
                   "target_compile_features(indirect_cross_list_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/indirect_cross_list_copy.h",
                   "indirect_cross_list_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/indirect_cross_list_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"indirect_cross_list_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/indirect_cross_list_unit.cmake does not register test indirect_cross_list_unit_{name}")
    for target in ("indirect_cross_list_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/indirect_cross_list_unit.cmake does not define executable {target}")
        if target != "indirect_cross_list_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if f"startup_stubs/indirect_cross_list_copy.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/indirect_cross_list_copy.h")
        if f"indirect_cross_list_unit_{name}/startup_stubs/indirect_cross_list_copy.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in indirect_cross_list_copy.h, expected exactly once")
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"indirect_cross_list_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("IndirectCrossListCopy", "record_ignored_zero_resource",
                   "record_adjacent_coalesce", "record_contained_coalesce",
                   "reset_drops_only_list", "submit_merges_pending",
                   "covers_committed_only",
                   "record_zero_resource_mut", "insert_adjacent_mut",
                   "insert_min_begin_mut", "reset_clears_all_mut",
                   "submit_no_merge_mut", "covers_exact_end_mut",
                   "ctest --preset dev --no-tests=error -R '^indirect_cross_list_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/indirect-cross-list-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/indirect-cross-list-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/indirect_cross_list_unit_meta_check.py":
        errors.append("tests/checks/python-linux/indirect_cross_list_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution with g++: the real test, then every mutant.
    # The temporary directory is removed in the finally block below.
    cxx = shutil.which("g++")
    if cxx is None:
        print("FAIL: g++ not found; cannot execute the indirect cross list unit test on Linux", file=sys.stderr)
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="indirect_cross_list_unit_"))
    try:
        binary = tmp / "indirect_cross_list_unit_check"
        error = compile_check(cxx, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "30/30 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"mut_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "indirect_cross_list_copy.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"indirect_cross_list_unit_{name}_mut"
            error = compile_check(cxx, [tmp / f"mut_{name}", ROOT / "src"], mut_binary)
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

    print(f"PASS: indirect_cross_list_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed (g++)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
