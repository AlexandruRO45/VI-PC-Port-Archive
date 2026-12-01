#!/usr/bin/env python3
"""Portable tests for x2w_startup::AddressIndex (Refs #1149).

src/startup_stubs/resource_address_index.h indexes resources by the
title memory they start at, so a lookup by address visits the few
resources near it: address_span_touches decides whether a span meets
a resource, AddressIndex keeps two groups split at 64 KiB extents
with a per-group max_extent cutoff for the backward scan, and
store_indexed keeps the record table and the index in step when the
record insert throws. It needs no device or Windows header: it is
plain C++17, and the check
(tests/resource_address_index_unit_check.cpp) includes only that
header. This no-arg check (Linux CI) audits the contract and then
executes it natively with g++ -std=c++17 -Wall -Wextra -Werror: it
compiles and runs the real C++ check (all 23 cases, each also run on
its own) and compiles and runs every CMake-anchored header mutation
against its pinned control case, expecting each mutant to fail loudly
(killed). The C++ and meta-check mutation sets are 1:1: every
mutation listed here is compiled against a real C++ copy, with no
model-only mutation. Temporary directories are removed in a finally
block.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/resource_address_index_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^resource_address_index_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "resource_address_index.h"
CPP = ROOT / "tests" / "resource_address_index_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "resource_address_index_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "resource-address-index-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "resource_address_index_unit.txt"

CASES = (
    "touches_null_base_rejected",
    "touches_unknown_size_zero_bytes",
    "touches_span_end_edges",
    "touches_inside_before_after",
    "insert_duplicate_noop",
    "insert_upgrade_across_bucket_boundary",
    "insert_replace_same_group_extent",
    "erase_exact_pair",
    "erase_missing_noop",
    "reaching_forward_range_edges",
    "reaching_entry_before_from_spanning",
    "reaching_backward_over_shorter_to_older_larger_small_group",
    "reaching_backward_over_shorter_to_older_larger_large_group",
    "reaching_max_extent_cutoff",
    "reaching_overflow_span_clamps",
    "reaching_early_stop",
    "reaching_multiple_keys_same_base",
    "reaching_empty_index",
    "store_indexed_base_zero_not_indexed",
    "store_indexed_success_and_replace",
    "store_indexed_throw_new_key_rolls_back",
    "store_indexed_throw_known_key_keeps_index",
    "store_indexed_throw_base_zero_records_unchanged",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in resource_address_index.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("null_base",
     "return base &&", "return true &&",
     "touches_null_base_rejected"),
    ("span_end",
     "base - address < span", "base - address <= span",
     "touches_span_end_edges"),
    ("max_extent",
     "group.max_extent = (std::max)(group.max_extent, extent);",
     "group.max_extent = extent;",
     "reaching_backward_over_shorter_to_older_larger_small_group"),
    ("backward_extent",
     "if (from - it->first < it->second.extent && f(it->second.key)) return;",
     "if (f(it->second.key)) return;",
     "reaching_entry_before_from_spanning"),
    ("overflow_clamp",
     "span > (std::numeric_limits<std::uint64_t>::max)() - from",
     "span > (std::numeric_limits<std::uint64_t>::max)()",
     "reaching_overflow_span_clamps"),
    ("rollback",
     "if (base && !known) index.erase(base, key);",
     "if (base && known) index.erase(base, key);",
     "store_indexed_throw_new_key_rolls_back"),
]

MUTANT_TARGETS = tuple(f"resource_address_index_unit_{name}_mut" for name, *_ in MUTATIONS)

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

    if len(CASES) != 23 or len(set(CASES)) != 23:
        errors.append(f"expected 23 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("return base && (address <= base ? base - address < span : address - base < bytes);",
                   "base - address < span",
                   "address - base < bytes",
                   "static constexpr std::uint64_t large = 64 * 1024;",
                   "groups_[extent > large]",
                   "const std::uint64_t extent = (std::max)(bytes, std::uint64_t{1});",
                   "if (it->second.extent == extent) return;",
                   "group.max_extent = (std::max)(group.max_extent, extent);",
                   "group.by_base.erase(it);",
                   "span > (std::numeric_limits<std::uint64_t>::max)() - from",
                   "group.by_base.lower_bound(from)",
                   "if (from - it->first >= group.max_extent) break;",
                   "if (from - it->first < it->second.extent && f(it->second.key)) return;",
                   "if (base) index.insert(base, bytes, key);",
                   "if (base && !known) index.erase(base, key);",
                   "records.insert_or_assign(key, info);"):
        if needle not in header:
            errors.append(f"src/startup_stubs/resource_address_index.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "startup_stubs/resource_address_index.h"', '"--case"',
                   "64 * 1024", "injected insert failure", "ThrowingRecords",
                   "for_each_reaching", "store_indexed",
                   "PASS: resource_address_index_unit: %d/%d cases passed"):
        if needle not in cpp:
            errors.append(f"tests/resource_address_index_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/resource_address_index_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi"):
        if banned in cpp:
            errors.append(f"tests/resource_address_index_unit_check.cpp must stay portable, found {banned!r}")
    # No constexpr local is odr-used inside a lambda (MSVC C3493): every
    # local constant a lambda could see is static constexpr.
    if re.search(r"(?m)^\s*constexpr .*;$", cpp):
        errors.append("tests/resource_address_index_unit_check.cpp must use static constexpr, not plain constexpr, for local constants")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(resource_address_index_unit_check",
                   "target_compile_features(resource_address_index_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/resource_address_index.h",
                   "resource_address_index_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/resource_address_index_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"resource_address_index_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/resource_address_index_unit.cmake does not register test resource_address_index_unit_{name}")
    for target in ("resource_address_index_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/resource_address_index_unit.cmake does not define executable {target}")
        if target != "resource_address_index_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in resource_address_index.h, expected exactly once")
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"resource_address_index_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("AddressIndex", "address_span_touches", "store_indexed",
                   "touches_null_base_rejected", "touches_span_end_edges",
                   "reaching_backward_over_shorter_to_older_larger_small_group",
                   "reaching_entry_before_from_spanning",
                   "reaching_overflow_span_clamps",
                   "store_indexed_throw_new_key_rolls_back",
                   "null_base_mut", "span_end_mut", "max_extent_mut",
                   "backward_extent_mut", "overflow_clamp_mut", "rollback_mut",
                   "ctest --preset dev --no-tests=error -R '^resource_address_index_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/resource-address-index-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/resource-address-index-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/resource_address_index_unit_meta_check.py":
        errors.append("tests/checks/python-linux/resource_address_index_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution with g++: the real test, then every mutant.
    # The temporary directory is removed in the finally block below.
    cxx = shutil.which("g++")
    if cxx is None:
        print("FAIL: g++ not found; cannot execute the address index test on Linux", file=sys.stderr)
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="resource_address_index_unit_"))
    try:
        binary = tmp / "resource_address_index_unit_check"
        error = compile_check(cxx, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "23/23 cases passed" not in result.stdout:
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
            (mut_dir / "startup_stubs" / "resource_address_index.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"resource_address_index_unit_{name}_mut"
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
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"PASS: resource_address_index_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed (g++)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
