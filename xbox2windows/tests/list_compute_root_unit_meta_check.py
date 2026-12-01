#!/usr/bin/env python3
"""Portable tests for x2w_startup::ViewHeapSelection and ComputeTables (Refs #1149).

src/startup_stubs/list_compute_root.h holds the descriptor tables of
the compute root of one command list (slot 35): ViewHeapSelection
records one wrapper for the compute tables when the heap is
shader-visible and for the graphics lookup when the logical heap
is larger than the desktop heap, the two selections independent;
ComputeTables keeps up to 16 descriptor tables under one root
signature and one view heap, clearing all 16 slots when either
changes, refusing a parameter past the range and counting the
refusal, and returning an empty table past the range. It needs no
device or graphics API: it is plain C++17, and the check
(tests/list_compute_root_unit_check.cpp) includes only that header.
This no-arg check (Linux CI) audits the contract and then executes
it natively: it compiles and runs the real C++ check (all 20 cases,
each also run on its own) and compiles and runs every
CMake-anchored header mutation against its pinned control case,
expecting each mutant to fail loudly (killed). The C++ and
meta-check mutation sets are 1:1: every mutation listed here is
compiled against a real C++ copy, with no model-only mutation.
Temporary directories are removed in a finally block.

Compiler note: real compiles run whenever g++ is present (Linux);
on a host without g++ the check tries cl (MSVC) instead, and the
PASS line names the compiler that ran. If neither compiler is
present, the check fails and names both, rather than silently
skipping the native execution.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/list_compute_root_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^list_compute_root_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "list_compute_root.h"
CPP = ROOT / "tests" / "list_compute_root_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "list_compute_root_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "list-compute-root-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "list_compute_root_unit.txt"

CASES = (
    "selection_defaults",
    "selection_equal_counts",
    "selection_logical_plus_one",
    "selection_shader_visible_updates_compute",
    "selection_shader_visible_false_keeps_compute",
    "selection_shader_visible_keeps_graphics",
    "selection_graphics_keeps_compute",
    "selection_both_flags_one_call",
    "selection_later_note_replaces",
    "tables_initial_empty",
    "tables_set_table_ends",
    "tables_set_table_middle_overwrite",
    "tables_same_signature_keeps_tables",
    "tables_null_signature_when_unset_keeps_tables",
    "tables_signature_change_clears",
    "tables_null_signature_from_set_clears",
    "tables_same_heap_keeps_tables",
    "tables_heap_change_clears",
    "tables_set_table_bounds",
    "tables_out_of_range_count_preserved",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in list_compute_root.h, and the fragment must apply
# exactly this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("heap_strict_gt",
     "if (logical_count > desktop_count) graphics = wrapper;",
     "if (logical_count >= desktop_count) graphics = wrapper;",
     "selection_equal_counts"),
    ("compute_shader_visible",
     "if (shader_visible) compute = wrapper;",
     "compute = wrapper; (void)shader_visible;",
     "selection_shader_visible_false_keeps_compute"),
    ("sig_change_clear",
     "if (signature != signature_) clear();",
     "if (signature != signature_) (void)signature_;",
     "tables_signature_change_clears"),
    ("heap_change_clear",
     "if (heap != view_heap_) clear();",
     "if (heap != view_heap_) (void)view_heap_;",
     "tables_heap_change_clears"),
    ("param_upper_bound",
     "if (parameter >= max_parameters) {",
     "if (parameter >= max_parameters - 1) {",
     "tables_set_table_ends"),
    ("out_of_range_counter",
     "++out_of_range_;",
     "(void)out_of_range_;",
     "tables_out_of_range_count_preserved"),
]

MUTANT_TARGETS = tuple(f"list_compute_root_unit_{name}_mut" for name, *_ in MUTATIONS)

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

    if len(CASES) != 20 or len(set(CASES)) != 20:
        errors.append(f"expected 20 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("struct ViewHeapSelection",
                   "if (shader_visible) compute = wrapper;",
                   "if (logical_count > desktop_count) graphics = wrapper;",
                   "class ComputeTables",
                   "static constexpr unsigned max_parameters = 16;",
                   "if (signature != signature_) clear();",
                   "if (heap != view_heap_) clear();",
                   "if (parameter >= max_parameters) {",
                   "++out_of_range_;",
                   "return parameter < max_parameters ? tables_[parameter] : ViewTable{};"):
        if needle not in header:
            errors.append(f"src/startup_stubs/list_compute_root.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "startup_stubs/list_compute_root.h"', '"--case"',
                   "PASS: list_compute_root_unit: %d/%d cases passed",
                   "ViewHeapSelection", "ComputeTables", "ViewTable",
                   "max_parameters", "out_of_range_count",
                   "selection_equal_counts",
                   "selection_shader_visible_false_keeps_compute",
                   "tables_signature_change_clears",
                   "tables_heap_change_clears",
                   "tables_set_table_bounds",
                   "tables_out_of_range_count_preserved"):
        if needle not in cpp:
            errors.append(f"tests/list_compute_root_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/list_compute_root_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "CreateDevice", "psapi", "__int128",
                   "unistd.h", "pthread.h"):
        if banned in cpp:
            errors.append(f"tests/list_compute_root_unit_check.cpp must stay portable, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(list_compute_root_unit_check",
                   "target_compile_features(list_compute_root_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/list_compute_root.h",
                   "list_compute_root_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/list_compute_root_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"list_compute_root_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/list_compute_root_unit.cmake does not register test list_compute_root_unit_{name}")
    for target in ("list_compute_root_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/list_compute_root_unit.cmake does not define executable {target}")
        if target != "list_compute_root_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/list_compute_root.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/list_compute_root.h")
        if f"list_compute_root_unit_{name}/startup_stubs/list_compute_root.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in list_compute_root.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"list_compute_root_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("ViewHeapSelection", "ComputeTables",
                   "heap_strict_gt_mut", "compute_shader_visible_mut",
                   "sig_change_clear_mut", "heap_change_clear_mut",
                   "param_upper_bound_mut", "out_of_range_counter_mut",
                   "ctest --preset dev --no-tests=error -R '^list_compute_root_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/list-compute-root-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/list-compute-root-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/list_compute_root_unit_meta_check.py":
        errors.append("tests/checks/python-linux/list_compute_root_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution: the real test, then every mutant. The compiler
    # is g++ when present, cl otherwise; neither means no native run.
    cxx, kind = find_compiler()
    if cxx is None:
        print("FAIL: no C++ compiler found (neither g++ nor cl); "
              "cannot execute the list compute root unit test", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="list_compute_root_unit_"))
    try:
        binary = tmp / f"list_compute_root_unit_check{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "20/20 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"list_compute_root_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "list_compute_root.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"list_compute_root_unit_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [tmp / f"list_compute_root_unit_{name}", ROOT / "src"],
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

    print(f"PASS: list_compute_root_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
