#!/usr/bin/env python3
"""Portable tests for the x2w_startup presented-plane helpers (Refs #1149).

src/startup_stubs/present_planes.h holds three pure helpers:
present_plane_resource() reads the first resource of one plane
record (0x48 bytes by default, +0x08 the resource count, +0x10
a pointer to the resource array) only when the caller's
readability check allows the 0x18-byte record and the 8-byte
resource array; select_presented_planes() keeps plane 0 alone
by default, every plane when composite is opted in, and a single
diagnostic plane (wanted >= 0) over composite, falling back to
plane 0 when wanted is past the count; composite_steps() walks
the planes bottom to top, skipping null surfaces and repeats of
a surface already drawn, making the first drawn plane opaque
and every later one blended, up to max_steps. It needs no device
or graphics API: it is plain C++17, and the check
(tests/present_planes_unit_check.cpp) includes only that header.
This no-arg check (Linux CI) audits the contract and then
executes it natively: it compiles and runs the real C++ check
(all 33 cases, each also run on its own) and compiles and runs
every CMake-anchored header mutation against its pinned control
case, expecting each mutant to fail loudly (killed). The C++ and
meta-check mutation sets are 1:1: every mutation listed here is
compiled against a real C++ copy, with no model-only mutation.
Temporary directories are removed in a finally block.

Compiler note: real compiles run whenever g++ is present (Linux);
on a host without g++ the check tries cl (MSVC) instead, and the
PASS line names the compiler that ran. If neither compiler is
present, the check fails and names both, rather than silently
skipping the native execution.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/present_planes_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^present_planes_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "present_planes.h"
CPP = ROOT / "tests" / "present_planes_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "present_planes_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "present-planes-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "present_planes_unit.txt"

CASES = (
    "resource_null_planes",
    "resource_index_zero_count",
    "resource_index_at_count",
    "resource_unreadable_record",
    "resource_zero_resource_count",
    "resource_null_resources",
    "resource_unreadable_resource_array",
    "resource_first_of_many",
    "resource_multi_plane_default_stride",
    "resource_multi_plane_custom_stride",
    "resource_readable_sizes",
    "select_default_plane0",
    "select_composite_opt_in",
    "select_composite_single_plane",
    "select_composite_zero_planes",
    "select_wanted_overrides_composite",
    "select_wanted_zero_overrides_composite",
    "select_wanted_last_plane",
    "select_wanted_at_count_fallback",
    "select_wanted_past_count_fallback",
    "select_wanted_zero_planes_fallback",
    "composite_null_resources",
    "composite_zero_count",
    "composite_zero_max_steps",
    "composite_first_opaque_rest_blended",
    "composite_skip_null_first_plane_opaque",
    "composite_skip_null_middle",
    "composite_dedup_adjacent",
    "composite_dedup_nonadjacent",
    "composite_max_steps_truncation",
    "composite_max_steps_after_nulls_duplicates",
    "composite_single_plane",
    "composite_all_null",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in present_planes.h, and the fragment must apply
# exactly this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("index_bounds",
     "if (!planes || index >= count) return 0;",
     "if (!planes || index > count) return 0;",
     "resource_index_at_count"),
    ("zero_res_count",
     "resource_count == 0",
     "(resource_count == 0 && false)",
     "resource_zero_resource_count"),
    ("select_composite_override",
     "else if (composite)",
     "if (composite)",
     "select_wanted_overrides_composite"),
    ("select_wanted_upper",
     "static_cast<unsigned long>(wanted) < planes",
     "static_cast<unsigned long>(wanted) <= planes",
     "select_wanted_at_count_fallback"),
    ("composite_first_opaque",
     "PlaneStep{i, written != 0}",
     "PlaneStep{i, i != 0}",
     "composite_skip_null_first_plane_opaque"),
    ("composite_dedup",
     "if (repeat) continue;",
     "if (repeat && false) continue;",
     "composite_dedup_nonadjacent"),
    ("composite_max_steps",
     "written < max_steps",
     "((void)max_steps, true)",
     "composite_max_steps_truncation"),
]

MUTANT_TARGETS = tuple(f"present_planes_unit_{name}_mut" for name, *_ in MUTATIONS)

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

    if len(CASES) != 33 or len(set(CASES)) != 33:
        errors.append(f"expected 33 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("inline constexpr std::size_t present_plane_stride = 0x48;",
                   "if (!planes || index >= count) return 0;",
                   "if (!readable(record, 0x18)) return 0;",
                   "if (resource_count == 0 || !resources || !readable(reinterpret_cast<const void*>(resources), 8)) return 0;",
                   "if (wanted >= 0)",
                   "else if (composite)",
                   "static_cast<unsigned long>(wanted) < planes",
                   "steps[written] = PlaneStep{i, written != 0};",
                   "if (repeat) continue;",
                   "written < max_steps",
                   "resources[steps[j].plane] == resources[i]"):
        if needle not in header:
            errors.append(f"src/startup_stubs/present_planes.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "startup_stubs/present_planes.h"', '"--case"',
                   "PASS: present_planes_unit: %d/%d cases passed",
                   "present_plane_resource", "select_presented_planes",
                   "composite_steps", "PlaneStep", "present_plane_stride",
                   "resource_index_at_count", "resource_zero_resource_count",
                   "select_wanted_overrides_composite",
                   "select_wanted_at_count_fallback",
                   "composite_skip_null_first_plane_opaque",
                   "composite_dedup_nonadjacent",
                   "composite_max_steps_truncation"):
        if needle not in cpp:
            errors.append(f"tests/present_planes_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/present_planes_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "CreateDevice", "psapi", "__int128",
                   "unistd.h", "pthread.h"):
        if banned in cpp:
            errors.append(f"tests/present_planes_unit_check.cpp must stay portable, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all seven controls.
    for needle in ("add_executable(present_planes_unit_check",
                   "target_compile_features(present_planes_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/present_planes.h",
                   "present_planes_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/present_planes_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"present_planes_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/present_planes_unit.cmake does not register test present_planes_unit_{name}")
    for target in ("present_planes_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/present_planes_unit.cmake does not define executable {target}")
        if target != "present_planes_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 7:
        errors.append(f"expected 7 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/present_planes.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/present_planes.h")
        if f"present_planes_unit_{name}/startup_stubs/present_planes.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in present_planes.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"present_planes_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("present_planes", "resource_null_planes",
                   "resource_index_zero_count", "resource_index_at_count",
                   "resource_unreadable_record", "resource_zero_resource_count",
                   "resource_null_resources", "resource_unreadable_resource_array",
                   "resource_first_of_many", "resource_multi_plane_default_stride",
                   "resource_multi_plane_custom_stride", "resource_readable_sizes",
                   "select_default_plane0", "select_composite_opt_in",
                   "select_composite_single_plane", "select_composite_zero_planes",
                   "select_wanted_overrides_composite",
                   "select_wanted_zero_overrides_composite",
                   "select_wanted_last_plane", "select_wanted_at_count_fallback",
                   "select_wanted_past_count_fallback",
                   "select_wanted_zero_planes_fallback",
                   "composite_null_resources", "composite_zero_count",
                   "composite_zero_max_steps",
                   "composite_first_opaque_rest_blended",
                   "composite_skip_null_first_plane_opaque",
                   "composite_skip_null_middle", "composite_dedup_adjacent",
                   "composite_dedup_nonadjacent", "composite_max_steps_truncation",
                   "composite_max_steps_after_nulls_duplicates",
                   "composite_single_plane", "composite_all_null",
                   "index_bounds_mut", "zero_res_count_mut",
                   "select_composite_override_mut", "select_wanted_upper_mut",
                   "composite_first_opaque_mut", "composite_dedup_mut",
                   "composite_max_steps_mut",
                   "ctest --preset dev --no-tests=error -R '^present_planes_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/present-planes-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/present-planes-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/present_planes_unit_meta_check.py":
        errors.append("tests/checks/python-linux/present_planes_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution: the real test, then every mutant. The compiler
    # is g++ when present, cl otherwise; neither means no native run.
    cxx, kind = find_compiler()
    if cxx is None:
        print("FAIL: no C++ compiler found (neither g++ nor cl); "
              "cannot execute the present planes unit test", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="present_planes_unit_"))
    try:
        binary = tmp / f"present_planes_unit_check{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "33/33 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"present_planes_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "present_planes.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"present_planes_unit_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [tmp / f"present_planes_unit_{name}", ROOT / "src"],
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

    print(f"PASS: present_planes_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
