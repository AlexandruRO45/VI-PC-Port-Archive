#!/usr/bin/env python3
"""Portable tests for x2w_root_constants::Store (Refs #1149).

src/startup_stubs/root_constant_store.h keeps the 32-bit
compute root arguments a recorded command list holds (list
slots 37 and 39): 16 root parameters of 8 words each, with
one bound bit per word so a later dispatch can tell "set to
0" from "never set". A write that starts past those limits
is dropped and one that runs past them is cut off at the end
of the parameter. It needs no device or loader: it is plain
C++17, and the check
(tests/root_constant_store_unit_check.cpp) includes only
that header. This no-arg check (Linux CI) audits the
contract and then executes it natively with g++
-std=c++17 -Wall -Wextra -Wpedantic -Werror (on a host
without g++ the check tries cl (MSVC) instead): it compiles
and runs the real C++ check (all 10 cases, each also run on
its own) and compiles and runs every CMake-anchored header
mutation against its pinned control case, expecting each
mutant to fail loudly (killed). The C++ and meta-check
mutation sets are 1:1: every mutation listed here is
compiled against a real C++ copy, with no model-only
mutation. There is no control for the data == nullptr guard:
dropping it dereferences a null pointer, which CTest reports
as a crash rather than an expected failure, so it has no
clean WILL_FAIL control; null_data still exercises that
guard directly. There is likewise no control for the
parameter / offset guards in set(): weakening one lets a
write index past the kept words, which is undefined
behaviour rather than a wrong result; bad_param and
bad_offset still exercise those guards directly. Temporary
directories are removed in a finally block.

Run the Linux checks with:

./out/pe-env/bin/python -B tests/root_constant_store_unit_meta_check.py
./out/pe-env/bin/python -B tests/form_coverage_check.py
./out/pe-env/bin/python -B tests/docs_links_check.py
./out/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^root_constant_store_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "root_constant_store.h"
CPP = ROOT / "tests" / "root_constant_store_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "root_constant_store_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "root-constant-store-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "root_constant_store_unit.txt"

CASES = (
    "constants",
    "clear",
    "set_stored",
    "set_one",
    "bad_param",
    "bad_offset",
    "zero_count",
    "truncation",
    "null_data",
    "word_oob",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in root_constant_store.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("count_guard",
     "if (!count || !data || parameter >= parameter_count || offset >= words_per_parameter) return Result::dropped;",
     "if (!data || parameter >= parameter_count || offset >= words_per_parameter) return Result::dropped;",
     "zero_count"),
    ("trunc_cut",
     "const bool cut = count > words_per_parameter - offset;",
     "const bool cut = count >= words_per_parameter - offset;",
     "set_stored"),
    ("bound_mask",
     "bound[parameter] |= static_cast<std::uint8_t>(((1u << n) - 1) << offset);",
     "bound[parameter] |= static_cast<std::uint8_t>(((1u << n) - 1));",
     "set_stored"),
    ("is_bound_zero",
     "if (!count || parameter >= parameter_count || offset >= words_per_parameter || count > words_per_parameter - offset)",
     "if (parameter >= parameter_count || offset >= words_per_parameter || count > words_per_parameter - offset)",
     "zero_count"),
    ("clear_bound",
     "for (auto& mask : bound) mask = 0;",
     "for (auto& mask : bound) (void)mask;",
     "clear"),
    ("result_swap",
     "return cut ? Result::truncated : Result::stored;",
     "return cut ? Result::stored : Result::truncated;",
     "set_stored"),
]

MUTANT_TARGETS = tuple(f"root_constant_store_unit_{name}_mut" for name, *_ in MUTATIONS)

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

    if len(CASES) != 10 or len(set(CASES)) != 10:
        errors.append(f"expected 10 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("inline constexpr unsigned parameter_count = 16;",
                   "inline constexpr unsigned words_per_parameter = 8;",
                   "enum class Result { stored, truncated, dropped };",
                   "if (!count || !data || parameter >= parameter_count || offset >= words_per_parameter) return Result::dropped;",
                   "const bool cut = count > words_per_parameter - offset;",
                   "bound[parameter] |= static_cast<std::uint8_t>(((1u << n) - 1) << offset);",
                   "return cut ? Result::truncated : Result::stored;",
                   "if (!count || parameter >= parameter_count || offset >= words_per_parameter || count > words_per_parameter - offset)",
                   "for (auto& mask : bound) mask = 0;",
                   "return parameter >= 0 && parameter < static_cast<int>(parameter_count) && offset >= 0 &&"):
        if needle not in header:
            errors.append(f"src/startup_stubs/root_constant_store.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable
    # and purely in-memory (no temporary files, no lambdas).
    for needle in ('#include "startup_stubs/root_constant_store.h"', '"--case"',
                   "PASS: root_constant_store_unit: %d/%d cases passed",
                   "static constexpr", "kData", "nullptr",
                   "constants", "clear", "set_stored", "set_one",
                   "bad_param", "bad_offset", "zero_count",
                   "truncation", "null_data", "word_oob"):
        if needle not in cpp:
            errors.append(f"tests/root_constant_store_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/root_constant_store_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi",
                   "std::filesystem", "tmpfile", "fopen"):
        if banned in cpp:
            errors.append(f"tests/root_constant_store_unit_check.cpp must stay portable and in-memory, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(root_constant_store_unit_check",
                   "target_compile_features(root_constant_store_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/root_constant_store.h",
                   "root_constant_store_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/root_constant_store_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"root_constant_store_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/root_constant_store_unit.cmake does not register test root_constant_store_unit_{name}")
    for target in ("root_constant_store_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/root_constant_store_unit.cmake does not define executable {target}")
        if target != "root_constant_store_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/root_constant_store.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/root_constant_store.h")
        if f"root_constant_store_unit_{name}/startup_stubs/root_constant_store.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in root_constant_store.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"root_constant_store_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("root_constant_store", "constants", "clear",
                   "set_stored", "set_one", "bad_param", "bad_offset",
                   "zero_count", "truncation", "null_data", "word_oob",
                   "count_guard_mut", "trunc_cut_mut", "bound_mask_mut",
                   "is_bound_zero_mut", "clear_bound_mut", "result_swap_mut",
                   "ctest --preset dev --no-tests=error -R '^root_constant_store_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/root-constant-store-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/root-constant-store-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/root_constant_store_unit_meta_check.py":
        errors.append("tests/checks/python-linux/root_constant_store_unit.txt must list exactly this check")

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
              "cannot execute the root constant store unit test", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="root_constant_store_unit_"))
    try:
        binary = tmp / f"root_constant_store_unit_check{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "10/10 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"root_constant_store_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "root_constant_store.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"root_constant_store_unit_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [tmp / f"root_constant_store_unit_{name}", ROOT / "src"], mut_binary)
            if error is not None:
                print(f"FAIL: {error}", file=sys.stderr)
                return 1
            result = subprocess.run([str(mut_binary), control], capture_output=True, text=True, timeout=60)
            # A mutant is killed only by a loud non-zero exit: it
            # must return non-zero and print a FAIL line.
            if result.returncode == 0 or "FAIL:" not in result.stderr:
                print(f"FAIL: mutation {name} survived: control case {control} returned "
                      f"{result.returncode}:\n{result.stdout}{result.stderr}", file=sys.stderr)
                return 1
            killed += 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"PASS: root_constant_store_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
