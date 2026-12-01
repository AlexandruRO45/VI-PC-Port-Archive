#!/usr/bin/env python3
"""Portable tests for x2w_local::classify_null_binding (Refs #1149).

src/startup_stubs/null_binding_cause.h classifies why a translated
draw bound a null descriptor, from nine boolean facts, with a
strict precedence order: a buffer ring failure outranks a bound
buffer, a bound buffer outranks an unreadable table entry and an
unknown token, an unreadable table entry outranks an unknown token,
an unknown token from a table outranks the texture wrapper and
dimension checks, and only then do the texture and buffer paths
decide. It needs no device or loader: it is plain C++17, and the
check (tests/null_binding_cause_unit_check.cpp) includes only that
header. This no-arg check (Linux CI) audits the contract and then
executes it natively with g++ -std=c++17 -Wall -Wextra -Wpedantic
-Werror (on a host without g++ the check tries cl (MSVC) instead):
it compiles and runs the real C++ check (all 10 cases, each also
run on its own) and compiles and runs every CMake-anchored header
mutation against its pinned control case, expecting each mutant to
fail loudly (killed). The C++ and meta-check mutation sets are 1:1:
every mutation listed here is compiled against a real C++ copy,
with no model-only mutation. Temporary directories are removed in
a finally block.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/null_binding_cause_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^null_binding_cause_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "null_binding_cause.h"
CPP = ROOT / "tests" / "null_binding_cause_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "null_binding_cause_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "null-binding-cause-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "null_binding_cause_unit.txt"

CASES = (
    "enum_label_contract",
    "ring_full_precedence",
    "buffer_bound_precedence",
    "table_entry_precedence",
    "unknown_token_from_table_precedence",
    "texture_token_magic",
    "texture_wrapper_dimension",
    "texture_ring_ignored",
    "buffer_unreadable_default",
    "truth_table_512",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in null_binding_cause.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
# ring_full_texture and buffer_ring_before_bound share one anchor (the
# ring-failure guard); they differ in the replacement, so each is still
# a distinct single anchored edit.
MUTATIONS = [
    ("ring_full_texture",
     "if (!f.texture && f.ring_failed) return NullCause::ring_full;",
     "if (f.ring_failed) return NullCause::ring_full;",
     "texture_ring_ignored"),
    ("buffer_bound_precedence",
     "if (!f.texture && f.bound) return NullCause::none;",
     "if (!f.texture && f.bound) return NullCause::buffer_unreadable;",
     "buffer_bound_precedence"),
    ("table_entry_readable",
     "if (f.from_table && !f.entry_readable) return NullCause::table_entry;",
     "if (f.from_table && f.entry_readable) return NullCause::table_entry;",
     "table_entry_precedence"),
    ("unknown_token_from_table",
     "if (f.from_table && f.token_magic && !f.token_known) return NullCause::unknown_token;",
     "if (f.token_magic && !f.token_known) return NullCause::unknown_token;",
     "unknown_token_from_table_precedence"),
    ("texture_token_magic",
     "if (!f.token_magic) return NullCause::unknown_token;",
     "if (f.token_magic) return NullCause::unknown_token;",
     "texture_token_magic"),
    ("texture_dimension",
     "return f.dimension_matches ? NullCause::none : NullCause::dimension_mismatch;",
     "return f.dimension_matches ? NullCause::dimension_mismatch : NullCause::none;",
     "texture_wrapper_dimension"),
    ("buffer_ring_before_bound",
     "if (!f.texture && f.ring_failed) return NullCause::ring_full;",
     "if (!f.texture && f.ring_failed && !f.bound) return NullCause::ring_full;",
     "ring_full_precedence"),
]

MUTANT_TARGETS = tuple(f"null_binding_cause_unit_{name}_mut" for name, *_ in MUTATIONS)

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
    for needle in ("none = -1,",
                   "constexpr int null_cause_count = 6;",
                   '{"entry", "buffer", "token", "wrapper", "dimension", "ring_full"}',
                   "bool texture = false;",
                   "bool from_table = false;",
                   "bool entry_readable = false;",
                   "bool token_magic = false;",
                   "bool token_known = false;",
                   "bool resource_wrapper = false;",
                   "bool dimension_matches = true;",
                   "bool bound = false;",
                   "bool ring_failed = false;",
                   "if (!f.texture && f.ring_failed) return NullCause::ring_full;",
                   "if (!f.texture && f.bound) return NullCause::none;",
                   "if (f.from_table && !f.entry_readable) return NullCause::table_entry;",
                   "if (f.from_table && f.token_magic && !f.token_known) return NullCause::unknown_token;",
                   "if (!f.token_magic) return NullCause::unknown_token;",
                   "if (!f.resource_wrapper) return NullCause::texture_wrapper;",
                   "return f.dimension_matches ? NullCause::none : NullCause::dimension_mismatch;",
                   "return f.bound ? NullCause::none : NullCause::buffer_unreadable;"):
        if needle not in header:
            errors.append(f"src/startup_stubs/null_binding_cause.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable
    # and purely in-memory (no temporary files, no lambdas).
    for needle in ('#include "startup_stubs/null_binding_cause.h"', '"--case"',
                   "PASS: null_binding_cause_unit: %d/%d cases passed",
                   "static constexpr", "truth_table_512", "facts_from_mask",
                   "expected_null_binding", "ring_full_precedence",
                   "buffer_bound_precedence", "table_entry_precedence",
                   "unknown_token_from_table_precedence",
                   "texture_token_magic", "texture_wrapper_dimension",
                   "texture_ring_ignored", "buffer_unreadable_default",
                   "enum_label_contract"):
        if needle not in cpp:
            errors.append(f"tests/null_binding_cause_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/null_binding_cause_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi",
                   "std::filesystem", "tmpfile", "fopen"):
        if banned in cpp:
            errors.append(f"tests/null_binding_cause_unit_check.cpp must stay portable and in-memory, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all seven controls.
    for needle in ("add_executable(null_binding_cause_unit_check",
                   "target_compile_features(null_binding_cause_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/null_binding_cause.h",
                   "null_binding_cause_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/null_binding_cause_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"null_binding_cause_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/null_binding_cause_unit.cmake does not register test null_binding_cause_unit_{name}")
    for target in ("null_binding_cause_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/null_binding_cause_unit.cmake does not define executable {target}")
        if target != "null_binding_cause_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 7:
        errors.append(f"expected 7 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/null_binding_cause.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/null_binding_cause.h")
        if f"null_binding_cause_unit_{name}/startup_stubs/null_binding_cause.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in null_binding_cause.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"null_binding_cause_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("null_binding_cause", "enum_label_contract",
                   "ring_full_precedence", "buffer_bound_precedence",
                   "table_entry_precedence",
                   "unknown_token_from_table_precedence",
                   "texture_token_magic", "texture_wrapper_dimension",
                   "texture_ring_ignored", "buffer_unreadable_default",
                   "truth_table_512", "ring_full_texture_mut",
                   "buffer_bound_precedence_mut",
                   "table_entry_readable_mut",
                   "unknown_token_from_table_mut",
                   "texture_token_magic_mut", "texture_dimension_mut",
                   "buffer_ring_before_bound_mut",
                   "ctest --preset dev --no-tests=error -R '^null_binding_cause_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/null-binding-cause-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/null-binding-cause-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/null_binding_cause_unit_meta_check.py":
        errors.append("tests/checks/python-linux/null_binding_cause_unit.txt must list exactly this check")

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
              "cannot execute the null binding cause unit test", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="null_binding_cause_unit_"))
    try:
        binary = tmp / f"null_binding_cause_unit_check{suffix}"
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
            mut_dir = tmp / f"null_binding_cause_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "null_binding_cause.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"null_binding_cause_unit_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [tmp / f"null_binding_cause_unit_{name}", ROOT / "src"], mut_binary)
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

    print(f"PASS: null_binding_cause_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
