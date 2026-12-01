#!/usr/bin/env python3
"""Portable tests for x2w_api_trace (Refs #1149).

src/startup_stubs/api_trace.h declares, for each provider/slot pair,
which arguments hold the outputs a provider call writes, decides what
a comparison of those outputs observed (Unknown / Unreadable / Same /
Changed, with a partial flag when some declared output could not be
compared), and renders that decision as text. It needs no device or
loader: it is plain C++17, and the check
(tests/api_trace_unit_check.cpp) includes only that header. This
no-arg check (Linux CI) audits the contract and then executes it
natively with g++ -std=c++17 -Wall -Wextra -Werror: it compiles and
runs the real C++ check (all 27 cases, each also run on its own) and
compiles and runs every CMake-anchored header mutation against its
pinned control case, expecting each mutant to fail loudly (killed).
The C++ and meta-check mutation sets are 1:1: every mutation listed
here is compiled against a real C++ copy, with no model-only
mutation. Temporary directories are removed in a finally block.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/api_trace_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^api_trace_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "api_trace.h"
CPP = ROOT / "tests" / "api_trace_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "api_trace_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "api-trace-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "api_trace_unit.txt"

CASES = (
    "declared_all_15",
    "declared_unknown_provider",
    "declared_unknown_slot",
    "declared_cross_provider_mismatch",
    "decide_null_contract",
    "decide_all_unreadable",
    "decide_one_output_same",
    "decide_one_output_changed",
    "decide_two_output_same",
    "decide_two_output_first_changed",
    "decide_two_output_second_changed",
    "decide_two_output_both_changed",
    "decide_partial_same",
    "decide_partial_changed",
    "decide_zero_bytes_skipped",
    "decide_diff_at_last_byte",
    "format_unknown",
    "format_unreadable",
    "format_same",
    "format_same_partial",
    "format_changed_arg",
    "format_changed_arg_partial",
    "format_changed_two_args",
    "format_changed_two_args_partial",
    "format_slot_argument_mapping",
    "format_null_contract_fallback",
    "format_small_buffer_truncation",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in api_trace.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("unreadable_same",
     "if (!checked) report.outcome = Outcome::Unreadable;",
     "if (!checked) report.outcome = Outcome::Same;",
     "decide_all_unreadable"),
    ("partial_flag",
     "report.partial = checked != declared_count;",
     "report.partial = false;",
     "decide_partial_same"),
    ("zero_bytes_skip",
     "if (!compared[i] || !bytes[i]) continue;",
     "if (!compared[i]) continue;",
     "decide_zero_bytes_skipped"),
    ("second_arg_map",
     "const int second = contract && contract->second != no_argument ? contract->second : -1;",
     "const int second = contract && contract->second != no_argument ? contract->first : -1;",
     "format_slot_argument_mapping"),
    ("slot_lookup",
     "if (entry.provider == provider && entry.slot == slot) return &entry;",
     "if ((void)provider, entry.slot == slot) return &entry;",
     "declared_cross_provider_mismatch"),
    ("format_partial_suffix",
     'std::snprintf(out, size, "same%s", report.partial ? ",partial" : "");',
     'std::snprintf(out, size, "same%s", report.partial ? "" : "");',
     "format_same_partial"),
]

MUTANT_TARGETS = tuple(f"api_trace_unit_{name}_mut" for name, *_ in MUTATIONS)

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

    if len(CASES) != 27 or len(set(CASES)) != 27:
        errors.append(f"expected 27 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("constexpr unsigned char no_argument = 0xff;",
                   "constexpr int max_outputs = 2;",
                   "constexpr std::size_t max_snapshot = 64;",
                   "{0x01acd177, 15, 3, 0, 2, 4, 8},",
                   "{0x01acd177, 20, 3, 1, no_argument, 4, 4},",
                   "{0xcef4fac0, 3, 3, 0, 2, 4, 8},",
                   "{0x37e56907, 15, 0, 16, no_argument, no_argument, 0},",
                   "if (entry.provider == provider && entry.slot == slot) return &entry;",
                   "if (!contract) return report;",
                   "if (!compared[i] || !bytes[i]) continue;",
                   "report.partial = checked != declared_count;",
                   "if (!checked) report.outcome = Outcome::Unreadable;",
                   "const int second = contract && contract->second != no_argument ? contract->second : -1;",
                   'std::snprintf(out, size, "same%s", report.partial ? ",partial" : "");',
                   'std::snprintf(out, size, "changed:%d%s", a0, report.partial ? ",partial" : "");'):
        if needle not in header:
            errors.append(f"src/startup_stubs/api_trace.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable
    # and purely in-memory (no temporary files).
    for needle in ('#include "startup_stubs/api_trace.h"', '"--case"',
                   "PASS: api_trace_unit: %d/%d cases passed",
                   "max_snapshot", "decide_diff_at_last_byte",
                   "decide_zero_bytes_skipped",
                   "format_slot_argument_mapping",
                   "format_small_buffer_truncation",
                   "declared_cross_provider_mismatch",
                   "changed:0,partial", "changed:3,4,partial", "changed:-1"):
        if needle not in cpp:
            errors.append(f"tests/api_trace_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/api_trace_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi",
                   "std::filesystem", "tmpfile", "fopen"):
        if banned in cpp:
            errors.append(f"tests/api_trace_unit_check.cpp must stay portable and in-memory, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(api_trace_unit_check",
                   "target_compile_features(api_trace_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/api_trace.h",
                   "api_trace_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/api_trace_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"api_trace_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/api_trace_unit.cmake does not register test api_trace_unit_{name}")
    for target in ("api_trace_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/api_trace_unit.cmake does not define executable {target}")
        if target != "api_trace_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/api_trace.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/api_trace.h")
        if f"api_trace_unit_{name}/startup_stubs/api_trace.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    # The CMake fragment escapes inner double quotes as \", so the
    # expected call is built with the same escaping.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in api_trace.h, expected exactly once")
        escaped_anchor = anchor.replace('"', '\\"')
        escaped_replacement = replacement.replace('"', '\\"')
        call = f'string(REPLACE "{escaped_anchor}" "{escaped_replacement}"'
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"api_trace_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("api_trace", "declared_all_15",
                   "declared_cross_provider_mismatch",
                   "decide_all_unreadable", "decide_zero_bytes_skipped",
                   "decide_diff_at_last_byte", "format_changed_arg",
                   "format_slot_argument_mapping",
                   "format_null_contract_fallback",
                   "format_small_buffer_truncation",
                   "unreadable_same_mut", "partial_flag_mut",
                   "zero_bytes_skip_mut", "second_arg_map_mut",
                   "slot_lookup_mut", "format_partial_suffix_mut",
                   "ctest --preset dev --no-tests=error -R '^api_trace_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/api-trace-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/api-trace-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/api_trace_unit_meta_check.py":
        errors.append("tests/checks/python-linux/api_trace_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution with g++: the real test, then every mutant.
    # The temporary directory is removed in the finally block below.
    cxx = shutil.which("g++")
    if cxx is None:
        print("FAIL: g++ not found; cannot execute the api trace unit test on Linux", file=sys.stderr)
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="api_trace_unit_"))
    try:
        binary = tmp / "api_trace_unit_check"
        error = compile_check(cxx, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "27/27 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"api_trace_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "api_trace.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"api_trace_unit_{name}_mut"
            error = compile_check(cxx, [tmp / f"api_trace_unit_{name}", ROOT / "src"], mut_binary)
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

    print(f"PASS: api_trace_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed (g++)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
