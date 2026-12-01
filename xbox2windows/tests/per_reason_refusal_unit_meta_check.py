#!/usr/bin/env python3
"""Portable tests for x2w_startup::PerReasonRefusalCensus (Refs #1149).

src/startup_stubs/per_reason_refusal_census.h is a lock-protected,
bounded per-(key, reason) refusal census: note() sanitizes the label
and reason (nullptr/"" fall back to "per-reason"/"unknown", CR/LF
become spaces, the label is truncated to 31 chars and the reason to
63), counts distinct (key, reason) pairs up to max_entries == 128
with detail reporting for the first detail_entries == 8, keeps
per-key totals up to max_keys == 1024 (key 0 counted apart as
unkeyed), and report() emits a summary, per-pair lines, the
top_keys == 32 key totals (calls descending, smaller key winning
ties), a key-overflow line, and a no-pipeline-key line, with
periodic (only_if_changed) deltas that a forced report must not
clear. It needs no device or graphics API: it is plain C++17, and
the check (tests/per_reason_refusal_unit_check.cpp) includes only
that header. This no-arg check (Linux CI) audits the contract and
then executes it natively: it compiles and runs the real C++ check
(all 26 cases, each also run on its own) and compiles and runs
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

/tmp/pe-env/bin/python -B tests/per_reason_refusal_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^per_reason_refusal_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "per_reason_refusal_census.h"
CPP = ROOT / "tests" / "per_reason_refusal_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "per_reason_refusal_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "per-reason-refusal-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "per_reason_refusal_unit.txt"

CASES = (
    "ctor_default_label",
    "ctor_null_label",
    "ctor_empty_label",
    "ctor_long_label_truncated",
    "ctor_label_newlines",
    "reason_null_empty_merge",
    "reason_newlines_sanitized",
    "reason_long_truncated",
    "distinct_pairs_first_frame",
    "duplicate_preserves_first_frame",
    "frame_negative_omitted_zero_emitted",
    "detail_budget_boundary",
    "max_entries_saturation",
    "keys_past_pair_cap",
    "max_keys_saturation_unstored",
    "key_zero_ranked_excluded",
    "key_zero_entry_cap",
    "report_empty_and_forced",
    "report_forced_leaves_delta",
    "report_periodic_delta_only_changed",
    "report_top_keys_sort_tie_break",
    "report_top_keys_cutoff_32",
    "report_key_overflow_omission_emission",
    "report_key_overflow_delta_change",
    "report_unkeyed_delta",
    "multithreaded_note_report",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in per_reason_refusal_census.h, and the fragment must apply
# exactly this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("reason_overwrite",
     "if (entries_[i].key == key && std::strcmp(entries_[i].reason, reason) == 0) {",
     "if (entries_[i].key == key) {",
     "distinct_pairs_first_frame"),
    ("detail_budget",
     "const bool detail = entry_count_ < detail_entries;",
     "const bool detail = entry_count_ <= detail_entries;",
     "detail_budget_boundary"),
    ("key_tie_order",
     "(keys_[i].calls == keys_[best].calls && keys_[i].key < keys_[best].key)",
     "(keys_[i].calls == keys_[best].calls && keys_[i].key > keys_[best].key)",
     "report_top_keys_sort_tie_break"),
    ("key_zero_ranked",
     "if (key == 0) {",
     "if (key == 0 && false) {",
     "key_zero_ranked_excluded"),
    ("forced_report_delta",
     "if (only_if_changed) reported_ = total_;  // a forced report leaves periodic deltas intact",
     "reported_ = total_;",
     "report_forced_leaves_delta"),
    ("sanitize_newline",
     " ' ' : c;",
     " c : c;",
     "reason_newlines_sanitized"),
    ("overflow_account",
     "++overflow_calls_;",
     "overflow_calls_ += 0;",
     "max_entries_saturation"),
]

MUTANT_TARGETS = tuple(f"per_reason_refusal_unit_{name}_mut" for name, *_ in MUTATIONS)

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

    if len(CASES) != 26 or len(set(CASES)) != 26:
        errors.append(f"expected 26 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("static constexpr unsigned max_entries = 128;",
                   "static constexpr unsigned detail_entries = 8;",
                   "static constexpr unsigned max_keys = 1024;",
                   "static constexpr unsigned top_keys = 32;",
                   "static constexpr std::size_t max_label_bytes = 32;",
                   "static constexpr std::size_t max_reason_bytes = 64;",
                   'copy_sanitized(label_, sizeof(label_), label, "per-reason");',
                   'copy_sanitized(reason, sizeof(reason), reason_name, "unknown");',
                   "if (entry_count_ >= max_entries) {",
                   "++overflow_calls_;",
                   "const bool detail = entry_count_ < detail_entries;",
                   "if (only_if_changed) reported_ = total_;",
                   "if (only_if_changed && !changed) return false;",
                   "if (key == 0) {",
                   "++unkeyed_calls_;",
                   "keys_[i].key < keys_[best].key",
                   "no-pipeline-key: calls %llu",
                   "key-overflow: keys %u calls %llu unstored-calls %llu",
                   "first_seen_frame=%lld"):
        if needle not in header:
            errors.append(f"src/startup_stubs/per_reason_refusal_census.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "startup_stubs/per_reason_refusal_census.h"', '"--case"',
                   "PASS: per_reason_refusal_unit: %d/%d cases passed",
                   "static constexpr", "std::thread", "max_entries", "max_keys",
                   "detail_entries", "top_keys", "first_seen_frame",
                   "no-pipeline-key", "key-overflow", "multithreaded_note_report",
                   "report_forced_leaves_delta", "max_keys_saturation_unstored"):
        if needle not in cpp:
            errors.append(f"tests/per_reason_refusal_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/per_reason_refusal_unit_check.cpp does not dispatch case {name!r}")
    # Note: the expected report lines legitimately contain the
    # "x2w-d3d12" prefix the header itself emits, so d3d12 is not
    # banned here; only device/API headers and calls are.
    for banned in ("windows.h", "CreateDevice", "psapi", "__int128",
                   "unistd.h", "pthread.h"):
        if banned in cpp:
            errors.append(f"tests/per_reason_refusal_unit_check.cpp must stay portable, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all seven controls.
    for needle in ("add_executable(per_reason_refusal_unit_check",
                   "target_compile_features(per_reason_refusal_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/per_reason_refusal_census.h",
                   "per_reason_refusal_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/per_reason_refusal_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"per_reason_refusal_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/per_reason_refusal_unit.cmake does not register test per_reason_refusal_unit_{name}")
    for target in ("per_reason_refusal_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/per_reason_refusal_unit.cmake does not define executable {target}")
        if target != "per_reason_refusal_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 7:
        errors.append(f"expected 7 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/per_reason_refusal_census.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/per_reason_refusal_census.h")
        if f"per_reason_refusal_unit_{name}/startup_stubs/per_reason_refusal_census.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in per_reason_refusal_census.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"per_reason_refusal_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("per_reason_refusal", "ctor_default_label", "reason_newlines_sanitized",
                   "distinct_pairs_first_frame", "detail_budget_boundary",
                   "max_entries_saturation", "keys_past_pair_cap",
                   "max_keys_saturation_unstored", "key_zero_ranked_excluded",
                   "key_zero_entry_cap", "report_forced_leaves_delta",
                   "report_top_keys_sort_tie_break", "report_top_keys_cutoff_32",
                   "report_key_overflow_omission_emission",
                   "report_key_overflow_delta_change", "report_unkeyed_delta",
                   "multithreaded_note_report", "reason_overwrite_mut",
                   "detail_budget_mut", "key_tie_order_mut", "key_zero_ranked_mut",
                   "forced_report_delta_mut", "sanitize_newline_mut",
                   "overflow_account_mut",
                   "ctest --preset dev --no-tests=error -R '^per_reason_refusal_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/per-reason-refusal-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/per-reason-refusal-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/per_reason_refusal_unit_meta_check.py":
        errors.append("tests/checks/python-linux/per_reason_refusal_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution: the real test, then every mutant. The compiler
    # is g++ when present, cl otherwise; neither means no native run.
    cxx, kind = find_compiler()
    if cxx is None:
        print("FAIL: no C++ compiler found (neither g++ nor cl); "
              "cannot execute the per-reason refusal unit test", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="per_reason_refusal_unit_"))
    try:
        binary = tmp / f"per_reason_refusal_unit_check{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "26/26 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"per_reason_refusal_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "per_reason_refusal_census.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"per_reason_refusal_unit_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [tmp / f"per_reason_refusal_unit_{name}", ROOT / "src"],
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

    print(f"PASS: per_reason_refusal_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
