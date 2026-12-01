#!/usr/bin/env python3
"""Portable tests for x2w_audio (Refs #1149).

src/startup_stubs/audio_telemetry.h is pure helpers with no Windows
or Opus calls: saturating 64-bit counter increments, a snapshot of
the eleven Opus counters, a saturating running total, and the total
of the eight refusal fields. The check
(tests/audio_telemetry_check.cpp) includes only that header. This
no-arg check (Linux CI) audits the contract and then executes it
natively with g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread: it
compiles and runs the real C++ check (all 24 cases, each also run on
its own) and compiles and runs every CMake-anchored header mutation
against its pinned control case, expecting each mutant to fail loudly
(killed). The C++ and meta-check mutation sets are 1:1: every
mutation listed here is compiled against a real C++ copy, with no
model-only mutation. Temporary directories are removed in a finally
block.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/audio_telemetry_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^audio_telemetry' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "audio_telemetry.h"
CPP = ROOT / "tests" / "audio_telemetry_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "audio_telemetry.cmake"
DOC = ROOT / "docs" / "experiments" / "audio-telemetry.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "audio_telemetry.txt"

CASES = (
    "saturating_add_zero_amount_zero",
    "saturating_add_zero_amount_max",
    "saturating_add_default_one",
    "saturating_add_exact_fit",
    "saturating_add_overflow_by_one",
    "saturating_add_max_to_nonzero",
    "saturating_add_concurrent_exact",
    "saturating_add_concurrent_saturation",
    "snapshot_zero_init",
    "snapshot_distinct_primes",
    "saturating_total_basic",
    "saturating_total_exact_fit",
    "saturating_total_overflow_by_one",
    "refused_total_ignores_non_refused",
    "refused_total_single_header",
    "refused_total_single_short_command",
    "refused_total_single_unknown_handle",
    "refused_total_single_queue_full",
    "refused_total_single_invalid_argument",
    "refused_total_single_opus_error",
    "refused_total_single_capacity",
    "refused_total_single_out_of_memory",
    "refused_total_sum_all_refused",
    "refused_total_cross_field_overflow",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in audio_telemetry.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("add_overflow",
     "amount > (std::numeric_limits<std::uint64_t>::max)() - seen",
     "amount < (std::numeric_limits<std::uint64_t>::max)() - seen",
     "saturating_add_overflow_by_one"),
    ("add_default",
     "std::uint64_t amount = 1", "std::uint64_t amount = 2",
     "saturating_add_default_one"),
    ("snapshot_swap",
     "counters.packets_decoded.load(std::memory_order_relaxed),",
     "counters.decoded_completions.load(std::memory_order_relaxed),",
     "snapshot_distinct_primes"),
    ("total_overflow",
     "value > (std::numeric_limits<std::uint64_t>::max)() - total",
     "value < (std::numeric_limits<std::uint64_t>::max)() - total",
     "saturating_total_overflow_by_one"),
    ("refused_includes_type3",
     "saturating_total(total, s.refused_header);",
     "saturating_total(total, s.type3_commands);",
     "refused_total_ignores_non_refused"),
    ("refused_capacity",
     "saturating_total(total, s.refused_capacity);",
     "saturating_total(total, 0);",
     "refused_total_single_capacity"),
]

MUTANT_TARGETS = tuple(f"audio_telemetry_{name}_mut" for name, *_ in MUTATIONS)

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

    if len(CASES) != 24 or len(set(CASES)) != 24:
        errors.append(f"expected 24 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("amount > (std::numeric_limits<std::uint64_t>::max)() - seen",
                   "std::uint64_t amount = 1",
                   "compare_exchange_weak",
                   "std::atomic<std::uint64_t> type3_commands{0};",
                   "std::atomic<std::uint64_t> packets_decoded{0};",
                   "std::atomic<std::uint64_t> decoded_completions{0};",
                   "std::atomic<std::uint64_t> refused_out_of_memory{0};",
                   "counters.packets_decoded.load(std::memory_order_relaxed),",
                   "value > (std::numeric_limits<std::uint64_t>::max)() - total",
                   "saturating_total(total, s.refused_header);",
                   "saturating_total(total, s.refused_short_command);",
                   "saturating_total(total, s.refused_unknown_handle);",
                   "saturating_total(total, s.refused_queue_full);",
                   "saturating_total(total, s.refused_invalid_argument);",
                   "saturating_total(total, s.refused_opus_error);",
                   "saturating_total(total, s.refused_capacity);",
                   "saturating_total(total, s.refused_out_of_memory);"):
        if needle not in header:
            errors.append(f"src/startup_stubs/audio_telemetry.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "startup_stubs/audio_telemetry.h"', '"--case"',
                   "kMax - 10", "std::thread", "8000",
                   "PASS: audio_telemetry: %d/%d cases passed"):
        if needle not in cpp:
            errors.append(f"tests/audio_telemetry_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/audio_telemetry_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "opus.h", "d3d12", "D3D12", "CreateDevice", "psapi"):
        if banned in cpp:
            errors.append(f"tests/audio_telemetry_check.cpp must stay portable, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(audio_telemetry_check",
                   "target_compile_features(audio_telemetry_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/audio_telemetry.h",
                   "startup_stubs/audio_telemetry.h",
                   "audio_telemetry_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/audio_telemetry.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"audio_telemetry_{name}" not in fragment:
            errors.append(f"tests/cmake/audio_telemetry.cmake does not register test audio_telemetry_{name}")
    for target in ("audio_telemetry_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/audio_telemetry.cmake does not define executable {target}")
        if target != "audio_telemetry_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in audio_telemetry.h, expected exactly once")
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"audio_telemetry_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("x2w_audio", "saturating_add_overflow_by_one",
                   "saturating_add_default_one", "snapshot_distinct_primes",
                   "saturating_total_overflow_by_one",
                   "refused_total_ignores_non_refused",
                   "refused_total_single_capacity",
                   "add_overflow_mut", "add_default_mut", "snapshot_swap_mut",
                   "total_overflow_mut", "refused_includes_type3_mut",
                   "refused_capacity_mut",
                   "ctest --preset dev --no-tests=error -R '^audio_telemetry'"):
        if needle not in doc:
            errors.append(f"docs/experiments/audio-telemetry.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/audio-telemetry.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/audio_telemetry_meta_check.py":
        errors.append("tests/checks/python-linux/audio_telemetry.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution with g++: the real test, then every mutant.
    # The temporary directory is removed in the finally block below.
    cxx = shutil.which("g++")
    if cxx is None:
        print("FAIL: g++ not found; cannot execute the audio telemetry test on Linux", file=sys.stderr)
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="audio_telemetry_"))
    try:
        binary = tmp / "audio_telemetry_check"
        error = compile_check(cxx, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "24/24 cases passed" not in result.stdout:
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
            (mut_dir / "startup_stubs" / "audio_telemetry.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"audio_telemetry_{name}_mut"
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

    print(f"PASS: audio_telemetry: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed (g++)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
