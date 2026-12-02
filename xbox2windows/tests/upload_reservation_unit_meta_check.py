#!/usr/bin/env python3
"""Portable tests for the upload reservation queues, recycling,
snapshot pools, and totals (Refs #1149).

src/startup_stubs/upload_reservation.h holds UploadQueue (the
per-chunk fence value a signalled submit leaves, or UINT64_MAX
for an unsignalled submit), UploadRingChunk::hold(), the
discard / release-at-submit / resubmit bookkeeping, the
SnapshotPoolTotals counters, and reserve / reuse /
reserve-existing chunk selection. It needs no device or
graphics API: it is plain C++17, and the check
(tests/upload_reservation_unit_check.cpp) includes only that
header, with a pure in-memory fake fence. This no-arg check
(Linux CI) audits the contract and then executes it natively:
it compiles and runs the real C++ check (all 21 cases, each
also run on its own) and compiles and runs every
CMake-anchored header mutation against its pinned control
case, expecting each mutant to fail loudly (killed). The C++
and meta-check mutation sets are 1:1: every mutation listed
here is compiled against a real C++ copy, with no model-only
mutation. Temporary directories are removed in a finally block.

Compiler note: real compiles run whenever g++ is present (Linux);
on a host without g++ the check tries cl (MSVC) instead, and the
PASS line names the compiler that ran. If neither compiler is
present, the check fails and names both, rather than silently
skipping the native execution.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/upload_reservation_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^upload_reservation_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "upload_reservation.h"
CPP = ROOT / "tests" / "upload_reservation_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "upload_reservation_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "upload-reservation-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "upload_reservation_unit.txt"

CASES = (
    "queue_unsignaled_sticky",
    "queue_completed_zero_null_fence",
    "queue_completed_max_target",
    "queue_completed_bounds",
    "queue_signaled_value_and_mask",
    "hold_duplicate_no_double_count",
    "discard_clears_both_pools",
    "release_and_resubmit_split",
    "release_snapshot_boundary",
    "totals_note_reserved",
    "totals_note_refusal_budget",
    "totals_report",
    "reserve_exact_capacity",
    "reserve_overflow_safe",
    "reuse_blocks_on_recordings",
    "reuse_blocks_on_incomplete_queue",
    "reuse_success_bumps_generation",
    "reserve_existing_prefers_tail",
    "reserve_existing_recycles_first_completed",
    "reserve_existing_refuses_when_blocked",
    "snapshot_pool_numbering",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in upload_reservation.h, and the fragment must apply
# exactly this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("unsignaled_sticky",
     "if ((chunks & 1) && last_use[i] != UINT64_MAX)",
     "if (chunks & 1)",
     "queue_unsignaled_sticky"),
    ("fence_max_complete",
     "return completed != UINT64_MAX && completed >= target;",
     "return completed >= target;",
     "queue_completed_bounds"),
    ("resubmit_gen_check",
     "(upload_chunk_at(i, chunks, snapshot_chunks).generation == released.generation[i] ? intact : recycled) |= bit;",
     "(upload_chunk_at(i, chunks, snapshot_chunks).generation != released.generation[i] ? intact : recycled) |= bit;",
     "release_and_resubmit_split"),
    ("refusal_log_budget",
     "if (reason == SnapshotRefusal::invalid_size || logged_refusals == 8) return false;",
     "if (reason == SnapshotRefusal::invalid_size || logged_refusals == 9) return false;",
     "totals_note_refusal_budget"),
    ("reuse_rec_guard",
     "if (rounded > chunk.capacity || chunk.recordings) return {};",
     "if (rounded > chunk.capacity) return {};",
     "reuse_blocks_on_recordings"),
    ("reuse_double_count",
     "return reserve_upload_chunk(chunk, rounded);",
     "return reserve_upload_chunk(chunk, rounded, totals);",
     "reuse_success_bumps_generation"),
]

MUTANT_TARGETS = tuple(f"upload_reservation_unit_{name}_mut" for name, *_ in MUTATIONS)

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

    if len(CASES) != 21 or len(set(CASES)) != 21:
        errors.append(f"expected 21 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("if ((chunks & 1) && last_use[i] != UINT64_MAX)",
                   "last_use[i] = signaled ? value : UINT64_MAX;",
                   "if (!target) return true;",
                   "if (target == UINT64_MAX) return false;",
                   "return completed != UINT64_MAX && completed >= target;",
                   "if (!(recording & bit)) {",
                   "++recordings;",
                   "if (recording & 1) --upload_chunk_at(i, chunks, snapshot_chunks).recordings;",
                   "released.generation[i] = chunk.generation;",
                   "(upload_chunk_at(i, chunks, snapshot_chunks).generation == released.generation[i] ? intact : recycled) |= bit;",
                   "used_bytes = used_bytes - recycled + rounded;",
                   "if (used_bytes > high_water_bytes) high_water_bytes = used_bytes;",
                   "if (reason == SnapshotRefusal::invalid_size || logged_refusals == 8) return false;",
                   "if (chunk.used > chunk.capacity || rounded > chunk.capacity - chunk.used) return {};",
                   "if (rounded > chunk.capacity || chunk.recordings) return {};",
                   "if (totals) totals->note_reserved(rounded, recycled);",
                   "return reserve_upload_chunk(chunk, rounded);",
                   "snapshot pool: used %llu bytes, high-water %llu bytes, chunks %zu, reserved %llu bytes in %llu reservations, "):
        if needle not in header:
            errors.append(f"src/startup_stubs/upload_reservation.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "startup_stubs/upload_reservation.h"', '"--case"',
                   "PASS: upload_reservation_unit: %d/%d cases passed",
                   "queue_unsignaled_sticky", "queue_completed_bounds",
                   "queue_completed_zero_null_fence", "queue_completed_max_target",
                   "hold_duplicate_no_double_count", "discard_clears_both_pools",
                   "release_and_resubmit_split", "release_snapshot_boundary",
                   "totals_note_reserved", "totals_note_refusal_budget",
                   "totals_report", "reserve_exact_capacity",
                   "reserve_overflow_safe", "reuse_blocks_on_recordings",
                   "reuse_blocks_on_incomplete_queue",
                   "reuse_success_bumps_generation",
                   "reserve_existing_prefers_tail",
                   "reserve_existing_recycles_first_completed",
                   "reserve_existing_refuses_when_blocked",
                   "snapshot_pool_numbering", "GetCompletedValue",
                   "snapshot_chunk_base"):
        if needle not in cpp:
            errors.append(f"tests/upload_reservation_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/upload_reservation_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12.h", "CreateDevice", "psapi", "__int128",
                   "unistd.h", "pthread.h"):
        if banned in cpp:
            errors.append(f"tests/upload_reservation_unit_check.cpp must stay portable, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(upload_reservation_unit_check",
                   "target_compile_features(upload_reservation_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/upload_reservation.h",
                   "upload_reservation_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/upload_reservation_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"upload_reservation_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/upload_reservation_unit.cmake does not register test upload_reservation_unit_{name}")
    for target in ("upload_reservation_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/upload_reservation_unit.cmake does not define executable {target}")
        if target != "upload_reservation_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/upload_reservation.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/upload_reservation.h")
        if f"upload_reservation_unit_{name}/startup_stubs/upload_reservation.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in upload_reservation.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"upload_reservation_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("upload_reservation", "queue_unsignaled_sticky",
                   "queue_completed_zero_null_fence", "queue_completed_max_target",
                   "queue_completed_bounds", "queue_signaled_value_and_mask",
                   "hold_duplicate_no_double_count", "discard_clears_both_pools",
                   "release_and_resubmit_split", "release_snapshot_boundary",
                   "totals_note_reserved", "totals_note_refusal_budget",
                   "totals_report", "reserve_exact_capacity",
                   "reserve_overflow_safe", "reuse_blocks_on_recordings",
                   "reuse_blocks_on_incomplete_queue",
                   "reuse_success_bumps_generation",
                   "reserve_existing_prefers_tail",
                   "reserve_existing_recycles_first_completed",
                   "reserve_existing_refuses_when_blocked",
                   "snapshot_pool_numbering",
                   "unsignaled_sticky_mut", "fence_max_complete_mut",
                   "resubmit_gen_check_mut", "refusal_log_budget_mut",
                   "reuse_rec_guard_mut", "reuse_double_count_mut",
                   "ctest --preset dev --no-tests=error -R '^upload_reservation_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/upload-reservation-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/upload-reservation-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/upload_reservation_unit_meta_check.py":
        errors.append("tests/checks/python-linux/upload_reservation_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution: the real test, then every mutant. The compiler
    # is g++ when present, cl otherwise; neither means no native run.
    cxx, kind = find_compiler()
    if cxx is None:
        print("FAIL: no C++ compiler found (neither g++ nor cl); "
              "cannot execute the upload reservation unit test", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="upload_reservation_unit_"))
    try:
        binary = tmp / f"upload_reservation_unit_check{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "21/21 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"upload_reservation_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "upload_reservation.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"upload_reservation_unit_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [tmp / f"upload_reservation_unit_{name}", ROOT / "src"],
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

    print(f"PASS: upload_reservation_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
