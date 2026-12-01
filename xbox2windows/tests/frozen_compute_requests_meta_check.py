#!/usr/bin/env python3
"""Portable tests for x2w::FrozenComputeRequests (Refs #1149).

src/frozen_compute_requests.h is the slot-67 pre-dispatch cache:
put() stores a copy of a ComputeRequest until take() hands it to
dispatch, evicting oldest first when the entry count or the byte
budget runs out, and stats() reports hits, misses, evictions, bytes
and entries. It needs no device or graphics API: it is plain C++17
over std::string, std::list, std::unordered_map and std::mutex, and
the check (tests/frozen_compute_requests_check.cpp) links only that
check plus src/shader_compute_request.cpp (for
compute_request_wave32). This no-arg check (Linux CI) audits the
contract and then executes it natively with g++ -std=c++17 -Wall
-Wextra -Werror -pthread: it compiles and runs the real C++ check
(all 20 cases, each also run on its own) and compiles and runs every
CMake-anchored header mutation against its pinned control case,
expecting each mutant to fail loudly (killed). The C++ and meta-check
mutation sets are 1:1: every mutation listed here is compiled against
a real C++ copy, with no model-only mutation. Temporary directories
are removed in a finally block.

One flag is downgraded, and only that one: the unmodified
src/shader_compute_request.cpp triggers -Wmissing-field-initializers
on g++ 13 at the GraphicsRequest aggregate initialiser in
read_graphics_request (the rtv_request and rtv_formats members have
no explicit initialiser there), so the native compile adds
-Wno-error=missing-field-initializers. Every other warning stays an
error, and the source itself is unchanged.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/frozen_compute_requests_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^frozen_compute_requests' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "frozen_compute_requests.h"
CPP = ROOT / "tests" / "frozen_compute_requests_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "frozen_compute_requests.cmake"
DOC = ROOT / "docs" / "experiments" / "frozen-compute-requests.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "frozen_compute_requests.txt"

CASES = (
    "enabled_defaults",
    "exact_byte_fit",
    "byte_over_by_one_refused",
    "oversized_no_evict",
    "fifo_entry_eviction",
    "byte_eviction_single",
    "byte_eviction_multi",
    "duplicate_before_eviction_entries",
    "duplicate_before_eviction_bytes",
    "duplicate_after_take_reinsert",
    "caller_mutation_isolation",
    "stats_accounting",
    "take_restores_headroom",
    "wave32_set",
    "wave32_clear",
    "wave32_bit_variants",
    "wave32_short_sa",
    "concurrency_distinct",
    "concurrency_same_key_put",
    "concurrency_same_key_take",
)

# name: (header anchor, replacement, control case). Each anchor must
# occur exactly once in frozen_compute_requests.h, and the fragment
# must apply exactly this replacement; the meta check then kills each
# mutant natively.
MUTATIONS = [
    ("enabled_bytes",
     "return max_entries_ && max_bytes_;", "return max_entries_;",
     "enabled_defaults"),
    ("byte_guard",
     "while (requests_.size() >= max_entries_ || bytes_ > max_bytes_ - bytes) {",
     "while (requests_.size() >= max_entries_ || bytes_ > max_bytes_) {",
     "byte_eviction_single"),
    ("duplicate",
     "if (index_.count(request.key)) return;", "if (false) return;",
     "duplicate_before_eviction_entries"),
    ("evicted_counter",
     "++evicted_;", "evicted_ += 0;",
     "stats_accounting"),
    ("wave32_assign",
     "request.wave32 = compute_request_wave32(request.sa);", "request.wave32 = true;",
     "wave32_clear"),
    ("take_bytes",
     "bytes_ -= size(*node);", "bytes_ -= 0;",
     "take_restores_headroom"),
]

MUTANT_TARGETS = tuple(f"frozen_compute_requests_{name}_mut" for name, *_ in MUTATIONS)

# Matches a drive-letter user path or a Unix home path in a document.
# The pattern is built from fragments so this file itself contains no
# user-path literal for the privacy scan to trip on.
_USER_PATH = (
    r"(?i)[a-z]:[/\\]" "us" "ers" r"[/\\]"
    "|" "/" "ho" "me" r"/[a-z0-9_.-]+"
)


def compile_check(cxx, include_dirs, binary):
    command = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
               "-Wno-error=missing-field-initializers", "-pthread"]
    for include in include_dirs:
        command += ["-I", str(include)]
    command += [str(CPP), str(ROOT / "src" / "shader_compute_request.cpp"),
                "-o", str(binary)]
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

    if len(CASES) != 20 or len(set(CASES)) != 20:
        errors.append(f"expected 20 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("return max_entries_ && max_bytes_;",
                   "bytes_ > max_bytes_ - bytes",
                   "if (index_.count(request.key)) return;",
                   "++evicted_;",
                   "request.wave32 = compute_request_wave32(request.sa);",
                   "bytes_ -= size(*node);",
                   "requests_.pop_front();",
                   "bytes_ += bytes;",
                   "32u << 20", "4096"):
        if needle not in header:
            errors.append(f"src/frozen_compute_requests.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "frozen_compute_requests.h"', '"--case"',
                   "PASS: frozen_compute_requests: %d/%d cases passed",
                   "std::thread", "charged("):
        if needle not in cpp:
            errors.append(f"tests/frozen_compute_requests_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/frozen_compute_requests_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi"):
        if banned in cpp:
            errors.append(f"tests/frozen_compute_requests_check.cpp must stay portable, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(frozen_compute_requests_check",
                   "target_compile_features(frozen_compute_requests_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/frozen_compute_requests.h",
                   "frozen_compute_requests_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/frozen_compute_requests.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"frozen_compute_requests_{name}" not in fragment:
            errors.append(f"tests/cmake/frozen_compute_requests.cmake does not register test frozen_compute_requests_{name}")
    for target in ("frozen_compute_requests_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/frozen_compute_requests.cmake does not define executable {target}")
        if target != "frozen_compute_requests_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in frozen_compute_requests.h, expected exactly once")
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"frozen_compute_requests_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("FrozenComputeRequests", "enabled_defaults", "exact_byte_fit",
                   "byte_over_by_one_refused", "oversized_no_evict",
                   "fifo_entry_eviction", "byte_eviction_single",
                   "byte_eviction_multi", "duplicate_before_eviction_entries",
                   "duplicate_before_eviction_bytes",
                   "duplicate_after_take_reinsert", "caller_mutation_isolation",
                   "stats_accounting", "take_restores_headroom", "wave32_set",
                   "wave32_clear", "wave32_bit_variants", "wave32_short_sa",
                   "concurrency_distinct", "concurrency_same_key_put",
                   "concurrency_same_key_take",
                   "enabled_bytes_mut", "byte_guard_mut", "duplicate_mut",
                   "evicted_counter_mut", "wave32_assign_mut", "take_bytes_mut",
                   "ctest --preset dev --no-tests=error -R '^frozen_compute_requests'"):
        if needle not in doc:
            errors.append(f"docs/experiments/frozen-compute-requests.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/frozen-compute-requests.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/frozen_compute_requests_meta_check.py":
        errors.append("tests/checks/python-linux/frozen_compute_requests.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution with g++: the real test, then every mutant.
    # The temporary directory is removed in the finally block below.
    cxx = shutil.which("g++")
    if cxx is None:
        print("FAIL: g++ not found; cannot execute the frozen compute requests test on Linux", file=sys.stderr)
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="frozen_compute_requests_"))
    try:
        binary = tmp / "frozen_compute_requests_check"
        error = compile_check(cxx, [ROOT / "src"], binary)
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
            mut_dir = tmp / f"mut_{name}"
            mut_dir.mkdir(parents=True)
            (mut_dir / "frozen_compute_requests.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"frozen_compute_requests_{name}_mut"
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

    print(f"PASS: frozen compute requests: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed (g++)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
