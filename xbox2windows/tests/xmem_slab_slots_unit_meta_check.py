#!/usr/bin/env python3
"""Portable tests for x2w_xmem::SlabSlots (Refs #1149).

src/xmem_slab_slots.h books the 4096 slots of each slab (256 MiB
of 64 KiB pages) for the shared slabs behind the physical pages:
take_fresh() hands out never-used slots in order from the newest
slab and opens a new slab when the newest is full, unwind_fresh()
undoes the last take_fresh(), release() returns a slot to an
ordered set that lowest_free() / take_lowest_free() reuse lowest
first, and reclaim_empty_slabs() closes slabs whose slots are
all released, tombstoning non-trailing slabs and popping trailing
ones. It needs no device or graphics API: it is plain C++17, and
the check (tests/xmem_slab_slots_unit_check.cpp) includes only
that header. This no-arg check (Linux CI) audits the contract
and then executes it natively: it compiles and runs the real
C++ check (all 9 cases, each also run on its own) and compiles
and runs every CMake-anchored header mutation against its pinned
control case, expecting each mutant to fail loudly (killed). The
C++ and meta-check mutation sets are 1:1: every mutation listed
here is compiled against a real C++ copy, with no model-only
mutation. Temporary directories are removed in a finally block.

Compiler note: real compiles run whenever g++ is present (Linux);
on a host without g++ the check tries cl (MSVC) instead, and the
PASS line names the compiler that ran. If neither compiler is
present, the check fails and names both, rather than silently
skipping the native execution.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/xmem_slab_slots_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^xmem_slab_slots_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "xmem_slab_slots.h"
CPP = ROOT / "tests" / "xmem_slab_slots_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "xmem_slab_slots_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "xmem-slab-slots-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "xmem_slab_slots_unit.txt"

CASES = (
    "fresh_rollover",
    "make_false",
    "throw_discard",
    "unwind_fresh",
    "release_validation",
    "lowest_free",
    "reclaim_tombstone",
    "reclaim_trailing",
    "reclaim_free_entries",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in xmem_slab_slots.h, and the fragment must apply
# exactly this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("throw_discard",
     "discard(slab);",
     "(void)discard;",
     "throw_discard"),
    ("unwind_match",
     "slot.offset == (fresh_used_ - 1) * slot_bytes_",
     "slot.offset != (fresh_used_ - 1) * slot_bytes_",
     "unwind_fresh"),
    ("dup_release",
     "if (!free_.emplace(slab_index, offset).second) return false;",
     "free_.emplace(slab_index, offset);",
     "release_validation"),
    ("tombstone_index",
     "slabs_[i] = Handle{};",
     "(void)slabs_[i];",
     "reclaim_tombstone"),
    ("trailing_pop_reset",
     "fresh_used_ = slabs_.empty() ? 0 : slots_per_slab;",
     "fresh_used_ = 0;",
     "reclaim_trailing"),
    ("reclaim_free_erase",
     "while (it != free_.end() && it->first == i) it = free_.erase(it);",
     "(void)it;",
     "reclaim_free_entries"),
]

MUTANT_TARGETS = tuple(f"xmem_slab_slots_unit_{name}_mut" for name, *_ in MUTATIONS)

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

    if len(CASES) != 9 or len(set(CASES)) != 9:
        errors.append(f"expected 9 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("static constexpr std::uint64_t slots_per_slab = 4096;",
                   "std::uint64_t slab_bytes() const { return slots_per_slab * slot_bytes_; }",
                   "bool lowest_free(Slot& out) const",
                   "void take_lowest_free()",
                   "bool take_fresh(Make&& make, Discard&& discard, Slot& out)",
                   "void unwind_fresh(const Slot& slot)",
                   "bool release(std::size_t slab_index, std::uint64_t offset)",
                   "void reclaim_empty_slabs(Close&& close)",
                   "std::uint64_t slab_count() const { return open_slabs_; }",
                   "std::uint64_t slots_in_use() const { return total_used_; }",
                   "std::uint64_t slots_free() const { return slab_count() * slots_per_slab - slots_in_use(); }",
                   "discard(slab);",
                   "slot.offset == (fresh_used_ - 1) * slot_bytes_",
                   "if (!free_.emplace(slab_index, offset).second) return false;",
                   "slabs_[i] = Handle{};",
                   "fresh_used_ = slabs_.empty() ? 0 : slots_per_slab;",
                   "while (it != free_.end() && it->first == i) it = free_.erase(it);"):
        if needle not in header:
            errors.append(f"src/xmem_slab_slots.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "xmem_slab_slots.h"', '"--case"',
                   "PASS: xmem_slab_slots_unit: %d/%d cases passed",
                   "take_fresh", "unwind_fresh", "lowest_free", "take_lowest_free",
                   "release", "reclaim_empty_slabs", "slab_bytes", "slots_free",
                   "ThrowHandle", "throw_on_copy", "runtime_error",
                   "fresh_rollover", "make_false", "throw_discard",
                   "release_validation", "reclaim_tombstone",
                   "reclaim_trailing", "reclaim_free_entries"):
        if needle not in cpp:
            errors.append(f"tests/xmem_slab_slots_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/xmem_slab_slots_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "CreateDevice", "psapi", "__int128",
                   "unistd.h", "pthread.h"):
        if banned in cpp:
            errors.append(f"tests/xmem_slab_slots_unit_check.cpp must stay portable, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(xmem_slab_slots_unit_check",
                   "target_compile_features(xmem_slab_slots_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/xmem_slab_slots.h",
                   "xmem_slab_slots_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/xmem_slab_slots_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"xmem_slab_slots_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/xmem_slab_slots_unit.cmake does not register test xmem_slab_slots_unit_{name}")
    for target in ("xmem_slab_slots_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/xmem_slab_slots_unit.cmake does not define executable {target}")
        if target != "xmem_slab_slots_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "xmem_slab_slots.h" not in fragment:
            errors.append("mutant header copies must live under xmem_slab_slots.h")
        if f"xmem_slab_slots_unit_{name}/xmem_slab_slots.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in xmem_slab_slots.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"xmem_slab_slots_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("fresh_rollover", "make_false", "throw_discard",
                   "unwind_fresh", "release_validation", "lowest_free",
                   "reclaim_tombstone", "reclaim_trailing",
                   "reclaim_free_entries",
                   "throw_discard_mut", "unwind_match_mut", "dup_release_mut",
                   "tombstone_index_mut", "trailing_pop_reset_mut",
                   "reclaim_free_erase_mut",
                   "ctest --preset dev --no-tests=error -R '^xmem_slab_slots_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/xmem-slab-slots-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/xmem-slab-slots-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/xmem_slab_slots_unit_meta_check.py":
        errors.append("tests/checks/python-linux/xmem_slab_slots_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution: the real test, then every mutant. The compiler
    # is g++ when present, cl otherwise; neither means no native run.
    cxx, kind = find_compiler()
    if cxx is None:
        print("FAIL: no C++ compiler found (neither g++ nor cl); "
              "cannot execute the xmem slab slots unit test", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="xmem_slab_slots_unit_"))
    try:
        binary = tmp / f"xmem_slab_slots_unit_check{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "9/9 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"xmem_slab_slots_unit_{name}"
            mut_dir.mkdir(parents=True)
            (mut_dir / "xmem_slab_slots.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"xmem_slab_slots_unit_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [mut_dir, ROOT / "src"],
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

    print(f"PASS: xmem_slab_slots_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
