#!/usr/bin/env python3
"""Device-free tests for x2w_local::resident_read_write (Refs #1149).

src/startup_stubs/resident_pages.h is untested directly in tests/ and needs
Win32 (windows.h, psapi.h), so no Linux host can compile it. This no-arg
check (Linux CI) audits the contract instead: the C++ check
(tests/startup_resident_pages_check.cpp), the CMake fragment that registers
it and its five mutation controls (tests/cmake/startup_resident_pages.cmake),
the note (docs/experiments/startup-resident-pages.md), and the Linux list
entry. It then runs a mutation audit on a Python transliteration of
resident_read_write: every case must match its expectation under the correct
model, and each of the 5 targeted mutations must be killed by its designated
WILL_FAIL control case.

Two Windows behaviours the controls relied on turned out to be wrong, and
the Windows run settled them: `QueryWorkingSetEx` page-aligns the queried
address internally instead of failing for an unaligned address, and both an
untouched committed page and a `PAGE_READWRITE | PAGE_GUARD` page are
reported `Valid=0, Bad=0, Win32Protection=0x0`. The
`(protect & 0xFF) != PAGE_READWRITE` arm therefore already refuses both,
so dropping the `PAGE_GUARD` check or the `!page_info.Valid` check alone
still returns `false` on Windows. Those two controls are replaced by `exec_rw_mut`
(dropping the `PAGE_EXECUTE_READWRITE` arm, caught by `valid_exec_rw`)
and `step_mut` (stepping `0x2000` instead of `0x1000`, caught by
`mixed_boundary_refused`); `guard_refused` and `untouched_refused` stay
as functional tests.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/startup_resident_pages_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution awaits Windows verification:

ctest --preset dev --no-tests=error -R '^startup_resident_pages' -V
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "resident_pages.h"
CPP = ROOT / "tests" / "startup_resident_pages_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "startup_resident_pages.cmake"
DOC = ROOT / "docs" / "experiments" / "startup-resident-pages.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "startup_resident_pages.txt"

RW, EXEC_RW, RO, NOACCESS, GUARD = 0x04, 0x40, 0x02, 0x01, 0x100
BASE = 0x10000000
PAGE = 0x1000

# name: (pages, start, end, expected). pages maps a page base to
# (protection, valid-in-working-set); a missing page is uncommitted.
CASES = {
    "valid_rw": ({BASE: (RW, True), BASE + PAGE: (RW, True)}, BASE, BASE + 2 * PAGE, True),
    "valid_exec_rw": ({BASE: (EXEC_RW, True), BASE + PAGE: (EXEC_RW, True)}, BASE, BASE + 2 * PAGE, True),
    "unaligned_span": ({BASE: (RW, True), BASE + PAGE: (RW, True)}, BASE + 0xFFE, BASE + PAGE + 4, True),
    "unaligned_span_first_corrupt": ({BASE: (RO, True), BASE + PAGE: (RW, True)}, BASE + 0xFFE, BASE + PAGE + 4, False),
    "unaligned_span_second_corrupt": ({BASE: (RW, True), BASE + PAGE: (RO, True)}, BASE + 0xFFE, BASE + PAGE + 4, False),
    "large_valid": ({BASE + i * PAGE: (RW, True) for i in range(520)}, BASE, BASE + 520 * PAGE, True),
    "large_last_corrupt": ({BASE + i * PAGE: ((RO if i == 519 else RW), True) for i in range(520)}, BASE, BASE + 520 * PAGE, False),
    "reserve_refused": ({BASE: (0, False), BASE + PAGE: (0, False)}, BASE, BASE + 2 * PAGE, False),
    "untouched_refused": ({BASE: (RW, False), BASE + PAGE: (RW, False)}, BASE, BASE + 2 * PAGE, False),
    "readonly_refused": ({BASE: (RO, True), BASE + PAGE: (RO, True)}, BASE, BASE + 2 * PAGE, False),
    "noaccess_refused": ({BASE: (NOACCESS, True), BASE + PAGE: (NOACCESS, True)}, BASE, BASE + 2 * PAGE, False),
    "guard_refused": ({BASE: (RW | GUARD, True)}, BASE, BASE + PAGE, False),
    "mixed_boundary_refused": ({BASE: (RW, True), BASE + PAGE: (RO, True)}, BASE, BASE + 2 * PAGE, False),
    "empty_range": ({BASE: (RW, True)}, BASE + 0x800, BASE + 0x800, True),
    "inverted_range": ({BASE: (RW, True), BASE + PAGE: (RW, True)}, BASE + PAGE, BASE, True),
}

# name: (header anchor, replacement, control case, model flags to drop).
# Each anchor must occur exactly once in resident_pages.h, and the fragment
# must apply exactly this replacement; the model flags mirror the edit.
MUTATIONS = [
    ("exec_rw", " && (protect & 0xFF) != PAGE_EXECUTE_READWRITE", "",
     "valid_exec_rw", {"exec_rw": False}),
    ("step", "page += 0x1000", "page += 0x2000",
     "mixed_boundary_refused", {"step": False}),
    ("readonly", "(protect & 0xFF) != PAGE_READWRITE",
     "(protect & 0xFF) != PAGE_READWRITE && (protect & 0xFF) != PAGE_READONLY",
     "readonly_refused", {"readonly": False}),
    ("batch", "while (page < end) {", "if (page < end) {", "large_last_corrupt", {"batch": False}),
    ("align", "start & ~std::uintptr_t{0xFFF}", "start", "unaligned_span_second_corrupt", {"align": False}),
]

MUTANT_TARGETS = (
    "startup_resident_pages_exec_rw_mut",
    "startup_resident_pages_step_mut",
    "startup_resident_pages_readonly_mut",
    "startup_resident_pages_batch_mut",
    "startup_resident_pages_align_mut",
)


def model(pages, start, end, *, guard=True, valid=True, readonly=True, batch=True, align=True,
          exec_rw=True, step=True):
    """Transliteration of resident_read_write over a page map.

    QueryWorkingSetEx page-aligns a queried address internally (Windows 11
    probing; see the module docstring), so an unaligned query reads the
    containing page instead of failing. The guard and valid checks stay in
    the model because the header still has them, even though no mutant
    targets them: on Windows both are subsumed by the protection check
    whenever QueryWorkingSetEx reports Valid=0 with Win32Protection 0x0.
    """
    page = (start & ~0xFFF) if align else start
    batches = 0
    while page < end:
        if not batch and batches >= 1:
            break  # single-batch mutant: later pages are never looked at.
        batch_pages = []
        count = 0
        while count < 512 and page < end:
            batch_pages.append(page)
            page += PAGE if step else 2 * PAGE
            count += 1
        batches += 1
        for queried in batch_pages:
            queried &= ~0xFFF  # QueryWorkingSetEx page-aligns internally.
            protect, is_valid = pages.get(queried, (0, False))
            if valid and not is_valid:
                return False
            if guard and protect & GUARD:
                return False
            low = protect & 0xFF
            if low != RW and (not exec_rw or low != EXEC_RW) and (readonly or low != RO):
                return False
    return True


def fail(message):
    print(f"FAIL: {message}", file=sys.stderr)
    return 1


def main():
    errors = []
    header = HEADER.read_text(encoding="utf-8")
    cpp = CPP.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    # The header keeps the contract the C++ check relies on.
    for needle in ("pages[512]", "start & ~std::uintptr_t{0xFFF}", "count < 512",
                   "!page_info.Valid", "page_info.Bad", "(protect & PAGE_GUARD)",
                   "PAGE_READWRITE", "PAGE_EXECUTE_READWRITE", "QueryWorkingSetEx",
                   "page += 0x1000"):
        if needle not in header:
            errors.append(f"resident_pages.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays device-free.
    for needle in ('#include "startup_stubs/resident_pages.h"', '"--case"', "VirtualAlloc",
                   "VirtualProtect", "VirtualFree", "MEM_RESERVE", "PAGE_EXECUTE_READWRITE",
                   "PAGE_READONLY", "PAGE_NOACCESS", "PAGE_GUARD", "520", "0xFFE",
                   'FAIL: %s: resident_read_write'):
        if needle not in cpp:
            errors.append(f"tests/startup_resident_pages_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/startup_resident_pages_check.cpp does not dispatch case {name!r}")
    for banned in ("d3d12", "ID3D12", "D3D12", "dxc", "CreateDevice"):
        if banned in cpp:
            errors.append(f"tests/startup_resident_pages_check.cpp must stay device-free, found {banned!r}")

    # The fragment registers the binary, every case, and all five controls.
    for needle in ("add_executable(startup_resident_pages_check",
                   "target_link_libraries(startup_resident_pages_check PRIVATE psapi)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/resident_pages.h",
                   "startup_resident_pages_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/startup_resident_pages.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"startup_resident_pages_{name}" not in fragment:
            errors.append(f"tests/cmake/startup_resident_pages.cmake does not register test startup_resident_pages_{name}")
    for target in ("startup_resident_pages_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/startup_resident_pages.cmake does not define executable {target}")
        if target != "startup_resident_pages_check" and f"BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control, _flags in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in resident_pages.h, expected exactly once")
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"startup_resident_pages_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in fragment:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("resident_read_write", "520", "512", "guard_refused", "untouched_refused",
                   "readonly_refused", "large_last_corrupt", "unaligned_span",
                   "valid_exec_rw", "mixed_boundary_refused", "unaligned_span_second_corrupt",
                   "Win32Protection", "exec_rw_mut", "step_mut",
                   "ctest --preset dev --no-tests=error -R '^startup_resident_pages'"):
        if needle not in doc:
            errors.append(f"docs/experiments/startup-resident-pages.md is missing {needle!r}")
    if re.search(r"[A-Za-z]:\\Users\\|/home/[a-z0-9_-]+", doc):
        errors.append("docs/experiments/startup-resident-pages.md must have zero personal paths")

    if LIST.read_text(encoding="utf-8").strip() != "tests/startup_resident_pages_meta_check.py":
        errors.append("tests/checks/python-linux/startup_resident_pages.txt must list exactly this check")

    # Model: every case matches its expectation under the correct function.
    for name, (pages, start, end, expected) in CASES.items():
        if model(pages, start, end) != expected:
            errors.append(f"model: case {name} returned {not expected}, expected {expected}")

    # Mutation audit: each mutant must flip exactly its control case.
    killed = 0
    for name, _anchor, _replacement, control, flags in MUTATIONS:
        pages, start, end, expected = CASES[control]
        if model(pages, start, end, **flags) == expected:
            errors.append(f"mutation {name} survived: control case {control} still returns {expected}")
        else:
            killed += 1

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: startup resident pages: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
