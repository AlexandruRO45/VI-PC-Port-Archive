#!/usr/bin/env python3
"""D3D12 + xmem lease tests for x2w_startup::XMemSectionBuffer (Refs #1149).

src/startup_stubs/xmem_section_buffer.h is untested directly in tests/ and
needs Windows (D3D12, the xmem.dll lease exports), so no Linux host can
compile or run it. This no-arg check (Linux CI) audits the contract
instead: the C++ check (tests/startup_xmem_section_buffer_check.cpp), the
CMake fragment that registers it and its five mutation controls
(tests/cmake/startup_xmem_section_buffer.cmake), the note
(docs/experiments/startup-xmem-section-buffer.md), and the Linux list
entry. It then runs a mutation audit on a Python transliteration of
XMemSectionBuffer::open() plus its destructor: every case must match its
expectation under the correct model, and each of the 5 targeted header
mutations must be killed by its designated WILL_FAIL control case.

Two cases pin their clause alone, so the matching mutant is killable at
all. refuse_accept is the only case where open() fails after the lease
is pinned, so it kills both the accept mutant (open succeeds) and the
destructor mutant (the lease stays pinned after the instance is
destroyed, so the post-destruction match still succeeds). The bytes
mutant stores a zero length, which the shim refuses in matches(), so
only the valid single-page open fails. A merely unaligned start is
valid: both valid cases use a non-zero first_byte (0xf000 / 0xf800)
inside the first mapped page; the unmapped-tail refusal is a range
whose tail crosses into an unmapped page, not an unaligned start.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/startup_xmem_section_buffer_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution awaits Windows verification:

ctest --preset dev --no-tests=error -R '^startup_xmem_section_buffer' -V
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "xmem_section_buffer.h"
CPP = ROOT / "tests" / "startup_xmem_section_buffer_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "startup_xmem_section_buffer.cmake"
DOC = ROOT / "docs" / "experiments" / "startup-xmem-section-buffer.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "startup_xmem_section_buffer.txt"

PAGE = 65536
MIRROR = 0x1000000000
CPU = 0x2000000000
DUMMY = 0x10000
UINT64_MAX = 0xFFFFFFFFFFFFFFFF

# name: (device, address, bytes, version, dll_loaded, accept, unmaps,
# already_open, expected open, expected leaked-after-destructor).
# device None is a null device; leaked is True when a pinned lease is
# still live after the instance is destroyed.
CASES = {
    "refuse_missing_dll": (True, DUMMY, 4096, 1, False, True, False, False, False, False),
    "refuse_null_device": (None, MIRROR + 0xF000, 4096, 1, True, True, False, False, False, False),
    "refuse_zero_address": (True, 0, 4096, 1, True, True, False, False, False, False),
    "refuse_zero_size": (True, MIRROR + 0xF000, 0, 1, True, True, False, False, False, False),
    "refuse_overflow": (True, UINT64_MAX - 100, 4096, 1, True, True, False, False, False, False),
    "refuse_bad_version": (True, MIRROR + 0xF000, 4096, 0xFFFFFFFF, True, True, False, False, False, False),
    "refuse_cpu_address": (True, CPU + 0xF000, 4096, 1, True, True, False, False, False, False),
    "refuse_unmapped_tail": (True, MIRROR + 2 * PAGE - 16, 32, 1, True, True, False, False, False, False),
    "refuse_accept": (True, MIRROR + 0xF000, 4096, 1, True, False, False, False, False, False),
    "refuse_stale_match": (True, MIRROR + 0xF800, 4096, 1, True, True, True, False, False, False),
    "refuse_reopen": (True, MIRROR + 0xF000, 4096, 1, True, True, False, True, False, False),
    "valid_single_page": (True, MIRROR + 0xF000, 4096, 1, True, True, False, False, True, False),
    "valid_multi_page": (True, MIRROR + 0xF800, 4096, 1, True, True, False, False, True, False),
}

# name: (header anchor, replacement, control case, model flags to drop).
# Each anchor must occur exactly once in xmem_section_buffer.h, and the
# fragment must apply exactly this replacement; the model flags mirror it.
MUTATIONS = [
    ("accept", " || !accept(lease)", "",
     "refuse_accept", {"accept_guard": False}),
    ("matches", " && matches(address)", "",
     "refuse_stale_match", {"matches_guard": False}),
    ("reopen", "if (lease.id || !device", "if (!device",
     "refuse_reopen", {"reopen_guard": False}),
    ("destructor", "release_(version_, lease.id)", "false",
     "refuse_accept", {"destructor_release": False}),
    ("bytes", "bytes_ = bytes", "bytes_ = 0",
     "valid_single_page", {"bytes_stored": False}),
]

MUTANT_TARGETS = (
    "startup_xmem_section_buffer_accept_mut",
    "startup_xmem_section_buffer_matches_mut",
    "startup_xmem_section_buffer_reopen_mut",
    "startup_xmem_section_buffer_destructor_mut",
    "startup_xmem_section_buffer_bytes_mut",
)

# Built from fragments so no drive-letter or Unix home path literal appears
# in this file.
_USER_PATH = re.compile("".join(
    (r"[A-Za-z]:", r"[/\\]", "Us", "ers", r"[/\\]", "|", "/", "ho", "me", r"/")))

# Forbidden Python constructs, also built from fragments so the literals
# never appear in this file. The C++ check, the fragment and the note must
# not use them either.
_FORBIDDEN = ("".join(("assert", "Raises")),
              "".join(("except ", "Exception")),
              "".join(("except", ":")),
              "".join(("is_", "symlink")))


def shim_pin(address, length, version):
    """Transliteration of x2w_xmem_lease_section for the two mapped pages."""
    if version != 1 or length == 0 or length > 64 * PAGE:
        return None
    if address < MIRROR or address + length > MIRROR + 2 * PAGE:
        return None
    return {"address": address, "length": length,
            "first_byte": address - (address // PAGE) * PAGE}


def shim_match(lease, address, length, mapped):
    """Transliteration of x2w_xmem_match_section for one live lease."""
    if lease is None or not mapped or length == 0:
        return False
    return address == lease["address"] and length == lease["length"]


def open_model(case, *, accept_guard=True, matches_guard=True,
               reopen_guard=True, destructor_release=True, bytes_stored=True):
    """Transliteration of XMemSectionBuffer::open() plus its destructor.

    Returns (opened, leaked): opened is the open() result, leaked is True
    when a lease pinned during the call is still live after the instance
    is destroyed. The view, heap and placed-resource steps succeed
    whenever the pin succeeds; only the guards and the final match can
    refuse after that point.
    """
    (device, address, nbytes, version, dll_loaded, accept, unmaps,
     already_open, _expected_open, _expected_leaked) = CASES[case]
    if ((reopen_guard and already_open) or device is None or address == 0
            or nbytes == 0 or nbytes > UINT64_MAX - address):
        return False, False
    if not dll_loaded:
        return False, False
    lease = shim_pin(address, nbytes, version)
    if lease is None:
        return False, False
    if accept_guard and not accept:
        return False, not destructor_release
    mapped = not unmaps
    stored = nbytes if bytes_stored else 0
    if matches_guard:
        opened = shim_match(lease, address, stored, mapped)
    else:
        opened = True
    return opened, not destructor_release


def main():
    errors = []
    header = HEADER.read_text(encoding="utf-8")
    cpp = CPP.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    # The header keeps the contract the C++ check relies on.
    for needle in ("class XMemSectionBuffer", "GetModuleHandleExW",
                   "x2w_xmem_lease_section", "x2w_xmem_release_section",
                   "x2w_xmem_match_section", "OpenExistingHeapFromAddress",
                   "CreatePlacedResource", "D3D12_FEATURE_EXISTING_HEAPS",
                   "!feature.Supported", "gpu_address() && matches(address)",
                   "release_(version_, lease.id)", "UnmapViewOfFile(view_)",
                   "lease.id || !device || !address || !bytes",
                   "bytes_ = bytes", "!accept(lease)", "lease.window_bytes",
                   "first_byte"):
        if needle not in header:
            errors.append(f"xmem_section_buffer.h lost contract line {needle!r}")

    # The C++ check loads the shim, sets up mirrored pages, runs every
    # case, and fails loudly with exact messages and return codes.
    for needle in ('#include "startup_stubs/xmem_section_buffer.h"',
                   '#include "xmem_test_device.h"', '#include "desktop_gpu.h"',
                   "wmain", "create_device(warp, unmatched)", "return 77",
                   "return 2", "return 1",
                   "WARP device unavailable", "No physical D3D12 adapter available",
                   "existing heaps unsupported, skipping", "LoadLibraryW",
                   "XMemVirtualAlloc", "XMemAllocatePhysicalPages",
                   "XMemFreePhysicalPages", "XMemMapPhysicalPagesScatter",
                   "x2w_xmem_lease_section", "x2w_xmem_release_section",
                   "x2w_xmem_match_section", "0xf000", "0xf800", "0x5A",
                   "0xA5", "0xC3", "0x96", "i ^ 0x3C", "gpu_fill_readback",
                   "FAIL: %ls:", "FAIL: usage: startup_xmem_section_buffer_check",
                   "re-acquire after release must succeed",
                   "destructor must release", "0x10000",
                   "PASS: startup_xmem_section_buffer: %d/%d cases passed"):
        if needle not in cpp:
            errors.append(f"tests/startup_xmem_section_buffer_check.cpp is missing {needle!r}")
    for name in CASES:
        if name == "refuse_missing_dll":
            # Dispatched by the early pre-LoadLibraryW phase, not by kCases.
            if "run_refuse_missing_dll(device.Get())" not in cpp:
                errors.append("tests/startup_xmem_section_buffer_check.cpp does not dispatch case "
                              "'refuse_missing_dll' before LoadLibraryW")
            continue
        if f'{{L"{name}",' not in cpp:
            errors.append(f"tests/startup_xmem_section_buffer_check.cpp does not dispatch case {name!r}")
    if cpp.count("return 77") != 2:
        errors.append(f"expected exactly 2 return-77 paths (no adapter, no existing heaps), "
                      f"found {cpp.count('return 77')}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if _USER_PATH.search(text):
            errors.append(f"{label} must have zero personal paths")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note")):
        for pattern in _FORBIDDEN:
            if pattern in text:
                errors.append(f"{label} must not contain {pattern!r}")

    # The fragment registers the binary, both adapters, the shim DLL path,
    # and all five controls.
    for needle in ("add_executable(startup_xmem_section_buffer_check",
                   "tests/desktop_gpu.cpp",
                   "target_link_libraries(startup_xmem_section_buffer_check PRIVATE d3d12 dxgi)",
                   "add_dependencies(startup_xmem_section_buffer_check xmem_shim)",
                   '"$<TARGET_FILE:xmem_shim>"',
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/xmem_section_buffer.h",
                   "startup_xmem_section_buffer_warp",
                   "startup_xmem_section_buffer_hardware",
                   "TIMEOUT 60", "SKIP_RETURN_CODE 77"):
        if needle not in fragment:
            errors.append(f"tests/cmake/startup_xmem_section_buffer.cmake is missing {needle!r}")
    for target in ("startup_xmem_section_buffer_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/startup_xmem_section_buffer.cmake does not define executable {target}")
        if target != "startup_xmem_section_buffer_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
        if target != "startup_xmem_section_buffer_check" and \
                f"add_dependencies({target} xmem_shim)" not in fragment:
            errors.append(f"mutant {target} must depend on xmem_shim for its DLL path")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control, _flags in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times "
                          f"in xmem_section_buffer.h, expected exactly once")
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"startup_xmem_section_buffer_{name}_mut"
        # The fragment wraps long add_test lines; collapse whitespace first.
        flat = re.sub(r"\s+", " ", fragment)
        if f'add_test(NAME {target} COMMAND {target} warp "$<TARGET_FILE:xmem_shim>" {control})' not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("XMemSectionBuffer", "OpenExistingHeapFromAddress",
                   "refuse_missing_dll", "refuse_null_device", "refuse_zero_address",
                   "refuse_zero_size", "refuse_overflow", "refuse_bad_version",
                   "refuse_cpu_address", "refuse_unmapped_tail", "refuse_accept",
                   "refuse_stale_match", "refuse_reopen", "valid_single_page",
                   "valid_multi_page", "0xf000", "0xf800", "0x5A", "0xA5",
                   "accept_mut", "matches_mut", "reopen_mut", "destructor_mut",
                   "bytes_mut", "re-acquire",
                   "ctest --preset dev --no-tests=error -R '^startup_xmem_section_buffer'"):
        if needle not in doc:
            errors.append(f"docs/experiments/startup-xmem-section-buffer.md is missing {needle!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/startup_xmem_section_buffer_meta_check.py":
        errors.append("tests/checks/python-linux/startup_xmem_section_buffer.txt must list exactly this check")

    # Model: every case matches its expectation under the correct function.
    for name, (_device, _addr, _bytes, _ver, _dll, _acc, _unm, _open, expected_open, expected_leaked) in CASES.items():
        opened, leaked = open_model(name)
        if opened != expected_open or leaked != expected_leaked:
            errors.append(f"model: case {name} returned opened={opened} leaked={leaked}, "
                          f"expected opened={expected_open} leaked={expected_leaked}")

    # Mutation audit: each mutant must flip exactly its control case.
    killed = 0
    for name, _anchor, _replacement, control, flags in MUTATIONS:
        _device, _addr, _bytes, _ver, _dll, _acc, _unm, _open, expected_open, expected_leaked = CASES[control]
        opened, leaked = open_model(control, **flags)
        if opened != expected_open or leaked != expected_leaked:
            killed += 1
        else:
            errors.append(f"mutation {name} survived: control case {control} still returns "
                          f"opened={expected_open} leaked={expected_leaked}")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: startup xmem section buffer: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
