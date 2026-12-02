#!/usr/bin/env python3
"""Mutation tests for the command list slot names fixture (Refs #1149).

src/startup_stubs/command_list_slot_names.h names the slots of
the desktop graphics command list for the `x2w-noop` log: the
0 to 61, 139 and 148 rows were checked against the GXDK 261000
desktop command-list table through a local oracle outside the
repository. The console table shifts the desktop order: slots
28 to 31 are the query methods, slots 32 to 55 are the desktop
slots 28 to 51 plus four, slots 56 to 58 are the unshifted
desktop markers, 61 is ExecuteIndirect (desktop 59, plus two),
139 is the console reset path, and 59, 60, 62 to 138 and 140
and above stay unnamed. It needs no device or loader: it is
plain C++17, and the fixture
(tests/startup_command_list_slot_names.cpp) includes only that
header, through the `src` include directory, so a mutated copy
placed earlier on the include path replaces it. This no-arg
check (Linux CI) audits the contract and then executes the
fixture natively with g++ -std=c++17 -Wall -Wextra -Wpedantic
-Werror (on a host without g++ the check tries cl (MSVC)
instead): it compiles and runs the real C++ fixture and
compiles and runs every CMake-anchored header mutation against
the whole fixture, expecting each mutant to fail loudly
(killed). The C++ and meta-check mutation sets are 1:1: every
mutation listed here is compiled against a real C++ copy, with
no model-only mutation. Temporary directories are removed in a
finally block.

The duplicate command_list_slot_names_unit suite this change
replaces (PR #3870 review) stays removed: the fixture above is
the single expected mapping, so the five duplicate files must
not come back.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/startup_command_list_slot_names_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^startup_command_list_slot_names' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "command_list_slot_names.h"
CPP = ROOT / "tests" / "startup_command_list_slot_names.cpp"
CMAKE = ROOT / "tests" / "cmake" / "startup_command_list_slot_names.cmake"
DOC = ROOT / "docs" / "experiments" / "startup-command-list-slot-names.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "startup_command_list_slot_names.txt"

# The five duplicate command_list_slot_names_unit files removed
# by the PR #3870 review fix; the fixture above is the single
# expected mapping and they must not come back.
REMOVED_DUPLICATES = (
    ROOT / "docs" / "experiments" / "command-list-slot-names-unit.md",
    ROOT / "tests" / "checks" / "python-linux" / "command_list_slot_names_unit.txt",
    ROOT / "tests" / "cmake" / "command_list_slot_names_unit.cmake",
    ROOT / "tests" / "command_list_slot_names_unit_check.cpp",
    ROOT / "tests" / "command_list_slot_names_unit_meta_check.py",
)

# name: (header anchor, replacement). Each anchor must occur
# exactly once in command_list_slot_names.h, and the fragment
# must apply exactly this replacement; the meta check then kills
# each mutant natively by running the whole fixture against it.
MUTATIONS = [
    ("iunknown_lower",
     "if (slot >= 0 && slot < first_desktop_method) return iunknown[slot];",
     "if (slot > 0 && slot < first_desktop_method) return iunknown[slot];"),
    ("query_upper",
     "if (slot >= 28 && slot <= 31) return query[slot - 28];",
     "if (slot >= 28 && slot <= 30) return query[slot - 28];"),
    ("shift_amount",
     "if (slot >= first_shifted_slot && slot <= last_shifted_slot) return desktop(slot - console_shift);",
     "if (slot >= first_shifted_slot && slot <= last_shifted_slot) return desktop(slot - console_shift + 1);"),
    ("marker_upper",
     "if (slot >= first_desktop_marker_slot && slot <= last_desktop_marker_slot) return desktop(slot);",
     "if (slot >= first_desktop_marker_slot && slot <= first_desktop_marker_slot) return desktop(slot);"),
    ("execute_indirect_name",
     'if (slot == execute_indirect_slot) return "ExecuteIndirect";',
     'if (slot == execute_indirect_slot) return "ExecuteBundle";'),
    ("reset_console_name",
     'if (slot == reset_slot) return "Reset (console)";',
     'if (slot == reset_slot) return "Reset";'),
]

MUTANT_TARGETS = tuple(f"startup_command_list_slot_names_{name}_mut" for name, *_ in MUTATIONS)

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

    for duplicate in REMOVED_DUPLICATES:
        if duplicate.exists():
            errors.append(f"duplicate {duplicate.relative_to(ROOT)} must stay removed; "
                          "tests/startup_command_list_slot_names.cpp is the single expected mapping")

    # The header keeps the contract the fixture relies on.
    for needle in ('"Close", "Reset", "ClearState", "DrawInstanced", "DrawIndexedInstanced", "Dispatch", "CopyBufferRegion",',
                   '"ResourceBarrier", "ExecuteBundle", "SetDescriptorHeaps", "SetComputeRootSignature",',
                   '"DiscardResource", "BeginQuery", "EndQuery", "ResolveQueryData",',
                   '"SetMarker", "BeginEvent", "EndEvent", "ExecuteIndirect"};',
                   'static_assert(desktop_method_count == 51, "ID3D12GraphicsCommandList has 51 methods of its own");',
                   "inline constexpr int console_shift = 4;",
                   "inline constexpr int resource_barrier_slot = 26;",
                   "inline constexpr int first_shifted_slot = 32;",
                   "inline constexpr int last_shifted_slot = 55;",
                   "inline constexpr int first_desktop_marker_slot = 56;",
                   "inline constexpr int last_desktop_marker_slot = 58;",
                   "inline constexpr int execute_indirect_slot = 61;",
                   "inline constexpr int reset_slot = 139;",
                   'static constexpr const char* iunknown[] = {"QueryInterface", "AddRef", "Release", "GetPrivateData", "SetPrivateData",',
                   'static constexpr const char* query[] = {"BeginQuery", "EndQuery", "ResolveQueryData", "SetPredication"};',
                   "if (slot >= 0 && slot < first_desktop_method) return iunknown[slot];",
                   "if (slot >= first_desktop_method && slot <= 27) return desktop(slot);",
                   "if (slot >= 28 && slot <= 31) return query[slot - 28];",
                   "if (slot >= first_shifted_slot && slot <= last_shifted_slot) return desktop(slot - console_shift);",
                   "if (slot >= first_desktop_marker_slot && slot <= last_desktop_marker_slot) return desktop(slot);",
                   'if (slot == execute_indirect_slot) return "ExecuteIndirect";',
                   'if (slot == reset_slot) return "Reset (console)";'):
        if needle not in header:
            errors.append(f"src/startup_stubs/command_list_slot_names.h lost contract line {needle!r}")

    # The fixture includes the header through the src include
    # directory (never a relative ../src/ path, so a mutated copy
    # placed earlier on the include path replaces it), pins every
    # constant and the desktop table entries the shifted and
    # marker ranges index into, covers the integer limits and the
    # whole unnamed 62 to 138 range explicitly, and fails loudly.
    for needle in ('#include "startup_stubs/command_list_slot_names.h"', "#include <limits>",
                   "desktop_method_count == 51", "first_desktop_method == 9",
                   "console_shift == 4", "resource_barrier_slot == 26",
                   "first_shifted_slot == 32", "last_shifted_slot == 55",
                   "first_desktop_marker_slot == 56", "last_desktop_marker_slot == 58",
                   "execute_indirect_slot == 61", "reset_slot == 139",
                   'desktop_names[0], "Close"', 'desktop_names[17], "ResourceBarrier"',
                   'desktop_names[19], "SetDescriptorHeaps"', 'desktop_names[42], "DiscardResource"',
                   'desktop_names[43], "BeginQuery"', 'desktop_names[47], "SetMarker"',
                   'desktop_names[50], "ExecuteIndirect"',
                   "(std::numeric_limits<int>::min)()", "(std::numeric_limits<int>::max)()",
                   "for (int slot = 62; slot <= 138; ++slot)",
                   '"QueryInterface"', '"ResourceBarrier"', '"SetDescriptorHeaps"',
                   '"DiscardResource"', '"SetMarker"', '"ExecuteIndirect"', '"Reset (console)"',
                   "command list slot name checks passed"):
        if needle not in cpp:
            errors.append(f"tests/startup_command_list_slot_names.cpp is missing {needle!r}")
    if '"../src/startup_stubs/command_list_slot_names.h"' in cpp:
        errors.append("tests/startup_command_list_slot_names.cpp must include the header through the src include directory, not ../src/")
    for banned in ("windows.h", "D3D12", "CreateDevice", "psapi",
                   "std::filesystem", "tmpfile", "fopen"):
        if banned in cpp:
            errors.append(f"tests/startup_command_list_slot_names.cpp must stay portable and in-memory, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ fixture"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment adds the src include directory to the existing
    # target (defined in CMakeLists.txt, untouched) and registers
    # all six controls against the reused fixture.
    for needle in ("target_include_directories(startup_command_list_slot_names PRIVATE src)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/command_list_slot_names.h",
                   "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/startup_command_list_slot_names.cmake is missing {needle!r}")
    if "add_executable(startup_command_list_slot_names " in fragment:
        errors.append("tests/cmake/startup_command_list_slot_names.cmake must not redefine the existing startup_command_list_slot_names target")
    for target in MUTANT_TARGETS:
        if f"add_executable({target} tests/startup_command_list_slot_names.cpp)" not in fragment:
            errors.append(f"tests/cmake/startup_command_list_slot_names.cmake does not define executable {target} from the fixture")
        if f"add_test(NAME {target} COMMAND {target})" not in re.sub(r"\s+", " ", fragment):
            errors.append(f"tests/cmake/startup_command_list_slot_names.cmake does not register test {target}")
        if "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
        if f"startup_command_list_slot_names_{target[len('startup_command_list_slot_names_'):-len('_mut')]}/startup_stubs/command_list_slot_names.h" not in fragment:
            errors.append(f"fragment does not write the mutant header copy for {target}")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    if fragment.count('target_compile_features(') != 6:
        errors.append(f"expected 6 cxx_std_17 mutant targets, found {fragment.count('target_compile_features(')}")

    # Each mutation is a single anchored edit, wired to its control.
    # CMake escapes the quotes inside an anchor, so unescape them
    # before comparing with the plain header text.
    flat = re.sub(r"\s+", " ", fragment).replace('\\"', '"')
    for name, anchor, replacement in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in command_list_slot_names.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")

    # The note documents the reuse, the added assertions, the
    # controls, and the Windows run.
    for needle in ("startup_command_list_slot_names", "command_list_slot_names_unit",
                   "desktop_method_count", "INT_MIN", "INT_MAX", "62 to 138",
                   "startup_command_list_slot_names_iunknown_lower_mut",
                   "startup_command_list_slot_names_query_upper_mut",
                   "startup_command_list_slot_names_shift_amount_mut",
                   "startup_command_list_slot_names_marker_upper_mut",
                   "startup_command_list_slot_names_execute_indirect_name_mut",
                   "startup_command_list_slot_names_reset_console_name_mut",
                   "ctest --preset dev --no-tests=error -R '^startup_command_list_slot_names'"):
        if needle not in doc:
            errors.append(f"docs/experiments/startup-command-list-slot-names.md is missing {needle!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/startup_command_list_slot_names_meta_check.py":
        errors.append("tests/checks/python-linux/startup_command_list_slot_names.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution: the real fixture, then every mutant. The
    # compiler is g++ when present, cl otherwise; neither means no
    # native run. The temporary directory is removed in the finally
    # block below.
    cxx, kind = find_compiler()
    if cxx is None:
        print("FAIL: no C++ compiler found (neither g++ nor cl); "
              "cannot execute the command list slot names fixture", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="startup_command_list_slot_names_"))
    try:
        binary = tmp / f"startup_command_list_slot_names{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "command list slot name checks passed" not in result.stdout:
            print(f"FAIL: real fixture failed (rc={result.returncode}):\n{result.stdout}{result.stderr}",
                  file=sys.stderr)
            return 1

        killed = 0
        for name, anchor, replacement in MUTATIONS:
            mutated = header.replace(anchor, replacement, 1)
            if mutated == header:
                print(f"FAIL: mutation {name}: anchor {anchor!r} did not change the header", file=sys.stderr)
                return 1
            mut_dir = tmp / f"startup_command_list_slot_names_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "command_list_slot_names.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"startup_command_list_slot_names_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [tmp / f"startup_command_list_slot_names_{name}", ROOT / "src"], mut_binary)
            if error is not None:
                print(f"FAIL: {error}", file=sys.stderr)
                return 1
            result = subprocess.run([str(mut_binary)], capture_output=True, text=True, timeout=60)
            if result.returncode == 0 or "FAIL:" not in result.stderr:
                print(f"FAIL: mutation {name} survived: the fixture returned "
                      f"{result.returncode}:\n{result.stdout}{result.stderr}", file=sys.stderr)
                return 1
            killed += 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"PASS: startup_command_list_slot_names: 6/6 mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
