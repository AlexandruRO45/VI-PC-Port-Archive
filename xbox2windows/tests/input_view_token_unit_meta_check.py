#!/usr/bin/env python3
"""Portable tests for input_view_token_facts and
input_view_token_refusal (Refs #1149).

src/startup_stubs/input_view_token.h decides what an input
view token resolves to before a compute or indirect buffer
bind: a constant-buffer view and a buffer shader-resource
view of a desktop resource bind (the refusal returns
nullptr), and every other token is refused with the
sentence for the shape that failed, in a fixed precedence
order. It needs no device or loader: it is plain C++17, and
the check (tests/input_view_token_unit_check.cpp) includes
only that header. This no-arg check (Linux CI) audits the
contract and then executes it natively with g++
-std=c++17 -Wall -Wextra -Wpedantic -Werror (on a host
without g++ the check tries cl (MSVC) instead): it compiles
and runs the real C++ check (all 12 cases, each also run on
its own) and compiles and runs every CMake-anchored header
mutation against its pinned control case, expecting each
mutant to fail loudly (killed). The C++ and meta-check
mutation sets are 1:1: every mutation listed here is
compiled against a real C++ copy, with no model-only
mutation. Temporary directories are removed in a finally
block.

Run the Linux checks with:

./out/pe-env/bin/python -B tests/input_view_token_unit_meta_check.py
./out/pe-env/bin/python -B tests/form_coverage_check.py
./out/pe-env/bin/python -B tests/docs_links_check.py
./out/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^input_view_token_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "input_view_token.h"
CPP = ROOT / "tests" / "input_view_token_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "input_view_token_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "input-view-token-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "input_view_token_unit.txt"

CASES = (
    "facts_passthrough",
    "facts_wrapper_resource",
    "unknown_precedence",
    "slot_kinds",
    "cbv_boundary",
    "unrecognized_slot",
    "srv_truncation",
    "non_buffer_dimension",
    "wrapper_guard",
    "resource_guard",
    "desktop_placement",
    "valid_views",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in input_view_token.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("facts_resource",
     "facts.resource = source.owner_is_wrapper && source.owner_is_resource;",
     "facts.resource = source.owner_is_wrapper;",
     "facts_wrapper_resource"),
    ("facts_desktop",
     "facts.desktop = facts.resource && source.desktop;",
     "facts.desktop = source.desktop;",
     "facts_wrapper_resource"),
    ("cbv_boundary",
     'if (facts.desc_bytes < constant_buffer_bytes) return "an input view token has a truncated constant buffer view";',
     'if (facts.desc_bytes <= constant_buffer_bytes) return "an input view token has a truncated constant buffer view";',
     "cbv_boundary"),
    ("srv_boundary",
     'if (facts.desc_bytes < shader_resource_bytes) return "an input view token has a truncated shader resource view";',
     'if (facts.desc_bytes <= shader_resource_bytes) return "an input view token has a truncated shader resource view";',
     "srv_truncation"),
    ("sampler_slot",
     'if (facts.slot == 22) return "an input view token is a sampler";',
     'if (facts.slot == 23) return "an input view token is a sampler";',
     "slot_kinds"),
    ("desktop_placement",
     "if (facts.placement == 1 || facts.placement == 2)",
     "if (facts.placement == 1)",
     "desktop_placement"),
]

MUTANT_TARGETS = tuple(f"input_view_token_unit_{name}_mut" for name, *_ in MUTATIONS)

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

    if len(CASES) != 12 or len(set(CASES)) != 12:
        errors.append(f"expected 12 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("facts.resource = source.owner_is_wrapper && source.owner_is_resource;",
                   "facts.desktop = facts.resource && source.desktop;",
                   'if (!facts.known) return "an input view token is unknown";',
                   'if (facts.slot == 22) return "an input view token is a sampler";',
                   'if (facts.slot == 19) return "an input view token is an unordered access view";',
                   'if (facts.slot == 20 || facts.slot == 21) return "an input view token is a render or depth view";',
                   'if (facts.desc_bytes < constant_buffer_bytes) return "an input view token has a truncated constant buffer view";',
                   'if (facts.slot != shader_resource) return "an input view token has an unrecognized slot";',
                   'if (facts.desc_bytes < shader_resource_bytes) return "an input view token has a truncated shader resource view";',
                   "if (facts.view_dimension != buffer_dimension)",
                   'if (!facts.resource_pointer || !facts.wrapper) return "an input view token\'s resource is not a wrapper";',
                   'if (!facts.resource) return "an input view token names an object that is not a resource";',
                   "if (facts.placement == 1 || facts.placement == 2)"):
        if needle not in header:
            errors.append(f"src/startup_stubs/input_view_token.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable
    # and purely in-memory (no temporary files, no lambdas).
    for needle in ('#include "startup_stubs/input_view_token.h"', '"--case"',
                   "PASS: input_view_token_unit: %d/%d cases passed",
                   "static constexpr", "kUnknown", "kSampler", "kTruncCbv", "kTruncSrv",
                   "kNotWrapper", "kNotResource", "kPlaced", "kNoDesktop",
                   "facts_passthrough", "facts_wrapper_resource",
                   "unknown_precedence", "slot_kinds", "cbv_boundary",
                   "unrecognized_slot", "srv_truncation",
                   "non_buffer_dimension", "wrapper_guard",
                   "resource_guard", "desktop_placement", "valid_views"):
        if needle not in cpp:
            errors.append(f"tests/input_view_token_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/input_view_token_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi",
                   "std::filesystem", "tmpfile", "fopen"):
        if banned in cpp:
            errors.append(f"tests/input_view_token_unit_check.cpp must stay portable and in-memory, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(input_view_token_unit_check",
                   "target_compile_features(input_view_token_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/input_view_token.h",
                   "input_view_token_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/input_view_token_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"input_view_token_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/input_view_token_unit.cmake does not register test input_view_token_unit_{name}")
    for target in ("input_view_token_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/input_view_token_unit.cmake does not define executable {target}")
        if target != "input_view_token_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/input_view_token.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/input_view_token.h")
        if f"input_view_token_unit_{name}/startup_stubs/input_view_token.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    # CMake escapes the quotes inside an anchor, so unescape them
    # before comparing with the plain header text.
    flat = re.sub(r"\s+", " ", fragment).replace('\\"', '"')
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in input_view_token.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"input_view_token_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("input_view_token", "facts_passthrough",
                   "facts_wrapper_resource", "unknown_precedence",
                   "slot_kinds", "cbv_boundary", "unrecognized_slot",
                   "srv_truncation", "non_buffer_dimension",
                   "wrapper_guard", "resource_guard",
                   "desktop_placement", "valid_views",
                   "facts_resource_mut", "facts_desktop_mut",
                   "cbv_boundary_mut", "srv_boundary_mut",
                   "sampler_slot_mut", "desktop_placement_mut",
                   "ctest --preset dev --no-tests=error -R '^input_view_token_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/input-view-token-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/input-view-token-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/input_view_token_unit_meta_check.py":
        errors.append("tests/checks/python-linux/input_view_token_unit.txt must list exactly this check")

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
              "cannot execute the input view token unit test", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="input_view_token_unit_"))
    try:
        binary = tmp / f"input_view_token_unit_check{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "12/12 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"input_view_token_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "input_view_token.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"input_view_token_unit_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [tmp / f"input_view_token_unit_{name}", ROOT / "src"], mut_binary)
            if error is not None:
                print(f"FAIL: {error}", file=sys.stderr)
                return 1
            result = subprocess.run([str(mut_binary), control], capture_output=True, text=True, timeout=60)
            # A mutant is killed only by a loud non-zero exit: it
            # must return non-zero and print a FAIL line.
            if result.returncode == 0 or "FAIL:" not in result.stderr:
                print(f"FAIL: mutation {name} survived: control case {control} returned "
                      f"{result.returncode}:\n{result.stdout}{result.stderr}", file=sys.stderr)
                return 1
            killed += 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"PASS: input_view_token_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
