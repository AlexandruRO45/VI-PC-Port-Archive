#!/usr/bin/env python3
"""Portable tests for x2w_bcpack::inspect_bcpack (Refs #1149, #1198).

src/startup_stubs/bcpack_inspect.h names the class of a
failed BCPack request and what the lanes had done when it
stopped, by running the same lane decode on the cold path
with a LaneReport. It covers the BC1 through BC7 layouts,
the LaneFailure to InspectClass mapping and every class
name, the argument guards, the unsupported-format and
destination-misaligned refusals, and the lane failure
classes a stream can produce. It needs no device or
loader: the check (tests/bcpack_inspect_unit_check.cpp)
includes only that header plus the test-only encoder and
fixtures in tests. This no-arg check (Linux CI) audits the
contract and then executes it natively with g++ -std=c++17
-Wall -Wextra -Wpedantic -Werror (on a host without g++
the check tries cl (MSVC) instead): it compiles and runs
the real C++ check (all 12 cases, each also run on its
own) and compiles and runs every CMake-anchored header
mutation against its pinned control case, expecting each
mutant to fail loudly (killed). The C++ and meta-check
mutation sets are 1:1: every mutation listed here is
compiled against a real C++ copy, with no model-only
mutation. Temporary directories are removed in a finally
block.

One Linux-only wrinkle: bcpack_decoder.h (included by
bcpack_inspect.h) includes MSVC-only <intrin.h>, so g++
cannot compile the header as-is. The meta check therefore
writes a minimal intrin.h shim into its temporary
directory (never into the repository) for the two scan
intrinsics the non-AVX2 paths use, _BitScanReverse and
_BitScanForward, implemented with __builtin_clz and
__builtin_ctz with MSVC semantics (non-zero return iff
the mask is non-zero, and *index is the highest/lowest
set bit). On Windows, cl uses the real <intrin.h> and no
shim is involved; Windows CTest remains the arbiter for
the MSVC build.

Run the Linux checks with:

./out/pe-env/bin/python -B tests/bcpack_inspect_unit_meta_check.py
./out/pe-env/bin/python -B tests/form_coverage_check.py
./out/pe-env/bin/python -B tests/docs_links_check.py
./out/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^bcpack_inspect_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "bcpack_inspect.h"
CPP = ROOT / "tests" / "bcpack_inspect_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "bcpack_inspect_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "bcpack-inspect-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "bcpack_inspect_unit.txt"

CASES = (
    "layout_formats",
    "class_and_names",
    "bad_arguments",
    "unsupported_format",
    "destination_misaligned",
    "bc1_ok_counts",
    "bc1_lane_failures",
    "bc7_ok_failures",
    "bc345_encoder_streams",
    "bc2_bc6_bc7_fixtures",
    "lane_report",
    "inspection_cap_boundary",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in bcpack_inspect.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("layout_null",
     "return nullptr;",
     "return &INSPECT_LAYOUTS[0];",
     "unsupported_format"),
    ("class_map",
     "case LaneFailure::header_invalid: return InspectClass::header_invalid;",
     "case LaneFailure::header_invalid: return InspectClass::ok;",
     "class_and_names"),
    ("class_name",
     'case InspectClass::ok: return "ok";',
     'case InspectClass::ok: return "bad_arguments";',
     "class_and_names"),
    ("cap_guard",
     "output_size > inspect_max_output",
     "output_size > inspect_max_output + 8",
     "bad_arguments"),
    ("misaligned_guard",
     "if (output_size % layout->block_bytes != 0) {",
     "if (output_size % layout->block_bytes > 1) {",
     "destination_misaligned"),
    ("bc6_result",
     "result.cls = InspectClass::bc6_mode_invalid;",
     "result.cls = InspectClass::ok;",
     "bc2_bc6_bc7_fixtures"),
]

MUTANT_TARGETS = tuple(f"bcpack_inspect_unit_{name}_mut" for name, *_ in MUTATIONS)

# Minimal MSVC <intrin.h> shim for Linux g++ runs only; see the
# module docstring. The non-AVX2 paths use only _BitScanReverse
# (model_forward); _BitScanForward is provided for completeness.
# The shim lives in the meta check's temporary directory.
INTRIN_SHIM = """\
#pragma once
#include <cstdint>
inline unsigned char _BitScanReverse(unsigned long* index, unsigned long mask) {
    if (mask == 0) return 0;
    *index = static_cast<unsigned long>(31u - static_cast<unsigned>(__builtin_clz(static_cast<std::uint32_t>(mask))));
    return 1;
}
inline unsigned char _BitScanForward(unsigned long* index, unsigned long mask) {
    if (mask == 0) return 0;
    *index = static_cast<unsigned long>(__builtin_ctz(static_cast<std::uint32_t>(mask)));
    return 1;
}
"""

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
    for needle in ("enum class InspectClass : uint8_t {",
                   "struct InspectResult {",
                   "inline constexpr size_t inspect_max_output = size_t{16} << 20;",
                   "inline const InspectLayout* inspect_layout(unsigned format) {",
                   "inline InspectClass inspect_class(LaneFailure failure) {",
                   "inline const char* inspect_class_name(InspectClass cls) {",
                   "inline InspectResult inspect_bcpack(const unsigned char* input, size_t input_size, unsigned bc_format,",
                   "if (!input || input_size == 0 || output_size == 0 || output_size > inspect_max_output) return result;",
                   "if (output_size % layout->block_bytes != 0) {",
                   "result.cls = InspectClass::unsupported_format;",
                   "result.cls = InspectClass::destination_misaligned;",
                   "result.cls = InspectClass::bc6_mode_invalid;",
                   "result.cls = InspectClass::control_code_unmapped;"):
        if needle not in header:
            errors.append(f"src/startup_stubs/bcpack_inspect.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable
    # and purely in-memory (no temporary files, no lambdas).
    for needle in ('#include "startup_stubs/bcpack_inspect.h"', '#include "bcpack_encoder.h"',
                   '#include "bcpack_format_fixtures.h"', '"--case"',
                   "PASS: bcpack_inspect_unit: %d/%d cases passed",
                   "static constexpr",
                   "layout_formats", "class_and_names", "bad_arguments",
                   "unsupported_format", "destination_misaligned",
                   "bc1_ok_counts", "bc1_lane_failures", "bc7_ok_failures",
                   "bc345_encoder_streams", "bc2_bc6_bc7_fixtures",
                   "lane_report", "inspection_cap_boundary"):
        if needle not in cpp:
            errors.append(f"tests/bcpack_inspect_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/bcpack_inspect_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi",
                   "std::filesystem", "tmpfile", "fopen"):
        if banned in cpp:
            errors.append(f"tests/bcpack_inspect_unit_check.cpp must stay portable and in-memory, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(bcpack_inspect_unit_check",
                   "target_compile_features(bcpack_inspect_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/bcpack_inspect.h",
                   "bcpack_inspect_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/bcpack_inspect_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"bcpack_inspect_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/bcpack_inspect_unit.cmake does not register test bcpack_inspect_unit_{name}")
    for target in ("bcpack_inspect_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/bcpack_inspect_unit.cmake does not define executable {target}")
        if target != "bcpack_inspect_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    # Each mutant target also adds src/startup_stubs to the include
    # path, mirroring d3d12_teardown: the mutated header copy lives
    # outside src, so its sibling include of bcpack_decoder.h
    # would not resolve without it.
    if fragment.count('"${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs"') != 6:
        errors.append("each mutant executable must add src/startup_stubs to its include path")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/bcpack_inspect.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/bcpack_inspect.h")
        if f"bcpack_inspect_unit_{name}/startup_stubs/bcpack_inspect.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in bcpack_inspect.h, expected exactly once")
        # The fragment escapes double quotes in its CMake string
        # arguments, so the audit must escape them the same way.
        esc_anchor = anchor.replace('"', '\\"')
        esc_replacement = replacement.replace('"', '\\"')
        call = re.sub(r"\s+", " ", f'string(REPLACE "{esc_anchor}" "{esc_replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"bcpack_inspect_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("bcpack_inspect", "layout_formats", "class_and_names",
                   "bad_arguments", "unsupported_format",
                   "destination_misaligned", "bc1_ok_counts",
                   "bc1_lane_failures", "bc7_ok_failures",
                   "bc345_encoder_streams", "bc2_bc6_bc7_fixtures",
                   "lane_report", "inspection_cap_boundary",
                   "layout_null_mut", "class_map_mut",
                   "class_name_mut", "cap_guard_mut",
                   "misaligned_guard_mut", "bc6_result_mut",
                   "ctest --preset dev --no-tests=error -R '^bcpack_inspect_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/bcpack-inspect-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/bcpack-inspect-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/bcpack_inspect_unit_meta_check.py":
        errors.append("tests/checks/python-linux/bcpack_inspect_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution: the real test, then every mutant. The compiler
    # is g++ when present, cl otherwise; neither means no native run.
    # On Linux, g++ also needs the temporary intrin.h shim (see the
    # module docstring); on Windows, cl uses the real <intrin.h>.
    # The temporary directory is removed in the finally block below.
    cxx, kind = find_compiler()
    if cxx is None:
        print("FAIL: no C++ compiler found (neither g++ nor cl); "
              "cannot execute the bcpack inspect unit test", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="bcpack_inspect_unit_"))
    try:
        include_dirs = [ROOT / "src"]
        if kind == "g++":
            shim_dir = tmp / "msvc_shim"
            shim_dir.mkdir()
            (shim_dir / "intrin.h").write_text(INTRIN_SHIM, encoding="utf-8")
            include_dirs = [shim_dir, ROOT / "src"]
        binary = tmp / f"bcpack_inspect_unit_check{suffix}"
        error = compile_check(cxx, kind, include_dirs, binary)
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
            mut_dir = tmp / f"bcpack_inspect_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "bcpack_inspect.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"bcpack_inspect_unit_{name}_mut{suffix}"
            mut_includes = [tmp / f"bcpack_inspect_unit_{name}"] + include_dirs + [ROOT / "src" / "startup_stubs"]
            error = compile_check(cxx, kind, mut_includes, mut_binary)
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

    print(f"PASS: bcpack_inspect_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
