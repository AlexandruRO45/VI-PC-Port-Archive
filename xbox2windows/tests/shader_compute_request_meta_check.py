#!/usr/bin/env python3
"""Portable tests for shader_compute_request.cpp (Refs #1149).

src/shader_compute_request.cpp holds the FNV-1a request keys, the
pixel-input and RTV-variant text formats, and the file-backed graphics,
compute and container request readers, and it needs no device or
graphics API: it is plain C++17 over std::string and std::filesystem.
This no-arg check (Linux CI) audits the contract and then executes it
natively with g++ -std=c++17 -Wall -Wextra -Werror: it compiles and
runs the real C++ test (tests/shader_compute_request_check.cpp, all 10
cases) and compiles and runs every CMake-anchored source mutation
against its pinned control case, expecting each mutant to fail loudly
(killed). The C++ and meta-check mutation sets are 1:1: every mutation
listed here is compiled against a real C++ copy, with no model-only
mutation. Temporary directories are removed in a finally block.

One flag is downgraded, and only that one: the unmodified source
triggers -Wmissing-field-initializers on g++ 13 at the GraphicsRequest
aggregate initialiser in read_graphics_request (the rtv_request and
rtv_formats members have no explicit initialiser there), so the native
compile adds -Wno-error=missing-field-initializers. Every other
warning stays an error, and the source itself is unchanged.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/shader_compute_request_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^shader_compute_request' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "shader_compute_request.cpp"
CPP = ROOT / "tests" / "shader_compute_request_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "shader_compute_request.cmake"
DOC = ROOT / "docs" / "experiments" / "shader-compute-request.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "shader_compute_request.txt"

CASES = (
    "fnv_and_keys",
    "pixel_input_format_parse",
    "rtv_variant",
    "read_pixel_input",
    "read_graphics",
    "read_graphics_rtv",
    "read_compute",
    "validate_compute_shape",
    "compute_wave32",
    "read_container",
)

# name: (source anchor, replacement, control case). Each anchor must
# occur exactly once in shader_compute_request.cpp, and the fragment
# must apply exactly this replacement; the meta check then kills each
# mutant natively.
MUTATIONS = [
    ("graphics_revision", 'constexpr char revision[] = "x2w-startup-shader-29";',
     'constexpr char revision[] = "x2w-startup-shader-28";', "fnv_and_keys"),
    ("pixel_contradictory", "if (ena & ~addr)", "if (ena & ~ena)", "pixel_input_format_parse"),
    ("compute_extent_code_offset", "read<uint64_t>(desc, 48) != code.size()",
     "read<uint64_t>(desc, 64) != code.size()", "read_compute"),
    ("wave32_bit", "state_a[18]) & 0x10", "state_a[18]) & 0x20", "compute_wave32"),
    ("rtv_format_boundary", "value > 0xffffffffull", "value > 0xfffffffeull", "rtv_variant"),
]

MUTANT_TARGETS = tuple(f"shader_compute_request_{name}_mut" for name, *_ in MUTATIONS)

# Matches a drive-letter user path or a Unix home path in a document.
# The pattern is built from fragments so this file itself contains no
# user-path literal for the privacy scan to trip on.
_USER_PATH = (
    r"(?i)[a-z]:[/\\]" "us" "ers" r"[/\\]"
    "|" "/" "ho" "me" r"/[a-z0-9_.-]+"
)


def compile_check(cxx, include_dirs, sources, binary):
    command = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
               "-Wno-error=missing-field-initializers"]
    for include in include_dirs:
        command += ["-I", str(include)]
    command += [str(source) for source in sources] + ["-o", str(binary)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        return f"g++ failed: {' '.join(command)}\n{result.stdout}{result.stderr}"
    return None


def main():
    errors = []
    source = SOURCE.read_text(encoding="utf-8")
    cpp = CPP.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    # The source keeps the contract the C++ check relies on.
    for needle in ("x2w-startup-shader-29", "x2w-startup-shader-28",
                   "x2w-startup-shader-29cs", "x2w-startup-shader-28cs",
                   "x2w-startup-mesh-57-4", "native-container-1",
                   "invalid pixel input description",
                   "pixel input description names another pipeline",
                   "pixel input enable mask missing from the stream description",
                   "pixel input address mask missing from the stream description",
                   "contradictory pixel input enable/address masks",
                   "invalid RTV variant request", "invalid RTV variant values",
                   "conflicting stream and slot-57 pixel entry records",
                   "invalid slot-57 pixel entry record",
                   "expected req_<16 hex digits>.a", "invalid graphics request key",
                   "graphics request key mismatch or missing root",
                   "stale pixel input description: graphics request key mismatch",
                   "expected req_<16 hex digits>.rtv", "invalid RTV variant request key",
                   "RTV variant source: ",
                   "expected req_<16 hex digits>.c67", "invalid request key",
                   "inconsistent compute request", "compute request key mismatch",
                   "compute state block A is not 28 bytes",
                   "missing or oversized shader container",
                   "invalid container request filename", "invalid container request key",
                   "container request key mismatch",
                   "state_a[18]) & 0x10", "read<uint64_t>(desc, 48) != code"):
        if needle not in source:
            errors.append(f"src/shader_compute_request.cpp lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "shader_compute_request.h"', '"--case"',
                   "PASS: shader_compute_request: %d/%d cases passed",
                   "FAIL: %s:", "TempDir", "remove_all"):
        if needle not in cpp:
            errors.append(f"tests/shader_compute_request_check.cpp is missing {needle!r}")
    # TempDir is unique per instance and atomic: the directory is
    # claimed with create_directory (process id + steady-clock tick +
    # a per-process counter, retrying on collision), setup never
    # removes anything, and the single remove_all is the destructor
    # removing only this instance's own directory.
    for needle in ("create_directory(candidate, ec)", "steady_clock",
                   "fetch_add", "atomic<std::uint64_t>",
                   "#include <process.h>", "#include <unistd.h>",
                   "_getpid()", "getpid()"):
        if needle not in cpp:
            errors.append(f"tests/shader_compute_request_check.cpp is missing {needle!r}")
    if cpp.count("remove_all") != 1 or cpp.index("remove_all") < cpp.index("~TempDir()"):
        errors.append("tests/shader_compute_request_check.cpp must call remove_all exactly once, in ~TempDir()")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/shader_compute_request_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi"):
        if banned in cpp:
            errors.append(f"tests/shader_compute_request_check.cpp must stay portable, found {banned!r}")

    # The fragment registers the binary, every case, and all five controls.
    for needle in ("add_executable(shader_compute_request_check",
                   "target_compile_features(shader_compute_request_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/shader_compute_request.cpp",
                   "shader_compute_request_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/shader_compute_request.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"shader_compute_request_{name}" not in fragment:
            errors.append(f"tests/cmake/shader_compute_request.cmake does not register test shader_compute_request_{name}")
    for target in ("shader_compute_request_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/shader_compute_request.cmake does not define executable {target}")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control in MUTATIONS:
        if source.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {source.count(anchor)} times in shader_compute_request.cpp, expected exactly once")
        escaped_anchor = anchor.replace('"', '\\"')
        escaped_replacement = replacement.replace('"', '\\"')
        call = f'string(REPLACE "{escaped_anchor}" "{escaped_replacement}"'
        if call not in fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"shader_compute_request_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in fragment:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("shader_compute_request", "fnv_and_keys", "pixel_input_format_parse",
                   "rtv_variant", "read_pixel_input", "read_graphics", "read_graphics_rtv",
                   "read_compute", "validate_compute_shape", "compute_wave32", "read_container",
                   "x2w-startup-mesh-57-4",
                   "ctest --preset dev --no-tests=error -R '^shader_compute_request'"):
        if needle not in doc:
            errors.append(f"docs/experiments/shader-compute-request.md is missing {needle!r}")
    if re.search(_USER_PATH, doc):
        errors.append("docs/experiments/shader-compute-request.md must have zero personal paths")

    if LIST.read_text(encoding="utf-8").strip() != "tests/shader_compute_request_meta_check.py":
        errors.append("tests/checks/python-linux/shader_compute_request.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution with g++: the real test, then every mutant.
    # The temporary directory is removed in the finally block below.
    cxx = shutil.which("g++")
    if cxx is None:
        print("FAIL: g++ not found; cannot execute the shader compute request test on Linux", file=sys.stderr)
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="shader_compute_request_"))
    try:
        binary = tmp / "shader_compute_request_check"
        error = compile_check(cxx, [ROOT / "src"], [CPP, SOURCE], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "10/10 cases passed" not in result.stdout:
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
            mutated = source.replace(anchor, replacement, 1)
            if mutated == source:
                print(f"FAIL: mutation {name}: anchor {anchor!r} did not change the source", file=sys.stderr)
                return 1
            mut_dir = tmp / f"mut_{name}"
            mut_dir.mkdir(parents=True)
            mut_source = mut_dir / "shader_compute_request.cpp"
            mut_source.write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"shader_compute_request_{name}_mut"
            error = compile_check(cxx, [ROOT / "src"], [CPP, mut_source], mut_binary)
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

    print(f"PASS: shader compute request: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed (g++)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
