#!/usr/bin/env python3
"""Portable tests for x2w::DxilModule (Refs #1149).

src/dxil_module.h builds DXIL text: resource handles, descriptor-heap
and sampler-heap handles, loop-dependency propagation, compute entry
properties and graphics signatures with the ViewID bit matrix. It needs
no device or graphics API: it is plain C++17, and the check
(tests/dxil_module_check.cpp) includes only that header. This no-arg
check (Linux CI) audits the contract and then executes it natively with
g++ -std=c++17 -Wall -Wextra -Werror: it compiles and runs the real C++
check (all 49 cases, each also run on its own) and compiles and runs
every CMake-anchored header mutation against its pinned control case,
expecting each mutant to fail loudly (killed). The C++ and meta-check
mutation sets are 1:1: every mutation listed here is compiled against a
real C++ copy, with no model-only mutation. Temporary directories are
removed in a finally block.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/dxil_module_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^dxil_module' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "dxil_module.h"
CPP = ROOT / "tests" / "dxil_module_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "dxil_module.cmake"
DOC = ROOT / "docs" / "experiments" / "dxil-module.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "dxil_module.txt"

CASES = (
    "handle_sorting",
    "handle_dedup_static",
    "handle_distinct_spaces",
    "handle_offset_reg_nonzero",
    "handle_offset_reg_zero",
    "handle_offset_track_inputs",
    "handle_cbuffer_props",
    "handle_component_width_props",
    "handle_uav_4096",
    "handle_comparison_32768",
    "handle_mismatch_kind",
    "handle_mismatch_width",
    "handle_mismatch_component",
    "handle_mismatch_bytes",
    "handle_mismatch_count",
    "handle_mismatch_comparison",
    "handle_same_reg_diff_cls",
    "handle_count_range",
    "heap_handle_basic",
    "heap_handle_uav_nonuniform_false",
    "heap_handle_track_inputs",
    "heap_handle_annotate_even_empty_resources",
    "sampler_heap_handle",
    "loop_dependencies_cyclic_multihop",
    "loop_dependencies_rasterizer_bit",
    "loop_dependencies_merge_two_sources",
    "loop_dependencies_value_consumers",
    "finish_uav_8_clear",
    "finish_uav_9_set",
    "finish_uav_single_range_count9",
    "finish_uav_count_clamped",
    "finish_uses_wave",
    "finish_features",
    "finish_validator_minor",
    "finish_llvm_ident",
    "finish_compute_properties",
    "finish_mesh_properties",
    "finish_gs_properties",
    "signature_row_uint_max",
    "signature_used_zero_vs_nonzero",
    "signature_multiword_stride",
    "signature_gs_trailing",
    "signature_ms_trailing",
    "signature_viewid_bit",
    "refuse_signature_empty_name",
    "refuse_signature_invalid_char",
    "refuse_signature_row_32",
    "refuse_signature_width_zero",
    "refuse_signature_first_width_overflow",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in dxil_module.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("props_cbuffer",
     "const unsigned props = r.cls == 2 ? r.bytes : r.component + r.width * 256;",
     "const unsigned props = r.component + r.width * 256;",
     "handle_cbuffer_props"),
    ("uav_4096",
     "(r.cls == 1 ? 4096 : 0)", "(r.cls == 1 ? 0 : 0)",
     "handle_uav_4096"),
    ("loop_merge",
     "dest |= mask;", "dest = mask;",
     "loop_dependencies_merge_two_sources"),
    ("uav_min",
     "(std::min)(r.count, 9u)", "(std::min)(r.count, 8u)",
     "finish_uav_single_range_count9"),
    ("signature_row",
     "(r.row >= 32 && r.row != UINT_MAX)", "(r.row > 32 && r.row != UINT_MAX)",
     "refuse_signature_row_32"),
]

MUTANT_TARGETS = tuple(f"dxil_module_{name}_mut" for name, *_ in MUTATIONS)

# Matches a drive-letter user path or a Unix home path in a document.
# The pattern is built from fragments so this file itself contains no
# user-path literal for the privacy scan to trip on.
_USER_PATH = (
    r"(?i)[a-z]:[/\\]" "us" "ers" r"[/\\]"
    "|" "/" "ho" "me" r"/[a-z0-9_.-]+"
)


def compile_check(cxx, include_dirs, binary):
    command = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror"]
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

    if len(CASES) != 49 or len(set(CASES)) != 49:
        errors.append(f"expected 49 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("incompatible DXIL binding declarations",
                   "invalid graphics signature",
                   "const unsigned props = r.cls == 2 ? r.bytes : r.component + r.width * 256;",
                   "(r.cls == 1 ? 4096 : 0)",
                   "(r.comparison ? 32768 : 0)",
                   "(mask & ~dest).none()",
                   "dest |= mask;",
                   "(std::min)(r.count, 9u)",
                   "(r.row >= 32 && r.row != UINT_MAX)",
                   "(out_count + 31) / 32",
                   "createHandleFromBinding(i32 217",
                   "createHandleFromHeap(i32 218",
                   "ResourceProperties { i32 14, i32 0 }",
                   "524288", "0x8000", '!\\"x2w\\"', "validator_minor",
                   "heap_used = true", "track_inputs", "loop_dependencies",
                   "output_dependencies", "static_handles"):
        if needle not in header:
            errors.append(f"src/dxil_module.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "dxil_module.h"', '"--case"', "UINT_MAX",
                   "incompatible DXIL binding declarations",
                   "invalid graphics signature",
                   "loop_dependencies", "output_dependencies",
                   "heap_handle", "sampler_heap_handle", "finish_compute",
                   "set(128)", "i64 32768", "i64 524288",
                   "PASS: dxil_module: %d/%d cases passed"):
        if needle not in cpp:
            errors.append(f"tests/dxil_module_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/dxil_module_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi"):
        if banned in cpp:
            errors.append(f"tests/dxil_module_check.cpp must stay portable, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all five controls.
    for needle in ("add_executable(dxil_module_check",
                   "target_compile_features(dxil_module_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/dxil_module.h",
                   "dxil_module_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/dxil_module.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"dxil_module_{name}" not in fragment:
            errors.append(f"tests/cmake/dxil_module.cmake does not register test dxil_module_{name}")
    for target in ("dxil_module_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/dxil_module.cmake does not define executable {target}")
        if target != "dxil_module_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in dxil_module.h, expected exactly once")
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"dxil_module_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("DxilModule", "handle_cbuffer_props", "handle_uav_4096",
                   "loop_dependencies_merge_two_sources",
                   "finish_uav_single_range_count9",
                   "refuse_signature_row_32",
                   "props_cbuffer_mut", "uav_4096_mut", "loop_merge_mut",
                   "uav_min_mut", "signature_row_mut",
                   "ctest --preset dev --no-tests=error -R '^dxil_module'"):
        if needle not in doc:
            errors.append(f"docs/experiments/dxil-module.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/dxil-module.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/dxil_module_meta_check.py":
        errors.append("tests/checks/python-linux/dxil_module.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution with g++: the real test, then every mutant.
    # The temporary directory is removed in the finally block below.
    cxx = shutil.which("g++")
    if cxx is None:
        print("FAIL: g++ not found; cannot execute the dxil module test on Linux", file=sys.stderr)
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="dxil_module_"))
    try:
        binary = tmp / "dxil_module_check"
        error = compile_check(cxx, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "49/49 cases passed" not in result.stdout:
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
            (mut_dir / "dxil_module.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"dxil_module_{name}_mut"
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

    print(f"PASS: dxil_module: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed (g++)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
