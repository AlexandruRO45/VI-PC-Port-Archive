#!/usr/bin/env python3
"""Unit and mutation tests for x2w::native_rectangle_geometry (Refs #1149).

src/gfx1013_rect_geometry.cpp expands a three-vertex rectangle
into a geometry stage: it loads the position and the other stage
outputs for three vertices, guards the draw on a positive w,
finite coordinates and a rectangle corner (axis-aligned, or a
right angle found through the longest diagonal), derives the
fourth corner as (a + b) - p0, and emits two triangles with
emitStream/cutStream through finish_compute(0, 0, 0, "gs").
Unlike the D3D12 checks, this one is portable C++17
(tests/gfx1013_rect_geometry_check.cpp plus
src/gfx1013_rect_geometry.cpp only), so this no-arg check (Linux
CI) does more than audit the contract: it compiles and runs the
real C++ check with g++ -std=c++17, and it compiles each of the
five CMake mutation copies the same way and runs its control
case, which must fail. All temporary directories are removed in
a finally block, and every failure pins its exact error string.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/gfx1013_rect_geometry_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^gfx1013_rect_geometry' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "gfx1013_rect_geometry.cpp"
CPP = ROOT / "tests" / "gfx1013_rect_geometry_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "gfx1013_rect_geometry.cmake"
DOC = ROOT / "docs" / "experiments" / "gfx1013-rect-geometry.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "gfx1013_rect_geometry.txt"

# name: ("ok",) for a valid case, ("err", exact refusal) for a
# refusal case. The C++ check pins the structural invariants
# for the valid cases and the exact message for the refusals.
CASES = {
    "valid_position_only": ("ok",),
    "valid_position_and_color": ("ok",),
    "valid_axis_corners": ("ok",),
    "valid_rotated_corners": ("ok",),
    "valid_flat_interpolation": ("ok",),
    "valid_flat_integer_component": ("ok",),
    "valid_sparse_used_first_offset": ("ok",),
    "valid_stream_and_finish": ("ok",),
    "refuse_numeric_barycentrics": ("err", "numeric barycentrics on an expanded rectangle"),
    "refuse_interface_bad_kind": ("err", "unsupported rectangle stage interface"),
    "refuse_interface_row": ("err", "unsupported rectangle stage interface"),
    "refuse_interface_zero_width": ("err", "unsupported rectangle stage interface"),
    "refuse_interface_first_width": ("err", "unsupported rectangle stage interface"),
    "refuse_position_duplicate": ("err", "rectangle requires a complete float4 position"),
    "refuse_position_component": ("err", "rectangle requires a complete float4 position"),
    "refuse_position_first": ("err", "rectangle requires a complete float4 position"),
    "refuse_position_used": ("err", "rectangle requires a complete float4 position"),
    "refuse_position_width": ("err", "rectangle requires a complete float4 position"),
    "refuse_missing_position": ("err", "rectangle requires a position"),
}

# name: (source anchor, replacement, control case). Each anchor
# must occur exactly once in gfx1013_rect_geometry.cpp, and the
# fragment must apply exactly this replacement.
MUTATIONS = [
    ("barycentrics",
     "std::any_of(pixel_inputs.begin(), pixel_inputs.end(), [](const auto &input) { return input.kind == 28; })",
     "false", "refuse_numeric_barycentrics"),
    ("interface",
     "r.row >= 32 || !r.width || r.first + r.width > 4 || (!pos && r.kind != 0 && r.kind != 6 && r.kind != 7)",
     "false", "refuse_interface_bad_kind"),
    ("position",
     "pos && (has_position || r.component != 9 || r.first || r.used != 15 || r.width != 4)",
     "false", "refuse_position_used"),
    ("missing_position",
     "if (!has_position)", "if (false)", "refuse_missing_position"),
    ("flat",
     "!pos && (r.component != 9 || (consumer != pixel_inputs.end() && consumer->interpolation == 1))",
     "false", "valid_flat_interpolation"),
]

CMAKE_MUTATIONS = MUTATIONS

MUTANT_TARGETS = (
    "gfx1013_rect_geometry_barycentrics_mut",
    "gfx1013_rect_geometry_interface_mut",
    "gfx1013_rect_geometry_position_mut",
    "gfx1013_rect_geometry_missing_position_mut",
    "gfx1013_rect_geometry_flat_mut",
)

# Built from fragments so no drive-letter or Unix home path literal appears
# in this file.
_USER_PATH = re.compile("".join(
    (r"[A-Za-z]:", r"[/\\]", "Us", "ers", r"[/\\]", "|", "/", "ho", "me", r"/")))


def run_cpp(binary, args):
    return subprocess.run([str(binary), *args], capture_output=True,
                          text=True, timeout=60)


def main():
    errors = []
    source = SOURCE.read_text(encoding="utf-8")
    cpp = CPP.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    if len(CASES) != 19 or len(set(CASES)) != 19:
        errors.append(f"expected 19 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")
    if len([name for name, expected in CASES.items() if expected[0] == "ok"]) != 8:
        errors.append("expected 8 valid cases")
    if len([name for name, expected in CASES.items() if expected[0] == "err"]) != 11:
        errors.append("expected 11 refusal cases")

    # The source keeps the contract the C++ check relies on.
    for needle in ("numeric barycentrics on an expanded rectangle",
                   "unsupported rectangle stage interface",
                   "rectangle requires a complete float4 position",
                   "rectangle requires a position",
                   "input.kind == 28",
                   "r.row >= 32 || !r.width || r.first + r.width > 4",
                   "r.kind != 0 && r.kind != 6 && r.kind != 7",
                   "has_position || r.component != 9 || r.first || r.used != 15 || r.width != 4",
                   "if (!has_position)",
                   "consumer->interpolation == 1",
                   "0x3EB0C6F7A0000000", "xor i1 ", "isSpecialFloat.f32",
                   "emitStream", "cutStream", 'finish_compute(0, 0, 0, "gs")',
                   "output_dependencies", "guard_inputs", "c.fourth",
                   "any_axis", "loadInput.f32", "storeOutput.f32",
                   "br i1 ", "label %draw", "label %done"):
        if needle not in source:
            errors.append(f"src/gfx1013_rect_geometry.cpp lost contract line {needle!r}")

    # The C++ check calls native_rectangle_geometry() directly
    # and fails loudly, pinning structural IR invariants for
    # valid cases and exact messages for refusals.
    for needle in ('#include "gfx1013_compute_native.h"',
                   "native_rectangle_geometry(",
                   "FAIL: %s:", "0x3EB0C6F7A0000000",
                   "[9 x i32]", "[13 x i32]",
                   "call void @dx.op.emitStream", "call void @dx.op.cutStream",
                   "numeric barycentrics on an expanded rectangle",
                   "unsupported rectangle stage interface",
                   "rectangle requires a complete float4 position",
                   "rectangle requires a position",
                   "PASS: gfx1013_rect_geometry: %u/%u cases passed",
                   "usage: gfx1013_rect_geometry_check [<case>]"):
        if needle not in cpp:
            errors.append(f"tests/gfx1013_rect_geometry_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/gfx1013_rect_geometry_check.cpp does not dispatch case {name!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if _USER_PATH.search(text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all five controls.
    for needle in ("add_executable(gfx1013_rect_geometry_check",
                   "src/gfx1013_rect_geometry.cpp",
                   "target_compile_features(gfx1013_rect_geometry_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/gfx1013_rect_geometry.cpp",
                   "gfx1013_rect_geometry_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/gfx1013_rect_geometry.cmake is missing {needle!r}")
    if "target_link_libraries(gfx1013_rect_geometry_check" in fragment:
        errors.append("tests/cmake/gfx1013_rect_geometry.cmake must not link a Windows library: the check is portable")
    for name in list(CASES) + ["all"]:
        if f"gfx1013_rect_geometry_{name}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_rect_geometry.cmake does not register test gfx1013_rect_geometry_{name}")
    for target in ("gfx1013_rect_geometry_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_rect_geometry.cmake does not define executable {target}")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control in MUTATIONS:
        if source.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {source.count(anchor)} times in gfx1013_rect_geometry.cpp, expected exactly once")
    for name, anchor, replacement, control in CMAKE_MUTATIONS:
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"gfx1013_rect_geometry_{name}_mut"
        flat = re.sub(r"\s+", " ", fragment)
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("native_rectangle_geometry", "valid_position_only",
                   "valid_position_and_color", "valid_axis_corners",
                   "valid_rotated_corners", "valid_flat_interpolation",
                   "valid_flat_integer_component",
                   "valid_sparse_used_first_offset", "valid_stream_and_finish",
                   "refuse_numeric_barycentrics", "refuse_interface_bad_kind",
                   "refuse_interface_row", "refuse_interface_zero_width",
                   "refuse_interface_first_width", "refuse_position_duplicate",
                   "refuse_position_component", "refuse_position_first",
                   "refuse_position_used", "refuse_position_width",
                   "refuse_missing_position",
                   "barycentrics_mut", "interface_mut", "position_mut",
                   "missing_position_mut", "flat_mut",
                   "ctest --preset dev --no-tests=error -R '^gfx1013_rect_geometry'"):
        if needle not in doc:
            errors.append(f"docs/experiments/gfx1013-rect-geometry.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/gfx1013-rect-geometry.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/gfx1013_rect_geometry_meta_check.py":
        errors.append("tests/checks/python-linux/gfx1013_rect_geometry.txt must list exactly this check")

    # Real C++ check: compile and run it with g++ on Linux, then
    # run the real C++ mutation audit: each CMake mutant must
    # fail its control case when compiled with g++.
    compiler = shutil.which("g++")
    if compiler is None:
        errors.append("g++ is not available to compile the real C++ check")
    else:
        tmp = tempfile.mkdtemp(prefix="gfx1013_rect_geometry_")
        try:
            binary = Path(tmp) / "gfx1013_rect_geometry_check"
            built = subprocess.run(
                [compiler, "-std=c++17", f"-I{ROOT / 'src'}", "-Wall", "-Wextra",
                 "-o", str(binary), str(CPP), str(SOURCE)],
                capture_output=True, text=True, timeout=120)
            if built.returncode != 0 or not binary.exists():
                errors.append(f"real C++ check failed to compile: {built.stderr.strip()}")
            else:
                if "gfx1013_rect_geometry_check.cpp" in built.stderr:
                    errors.append(f"real C++ check has warnings in the check file: {built.stderr.strip()}")
                ran = run_cpp(binary, [])
                if ran.returncode != 0 or "PASS: gfx1013_rect_geometry: 19/19 cases passed" not in ran.stdout:
                    errors.append(f"real C++ check failed: rc={ran.returncode} stdout={ran.stdout!r} stderr={ran.stderr!r}")

                killed = 0
                for name, anchor, replacement, control in CMAKE_MUTATIONS:
                    mutated = source.replace(anchor, replacement)
                    if mutated == source or source.count(anchor) != 1:
                        errors.append(f"real C++ mutation {name}: anchor replacement did not apply exactly once")
                        continue
                    mutated_path = Path(tmp) / f"gfx1013_rect_geometry_{name}.cpp"
                    mutated_path.write_text(mutated, encoding="utf-8")
                    mutant_binary = Path(tmp) / f"gfx1013_rect_geometry_{name}_mut"
                    mutant_built = subprocess.run(
                        [compiler, "-std=c++17", f"-I{ROOT / 'src'}", "-o", str(mutant_binary),
                         str(CPP), str(mutated_path)],
                        capture_output=True, text=True, timeout=120)
                    if mutant_built.returncode != 0:
                        errors.append(f"real C++ mutation {name} failed to compile: {mutant_built.stderr.strip()}")
                        continue
                    result = run_cpp(mutant_binary, [control])
                    if result.returncode == 0 or f"FAIL: {control}:" not in result.stderr:
                        errors.append(f"real C++ mutation {name} survived: control case {control} "
                                      f"returned rc={result.returncode} stderr={result.stderr!r}")
                    else:
                        killed += 1
                if killed != 5:
                    errors.append(f"real C++ mutation audit killed {killed}/5, expected 5/5")
        except subprocess.TimeoutExpired as error:
            errors.append(f"real C++ check timed out: {error}")
        except OSError as error:
            errors.append(f"real C++ check could not run: {error}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: gfx1013 rect geometry: {len(CASES)} cases, 5/5 real C++ mutations killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
