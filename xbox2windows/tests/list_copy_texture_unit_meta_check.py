#!/usr/bin/env python3
"""Portable tests for the x2w_list_copy_texture argument checks (Refs #1149).

src/startup_stubs/list_copy_texture.h holds the argument checks
for command list slot 16, CopyTextureRegion: decode_subresource()
splits a subresource index by the desktop's math (index = mip +
slice * mips + plane * mips * array_size) and refuses an index
outside mips * array_size * planes or a zero count;
checked_mul() / checked_add() report overflow instead of
wrapping; footprint_end() gives the bytes a footprint reaches
for a w x h x d copy (the last row is not padded; slices are as
tall as the footprint, not the copy) with every multiply and add
checked; check() refuses a copy the desktop runtime would
reject with a named Verdict, and name() spells each Verdict. It
needs no device or graphics API: it is plain C++17, and the
check (tests/list_copy_texture_unit_check.cpp) includes only
that header. This no-arg check (Linux CI) audits the contract
and then executes it natively: it compiles and runs the real
C++ check (all 27 cases, each also run on its own) and compiles
and runs every CMake-anchored header mutation against its
pinned control case, expecting each mutant to fail loudly
(killed). The C++ and meta-check mutation sets are 1:1: every
mutation listed here is compiled against a real C++ copy, with
no model-only mutation. Temporary directories are removed in a
finally block.

Compiler note: real compiles run whenever g++ is present (Linux);
on a host without g++ the check tries cl (MSVC) instead, and the
PASS line names the compiler that ran. If neither compiler is
present, the check fails and names both, rather than silently
skipping the native execution.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/list_copy_texture_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^list_copy_texture_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "list_copy_texture.h"
CPP = ROOT / "tests" / "list_copy_texture_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "list_copy_texture_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "list-copy-texture-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "list_copy_texture_unit.txt"

CASES = (
    "decode_zero_counts",
    "decode_index_at_total",
    "decode_decomposition",
    "checked_mul_boundary",
    "checked_add_boundary",
    "footprint_end_zero_dims",
    "footprint_end_last_row_unpadded",
    "footprint_end_block_compressed",
    "footprint_end_slice_pitch",
    "footprint_end_over_pitch",
    "footprint_end_overflow",
    "name_all_verdicts",
    "check_ok",
    "check_buffer_to_buffer",
    "check_bad_subresource",
    "check_sample_mismatch",
    "check_format_mismatch",
    "check_bad_box",
    "check_source_overflow",
    "check_bad_alignment_start",
    "check_bad_alignment_box_end",
    "check_partial_multisample",
    "check_partial_depth_stencil",
    "check_dest_overflow",
    "check_bad_pitch",
    "check_bad_offset",
    "check_footprint_overflow",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in list_copy_texture.h, and the fragment must apply
# exactly this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("decode_bound",
     "if (index >= per_plane * planes) return false;",
     "if (index > per_plane * planes) return false;",
     "decode_index_at_total"),
    ("box_end_align",
     "if (use.right % tex.block_w || use.bottom % tex.block_h) return Verdict::bad_alignment;",
     "if (use.right % tex.block_w && use.bottom % tex.block_h) return Verdict::bad_alignment;",
     "check_bad_alignment_box_end"),
    ("partial_msaa",
     "return src.samples > 1 ? Verdict::partial_multisample : Verdict::partial_depth_stencil;",
     "return src.samples > 1 ? Verdict::ok : Verdict::partial_depth_stencil;",
     "check_partial_multisample"),
    ("pitch_align",
     "if (!s->row_pitch || s->row_pitch % 256) return Verdict::bad_pitch;",
     "if (!s->row_pitch || s->row_pitch % 64) return Verdict::bad_pitch;",
     "check_bad_pitch"),
    ("offset_align",
     "if (s->offset % 512) return Verdict::bad_offset;",
     "if (s->offset % 256) return Verdict::bad_offset;",
     "check_bad_offset"),
    ("slice_rows_height",
     "const std::uint64_t slice_rows = (std::uint64_t{s.height} + s.block_h - 1) / s.block_h;",
     "const std::uint64_t slice_rows = (std::uint64_t{h} + s.block_h - 1) / s.block_h;",
     "footprint_end_slice_pitch"),
    ("footprint_bound",
     "if (end > s->resource_bytes) return Verdict::footprint_overflow;",
     "if (end > s->resource_bytes + 1) return Verdict::footprint_overflow;",
     "check_footprint_overflow"),
]

MUTANT_TARGETS = tuple(f"list_copy_texture_unit_{name}_mut" for name, *_ in MUTATIONS)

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

    if len(CASES) != 27 or len(set(CASES)) != 27:
        errors.append(f"expected 27 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("if (!mips || !array_size || !planes) return false;",
                   "if (index >= per_plane * planes) return false;",
                   "if (a && b > ~std::uint64_t{0} / a) return false;",
                   "if (b > ~std::uint64_t{0} - a) return false;",
                   "if (!w || !h || !d) { end = s.offset; return End::ok; }",
                   "if (row_end > s.row_pitch) return End::over_pitch;",
                   "const std::uint64_t slice_rows = (std::uint64_t{s.height} + s.block_h - 1) / s.block_h;",
                   "if (dst.kind == Kind::placed_footprint && src.kind == Kind::placed_footprint) return Verdict::buffer_to_buffer;",
                   "if (use.left >= use.right || use.top >= use.bottom || use.front >= use.back) return Verdict::bad_box;",
                   "if (use.right > src_w || use.bottom > src_h || use.back > src.depth) return Verdict::source_overflow;",
                   "if (x % tex.block_w || use.left % tex.block_w || y % tex.block_h || use.top % tex.block_h) return Verdict::bad_alignment;",
                   "if (use.right % tex.block_w || use.bottom % tex.block_h) return Verdict::bad_alignment;",
                   "return src.samples > 1 ? Verdict::partial_multisample : Verdict::partial_depth_stencil;",
                   "if (std::uint64_t{x} + w > dst_w || std::uint64_t{y} + h > dst_h || std::uint64_t{z} + d > dst.depth)",
                   "if (!s->row_pitch || s->row_pitch % 256) return Verdict::bad_pitch;",
                   "if (s->offset % 512) return Verdict::bad_offset;",
                   "if (end > s->resource_bytes) return Verdict::footprint_overflow;",
                   'case Verdict::partial_multisample: return "partial_multisample";',
                   'case Verdict::partial_depth_stencil: return "partial_depth_stencil";'):
        if needle not in header:
            errors.append(f"src/startup_stubs/list_copy_texture.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "startup_stubs/list_copy_texture.h"', '"--case"',
                   "PASS: list_copy_texture_unit: %d/%d cases passed",
                   "decode_subresource", "checked_mul", "checked_add",
                   "footprint_end", "End::over_pitch", "End::overflow",
                   "name_all_verdicts", "decode_index_at_total",
                   "check_bad_alignment_box_end", "check_partial_multisample",
                   "check_bad_pitch", "check_bad_offset",
                   "footprint_end_slice_pitch", "check_footprint_overflow"):
        if needle not in cpp:
            errors.append(f"tests/list_copy_texture_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/list_copy_texture_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "CreateDevice", "psapi", "__int128",
                   "unistd.h", "pthread.h"):
        if banned in cpp:
            errors.append(f"tests/list_copy_texture_unit_check.cpp must stay portable, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all seven controls.
    for needle in ("add_executable(list_copy_texture_unit_check",
                   "target_compile_features(list_copy_texture_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/list_copy_texture.h",
                   "list_copy_texture_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/list_copy_texture_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"list_copy_texture_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/list_copy_texture_unit.cmake does not register test list_copy_texture_unit_{name}")
    for target in ("list_copy_texture_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/list_copy_texture_unit.cmake does not define executable {target}")
        if target != "list_copy_texture_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 7:
        errors.append(f"expected 7 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/list_copy_texture.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/list_copy_texture.h")
        if f"list_copy_texture_unit_{name}/startup_stubs/list_copy_texture.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in list_copy_texture.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"list_copy_texture_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("list_copy_texture", "decode_zero_counts",
                   "decode_index_at_total", "decode_decomposition",
                   "checked_mul_boundary", "checked_add_boundary",
                   "footprint_end_zero_dims", "footprint_end_last_row_unpadded",
                   "footprint_end_block_compressed", "footprint_end_slice_pitch",
                   "footprint_end_over_pitch", "footprint_end_overflow",
                   "name_all_verdicts", "check_ok", "check_buffer_to_buffer",
                   "check_bad_subresource", "check_sample_mismatch",
                   "check_format_mismatch", "check_bad_box",
                   "check_source_overflow", "check_bad_alignment_start",
                   "check_bad_alignment_box_end", "check_partial_multisample",
                   "check_partial_depth_stencil", "check_dest_overflow",
                   "check_bad_pitch", "check_bad_offset",
                   "check_footprint_overflow",
                   "decode_bound_mut", "box_end_align_mut", "partial_msaa_mut",
                   "pitch_align_mut", "offset_align_mut",
                   "slice_rows_height_mut", "footprint_bound_mut",
                   "ctest --preset dev --no-tests=error -R '^list_copy_texture_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/list-copy-texture-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/list-copy-texture-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/list_copy_texture_unit_meta_check.py":
        errors.append("tests/checks/python-linux/list_copy_texture_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution: the real test, then every mutant. The compiler
    # is g++ when present, cl otherwise; neither means no native run.
    cxx, kind = find_compiler()
    if cxx is None:
        print("FAIL: no C++ compiler found (neither g++ nor cl); "
              "cannot execute the list copy texture unit test", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="list_copy_texture_unit_"))
    try:
        binary = tmp / f"list_copy_texture_unit_check{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "27/27 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"list_copy_texture_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "list_copy_texture.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"list_copy_texture_unit_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [tmp / f"list_copy_texture_unit_{name}", ROOT / "src"],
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

    print(f"PASS: list_copy_texture_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
