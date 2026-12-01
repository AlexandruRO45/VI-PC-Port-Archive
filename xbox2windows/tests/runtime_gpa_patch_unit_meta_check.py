#!/usr/bin/env python3
"""Portable tests for x2w_runtime_patch (Refs #1149).

src/startup_stubs/runtime_gpa_patch.h lists which PE imports the
gaming-runtime proxy notices: GetProcAddress from any module,
QueryApiImpl only from xgameruntime.dll, on the regular import table
and (flagged delay_import) on the delay-import table, with ordinal
thunks ignored and malformed images stopping the walk. It needs no
device or loader: it is plain C++17, and the check
(tests/runtime_gpa_patch_unit_check.cpp) includes only that header.
This no-arg check (Linux CI) audits the contract and then executes
it natively with g++ -std=c++17 -Wall -Wextra -Werror: it compiles
and runs the real C++ check (all 33 cases, each also run on its own)
and compiles and runs every CMake-anchored header mutation against
its pinned control case, expecting each mutant to fail loudly
(killed). The C++ and meta-check mutation sets are 1:1: every
mutation listed here is compiled against a real C++ copy, with no
model-only mutation. Temporary directories are removed in a finally
block.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/runtime_gpa_patch_unit_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^runtime_gpa_patch_unit' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "runtime_gpa_patch.h"
CPP = ROOT / "tests" / "runtime_gpa_patch_unit_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "runtime_gpa_patch_unit.cmake"
DOC = ROOT / "docs" / "experiments" / "runtime-gpa-patch-unit.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "runtime_gpa_patch_unit.txt"

CASES = (
    "dll_exact_lower",
    "dll_mixed_case",
    "dll_upper_case",
    "dll_nullptr",
    "dll_empty",
    "dll_short_prefix",
    "dll_extra_suffix",
    "import_gpa_case_sensitive",
    "import_query_case_sensitive",
    "classify_gpa_any_dll",
    "classify_query_only_xgameruntime",
    "classify_rejects",
    "readable_null_and_zero_bytes",
    "readable_rva_beyond",
    "readable_overflow_guard",
    "readable_exact_end",
    "c_string_nul_at_last_byte",
    "c_string_unterminated",
    "layout_structs",
    "visit_regular_imports",
    "visit_delay_imports",
    "visit_ordinal_skipped",
    "visit_bad_dos_magic",
    "visit_negative_lfanew",
    "visit_bad_pe_signature",
    "visit_pe32_rejected",
    "visit_truncated_headers",
    "visit_sparse_descriptor_skipped",
    "visit_unterminated_hint_skipped",
    "visit_custom_classifier_registry",
    "visit_null_and_empty_image",
    "visit_zero_descriptor_terminates",
    "visit_import_dir_size_zero",
)

# name: (header anchor, replacement, control case). Each anchor must occur
# exactly once in runtime_gpa_patch.h, and the fragment must apply exactly
# this replacement; the meta check then kills each mutant natively.
MUTATIONS = [
    ("dll_suffix",
     "return name[sizeof(expect) - 1] == 0;",
     "return true;",
     "dll_extra_suffix"),
    ("query_gate",
     "if (dll_is_xgameruntime(dll_name) && import_is_query_api_impl(import_name)) {",
     "if ((void)dll_name, import_is_query_api_impl(import_name)) {",
     "classify_query_only_xgameruntime"),
    ("pe32_magic",
     "if (magic != 0x20B) return 0;",
     "if (magic != 0x10B) return 0;",
     "visit_regular_imports"),
    ("ordinal_skip",
     "if (oft.value & 0x8000000000000000ull) continue;",
     "if (false) continue;",
     "visit_ordinal_skipped"),
    ("delay_flag",
     "hits += visit_named_thunks(base, image_size, dll, delay->original_first_thunk, delay->first_thunk, true, classify, on_hit);",
     "hits += visit_named_thunks(base, image_size, dll, delay->original_first_thunk, delay->first_thunk, false, classify, on_hit);",
     "visit_delay_imports"),
    ("readable_range",
     "return base && bytes && rva <= image_size && bytes <= image_size - static_cast<std::size_t>(rva);",
     "return base && bytes && rva <= image_size;",
     "readable_overflow_guard"),
]

MUTANT_TARGETS = tuple(f"runtime_gpa_patch_unit_{name}_mut" for name, *_ in MUTATIONS)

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

    if len(CASES) != 33 or len(set(CASES)) != 33:
        errors.append(f"expected 33 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")

    # The header keeps the contract the C++ check relies on.
    for needle in ("enum class Kind : unsigned char { get_proc_address = 1, query_api_impl = 2, registry = 3 };",
                   'static constexpr char expect[] = "xgameruntime.dll";',
                   "return name[sizeof(expect) - 1] == 0;",
                   'std::strcmp(name, "GetProcAddress") == 0',
                   'std::strcmp(name, "QueryApiImpl") == 0',
                   "if (dll_is_xgameruntime(dll_name) && import_is_query_api_impl(import_name)) {",
                   "if (dos->e_magic != 0x5A4D) return 0;",
                   "if (dos->e_lfanew < 0) return 0;",
                   "if (magic != 0x20B) return 0;",
                   "if (oft.value & 0x8000000000000000ull) continue;",
                   "if (s[i] == 0) return true;",
                   "return base && bytes && rva <= image_size && bytes <= image_size - static_cast<std::size_t>(rva);",
                   "hits += visit_named_thunks(base, image_size, dll, delay->original_first_thunk, delay->first_thunk, true, classify, on_hit);",
                   "delay_import",
                   "visit_imports_with"):
        if needle not in header:
            errors.append(f"src/startup_stubs/runtime_gpa_patch.h lost contract line {needle!r}")

    # The C++ check covers every case, fails loudly, and stays portable.
    for needle in ('#include "startup_stubs/runtime_gpa_patch.h"', '"--case"',
                   "PASS: runtime_gpa_patch_unit: %d/%d cases passed",
                   "0x5A4D", "0x20B", "0x10B", "SIZE_MAX", "offsetof",
                   "visit_imports_with", "Kind::registry",
                   "visit_delay_imports", "visit_ordinal_skipped",
                   "visit_unterminated_hint_skipped",
                   "visit_custom_classifier_registry"):
        if needle not in cpp:
            errors.append(f"tests/runtime_gpa_patch_unit_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/runtime_gpa_patch_unit_check.cpp does not dispatch case {name!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi"):
        if banned in cpp:
            errors.append(f"tests/runtime_gpa_patch_unit_check.cpp must stay portable, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all six controls.
    for needle in ("add_executable(runtime_gpa_patch_unit_check",
                   "target_compile_features(runtime_gpa_patch_unit_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/runtime_gpa_patch.h",
                   "runtime_gpa_patch_unit_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/runtime_gpa_patch_unit.cmake is missing {needle!r}")
    for name in list(CASES) + ["all"]:
        if f"runtime_gpa_patch_unit_{name}" not in fragment:
            errors.append(f"tests/cmake/runtime_gpa_patch_unit.cmake does not register test runtime_gpa_patch_unit_{name}")
    for target in ("runtime_gpa_patch_unit_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/runtime_gpa_patch_unit.cmake does not define executable {target}")
        if target != "runtime_gpa_patch_unit_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    for name, *_ in MUTATIONS:
        if "startup_stubs/runtime_gpa_patch.h" not in fragment:
            errors.append("mutant header copies must live under startup_stubs/runtime_gpa_patch.h")
        if f"runtime_gpa_patch_unit_{name}/startup_stubs/runtime_gpa_patch.h" not in fragment:
            errors.append(f"fragment does not write the {name} mutant header copy")

    # Each mutation is a single anchored edit, wired to its control case.
    flat = re.sub(r"\s+", " ", fragment)
    for name, anchor, replacement, control in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in runtime_gpa_patch.h, expected exactly once")
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"runtime_gpa_patch_unit_{name}_mut"
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("runtime_gpa_patch", "dll_mixed_case", "dll_extra_suffix",
                   "classify_query_only_xgameruntime",
                   "readable_overflow_guard", "c_string_unterminated",
                   "layout_structs", "visit_regular_imports",
                   "visit_delay_imports", "visit_ordinal_skipped",
                   "visit_sparse_descriptor_skipped",
                   "visit_unterminated_hint_skipped",
                   "visit_custom_classifier_registry",
                   "dll_suffix_mut", "query_gate_mut", "pe32_magic_mut",
                   "ordinal_skip_mut", "delay_flag_mut",
                   "readable_range_mut",
                   "ctest --preset dev --no-tests=error -R '^runtime_gpa_patch_unit'"):
        if needle not in doc:
            errors.append(f"docs/experiments/runtime-gpa-patch-unit.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/runtime-gpa-patch-unit.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/runtime_gpa_patch_unit_meta_check.py":
        errors.append("tests/checks/python-linux/runtime_gpa_patch_unit.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Native execution with g++: the real test, then every mutant.
    # The temporary directory is removed in the finally block below.
    cxx = shutil.which("g++")
    if cxx is None:
        print("FAIL: g++ not found; cannot execute the runtime gpa patch unit test on Linux", file=sys.stderr)
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="runtime_gpa_patch_unit_"))
    try:
        binary = tmp / "runtime_gpa_patch_unit_check"
        error = compile_check(cxx, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "33/33 cases passed" not in result.stdout:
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
            mut_dir = tmp / f"runtime_gpa_patch_unit_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "runtime_gpa_patch.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"runtime_gpa_patch_unit_{name}_mut"
            error = compile_check(cxx, [tmp / f"runtime_gpa_patch_unit_{name}", ROOT / "src"], mut_binary)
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

    print(f"PASS: runtime_gpa_patch_unit: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed (g++)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
