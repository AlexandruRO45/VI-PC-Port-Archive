#!/usr/bin/env python3
"""Unit, refusal, and mutation tests for x2w::read_guest_shader_container,
x2w::native_shader_identifier, GuestShaderStage::physical_user_sgpr and
GuestShaderStage::full_precision_code (Refs #1149).

src/guest_shader_container.cpp parses a DXBC container holding
Xbox DXIL/XDAT, XBCH and FSSM native stages: HASH identifiers,
PSV0 mesh thread counts, ISGN/ISG1/OSGN/OSG1 signatures, tag-13
XDAT chunks, zlib-inflated FSSM bodies with eight stage slots,
resource and input arrays, graphics I/O, and pixel export
patching. Unlike the D3D12 checks, this one is portable C++17
(tests/guest_shader_container_check.cpp plus
src/guest_shader_container.cpp only; the zlib streams are
encoded as stored blocks with an Adler-32 trailer directly in
C++), so this no-arg check (Linux CI) does more than audit the
contract: it compiles and runs the real C++ check with
g++ -std=c++17, and it compiles each of the five CMake mutation
copies the same way and runs its control case, which must fail.
All temporary directories are removed in a finally block, and
every failure pins its exact error string.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/guest_shader_container_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^guest_shader_container' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "guest_shader_container.cpp"
CPP = ROOT / "tests" / "guest_shader_container_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "guest_shader_container.cmake"
DOC = ROOT / "docs" / "experiments" / "guest-shader-container.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "guest_shader_container.txt"

# name: ("ok",) for a valid case, ("err", exact refusal) for a
# refusal case. The C++ check pins the exact parsed fields for
# the valid cases and the exact message for the refusals.
CASES = {
    "valid_identifier_basic": ("ok",),
    "valid_identifier_short": ("ok",),
    "valid_identifier_bad_first_half": ("ok",),
    "valid_identifier_bad_second_half": ("ok",),
    "valid_identifier_bad_operands_bit": ("ok",),
    "valid_sgpr_merged": ("ok",),
    "valid_sgpr_direct": ("ok",),
    "valid_full_precision_patched": ("ok",),
    "valid_full_precision_no_exports": ("ok",),
    "valid_vs_basic": ("ok",),
    "valid_ps_basic": ("ok",),
    "valid_ms_stride_mesh_threads": ("ok",),
    "valid_ms_stride_max_vertices": ("ok",),
    "valid_ms_stride_max_primitives": ("ok",),
    "valid_ms_threads_fallback": ("ok",),
    "valid_cs_basic": ("ok",),
    "valid_graphics_stages": ("ok",),
    "valid_empty_slots": ("ok",),
    "valid_hash_wrong_size_ignored": ("ok",),
    "valid_psv0_small_ignored": ("ok",),
    "valid_xdat_tag_filter": ("ok",),
    "valid_signature_isg1": ("ok",),
    "valid_signature_osgn": ("ok",),
    "valid_signature_empty": ("ok",),
    "valid_hash_same_twice": ("ok",),
    "valid_ps_export_skip_max": ("ok",),
    "valid_ps_export_adjacent": ("ok",),
    "valid_resource_arrays": ("ok",),
    "valid_vs_attributes": ("ok",),
    "valid_ps_attributes": ("ok",),
    "valid_wave32_clear": ("ok",),
    "valid_vgprs_masked": ("ok",),
    "valid_multiple_dxil_parts": ("ok",),
    "valid_ps_patch_zero_words": ("ok",),
    "refuse_dxbc_bad_magic": ("err", "invalid DXBC length"),
    "refuse_dxbc_size_mismatch": ("err", "invalid DXBC length"),
    "refuse_dxbc_empty": ("err", "shader record outside its parent"),
    "refuse_dxbc_part_count": ("err", "invalid DXBC part count"),
    "refuse_part_offset_outside": ("err", "shader record outside its parent"),
    "refuse_conflicting_identifiers": ("err", "conflicting shader identifiers"),
    "refuse_signature_count": ("err", "invalid signature element count"),
    "refuse_signature_stream": ("err", "unsupported signature stream"),
    "refuse_signature_name_empty": ("err", "invalid shader semantic name"),
    "refuse_signature_name_no_nul": ("err", "invalid shader semantic name"),
    "refuse_signature_rows_outside": ("err", "shader record outside its parent"),
    "refuse_xdat_count": ("err", "invalid XDAT entry count"),
    "refuse_xdat_chunk_outside": ("err", "shader record outside its parent"),
    "refuse_xbch_version": ("err", "unsupported native blob version"),
    "refuse_xbch_magic": ("err", "unsupported native blob version"),
    "refuse_stage_size_small": ("err", "native stage size out of range"),
    "refuse_stage_size_large": ("err", "native stage size out of range"),
    "refuse_stage_size_cumulative": ("err", "native stage size out of range"),
    "refuse_inflation_bad_checksum": ("err", "native stage inflation failed"),
    "refuse_inflation_empty_payload": ("err", "native stage inflation failed"),
    "refuse_fssm_magic": ("err", "invalid FSSM header"),
    "refuse_fssm_version": ("err", "invalid FSSM header"),
    "refuse_fssm_size_field": ("err", "invalid FSSM header"),
    "refuse_fssm_layout": ("err", "unknown FSSM slot layout"),
    "refuse_slot_record_outside": ("err", "shader record outside its parent"),
    "refuse_register_count": ("err", "invalid native register count"),
    "refuse_code_too_large": ("err", "native instruction stream too large"),
    "refuse_code_empty": ("err", "invalid native code size"),
    "refuse_code_unaligned": ("err", "invalid native code size"),
    "refuse_resource_layout": ("err", "native resource layout too large"),
    "refuse_resource_entries_outside": ("err", "shader record outside its parent"),
    "refuse_attributes_too_many": ("err", "too many native shader attributes"),
    "refuse_pixel_patch_size": ("err", "invalid pixel export patch size"),
    "refuse_pixel_patch_overlap": ("err", "overlapping pixel export patches"),
    "refuse_pixel_patch_code_outside": ("err", "shader record outside its parent"),
}

# name: (source anchor, replacement, control case). Each anchor
# must occur exactly once in guest_shader_container.cpp, and the
# fragment must apply exactly this replacement.
MUTATIONS = [
    ("sgpr_offset",
     "return logical + 8;", "return logical + 7;",
     "valid_sgpr_merged"),
    ("identifier_offset",
     "std::memcpy(parsed.data(), data.data() + 4, parsed.size());",
     "std::memcpy(parsed.data(), data.data() + 5, parsed.size());",
     "valid_vs_basic"),
    ("mesh_stride",
     "std::max({*mesh_threads, stage.max_vertices, stage.max_primitives})",
     "std::min({*mesh_threads, stage.max_vertices, stage.max_primitives})",
     "valid_ms_stride_mesh_threads"),
    ("xdat_tag",
     "if (u32(row, 0) == 13)", "if (u32(row, 0) == 12)",
     "valid_xdat_tag_filter"),
    ("fssm_layout",
     "if (u64(body, 0) != 6)", "if (u64(body, 0) != 5)",
     "valid_ps_basic"),
]

CMAKE_MUTATIONS = MUTATIONS

MUTANT_TARGETS = (
    "guest_shader_container_sgpr_offset_mut",
    "guest_shader_container_identifier_offset_mut",
    "guest_shader_container_mesh_stride_mut",
    "guest_shader_container_xdat_tag_mut",
    "guest_shader_container_fssm_layout_mut",
)

# Built from fragments so no drive-letter or Unix home path literal appears
# in this file.
_USER_PATH = re.compile("".join(
    (r"[A-Za-z]:", r"[/\\]", "Us", "ers", r"[/\\]", "|", "/", "ho", "me", r"/")))


def run_cpp(binary, args):
    return subprocess.run([str(binary), *args], capture_output=True,
                          text=True, timeout=120)


def main():
    errors = []
    source = SOURCE.read_text(encoding="utf-8")
    cpp = CPP.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    if len(CASES) != 69 or len(set(CASES)) != 69:
        errors.append(f"expected 69 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")
    if len([name for name, expected in CASES.items() if expected[0] == "ok"]) != 34:
        errors.append("expected 34 valid cases")
    if len([name for name, expected in CASES.items() if expected[0] == "err"]) != 35:
        errors.append("expected 35 refusal cases")

    # The source keeps the contract the C++ check relies on.
    for needle in ("invalid DXBC length", "invalid DXBC part count",
                   "shader record outside its parent",
                   "conflicting shader identifiers",
                   "invalid signature element count",
                   "unsupported signature stream",
                   "invalid shader semantic name",
                   "invalid XDAT entry count",
                   "unsupported native blob version",
                   "native stage size out of range",
                   "native stage inflation failed",
                   "invalid FSSM header", "unknown FSSM slot layout",
                   "invalid native register count",
                   "native instruction stream too large",
                   "invalid native code size",
                   "native resource layout too large",
                   "too many native shader attributes",
                   "invalid pixel export patch size",
                   "overlapping pixel export patches",
                   "return logical + 8;",
                   "std::memcpy(parsed.data(), data.data() + 4, parsed.size());",
                   "std::max({*mesh_threads, stage.max_vertices, stage.max_primitives})",
                   "if (u32(row, 0) == 13)",
                   "if (u64(body, 0) != 6)",
                   "0xd580", "0x03fe0100", "0x101", "0xdeadbeefdeadbeef",
                   '"DXBC"', '"XBCH"', '"FSSM"', '"XDAT"',
                   "size > 16u << 20", "total + size > 64u << 20",
                   "count > 4096", "count > 128", "count > 65536",
                   "words > 10", "stage.vgprs > 256"):
        if needle not in source:
            errors.append(f"src/guest_shader_container.cpp lost contract line {needle!r}")

    # The C++ check calls the entry points directly and fails
    # loudly, pinning exact parsed fields for valid cases and
    # exact messages for refusals.
    for needle in ('#include "guest_shader_container.h"',
                   "read_guest_shader_container(",
                   "native_shader_identifier(",
                   "physical_user_sgpr(", "full_precision_code(",
                   "FAIL: %s:", "zlib_stored", "adler32",
                   "0xdeadbeefdeadbeef", "0xd5806677", "0x03ff695a",
                   "PASS: guest_shader_container: %u/%u cases passed",
                   "usage: guest_shader_container_check [<case>]",
                   "invalid DXBC length", "invalid DXBC part count",
                   "shader record outside its parent",
                   "conflicting shader identifiers",
                   "invalid signature element count",
                   "unsupported signature stream",
                   "invalid shader semantic name",
                   "invalid XDAT entry count",
                   "unsupported native blob version",
                   "native stage size out of range",
                   "native stage inflation failed",
                   "invalid FSSM header", "unknown FSSM slot layout",
                   "invalid native register count",
                   "native instruction stream too large",
                   "invalid native code size",
                   "native resource layout too large",
                   "too many native shader attributes",
                   "invalid pixel export patch size",
                   "overlapping pixel export patches"):
        if needle not in cpp:
            errors.append(f"tests/guest_shader_container_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/guest_shader_container_check.cpp does not dispatch case {name!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if _USER_PATH.search(text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all five controls.
    for needle in ("add_executable(guest_shader_container_check",
                   "src/guest_shader_container.cpp",
                   "target_compile_features(guest_shader_container_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/guest_shader_container.cpp",
                   "guest_shader_container_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/guest_shader_container.cmake is missing {needle!r}")
    if "target_link_libraries(guest_shader_container_check" in fragment:
        errors.append("tests/cmake/guest_shader_container.cmake must not link a Windows library: the check is portable")
    for name in list(CASES) + ["all"]:
        if f"guest_shader_container_{name}" not in fragment:
            errors.append(f"tests/cmake/guest_shader_container.cmake does not register test guest_shader_container_{name}")
    for target in ("guest_shader_container_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/guest_shader_container.cmake does not define executable {target}")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control in MUTATIONS:
        if source.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {source.count(anchor)} times in guest_shader_container.cpp, expected exactly once")
    for name, anchor, replacement, control in CMAKE_MUTATIONS:
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"guest_shader_container_{name}_mut"
        flat = re.sub(r"\s+", " ", fragment)
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("read_guest_shader_container", "native_shader_identifier",
                   "physical_user_sgpr", "full_precision_code",
                   "sgpr_offset_mut", "identifier_offset_mut", "mesh_stride_mut",
                   "xdat_tag_mut", "fssm_layout_mut",
                   "ctest --preset dev --no-tests=error -R '^guest_shader_container'"):
        if needle not in doc:
            errors.append(f"docs/experiments/guest-shader-container.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/guest-shader-container.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/guest_shader_container_meta_check.py":
        errors.append("tests/checks/python-linux/guest_shader_container.txt must list exactly this check")

    # Real C++ check: compile and run it with g++ on Linux, then
    # run the real C++ mutation audit: each CMake mutant must
    # fail its control case when compiled with g++.
    compiler = shutil.which("g++")
    if compiler is None:
        errors.append("g++ is not available to compile the real C++ check")
    else:
        tmp = tempfile.mkdtemp(prefix="guest_shader_container_")
        try:
            binary = Path(tmp) / "guest_shader_container_check"
            built = subprocess.run(
                [compiler, "-std=c++17", f"-I{ROOT / 'src'}", "-Wall", "-Wextra",
                 "-o", str(binary), str(CPP), str(SOURCE)],
                capture_output=True, text=True, timeout=180)
            if built.returncode != 0 or not binary.exists():
                errors.append(f"real C++ check failed to compile: {built.stderr.strip()}")
            else:
                if "guest_shader_container_check.cpp" in built.stderr:
                    errors.append(f"real C++ check has warnings in the check file: {built.stderr.strip()}")
                ran = run_cpp(binary, [])
                if ran.returncode != 0 or "PASS: guest_shader_container: 69/69 cases passed" not in ran.stdout:
                    errors.append(f"real C++ check failed: rc={ran.returncode} stdout={ran.stdout!r} stderr={ran.stderr!r}")

                killed = 0
                for name, anchor, replacement, control in CMAKE_MUTATIONS:
                    mutated = source.replace(anchor, replacement)
                    if mutated == source or source.count(anchor) != 1:
                        errors.append(f"real C++ mutation {name}: anchor replacement did not apply exactly once")
                        continue
                    mutated_path = Path(tmp) / f"guest_shader_container_{name}.cpp"
                    mutated_path.write_text(mutated, encoding="utf-8")
                    mutant_binary = Path(tmp) / f"guest_shader_container_{name}_mut"
                    mutant_built = subprocess.run(
                        [compiler, "-std=c++17", f"-I{ROOT / 'src'}", "-o", str(mutant_binary),
                         str(CPP), str(mutated_path)],
                        capture_output=True, text=True, timeout=180)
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
    print(f"PASS: guest shader container: {len(CASES)} cases, 5/5 real C++ mutations killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
