#!/usr/bin/env python3
"""Mutation tests for the compute builder gate fixture (Refs #1149).

src/startup_stubs/compute_builder_gate.h is the opt-in
all-or-none gate for the console BVH builder's compute
pipeline set: is_compute_builder_module matches the
basename of a module path against XboxBvhBuilder.dll
case-insensitively across either slash, and
BuilderGateState tracks the all-or-none set of builder
pipelines (at most 64) and decides whether a builder
Dispatch is allowed, refused for a missing desktop
pipeline, or refused because a creation failure latched
the builder off. It needs no device or loader: it is
plain C++17, and the fixture
(tests/startup_compute_builder_gate_check.cpp) includes
only that header, through the `src` include directory, so
a mutated copy placed earlier on the include path replaces
it. This no-arg check (Linux CI) audits the contract and
then executes the fixture natively with g++ -std=c++17
-Wall -Wextra -Wpedantic -Werror (on a host without g++
the check tries cl (MSVC) instead): it compiles and runs
the real C++ fixture (132 cases) and compiles and runs
every CMake-anchored header mutation against the whole
fixture, expecting each mutant to fail loudly (killed).
The C++ and meta-check mutation sets are 1:1: every
mutation listed here is compiled against a real C++ copy,
with no model-only mutation. Temporary directories are
removed in a finally block.

The duplicate compute_builder_gate_unit suite this change
replaces (PR #3871 review) stays removed: the fixture
above is the single suite, so the five duplicate files
must not come back.

Run the Linux checks with:

./out/pe-env/bin/python -B tests/startup_compute_builder_gate_meta_check.py
./out/pe-env/bin/python -B tests/form_coverage_check.py
./out/pe-env/bin/python -B tests/docs_links_check.py
./out/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^startup_compute_builder_gate' -V
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "compute_builder_gate.h"
CPP = ROOT / "tests" / "startup_compute_builder_gate_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "startup_compute_builder_gate.cmake"
DOC = ROOT / "docs" / "experiments" / "startup-compute-builder-gate-mutation-controls.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "startup_compute_builder_gate.txt"

EXPECTED_CASES = 132

# The five duplicate compute_builder_gate_unit files removed
# by the PR #3871 review fix; the fixture above is the single
# suite and they must not come back.
REMOVED_DUPLICATES = (
    ROOT / "docs" / "experiments" / "compute-builder-gate-unit.md",
    ROOT / "tests" / "checks" / "python-linux" / "compute_builder_gate_unit.txt",
    ROOT / "tests" / "cmake" / "compute_builder_gate_unit.cmake",
    ROOT / "tests" / "compute_builder_gate_unit_check.cpp",
    ROOT / "tests" / "compute_builder_gate_unit_meta_check.py",
)

# name: (header anchor, replacement). Each anchor must occur
# exactly once in compute_builder_gate.h, and the fragment
# must apply exactly this replacement; the meta check then kills
# each mutant natively by running the whole fixture against it.
MUTATIONS = [
    ("module_size_guard",
     "if (base.size() != expected_size) return false;",
     "if (base.size() < expected_size) return false;"),
    ("module_case_fold",
     "if (got >= L'A' && got <= L'Z') got = static_cast<wchar_t>(got - L'A' + L'a');",
     "if (got >= L'A' && got <= L'Z') (void)got;"),
    ("toggle_decrement",
     "else --with_pso_;",
     "else (void)0;"),
    ("capacity_latch",
     'note_failed("builder pipeline table is full");',
     "(void)0;"),
    ("note_pso_real",
     "entries_[i].real = true;",
     "entries_[i].real = false;"),
    ("decide_allow",
     "if (tracked_ && with_pso_ == tracked_) return BuilderGateDecision::allow;",
     "if (tracked_) return BuilderGateDecision::allow;"),
]

MUTANT_TARGETS = tuple(f"startup_compute_builder_gate_{name}_mut" for name, *_ in MUTATIONS)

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
                          "tests/startup_compute_builder_gate_check.cpp is the single suite")

    # The header keeps the contract the fixture relies on.
    for needle in ("if (base.size() != expected_size) return false;",
                   "if (got >= L'A' && got <= L'Z') got = static_cast<wchar_t>(got - L'A' + L'a');",
                   "if (!enabled_ || !builder || !pipeline) return true;",
                   "if (entries_[i].real != real) {",
                   "if (real) ++with_pso_;",
                   "else --with_pso_;",
                   "if (tracked_ == max_pipelines) {",
                   'note_failed("builder pipeline table is full");',
                   "entries_[i].real = true;",
                   "return index < tracked_ && !entries_[index].real ? entries_[index].pipeline : nullptr;",
                   "if (!enabled_ || !builder_dispatch) return BuilderGateDecision::unchanged;",
                   "if (off_) return BuilderGateDecision::refuse_off;",
                   "if (tracked_ && with_pso_ == tracked_) return BuilderGateDecision::allow;",
                   "return BuilderGateDecision::refuse_missing;",
                   "void note_refusal() noexcept { ++refusals_; }",
                   'case BuilderGateDecision::refuse_missing: return "not every builder pipeline has a desktop pipeline";',
                   'case BuilderGateDecision::refuse_off: return "the builder is off for the rest of the run";',
                   'return "unknown";'):
        if needle not in header:
            errors.append(f"src/startup_stubs/compute_builder_gate.h lost contract line {needle!r}")

    # The fixture includes the header through the src include
    # directory, keeps the earlier assertions, adds the
    # non-overlapping pins the duplicate suite had, and fails
    # loudly: every mismatch prints a FAIL line and the run
    # exits non-zero.
    for needle in ('#include "startup_stubs/compute_builder_gate.h"',
                   "FAIL %s",
                   "startup_compute_builder_gate: %d case(s), %d failure(s)",
                   "mixed-slash path", "UNC path", "too-short name",
                   "default-constructed view has no basename",
                   "toggling back to missing drops the PSO count",
                   "toggling back to real restores the PSO count",
                   "note_pso of an already-real pipeline is a no-op",
                   "the first entry is missing", "the real entry is not missing",
                   "the third entry is missing", "index == tracked is past the table",
                   "an out-of-range index is not missing",
                   "the filled first entry is no longer missing",
                   "the third entry is still missing",
                   "invalid decision reason",
                   "not every builder pipeline has a desktop pipeline",
                   "the builder is off for the rest of the run",
                   "builder_gate_reason", "missing_at", "note_pso"):
        if needle not in cpp:
            errors.append(f"tests/startup_compute_builder_gate_check.cpp is missing {needle!r}")
    for banned in ("windows.h", "d3d12", "D3D12", "CreateDevice", "psapi",
                   "std::filesystem", "tmpfile", "fopen"):
        if banned in cpp:
            errors.append(f"tests/startup_compute_builder_gate_check.cpp must stay portable and in-memory, found {banned!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ fixture"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment keeps the existing targets intact and
    # registers all six controls against the reused fixture.
    for needle in ("add_executable(startup_compute_builder_gate_check",
                   "target_compile_features(startup_compute_builder_gate_check PRIVATE cxx_std_17)",
                   "add_test(NAME startup_compute_builder_gate COMMAND startup_compute_builder_gate_check)",
                   "add_library(startup_builder_module SHARED tests/startup_builder_module.cpp)",
                   "add_executable(startup_compute_builder_gate_runtime tests/startup_compute_builder_gate_runtime.cpp)",
                   "add_test(NAME startup_compute_builder_gate_request_warp",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/compute_builder_gate.h",
                   "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/startup_compute_builder_gate.cmake is missing {needle!r}")
    for target in MUTANT_TARGETS:
        if f"add_executable({target} tests/startup_compute_builder_gate_check.cpp)" not in fragment:
            errors.append(f"tests/cmake/startup_compute_builder_gate.cmake does not define executable {target} from the fixture")
        if f"target_compile_features({target} PRIVATE cxx_std_17)" not in fragment:
            errors.append(f"tests/cmake/startup_compute_builder_gate.cmake does not build {target} as C++17")
        if "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
        if f"startup_compute_builder_gate_{target[len('startup_compute_builder_gate_'):-len('_mut')]}/startup_stubs/compute_builder_gate.h" not in fragment:
            errors.append(f"fragment does not write the mutant header copy for {target}")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 6:
        errors.append(f"expected 6 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")
    flat = re.sub(r"\s+", " ", fragment)
    for target in MUTANT_TARGETS:
        if f"add_test(NAME {target} COMMAND {target})" not in flat:
            errors.append(f"tests/cmake/startup_compute_builder_gate.cmake does not register test {target} with no arguments")

    # Each mutation is a single anchored edit, wired to its control.
    # CMake escapes the quotes inside an anchor, so unescape them
    # before comparing with the plain header text.
    flat = re.sub(r"\s+", " ", fragment).replace('\\"', '"')
    for name, anchor, replacement in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in compute_builder_gate.h, expected exactly once")
        call = re.sub(r"\s+", " ", f'string(REPLACE "{anchor}" "{replacement}"')
        if call not in flat:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")

    # The note documents the reuse, the added assertions, the
    # controls, and the Windows run.
    for needle in ("startup_compute_builder_gate", "compute_builder_gate_unit",
                   "mixed-slash", "UNC", "missing_at", "builder_gate_reason",
                   "startup_compute_builder_gate_module_size_guard_mut",
                   "startup_compute_builder_gate_module_case_fold_mut",
                   "startup_compute_builder_gate_toggle_decrement_mut",
                   "startup_compute_builder_gate_capacity_latch_mut",
                   "startup_compute_builder_gate_note_pso_real_mut",
                   "startup_compute_builder_gate_decide_allow_mut",
                   "ctest --preset dev --no-tests=error -R '^startup_compute_builder_gate'"):
        if needle not in doc:
            errors.append(f"docs/experiments/startup-compute-builder-gate-mutation-controls.md is missing {needle!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/startup_compute_builder_gate_meta_check.py":
        errors.append("tests/checks/python-linux/startup_compute_builder_gate.txt must list exactly this check")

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
              "cannot execute the compute builder gate fixture", file=sys.stderr)
        return 1
    suffix = ".exe" if kind == "cl" else ""
    tmp = Path(tempfile.mkdtemp(prefix="startup_compute_builder_gate_"))
    try:
        binary = tmp / f"startup_compute_builder_gate_check{suffix}"
        error = compile_check(cxx, kind, [ROOT / "src"], binary)
        if error is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
        match = re.search(r"startup_compute_builder_gate: (\d+) case\(s\), 0 failure\(s\)", result.stdout)
        if result.returncode != 0 or match is None or int(match.group(1)) != EXPECTED_CASES:
            print(f"FAIL: real fixture failed (rc={result.returncode}):\n{result.stdout}{result.stderr}",
                  file=sys.stderr)
            return 1

        killed = 0
        for name, anchor, replacement in MUTATIONS:
            mutated = header.replace(anchor, replacement, 1)
            if mutated == header:
                print(f"FAIL: mutation {name}: anchor {anchor!r} did not change the header", file=sys.stderr)
                return 1
            mut_dir = tmp / f"startup_compute_builder_gate_{name}" / "startup_stubs"
            mut_dir.mkdir(parents=True)
            (mut_dir / "compute_builder_gate.h").write_text(mutated, encoding="utf-8")
            mut_binary = tmp / f"startup_compute_builder_gate_{name}_mut{suffix}"
            error = compile_check(cxx, kind, [tmp / f"startup_compute_builder_gate_{name}", ROOT / "src"], mut_binary)
            if error is not None:
                print(f"FAIL: {error}", file=sys.stderr)
                return 1
            result = subprocess.run([str(mut_binary)], capture_output=True, text=True, timeout=60)
            # A mutant is killed only by a loud non-zero exit: it
            # must return non-zero and print a FAIL line. The
            # fixture prints FAIL lines to stdout.
            if result.returncode == 0 or "FAIL" not in result.stdout + result.stderr:
                print(f"FAIL: mutation {name} survived: the fixture returned "
                      f"{result.returncode}:\n{result.stdout}{result.stderr}", file=sys.stderr)
                return 1
            killed += 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"PASS: startup_compute_builder_gate: {EXPECTED_CASES} cases, {killed}/{len(MUTATIONS)} mutations killed ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
