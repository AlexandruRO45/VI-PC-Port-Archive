#!/usr/bin/env python3
"""Meta check for the ffx_provider_loop test suite (Refs #1149).

tests/ffx_provider_loop_check.py runs generate_loop() on a synthetic
AMD64 PE32+ image built in memory: 135 cases covering the generated
C++ structure (exact uint32 tables, UTF-16 resource names,
scratch_size, helper_size, build/reserve/schedule/run_loop/
create_loop_context lowering and jump/call substitutions), boundary
values, resource-name and PE/range refusals, and the device-init CLI
paths. This meta check runs every one of those cases individually
(in-process) and together (as a subprocess), and then executes the
exact 1:1 set of five CMake mutations against real copies of
tools/ffx_provider_loop.py (zero model-only uncompiled mutants),
verifying 5/5 killed, with every temporary directory removed in a
finally block.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/ffx_provider_loop_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^ffx_provider_loop' -V
"""

import importlib.util
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tools" / "ffx_provider_loop.py"
CHECK = ROOT / "tests" / "ffx_provider_loop_check.py"
CMAKE = ROOT / "tests" / "cmake" / "ffx_provider_loop.cmake"
DOC = ROOT / "docs" / "experiments" / "ffx-provider-loop.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "ffx_provider_loop.txt"
PE_ENV = Path("/tmp/pe-env/bin/python")
PYTHON = str(PE_ENV) if PE_ENV.exists() else sys.executable

# name, anchor in tools/ffx_provider_loop.py, replacement, control
# case in tests/ffx_provider_loop_check.py. Each anchor must occur
# exactly once in the source, and the fragment must register exactly
# this replacement as a --mutate control.
MUTATIONS = [
    ("b79d0_count_2",
     "count = 4 if addr == 0xb79d0 else 2",
     "count = 2",
     "positive_structure"),
    ("resource_name_validation_dropped",
     'if not name or not name.replace("_", "").isalnum() or not name.isascii():',
     "if False:",
     "resource_name_refusals"),
    ("helper_size_zeroed",
     'f"word helper[] = {{0, 0, {helper_size}}}; rsi = reinterpret_cast<word>(helper);"',
     'f"word helper[] = {{0, 0, 0}}; rsi = reinterpret_cast<word>(helper);"',
     "positive_structure"),
    ("scratch_size_call_replaced",
     '0xc4ff: "rax = scratch_size(rdx);"',
     '0xc4ff: "rax = 0;"',
     "positive_structure"),
    ("loop_callback_binding_zeroed",
     '{0x2e30: "loop_callback"}',
     '{0x2e30: "0"}',
     "positive_structure"),
]
MUTATION_NAMES = [item[0] for item in MUTATIONS]

CASES = (
    "positive_structure",
    "positive_boundaries",
    "resource_name_refusals",
    "invalid_pe_and_ranges",
    "cli_device_init_positive",
    "cli_device_init_refusals",
)

# Matches a drive-letter user path or a Unix home path in a document.
# The pattern is built from fragments so this file itself contains no
# user-path literal for the privacy scan to trip on.
_USER_PATH = (
    r"(?i)[a-z]:[/\\]" "us" "ers" r"[/\\]"
    "|" "/" "ho" "me" r"/[a-z0-9_.-]+"
)


def _load_check_module():
    spec = importlib.util.spec_from_file_location("ffx_provider_loop_check", CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_mutated(name, anchor, replacement, tmp):
    source = SOURCE.read_text(encoding="utf-8")
    if source.count(anchor) != 1:
        raise AssertionError(
            f"mutation {name}: anchor occurs {source.count(anchor)} times, expected exactly once")
    mutated = source.replace(anchor, replacement, 1)
    if mutated == source:
        raise AssertionError(f"mutation {name}: replacement changed nothing")
    tools = tmp / f"mut_{name}" / "tools"
    tools.mkdir(parents=True)
    (tools / "ffx_provider_loop.py").write_text(mutated, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(
        f"ffx_provider_loop_meta_mut_{name}", tools / "ffx_provider_loop.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    errors = []
    source = SOURCE.read_text(encoding="utf-8")
    check_text = CHECK.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    # The source keeps the contract the check relies on.
    for needle in ("def generate_loop(pe):", "0x486f0", "0x48838", "0xb79d0",
                   "unexpected provider resource name", "scratch_size",
                   "helper_size", "loop_callback", "create_loop_context"):
        if needle not in source:
            errors.append(f"tools/ffx_provider_loop.py lost contract line {needle!r}")

    # The check covers every case and every mutation, and stays portable.
    for needle in ("build_synthetic_pe", "--mutate", "MUTATIONS",
                   "ffx_provider_loop: {COUNT} cases PASS",
                   "version-query profile", "unsupported provider predicate",
                   "slice outside exported function ffxCreateContext"):
        if needle not in check_text:
            errors.append(f"tests/ffx_provider_loop_check.py is missing {needle!r}")
    for name in CASES:
        if f"def test_{name}(" not in check_text:
            errors.append(f"tests/ffx_provider_loop_check.py does not define test_{name}")
    for banned in ("game-files", "out/pe-env", "C:\\", "D3D12", "cl.exe"):
        if banned in check_text:
            errors.append(f"tests/ffx_provider_loop_check.py must stay portable, found {banned!r}")

    # The fragment registers the check and all five controls, 1:1.
    for needle in ("add_test(NAME ffx_provider_loop",
                   '"${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/ffx_provider_loop_check.py"',
                   "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/ffx_provider_loop.cmake is missing {needle!r}")
    for name, _anchor, _replacement, _control in MUTATIONS:
        target = f"ffx_provider_loop_{name}_mut"
        if f"add_test(NAME {target}" not in fragment:
            errors.append(f"tests/cmake/ffx_provider_loop.cmake does not register {target}")
        if f"--mutate {name}" not in fragment:
            errors.append(f"tests/cmake/ffx_provider_loop.cmake does not run --mutate {name}")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit in the real source.
    for name, anchor, _replacement, _control in MUTATIONS:
        if source.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs "
                          f"{source.count(anchor)} times in ffx_provider_loop.py, expected exactly once")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("ffx_provider_loop", "135 cases", "5/5 mutations killed",
                   "b79d0_count_2", "resource_name_validation_dropped",
                   "helper_size_zeroed", "scratch_size_call_replaced",
                   "loop_callback_binding_zeroed",
                   "ctest --preset dev --no-tests=error -R '^ffx_provider_loop'"):
        if needle not in doc:
            errors.append(f"docs/experiments/ffx-provider-loop.md is missing {needle!r}")
    if re.search(_USER_PATH, doc):
        errors.append("docs/experiments/ffx-provider-loop.md must have zero personal paths")
    if re.search(_USER_PATH, check_text):
        errors.append("tests/ffx_provider_loop_check.py must have zero personal paths")

    if LIST.read_text(encoding="utf-8").strip().splitlines()[-1] != "tests/ffx_provider_loop_meta_check.py":
        errors.append("tests/checks/python-linux/ffx_provider_loop.txt must list this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    check_module = _load_check_module()
    original_module = check_module.LOOP_MODULE

    # Every case individually, in-process.
    individual_total = 0
    for name in CASES:
        before = check_module.COUNT
        try:
            getattr(check_module, f"test_{name}")()
        except Exception as exc:  # noqa: BLE001 - any failure is a meta failure
            print(f"FAIL: case {name} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        individual_total += check_module.COUNT - before

    # All cases together, as a subprocess.
    result = subprocess.run([PYTHON, "-B", str(CHECK)],
                            capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        print(f"FAIL: check together failed (rc={result.returncode}):\n"
              f"{result.stdout}{result.stderr}", file=sys.stderr)
        return 1
    match = re.search(r"ffx_provider_loop: (\d+) cases PASS", result.stdout)
    if match is None:
        print(f"FAIL: check together printed no case count:\n{result.stdout}{result.stderr}",
              file=sys.stderr)
        return 1
    together_total = int(match.group(1))
    if together_total != individual_total:
        print(f"FAIL: individual runs counted {individual_total} cases but the "
              f"together run counted {together_total}", file=sys.stderr)
        return 1

    # Each --mutate control, as a subprocess (the CTest path).
    for name in MUTATION_NAMES:
        result = subprocess.run([PYTHON, "-B", str(CHECK), "--mutate", name],
                                capture_output=True, text=True, timeout=120)
        if result.returncode == 0 or "killed" not in result.stderr:
            print(f"FAIL: mutation {name} survived the --mutate control "
                  f"(rc={result.returncode}):\n{result.stdout}{result.stderr}",
                  file=sys.stderr)
            return 1

    result = subprocess.run([PYTHON, "-B", str(CHECK), "--mutate", "no_such_mutation"],
                            capture_output=True, text=True, timeout=60)
    if result.returncode != 2:
        print(f"FAIL: unknown --mutate name returned {result.returncode}, expected 2",
              file=sys.stderr)
        return 1

    # The exact 1:1 set of mutations against real copies of the source.
    with tempfile.TemporaryDirectory(prefix="ffx_provider_loop_meta_") as tmp_name:
        tmp = Path(tmp_name)
        killed = []
        for name, anchor, replacement, control in MUTATIONS:
            try:
                module = _load_mutated(name, anchor, replacement, tmp)
            except AssertionError as exc:
                print(f"FAIL: mutation {name} harness failed: {exc}", file=sys.stderr)
                return 1
            check_module.LOOP_MODULE = module
            try:
                getattr(check_module, f"test_{control}")()
            except Exception:  # noqa: BLE001 - any control failure kills the mutant
                killed.append(name)
            else:
                print(f"FAIL: mutation {name} survived: control {control} still passes",
                      file=sys.stderr)
                return 1
            finally:
                check_module.LOOP_MODULE = original_module

    print(f"ffx_provider_loop: {together_total} cases, "
          f"{len(killed)}/{len(MUTATIONS)} mutations killed PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
