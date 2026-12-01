#!/usr/bin/env python3
"""Meta check for the bcpack_recover_constants tests (Refs #1149).

tools/bcpack_recover_constants.py reproduces BCPack format constants
with synthetic lane streams, and tests/bcpack_recover_constants_check.py
covers it in isolation (its top level parses arguments, loads the
oracle DLLs, and reads the pinned, unbundled BC6HBC7.cpp). This no-arg
check (Linux CI) audits the contract and then executes it: it runs
every normal case individually and all together, and it runs the
exact 1:1 set of CMake mutations -- each one applied to a real copy
of tools/bcpack_recover_constants.py and run through the check's
--mutate mode, which must exit non-zero (killed) -- and verifies a
100% kill rate. There are no model-only mutants.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/bcpack_recover_constants_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^bcpack_recover_constants' -V
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tools" / "bcpack_recover_constants.py"
CHECK = ROOT / "tests" / "bcpack_recover_constants_check.py"
CMAKE = ROOT / "tests" / "cmake" / "bcpack_recover_constants.cmake"
DOC = ROOT / "docs" / "experiments" / "bcpack-recover-constants.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "bcpack_recover_constants.txt"

sys.path.insert(0, str(ROOT / "tests"))
import bcpack_recover_constants_check as chk  # noqa: E402

CASES = chk.CASES
MUTATIONS = chk.MUTATIONS

# Matches a drive-letter user path or a Unix home path in a document.
# The pattern is built from fragments so this file itself contains no
# user-path literal for the privacy scan to trip on.
_USER_PATH = (
    r"(?i)[a-z]:[/\\]" "us" "ers" r"[/\\]"
    "|" "/" "ho" "me" r"/[a-z0-9_.-]+"
)


def run_check(argv, label):
    command = [sys.executable, "-B", str(CHECK)] + argv
    result = subprocess.run(command, capture_output=True, text=True,
                            timeout=120)
    return result


def main():
    errors = []
    source = SOURCE.read_text(encoding="utf-8")
    check_text = CHECK.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    if len(CASES) != 15 or len(set(CASES)) != 15:
        errors.append(f"expected 15 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")
    if len(MUTATIONS) != 7 or len({item[0] for item in MUTATIONS}) != 7:
        errors.append(f"expected 7 distinct mutations, found {len(MUTATIONS)}")

    # The script keeps the contract the check relies on.
    for needle in ("187434fab12351df0f875ae09390981034e8479159a6f4aaaf0904f007182b8a",
                   "DirectXTex reference does not match pinned a8e5dbf42909aeeb9fcf9c2ae399ae3c06737379",
                   "const D3DX_BC6H::ModeDescriptor D3DX_BC6H::ms_aDesc",
                   "// Mode, Partitions, Transformed, IndexPrec",
                   "def wire_descriptors", "def interleave", "def split",
                   "def query", "def colour", "def unpack6", "def main",
                   "def initializer", "def storage_goldens",
                   "def write_tables", "BCPackDecompress", "encode_symbols",
                   "LINE = [0, 3, 1, 2]", "BC6_WIRE[14][82]",
                   "POSITION_RANK[256][4]"):
        if needle not in source:
            errors.append(f"tools/bcpack_recover_constants.py lost contract line {needle!r}")

    # The check covers every case and every mutation, and stays isolated.
    for needle in ("ast.parse", "load_source", '"--mutate"',
                   "bcpack_recover_constants_isolated",
                   "mutations killed PASS", "PINNED_SHA",
                   "BC6HBC7.cpp", "TemporaryDirectory"):
        if needle not in check_text:
            errors.append(f"tests/bcpack_recover_constants_check.py is missing {needle!r}")
    for name in CASES:
        if f'"{name}"' not in check_text:
            errors.append(f"tests/bcpack_recover_constants_check.py does not dispatch case {name!r}")
    for name, anchor, replacement, _control, _overrides in MUTATIONS:
        if f'("{name}",' not in check_text:
            errors.append(f"tests/bcpack_recover_constants_check.py does not list mutation {name!r}")
        if source.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {source.count(anchor)} times in bcpack_recover_constants.py, expected exactly once")
        if anchor == replacement:
            errors.append(f"mutation {name}: replacement is identical to its anchor")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((check_text, "check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the check and all seven controls.
    for needle in ('if(EXISTS "${INTAKE_PYTHON}")',
                   'add_test(NAME bcpack_recover_constants',
                   '"${CMAKE_SOURCE_DIR}/tests/bcpack_recover_constants_check.py"',
                   "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/bcpack_recover_constants.cmake is missing {needle!r}")
    for name, *_ in MUTATIONS:
        if name not in fragment:
            errors.append(f"tests/cmake/bcpack_recover_constants.cmake does not list mutation {name!r}")
        if f"--mutate ${{bcpack_recover_constants_mut}}" not in fragment \
                and f"--mutate {name}" not in fragment:
            errors.append(f"tests/cmake/bcpack_recover_constants.cmake does not run --mutate {name!r}")
    flat = re.sub(r"\s+", " ", fragment)
    if "foreach(bcpack_recover_constants_mut IN ITEMS" not in flat:
        errors.append("tests/cmake/bcpack_recover_constants.cmake does not loop over the mutation names")
    if "set_tests_properties(bcpack_recover_constants_${bcpack_recover_constants_mut}_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60" not in flat:
        errors.append("tests/cmake/bcpack_recover_constants.cmake does not mark the generated controls WILL_FAIL TRUE")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("bcpack_recover_constants", "BC6HBC7.cpp", "SHA-256",
                   "ctest --preset dev --no-tests=error -R '^bcpack_recover_constants'"):
        if needle not in doc:
            errors.append(f"docs/experiments/bcpack-recover-constants.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/bcpack-recover-constants.md does not mention case {name!r}")
    for name, *_ in MUTATIONS:
        if name not in doc:
            errors.append(f"docs/experiments/bcpack-recover-constants.md does not mention mutation {name!r}")

    listed = [line.strip() for line in LIST.read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.strip().startswith("#")]
    if listed != ["tests/bcpack_recover_constants_meta_check.py"]:
        errors.append("tests/checks/python-linux/bcpack_recover_constants.txt must list exactly this check")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    # Execution: every case alone, all cases together, then the exact
    # 1:1 set of CMake mutations against real mutated copies. A
    # --mutate run must exit non-zero: its control caught the fault.
    for name in CASES:
        result = run_check([name], f"case {name}")
        if result.returncode != 0 or f"case {name} PASS" not in result.stdout:
            print(f"FAIL: case {name} failed (rc={result.returncode}):\n{result.stdout}{result.stderr}",
                  file=sys.stderr)
            return 1
    result = run_check([], "all cases")
    if result.returncode != 0 or "7/7 mutations killed PASS" not in result.stdout:
        print(f"FAIL: full check failed (rc={result.returncode}):\n{result.stdout}{result.stderr}",
              file=sys.stderr)
        return 1
    killed = 0
    for name, *_ in MUTATIONS:
        result = run_check(["--mutate", name], f"mutation {name}")
        if result.returncode == 0 or "killed" not in result.stderr:
            print(f"FAIL: mutation {name} survived (rc={result.returncode}):\n{result.stdout}{result.stderr}",
                  file=sys.stderr)
            return 1
        killed += 1

    print(f"PASS: bcpack_recover_constants: {len(CASES)} cases, "
          f"{killed}/{len(MUTATIONS)} mutations killed (subprocess --mutate)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
