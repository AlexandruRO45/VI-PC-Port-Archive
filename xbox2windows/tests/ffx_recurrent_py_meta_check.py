#!/usr/bin/env python3
"""Meta check for the ffx_recurrent_py tests (Refs #1149).

tools/ffx_recurrent.py lowers the default-provider first recurrent
resource to C++ from a synthetic AMD64 PE32+ image, and
tests/ffx_recurrent_py_check.py covers it with no external binaries
or DLLs. This no-arg check (Linux CI) audits the contract and then
executes it: it runs every normal case individually and all together,
and it runs the exact 1:1 set of CMake mutations -- each one applied
to a real copy of tools/ffx_recurrent.py and run through the check's
--mutate mode, which must exit non-zero (killed) -- and verifies a
100% kill rate. There are no model-only mutants.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/ffx_recurrent_py_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^ffx_recurrent_py' -V
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tools" / "ffx_recurrent.py"
CHECK = ROOT / "tests" / "ffx_recurrent_py_check.py"
CMAKE = ROOT / "tests" / "cmake" / "ffx_recurrent_py.cmake"
DOC = ROOT / "docs" / "experiments" / "ffx-recurrent-py.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "ffx_recurrent_py.txt"

sys.path.insert(0, str(ROOT / "tests"))
import ffx_recurrent_py_check as chk  # noqa: E402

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
    return subprocess.run(command, capture_output=True, text=True, timeout=120)


def main():
    errors = []
    source = SOURCE.read_text(encoding="utf-8")
    check_text = CHECK.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    if len(CASES) != 9 or len(set(CASES)) != 9:
        errors.append(f"expected 9 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")
    if len(MUTATIONS) != 5 or len({item[0] for item in MUTATIONS}) != 5:
        errors.append(f"expected 5 distinct mutations, found {len(MUTATIONS)}")

    # The script keeps the contract the check relies on.
    for needle in ('name = "FSR4UPSCALER_Recurrent"',
                   'UUID("696442be-a72e-4059-bc79-5b5c98040fad")',
                   "format_code, state_code = 10, 2",
                   "view_case(0x3ae4, 0x3aa0) != 0x34cf",
                   "view_case(0x1fd0, 0x1f8c) != 0x1f87",
                   "def generate_recurrent",
                   "from ffx_version_query import lower, region",
                   "unexpected recurrent resource identity",
                   "unexpected RGBA8 view format conversion"):
        if needle not in source:
            errors.append(f"tools/ffx_recurrent.py lost contract line {needle!r}")

    # The check covers every case and every mutation, and stays isolated.
    for needle in ("build_synthetic_pe", '"--mutate"',
                   "mutations killed PASS", "TemporaryDirectory",
                   "PEFormatError", "ffx_recurrent_mut_"):
        if needle not in check_text:
            errors.append(f"tests/ffx_recurrent_py_check.py is missing {needle!r}")
    for name in CASES:
        if f'"{name}"' not in check_text:
            errors.append(f"tests/ffx_recurrent_py_check.py does not dispatch case {name!r}")
    for name, anchor, replacement, _control in MUTATIONS:
        if f'("{name}",' not in check_text:
            errors.append(f"tests/ffx_recurrent_py_check.py does not list mutation {name!r}")
        if source.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {source.count(anchor)} times in ffx_recurrent.py, expected exactly once")
        if anchor == replacement:
            errors.append(f"mutation {name}: replacement is identical to its anchor")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((check_text, "check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if re.search(_USER_PATH, text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the check and all five controls.
    for needle in ('if(EXISTS "${INTAKE_PYTHON}")',
                   "add_test(NAME ffx_recurrent_py",
                   '"${CMAKE_SOURCE_DIR}/tests/ffx_recurrent_py_check.py"',
                   "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/ffx_recurrent_py.cmake is missing {needle!r}")
    for name, *_ in MUTATIONS:
        if name not in fragment:
            errors.append(f"tests/cmake/ffx_recurrent_py.cmake does not list mutation {name!r}")
        if f"--mutate ${{ffx_recurrent_py_mut}}" not in fragment \
                and f"--mutate {name}" not in fragment:
            errors.append(f"tests/cmake/ffx_recurrent_py.cmake does not run --mutate {name!r}")
    flat = re.sub(r"\s+", " ", fragment)
    if "foreach(ffx_recurrent_py_mut IN ITEMS" not in flat:
        errors.append("tests/cmake/ffx_recurrent_py.cmake does not loop over the mutation names")
    if "set_tests_properties(ffx_recurrent_py_${ffx_recurrent_py_mut}_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60" not in flat:
        errors.append("tests/cmake/ffx_recurrent_py.cmake does not mark the generated controls WILL_FAIL TRUE")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("ffx_recurrent_py", "FSR4UPSCALER_Recurrent",
                   "696442be-a72e-4059-bc79-5b5c98040fad",
                   "ctest --preset dev --no-tests=error -R '^ffx_recurrent_py'"):
        if needle not in doc:
            errors.append(f"docs/experiments/ffx-recurrent-py.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/ffx-recurrent-py.md does not mention case {name!r}")
    for name, *_ in MUTATIONS:
        if name not in doc:
            errors.append(f"docs/experiments/ffx-recurrent-py.md does not mention mutation {name!r}")

    listed = [line.strip() for line in LIST.read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.strip().startswith("#")]
    if listed != ["tests/ffx_recurrent_py_meta_check.py"]:
        errors.append("tests/checks/python-linux/ffx_recurrent_py.txt must list exactly this check")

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
    if result.returncode != 0 or "5/5 mutations killed PASS" not in result.stdout:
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

    print(f"PASS: ffx_recurrent_py: {len(CASES)} cases, "
          f"{killed}/{len(MUTATIONS)} mutations killed (subprocess --mutate)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
