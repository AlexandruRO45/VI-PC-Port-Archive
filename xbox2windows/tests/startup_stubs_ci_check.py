"""CI regression guard for the startup_stubs test (Refs #1149).

The startup_stubs test is the source-built control for the startup
stand-ins. A ``-R`` filter (or an ``-E`` exclusion) added to a Windows CI
ctest invocation can silently drop it from the dev/release runs, so this
check audits the registration and the CI invocations instead of trusting
that the test still runs:

(a) ``add_test(NAME startup_stubs ...)`` exists in ``CMakeLists.txt`` (or a
    ``tests/cmake/*.cmake`` fragment), runs ``tests/startup_stub_check.py``,
    and is not gated behind an off-by-default option or ``WILL_FAIL``.
(b) Every non-PR Windows job (``build-and-test`` on Debug, ``build-and-test-release``
    on /O2) runs its full-suite ``ctest --preset dev`` / ``ctest --preset release``
    invocation without a ``-R`` filter (or with one that matches
    ``startup_stubs``) and without an ``-E`` pattern matching ``startup_stubs``.
(c) The ``pr`` test preset in ``CMakePresets.json`` is recorded accurately: it
    is a smoke subset, so whether its filter includes or excludes
    ``startup_stubs`` is reported, not assumed. The failure enforced here is
    a ``-R`` / ``-E`` that drops ``startup_stubs`` from a dev/release run.
(d) Every violation prints ``FAIL: <reason>`` to stderr.

A full-suite invocation is a ``ctest`` line carrying ``--parallel`` or
``--output-junit``. That excludes the separate focused step that runs
``ctest --preset dev -R '^native_dxil_llvm_ident_controls$'``: it is an
extra check on top of the full run, not a replacement for it, so its
``-R`` is not a regression. The explicit coverage-only branch is also
excluded from the full-suite audit, provided it is limited to workflow dispatch.

Usage: startup_stubs_ci_check.py [--build-dir DIR] [--ctest PATH]

No-arg mode audits the repository and runs the self-mutation suite below;
it needs only the standard library (no YAML package: the workflow is read
with a small line/indent parser). ``--build-dir`` additionally asks ctest
to list the tests in an already-configured build directory and requires
both ``startup_stubs`` and ``startup_stubs_ci_check`` to be listed, which
proves the guard itself is registered and executed.

Self-mutation suite: each mutation edits scratch copies of the real repo
files (never the repo itself) and must be killed by the audit with the
exact expected error substring and a non-zero failure. A surviving
mutation fails this check.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ".github/workflows/windows.yml"
CMAKELISTS = "CMakeLists.txt"
PRESETS = "CMakePresets.json"
STUB_CHECK = "tests/startup_stub_check.py"
TARGET = "startup_stubs"
COVERAGE_BRANCH = "} elseif ($env:COVERAGE_ONLY -eq 'true') {"
COVERAGE_GATE = ("COVERAGE_ONLY: ${{ github.event_name == 'workflow_dispatch' && "
                 "github.event.inputs.coverage_only == 'true' }}")

# Non-PR Windows jobs and the full-suite preset each must run.
EXPECTED_PRESET = {
    "build-and-test": "dev",
    "build-and-test-release": "release",
}

FLAG_ARG = re.compile(r"-([RE])\s+(?:'([^']*)'|\"([^\"]*)\"|(\S+))")
PRESET_ARG = re.compile(r"ctest\s+--preset\s+(\S+)")
ADD_TEST = re.compile(r"add_test\s*\(\s*NAME\s+startup_stubs\b")
SET_PROPS = re.compile(r"set_tests_properties\s*\(\s*startup_stubs\b")
OPTION_OFF = re.compile(r"option\s*\(\s*([A-Za-z0-9_]+)\b[^)]*\bOFF\b", re.IGNORECASE)
JOB_HEADER = re.compile(r"^  ([A-Za-z0-9_-]+):\s*$")


def _fail(failures, reason):
    failures.append(reason)
    print("FAIL: " + reason, file=sys.stderr)


def _read(root, rel, failures):
    path = root / rel
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        _fail(failures, "missing file: " + rel)
        return None
    except OSError as exc:
        _fail(failures, "cannot read " + rel + ": " + str(exc))
        return None


def _balanced_block(text, start):
    """Text from the '(' at start through its matching ')', or to EOF."""
    depth = 0
    for pos in range(start, len(text)):
        char = text[pos]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return text[start:pos + 1]
    return text[start:]


def _enclosing_conditions(lines, target_index):
    """if(...) conditions enclosing the line at target_index, innermost last.

    CMake nests with if()/endif(), so a small stack over the lines above the
    target is enough; a condition is recorded as the raw text inside if().
    """
    stack = []
    for line in lines[:target_index]:
        stripped = line.strip()
        if stripped.startswith("if("):
            stack.append(stripped[3:].rstrip(")").strip())
        elif stripped.startswith("endif("):
            if stack:
                stack.pop()
    return stack


def _check_registration(root, failures, notes):
    text = _read(root, CMAKELISTS, failures)
    candidates = [(CMAKELISTS, text)] if text is not None else []
    cmake_dir = root / "tests" / "cmake"
    if cmake_dir.is_dir():
        for path in sorted(cmake_dir.glob("*.cmake")):
            rel = "tests/cmake/" + path.name
            candidates.append((rel, _read(root, rel, failures)))
    found = None
    for rel, content in candidates:
        if content is None:
            continue
        match = ADD_TEST.search(content)
        if match is None:
            continue
        start = content.find("(", match.start())
        block = _balanced_block(content, start)
        line_no = content.count("\n", 0, match.start()) + 1
        found = (rel, line_no)
        if "startup_stub_check.py" not in block:
            _fail(failures, "add_test(NAME startup_stubs ...) in " + rel
                  + " does not run tests/startup_stub_check.py")
        props = SET_PROPS.search(content)
        if props is not None:
            props_start = content.find("(", props.start())
            if "WILL_FAIL" in _balanced_block(content, props_start):
                _fail(failures, "add_test(NAME startup_stubs ...) in " + rel
                      + " is marked WILL_FAIL")
        lines = content.splitlines()
        off_options = set(OPTION_OFF.findall(content))
        for condition in _enclosing_conditions(lines, line_no - 1):
            gated = [name for name in off_options if name in condition]
            if gated:
                _fail(failures, "add_test(NAME startup_stubs ...) in " + rel
                      + " is gated behind off-by-default option "
                      + gated[0] + " (" + condition + ")")
    if found is None:
        _fail(failures, "no add_test(NAME startup_stubs ...) found in "
              + CMAKELISTS + " or tests/cmake/*.cmake")
    else:
        notes.append("add_test(NAME startup_stubs ...) in " + found[0]
                     + ":" + str(found[1]))
    if not (root / STUB_CHECK).is_file():
        _fail(failures, "missing file: " + STUB_CHECK)


def _check_presets(root, failures, notes):
    text = _read(root, PRESETS, failures)
    if text is None:
        return
    try:
        presets = json.loads(text)
    except json.JSONDecodeError as exc:
        _fail(failures, PRESETS + " is not valid JSON: " + str(exc))
        return
    names = set()
    pr_filter = None
    for preset in presets.get("testPresets", []):
        names.add(preset.get("name", ""))
        if preset.get("name") == "pr":
            pr_filter = preset.get("filter", {})
    for name in ("dev", "release", "pr"):
        if name not in names:
            _fail(failures, PRESETS + " has no test preset named '" + name + "'")
    if pr_filter is None:
        notes.append("test preset 'pr' has no filter entry in " + PRESETS)
        return
    include = (pr_filter.get("include") or {}).get("name")
    exclude = (pr_filter.get("exclude") or {}).get("name")
    included = False
    if include is not None:
        try:
            included = re.search(include, TARGET) is not None
        except re.error as exc:
            _fail(failures, PRESETS + " pr filter include regex is invalid: "
                  + str(exc))
            return
    excluded = False
    if exclude is not None:
        try:
            excluded = re.search(exclude, TARGET) is not None
        except re.error as exc:
            _fail(failures, PRESETS + " pr filter exclude regex is invalid: "
                  + str(exc))
            return
    if included and not excluded:
        notes.append("test preset 'pr' filter includes " + TARGET)
    else:
        notes.append("test preset 'pr' filter excludes " + TARGET
                     + " (PR smoke preset is a subset; dev/release still run it)")


def _split_jobs(text):
    """Map job id -> (job-level if line or '', [(line_no, line), ...])."""
    jobs = {}
    current = None
    in_jobs = False
    for line_no, line in enumerate(text.splitlines(), 1):
        if line == "jobs:":
            in_jobs = True
            continue
        if not in_jobs:
            continue
        if line and not line.startswith(" "):
            break
        header = JOB_HEADER.match(line)
        if header:
            current = header.group(1)
            jobs[current] = ("", [])
            continue
        if current is None:
            continue
        stripped = line.strip()
        if stripped.startswith("if:") and jobs[current][0] == "":
            jobs[current] = (stripped, jobs[current][1])
        jobs[current][1].append((line_no, line))
    return jobs


def _flag_value(line, flag):
    for match in FLAG_ARG.finditer(line):
        if match.group(1) == flag:
            return next(g for g in match.groups()[1:] if g is not None)
    return None


def _check_workflow(root, failures, notes):
    text = _read(root, WORKFLOW, failures)
    if text is None:
        return
    jobs = _split_jobs(text)
    for job, expected in EXPECTED_PRESET.items():
        if job not in jobs:
            _fail(failures, WORKFLOW + " has no job '" + job + "'")
            continue
        job_if, lines = jobs[job]
        if job == "build-and-test-release" and "pull_request" not in job_if:
            notes.append("job 'build-and-test-release' is not gated to "
                         "non-PR events by a job-level if; check its steps")
        main_lines = []
        coverage_indent = None
        for line_no, line in lines:
            stripped = line.strip()
            indent = len(line) - len(line.lstrip())
            if job == "build-and-test" and stripped == COVERAGE_BRANCH:
                if not any(entry.strip() == COVERAGE_GATE for entry in text.splitlines()):
                    _fail(failures, "coverage-only branch is not gated to workflow_dispatch")
                coverage_indent = indent
                continue
            if coverage_indent is not None:
                if not stripped or indent > coverage_indent:
                    continue
                coverage_indent = None
            if "ctest" not in line or "--preset" not in line:
                continue
            if "--parallel" not in line and "--output-junit" not in line:
                continue  # focused extra step, not the full-suite run
            main_lines.append((line_no, line))
        found = None
        for line_no, line in main_lines:
            preset = PRESET_ARG.search(line)
            preset_name = preset.group(1) if preset else ""
            if preset_name == expected:
                found = (line_no, line)
                break
        if found is None:
            _fail(failures, "job '" + job + "' has no ctest --preset "
                  + expected + " invocation")
            continue
        line_no, line = found
        notes.append("job '" + job + "' runs ctest --preset " + expected
                     + " (" + WORKFLOW + ":" + str(line_no) + ")")
        if job == "build-and-test":
            else_at = [n for n, text_line in lines
                       if text_line.strip() == "} else {"]
            if not else_at or line_no < else_at[0]:
                _fail(failures, "job 'build-and-test' ctest --preset dev "
                      "invocation is not in the non-PR (else) branch")
        for line_no, line in main_lines:
            preset = PRESET_ARG.search(line)
            preset_name = preset.group(1) if preset else ""
            if preset_name not in ("dev", "release"):
                continue
            include_filter = _flag_value(line, "R")
            if include_filter is not None:
                try:
                    matches = re.search(include_filter, TARGET) is not None
                except re.error as exc:
                    _fail(failures, "job '" + job + "' ctest --preset "
                          + preset_name + " has unparsable -R regex '"
                          + include_filter + "': " + str(exc))
                    continue
                if not matches:
                    _fail(failures, "job '" + job + "' ctest --preset "
                          + preset_name + " has -R '" + include_filter
                          + "' which does not match " + TARGET
                          + " (" + WORKFLOW + ":" + str(line_no) + ")")
            exclude_filter = _flag_value(line, "E")
            if exclude_filter is not None:
                try:
                    excludes = re.search(exclude_filter, TARGET) is not None
                except re.error as exc:
                    _fail(failures, "job '" + job + "' ctest --preset "
                          + preset_name + " has unparsable -E regex '"
                          + exclude_filter + "': " + str(exc))
                    continue
                if excludes:
                    _fail(failures, "job '" + job + "' ctest --preset "
                          + preset_name + " has -E '" + exclude_filter
                          + "' which excludes " + TARGET
                          + " (" + WORKFLOW + ":" + str(line_no) + ")")


def audit(root):
    """Audit the repo at root; return (failures, notes)."""
    failures = []
    notes = []
    _check_registration(root, failures, notes)
    _check_presets(root, failures, notes)
    _check_workflow(root, failures, notes)
    return failures, notes


DEV_LINE = ("            ctest --preset dev --no-tests=error --parallel 4 "
            "-E '_hardware$' --output-junit \"$PWD/out/test-results.xml\"")
RELEASE_LINE = ("          ctest --preset release --no-tests=error --parallel 4 "
                "-E '_hardware$' --output-junit "
                "\"$PWD/out/test-results-release.xml\"")

MUTATIONS = [
    ("add -R '^native_' to dev ctest", WORKFLOW, DEV_LINE,
     DEV_LINE.replace("--no-tests=error",
                      "--no-tests=error -R '^native_'", 1),
     "has -R '^native_' which does not match startup_stubs"),
    ("add -R '^foo' to release ctest", WORKFLOW, RELEASE_LINE,
     RELEASE_LINE.replace("--no-tests=error",
                          "--no-tests=error -R '^foo'", 1),
     "has -R '^foo' which does not match startup_stubs"),
    ("widen dev -E to exclude startup_stubs", WORKFLOW, DEV_LINE,
     DEV_LINE.replace("-E '_hardware$'", "-E '(_hardware|startup_stubs)$'"),
     "has -E '(_hardware|startup_stubs)$' which excludes startup_stubs"),
    ("delete dev ctest invocation", WORKFLOW, DEV_LINE + "\n", "",
     "has no ctest --preset dev invocation"),
    ("remove add_test(NAME startup_stubs", CMAKELISTS,
     "add_test(NAME startup_stubs", "",
     "no add_test(NAME startup_stubs"),
    ("typo dev preset name in workflow", WORKFLOW,
     DEV_LINE, DEV_LINE.replace("--preset dev", "--preset deev"),
     "has no ctest --preset dev invocation"),
    ("ungate the coverage-only branch", WORKFLOW, COVERAGE_GATE,
     "COVERAGE_ONLY: true", "coverage-only branch is not gated to workflow_dispatch"),
    ("widen release -E to exclude everything", WORKFLOW, RELEASE_LINE,
     RELEASE_LINE.replace("-E '_hardware$'", "-E '.*'"),
     "has -E '.*' which excludes startup_stubs"),
]

COPY_FILES = [WORKFLOW, CMAKELISTS, PRESETS, STUB_CHECK]


def run_mutations():
    """Run the self-mutation suite on scratch copies; return failures."""
    failures = []
    killed = 0
    for name, rel, old, new, expected in MUTATIONS:
        with tempfile.TemporaryDirectory(prefix="startup-stubs-ci-") as tmp:
            tmp_root = Path(tmp)
            for copy_rel in COPY_FILES:
                source = ROOT / copy_rel
                target = tmp_root / copy_rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            cmake_dir = tmp_root / "tests" / "cmake"
            cmake_dir.mkdir(parents=True, exist_ok=True)
            for path in (ROOT / "tests" / "cmake").glob("*.cmake"):
                shutil.copyfile(path, cmake_dir / path.name)
            target = tmp_root / rel
            text = target.read_text(encoding="utf-8")
            if old not in text:
                _fail(failures, "mutation '" + name
                      + "': anchor not found in " + rel)
                continue
            target.write_text(text.replace(old, new, 1), encoding="utf-8")
            found_failures, _notes = audit(tmp_root)
            joined = "\n".join(found_failures)
            if expected in joined:
                killed += 1
                print("mutation " + name + ": killed (" + expected + ")")
            else:
                _fail(failures, "mutation '" + name + "': survived "
                      "(expected '" + expected + "')")
    print("mutations: " + str(killed) + "/" + str(len(MUTATIONS)) + " killed")
    if killed != len(MUTATIONS):
        _fail(failures, "mutation audit killed " + str(killed) + " of "
              + str(len(MUTATIONS)))
    return failures


def _check_build_dir(build_dir, ctest, failures):
    try:
        result = subprocess.run(
            [ctest, "--test-dir", str(build_dir), "-N",
             "-R", "^(" + TARGET + "|" + TARGET + "_ci_check)$"],
            capture_output=True, text=True, timeout=120)
    except OSError as exc:
        _fail(failures, "cannot run ctest in " + str(build_dir) + ": " + str(exc))
        return
    except subprocess.TimeoutExpired:
        _fail(failures, "ctest -N timed out in " + str(build_dir))
        return
    output = result.stdout + result.stderr
    for name in (TARGET, TARGET + "_ci_check"):
        if name not in output:
            _fail(failures, "ctest -N in " + str(build_dir)
                  + " does not list " + name)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="CI regression guard for the startup_stubs test.")
    parser.add_argument("--build-dir", default=None,
                        help="configured build directory to list with ctest -N")
    parser.add_argument("--ctest", default="ctest",
                        help="ctest binary for --build-dir mode")
    args = parser.parse_args(argv)

    failures, notes = audit(ROOT)
    for note in notes:
        print(note)
    mutation_failures = run_mutations()
    failures.extend(mutation_failures)
    if args.build_dir is not None:
        _check_build_dir(args.build_dir, args.ctest, failures)

    if failures:
        print("FAIL: startup_stubs CI guard: " + str(len(failures))
              + " failure(s)", file=sys.stderr)
        return 1
    print("PASS: startup_stubs CI guard: registration and dev/release "
          "ctest invocations cover startup_stubs; "
          + str(len(MUTATIONS)) + "/" + str(len(MUTATIONS))
          + " mutations killed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
