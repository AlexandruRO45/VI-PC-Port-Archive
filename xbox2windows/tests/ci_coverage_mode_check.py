#!/usr/bin/env python3
"""Invariants of the Windows workflow's coverage-only dispatch mode.

The published chart measures x64 as well as gfx1013/gfx1030, so a coverage-only run must execute
every fixture that writes a form_coverage record. This check reads the workflow and CMakeLists
without a YAML dependency: it extracts the ctest selection regex and proves that every literal
record-writing or coverage-family test name matches it. It also keeps publication bound to main.
"""

from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "windows.yml"
CMAKE = ROOT / "CMakeLists.txt"

COVERAGE_FAMILIES = ("cpu_", "pixel_aot_", "compute_store_aot_", "mesh_entry_aot_")


def workflow_text():
    return WORKFLOW.read_text(encoding="utf-8")


def section(text, start, end=None):
    begin = text.index(start)
    return text[begin:text.index(end, begin)] if end else text[begin:]


def coverage_selection(text):
    """The -R pattern of the coverage-only ctest invocation."""
    patterns = [p for p in re.findall(r"-R '([^']+)'", text) if "compute_store_aot_" in p]
    if len(patterns) != 1:
        raise AssertionError(f"expected one ctest -R selection, found {patterns!r}")
    return patterns[0]


def add_test_blocks(text):
    """(name, block) for every add_test(NAME ...) registration."""
    for match in re.finditer(r"add_test\(NAME\s+(\S+)", text):
        end = text.find("add_test(", match.end())
        yield match.group(1), text[match.start():end if end >= 0 else len(text)]


class CoverageOnlyModeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = workflow_text()
        cls.cmake = CMAKE.read_text(encoding="utf-8")

    def test_dispatch_declares_a_boolean_switch(self):
        dispatch = section(self.workflow, "  workflow_dispatch:", "concurrency:")
        self.assertIn("coverage_only:", dispatch)
        self.assertRegex(dispatch, r"coverage_only:\s*\n\s+description:[^\n]+\n\s+type: boolean\n\s+default: false")

    def test_selection_covers_every_record_writer(self):
        pattern = re.compile(coverage_selection(self.workflow))
        literal = sorted({name for name, block in add_test_blocks(self.cmake)
                          if "FORM_COVERAGE_RECORD" in block and "$" not in name})
        self.assertTrue(literal, "no literal FORM_COVERAGE_RECORD test was found")
        missing = [name for name in literal if not pattern.match(name)]
        self.assertEqual(missing, [], f"coverage-only selection skips record writers: {missing}")

    def test_selection_covers_each_coverage_family(self):
        pattern = re.compile(coverage_selection(self.workflow))
        names = {name for name, _ in add_test_blocks(self.cmake) if "$" not in name
                 and name.startswith(COVERAGE_FAMILIES)}
        self.assertTrue(names, "no literal coverage-family test was found")
        missing = sorted(name for name in names if not pattern.match(name))
        self.assertEqual(missing, [], f"coverage-only selection skips coverage tests: {missing}")

    def test_publication_stays_bound_to_main(self):
        publish = section(self.workflow, "  publish-coverage:", None)
        self.assertIn("github.ref == 'refs/heads/main'", publish)
        self.assertIn("github.repository == 'R0Y00/Xbox2Windows'", publish)
        self.assertIn("(github.event_name == 'push' || github.event_name == 'workflow_dispatch')", publish)
        self.assertIn("needs.build-and-test.result == 'success'", publish)


if __name__ == "__main__":
    unittest.main()
