"""scripts/game-abba.ps1: its plan and gate commands (-DryRun, no game), its refusals, a PowerShell name trap, and
whole runs over a stand-in for scripts/game-gate.ps1 that writes run.json and summary.json (no game, no game data)."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "game-abba.ps1")
PWSH = shutil.which("pwsh")

# Stands in for scripts\game-gate.ps1 in a made-up checkout: the same parameters, no game. It notes each call, copies
# "data" (a file named by the test's tag), and writes run.json and summary.json in the shapes of tools/game_gate.py
# (the fields tools/d3d12_ab_compare.py reads): A at 50 fps, B at 40. stub.json, next to it, says how a run named
# there ends: FAIL (a failed verdict, exit 1) or cut (summary.json cut short, exit 1); any other run passes.
STUB_GATE = r"""param([Parameter(Position = 0)][string]$Verb, [string]$Game, [string]$Data, [string]$DataTemplate,
    [string]$Name, [string]$RunRoot, [string]$RunDir, [int]$WorldSeconds, [int]$MaxMinutes, [string]$More,
    [string]$PlayArgs, [string]$Python)
$ErrorActionPreference = 'Stop'
$stub = Get-Content (Join-Path $PSScriptRoot 'stub.json') -Raw | ConvertFrom-Json -AsHashtable
Add-Content (Join-Path $PSScriptRoot 'calls.txt') "$Name|$More|$PlayArgs"
New-Item -ItemType Directory -Force (Join-Path $RunDir 'data') | Out-Null
Set-Content (Join-Path $RunDir 'data' "$($stub.tag).txt") 'saves'
$how = if ($stub.runs.ContainsKey($Name)) { $stub.runs[$Name] } else { 'PASS' }
[ordered]@{ name = $Name; commit = 'abc1234'; exe_sha16 = '1' * 16; play_args = $PlayArgs } |
    ConvertTo-Json | Set-Content (Join-Path $RunDir 'run.json')
$summary = Join-Path $RunDir 'summary.json'
if ($how -eq 'cut') { Set-Content $summary '{"run": {"exe_sha16": ' -NoNewline; exit 1 }
$settings = [ordered]@{}
foreach ($s in ($More -split ';' | Where-Object { $_ -match '=' })) { $k, $v = $s -split '=', 2; $settings[$k.Trim()] = $v.Trim() }
$fps = if ($Name -match '-B(-retry\d+)?$') { 40.0 } else { 50.0 }
$result = if ($how -eq 'FAIL') { 'FAIL' } else { 'PASS' }
[ordered]@{ run = @{ exe_sha16 = '1' * 16 }; verdict = @{ result = $result }; settings = $settings
    times = @{ world_at_s = 80.0; warm_at_s = 90.0 }; fps = @{ median = $fps; draws_median = 4000 } } |
    ConvertTo-Json -Depth 4 | Set-Content $summary
exit $(if ($result -eq 'PASS') { 0 } else { 1 })
"""

# Stands in for -Python where one command of the comparator fails: everything else goes to this Python.
FAILING_COMMAND = '@echo off\r\nif /i "%~3"=="{command}" exit /b 3\r\n"{python}" %*\r\n'


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


class Script(unittest.TestCase):
    def test_it_needs_powershell_7(self):
        # Windows PowerShell 5.1 would fail on it without a clear word: it says so before running anything.
        with open(SCRIPT, encoding="utf-8") as f:
            self.assertEqual(f.readline().strip(), "#Requires -Version 7.0")

    def test_no_variable_takes_a_parameters_name_in_another_case(self):
        # PowerShell names ignore case: a variable `$out` would be the `[string]$Out` parameter.
        with open(SCRIPT, encoding="utf-8") as f:
            text = f.read()
        block = text[text.index("param("):text.index("\n)\n")]
        params = re.findall(r"\$(\w+)", block)
        self.assertIn("Out", params)
        for name in params:
            others = {m for m in re.findall(r"\$(\w+)\b", text) if m.lower() == name.lower() and m != name}
            self.assertFalse(others, f"${name} is also written {sorted(others)}")

    def test_the_checkout_check_uses_the_systems_separator(self):
        # A backslash written into the path would never match a checkout under PowerShell on another system.
        with open(SCRIPT, encoding="utf-8") as f:
            text = f.read()
        starts = re.findall(r"\.StartsWith\(([^\n]*)", text)
        self.assertTrue(starts)
        for line in starts:
            self.assertNotIn("'\\'", line)
        self.assertIn("[IO.Path]::DirectorySeparatorChar", text)


@unittest.skipUnless(os.name == "nt" and PWSH, "needs Windows and pwsh")
class DryRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="abba-test-", ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def run_script(self, *args):
        r = subprocess.run([PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", SCRIPT, "-Game", "G",
                            "-DataTemplate", "T", "-Out", os.path.join(self.dir, "out"), "-Python", sys.executable,
                            "-DryRun", *args], capture_output=True, text=True, timeout=120)
        return r.returncode, r.stdout, r.stderr

    def slots(self, out):
        return [re.match(r"(\d+) (\S+) ([AB]): (.*)$", line).groups() for line in out.splitlines()
                if re.match(r"\d+ ", line)]

    def test_one_exe_two_settings(self):
        code, out, err = self.run_script("-Data", os.path.join(self.dir, "data"), "-MoreA", "LEONIDA_X=0",
                                         "-MoreB", "LEONIDA_X=1", "-More", "LEONIDA_Y=2", "-Pairs", "4")
        self.assertEqual(code, 0, err)
        self.assertIn("mode: one exe, two settings; 11 runs, 4 pairs", out)
        slots = self.slots(out)
        self.assertEqual([(k, a) for _, k, a, _ in slots],
                         [("warm-up", "A"), ("warm-up", "B"), ("discarded", "A")] +
                         [("measured", a) for a in "ABBAABBA"])
        for _, _, arm, command in slots:
            self.assertIn(f"-More 'LEONIDA_Y=2;LEONIDA_X={'0' if arm == 'A' else '1'}'", command)
        then = [line for line in out.splitlines() if line.startswith("then: ")]
        self.assertEqual(len(then), 1)
        self.assertEqual(re.findall(r" ([AB]):", then[0]), list("ABBAABBA"))

    def test_two_builds_run_their_own_gate_and_data(self):
        a, b = os.path.join(self.dir, "a"), os.path.join(self.dir, "b")
        os.makedirs(os.path.join(a, "scripts"))
        os.makedirs(os.path.join(b, "scripts"))
        code, out, err = self.run_script("-CheckoutA", a, "-DataA", os.path.join(self.dir, "da"),
                                         "-CheckoutB", b, "-DataB", os.path.join(self.dir, "db"), "-Pairs", "3")
        self.assertEqual(code, 0, err)
        slots = self.slots(out)
        self.assertEqual([(k, arm) for _, k, arm, _ in slots],
                         [("warm-up", "A"), ("warm-up", "B"), ("discarded", "B"), ("discarded", "A")] +
                         [("measured", arm) for arm in "ABBAAB"])
        for _, _, arm, command in slots:
            checkout, data = (a, "da") if arm == "A" else (b, "db")
            self.assertTrue(command.startswith(os.path.join(checkout, "scripts", "game-gate.ps1")), command)
            self.assertIn(os.path.join(self.dir, data), command)

    def test_refusals(self):
        same = os.path.join(self.dir, "d")
        a, b = os.path.join(self.dir, "a"), os.path.join(self.dir, "b")
        os.makedirs(a)
        os.makedirs(b)
        cases = [
            ("share their caches", ("-CheckoutA", a, "-CheckoutB", b, "-DataA", same, "-DataB", same)),
            # One folder spelled with an ending separator is still one folder.
            ("share their caches", ("-CheckoutA", a, "-CheckoutB", b, "-DataA", same, "-DataB", same + os.sep)),
            ("need -DataA and -DataB", ("-CheckoutA", a, "-CheckoutB", b)),
            ("the arms would be the same", ("-Data", same)),
            ("-Pairs is 3 or more", ("-Data", same, "-MoreB", "LEONIDA_X=1", "-Pairs", "1")),
            # 2 pairs are 2 runs a side: no comparison could come of them, so nothing runs.
            ("-Pairs is 3 or more", ("-Data", same, "-MoreB", "LEONIDA_X=1", "-Pairs", "2")),
        ]
        for message, args in cases:
            code, _out, err = self.run_script(*args)
            self.assertNotEqual(code, 0, args)
            self.assertIn(message, err)

    def test_the_output_is_not_in_a_checkout(self):
        r = subprocess.run([PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", SCRIPT, "-Game", "G",
                            "-DataTemplate", "T", "-Out", os.path.join(ROOT, "abba-out"), "-Data", "D",
                            "-MoreB", "LEONIDA_X=1", "-Python", sys.executable, "-DryRun"],
                           capture_output=True, text=True, timeout=120)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("-Out is inside a checkout", r.stderr)

    def test_two_builds_keep_the_output_out_of_the_runners_checkout_too(self):
        # Neither arm's checkout is this one, where the runner lives: its tree is no place for runs either.
        a, b = os.path.join(self.dir, "a"), os.path.join(self.dir, "b")
        os.makedirs(os.path.join(a, "scripts"))
        os.makedirs(os.path.join(b, "scripts"))
        r = subprocess.run([PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", SCRIPT, "-Game", "G",
                            "-DataTemplate", "T", "-Out", os.path.join(ROOT, "abba-out"), "-CheckoutA", a,
                            "-DataA", os.path.join(self.dir, "da"), "-CheckoutB", b, "-DataB",
                            os.path.join(self.dir, "db"), "-Pairs", "3", "-Python", sys.executable, "-DryRun"],
                           capture_output=True, text=True, timeout=120)
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertIn("-Out is inside a checkout", r.stderr)


@unittest.skipUnless(os.name == "nt" and PWSH, "needs Windows and pwsh")
class StubGate(unittest.TestCase):
    """Whole runs, one exe and two settings at 3 pairs: the stand-in gate is both arms' scripts\\game-gate.ps1."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="abba-stub-", ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.checkout = os.path.join(self.dir, "checkout")
        os.makedirs(os.path.join(self.checkout, "scripts"))
        write(os.path.join(self.checkout, "scripts", "game-gate.ps1"), STUB_GATE)
        self.out = os.path.join(self.dir, "out")

    def run_abba(self, tag, ends=None, python=sys.executable):
        write(os.path.join(self.checkout, "scripts", "stub.json"), json.dumps({"tag": tag, "runs": ends or {}}))
        calls = os.path.join(self.checkout, "scripts", "calls.txt")
        if os.path.exists(calls):
            os.remove(calls)
        r = subprocess.run([PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", SCRIPT, "-Game", self.dir,
                            "-DataTemplate", self.dir, "-Out", self.out, "-Data", os.path.join(self.dir, "data"),
                            "-CheckoutA", self.checkout, "-CheckoutB", self.checkout, "-More", "LEONIDA_Y=2",
                            "-MoreA", "LEONIDA_X=0", "-MoreB", "LEONIDA_X=1", "-PlayArgs", "-SeriesS -NoFrameGen",
                            "-Pairs", "3", "-MaxMinutes", "30", "-Python", python],
                           capture_output=True, text=True, timeout=600)
        made = []
        if os.path.exists(calls):
            with open(calls, encoding="utf-8") as f:
                made = [line.split("|") for line in f.read().splitlines() if line]
        return r, made

    def read_json(self, name):
        with open(os.path.join(self.out, name), encoding="utf-8-sig") as f:
            return json.load(f)

    def assert_compared(self, r):
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        c = self.read_json("comparison.json")
        self.assertEqual([(run["arm"], run["left_out"]) for run in c["runs"]], [(arm, None) for arm in "ABBAAB"])
        self.assertEqual(c["verdict"], "B slower")  # 25 ms a frame against 20
        with open(os.path.join(self.out, "comparison.txt"), encoding="utf-8-sig") as f:
            self.assertIn("verdict: B slower", f.read())

    def test_a_failed_run_is_left_out_and_its_slot_runs_again(self):
        r, made = self.run_abba("first", {"06-measured-B": "FAIL"})
        self.assert_compared(r)
        self.assertEqual([name for name, _more, _play in made],
                         ["01-warm-up-A", "02-warm-up-B", "03-discarded-A", "04-measured-A", "05-measured-B",
                          "06-measured-B", "06-measured-B-retry1", "07-measured-A", "08-measured-A", "09-measured-B"])
        for name, more, play in made:
            self.assertEqual(more, "LEONIDA_Y=2;LEONIDA_X=" + ("1" if re.search(r"-B(-retry\d+)?$", name) else "0"))
            self.assertEqual(play, "-SeriesS -NoFrameGen")
        with open(os.path.join(self.out, "runs", "06-measured-B", "ab-excluded.txt"), encoding="utf-8-sig") as f:
            self.assertEqual(f.read().strip(), "gate FAIL")
        record = self.read_json("abba.json")
        self.assertEqual([(run["folder"], run["left_out"]) for run in record["runs"] if run["left_out"]],
                         [("06-measured-B", "gate FAIL")])
        self.assertEqual(len(record["runs"]), 10)

    def test_the_record_holds_the_arms_inputs(self):
        r, _made = self.run_abba("first")
        self.assert_compared(r)
        record = self.read_json("abba.json")
        self.assertEqual({k: record[k] for k in ("more", "more_a", "more_b", "play_args", "world_seconds",
                                                 "max_minutes", "retry", "pairs", "builds")},
                         {"more": "LEONIDA_Y=2", "more_a": "LEONIDA_X=0", "more_b": "LEONIDA_X=1",
                          "play_args": "-SeriesS -NoFrameGen", "world_seconds": 300, "max_minutes": 30, "retry": 1,
                          "pairs": 3, "builds": False})
        self.assertEqual({(run["exe"], run["commit"]) for run in record["runs"]}, {("1" * 16, "abc1234")})

    def test_a_run_into_the_same_out_starts_clean(self):
        # The first run leaves 06-measured-B out; in the second it passes and must count, with nothing kept from the
        # first: no exclusion, no retry folder, no data copy.
        r, _made = self.run_abba("first", {"06-measured-B": "FAIL"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r, made = self.run_abba("second")
        self.assert_compared(r)
        self.assertEqual(len(made), 9)
        runs = os.path.join(self.out, "runs")
        self.assertEqual(sorted(os.listdir(runs)), sorted(name for name, _more, _play in made))
        self.assertFalse(os.path.exists(os.path.join(runs, "06-measured-B", "ab-excluded.txt")))
        for name in os.listdir(runs):
            self.assertEqual(os.listdir(os.path.join(runs, name, "data")), ["second.txt"], name)
        self.assertFalse([run for run in self.read_json("abba.json")["runs"] if run["left_out"]])

    def test_a_cut_summary_is_left_out_and_its_slot_runs_again(self):
        # A gate stopped while writing summary.json: the comparator cannot read it, so the run is left out and retried.
        r, made = self.run_abba("cut", {"04-measured-A": "cut"})
        self.assert_compared(r)
        self.assertIn("04-measured-A-retry1", [name for name, _more, _play in made])
        record = self.read_json("abba.json")
        self.assertEqual([(run["folder"], run["left_out"]) for run in record["runs"] if run["left_out"]],
                         [("04-measured-A", "unreadable summary")])

    def test_a_failed_warm_up_or_discarded_run_stops_at_once(self):
        for slot, count in (("01-warm-up-A", 1), ("02-warm-up-B", 2), ("03-discarded-A", 3)):
            r, made = self.run_abba("stop", {slot: "FAIL"})
            self.assertNotEqual(r.returncode, 0, slot)
            self.assertIn(f"{slot} failed its gate", r.stderr)
            self.assertEqual(len(made), count, slot)
            self.assertFalse(os.path.exists(os.path.join(self.out, "comparison.json")), slot)

    def test_a_failed_comparator_is_not_read_and_exits_non_zero(self):
        # `check` failing on the first measured run stops there; `abba` failing at the end writes no comparison.
        for command, count in (("check", 4), ("abba", 9)):
            wrapper = os.path.join(self.dir, f"python-{command}-fails.cmd")
            write(wrapper, FAILING_COMMAND.format(command=command, python=sys.executable))
            r, made = self.run_abba("first", python=wrapper)
            self.assertNotEqual(r.returncode, 0, r.stdout)
            self.assertIn(f"{command} failed", r.stderr)
            self.assertEqual(len(made), count, command)
            self.assertEqual(os.path.exists(os.path.join(self.out, "abba.json")), command == "abba")
            for name in ("comparison.json", "comparison.txt"):
                self.assertFalse(os.path.exists(os.path.join(self.out, name)), name)

    def test_too_few_runs_left_exits_non_zero_with_the_reason(self):
        # Every B run fails, first try and retry alike: no comparison is possible, and comparison.txt says so.
        ends = {f"{i:02d}-measured-B{retry}": "FAIL" for i in (5, 6, 9) for retry in ("", "-retry1")}
        r, _made = self.run_abba("few", ends)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(self.read_json("comparison.json")["verdict"], "not enough runs")
        with open(os.path.join(self.out, "comparison.txt"), encoding="utf-8-sig") as f:
            self.assertIn("verdict: not enough runs", f.read())


if __name__ == "__main__":
    unittest.main()
