"""d3d12/scripts/play-nvidia.ps1: the F1 menu's saved settings and the command line, the user's last choice winning
one setting at a time (D3D12-MENU-LAST-CHOICE-WINS). The launcher's block is run alone in Windows PowerShell with
the settings a command line made, against a menu file and a last-start file in a temporary folder."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "d3d12" / "scripts" / "play-nvidia.ps1"
BEGIN = "# What the F1 menu saved (leonida-settings.txt"
END = "# Leonida: the runs write down the pipelines"


def block() -> str:
    text = SCRIPT.read_text(encoding="utf-8-sig")
    return text[text.index(BEGIN):text.index(END)]


@unittest.skipUnless(os.name == "nt", "Windows PowerShell launcher")
class MenuChoiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.menu = self.root / "leonida-settings.txt"
        self.last = self.root / "leonida-launch.txt"

    def tearDown(self):
        self.tmp.cleanup()

    def start(self, line: dict, console: str = "series-s", dry: bool = False) -> dict:
        """One start: `line` is what the command line made; returns what the start runs with."""
        pairs = "; ".join(f"'{k}' = '{v}'" for k, v in line.items())
        driver = self.root / "driver.ps1"
        driver.write_text(
            "$ErrorActionPreference = 'Stop'\n"
            f"$root = '{self.root}'\n"
            f"$settings = @{{ {pairs} }}\n"
            f"$console = '{console}'\n"
            "$NoSmoothMotion = $true\n"
            f"$DryRun = ${'true' if dry else 'false'}\n"
            + block()
            + "\n[pscustomobject]@{ settings = $settings; console = $console; smooth = $smooth } | ConvertTo-Json -Compress\n",
            encoding="utf-8-sig",
        )
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(driver)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        out = res.stdout.strip().splitlines()
        ran = json.loads(out[-1])
        ran["said"] = "\n".join(out[:-1])
        return ran

    def saved(self, path: Path) -> dict:
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        return dict(l.split("=", 1) for l in lines if l.startswith("LEONIDA_"))

    def test_the_first_start_keeps_the_menu_values_and_notes_the_command_line(self):
        self.menu.write_text("LEONIDA_RENDER_SCALE=0.6\r\n", encoding="utf-8")
        ran = self.start({"LEONIDA_RENDER_SCALE": "1"})
        self.assertEqual(ran["settings"]["LEONIDA_RENDER_SCALE"], "0.6")
        self.assertEqual(self.saved(self.last)["LEONIDA_RENDER_SCALE"], "1")
        self.assertIn("F1 menu settings", ran["said"])

    def test_a_menu_choice_after_the_same_command_line_wins(self):
        self.start({"LEONIDA_RENDER_SCALE": "1"})
        self.menu.write_text("LEONIDA_RENDER_SCALE=0.6\r\n", encoding="utf-8")
        ran = self.start({"LEONIDA_RENDER_SCALE": "1"})
        self.assertEqual(ran["settings"]["LEONIDA_RENDER_SCALE"], "0.6")
        self.assertEqual(self.saved(self.menu), {"LEONIDA_RENDER_SCALE": "0.6"})

    def test_a_command_line_changed_after_the_menu_wins_and_the_menu_file_follows(self):
        self.start({"LEONIDA_RENDER_SCALE": "1"})
        self.menu.write_text("LEONIDA_RENDER_SCALE=0.6\r\nLEONIDA_FPS_LINE=0\r\n", encoding="utf-8")
        ran = self.start({"LEONIDA_RENDER_SCALE": "0.5"})
        self.assertEqual(ran["settings"]["LEONIDA_RENDER_SCALE"], "0.5")
        self.assertEqual(ran["settings"]["LEONIDA_FPS_LINE"], "0", "a setting the command line left alone keeps F1's")
        self.assertEqual(self.saved(self.menu), {"LEONIDA_FPS_LINE": "0"})
        self.assertIn("LEONIDA_RENDER_SCALE 0.6 -> 0.5", ran["said"])
        # And the start after it, with the same command line, has nothing left to replace.
        again = self.start({"LEONIDA_RENDER_SCALE": "0.5"})
        self.assertEqual(again["settings"]["LEONIDA_RENDER_SCALE"], "0.5")
        self.assertNotIn("Command line over", again["said"])

    def test_a_setting_the_command_line_drops_wins_over_the_menu_value(self):
        self.start({"LEONIDA_RENDER_SCALE": "1", "LEONIDA_OWN_UPSCALER": "1"})
        self.menu.write_text("LEONIDA_RENDER_SCALE=0.6\r\n", encoding="utf-8")
        ran = self.start({"LEONIDA_UPSCALE": "dlss"})
        self.assertNotIn("LEONIDA_RENDER_SCALE", ran["settings"])
        self.assertIn("LEONIDA_RENDER_SCALE 0.6 -> (unset)", ran["said"])

    def test_the_console_follows_the_last_choice(self):
        self.start({}, console="series-s")
        self.menu.write_text("LEONIDA_MENU_CONSOLE=series-x\r\n", encoding="utf-8")
        self.assertEqual(self.start({}, console="series-s")["console"], "series-x", "F1 chose after that command line")
        ran = self.start({}, console="series-x")
        self.assertEqual(ran["console"], "series-x")
        ran = self.start({}, console="series-s")
        self.assertEqual(ran["console"], "series-s", "-SeriesS given after F1's choice")
        self.assertNotIn("LEONIDA_MENU_CONSOLE", self.saved(self.menu))

    def test_an_empty_menu_value_still_unsets(self):
        self.start({"LEONIDA_PANEL": "1"})
        self.menu.write_text("LEONIDA_PANEL=\r\n", encoding="utf-8")
        self.assertNotIn("LEONIDA_PANEL", self.start({"LEONIDA_PANEL": "1"})["settings"])

    def test_a_dry_run_writes_neither_file(self):
        self.menu.write_text("LEONIDA_RENDER_SCALE=0.6\r\n", encoding="utf-8")
        self.start({"LEONIDA_RENDER_SCALE": "1"}, dry=True)
        self.assertFalse(self.last.exists())
        self.start({"LEONIDA_RENDER_SCALE": "1"})
        before = self.menu.read_bytes()
        ran = self.start({"LEONIDA_RENDER_SCALE": "0.5"}, dry=True)
        self.assertEqual(ran["settings"]["LEONIDA_RENDER_SCALE"], "0.5")
        self.assertEqual(self.menu.read_bytes(), before)
        self.assertEqual(self.saved(self.last)["LEONIDA_RENDER_SCALE"], "1")


if __name__ == "__main__":
    unittest.main()
