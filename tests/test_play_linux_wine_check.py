"""scripts/play-linux.sh says when its Wine watches the title's memory with a signal per page.

    python -I tests/test_play_linux_wine_check.py

Wine 11 and Proton's Wine track write-watched pages in the kernel (userfaultfd and PAGEMAP_SCAN, Linux 6.7 or newer);
older Wine takes a signal at every first write (docs/linux.md, "Which Wine"). The launcher runs here with a stand-in
`wine` and `uname` on PATH, a stand-in ntdll.so beside the stand-in Wine where a case needs one, and placeholder
runtime and VKD3D-Proton files: no Wine, GPU or game files. POSIX only.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "play-linux.sh"
SH = shutil.which("sh") if os.name == "posix" else None
NOTE = "watches the title's memory with a signal per page"


@unittest.skipUnless(SH, "POSIX shell required")
class PlayLinuxWineCheckTest(unittest.TestCase):
    def run_launcher(self, version, kernel, ntdll=None, extra=None):
        """stderr of one launch with `wine --version` printing `version`, `uname -r` printing `kernel` and, unless
        `ntdll` is None, an ntdll.so of those bytes where a Wine installed under the stand-in's root keeps it."""
        with tempfile.TemporaryDirectory(prefix="linux-wine-check-test-") as directory:
            root = Path(directory)
            (root / "prefix" / "drive_c" / "windows" / "system32").mkdir(parents=True)
            bin_dir = root / "wine-root" / "bin"
            bin_dir.mkdir(parents=True)
            wine = bin_dir / "wine"
            wine.write_text(f'#!/bin/sh\nif [ "$1" = --version ]; then echo "{version}"; fi\nexit 0\n',
                            encoding="utf-8", newline="\n")
            uname = bin_dir / "uname"
            uname.write_text(f'#!/bin/sh\necho "{kernel}"\n', encoding="utf-8", newline="\n")
            for tool in (wine, uname):
                tool.chmod(0o755)
            if ntdll is not None:
                unix = root / "wine-root" / "lib" / "wine" / "x86_64-unix"
                unix.mkdir(parents=True)
                (unix / "ntdll.so").write_bytes(ntdll)
            game = root / "placeholder-title"
            runtime = root / "placeholder-runtime"
            vkd3d = root / "vkd3d"
            vkd3d.mkdir()
            for name in (game, runtime, vkd3d / "d3d12.dll", vkd3d / "d3d12core.dll"):
                name.touch()
            env = {
                "PATH": str(bin_dir) + os.pathsep + os.defpath,
                "HOME": str(root),
                "LEONIDA_WINEPREFIX": str(root / "prefix"),
                "LEONIDA_RUNTIME": str(runtime),
                "LEONIDA_VKD3D": str(vkd3d),
            }
            env.update(extra or {})
            result = subprocess.run([SH, str(LAUNCHER), str(game)], env=env,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return result.stderr

    def assert_note(self, stderr, said):
        (self.assertIn if said else self.assertNotIn)(NOTE, stderr)

    def test_wine_before_11_is_named(self):
        for version in ("wine-9.0 (Ubuntu 9.0~repack-4build3)", "wine-10.0", "wine-10.20 (Staging)"):
            with self.subTest(version=version):
                stderr = self.run_launcher(version, "6.18.44-generic")
                self.assert_note(stderr, True)
                self.assertIn(version, stderr)

    def test_wine_11_and_newer_on_a_new_kernel_says_nothing(self):
        for version in ("wine-11.0", "wine-11.23", "wine-12.1 (Staging)"):
            with self.subTest(version=version):
                self.assert_note(self.run_launcher(version, "6.18.44-generic"), False)

    def test_a_kernel_before_6_7_is_named_even_with_wine_11(self):
        for kernel in ("6.6.58-1-lts", "5.15.0-130-generic"):
            with self.subTest(kernel=kernel):
                self.assert_note(self.run_launcher("wine-11.0", kernel), True)
        self.assert_note(self.run_launcher("wine-11.0", "6.7.0"), False)
        self.assert_note(self.run_launcher("wine-11.0", "7.3.1-cachyos"), False)

    def test_an_older_wine_whose_ntdll_has_the_kernel_path_says_nothing(self):
        # Proton's Wine reports an older version but carries the userfaultfd and PAGEMAP_SCAN path.
        with_path = b"\x7fELF...ioctl(PAGEMAP_SCAN) failed, err %s.\n..."
        self.assert_note(self.run_launcher("wine-10.0", "6.18.44-generic", ntdll=with_path), False)
        self.assert_note(self.run_launcher("wine-10.0", "6.18.44-generic", ntdll=b"\x7fELF..."), True)

    def test_an_unknown_wine_says_nothing(self):
        self.assert_note(self.run_launcher("wine-test", "6.18.44-generic"), False)
        self.assert_note(self.run_launcher("", "6.18.44-generic"), False)

    def test_leonida_wine_check_0_leaves_it_out(self):
        stderr = self.run_launcher("wine-9.0", "6.18.44-generic", extra={"LEONIDA_WINE_CHECK": "0"})
        self.assert_note(stderr, False)


if __name__ == "__main__":
    unittest.main()
