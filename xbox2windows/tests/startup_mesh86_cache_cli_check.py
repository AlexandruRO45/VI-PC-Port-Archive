#!/usr/bin/env python3
"""Pure-Python CLI, path/key/timeout-guard, and atomic-publish suite for tools/startup/mesh86_cache.py."""

from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

ROOT = Path(__file__).resolve().parents[1]
TOOLS_STARTUP = ROOT / "tools" / "startup"
TOOL = TOOLS_STARTUP / "mesh86_cache.py"
sys.path.insert(0, str(TOOLS_STARTUP))
import mesh86_cache  # noqa: E402


VALID_MS_DUMP = """; Resource Bindings:
;
; Name Type Format Dim ID HLSL Bind Count
; ---------------------------------------
; source texture byte r/o T0 t0 1

%1 = call %dx.types.Handle @dx.op.createHandle(i32 57, i8 0, i32 0, i32 0, i1 false)
%2 = call %dx.types.ResRet.i32 @dx.op.rawBufferLoad.i32(i32 139, %dx.types.Handle %1, i32 0, i32 undef, i8 1, i32 4)
call void @dx.op.emitIndices(i32 169, i32 0, i32 0, i32 1, i32 2)
"""

VALID_PS_DUMP = """%1 = call float @dx.op.loadInput.f32(i32 4, i32 0, i32 0, i8 0, i32 undef)
call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 0, float %1)
"""


def _source_envelope(stage: int) -> bytes:
    """Build a synthetic Xbox shader envelope compatible with mesh86_cache.load_request."""
    image = b"FSSM" + bytes(192)
    compressed = zlib.compress(image)
    native = b"XBCH" + struct.pack("<IQQ", 3, len(compressed), len(image)) + compressed
    program = (
        struct.pack("<I", (stage << 16) | 0x65)
        + bytes(20)
        + b"XDAT"
        + struct.pack("<IIIII", 1, 36, 13, 48, len(native))
        + native
    )
    part = b"DXIL" + struct.pack("<I", len(program)) + program
    return b"DXBC" + bytes(16) + struct.pack("<IIII", 1, 36 + len(part), 1, 36) + part


def _desktop_dxbc(stage: int, marker_byte: int = 0) -> bytes:
    """Build a valid desktop DXBC/DXIL container accepted by mesh86_cache.desktop_stage."""
    program = struct.pack("<II4sIII", (stage << 16) | 0x65, 7, b"DXIL", 0, 16, 4) + b"BC\xc0\xde"
    if marker_byte:
        program += struct.pack("<I", marker_byte)
        program = program[:4] + struct.pack("<I", len(program) // 4) + program[8:]
    part = b"DXIL" + struct.pack("<I", len(program)) + program
    return b"DXBC" + bytes(16) + struct.pack("<IIII", 1, 36 + len(part), 1, 36) + part


def _root_blob(constants=((0, 0, 2),), table=False, flags=0, constant_visibility=0, cbv_table=None) -> bytes:
    """A DXBC root signature with constants and optional SRV and CBV tables."""
    params = [(1, c[3] if len(c) > 3 else constant_visibility, struct.pack("<3I", *c[:3])) for c in constants]
    if table:
        params.append((0, 0, struct.pack("<2I", 1, 0) + struct.pack("<5I", 0, 4, 0, 1, 0)))
    if cbv_table is not None:
        params.append((0, cbv_table, struct.pack("<2I", 1, 0) + struct.pack("<5I", 2, 1, 0, 0, 0)))
    header = 24
    table_at = header
    body_at = table_at + 12 * len(params)
    entries, bodies = b"", b""
    for kind, visibility, payload in params:
        if kind == 0:  # the range follows the table header inside the same body
            payload = struct.pack("<2I", 1, body_at + len(bodies) + 8) + payload[8:]
        entries += struct.pack("<3I", kind, visibility, body_at + len(bodies))
        bodies += payload
    rts0 = struct.pack("<6I", 1, len(params), table_at, 0, body_at + len(bodies), flags) + entries + bodies
    part = b"RTS0" + struct.pack("<I", len(rts0)) + rts0
    return b"DXBC" + bytes(16) + struct.pack("<IIII", 1, 36 + len(part), 1, 36) + part


def _write_request(cache_dir: Path, *, with_pixel: bool = True, root: bytes = b"DXBC" + bytes(28)) -> int:
    ms = _source_envelope(13)
    ps = _source_envelope(0) if with_pixel else b""
    stream = bytes(32)
    key = mesh86_cache.request_key(ms, ps, root, stream)
    stem = cache_dir / f"req_{key:016x}"
    for suffix, data in zip((".m86", ".ps86", ".root", ".stream86"), (ms, ps, root, stream)):
        stem.with_suffix(suffix).write_bytes(data)
    return key


def _make_fake_dxc(directory: Path, name: str, script_body: str) -> Path:
    py_script = directory / f"{name}.py"
    py_script.write_text(script_body, encoding="utf-8")
    if os.name == "nt":
        wrapper = directory / f"{name}.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" -B "{py_script}" %*\r\n', encoding="utf-8")
        return wrapper
    wrapper = directory / f"{name}.sh"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" -B "{py_script}" "$@"\n', encoding="utf-8")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    return wrapper


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            rc = mesh86_cache.main(argv)
        except SystemExit as exc:
            code = exc.code
            rc = 0 if code is None else (int(code) if isinstance(code, int) else 1)
            if not isinstance(code, (type(None), int)):
                stderr.write(f"{code}\n")
    return rc, stdout.getvalue(), stderr.getvalue()


class Mesh86CacheCliTests(unittest.TestCase):
    def test_positive_inspect_publish_and_prove_root_srv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            cache.mkdir()
            key = _write_request(cache, with_pixel=True)
            ms_cso = root / "desktop.ms.cso"
            ps_cso = root / "desktop.ps.cso"
            ms_cso.write_bytes(_desktop_dxbc(13))
            ps_cso.write_bytes(_desktop_dxbc(0))

            # Inspect mode via main(argv) -> 0.
            rc, stdout, stderr = _run_cli([str(cache), f"{key:016x}"])
            self.assertEqual(rc, 0, stderr)
            self.assertEqual(stderr, "")
            self.assertIn(f"{key:016x}: MS", stdout)

            # Publish mode without --prove-root-srv.
            rc, stdout, stderr = _run_cli([str(cache), f"{key:016x}", "--mesh", str(ms_cso), "--pixel", str(ps_cso)])
            self.assertEqual(rc, 0, stderr)
            self.assertEqual(stderr, "")
            self.assertIn("published desktop stages", stdout)
            ready = cache / f"{key:016x}.mesh86.txt"
            self.assertTrue(ready.read_text(encoding="ascii").startswith("x2w-mesh86 1 "))
            self.assertEqual(
                sorted(p.name for p in cache.iterdir()),
                sorted([
                    f"{key:016x}.mesh86.txt",
                    f"{key:016x}.ms.cso",
                    f"{key:016x}.ps.cso",
                    f"req_{key:016x}.m86",
                    f"req_{key:016x}.ps86",
                    f"req_{key:016x}.root",
                    f"req_{key:016x}.stream86",
                ]),
            )

            # Publish mode with --prove-root-srv and timeout=30 verification.
            fake_dxc = _make_fake_dxc(
                root,
                "fake_dxc",
                "import sys\n"
                "target = sys.argv[-1]\n"
                f"print({VALID_MS_DUMP!r} if target.endswith('ms') else {VALID_PS_DUMP!r})\n",
            )
            real_run = subprocess.run
            observed_timeouts = []

            def spy_run(*args, **kwargs):
                observed_timeouts.append(kwargs.get("timeout"))
                return real_run(*args, **kwargs)

            with mock.patch.object(mesh86_cache.subprocess, "run", side_effect=spy_run):
                rc, stdout, stderr = _run_cli([
                    str(cache),
                    f"{key:016x}",
                    "--mesh",
                    str(ms_cso),
                    "--pixel",
                    str(ps_cso),
                    "--prove-root-srv",
                    str(fake_dxc),
                ])
            self.assertEqual(rc, 0, stderr)
            self.assertEqual(stderr, "")
            self.assertEqual(observed_timeouts, [30, 30])
            marker_text = ready.read_text(encoding="ascii")
            self.assertTrue(marker_text.startswith("x2w-mesh86 2 "))
            self.assertTrue(marker_text.endswith(" srv 0 0 4\n"))

            # Subprocess positive smoke test.
            proc = subprocess.run(
                [sys.executable, "-B", str(TOOL), str(cache), f"{key:016x}"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stderr, "")
            self.assertIn(f"{key:016x}: MS", proc.stdout)

    def test_heap_buffer_window(self):
        def bindings(*rows):
            return ("; Resource Bindings:\n;\n; Name Type Format Dim ID HLSL Bind Count\n; ----------\n"
                    + "".join(f"; {row}\n" for row in rows) + ";\n")

        entry = "Entry cbuffer NA NA CB0 cb0 1"
        mesh = (bindings() + "define void @mesh() {\n"
                "  call void @dx.op.emitIndices(i32 169, i32 0, i32 0, i32 1, i32 2)\n  ret void\n}\n")

        def read(handle, index, sampler="false", kind=10, props=1033):
            # One heap read: handle %h, annotation %h+1, BufferLoad %h+2. props 1033 is 4 x F32, 1029 4 x U32.
            return (
                f"  %{handle} = call %dx.types.Handle @dx.op.createHandleFromHeap(i32 218, i32 {index}, i1 {sampler}, "
                "i1 false)  ; CreateHandleFromHeap(index,samplerHeap,nonUniformIndex)\n"
                f"  %{handle + 1} = call %dx.types.Handle @dx.op.annotateHandle(i32 216, %dx.types.Handle %{handle}, "
                f"%dx.types.ResourceProperties {{ i32 {kind}, i32 {props} }})  ; AnnotateHandle(res,props)  "
                f"resource: {'TypedBuffer<4xF32>' if kind == 10 else 'RWTypedBuffer<4xF32>'}\n"
                f"  %{handle + 2} = call %dx.types.ResRet.f32 @dx.op.bufferLoad.f32(i32 68, "
                f"%dx.types.Handle %{handle + 1}, i32 0, i32 undef)\n"
            )

        def pixel(index_lines, index, rows=(entry,), **kwargs):
            return (bindings(*rows) + "define void @main() {\n" + index_lines + read(7, index, **kwargs)
                    + "  ret void\n}\n")

        clamped = ("  %5 = call i32 @dx.op.binary.i32(i32 40, i32 %4, i32 1)  ; UMin(a,b)\n"
                   "  %6 = add i32 %5, 4\n")
        mixed = (bindings(entry) + "define void @main() {\n" + read(7, "4") + read(10, "5", props=1029)
                 + "  ret void\n}\n")
        wide = _root_blob(table=True)
        cases = (
            ("clamped", pixel(clamped, "%6"), (4, 2), None, "f32"),
            ("constant", pixel("", "5"), (5, 1), None, "f32"),
            ("uint", pixel("", "4", props=1029), (4, 1), None, "u32"),
            ("no cbuffer", pixel("", "4", rows=()), (4, 1), None, "f32"),
            ("unused table", pixel("", "4"), (4, 1), None, "f32", wide),
            ("outside", pixel(clamped, "%6"), (4, 1), "leaves the window 4+1", None),
            ("unbounded", pixel("  %6 = add i32 %4, 4\n", "%6"), (4, 2), "neither a constant", None),
            ("sampler", pixel("", "4", sampler="true"), (4, 1), "sampler-heap", None),
            ("uav", pixel("", "4", kind=4106), (4, 1), "typed buffer SRV", None),
            ("half", pixel("", "4", props=1032), (4, 1), "32-bit float, uint or int", None),
            ("mixed", mixed, (4, 2), "mix read types", None),
            ("limit", pixel("", "4"), (0, 65), "runtime limits", None),
            ("other cbuffer", pixel("", "4", rows=("Other cbuffer NA NA CB0 cb1 1",)), (4, 1),
             "outside the root constants", None),
            ("table texture", pixel("", "4", rows=(entry, "t texture f32 buf T0 t0,space1 1")), (4, 1),
             "outside the root constants", None, wide),
            # D3D12 lets disjoint visibilities share b0: with mesh-only constants, the pixel stage's cb0 is the
            # pixel-only CBV table, which the runtime leaves unset.
            ("split visibility", pixel("", "4"), (4, 1), "outside the root constants", None,
             _root_blob(constants=((0, 0, 2, 7),), cbv_table=5)),
            ("pixel constants", pixel("", "4"), (4, 1), None, "f32", _root_blob(constants=((0, 0, 2, 5),), cbv_table=7)),
        )
        for name, dump, window, refusal, read_type, *request_root in cases:
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cache = root / "cache"
                cache.mkdir()
                key = _write_request(cache, with_pixel=True, root=request_root[0] if request_root else _root_blob())
                ms_cso, ps_cso = root / "desktop.ms.cso", root / "desktop.ps.cso"
                ms_cso.write_bytes(_desktop_dxbc(13))
                ps_cso.write_bytes(_desktop_dxbc(0))
                fake_dxc = _make_fake_dxc(
                    root, "fake_dxc",
                    "import sys\n"
                    "target = sys.argv[-1]\n"
                    f"print({mesh!r} if target.endswith('ms') else {dump!r})\n",
                )
                argv = [str(cache), f"{key:016x}", "--mesh", str(ms_cso), "--pixel", str(ps_cso),
                        "--heap-buffer", str(window[0]), str(window[1]), "--dxc", str(fake_dxc)]
                rc, _, stderr = _run_cli(argv)
                ready = cache / f"{key:016x}.mesh86.txt"
                if refusal:
                    self.assertEqual(rc, 1)
                    self.assertIn(refusal, stderr)
                    self.assertFalse(ready.exists())
                else:
                    self.assertEqual(rc, 0, stderr)
                    marker = ready.read_text(encoding="ascii")
                    self.assertTrue(marker.startswith("x2w-mesh86 3 "), marker)
                    self.assertTrue(marker.endswith(f" heap-buffer {window[0]} {window[1]} {read_type} constants-only\n"),
                                    marker)
                # --heap-buffer and --dxc go together, and both require --mesh.
                for partial in (argv[:-2], argv[:6] + argv[-2:], [str(cache), f"{key:016x}", "--heap-buffer", "4", "2"]):
                    rc, _, stderr = _run_cli(partial)
                    self.assertEqual(rc, 1)
                    self.assertNotIn("Traceback", stderr)

    def test_root_constants_proof(self):
        header = "; Resource Bindings:\n;\n; Name Type Format Dim ID HLSL Bind Count\n; ----------\n"
        constants = "; Entry cbuffer NA NA CB0 cb0 1\n"
        table_read = "; Table texture f32 buf T0 t0,space1 1\n"
        heap_read = ("  %1 = call %dx.types.Handle @dx.op.createHandleFromHeap("
                     "i32 218, i32 2, i1 true, i1 false)\n")
        for name, flags, visibility, bindings, instructions, refusal in (
            ("unused table", 0, 0, constants, "", None),
            ("table read", 0, 0, constants + table_read, "", "outside the root constants"),
            ("heap read", 0, 0, constants, heap_read, "excludes resource and sampler heap reads"),
            ("heap root", 0x400, 0, constants, "", "without direct heap indexing"),
            ("mesh-only constants used in pixel", 0, 7, constants, "", "outside the root constants"),
        ):
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                key = _write_request(work, root=_root_blob(table=True, flags=flags, constant_visibility=visibility))
                ms, ps = work / "mesh.cso", work / "pixel.cso"
                ms.write_bytes(_desktop_dxbc(13))
                ps.write_bytes(_desktop_dxbc(0))
                dump = header + bindings + ";\ndefine void @main() {\n" + instructions + "  ret void\n}\n"
                dxc = _make_fake_dxc(work, "fake_dxc", f"print({dump!r})\n")
                rc, _, stderr = _run_cli([str(work), f"{key:016x}", "--mesh", str(ms), "--pixel", str(ps),
                                          "--prove-root-constants", str(dxc)])
                marker = work / f"{key:016x}.mesh86.txt"
                if refusal:
                    self.assertEqual(rc, 1)
                    self.assertIn(refusal, stderr)
                    self.assertFalse(marker.exists())
                else:
                    self.assertEqual(rc, 0, stderr)
                    self.assertTrue(marker.read_text().startswith("x2w-mesh86 4 "))

    def test_key_range_and_argparse_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            cache.mkdir()

            # Missing args / invalid hex -> non-zero SystemExit without traceback.
            for bad_argv, expected_substr in (
                ([], "required"),
                ([str(cache), "not_hex"], "invalid"),
            ):
                with self.subTest(bad_argv=bad_argv):
                    rc, _, stderr = _run_cli(bad_argv)
                    self.assertNotEqual(rc, 0)
                    self.assertIn(expected_substr, stderr.lower())
                    self.assertNotIn("Traceback", stderr)

            # Out-of-range 64-bit keys -> exit 1 without touching cache files.
            for bad_key in ("-1", "10000000000000000", "1ffffffffffffffff"):
                with self.subTest(bad_key=bad_key):
                    rc, _, stderr = _run_cli([str(cache), bad_key])
                    self.assertEqual(rc, 1)
                    self.assertIn("64-bit", stderr)
                    self.assertNotIn("Traceback", stderr)

            # Boundary 64-bit keys (0 and 2^64-1) pass the range check and only fail on missing req files.
            for boundary_key in ("0", "ffffffffffffffff"):
                with self.subTest(boundary_key=boundary_key):
                    rc, _, stderr = _run_cli([str(cache), boundary_key])
                    self.assertEqual(rc, 1)
                    self.assertNotIn("64-bit", stderr)
                    self.assertNotIn("Traceback", stderr)

    def test_cache_and_input_path_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            cache.mkdir()
            key = _write_request(cache, with_pixel=True)
            valid_ms = root / "ms.cso"
            valid_ps = root / "ps.cso"
            valid_ms.write_bytes(_desktop_dxbc(13))
            valid_ps.write_bytes(_desktop_dxbc(0))
            regular_file = root / "not_a_dir.bin"
            regular_file.write_bytes(b"data")
            dir_path = root / "a_dir"
            dir_path.mkdir()

            # Cache missing or regular file -> exit 1.
            for bad_cache in (root / "missing_cache", regular_file):
                with self.subTest(bad_cache=bad_cache):
                    rc, _, stderr = _run_cli([str(bad_cache), f"{key:016x}"])
                    self.assertEqual(rc, 1)
                    self.assertIn("cache directory", stderr)
                    self.assertNotIn("Traceback", stderr)

            # --pixel or --prove-root-srv without --mesh -> exit 1.
            for extra_args in (["--pixel", str(valid_ps)], ["--prove-root-srv", str(valid_ms)]):
                with self.subTest(extra_args=extra_args):
                    rc, _, stderr = _run_cli([str(cache), f"{key:016x}", *extra_args])
                    self.assertEqual(rc, 1)
                    self.assertIn("--mesh", stderr)
                    self.assertNotIn("Traceback", stderr)

            # Missing or directory paths for --mesh, --pixel, --prove-root-srv -> exit 1.
            cases = (
                (["--mesh", str(root / "missing.cso")], "--mesh"),
                (["--mesh", str(dir_path)], "--mesh"),
                (["--mesh", str(valid_ms), "--pixel", str(root / "missing.cso")], "--pixel"),
                (["--mesh", str(valid_ms), "--pixel", str(dir_path)], "--pixel"),
                (["--mesh", str(valid_ms), "--pixel", str(valid_ps), "--prove-root-srv", str(root / "missing_dxc")], "--prove-root-srv"),
                (["--mesh", str(valid_ms), "--pixel", str(valid_ps), "--prove-root-srv", str(dir_path)], "--prove-root-srv"),
            )
            for extra_args, opt in cases:
                with self.subTest(opt=opt, extra_args=extra_args):
                    rc, _, stderr = _run_cli([str(cache), f"{key:016x}", *extra_args])
                    self.assertEqual(rc, 1)
                    self.assertIn(opt, stderr)
                    self.assertNotIn("Traceback", stderr)

    def test_timeout_subprocess_struct_and_atomic_preservation_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            cache.mkdir()
            key = _write_request(cache, with_pixel=True)
            ms_cso = root / "ms.cso"
            ps_cso = root / "ps.cso"
            ms_cso.write_bytes(_desktop_dxbc(13, marker_byte=1))
            ps_cso.write_bytes(_desktop_dxbc(0, marker_byte=1))

            # Publish initial valid artifacts so we can verify preservation on subsequent failures.
            rc, _, stderr = _run_cli([str(cache), f"{key:016x}", "--mesh", str(ms_cso), "--pixel", str(ps_cso)])
            self.assertEqual(rc, 0, stderr)
            ready = cache / f"{key:016x}.mesh86.txt"
            ms_out = cache / f"{key:016x}.ms.cso"
            ps_out = cache / f"{key:016x}.ps.cso"
            prev_ready = ready.read_bytes()
            prev_ms = ms_out.read_bytes()
            prev_ps = ps_out.read_bytes()
            expected_entries = sorted(p.name for p in cache.iterdir())

            # Replace desktop inputs with distinct valid bytes to detect any partial write on failure.
            ms_cso.write_bytes(_desktop_dxbc(13, marker_byte=2))
            ps_cso.write_bytes(_desktop_dxbc(0, marker_byte=2))

            failing_dxc = _make_fake_dxc(root, "fail_dxc", "import sys\nsys.exit(7)\n")
            with mock.patch.object(
                mesh86_cache.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(cmd="dxc", timeout=30),
            ):
                rc, _, stderr = _run_cli([
                    str(cache),
                    f"{key:016x}",
                    "--mesh",
                    str(ms_cso),
                    "--pixel",
                    str(ps_cso),
                    "--prove-root-srv",
                    str(failing_dxc),
                ])
            self.assertEqual(rc, 1)
            self.assertNotIn("Traceback", stderr)
            self.assertEqual(ready.read_bytes(), prev_ready)
            self.assertEqual(ms_out.read_bytes(), prev_ms)
            self.assertEqual(ps_out.read_bytes(), prev_ps)
            self.assertEqual(sorted(p.name for p in cache.iterdir()), expected_entries)

            # Real failing subprocess (--prove-root-srv non-zero exit) preserves existing artifacts.
            rc, _, stderr = _run_cli([
                str(cache),
                f"{key:016x}",
                "--mesh",
                str(ms_cso),
                "--pixel",
                str(ps_cso),
                "--prove-root-srv",
                str(failing_dxc),
            ])
            self.assertEqual(rc, 1)
            self.assertNotIn("Traceback", stderr)
            self.assertEqual(ready.read_bytes(), prev_ready)
            self.assertEqual(ms_out.read_bytes(), prev_ms)
            self.assertEqual(ps_out.read_bytes(), prev_ps)
            self.assertEqual(sorted(p.name for p in cache.iterdir()), expected_entries)

            # struct.error and ValueError in load_request exit 1 without traceback.
            with mock.patch.object(mesh86_cache, "load_request", side_effect=struct.error("short unpack")):
                rc, _, stderr = _run_cli([str(cache), f"{key:016x}"])
            self.assertEqual(rc, 1)
            self.assertIn("short unpack", stderr)
            self.assertNotIn("Traceback", stderr)

            # Subprocess negative smoke test.
            proc = subprocess.run(
                [sys.executable, "-B", str(TOOL), str(cache), "10000000000000000"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("64-bit", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
