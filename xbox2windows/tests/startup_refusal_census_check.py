#!/usr/bin/env python3
"""tools/startup/refusal_census.py on a synthetic shader cache and stand-in log, through its command line."""

from __future__ import annotations

from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "startup" / "refusal_census.py"

COMPUTE = "00000000000000c1"
GRAPHICS = "00000000000000a1"
GRAPHICS_SAME_CLASS = "00000000000000a2"
PIXEL = "00000000000000b1"
TRANSLATED = "00000000000000d1"
UNUSED = "00000000000000e1"

# Hand-assembled gfx1013 words, from the SOP1 / MUBUF / DS / VOP1 / SOPP bit layouts tools/disasm_rdna2.py reads.
# Each group is one instruction: s_mov_b32 s0, 0x40; buffer_load_dword v5, v6, s[8:11], s0 idxen offset:32;
# ds_swizzle_b32 v2, v2 offset:swizzle(SWAP,1); v_mov_b32_e32 v0, s0; s_endpgm.
SHAPE_PROGRAM = ("be8003ff 00000040 e0302020 00020506 d8d4041f 02000002 7e000200 bf810000")
# The same shape with other registers and immediates, captured behind the 36-byte native header (whose first word
# is not s_inst_prefetch, so gfx2hlsl.strip_header keeps exactly that header). Its refusal offset counts from the
# capture, 0x24 past the header: s_mov_b32 s7, 0x1c0; buffer_load_dword v9, v10, s[8:11], s3 idxen offset:96;
# ds_swizzle_b32 v4, v4 offset:swizzle(SWAP,2); v_mov_b32_e32 v3, s7; s_endpgm.
SHAPE_PROGRAM_CAPTURED = (" ".join(["d5800000"] * 9) +
                          " bfa00003 be8703ff 000001c0 e0302060 0302090a d8d4081f 04000004 7e060207 bf810000")
# The capture of SHAPE_PROGRAM_CAPTURED with harmless v_mov_b32_e32 words appended before s_endpgm, so the native
# capture-relative +0x38 (the ds_swizzle_b32, 0x24 past the header) is also a valid stripped-program boundary: the
# v_mov_b32_e32 at stripped +0x38. Only the producer's coordinate system decides which instruction is meant.
SHAPE_PROGRAM_BOTH = (" ".join(["d5800000"] * 9) +
                      " bfa00003 be8703ff 000001c0 e0302060 0302090a d8d4081f 04000004 " +
                      " ".join(["7e060207"] * 8) + " bf810000")
# s_mov_b32 s0, 0x40; buffer_load_dwordx2 (MUBUF op 0x0d) / buffer_load_dwordx4 (0x0e); v_mov_b32_e32; s_endpgm.
# The two mnemonics differ only in a digit the opcode itself holds.
SHAPE_PROGRAM_X2 = "be8003ff 00000040 e0342020 00020506 7e000200 bf810000"
SHAPE_PROGRAM_X4 = "be8003ff 00000040 e0382020 00020506 7e000200 bf810000"
SHAPE_A = "00000000000000c2"
SHAPE_B = "00000000000000c3"
SHAPE_BOTH = "00000000000000c4"
SHAPE_X2 = "00000000000000c5"
SHAPE_X4 = "00000000000000c6"
SHAPE_GRAPHICS = "00000000000000a9"
SHAPE_RTV = "00000000000000a5"
SHAPE_UNSHAPED = "00000000000000a8"
SHAPE_LOG = "\n".join([
    f"x2w-render compute census key {SHAPE_A}: 9 dispatches, 2 translated",
    f"x2w-render compute census key {SHAPE_B}: 4 dispatches, 0 translated",
]) + "\n"
# The refusing instruction is bold, registers and immediates are kinds, and a register range keeps its width.
SHAPE = ("s_mov_b32 sN, 0xK<br>"
         "buffer_load_dword vN, vN, s[N:N+3], sN idxen offset:K<br>"
         "**ds_swizzle_b32 vN, vN offset:swizzle(SWAP,K)**<br>"
         "v_mov_b32_e32 vN, sN<br>"
         "s_endpgm")

LOG = "\n".join([
    f"x2w-render compute census key {COMPUTE}: 5 dispatches, 0 translated, first refusal: x [00 00 00 00]",
    f"x2w-render compute census key {COMPUTE}: 7 dispatches, 0 translated, first refusal: x [00 00 00 00]",
    f"x2w-draw no RTV translation for {GRAPHICS} (request)",
    f"x2w-draw no RTV translation for {GRAPHICS} (request)",
    f"x2w-render translated ExecuteIndirect Draw refused, shader {GRAPHICS}: no translation",
    f"x2w-render compute census key {TRANSLATED}: 9 dispatches, 9 translated",
    "unrelated line naming 00000000000000e1 without the stand-in prefix",
]) + "\n"


def encoded(words: str) -> bytes:
    return b"".join(struct.pack("<I", int(word, 16)) for word in words.split())


def write_shape_cache(cache: Path) -> None:
    """A compute cache whose two refused keys differ only in registers, immediates and capture layout."""
    (cache / f"req_{SHAPE_A}.c67").write_bytes(encoded(SHAPE_PROGRAM))
    (cache / f"{SHAPE_A}.fail").write_text(
        "native compute +0x10: unsupported instruction ds_swizzle_b32 0xd8d4041f\nmore detail\n")
    (cache / f"req_{SHAPE_B}.c67").write_bytes(encoded(SHAPE_PROGRAM_CAPTURED))
    (cache / f"{SHAPE_B}.fail").write_text(
        "native compute +0x38: unsupported instruction ds_swizzle_b32 0xd8d4081f\n")
    (cache / f"req_{SHAPE_UNSHAPED}.c67").write_bytes(encoded("bf810000"))
    (cache / f"{SHAPE_UNSHAPED}.fail").write_text("stages ['ps']\n")


def write_translator_shape_cache(cache: Path) -> None:
    """A capture whose refusal offset counts from the stripped program (+0x14), not from the capture (+0x38)."""
    (cache / f"req_{SHAPE_B}.c67").write_bytes(encoded(SHAPE_PROGRAM_CAPTURED))
    (cache / f"{SHAPE_B}.fail").write_text(
        "native compute +0x14: unsupported instruction ds_swizzle_b32 0xd8d4081f\n")


def write_native_pc_only_shape_cache(cache: Path) -> None:
    """A native refusal that gives only the capture-relative PC, where the unshifted PC is also a boundary.

    The refusing instruction is the ds_swizzle_b32 at stripped +0x14, i.e. capture +0x38; the stripped program
    also holds a v_mov_b32_e32 at +0x38, so reading the PC unshifted would confidently report the wrong opcode.
    """
    (cache / f"req_{SHAPE_BOTH}.c67").write_bytes(encoded(SHAPE_PROGRAM_BOTH))
    (cache / f"{SHAPE_BOTH}.fail").write_text(
        "native compute +0x38: heap byte window loaded inside a loop\n")


def write_translator_convention_shape_cache(cache: Path) -> None:
    """A translator refusal counts from the stripped program, so its +0x14 names the ds_swizzle_b32."""
    (cache / f"req_{SHAPE_B}.c67").write_bytes(encoded(SHAPE_PROGRAM_CAPTURED))
    (cache / f"{SHAPE_B}.fail").write_text("branch into the middle of a block (+0x14)\n")


def write_other_convention_shape_cache(cache: Path) -> None:
    """A translator refusal whose +0x38 lands only after the header shift: the site is ambiguous, not +0x14."""
    (cache / f"req_{SHAPE_B}.c67").write_bytes(encoded(SHAPE_PROGRAM_CAPTURED))
    (cache / f"{SHAPE_B}.fail").write_text("branch into the middle of a block (+0x38)\n")


def write_numeric_suffix_shape_cache(cache: Path) -> None:
    """Two refusals that differ only in the MUBUF dword-count digit of the mnemonic, which is part of the opcode."""
    for key, program, width in ((SHAPE_X2, SHAPE_PROGRAM_X2, 2), (SHAPE_X4, SHAPE_PROGRAM_X4, 4)):
        (cache / f"req_{key}.c67").write_bytes(encoded(program))
        (cache / f"{key}.fail").write_text(
            "wave reduction in a program with branches: buffer_load_dwordx%d at +0x8 is not proven uniform\n" %
            width)


def write_graphics_shape_cache(cache: Path) -> None:
    """A graphics pair whose refusal names the instruction but no offset, and an RTV variant of the same pair."""
    (cache / f"req_{SHAPE_GRAPHICS}.a").write_bytes(encoded(SHAPE_PROGRAM))
    (cache / f"req_{SHAPE_GRAPHICS}.b").write_bytes(encoded("bf810000"))
    (cache / f"{SHAPE_GRAPHICS}.fail").write_text("operand '-v30' in ds_swizzle_b32\n")
    (cache / f"req_{SHAPE_RTV}.rtv").write_text("rtv1 %d 2\n" % int(SHAPE_GRAPHICS, 16))
    (cache / f"{SHAPE_RTV}.fail").write_text(
        "native compute +0x10: unsupported instruction ds_swizzle_b32 0xd8d4041f\n")


def write_cache(cache: Path) -> None:
    files = {
        f"req_{COMPUTE}.c67": "",
        f"{COMPUTE}.fail": "native compute +0x40: unsupported instruction ds_swizzle_b32\nmore detail\n",
        f"req_{GRAPHICS}.a": "", f"req_{GRAPHICS}.b": "",
        f"{GRAPHICS}.fail": "lane walk of v12 through s[4:5] at 0x30\n",
        f"req_{GRAPHICS_SAME_CLASS}.a": "", f"req_{GRAPHICS_SAME_CLASS}.b": "",
        f"{GRAPHICS_SAME_CLASS}.fail": "lane walk of v3 through s[8:9] at 0x1c\n",
        f"req_{PIXEL}.ps86": "", f"{PIXEL}.fail": "unsupported opcode\n",
        f"req_{TRANSLATED}.c67": "",
        f"{TRANSLATED}.cso": "DXBC",
        f"req_{UNUSED}.c67": "", f"{UNUSED}.fail": "native compute +0x8: unsupported opcode 77\n",
    }
    for name, text in files.items():
        (cache / name).write_text(text)


def write_mesh86_pair(cache: Path, key: str) -> None:
    for suffix in ("m86", "ps86", "root", "stream86"):
        (cache / f"req_{key}.{suffix}").write_bytes(b"source")


class RefusalCensusCli(unittest.TestCase):
    def run_tool(self, *extra: str, logs: tuple[str, ...] = (LOG,),
                 cached_failures: tuple[str, ...] = ()) -> tuple[str, list[list[str]]]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            cache.mkdir()
            write_cache(cache)
            for key in cached_failures:
                (cache / f"{key}.fail").write_text("unsupported opcode\n")
            log_args = []
            for index, content in enumerate(logs):
                log = root / f"stderr-{index}.txt"
                log.write_text(content)
                log_args.extend(["--log", str(log)])
            out_tsv = root / "census.tsv"
            result = subprocess.run([sys.executable, "-I", str(TOOL), "--cache", str(cache), *log_args,
                                     "--out-tsv", str(out_tsv), *extra],
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [line.split("\t") for line in out_tsv.read_text().splitlines()]
        return result.stdout, rows

    def test_rows_weight_each_refused_key_by_the_work_it_blocks(self):
        _, rows = self.run_tool()
        self.assertEqual(rows, [
            ["key", "stage", "class", "weight"],
            [COMPUTE, "compute", "ds_* instruction", "7"],
            [GRAPHICS, "graphics", "lane walk of R through R at H", "2"],
            [GRAPHICS_SAME_CLASS, "graphics", "lane walk of R through R at H", "0"],
            [PIXEL, "mesh86-pixel", "unsupported opcode", "0"],
            [UNUSED, "compute", "unsupported opcode", "0"],
        ])

    def test_report_ranks_classes_by_blocked_weight(self):
        report, _ = self.run_tool()
        ranking = [line.split(" | ")[1] for line in report.splitlines() if line.startswith("| 1 ") or
                   line.startswith("| 2 ") or line.startswith("| 3 ")]
        self.assertEqual(ranking, ["ds_* instruction", "lane walk of R through R at H", "unsupported opcode"])
        self.assertIn("| lane walk of R through R at H | 2 | 2 | graphics |", report)
        self.assertIn("| compute | 2 | 1 | 7 |", report)

    def test_shareable_report_omits_unknown_refusal_text(self):
        report, rows = self.run_tool("--shareable")
        self.assertNotIn("lane walk", report)
        self.assertEqual(rows[2][2], "other (text omitted)")

    def test_stage_summary_keeps_pixel_and_unweighted_keys_visible(self):
        report, _ = self.run_tool()
        self.assertIn("| mesh86-pixel | 1 | 0 | 0 | 1 | 0 |", report)
        self.assertIn("| graphics | 2 | 1 | 2 | 2 | 0 | 0 |", report)

    def test_paired_comparison_reports_distinct_first_refusal_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = root / "before"
            after = root / "after"
            before.mkdir()
            after.mkdir()
            write_cache(before)
            write_cache(after)
            (after / f"{COMPUTE}.fail").unlink()
            (after / f"{COMPUTE}.cso").write_text("DXBC")
            (after / f"{PIXEL}.fail").unlink()
            (after / f"req_{UNUSED}.c67").unlink()
            (after / f"{UNUSED}.fail").unlink()
            log = root / "stderr.txt"
            log.write_text("")
            result = subprocess.run([sys.executable, "-I", str(TOOL), "--cache", str(after),
                                     "--compare-cache", str(before), "--log", str(log),
                                     "--shareable"], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("## Paired census comparison", result.stdout)
        self.assertIn("| 1 | 0 | 5 |", result.stdout)
        self.assertIn("| compute | 2 | 1 | 0 | 1 |", result.stdout)
        self.assertIn("| mesh86-pixel | 1 | 1 | 0 | 0 |", result.stdout)
        self.assertIn("| compute | ds_* instruction | (translated) | 1 |", result.stdout)
        self.assertIn("| mesh86-pixel | other (text omitted) | (unknown / no result evidence) | 1 |", result.stdout)

    def test_request_only_cache_is_not_reported_as_translated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = root / "before"
            after = root / "after"
            before.mkdir()
            after.mkdir()
            key = "00000000000000f1"
            (before / f"req_{key}.m86").write_bytes(b"")
            (after / f"req_{key}.m86").write_bytes(b"")
            (before / f"{key}.fail").write_text("mesh request refused\n")
            log = root / "stderr.txt"
            log.write_text("")
            result = subprocess.run([sys.executable, "-I", str(TOOL), "--cache", str(after),
                                     "--compare-cache", str(before), "--log", str(log),
                                     "--shareable"], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("| mesh86 | other (text omitted) | (unknown / no result evidence) | 1 |", result.stdout)
        self.assertNotIn("| mesh86 | other (text omitted) | (translated) | 1 |", result.stdout)

    def test_partial_mesh86_pair_is_not_reported_as_translated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = root / "before"
            after = root / "after"
            before.mkdir()
            after.mkdir()
            key = "1000000000000001"
            write_mesh86_pair(before, key)
            write_mesh86_pair(after, key)
            (before / f"{key}.fail").write_text("mesh request refused\n")
            (after / f"{key}.ms.cso").write_bytes(b"mesh")
            sys.path.insert(0, str(ROOT / "tools" / "startup"))
            import mesh86_translate
            self.assertIn(int(key, 16), mesh86_translate.pending_keys(after))
            log = root / "stderr.txt"
            log.write_text("")
            result = subprocess.run([sys.executable, "-I", str(TOOL), "--cache", str(after),
                                     "--compare-cache", str(before), "--log", str(log),
                                     "--shareable"], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("| mesh86 | other (text omitted) | (unknown / no result evidence) | 1 |", result.stdout)
        self.assertNotIn("| mesh86 | other (text omitted) | (translated) | 1 |", result.stdout)

    def test_complete_mesh86_pair_is_reported_as_translated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = root / "before"
            after = root / "after"
            before.mkdir()
            after.mkdir()
            key = "1000000000000002"
            write_mesh86_pair(before, key)
            write_mesh86_pair(after, key)
            (before / f"{key}.fail").write_text("mesh request refused\n")
            (after / f"{key}.mesh86.txt").write_text("profile\n")
            (after / f"{key}.ms.cso").write_bytes(b"mesh")
            (after / f"{key}.ps.cso").write_bytes(b"pixel")
            sys.path.insert(0, str(ROOT / "tools" / "startup"))
            import mesh86_translate
            self.assertNotIn(int(key, 16), mesh86_translate.pending_keys(after))
            log = root / "stderr.txt"
            log.write_text("")
            result = subprocess.run([sys.executable, "-I", str(TOOL), "--cache", str(after),
                                     "--compare-cache", str(before), "--log", str(log),
                                     "--shareable"], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("| mesh86 | other (text omitted) | (translated) | 1 |", result.stdout)

    def test_missing_log_is_a_usage_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, "-I", str(TOOL), "--cache", tmp, "--log",
                                     str(Path(tmp) / "absent.txt")], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--log not found", result.stderr)

    def test_compute_weights_count_blocked_dispatches(self):
        log = "\n".join([
            f"x2w-render compute census key {COMPUTE}: 12 dispatches, 10 translated, first refusal: example",
            f"x2w-render compute census key {TRANSLATED}: 12 dispatches, 12 translated",
            f"x2w-render compute census key {UNUSED}: 8 dispatches, first refusal: old format",
            f"x2w-render compute census key {GRAPHICS_SAME_CLASS}: 4 dispatches, 5 translated",
            f"x2w-render key use graphics {GRAPHICS} first frame 1 uses 6",
        ])
        estimates = "\n".join(f"x2w-render key use compute {key} first frame 1 uses 99"
                              for key in (COMPUTE, TRANSLATED, UNUSED))
        _, rows = self.run_tool(logs=(estimates, log), cached_failures=(TRANSLATED,))
        self.assertEqual({row[0]: int(row[3]) for row in rows[1:]}, {
            COMPUTE: 2, TRANSLATED: 0, UNUSED: 8, GRAPHICS: 6, GRAPHICS_SAME_CLASS: 0, PIXEL: 0,
        })

    def test_runtime_refusals_are_cumulative_and_separate(self):
        def line(key: str, reason: str, calls: int) -> str:
            return f"x2w-d3d12 indirect-draw refusal 1: key={key} reason={reason} calls={calls}"

        logs = (
            LOG + "\n".join([
                *(line(GRAPHICS, "missing_guest_root", calls) for calls in (2, 5, 5)),
                *(line(GRAPHICS, "missing_pipeline", calls) for calls in (1, 3, 3)),
                *(line(TRANSLATED, "missing_guest_root", calls) for calls in (1, 4, 4)),
                *(line("0" * 16, "missing_guest_root", calls) for calls in (2, 8, 8)),
            ]),
            "\n".join([line(GRAPHICS, "missing_guest_root", 4),
                       line(TRANSLATED, "missing_guest_root", 6)]),
        )
        report, rows = self.run_tool(logs=logs)
        _, shader_rows = self.run_tool()
        self.assertEqual(rows, shader_rows + [
            [''],
            ["key", "indirect-draw reason", "calls"],
            [TRANSLATED, "missing_guest_root", "6"],
            [GRAPHICS, "missing_guest_root", "5"],
            [GRAPHICS, "missing_pipeline", "3"],
        ])
        self.assertIn("## Runtime indirect-draw refusals", report)
        self.assertIn(f"| {TRANSLATED} | missing_guest_root | 6 |", report)
        self.assertIn(f"| {GRAPHICS} | missing_guest_root | 5 |", report)
        self.assertNotIn("0000000000000000", report)

    def run_shapes(self, *extra: str, cache_writer=write_shape_cache, log: str = SHAPE_LOG) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            cache.mkdir()
            cache_writer(cache)
            log_file = root / "stderr.txt"
            log_file.write_text(log)
            result = subprocess.run([sys.executable, "-I", str(TOOL), "--cache", str(cache),
                                     "--log", str(log_file), "--shapes", *extra],
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_shapes_aggregate_registers_immediates_and_capture_layout(self):
        """Two programs that differ only in register numbers, immediates and the native header share one shape."""
        report = self.run_shapes()
        self.assertIn(SHAPE, report)
        self.assertIn("| 1 | 2 | 11 | compute |", report)
        self.assertIn("Refused keys: 3; keys with a shape: 2; distinct shapes: 1; rows listed: 1.", report)

    def test_shapes_report_unshaped_refusals_by_reason_without_keys(self):
        report = self.run_shapes()
        self.assertIn("| the refusal line names no instruction offset | 1 | 0 | compute |", report)
        for key in (SHAPE_A, SHAPE_B, SHAPE_UNSHAPED):
            self.assertNotIn(key, report)
        self.assertNotIn("d8d4041f", report)  # the refusal line's raw word
        self.assertNotIn("be8003ff", report)  # the program's first raw word

    def test_shapes_place_a_refusal_without_an_offset_by_the_mnemonic_it_names(self):
        report = self.run_shapes(cache_writer=write_graphics_shape_cache, log="")
        self.assertIn(SHAPE, report)
        self.assertIn("| 1 | 2 | 0 | graphics,rtv |", report)
        self.assertIn("Refused keys: 2; keys with a shape: 2; distinct shapes: 1; rows listed: 1.", report)

    def test_shapes_read_a_translator_offset_from_the_stripped_program(self):
        report = self.run_shapes(cache_writer=write_translator_shape_cache, log="")
        self.assertIn(SHAPE, report)
        self.assertIn("| 1 | 1 | 0 | compute |", report)

    def test_shapes_resolve_a_native_pc_in_the_capture_coordinate_system(self):
        """A native PC-only refusal must shift by the header even when the unshifted PC is also a boundary."""
        report = self.run_shapes(cache_writer=write_native_pc_only_shape_cache, log="")
        self.assertIn("**ds_swizzle_b32 vN, vN offset:swizzle(SWAP,K)**", report)
        self.assertNotIn("**v_mov_b32_e32", report)
        self.assertIn("| 1 | 1 | 0 | compute |", report)
        self.assertIn("Refused keys: 1; keys with a shape: 1; distinct shapes: 1; rows listed: 1.", report)

    def test_shapes_read_a_translator_pc_from_the_stripped_program(self):
        """A translator refusal counts from the stripped program: +0x14 is the ds_swizzle_b32, +0x38 is not."""
        report = self.run_shapes(cache_writer=write_translator_convention_shape_cache, log="")
        self.assertIn("**ds_swizzle_b32 vN, vN offset:swizzle(SWAP,K)**", report)
        self.assertIn("| 1 | 1 | 0 | compute |", report)

    def test_shapes_report_an_offset_only_the_other_producer_places_as_ambiguous(self):
        """An offset that lands only after the header shift is a fixed reason row, not the shifted instruction."""
        report = self.run_shapes(cache_writer=write_other_convention_shape_cache, log="")
        self.assertIn("| the refusal offset is an instruction boundary only in the other producer's "
                      "coordinate system | 1 | 0 | compute |", report)
        self.assertNotIn("**ds_swizzle_b32", report)
        self.assertIn("Refused keys: 1; keys with a shape: 0; distinct shapes: 0; rows listed: 0.", report)

    def test_shapes_keep_opcode_suffix_digits_distinct(self):
        """buffer_load_dwordx2 and buffer_load_dwordx4 hold different opcodes and must not share a row."""
        report = self.run_shapes(cache_writer=write_numeric_suffix_shape_cache, log="")
        self.assertIn("**buffer_load_dwordx2 v[N:N+1]", report)
        self.assertIn("**buffer_load_dwordx4 v[N:N+3]", report)
        self.assertIn("buffer_load_dwordx2 at +H is not proven uniform | 1 | 0 | compute |", report)
        self.assertIn("buffer_load_dwordx4 at +H is not proven uniform | 1 | 0 | compute |", report)
        self.assertIn("Refused keys: 2; keys with a shape: 2; distinct shapes: 2; rows listed: 2.", report)

    def test_shapes_without_the_disassembler_is_a_capability_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tool = root / "tools" / "startup" / "refusal_census.py"
            tool.parent.mkdir(parents=True)
            shutil.copy(TOOL, tool)
            shutil.copy(TOOL.parent / "triage_run.py", tool.parent / "triage_run.py")
            cache = root / "cache"
            cache.mkdir()
            write_shape_cache(cache)
            log = root / "stderr.txt"
            log.write_text("")
            result = subprocess.run([sys.executable, "-I", str(tool), "--cache", str(cache), "--log", str(log),
                                     "--shapes"], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1)
        self.assertIn("--shapes needs the translator's RDNA disassembler", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_shapes_need_a_non_negative_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "stderr.txt"
            log.write_text("")
            result = subprocess.run([sys.executable, "-I", str(TOOL), "--cache", tmp, "--log", str(log),
                                     "--shapes", "--shape-window", "-1"],
                                    capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--shape-window must not be negative", result.stderr)


if __name__ == "__main__":
    unittest.main()
