#!/usr/bin/env python3
"""Unit and integration checks for the stack_args fuzz area: stack arguments of internal callees.

The generator in tools/fuzz_cpu.py emits callers that write the fifth to eighth stack arguments
at [RSP+20h]..[RSP+38h] before calling shared unexported callees, and this file replays each
caller's plan as a Python reference: the callee models below mirror the generated assembly, and
the slot values are truncated to the width the caller writes before the model reads them.
"""

import argparse
import ctypes
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
TOOL = TOOLS_DIR / "fuzz_cpu.py"
sys.path.insert(0, str(TOOLS_DIR))

import fuzz_cpu  # noqa: E402

MASK = (1 << 64) - 1
SEED = "0x57A6"
COUNT = 24
# Per callee kind, the (width, entry RSP offset) pairs its assembly reads. fwd and rec read their
# incoming arguments through a frame, so their offsets are frame-shifted to entry RSP+0x60 and up.
CALLEE_READS = {
    "sum64": {(8, 0x28), (8, 0x30)},
    "mix32": {(8, 0x28), (4, 0x30)},
    "narrow": {(4, 0x28), (1, 0x38), (2, 0x40)},
    "eight": {(8, 0x28), (8, 0x30), (8, 0x38), (8, 0x40)},
    "branch": {(8, 0x28), (8, 0x30)},
    "scratch": {(8, 0x28)},
    "fwd": {(4, 0x60), (8, 0x68), (1, 0x70)},
    "rec": {(8, 0x60)},
}
# The base offset of the first incoming stack argument in each callee's reads.
CALLEE_BASE = {kind: 0x60 if kind in ("fwd", "rec") else 0x28 for kind in CALLEE_READS}


def _run_main(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            code = fuzz_cpu.main(argv)
        except SystemExit as exc:
            code = exc.code
            if not isinstance(code, int):
                if code is not None:
                    stderr.write(f"{code}\n")
                code = 0 if code is None else 1
    return code, stdout.getvalue(), stderr.getvalue()


def eval_expr(expr, x, y, prev):
    """The value of a stack_args_plan expression, masked to 64 bits like the generated code."""
    op = expr[0]
    if op == "const":
        return expr[1] & MASK
    if len(expr) == 1:
        if op == "x":
            return x & MASK
        if op == "y":
            return y & MASK
        if op == "prev":
            if prev is None:
                raise ValueError("a stack argument expression reads the previous result before any call")
            return prev & MASK
        raise ValueError(f"unknown stack argument expression {expr!r}")
    if op in ("add2", "xor2", "sub2"):
        left = eval_expr((expr[1],), x, y, prev)
        right = eval_expr((expr[2],), x, y, prev)
        if op == "add2":
            return (left + right) & MASK
        if op == "xor2":
            return (left ^ right) & MASK
        return (left - right) & MASK
    base = eval_expr((expr[1],), x, y, prev)
    if op == "add":
        return (base + expr[2]) & MASK
    if op == "xor":
        return (base ^ expr[2]) & MASK
    if op == "sub":
        return (base - expr[2]) & MASK
    if op == "and":
        return (base & expr[2]) & MASK
    if op == "shr":
        return (base >> expr[2]) & MASK
    if op == "mul":
        return (base * expr[2]) & MASK
    raise ValueError(f"unknown stack argument expression {expr!r}")


def callee_model(kind, args, slots):
    """The value a callee returns for register arguments (a, b, c, d) and stack slots (e, f, g, h).

    Slots are the values the caller wrote, already truncated to the width it wrote; a slot the
    callee never reads is 0. The models mirror the generated assembly line for line.
    """
    a, b, c, d = args
    if kind == "sum64":
        e, f = slots[0], slots[1]
        return (a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f) & MASK
    if kind == "mix32":
        e, f = slots[0], slots[1]
        return (((a ^ b) + 3 * c + 7 * (f & 0xFFFFFFFF)) ^ e) & MASK
    if kind == "narrow":
        e, g, h = slots[0], slots[2], slots[3]
        return (11 * (g & 0xFF) + 13 * (h & 0xFFFF) + (e & 0xFFFFFFFF) + a) & MASK
    if kind == "eight":
        e, f, g, h = slots
        return (a + 3 * b + 5 * c + 7 * d + 9 * e + 11 * f + 13 * g + 15 * h) & MASK
    if kind == "branch":
        e, f = slots[0], slots[1]
        return ((e + a) if a >= b else (f + b)) & MASK
    if kind == "scratch":
        return (((slots[0] + a) & MASK) ^ b) & MASK
    if kind == "fwd":
        # The fifth and sixth arguments reach mix32 swapped: mix32's e is this f, its f is this e.
        e, f, g = slots[0], slots[1], slots[2]
        return (callee_model("mix32", args, (f, e)) + 7 * (g & 0xFF)) & MASK
    if kind == "rec":
        n, acc, step = a & 0x1F, b, slots[0]
        while n:
            acc = (acc + step) & MASK
            step = (3 * step) & MASK
            n -= 1
        return acc
    raise ValueError(f"unknown stack callee {kind!r}")


def reference(seed, index, x, y, *, swap_slots=False):
    """(return value, {output offset: qword}) for fuzz_stack_<index> on (x, y).

    With swap_slots, the fifth and sixth stack arguments of every call with at least two slots
    exchange places, which is what the planted swap_stack_args fault does to the translation.
    """
    plan = _plan(seed, index)
    prev = None
    saved = None
    out = {}
    result = None
    for position, call in enumerate(plan["calls"]):
        args = [eval_expr(expr, x, y, prev) for expr in call["args"]]
        if call["alt_slots"] is not None:
            exprs = call["slots"] if (x & 1) else call["alt_slots"]
        else:
            exprs = call["slots"]
        slots = []
        for width, expr in zip(fuzz_cpu.STACK_DEMANDS[call["callee"]], exprs):
            if width:
                slots.append(eval_expr(expr, x, y, prev) & ((1 << (8 * width)) - 1))
            else:
                slots.append(0)
        if swap_slots and len(slots) >= 2:
            slots[0], slots[1] = slots[1], slots[0]
        value = callee_model(call["callee"], args, slots)
        prev = value
        if plan["recipe"] == "pair" and position == 0:
            out[0] = value
            saved = value
        elif position == len(plan["calls"]) - 1:
            if plan["recipe"] == "pair":
                result = (saved ^ value) & MASK
                out[8] = result
            else:
                result = value
                out[0] = value
    return result, out


def expected_buffer(seed, index, x, y, *, swap_slots=False):
    """The 288-byte output buffer a call leaves behind, with the untouched bytes still 0x5A."""
    result, out = reference(seed, index, x, y, swap_slots=swap_slots)
    buffer = bytearray(b"\x5a" * 288)
    for offset, value in out.items():
        buffer[16 + offset:16 + offset + 8] = struct.pack("<Q", value)
    return result, bytes(buffer)


def _stack_reads(lines):
    """The (width, entry RSP offset) pairs a callee reads, ignoring stores to its own slots."""
    widths = {"QWORD": 8, "DWORD": 4, "WORD": 2, "BYTE": 1}
    reads = set()
    for line in lines:
        if "[rsp+" not in line:
            continue
        # A plain MOV to a memory operand writes the slot; every other form reads it.
        if line.startswith("mov ") and " PTR [rsp+" in line.split(",", 1)[0]:
            continue
        match = re.search(r"\b(QWORD|DWORD|WORD|BYTE) PTR \[rsp\+([0-9a-fA-F]+)h\]", line)
        if match:
            reads.add((widths[match.group(1)], int(match.group(2), 16)))
    return reads


_PLAN_CACHE: dict[tuple[int, int], dict] = {}


def _plan(seed, index):
    key = (seed, index)
    if key not in _PLAN_CACHE:
        _PLAN_CACHE[key] = fuzz_cpu.stack_args_plan(seed, index)
    return _PLAN_CACHE[key]


class StackArgsGeneratorTests(unittest.TestCase):
    def test_area_and_mutant_registered(self) -> None:
        self.assertIn("stack_args", fuzz_cpu.AREAS)
        self.assertEqual(fuzz_cpu.AREAS["stack_args"][1], "cpu_fuzz_stack_args")
        self.assertIs(fuzz_cpu.AREAS["stack_args"][0], fuzz_cpu.generate_stack_args)
        self.assertIn("stack_args", fuzz_cpu.MUTANTS)
        self.assertEqual(fuzz_cpu.MUTANTS["stack_args"][0], "swap_stack_args")
        self.assertIs(fuzz_cpu.MUTANTS["stack_args"][1], fuzz_cpu.plant_swap_stack_args)

    def test_generator_deterministic_and_covers_widths_slots_recipes_and_sharing(self) -> None:
        seed = int(SEED, 0)
        a = fuzz_cpu.generate_stack_args(seed, COUNT)
        b = fuzz_cpu.generate_stack_args(seed, COUNT)
        c = fuzz_cpu.generate_stack_args(seed + 1, COUNT)
        self.assertEqual([fn.asm() for fn in a], [fn.asm() for fn in b])
        self.assertNotEqual([fn.asm() for fn in a], [fn.asm() for fn in c])

        joined = "\n".join(fn.asm() for fn in a)
        for ptr_tok in ("BYTE PTR", "WORD PTR", "DWORD PTR", "QWORD PTR"):
            self.assertIn(ptr_tok, joined)
        for slot in ("[rsp+20h]", "[rsp+28h]", "[rsp+30h]", "[rsp+38h]"):
            self.assertIn(slot, joined)

        plans = [fuzz_cpu.stack_args_plan(seed, index) for index in range(COUNT)]
        self.assertEqual({plan["recipe"] for plan in plans}, set(fuzz_cpu.STACK_RECIPES))
        direct = {}
        for index, plan in enumerate(plans):
            for call in plan["calls"]:
                direct.setdefault(call["callee"], []).append(index)
        self.assertEqual(set(direct), set(fuzz_cpu.STACK_POOL))
        for kind, users in direct.items():
            self.assertGreaterEqual(len(users), 2, f"callee {kind} is reached by only {len(users)} caller(s)")
        # Both arms of every conditional call write the same widths on every demanded slot.
        for plan in plans:
            for call in plan["calls"]:
                if call["alt_slots"] is None:
                    continue
                demands = fuzz_cpu.STACK_DEMANDS[call["callee"]]
                self.assertEqual([expr is not None for expr in call["slots"]],
                                 [width != 0 for width in demands])
                self.assertEqual([expr is not None for expr in call["alt_slots"]],
                                 [width != 0 for width in demands])

    def test_caller_spill_does_not_overwrite_saved_registers(self) -> None:
        """A pair caller spills the first result at [rsp+40h], which is the saved-RDI slot in
        the plain three-push frame; the pair frame must keep that slot free and RSP 8 mod 16
        at every call."""
        functions = fuzz_cpu.generate_stack_args(int(SEED, 0), COUNT)
        for fn in functions:
            if fn.refused or not fn.export:
                continue
            pushes = [line.split()[1] for line in fn.prolog if line.startswith("push ")]
            sub = next(int(line.split()[2].rstrip("h"), 16)
                       for line in fn.prolog if line.startswith("sub rsp, "))
            saved = {sub + 8 * (len(pushes) - 1 - i) for i in range(len(pushes))}
            self.assertEqual((8 * len(pushes) + sub) % 16, 8,
                             f"{fn.name}: frame misaligned at a call")
            for line in fn.lines:
                match = re.search(r"mov QWORD PTR \[rsp\+([0-9a-fA-F]+)h\], rax", line)
                if match:
                    self.assertNotIn(int(match.group(1), 16), saved,
                                     f"{fn.name}: spill overwrites a saved register")

    def test_callee_reads_match_demands(self) -> None:
        functions = {fn.name: fn for fn in fuzz_cpu.generate_stack_args(int(SEED, 0), COUNT)}
        for kind, want in CALLEE_READS.items():
            fn = functions[f"fuzz_stack_callee_{kind}"]
            self.assertEqual(_stack_reads(fn.lines), want, f"callee {kind} reads differently")
            base = CALLEE_BASE[kind]
            top = max((offset - base) // 8 for _, offset in want)
            demands = tuple(next((width for width, offset in want if offset == base + 8 * slot), 0)
                            for slot in range(top + 1))
            self.assertEqual(demands, fuzz_cpu.STACK_DEMANDS[kind],
                             f"callee {kind} demands {demands}, not {fuzz_cpu.STACK_DEMANDS[kind]}")

    def test_emit_stack_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            asm = Path(tmp) / "stack_args.asm"
            defn = Path(tmp) / "stack_args.def"
            code, out, err = _run_main(["emit", SEED, "12", str(asm), str(defn), "--area", "stack_args"])
            self.assertEqual(code, 0, err)
            self.assertEqual(out, "")
            self.assertEqual(err, "")
            self.assertTrue(defn.read_text(encoding="utf-8").startswith("LIBRARY cpu_fuzz_stack_args\nEXPORTS\n"))
            self.assertIn("fuzz_stack_0 PROC FRAME", asm.read_text(encoding="utf-8"))
            self.assertIn("fuzz_stack_refused_tail_jump_stack_args", defn.read_text(encoding="utf-8"))
            self.assertNotIn("fuzz_stack_callee_sum64", defn.read_text(encoding="utf-8"))

    def test_controls_registered(self) -> None:
        functions = {fn.name: fn for fn in fuzz_cpu.generate_stack_args(int(SEED, 0), COUNT)}
        tail = functions["fuzz_stack_refused_tail_jump_stack_args"]
        uninit = functions["fuzz_stack_refused_uninit_stack_arg"]
        self.assertEqual(tail.refused, "tail jump to a function with stack arguments")
        self.assertEqual(uninit.refused, "stack argument 6 of the call")
        self.assertTrue(tail.export)
        self.assertTrue(uninit.export)
        self.assertIn("jmp fuzz_stack_callee_sum64", tail.lines)
        self.assertNotIn("[rsp+28h]", "\n".join(uninit.lines))

    def test_reference_matches_plan_shapes(self) -> None:
        seed = int(SEED, 0)
        for index in range(COUNT):
            result, out = reference(seed, index, 0x12345678, 0x9ABCDEF0)
            plan = fuzz_cpu.stack_args_plan(seed, index)
            if plan["recipe"] == "pair":
                self.assertEqual(out[8], result)
                self.assertIn(0, out)
            else:
                self.assertEqual(out, {0: result})

    def test_swapped_reference_differs(self) -> None:
        # The planted fault must be observable: swapping the fifth and sixth arguments changes
        # the result of most callers on ordinary inputs.
        seed = int(SEED, 0)
        inputs = [(0x12345678, 0x9ABCDEF0), (1, 2), (0xFFFFFFFFFFFFFFFF, 0xAAAAAAAAAAAAAAAA),
                  (0x100000001, 0x200000002), (7, 11)]
        differing = 0
        for index in range(COUNT):
            for x, y in inputs:
                if (reference(seed, index, x, y, swap_slots=True)[0]
                        != reference(seed, index, x, y)[0]):
                    differing += 1
                    break
        self.assertGreaterEqual(differing, COUNT // 2, "the swapped reference rarely differs")

    def test_plant_swap_stack_args_mutates_call_sites_only(self) -> None:
        source = (
            "static word fn_ab12(word rcx, word rdx, word r8, word r9, word arg5, word arg6) {\n"
            "    return 0;\n}\n"
            "rax = fn_ab12(rcx, rdx, r8, r9, load<word>(reinterpret_cast<word>(frame + 4)), "
            "load<word>(reinterpret_cast<word>(frame + 12)));\n"
            "rax = fn_cd34(rcx, rdx, r8, r9, load<word>(reinterpret_cast<word>(frame + 4)));\n"
            "return fn_ab12(rcx, rdx, r8, r9, load<word>(reinterpret_cast<word>(frame + 4)), 0);\n"
        )

        class FakeMod:
            @staticmethod
            def translate(_img, _names):
                return source, []

        fuzz_cpu.plant_swap_stack_args(FakeMod, Path("dummy.dll"), [])
        mutated, _ = FakeMod.translate(Path("dummy.dll"), [])
        self.assertIn("static word fn_ab12(word rcx, word rdx, word r8, word r9, word arg5, word arg6)",
                      mutated)
        self.assertIn("rax = fn_ab12(rcx, rdx, r8, r9, load<word>(reinterpret_cast<word>(frame + 12)), "
                      "load<word>(reinterpret_cast<word>(frame + 4)));", mutated)
        self.assertIn("return fn_ab12(rcx, rdx, r8, r9, 0, "
                      "load<word>(reinterpret_cast<word>(frame + 4)));", mutated)
        self.assertIn("rax = fn_cd34(rcx, rdx, r8, r9, load<word>(reinterpret_cast<word>(frame + 4)));",
                      mutated)

        class EmptyMod:
            @staticmethod
            def translate(_img, _names):
                return "// nothing here\n", []

        fuzz_cpu.plant_swap_stack_args(EmptyMod, Path("dummy.dll"), [])
        with self.assertRaisesRegex(SystemExit, "swap_stack_args"):
            EmptyMod.translate(Path("dummy.dll"), [])


class _FakeSymbol:
    """A loaded export that answers from the Python reference, writing the output buffer."""

    def __init__(self, name, behavior, seed):
        self.name = name
        self.behavior = behavior
        self.seed = seed
        self.argtypes = None
        self.restype = None

    def __call__(self, x, y, out):
        index = int(self.name.removeprefix("lifted_fuzz_stack_").removeprefix("fuzz_stack_"))
        result, buffer = expected_buffer(self.seed, index, x, y, swap_slots=self.behavior == "mutant")
        if self.behavior == "lifted_bad" and index == 0:
            result = (result + 1) & MASK
        ctypes.memmove(out, buffer[16:], 272)
        return result


class _FakeLibrary:
    def __init__(self, behavior, seed):
        self.behavior = behavior
        self.seed = seed

    def __getattr__(self, name):
        return _FakeSymbol(name, self.behavior, self.seed)


class StackArgsCheckModeTests(unittest.TestCase):
    def _make_fake_dlls(self, tmp: Path) -> tuple[Path, Path, Path, Path]:
        paths = [tmp / name for name in ("native.dll", "lifted.dll", "o2.dll", "mutant.dll")]
        for path in paths:
            path.write_bytes(b"MZ-placeholder")
        return tuple(paths)  # type: ignore[return-value]

    def _run_check(self, tmp, behaviors, *, control_mode="exact"):
        """Run fuzz_cpu check with fake DLLs; control_mode picks what the fake lifter does."""
        native, lifted, o2, mutant = self._make_fake_dlls(tmp)
        by_path = {str(native): "native", str(lifted): "lifted", str(o2): "o2", str(mutant): "mutant"}
        by_path.update(behaviors)

        def fake_cdll(path):
            return _FakeLibrary(by_path[str(path)], int(SEED, 0))

        class FakeMod:
            @staticmethod
            def translate(_img, names):
                if control_mode == "accept":
                    return "// translated\n", []
                if control_mode == "wrong":
                    raise ValueError("some other reason")
                if control_mode == "wrong_slot":
                    raise ValueError("stack argument 5 of the call at RVA 0x1234 "
                                     "is undefined at entry RSP-0x18")
                if "tail_jump" in names[0]:
                    raise ValueError("tail jump to a function with stack arguments")
                raise ValueError("stack argument 6 of the call at RVA 0x1234 "
                                 "is undefined at entry RSP-0x10")

        argv = ["check", SEED, str(COUNT), str(native), str(lifted), str(o2),
                "--area", "stack_args", "--mutant", str(mutant)]
        with mock.patch.object(fuzz_cpu.ctypes, "CDLL", side_effect=fake_cdll), \
                mock.patch.object(fuzz_cpu, "translator_module", return_value=FakeMod):
            return _run_main(argv)

    def test_check_mode_equivalence_and_mutation_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            code, out, err = self._run_check(tmp_path, {})
            self.assertEqual(code, 0, err)
            self.assertIn("default and /O2 matched", out)
            self.assertIn("swap_stack_args", out)

            # Guard 1: a lifted return mismatch -> check MUST fail.
            native, lifted, o2, mutant = self._make_fake_dlls(tmp_path)
            code, _, err = self._run_check(tmp_path, {str(lifted): "lifted_bad"})
            self.assertEqual(code, 1)
            self.assertIn("return=", err)

            # Guard 2: a mutant that never differs -> check MUST fail.
            code, _, err = self._run_check(tmp_path, {str(mutant): "mutant_clean"})
            self.assertEqual(code, 1)
            self.assertIn("was not detected", err)

            # Guard 3: a control refused for another reason -> check MUST fail.
            code, _, err = self._run_check(tmp_path, {}, control_mode="wrong")
            self.assertEqual(code, 1)
            self.assertIn("refused for another reason", err)

            # Guard 4: a control refused for the wrong slot -> check MUST fail.
            code, _, err = self._run_check(tmp_path, {}, control_mode="wrong_slot")
            self.assertEqual(code, 1)
            self.assertIn("refused for another reason", err)

            # Guard 5: a control that is translated instead of refused -> check MUST fail.
            code, _, err = self._run_check(tmp_path, {}, control_mode="accept")
            self.assertEqual(code, 1)
            self.assertIn("was translated; expected refusal", err)


def verify_compiled_dlls(native: Path, lifted: Path, o2: Path, mutant: Path, seed: str, count: int) -> None:
    import cpu_switch_aot

    for label, path in (("native", native), ("lifted", lifted), ("o2", o2), ("mutant", mutant)):
        if not path.is_file():
            raise FileNotFoundError(f"missing {label} DLL: {path}")

    functions = fuzz_cpu.generate_stack_args(int(seed, 0), count)
    names = [fn.name for fn in functions if not fn.refused and fn.export]

    # The clean translation takes the stack arguments as parameters, and the mutant differs.
    clean_src, _ = cpu_switch_aot.translate(native, names)
    if ", word arg5" not in clean_src or "word arg8" not in clean_src:
        raise AssertionError("clean stack_args translation is missing stack argument parameters")

    # The translated callees demand exactly the stack slots their reads reach.
    with cpu_switch_aot.pefile.PE(str(native), fast_load=True) as pe:
        pe.parse_data_directories()
        program = cpu_switch_aot.Program(pe)
        for name in names:
            cpu_switch_aot.lift(pe, name, program=program)
        stacks = {callee.stack for callee in program.callees.values()}
    if not set(fuzz_cpu.STACK_DEMANDS.values()) <= stacks:
        raise AssertionError(f"translated stack demands {stacks} miss "
                             f"{set(fuzz_cpu.STACK_DEMANDS.values()) - stacks}")

    # Negative controls: each must be refused with its exact substring.
    for control in (fn for fn in functions if fn.refused):
        try:
            cpu_switch_aot.translate(native, [control.name])
        except ValueError as error:
            if control.refused not in str(error):
                raise AssertionError(f"{control.name} refused for another reason: {error}") from error
        else:
            raise AssertionError(f"{control.name} was translated; expected refusal: {control.refused}")
        print(f"control {control.name}: refused ({control.refused})")

    # End-to-end equivalence check via isolated subprocesses (positive + mutant).
    proc = subprocess.run(
        [sys.executable, "-B", str(TOOL), "check", seed, str(count),
         str(native), str(lifted), str(o2), "--area", "stack_args", "--mutant", str(mutant)],
        capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        raise AssertionError(f"stack_args equivalence check failed:\n{proc.stdout}\n{proc.stderr}")
    print(proc.stdout.strip())

    # Negative control: passing the swapped-arguments /O2 mutant DLL as the o2 translation MUST fail.
    neg = subprocess.run(
        [sys.executable, "-B", str(TOOL), "check", seed, str(count),
         str(native), str(lifted), str(mutant), "--area", "stack_args"],
        capture_output=True, text=True, timeout=60,
    )
    if neg.returncode == 0:
        raise AssertionError("passing swapped-arguments /O2 mutant as o2 unexpectedly passed!")
    if "return=" not in neg.stderr:
        raise AssertionError(f"negative control failed without reporting a return mismatch:\n{neg.stderr}")
    print("negative control: passing /O2 mutant as o2 failed equivalence as expected")

    # Python reference: the native DLL matches the plan replay on every input.
    seed_int = int(seed, 0)
    library = ctypes.CDLL(str(native))
    for index in range(count):
        symbol = getattr(library, f"fuzz_stack_{index}")
        symbol.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        symbol.restype = ctypes.c_uint64
        for x, y in fuzz_cpu.inputs_for(seed_int, "stack_args"):
            buffer = ctypes.create_string_buffer(288)
            ctypes.memset(buffer, 0x5A, len(buffer))
            returned = symbol(x, y, ctypes.addressof(buffer) + 16)
            want_return, want_buffer = expected_buffer(seed_int, index, x, y)
            if returned != want_return or buffer.raw != want_buffer:
                raise AssertionError(f"native fuzz_stack_{index}({x:#x}, {y:#x}): return {returned:#x}, "
                                     f"buffer {buffer.raw.hex()} != {want_return:#x}, {want_buffer.hex()}")
    print(f"{count} exports x {len(fuzz_cpu.inputs_for(seed_int, 'stack_args'))} inputs: "
          "the native DLL matches the Python reference")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--lifted", type=Path)
    parser.add_argument("--o2", type=Path)
    parser.add_argument("--mutant", type=Path)
    parser.add_argument("--seed", default=SEED)
    parser.add_argument("--count", type=int, default=COUNT)
    args, remaining = parser.parse_known_args(argv)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(StackArgsGeneratorTests)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(StackArgsCheckModeTests))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1

    if args.native and args.lifted and args.o2 and args.mutant:
        verify_compiled_dlls(args.native, args.lifted, args.o2, args.mutant, args.seed, args.count)
    else:
        build_dir = ROOT / "out" / "build" / "dev"
        candidates = (
            build_dir / "cpu_fuzz_stack_args.dll",
            build_dir / "cpu_fuzz_stack_args_lifted.dll",
            build_dir / "cpu_fuzz_stack_args_lifted_o2.dll",
            build_dir / "cpu_fuzz_stack_args_mutant_o2.dll",
        )
        if all(path.is_file() for path in candidates):
            verify_compiled_dlls(*candidates, args.seed, args.count)
    return 0 if not remaining else 2


if __name__ == "__main__":
    raise SystemExit(main())
