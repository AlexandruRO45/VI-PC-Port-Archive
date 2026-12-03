"""Source-built pixel programs with nested masks and forward branches."""
import struct
import subprocess
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, signature
from native_graphics_wqm_check import VERTEX
from native_pixel_cmpx_if_else_check import bits
from native_scalar_lds_check import sop1, vmove


class Pixel:
    def __init__(self, wave32=False):
        self.words = []
        self.labels = {}
        self.branches = {}
        self.wave32 = wave32
        self.mov = 3 if wave32 else 4

    def emit(self, *words):
        self.words.extend(words)

    def label(self, label):
        self.labels[label] = len(self.words)

    def branch(self, op, label):
        self.branches[len(self.words)] = (op, label)
        self.emit(0)

    def compare(self, axis, limit, *, cmpx=False):
        self.emit((0x7C2200FF if cmpx else 0x7C0200FF) | (axis << 9), bits(limit))

    def save(self, reg):
        self.emit(sop1(self.mov, reg, 126))

    def restore(self, reg):
        self.emit(sop1(self.mov, 126, reg))

    def narrow(self, reg, axis, limit, kind="saveexec"):
        if kind == "cmpx":
            self.save(reg)
        self.compare(axis, limit, cmpx=(kind == "cmpx"))
        if kind == "saveexec":
            self.emit(sop1(0x3C if self.wave32 else 0x24, reg, 106))
        elif kind in ("split", "and-exec"):
            self.save(reg)
            if kind == "and-exec":
                self.emit(0xBF800000)
            self.emit(0x80000000 | (0x0E if self.wave32 else 0x0F) << 23 | 126 << 16 | 106 << 8 | 126)

    def other(self, reg):
        self.emit(0x80000000 | (0x14 if self.wave32 else 0x15) << 23 | 126 << 16 | 126 << 8 | reg)

    def colour(self, value):
        self.emit(vmove(2, 255), bits(value))

    def scalar_test(self, truth=True):
        self.emit(0xBF068080 if truth else 0xBF068180)  # s_cmp_eq_u32 0, 0 or 1

    def finish(self):
        for pc, (op, label) in self.branches.items():
            offset = self.labels[label] - pc - 1
            self.words[pc] = 0xBF800000 | (op << 16) | (offset & 0xFFFF)
        return patched_pixel(len(self.words), self.words, wave32=self.wave32, input_address=3 << 8,
                             input_signature=((b"ISG1", signature(b"SV_Position", 1)),
                                              (b"OSG1", signature(b"SV_Target", 64))),
                             export=(0xF800180F, 0x02020202))


def nested(*, wave32=False, kind="saveexec", inner_else=True, outer_else=True, skip=True,
           shared=False, outer_kind="saveexec", bypass=None):
    p = Pixel(wave32)
    p.colour(0.125)
    if bypass == "wrong-parent":
        p.save(6)
    p.narrow(4, 1, 1.0, outer_kind)  # bottom row
    p.branch(8, "outer_else" if outer_else else "join")
    if bypass == "execz":
        p.save(6)
        p.branch(8, "inner_join")
    elif bypass == "wrong-parent":
        p.scalar_test()
        p.branch(4, "inner_join")
    if shared:
        assert not inner_else and not outer_else and kind == "cmpx"
        p.compare(0, 4.0, cmpx=True)
    else:
        p.narrow(6, 0, 4.0, kind)  # right half
    inner_join = "join" if shared else "inner_join"
    if skip:
        p.branch(8, "inner_else" if inner_else else inner_join)
    p.colour(1.0)
    if inner_else:
        p.label("inner_else")
        p.other(6)
        if skip:
            p.branch(8, inner_join)
        p.colour(0.5)
    if not shared:
        p.label(inner_join)
        p.restore(6)
    if outer_else:
        p.label("outer_else")
        p.other(4)
        p.branch(8, "join")
        p.colour(0.25)
    p.label("join")
    p.restore(4)
    return p.finish(), lambda x, y: (1.0 if x >= 4 else 0.5 if inner_else else 0.125) if y else (
        0.25 if outer_else else 0.125)


def diamond(*, truth=True, kind="saveexec"):
    p = Pixel()
    p.colour(0.125)
    p.narrow(4, 1, 1.0, kind)
    p.branch(8, "inverse")
    for arm, first, second in (("then", 1.0, 0.5), ("else", 0.25, 0.125)):
        if arm == "else":
            p.label("inverse")
            p.other(4)
            p.branch(8, "join")
        p.scalar_test(truth)
        p.branch(4 if arm == "then" else 5, arm + "_alt")
        p.colour(first)
        p.branch(2, arm + "_end")
        p.label(arm + "_alt")
        p.colour(second)
        p.label(arm + "_end")
        p.emit(0xBF800000)
    p.label("join")
    p.restore(4)
    return p.finish(), lambda x, y: (1.0 if truth else 0.5) if y else (0.125 if truth else 0.25)


def nested_cmpx_scalar(case):
    p = Pixel()
    p.colour(0.125)
    p.narrow(4, 1, 1.0)
    p.branch(8, "outer_join")
    p.narrow(6, 0, 4.0, "cmpx")
    if case == "clobber":
        p.emit(sop1(3, 7, 242))
    else:
        p.emit(sop1(3, 10, 242))
    p.colour(1.0)
    p.restore(6)
    if case == "escape":
        p.emit(vmove(2, 10))
    p.label("outer_join")
    p.restore(4)
    return p.finish()


def shared_restore(*, kind="saveexec", op=4, bypass=False, skip=True, unsafe=None):
    p = Pixel()
    p.colour(0.125)
    p.save(4)
    if unsafe == "clobber":
        p.emit(sop1(3, 5, 128))
    if op in (6, 7):
        p.emit(vmove(3, 242 if bypass == (op == 7) else 128))
        p.compare(3, 0.5)
    else:
        p.scalar_test(bypass if op == 2 else bypass == (op == 5))
    if op == 2:
        p.branch(4, "region")
    p.branch(op, "body" if unsafe == "interior" else "join")
    p.label("region")
    if kind == "cmpx":
        p.compare(0, 4.0, cmpx=True)
    else:
        p.narrow(4, 0, 4.0, kind)
    if skip:
        p.branch(8, "join")
    p.label("body")
    p.colour(1.0)
    p.label("join")
    p.restore(4)
    if unsafe == "backward":
        p.branch(4, "join")
    return p.finish(), lambda x, y: 1.0 if x >= 4 and not bypass else 0.125


def unsafe_arm(label):
    p = Pixel()
    p.colour(0.125)
    p.scalar_test()
    if label.startswith("enter-"):
        p.branch(4, label.removeprefix("enter-"))
    p.narrow(4, 1, 1.0)
    p.branch(8, "inverse")
    p.label("then")
    p.scalar_test()
    target = {"cross-else": "else", "cross-restore": "join", "loop": "then"}.get(label, "then_end")
    p.branch(4, target)
    payload = {
        "sample": (0xF0800100, 0),
        "dpp": (0x060000FA, 0xFF00B100),
        "store": (0xE0701000, 0x80000000),
        "atomic": (0xE0C80000, 0x80000000),
        "lds": (0xD8D80000, 0),
        "end": (0xBF810000,),
        "export": (0xF800180F, 0x02020202),
        "clobber": (sop1(3, 5, 128),),
        "escape-scalar": (sop1(3, 10, 242),),
        "exec-change": (sop1(4, 126, 4),),
    }
    p.emit(*payload.get(label, (vmove(2, 242),)))
    p.label("then_end")
    p.emit(0xBF800000)
    p.label("inverse")
    p.other(4)
    p.branch(8, "join")
    p.label("else")
    if label == "cross-then":
        p.scalar_test()
        p.branch(4, "then")
    p.colour(0.25)
    p.label("join")
    p.restore(4)
    if label == "escape-scalar":
        p.emit(vmove(2, 10))
    return p.finish()


ACCEPTED = {
    "nested-saveexec64": nested,
    "nested-saveexec32": partial(nested, wave32=True),
    "one-arm-saveexec64": partial(nested, inner_else=False, outer_else=False),
    "one-arm-saveexec32": partial(nested, wave32=True, inner_else=False, outer_else=False),
    "split-exec": partial(nested, outer_kind="split"),
    "and-exec": partial(nested, outer_kind="and-exec"),
    "nested-cmpx-flat": partial(nested, kind="cmpx", skip=False, inner_else=False),
    "nested-cmpx-flat-else": partial(nested, kind="cmpx", skip=False),
    "nested-cmpx-skipped": partial(nested, kind="cmpx"),
    "outer-execz-flat-cmpx": partial(nested, kind="cmpx", skip=False, inner_else=False, outer_else=False, shared=True),
    "outer-execz-skipped-cmpx": partial(nested, kind="cmpx", inner_else=False, outer_else=False, shared=True),
    "outer-execz-saveexec-restore": partial(nested, inner_else=False, bypass="execz"),
    "uniform-diamonds-scc0": diamond,
    "uniform-diamonds-scc1": partial(diamond, truth=False),
    "uniform-diamonds-in-cmpx": partial(diamond, kind="cmpx"),
    "scc0-saveexec-restore": shared_restore,
    "scc1-saveexec-restore": partial(shared_restore, op=5, bypass=True),
    "scc0-cmpx-restore": partial(shared_restore, kind="cmpx", bypass=True),
    "scc1-flat-cmpx-restore": partial(shared_restore, kind="cmpx", op=5, skip=False),
    "vccz-saveexec-restore": partial(shared_restore, op=6, bypass=True),
    "vccnz-cmpx-restore": partial(shared_restore, kind="cmpx", op=7),
    "unconditional-saveexec-restore": partial(shared_restore, op=2, bypass=True),
}
CROSS = "branch enters or crosses a masked graphics region"
EFFECT = "masked pixel arm has an unsupported exit or memory effect"
REFUSED = {
    **{name: (partial(unsafe_arm, name), CROSS)
       for name in ("enter-then", "enter-else", "cross-then", "cross-else", "cross-restore", "loop")},
    **{name: (partial(unsafe_arm, name), EFFECT)
       for name in ("sample", "dpp", "store", "atomic", "lds", "end", "export")},
    "nested-cmpx-saved-exec-clobber": (partial(nested_cmpx_scalar, "clobber"), "overwrites its saved EXEC"),
    "nested-cmpx-escaped-scalar": (partial(nested_cmpx_scalar, "escape"),
                                  "graphics register undefined on an incoming path: 10"),
    "saved-exec-clobber": (partial(unsafe_arm, "clobber"), "overwrites its saved EXEC"),
    "escaped-scalar": (partial(unsafe_arm, "escape-scalar"), "unbound numeric SGPR s10"),
    "changed-then-exec": (partial(unsafe_arm, "exec-change"), "pixel ELSE requires its THEN mask"),
    "cmpx-mid-arm-entry": (lambda: shared_restore(kind="cmpx", skip=False, unsafe="interior")[0],
                           "branch enters a CMPX region"),
    "bypass-with-stale-pair": (lambda: shared_restore(unsafe="clobber")[0], CROSS),
    "bypass-with-different-exec": (lambda: nested(inner_else=False, outer_else=False, bypass="wrong-parent")[0],
                                    CROSS),
    "split-bypass-with-different-exec": (lambda: nested(inner_else=False, outer_else=False, bypass="wrong-parent",
                                                        outer_kind="split")[0], CROSS),
    "backward-restore": (lambda: shared_restore(unsafe="backward")[0], CROSS),
}


def run(*args):
    return subprocess.run(args, capture_output=True, text=True)


def main(mode, compiler, sdk, helper):
    dxc = Path(sdk) / "dxc.exe"
    output = Path(__file__).resolve().parents[1] / "out"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="masked-pixel-", dir=output) as tmp:
        work = Path(tmp)
        source, vs, ps = (work / name for name in ("source", "vs.cso", "ps.cso"))

        def compile_guest(blob):
            ps.unlink(missing_ok=True)
            source.write_bytes(blob)
            return run(compiler, sdk, work / "cache", "gfx1013-container-ps", source, ps)

        if mode != "controls":
            source.write_text(VERTEX["full"], encoding="utf-8")
            subprocess.run([dxc, "-T", "vs_6_6", "-Fo", vs, source], check=True)

        for index, (label, fixture) in enumerate(ACCEPTED.items()):
            blob, expected = fixture()
            result = compile_guest(blob)
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            if mode == "controls":
                ir = run(helper, source)
                dump = run(dxc, "-dumpbin", ps)
                for output in (ir, dump):
                    assert output.returncode == 0 and "SV_Position" in output.stdout, (label, output)
                    assert "br i1" in output.stdout and "phi i32" in output.stdout, (label, output)
                    assert "@dx.op.wave" not in output.stdout, (label, output)
                print(f"validated {label}")
                continue

            reference = [expected(x, y) for y in range(2) for x in range(8)]
            expected_path = work / "expected.bin"

            def draw(colours):
                expected_path.write_bytes(b"".join(struct.pack("<4f", *([value] * 4)) for value in colours))
                result = run(helper, mode, "--startup-pixel-words", vs, ps, "8", "2", expected_path)
                if result.returncode == 77:
                    print(result.stdout, result.stderr)
                    sys.exit(77)
                return result

            result = draw(reference)
            assert result.returncode == 0 and "all 16 pixels matched" in result.stdout, (label, result)
            if index == 0:
                print(result.stdout.strip())
            # Cycle the deliberately wrong pixel through all four quadrants.
            x, y = 4 * (index % 2), index // 2 % 2
            wrong = reference.copy()
            wrong[8 * y + x] = 2.0
            result = draw(wrong)
            assert result.returncode == 1 and f"pixel mismatch ({x},{y}):" in result.stderr and (
                "1 of 16 pixels differ" in result.stderr), (label, result)
            print(f"matched {label}; wrong reference differed only at ({x},{y})")

        if mode == "controls":
            for label, (fixture, reason) in REFUSED.items():
                result = compile_guest(fixture())
                assert result.returncode == 1 and reason in result.stderr and not ps.exists(), (label, result)
                print(f"refused {label}")
            print(f"{len(ACCEPTED)} DXIL validations, {len(REFUSED)} refusals")
        else:
            print(f"{len(ACCEPTED)} exact 8x2 draws, {len(ACCEPTED)} wrong-reference controls")


if __name__ == "__main__":
    main(*sys.argv[1:])
