"""Source-built controls for tools/startup/mesh57_register_scan.py.

The corpus is assembled here: slot 57 creation archives built with the draft check's capture helper,
hand-encoded pixel programs whose decoded contract is asserted before use, and mesh-layout state
blocks holding planted register words at offsets chosen for this test only (they say nothing about
where a guest keeps them). Every other word is a filler no predicate accepts. No captured bytes, guest
identifiers or GDK files are used.

Checks:
- each planted register is the single located offset, in both blocks' scan;
- a vertex-layout archive is skipped;
- negative controls: the shader-mask word one dword later in one variant leaves CB_SHADER_MASK
  unresolved; a corpus whose register values never vary locates nothing; without a variant that binds
  more targets than it exports, CB_SHADER_MASK and CB_TARGET_MASK stay ambiguous;
- the command line prints offsets and counts, never a planted value.
"""
from pathlib import Path
import json
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "startup"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mesh57_register_scan as R  # noqa: E402
from mesh57_profile_draft_check import capture  # noqa: E402

TOOL = Path(__file__).resolve().parents[1] / "tools" / "startup" / "mesh57_register_scan.py"
END = 0xBF810000
FILLER = 0xDEADBEEF
A_BYTES, B_BYTES = 0x1D8, 0x50

SHADER, TARGET, COLOR, ENA, ADDR, IN_CONTROL, AA, MODE, ALPHA = (
    0x160, 0x168, 0x170, 0x178, 0x17C, 0x184, 0x190, 0x1A0, 0x1A8)
EXPECTED = {
    "CB_SHADER_MASK": "A+0x160", "CB_COLOR_CONTROL": "A+0x170", "CB_TARGET_MASK": "A+0x168",
    "SPI_PS_INPUT_ADDR": "A+0x17C", "SPI_PS_INPUT_ENA": "A+0x178", "SPI_PS_IN_CONTROL": "A+0x184",
    "PA_SC_AA_MASK": "A+0x190", "PA_SU_SC_MODE_CNTL": "A+0x1A0", "DB_ALPHA_TO_MASK": "A+0x1A8",
}


def vintrp(op, vdst, vsrc, attr):
    return 0xC8000000 | (vdst << 18) | (op << 16) | (attr << 10) | vsrc


def pixel(pairs, exports):
    """v_interp_p1/p2 into v4 for each (I register, attribute), then one export of v4 per mrt."""
    words = []
    for first, attr in pairs:
        words += [vintrp(0, 4, first, attr), vintrp(1, 4, first + 1, attr)]
    for n, target in enumerate(exports):
        done = 0x800 if n == len(exports) - 1 else 0
        words += [0xF800100F | (target << 4) | done, 0x04040404]
    words.append(END)
    return struct.pack("<%dI" % len(words), *words)


def targets(count):
    return "targets %d%s dsv 45 writable 1 samples 1 0\n" % (count, " 28" * count)


# name: (pixel program, live-in, I/J pair starts, highest attribute, exports, bound targets, planted words)
VARIANTS = {
    "v0": (pixel([(0, 0)], [0]), {0, 1}, {0}, 0, [0], 1,
           {SHADER: 0xF, TARGET: 0xF, COLOR: 0x00CC0010, ENA: 0x2, ADDR: 0x2, IN_CONTROL: 0x8001,
            AA: 0xFFFFFFFF, MODE: 0x242, ALPHA: 0xAA00}),
    "v1": (pixel([(0, 0), (2, 1)], [0, 1]), {0, 1, 2, 3}, {0, 2}, 1, [0, 1], 2,
           {SHADER: 0xFF, TARGET: 0xFF, COLOR: 0x00CC0010, ENA: 0x22, ADDR: 0x22, IN_CONTROL: 2,
            AA: 0xFFFFFFFF, MODE: 0x242, ALPHA: 0xAA00}),
    "v2": (pixel([(2, 3)], [0]), {2, 3}, {2}, 3, [0], 2,
           {SHADER: 0xF, TARGET: 0xFF, COLOR: 0x00CC0010, ENA: 0x4, ADDR: 0x6, IN_CONTROL: 4,
            AA: 0xFFFFFFFF, MODE: 0x240, ALPHA: 0xAA00}),
    "v3": (pixel([(0, 0)], [0, 1, 2]), {0, 1}, {0}, 0, [0, 1, 2], 3,
           {SHADER: 0xFFF, TARGET: 0xFFF, COLOR: 0x00CC0010, ENA: 0x2, ADDR: 0x2, IN_CONTROL: 1,
            AA: 0xFFFFFFFF, MODE: 0x241, ALPHA: 0xAA00}),
    "v4": (pixel([(0, 0)], [1]), {0, 1}, {0}, 0, [1], 2,
           {SHADER: 0xF0, TARGET: 0xFF, COLOR: 0x00CC0010, ENA: 0x2, ADDR: 0x802, IN_CONTROL: 1,
            AA: 0xFFFFFFFF, MODE: 0x242, ALPHA: 0xAA00}),
    "v5": (pixel([(0, 0)], [0]), {0, 1}, {0}, 0, [0], 1,
           {SHADER: 0xF, TARGET: 0xF, COLOR: 0x00660010, ENA: 0x2, ADDR: 0x2, IN_CONTROL: 1,
            AA: 0x00010001, MODE: 0x242, ALPHA: 0xAA01}),
    "depth": (b"", set(), set(), None, [], 0,
              {SHADER: 0, TARGET: 0, COLOR: 0x00CC0000, ENA: 0x2, ADDR: 0x2, IN_CONTROL: 0,
               AA: 0xFFFFFFFF, MODE: 0x242, ALPHA: 0xAA00}),
}


def block(words, size, *, tag=6, filler=FILLER):
    out = bytearray(struct.pack("<I", filler) * (size // 4))
    if tag is not None:
        struct.pack_into("<I", out, 0x004, tag)
    for offset, value in words.items():
        struct.pack_into("<I", out, offset, value)
        if offset == AA:
            struct.pack_into("<I", out, AA + 4, value)
    return bytes(out)


def build(folder, names, *, edit=None, b_filler=None, tag=6):
    folder.mkdir(parents=True, exist_ok=True)
    for index, key in enumerate(names):
        ps, _, _, _, _, count, words = VARIANTS[key]
        words = dict(words)
        if edit:
            edit(key, words)
        filler = FILLER if b_filler is None else b_filler[index]
        capture(folder, ps=ps, state_a=block(words, A_BYTES, tag=tag),
                state_b=block({}, B_BYTES, tag=None, filler=filler), t57=targets(count))
    return folder


def check_programs(root):
    for key, (ps, live, pairs, max_attr, exports, _, _) in VARIANTS.items():
        variants, _ = R.load(build(root / "programs" / key, [key]))
        assert len(variants) == 1, key
        v = variants[0]
        assert v.exports == exports, (key, v.exports)
        assert v.max_attr == max_attr, (key, v.max_attr)
        if ps:
            assert set(v.contract.live_in) == live and set(v.contract.ij_pairs) == pairs, (key, v.contract)
        else:
            assert v.contract is None, key


def check_predicates():
    assert R.color_control((0x00CC0010,), R.Variant(b"", b"", [0], None, None, None), None) == (True, False)
    assert not R.color_control((0x00CD0010,), R.Variant(b"", b"", [0], None, None, None), None)[0]
    assert not R.mode_cntl((0x243,), None, None)[0]          # both faces culled
    assert not R.mode_cntl((0x18,), None, None)[0]           # reserved POLY_MODE
    assert R.aa_mask((0xFFFFFFFF, 0xFFFFFFFF), None, None)[0]
    assert not R.aa_mask((0xFFFFFFFF, 0xFFFF0000), None, None)[0]


def located(report):
    return {name: row["location"] for name, row in report.items() if row["verdict"] == "located"}


def check_corpus(root):
    folder = build(root / "corpus", list(VARIANTS))
    build(folder, ["v0"], tag=4)  # a vertex-layout archive beside them
    variants, skipped = R.load(folder)
    assert len(variants) == len(VARIANTS), len(variants)
    assert skipped == {"not the mesh layout": 1}, skipped
    report = R.scan(variants)
    assert located(report) == EXPECTED, json.dumps(report, indent=1)
    return folder


def check_shifted(root):
    def edit(key, words):
        if key == "v3":
            words[SHADER + 4] = words.pop(SHADER)
    report = R.scan(R.load(build(root / "shifted", list(VARIANTS), edit=edit))[0])
    assert report["CB_SHADER_MASK"]["verdict"] == "unresolved", report["CB_SHADER_MASK"]


def check_constant(root):
    fillers = [FILLER, FILLER - 1, FILLER - 2]
    report = R.scan(R.load(build(root / "constant", ["v0"] * 3, b_filler=fillers))[0])
    assert not located(report), report
    assert report["CB_SHADER_MASK"]["constant_survivors"] >= 1, report["CB_SHADER_MASK"]
    assert report["SPI_PS_INPUT_ENA"]["verdict"] == "needs SPI_PS_INPUT_ADDR", report["SPI_PS_INPUT_ENA"]


def check_no_extra_targets(root):
    report = R.scan(R.load(build(root / "exported", ["v0", "v1", "v3", "v5"]))[0])
    row = report["CB_SHADER_MASK"]
    assert row["verdict"] == "ambiguous", row
    assert {c["at"] for c in row["candidates"]} == {"A+0x160", "A+0x168"}, row


def check_unreadable_targets(root):
    folder = build(root / "unreadable-targets", ["v0", "v1", "v3"])
    sidecar = next(folder.glob("*.t57"))
    sidecar.unlink()
    sidecar.mkdir()
    variants, skipped = R.load(folder)
    assert len(variants) == 3 and not skipped, skipped
    assert sum(v.rtvs is None for v in variants) == 1


def check_cli(folder, root):
    out = root / "report.json"
    run = subprocess.run([sys.executable, "-B", str(TOOL), str(folder), "--json", str(out)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert located(json.loads(out.read_text(encoding="utf-8"))["registers"]) == EXPECTED
    for value in ("cc0010", "aa00", "8001", "deadbeef"):
        assert value not in run.stdout.lower() and value not in out.read_text(encoding="utf-8").lower(), value


def main():
    check_predicates()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        check_programs(root)
        folder = check_corpus(root)
        check_shifted(root)
        check_constant(root)
        check_no_extra_targets(root)
        check_unreadable_targets(root)
        check_cli(folder, root)
    print("mesh57 register scan checks passed")


if __name__ == "__main__":
    main()
