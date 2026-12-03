"""Validate source-built CMPX live-mask kills and check desktop draw readback."""
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, signature
from native_pixel_compare_mask_check import cmp_gt, cndmask
from native_scalar_lds_check import sop1, vmove


LIVE, COVERAGE, EXEC = 12, 24, 126
MRT0, MRTZ, NULL, END = 0xF800180F, 0xF8001881, 0xF8001890, 0xBF810000


def sop2(op, dst, lhs, rhs):
    return 0x80000000 | op << 23 | dst << 16 | rhs << 8 | lhs


def move(dst, src):
    return sop1(4, dst, src)


def f32(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def shader(*, limit=4, wqm=False, restore="mov", depth=False, alpha=False,
           chain=False, dead_restore="mov", atomic=False, wide=False, bad=None):
    seq = [0xBE810380, 0xF40C0200, 0xFA000020] if atomic else []
    if wqm or restore != "mov" or bad == "revive":
        seq += [move(COVERAGE, EXEC)]
    if wqm:
        seq += [sop1(10, EXEC, EXEC)]
    if bad == "late-coverage":
        seq += [move(COVERAGE, EXEC)]
    if bad == "full-wave":
        seq += [sop1(37, LIVE, 193)]  # Force all guest lanes on.
    if bad == "stale-compare-mask":
        seq += cmp_gt(LIVE, 256, 242)  # v_cmp_gt_f32 s[12:13], v0, 1.0
    seq += [move(LIVE, EXEC)]
    if bad == "clobber-live":
        seq += [sop1(3, LIVE + 1, 128)]
    if bad == "clobber-coverage":
        seq += [sop1(3, COVERAGE + 1, 128)]
    if bad == "exec-write":
        seq += [move(EXEC, COVERAGE)]
    if bad == "external-edge":
        seq.insert(0, 0xBF820000 | len(seq))  # Jump over the save.

    reg = 0  # SV_Position.x
    if alpha:
        # v_mul_legacy_f32 v3, 0.5, v0; v_fract_f32 v3, v3.
        seq += [0x0E0600F0, 0x7E064103]
        reg = 3
    branches = []
    for predicate, threshold in [(0x11, limit)] + ([(0x14, 2)] if chain else []):
        if wide:
            seq += [0xD4000000 | predicate << 16 | EXEC, (256 + reg) << 9 | 255, f32(threshold)]
        else:
            seq += [0x7C000000 | predicate << 17 | reg << 9 | 255, f32(threshold)]
        lhs, rhs = (EXEC, LIVE) if bad == "reversed" else (LIVE, EXEC)
        seq += [sop2(21, LIVE + 2 if bad == "wrong-dst" else LIVE,
                     LIVE + 2 if bad == "wrong-lhs" else lhs,
                     LIVE + 2 if bad == "wrong-rhs" else rhs)]
        branches.append(len(seq))
        seq += [0]
        src = LIVE if restore == "self" else COVERAGE
        if bad == "unproven-coverage":
            src = 26
        seq += [move(EXEC, LIVE) if restore == "mov" else
                sop2(15, EXEC, src, LIVE) if restore == "and" else sop2(15, EXEC, LIVE, src)]

    if atomic:
        seq += [vmove(4, 129), 0xE0C80000, 0x80020400]  # Add one to raw DWORD zero.
    if bad == "read-low":
        seq += [vmove(2, LIVE)]
    if bad == "read-high":
        seq += [vmove(2, LIVE + 1)]
    if bad == "read-scc":
        seq += [sop2(10, 20, 128, 129)]
    if bad == "revive":
        seq += [move(EXEC, COVERAGE)]
    if bad == "implicit-lod":
        seq += [0xF0800E08, 0x80220400]
    if bad == "dpp":
        seq += [vmove(2, 250), 0xFF04B100]
    if bad == "lds":
        seq += [0xD87A80B1, 0]
    if bad == "store":
        seq += [0xE0700000, 0x80020400]
    if bad == "nested-entry":
        seq += [0xBF820000]  # A later branch enters the surviving suffix.
    if bad == "stale-compare-mask":
        seq += cndmask(2, 128, 242, LIVE)  # The pair now holds live coverage.
    else:
        seq += [vmove(2, 242)]
    if bad == "export-first":
        seq[0:0] = [MRT0, 0]
        branches = [branch + 2 for branch in branches]
    # The patched export is two DWORDs, followed by END, then the dead path.
    tail = []
    if dead_restore == "mov":
        tail += [move(EXEC, 14 if bad == "dead-mask" else LIVE)]
    if dead_restore == "and":
        tail += [sop2(15, EXEC, LIVE, COVERAGE)]
    tail += [MRT0 if bad == "dead-color" else NULL, 0, END]
    target = len(seq) + 3
    for index in branches:
        dest = target + (len(tail) - 3 if bad == "interior-target" else 0)
        seq[index] = (0xBF850000 if bad == "scc1" else 0xBF840000) | (dest - index - 1)
    output = signature(b"SV_Depth", 65, 3, 0xFFFFFFFF, 1) if depth else signature(b"SV_Target", 64)
    return patched_pixel(len(seq), seq, table=atomic, input_address=1 << 8,
                         input_signature=((b"ISG1", signature(b"SV_Position", 1)), (b"OSG1", output)),
                         export=(MRTZ if depth else MRT0, 0x02020202), tail=tail,
                         wave32=bad == "wave32")


def capture(args):
    return subprocess.run(args, capture_output=True, text=True)


def controls(compile_guest, dump, dxc):
    cases = {
        "depth-exact": dict(depth=True),
        "depth-wqm-and": dict(depth=True, wqm=True, restore="and"),
        "depth-wqm-reversed-and": dict(depth=True, wqm=True, restore="reverse", dead_restore="and"),
        "color-exact": {},
        "color-e64": dict(wide=True),
        "color-wqm-no-dead-restore": dict(wqm=True, restore="and", dead_restore=None),
        "color-wqm-mov-alpha": dict(wqm=True, alpha=True, limit=0.5),
        "color-wqm-self-and": dict(wqm=True, restore="self"),
        "color-chained": dict(wqm=True, restore="and", chain=True),
        "atomic-exact": dict(atomic=True),
        "atomic-wqm": dict(atomic=True, wqm=True, restore="and"),
        "atomic-wqm-chained": dict(atomic=True, wqm=True, restore="and", chain=True),
    }
    for name, kwargs in cases.items():
        source, dest, result = compile_guest(name, **kwargs)
        assert result.returncode == 0, (name, result.stdout, result.stderr)
        disassembly = subprocess.check_output([dxc, "-dumpbin", dest], text=True)
        kills = 2 if kwargs.get("chain") else 1
        assert disassembly.count("call void @dx.op.discard") == kills, (name, disassembly)
        if kwargs.get("depth"):
            assert "SV_Depth" in disassembly and "SV_Target" not in disassembly, disassembly
        if kwargs.get("atomic"):
            assert "call i32 @dx.op.atomicBinOp.i32" in disassembly, disassembly
            ir = subprocess.check_output([dump, source], text=True)
            # Pin the dataflow, not just the presence of a discard and an atomic.
            masks = re.findall(r"call void @dx.op.discard\(i32 82, i1 (%\w+)\).*?"
                               r"(%\w+) = xor i1 \1, true\s+(%\w+) = and i1 (%\w+), \2", ir, re.S)
            assert len(masks) == kills, ir
            for previous, current in zip(masks, masks[1:]):
                assert current[3] == previous[2], ir
            guard = re.search(rf"(%\w+) = and i1 {masks[-1][2]}, %\w+\s+"
                              r"br i1 \1, label %(\w+), label %\w+\s+\2:\s+"
                              r"%\w+ = call i32 @dx.op.atomicBinOp.i32", ir)
            assert guard, ir
        print(name, "validated")

    refusals = {
        "reversed": {}, "wrong-dst": {}, "wrong-lhs": {}, "wrong-rhs": {}, "clobber-live": {},
        "read-low": {}, "read-high": {}, "read-scc": {}, "scc1": {}, "dead-color": {},
        "dead-mask": {}, "interior-target": {}, "external-edge": {}, "nested-entry": {},
        "revive": {}, "exec-write": {}, "implicit-lod": {}, "dpp": {}, "lds": {},
        "store": {}, "export-first": {}, "wave32": {}, "full-wave": {},
        "unproven-coverage": dict(wqm=True, restore="and"),
        "late-coverage": dict(wqm=True, restore="and"),
        "clobber-coverage": dict(wqm=True, restore="and"),
        "stale-compare-mask": dict(wqm=True),
    }
    diagnostics = {
        "read-low": "graphics register undefined on an incoming path: 12",
        "read-high": "graphics register undefined on an incoming path: 13",
        "read-scc": "graphics register undefined on an incoming path: 128",
        "stale-compare-mask": "unproven graphics CNDMASK source",
        "late-coverage": "live-mask kill requires saved entry coverage",
        "full-wave": "live-mask kill requires unpartitioned pixel execution",
        **dict.fromkeys(("implicit-lod", "dpp", "lds", "store"), "unsupported live-mask kill suffix"),
    }
    for bad, kwargs in refusals.items():
        _, dest, result = compile_guest(bad, bad=bad, **kwargs)
        reason = diagnostics.get(bad, "graphics wave or control-flow instruction")
        assert result.returncode != 0 and not dest.exists() and reason in result.stderr, (bad, result)
        print(bad, result.stderr.strip())
    _, dest, result = compile_guest("wqm-atomic-no-coverage", atomic=True, wqm=True)
    assert result.returncode != 0 and not dest.exists() and "requires a lane-local export suffix" in result.stderr, result
    print(f"{len(cases)} validated DXIL cases and {len(refusals) + 1} refusal controls passed")


def draws(compile_guest, raster, dxc, backend, work):
    hlsl = work / "fullscreen.hlsl"
    vs = work / "vs.cso"
    hlsl.write_text("float4 main(uint id: SV_VertexID): SV_Position {"
                    "return float4(id == 2 ? 3 : -1, id == 1 ? -3 : 1, 0, 1); }", encoding="ascii")
    subprocess.run([dxc, "-T", "vs_6_0", "-Fo", vs, hlsl], check=True)
    width, height = 7, 3  # Odd edges exercise WQM helper coverage.
    expected = work / "expected.bin"

    def draw(ps, mode, reference):
        result = capture([raster, backend, mode, vs, ps, str(width), str(height), reference])
        print(result.stdout.strip(), flush=True)
        if result.returncode == 77:
            sys.exit(77)
        return result

    def guest(name, **kwargs):
        _, ps, result = compile_guest(name, **kwargs)
        assert result.returncode == 0, (name, result.stderr)
        return ps

    def color(ps, keep):
        expected.write_bytes(b"".join(struct.pack("<4f", *((1.0 if keep(x) else -1.0,) * 4))
                                      for y in range(height) for x in range(width)))
        return draw(ps, "--startup-pixel-words", expected)

    split = guest("split")
    for ps, keep in ((split, lambda x: x < 4),
                     (guest("all-killed", limit=0), lambda x: False),
                     (guest("none-killed", limit=8), lambda x: True),
                     (guest("wqm", wqm=True, restore="and"), lambda x: x < 4),
                     (guest("chained", chain=True), lambda x: 2 <= x < 4),
                     (guest("wqm-mov-alpha", wqm=True, alpha=True, limit=0.5), lambda x: x % 2 == 0)):
        result = color(ps, keep)
        assert result.returncode == 0, result
    wrong = color(split, lambda x: x >= 4)
    assert wrong.returncode == 1 and "pixel mismatch (0,0)" in wrong.stderr and "21 of 21 pixels differ" in wrong.stderr, wrong

    depth = guest("depth-wqm-chained", wqm=True, chain=True, depth=True)

    def depth_draw(keep_from):
        # The depth harness takes two unused CBVs followed by a 32 x 32 D32 reference.
        expected.write_bytes(bytes(4096) + b"".join(
            struct.pack("<f", 1.0 if keep_from <= x < 4 else 0.9375)
            for _ in range(32) for x in range(32)))
        result = capture([raster, backend, "--depth-mask", vs, depth, expected])
        print(result.stdout.strip(), flush=True)
        if result.returncode == 77:
            sys.exit(77)
        return result

    matched = depth_draw(2)
    assert matched.returncode == 0 and "pixels=1024 mismatches=0" in matched.stdout, matched
    wrong = depth_draw(0)
    assert wrong.returncode == 1 and "pixels=1024 mismatches=64" in wrong.stdout, wrong

    for name, count, kwargs in (
        ("atomic-exact", 12, {}),
        ("atomic-wqm-chained", 6, dict(wqm=True, restore="and", chain=True)),
        ("atomic-all-killed", 0, dict(wqm=True, restore="and", limit=0)),
        ("atomic-wqm", 12, dict(wqm=True, restore="and")),
    ):
        ps = guest(name, atomic=True, **kwargs)
        matched = draw(ps, "--startup-pixel-atomic", str(count))
        assert matched.returncode == 0 and f"counter matched {count}" in matched.stdout, matched
    wrong = draw(ps, "--startup-pixel-atomic", str(width * height))
    assert wrong.returncode == 1 and "expected 21 actual 12" in wrong.stderr, wrong
    print("6 color draws (126 pixels), 1 depth draw (1024 pixels), 4 atomic draws, 3 wrong-reference controls passed")


def main(mode, cli, sdk, executable, build_dir):
    with TemporaryDirectory(prefix="pixel-live-mask-", dir=build_dir) as tmp:
        work = Path(tmp)
        dxc = Path(sdk) / "dxc.exe"

        def compile_guest(name, **kwargs):
            source, dest = work / f"{name}.ps", work / f"{name}.cso"
            source.write_bytes(shader(**kwargs))
            result = capture([cli, sdk, work / "cache", "gfx1013-container-ps", source, dest])
            return source, dest, result

        if mode == "controls":
            controls(compile_guest, executable, dxc)
        else:
            print("Windows build", sys.getwindowsversion().build)
            draws(compile_guest, executable, dxc, mode, work)


if __name__ == "__main__":
    main(*sys.argv[1:])
