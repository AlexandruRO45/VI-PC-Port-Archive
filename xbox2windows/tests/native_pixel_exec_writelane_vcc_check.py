"""Exercise per-invocation EXEC masks and dedicated scalar VGPR spill slots."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_lane_access_check import readlane, vop2, writelane
from native_pixel_compare_mask_check import (
    CLEAR, SCC, SCC_TRUE, branch, cmp_gt, cndmask, container, covered, draw, scalar,
)
from native_scalar_lds_check import sop1, vmove


EXEC = 126
VCC = 106
SPILL = 10
UNDEFINED = "graphics register undefined on an incoming path"


def save(dst):
    return sop1(4, dst, EXEC)


def wqm():
    return sop1(10, EXEC, EXEC)


def restore(src):
    return sop1(4, EXEC, src)


def entry_masks():
    # Save once at entry and again after a uniform forward branch and join.
    return [
        save(20), SCC_TRUE, branch(4, 1), 0xBF800000, save(22),
        *cmp_gt(4, 257, 242), scalar(15, 6, 4, EXEC), scalar(15, 8, EXEC, 22),
        scalar(21, 10, 20, EXEC), scalar(19, 12, EXEC, 6),
        sop1(4, 14, 8),
    ]


def entry_program():
    return container(entry_masks() + [
        *cndmask(0, 128, 242, 6), *cndmask(1, 128, 242, 14),
        *cndmask(2, 128, 242, 12), *cndmask(3, 242, 128, 10),
    ])


def wqm_post_branch():
    # The saved entry mask excludes helpers. The saved WQM mask and raw
    # EXEC include them, even when the defining save is after the branch.
    return container([
        save(20), wqm(), SCC_TRUE, branch(4, 1), 0xBF800000, save(22),
        scalar(17, 4, EXEC, 20), *cndmask(0, 128, 242, 4),
        *cndmask(4, 128, 242, 22), vmove(1, 250), 0xFF044E04,
        *cndmask(4, 128, 242, EXEC), vmove(2, 250), 0xFF044E04, vmove(3, 242),
    ])


def wave32_exec():
    return container([
        SCC_TRUE, branch(4, 1), 0xBF800000, sop1(3, 21, EXEC),
        *cndmask(0, 128, 242, 21), *cndmask(1, 128, 242, EXEC),
        vmove(2, 128), vmove(3, 242),
    ], wave32=True)


def g4(swapped):
    return scalar(15, VCC, VCC if swapped else EXEC, EXEC if swapped else VCC)


def vcc_program(mode, swapped):
    if mode == "entry":
        return container(cmp_gt(VCC, 256, 244) + [
            g4(swapped), *cndmask(0, 128, 242, VCC),
            vmove(1, 128), vmove(2, 128), vmove(3, 242),
        ])

    code = [save(20), wqm(), save(22), *cmp_gt(VCC, 256, 255), 0x40400000, vmove(2, 128)]
    if mode == "exact":
        code.append(restore(20))
    code += [g4(swapped), *cndmask(2, 128, 242, VCC)]
    if mode == "exact":
        code.append(restore(22))
    # Read VCC in WQM again and swap rows within the quad. The compare
    # selects x >= 3, including a covered neighbour at (3, 1) and a
    # helper at (4, 1). Only the WQM combine retains the helper's bit.
    return container(code + [
        *cndmask(4, 128, 242, VCC), vmove(5, 250), 0xFF044E04,
        vmove(0, 258), vmove(1, 261), vmove(2, 128), vmove(3, 242),
    ])


def spill_program(wave32, *, swap_reads=False):
    code = [
        sop1(3, 8, 240),                     # s8 = float bits for 0.5
        scalar(0, 9, 255, 128), 0x3E800000, # s9 = float bits for 0.25
        *writelane(SPILL, 128, 128),
        *writelane(SPILL, 8, 129),
        *writelane(SPILL, 9, 135),
        *writelane(SPILL, 242, 159),
        sop1(3, 8, 128), sop1(3, 9, 128),   # Clobber the source SGPRs.
        *readlane(30, SPILL, 129 if swap_reads else 128),
        *readlane(31, SPILL, 128 if swap_reads else 129),
        *readlane(32, SPILL, 135), *readlane(33, SPILL, 159),
        vmove(0, 30), vop2(3, 1, 31, 0),
        vmove(2, 32), vmove(3, 33),
    ]
    return container(code, wave32)


def output(code):
    return container(code + [vmove(0, 128), vmove(1, 128), vmove(2, 128), vmove(3, 242)])


def refusals():
    spill = writelane(SPILL, 129, 128)
    vcc = cmp_gt(VCC, 256, 244) + [g4(False)]
    yield "saved EXEC numeric low", output(entry_masks() + [vmove(0, 22)]), "unbound numeric SGPR s22"
    yield "masked EXEC numeric high", output(entry_masks() + [vmove(0, 7)]), UNDEFINED
    yield "raw EXEC numeric", output([sop1(3, 0, EXEC)]), "undefined graphics register 126"
    yield "numeric mask operand", output([scalar(15, 4, EXEC, 129)]), "proven lane mask"
    yield "half-clobbered EXEC", output([
        save(20), sop1(3, 21, 128), *cndmask(0, 128, 242, 20),
    ]), "unproven graphics CNDMASK source"
    yield "half-clobbered compare", output([
        *entry_masks(), sop1(3, 7, 128), *cndmask(0, 128, 242, 6),
    ]), "compare mask half overwritten"
    yield "SCC select", output(vcc + [scalar(10, 4, 242, 128)]), SCC
    yield "SCC branch", output(vcc + [branch(4, 1), 0xBF800000]), SCC
    for op in (6, 7):
        yield f"VCC branch {op}", output(vcc + [branch(op, 1), 0xBF800000]), "varying input"
    yield "VCC numeric", output(vcc + [vmove(0, VCC)]), "consumes a full wave mask"
    yield "missing VCC", output([g4(False)]), "proven lane mask"
    yield "lane 32", output(writelane(SPILL, 129, 160)), "constant lane below 32"
    yield "lane 64", output(writelane(SPILL, 129, 192)), "constant lane below 32"
    yield "dynamic lane", output(writelane(SPILL, 129, 6)), "constant lane below 32"
    yield "unwritten slot", output(spill + readlane(30, SPILL, 129)), "unwritten pixel lane spill slot"
    yield "preexisting VGPR", output([vmove(SPILL, 128)] + spill), "also used as a vector"
    yield "VGPR vector write", output(spill + [vmove(SPILL, 128)]), "also used as a vector"
    yield "VGPR vector read", output(spill + [vmove(0, 256 + SPILL)]), "also used as a vector"
    yield "spill across a join", output([
        SCC_TRUE, branch(4, 2), *spill, *readlane(30, SPILL, 128),
    ]), "unwritten pixel lane spill slot"
    yield "spill under exact predicate", output([
        save(20), wqm(), restore(20), *spill, *readlane(30, SPILL, 128),
    ]), "requires unpartitioned execution"
    yield "spill of a compare mask", output([
        *cmp_gt(4, 257, 242), *writelane(SPILL, 4, 128),
    ]), "needs a numeric scalar source"
    yield "spill of saved EXEC", output([
        save(20), *writelane(SPILL, 20, 128),
    ]), "needs a numeric scalar source"


def pixels_at(color):
    return [color(x, y) if covered(x, y) else (CLEAR,) * 4 for y in range(2) for x in range(8)]


def vcc_pixels(mode):
    first_x = 2 if mode == "entry" else 3
    return pixels_at(lambda x, y: (
        float(x >= first_x),
        float(x >= first_x and (mode == "wqm" or (mode == "exact" and covered(x, y ^ 1)))),
        0.0, 1.0,
    ))


def cases():
    yield "entry and post-branch saves", entry_program(), pixels_at(lambda x, y: (y, 1.0, 1 - y, 1.0))
    yield "post-branch WQM save", wqm_post_branch(), pixels_at(lambda x, y: (1, 1, 1, 1))
    yield "wave32 saved and live EXEC", wave32_exec(), pixels_at(lambda x, y: (1, 1, 0, 1))
    for mode in ("entry", "wqm", "exact"):
        for swapped in (False, True):
            yield f"VCC {mode} {'right' if swapped else 'left'} EXEC", vcc_program(mode, swapped), vcc_pixels(mode)
    for wave32 in (False, True):
        yield f"wave{32 if wave32 else 64} spills", spill_program(wave32), pixels_at(lambda x, y: (0, 0.5, 0.25, 1))


def controls(dump):
    with TemporaryDirectory() as tmp:
        guest = Path(tmp) / "guest"
        for name, blob, _ in cases():
            guest.write_bytes(blob)
            result = subprocess.run([dump, guest], capture_output=True, text=True)
            assert result.returncode == 0, (name, result.stderr)
            ir = result.stdout
            assert "dx.op.storeOutput.f32" in ir, name
            assert "waveReadLaneAt" not in ir and "waveActiveBallot" not in ir, name
            if "spills" in name:
                assert "fadd float" in ir and "1048576000" in ir, ir
            elif name == "post-branch WQM save":
                assert "br i1" in ir and "or i32" in ir and "dx.op.quadOp.i32" in ir, ir
                assert "dx.op.isHelperLane.i1" in ir, ir
            elif name.startswith("wave32"):
                assert "br i1" in ir and "dx.op.isHelperLane.i1" in ir and "select i1" in ir, ir
            else:
                assert "and i32" in ir and "select i1" in ir, ir
                if "wqm" in name:
                    assert "dx.op.quadOp.i32" in ir and "dx.op.isHelperLane.i1" not in ir, ir
                else:
                    assert "dx.op.isHelperLane.i1" in ir, ir
                if "post-branch" in name:
                    assert "br i1" in ir and "xor i32" in ir, ir
            print(f"lowered {name}")
        for name, blob, reason in refusals():
            guest.write_bytes(blob)
            result = subprocess.run([dump, guest], capture_output=True, text=True)
            assert result.returncode and reason in result.stderr, (name, result.stderr)
            print(f"refused {name}")


def readback(backend, cli, raster, sdk):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        source = work / "vs.hlsl"
        source.write_text(
            "float4 main(uint i:SV_VertexID):SV_Position {"
            "return float4(i==0?-0.25:(i==1?0.5:-5),i==0?-1.5:(i==1?1.5:0),0,1);}",
            encoding="ascii",
        )
        vs = work / "vs.cso"
        subprocess.run([Path(sdk) / "dxc.exe", "-T", "vs_6_6", "-Fo", vs, source], check=True)

        def compile_guest(blob):
            guest = work / "guest"
            guest.write_bytes(blob)
            return subprocess.run([cli, sdk, work / "cache", "gfx1013-container-ps", guest, work / "ps.cso"],
                                  capture_output=True, text=True)

        for index, (name, blob, expected) in enumerate(cases()):
            result = draw(compile_guest, raster, backend, vs, blob, expected, work)
            assert result.returncode == 0, (name, result.stdout, result.stderr)
            if index == 0:
                print(result.stdout.strip())
            print(f"{backend} {name}: 16 pixels matched")
        for name, blob, wrong in (
            ("masking outside WQM", vcc_program("exact", False), vcc_pixels("wqm")),
            ("swapped spill lanes", spill_program(False, swap_reads=True), pixels_at(lambda x, y: (0, 0.5, 0.25, 1))),
        ):
            result = draw(compile_guest, raster, backend, vs, blob, wrong, work)
            assert result.returncode == 1 and "pixels differ" in result.stderr, (name, result.stdout, result.stderr)
            print(f"{backend} {name}: {result.stderr.strip()}")


if __name__ == "__main__":
    if sys.argv[1] == "controls":
        controls(sys.argv[2])
    else:
        readback(*sys.argv[1:])
