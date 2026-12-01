"""Compile source-built slot 57 shapes and the shared raw-root descriptor path.

The mesh fixture has the v6 group-index exchange, a formatted heap read through
v_readfirstlane_b32, the three DS writes and reads, five barriers,
GS_ALLOC_REQ and pos0/prim exports. The MS and PS are compiled separately by
the native frontend; this test does not submit a GPU draw.

The partial-EXEC opt-in uses a join whose pos0.w source exists on one incoming
edge only: refused by default, accepted with X2W_MESH57_PARTIAL_ZERO=1, and the
emitted IR must select 0 on the edge that did not write it. The wrong-zero-VGPR
control and the ALU preconditions assert their exact refusal text. The count
clamp and a byte-count root V# with an OFFEN offset are checked in the DXIL
text, which compile_dxil dumps through X2W_DUMP_SHADER_IR.
"""

import argparse
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_compute_clear_check import write_request


MS = (
    "bfa00003 befe0481 be84047e 8706ff03 0f000000 bf850007 2c0a0a87 7e0c0280 "
    "d8340008 00000506 bfa3ffe3 bf8a0000 bf820004 bf8a0000 7e0c0280 d8d80008 "
    "05000006 befe04c1 9386ff03 00040018 8f078606 d7650000 02000ec1 d7660000 "
    "020200c1 bf8cc07f 7e140505 8714ff10 000003ff 8f148514 be930380 f4080509 "
    "28000000 7e02020a bf8cc07f e0002000 80050101 bf8c3f70 7e180501 870d8181 "
    "870e8383 bf8a0000 bf008006 bf840010 befe0404 bf880007 7e02020d 7e040280 "
    "7e06020e d8340000 00000102 d8340004 00000302 befe04c1 bfa3ffe3 bf8a0000 "
    "8f048c0d 887c0e04 bf900009 bf82000d bf8a0000 befe0404 bf880009 7e040280 "
    "d8d80000 01000002 d8d80004 03000002 bf8cc17f 7e1a0501 bf8cc07f 7e1c0503 "
    "befe04c1 36020081 2c040081 7e020d01 7e040d02 7e060280 7e0802f2 f80008cf "
    "04030201 7e0a020c f8000941 00000005 bf810000"
).split()

PS = "7e0002f2 f800180f 00000000 bf810000".split()

MS_LAYOUT = "mesh1 128 3 1 2 128 64 guest_root validate_uint_heap_reads"
MESH_ROOT = ('#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED),'
             'RootConstants(num32BitConstants=2,b0)"\n')
COMPUTE_ROOT = '#define RS "RootConstants(num32BitConstants=2,b1),CBV(b0),SRV(t0)"\n'
COMPUTE_SA = struct.pack("<7I", 0, 0, 0, 32 | (1 << 16), 1 | (1 << 20), 0, 10 << 1)
END = 0xbf810000


def words(text):
    return b"".join(struct.pack("<I", int(word, 16) if isinstance(word, str) else word) for word in text)


def run(command, env=None):
    return subprocess.run(command, capture_output=True, text=True, env=env)


def clean_environment():
    env = dict(os.environ)
    for name in ("X2W_MESH57_PARTIAL_ZERO", "X2W_DUMP_SHADER_IR", "X2W_MESH_DUMP_LAYOUT"):
        env.pop(name, None)
    return env


def root_signature(dxc, work, source):
    work.mkdir(parents=True, exist_ok=True)
    (work / "root.hlsl").write_text(source, encoding="ascii")
    result = run([str(dxc / "dxc.exe"), "-T", "rootsig_1_1", "-E", "RS", "-Fo",
                  str(work / "root.bin"), str(work / "root.hlsl")])
    assert not result.returncode, result.stderr
    return (work / "root.bin").read_bytes()


def mesh_compile(exe, dxc, case, code, root, name="real", extra=None, dump_ir=False):
    case.mkdir(parents=True, exist_ok=True)
    (case / (name + ".m57")).write_bytes(words(code))
    (case / (name + ".mslayout")).write_text(MS_LAYOUT + "\n", encoding="ascii")
    (case / (name + ".root")).write_bytes(root)
    env = clean_environment()
    if extra:
        env.update(extra)
    ir_path = case / "ir.ll"
    if dump_ir:
        env["X2W_DUMP_SHADER_IR"] = str(ir_path)
    result = run([str(exe), str(dxc), str(case / "cache"), "gfx1013-raw-ms",
                  str(case / (name + ".m57")), str(case / (name + ".ms57.cso"))], env=env)
    ir = ir_path.read_text() if dump_ir and ir_path.exists() else ""
    return result, ir


def ps_compile(exe, dxc, case):
    case.mkdir(parents=True, exist_ok=True)
    (case / "real.ps57").write_bytes(words(PS))
    (case / "real.pslayout").write_text("meshps1 0 0 64\n", encoding="ascii")
    return run([str(exe), str(dxc), str(case / "cache"), "gfx1013-raw-mesh-ps",
                str(case / "real.ps57"), str(case / "real.ps57.cso")], env=clean_environment())


def expect_refusal(result, text, output):
    assert result.returncode, "expected a refusal, compile_dxil succeeded: " + result.stdout
    assert result.stderr.strip() == text, "refusal text changed:\n" + result.stderr
    assert not output.exists(), "a refused shader must not publish a CSO"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compile_dxil", type=Path)
    parser.add_argument("dxc", type=Path)
    args = parser.parse_args()
    dxc = args.dxc.resolve()
    if dxc.is_file():
        dxc = dxc.parent
    with tempfile.TemporaryDirectory(prefix="mesh57-real-") as temp:
        work = Path(temp)
        root = root_signature(dxc, work, MESH_ROOT)

        real, real_ir = mesh_compile(args.compile_dxil, dxc, work / "real", MS, root, dump_ir=True)
        assert not real.returncode, real.stdout + real.stderr
        assert (work / "real" / "real.ms57.cso").stat().st_size > 0
        assert "requires_heap_r32_uint root=0 dword=0 mask=1023" in real.stdout, real.stdout
        ps = ps_compile(args.compile_dxil, dxc, work / "ps")
        assert not ps.returncode, ps.stdout + ps.stderr
        assert (work / "ps" / "real.ps57.cso").stat().st_size > 0

        # X2W_MESH_DUMP_LAYOUT prints the derived entry mapping on stderr.
        dumped, _ = mesh_compile(args.compile_dxil, dxc, work / "layout", MS, root,
                                 extra={"X2W_MESH_DUMP_LAYOUT": "1"})
        assert not dumped.returncode, dumped.stderr
        assert "mesh layout heap_sgpr=18 inputs=1" in dumped.stderr, dumped.stderr
        assert "  sgpr=16 root=0 count=2 root_address=0" in dumped.stderr, dumped.stderr

        # The opt-in shape: a scalar branch defines pos0.w (v9) on its
        # fall-through edge and jumps straight to the export on the other.
        # Both edges reach the same exp pos0.
        partial = list(MS)
        partial[41:41] = [0xbf008006, 0xbf840001, 0x7e1202f2]  # cmp s6,0; cbranch +1; v_mov v9,1.0
        assert partial[83] == "04030201"
        partial[83] = "09030201"  # exp pos0 channel 3 reads v9
        refused, _ = mesh_compile(args.compile_dxil, dxc, work / "partial-default", partial, root)
        expect_refusal(refused, "native compute +0x148: graphics register undefined on an incoming path: 265",
                       work / "partial-default" / "real.ms57.cso")
        accepted, ir = mesh_compile(args.compile_dxil, dxc, work / "partial-opt-in", partial, root,
                                    extra={"X2W_MESH57_PARTIAL_ZERO": "1"}, dump_ir=True)
        assert not accepted.returncode, accepted.stdout + accepted.stderr
        assert (work / "partial-opt-in" / "real.ms57.cso").stat().st_size > 0
        phi = re.search(r"(%t\d+) = phi i32 \[ 0, %mesh_edge\d+ \], \[ 1065353216, %mesh_edge\d+ \]", ir)
        assert phi, "the opt-in must select zero on the edge that did not write the VGPR:\n" + ir
        exported = re.search(r"(%t\d+) = bitcast i32 " + re.escape(phi.group(1)) + r" to float", ir)
        assert exported, ir
        assert re.search(r"storeVertexOutput\.f32\(i32 171, i32 0, i32 0, i8 3, float " +
                         re.escape(exported.group(1)) + r",", ir), ir

        # The same VGPR number leaves the exchange matcher: this is the
        # zero_vgpr!=5 gate, not the partial vector.
        wrong = list(MS)
        wrong[7] = 0x7e0a0280  # zero address in v5, DS fields still name v6
        for mode, extra in (("default", None), ("partial", {"X2W_MESH57_PARTIAL_ZERO": "1"})):
            case = work / ("wrong-zero-" + mode)
            result, _ = mesh_compile(args.compile_dxil, dxc, case, wrong, root, extra=extra)
            expect_refusal(result, "native compute +0x4: mesh group-index exchange shape or entry state is not covered",
                           case / "real.ms57.cso")

        # Counts above the declared mesh1 maxima are clamped, not refused.
        clamp = list(MS)
        assert clamp[39] == "870d8181" and clamp[40] == "870e8383"
        clamp[39:41] = [0xbe8d03ff, 0x3e8, 0xbe8e03ff, 0x3e8]  # s13=1000, s14=1000
        clamped, clamp_ir = mesh_compile(args.compile_dxil, dxc, work / "clamp", clamp, root, dump_ir=True)
        assert not clamped.returncode, clamped.stdout + clamped.stderr
        assert clamp_ir.count("store i32 1000,") == 2, clamp_ir
        vertex_select = re.search(r"(%t\d+) = select i1 %t\d+, i32 3, i32 %t\d+", clamp_ir)
        primitive_select = re.search(r"(%t\d+) = select i1 %t\d+, i32 1, i32 %t\d+", clamp_ir)
        counts = re.search(r"call void @dx\.op\.setMeshOutputCounts\(i32 168, i32 (%t\d+), i32 (%t\d+)\)", clamp_ir)
        assert vertex_select and primitive_select and counts, clamp_ir
        assert counts.group(1) == vertex_select.group(1) and counts.group(2) == primitive_select.group(1), clamp_ir

        # The widened mesh integer ALU subset. v_add_co_ci_u32 needs a reaching
        # VCC carry word; the mesh entry has none, which is asserted below.
        alu = {
            "sub_nc": [0x4c120501],                       # v_sub_nc_u32 v9, v1, v2
            "subrev_nc": [0x4e140501],                    # v_subrev_nc_u32 v10, v1, v2
            "add_co_ci": [0xbeea0480, 0x50160501],        # s_mov_b64 vcc,0; v_add_co_ci_u32 v11, v1, v2
            "lshl2_add": [0x978f0706],                    # s_lshl2_add_u32 s15, s6, s7
            "cmpk_lg": [0xb2060000],                      # s_cmpk_lg_i32 s6, 0
        }
        alu_ir = {}
        for name, inserted in alu.items():
            code = list(MS)
            code[0x144 // 4:0x144 // 4] = inserted
            result, ir = mesh_compile(args.compile_dxil, dxc, work / ("alu-" + name), code, root, dump_ir=True)
            assert not result.returncode, name + ": " + result.stdout + result.stderr
            assert (work / ("alu-" + name) / "real.ms57.cso").stat().st_size > 0
            alu_ir[name] = ir
        assert re.search(r"shl i32 %t\d+, 2\b", alu_ir["lshl2_add"]), alu_ir["lshl2_add"]
        assert not re.search(r"shl i32 %t\d+, 2\b", real_ir), "the baseline must not already shift by two"

        missing_vcc = list(MS)
        missing_vcc[0x144 // 4:0x144 // 4] = [0x50160501]
        result, _ = mesh_compile(args.compile_dxil, dxc, work / "alu-no-vcc", missing_vcc, root)
        expect_refusal(result, "native compute +0x144: unproven mesh entry register 106",
                       work / "alu-no-vcc" / "real.ms57.cso")

        # Boundary of the same subset: v_sub_co_ci_u32 stays unlisted.
        outside = list(MS)
        outside[0x144 // 4:0x144 // 4] = [0x52160501]
        result, _ = mesh_compile(args.compile_dxil, dxc, work / "alu-outside", outside, root)
        expect_refusal(result, "native compute +0x144: unsupported mesh instruction or EXEC state: v_sub_co_ci_u32",
                       work / "alu-outside" / "real.ms57.cso")

        # The byte-count root V# accepts a nonzero OFFEN offset in the shared
        # compute lowering. The raw-load decoder still refuses IDXEN before
        # this path, so only the immediate offset widened.
        compute_root = root_signature(dxc, work / "compute-root", COMPUTE_ROOT)

        def vsharp(stride_one, fmt=0x31016fac):
            code = [0xbe880306, 0xbe890307]  # s_mov_b32 s8, s6 ; s_mov_b32 s9, s7
            if stride_one:
                code += [0x8809ff09, 0x10000]  # s_or_b32 s9, s9, 0x10000
            code += [0xbe8a03c1, 0xbe8b03ff, fmt]  # s10=-1 ; s11=format
            return code

        def root_load(offen=True, idxen=False, offset=0):
            return [0xe0300000 | (0x1000 if offen else 0) | (0x2000 if idxen else 0) | offset,
                    0x80020101]  # buffer_load_dword v0, v1, s[8:11], soffset 0

        def compute_compile(case, code):
            case.mkdir(parents=True, exist_ok=True)
            marker = write_request(case, code, compute_root, COMPUTE_SA)
            env = clean_environment()
            env["X2W_DUMP_SHADER_IR"] = str(case / "ir.ll")
            result = run([str(args.compile_dxil), str(dxc), str(case / "cache"),
                          "gfx1013-direct-cs@0", str(marker), str(marker.with_suffix(".cso"))], env=env)
            ir = (case / "ir.ll").read_text() if (case / "ir.ll").exists() else ""
            return result, ir

        for name, stride_one, load in (
                ("offen-stride-one", True, root_load(offset=16)),
                ("offen-zero-stride", False, root_load(offset=16))):
            code = [*vsharp(stride_one), 0x7e020280, *load, END]
            result, ir = compute_compile(work / ("root-" + name), code)
            assert not result.returncode, name + ": " + result.stderr
            assert re.search(r"add i32 %t\d+, 16", ir), "OFFEN offset is not part of the address:\n" + ir

        for name, load, text in (
                ("no-offen", root_load(offen=False),
                 "native compute +0x20: unsupported raw root buffer descriptor or offset"),
                ("idxen", root_load(idxen=True),
                 "native compute +0x20: raw buffer load needs a linear byte offset and no modifiers")):
            code = [*vsharp(True), 0x7e020280, *load, END]
            result, _ = compute_compile(work / ("root-" + name), code)
            assert result.returncode, name + ": expected a refusal"
            assert result.stderr.strip() == text, result.stderr

        print("real mesh v6 exchange:", (work / "real" / "real.ms57.cso").stat().st_size, "bytes,",
              (work / "ps" / "real.ps57.cso").stat().st_size, "PS bytes; partial-zero refused by",
              "default and accepted with the switch; clamp, ALU subset and root V# checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
