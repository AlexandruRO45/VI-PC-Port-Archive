"""Compile and draw source-built W6 pixel descriptor waterfalls."""

import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import patched_pixel, publish, signature, vertex, words
from native_indexed_pixel_texture_check import MIP_POINT_SAMPLER, NONUNIFORM_SPAN, WATERFALL_TABLE, table_source
from native_scalar_lds_check import sop1, vmove


def waterfall(image, *, compare="cmpx", reverse=False, signed=False, wave32=False, clause=False,
              separate_shift=False, byte_key=False, offset=0, top_slot=False,
              compare_key=50, compare_vgpr=9, save_src=None, save_dst=58, escape=None,
              parent=52, clobber_parent=False):
    # s50 holds the key read from v9, parent holds the entering EXEC, and
    # s[54:55] the pending lanes. s[48:49] points to the descriptor table.
    move = 3 if wave32 else 4
    block = [0x36121281]  # v_and_b32 v9, 1, v9
    if top_slot:
        block += [0x381212ff, 0x07fffffe]  # v_or_b32 v9, 0x07fffffe, v9
    if byte_key:
        block += [0x34121285]  # v_lshlrev_b32 v9, 5, v9
    block += [sop1(move, parent, 126), sop1(move, 54, 126)]
    if clobber_parent:
        block += [sop1(3, parent, 128)]
    head = len(block)
    block += [0x7e640509]  # v_readfirstlane_b32 s50, v9
    cmp_dst = {"cmpx": 126, "vcc": 106, "sgpr": 56}[compare]
    cmp_op = 0xd2 if compare == "cmpx" else 0xc2
    if signed:
        cmp_op -= 0x40
    if reverse or compare == "sgpr":
        a, b = compare_key, 256 + compare_vgpr
        if reverse:
            a, b = b, a
        block += [0xd4000000 | (cmp_op << 16) | cmp_dst, a | (b << 9)]
    else:
        block += [0x7c000000 | (cmp_op << 17) | (compare_vgpr << 9) | compare_key]
    if compare != "cmpx":
        block.append(sop1(0x3c if wave32 else 0x24, save_dst, cmp_dst if save_src is None else save_src))
    offset_reg = 51 if separate_shift else 50
    if not byte_key:
        block += [0x8f008532 | (offset_reg << 16)]  # s_lshl_b32 sOff, s50, 5
    if clause:
        block += [0xbfa10000]  # s_clause 0
    block += [0xf40c0418, (offset_reg << 25) | offset, 0xbf8cc07f, *image]  # load, wait, image
    block += [sop1(0x47 if wave32 else 0x3a, 54, 54)]
    block += [0xbf890000 | ((head - len(block) - 1) & 0xffff), sop1(move, 126, parent)]
    if escape is not None:
        block += [vmove(32, escape)]
    return block


def image(op, addr, mask=7):
    return [0xf0000008 | (op << 18) | (mask << 8), (11 << 21) | (4 << 16) | (32 << 8) | addr]


def root_signature(work, sdk, name, declaration):
    hlsl, binary = work / f"{name}.hlsl", work / f"{name}.root"
    hlsl.write_text(f'#define RS "{declaration}"\n', encoding="ascii")
    subprocess.run([sdk / "dxc.exe", "-T", "rootsig_1_1", "-E", "RS", hlsl, "-Fo", binary], check=True)
    return binary.read_bytes()


def compile_pair(work, compiler, sdk, name, vs, ps, root, *, ps_inputs=None, refusal=None):
    request, output = work / name, work / "objects"
    key = publish(request, vs, ps, root, ps_inputs=ps_inputs)
    result = subprocess.run([compiler, sdk, work / "cache", "gfx1013-container-pair", "--requests", request, output],
                            capture_output=True, text=True)
    manifest = output / f"{key}.txt"
    if refusal:
        assert result.returncode and refusal in result.stderr and not manifest.exists(), (name, result.stderr)
        print(name, "refused")
        return None
    assert result.returncode == 0, (name, result.stdout, result.stderr)
    return manifest.read_text().splitlines(), output / f"{key}.ps.cso", output / f"{key}.vs.cso"


def check_dxil(sdk, ps, calls, binding_span=None):
    dump = subprocess.check_output([sdk / "dxc.exe", "-dumpbin", ps], text=True)
    if binding_span:
        assert [(int(lo), int(hi)) for lo, hi in NONUNIFORM_SPAN.findall(dump)] == [binding_span], dump
    else:
        assert re.search(r"call %dx\.types\.Handle @dx\.op\.createHandleFromHeap\([^\n]+i1 false, i1 true\)", dump), dump
    for op, count in calls.items():
        assert len(re.findall(rf"call %dx\.types\.\w+(?:\.f32)? @dx\.op\.{op}\(", dump)) == count, dump


def controls(work, compiler, sdk):
    root = root_signature(work, sdk, "table", "DescriptorTable(SRV(t0, numDescriptors=4))")
    vs = vertex()
    # s44:47 = normalized clamp, point XY/mip, max LOD 15.996.
    sampler = [0xbeac0392, 0xbead03ff, 0x00fff000, 0xbeae03ff, 0x04000000, 0xbeaf0380]

    def code(op, heap=False, reuse_saved_exec=False, **variant):
        initial = [sop1(4, 58, 126), sop1(10, 126, 126)] if reuse_saved_exec else [sop1(3, s, 129) for s in (58, 59)]
        setup = [sop1(3, 48, 8 if heap else 0), sop1(3, 49, 128), *sampler,
                 0x7e120f00,  # v9 = u32(SV_Position.x)
                 *[vmove(v, 128) for v in range(10, 16)], sop1(3, 51, 129), sop1(3, 56, 129)]
        mask = 1 if op in (68, 71) else 7
        return initial + setup + waterfall(image(op, 10, mask), **variant)

    def pixel(op=39, *, reuse_saved_exec=False, **variant):
        program = code(op, reuse_saved_exec=reuse_saved_exec, **variant)
        if reuse_saved_exec:
            # An old exact-coverage tag must not survive the overwrite of s[58:59].
            program += [0x87fe3a7e]  # s_and_b64 exec, exec, s[58:59]
        return patched_pixel(len(program), program, table=True, wave32=variant.get("wave32", False),
                             input_address=1 << 8, input_signature=((b"ISG1", signature(b"SV_Position", 1)),),
                             export=(0xf800180f, 0x20202020 if op not in (68, 71) else 0x23222120))

    cases = (
        ("clause", 39, {"clause": True}, {"sampleLevel.f32": 1}),
        ("vcc", 39, {"compare": "vcc"}, {"sampleLevel.f32": 1}),
        ("sgpr-reverse", 39, {"compare": "sgpr", "reverse": True, "signed": True}, {"sampleLevel.f32": 1}),
        ("wave32", 39, {"compare": "vcc", "wave32": True, "byte_key": True}, {"sampleLevel.f32": 1}),
        ("wave32-odd-parent", 39, {"compare": "vcc", "wave32": True, "byte_key": True, "parent": 53},
         {"sampleLevel.f32": 1}),
        ("sample-l", 36, {"separate_shift": True, "offset": 32}, {"sampleLevel.f32": 1}),
        ("sample-d", 34, {"reverse": True}, {"sampleGrad.f32": 1}),
        ("load-mip", 1, {"offset": 64, "byte_key": True}, {"textureLoad.f32": 1}),
        ("get-resinfo", 14, {}, {"getDimensions": 1}),
        ("gather-l", 68, {}, {"textureLoad.f32": 4}),
        ("gather-lz", 71, {}, {"textureGather.f32": 1}),
    )
    for name, op, variant, calls in cases:
        manifest, ps, _ = compile_pair(work, compiler, sdk, name, vs, pixel(op, **variant), root)
        offset = variant.get("offset", 0)
        views = [line for line in manifest if line.startswith("srv ")]
        assert views == [f"srv {j} tex2d table 0 {offset + 32 * j}" for j in range(2)], views
        check_dxil(sdk, ps, calls, (0, 1))
        print(name, "bound span", offset, offset + 32)

    # Exercise the heap path as well as the linked bound-table path above.
    source, ps = work / "heap", work / "heap.cso"
    source.with_suffix(".pslayout").write_text("meshps1 256 256 64 guest_root\n", encoding="ascii")
    source.with_suffix(".root").write_bytes(root_signature(work, sdk, "heap-root",
                                                           "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED)"))
    source.write_bytes(words(*code(1, heap=True, compare="vcc", separate_shift=True, offset=32),
                             0xf800180f, 0x20202020, 0xbf810000))
    result = subprocess.run([compiler, sdk, work / "cache", "gfx1013-raw-mesh-ps", source, ps],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    check_dxil(sdk, ps, {"textureLoad.f32": 1})
    print("heap load-mip with a nonuniform handle")

    failures = (
        ("wave32-clobbered-parent", {"compare": "vcc", "wave32": True, "byte_key": True, "parent": 53,
                                      "clobber_parent": True},
         "the pending or restored lanes are not a copy of the entering EXEC"),
        ("escape-offset", {"separate_shift": True, "escape": 51}, "graphics register undefined on an incoming path: 51"),
        ("escape-save", {"compare": "vcc", "escape": 58}, "graphics register undefined on an incoming path: 58"),
        ("escape-save-high", {"compare": "vcc", "escape": 59}, "graphics register undefined on an incoming path: 59"),
        ("escape-compare", {"compare": "sgpr", "escape": 56}, "unbound numeric SGPR"),
        ("wrong-vgpr", {"compare": "vcc", "compare_vgpr": 10}, "compare does not select"),
        ("wrong-sgpr", {"compare": "vcc", "compare_key": 51}, "compare does not select"),
        ("wrong-compare-mask", {"compare": "sgpr", "save_src": 106}, "does not immediately select"),
        ("unaligned-immediate", {"offset": 16}, "descriptor byte offset is not 32-byte aligned"),
        ("offset-short-table", {"offset": 96}, "indexed SRV span exceeds its declared root range"),
        ("offset-wrap", {"offset": 32, "top_slot": True}, "waterfall descriptor span crosses a 32-bit descriptor-byte wrap"),
    )
    for name, variant, refusal in failures:
        compile_pair(work, compiler, sdk, name, vs, pixel(**variant), root, refusal=refusal)
    for reg in (16, 48, 50, 52, 54):
        compile_pair(work, compiler, sdk, f"save-overlaps-s{reg}", vs, pixel(compare="vcc", save_dst=reg), root,
                     refusal="s_and_saveexec destination overlaps")
    compile_pair(work, compiler, sdk, "escape-old-exec-tag", vs, pixel(compare="vcc", reuse_saved_exec=True), root,
                 refusal="graphics wave or control-flow instruction")


def draw(work, compiler, sdk, writer, adapter):
    subprocess.run([writer, "--write-fixture", work], check=True)
    vs, ps, root = [(work / name).read_bytes() for name in ("vertex.bin", "pixel.bin", "root.bin")]
    source, table_start, initial = table_source(ps)
    first_sample = table_start + 14
    assert source[first_sample:first_sample + 2] == [0xf09c0708, 0x01642006]
    prefix = [*initial, *source[:table_start], *source[table_start + 2:table_start + 4],
              0xf40c0618, 0xfa000040, *MIP_POINT_SAMPLER, *source[table_start + 7:first_sample],
              0x10120cf6, 0x101212f4, 0x7e120f09]  # v9 = pixel column from U
    # Payloads for explicit level one, explicit gradients selecting mip 1,
    # and integer texel coordinates at mip 1.
    level = [vmove(60, 262), vmove(61, 263), vmove(62, 242)]
    grad = [vmove(60, 255), 0x3e000000, vmove(61, 128), vmove(62, 128),
            vmove(63, 255), 0x3e800000, vmove(64, 262), vmove(65, 263)]
    load = [0x10780cff, 0x41000000, 0x107a0ef6, 0x7e780f3c, 0x7e7a0f3d, vmove(62, 129)]
    cases = (
        ("vcc-clause", 39, 6, [], "alternate", {"compare": "vcc", "clause": True}),
        ("sgpr-sample-l-offset", 36, 60, level, "offset", {"compare": "sgpr", "reverse": True,
                                                           "separate_shift": True, "offset": 32}),
        ("sample-d", 34, 60, grad, "implicit", {"reverse": True}),
        ("load-mip", 1, 60, load, "implicit", {"byte_key": True}),
    )
    for name, op, addr, prep, mode, variant in cases:
        program = words(*prefix, *prep, *waterfall(image(op, addr), **variant), *source[first_sample + 2:])
        manifest, pixel, vertex_dxil = compile_pair(work, compiler, sdk, name, vs, program, root, ps_inputs=(2, 2))
        views = []
        for line in manifest:
            if not line.startswith("srv "):
                continue
            _, register, kind, table, parameter, offset = line.split()
            view = WATERFALL_TABLE[int(offset)]
            assert (int(register), kind, table, parameter) == (len(views), "buf" if view == "buf" else "tex2d",
                                                                "table", "0"), line
            views.append(view)
        result = subprocess.run([writer, "--waterfall", adapter, sdk, work / "cache", pixel, vertex_dxil,
                                 mode, ",".join(views)], capture_output=True, text=True)
        print(name, result.stdout.strip(), result.stderr.strip())
        if result.returncode == 77:
            return 77
        assert result.returncode == 0, (name, result.stderr)
    return 0


if __name__ == "__main__":
    compiler, sdk, *gpu = sys.argv[1:]
    with TemporaryDirectory(prefix="w6-", dir=Path(compiler).resolve().parent) as folder:
        if gpu:
            sys.exit(draw(Path(folder), compiler, Path(sdk), *gpu))
        controls(Path(folder), compiler, Path(sdk))
