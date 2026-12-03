"""Native pixel SMEM with GFX10 cache policies and read-only bindings."""
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native_direct_container_check import compute, patched_pixel, signature, words
from native_scalar_lds_check import sop1, vmove


DLC = 1 << 14
GLC = 1 << 16
NULL = 125
WAIT_LGKM = 0xbf8cc07f
ADDRESS = "unsupported scalar memory addressing"
OPTIONS = (0, DLC, GLC, DLC | GLC)
LOAD_OPS = (*range(5), *range(8, 13))


def smem(op, dst, base, offset=0, soffset=NULL, policy=0):
    return [0xf4000000 | op << 18 | dst << 6 | base // 2 | policy, soffset << 25 | offset]


def pixel(code, buffered=False):
    # s[0:1] is a root SRV address or a zero-extended descriptor-table address.
    root = (3, 0, 1, 0, 0) if buffered else (1, 0, 2, 0, 0)
    return patched_pixel(len(code), code, root_inputs=(root,), export=(0xf800180f, 0x03020100),
                         input_signature=((b"OSG1", signature(b"SV_Target", 64)),))


def fixture(op, policies):
    count = 1 << (op & 7)
    code = []
    if op >= 8:
        # The s_load_dwordx4 also exercises table descriptor provenance with cache modifiers.
        code += [sop1(3, 1, 128), *smem(2, 4, 0, offset=32, policy=policies[-1]), WAIT_LGKM]
    code += [sop1(3, 2, 136)]  # s2 = byte offset 8
    # Each channel observes the last DWORD from a different load. The register
    # offset and immediate are both nonzero in two of the four cases.
    for channel, policy in enumerate(policies):
        code += smem(op, 16, 4 if op >= 8 else 0, offset=16 + 48 * channel,
                     soffset=2 if channel >= 2 else NULL, policy=policy)
        code += [WAIT_LGKM, vmove(channel, 16 + count - 1)]
    return pixel(code, buffered=op >= 8)


def run(*command):
    return subprocess.run(command, capture_output=True, text=True)


def controls(work, dump, compute_dump):
    guest = work / "pixel.cdx"

    def translate(data):
        guest.write_bytes(data)
        return run(dump, guest)

    for op in LOAD_OPS:
        base = translate(fixture(op, (0,) * 4))
        flagged = translate(fixture(op, OPTIONS))
        assert base.returncode == flagged.returncode == 0, (op, base.stderr, flagged.stderr)
        assert flagged.stdout == base.stdout, (op, flagged.stdout, base.stdout)
        loads = re.findall(r"call .*?@dx\.op\.rawBufferLoad\.i32\(i32 139, [^,]+, i32 ([^,]+),", flagged.stdout)
        chunks = max(1, (1 << (op & 7)) // 4)
        assert len(loads) == 4 * chunks and loads[:chunks] == [str(16 + 16 * j) for j in range(chunks)], (op, loads)

    invalid = [(f"reserved second-word bit {bit}", smem(0, 16, 0, 1 << bit, policy=DLC), ADDRESS)
               for bit in range(21, 25)]
    invalid += [(f"reserved first-word bit {bit}", smem(0, 16, 0, policy=DLC | 1 << bit), ADDRESS)
                for bit in (13, 15, 17)]
    invalid += [(f"special SOFFSET {reg}", smem(0, 16, 0, soffset=reg, policy=GLC), ADDRESS)
                for reg in (106, 107, 124, 126, 127)]
    invalid += [(f"unsupported opcode {op}", smem(op, 16, 0, policy=GLC), ADDRESS)
                for op in (5, 16, 24, 31, 32, 36, 37, 38, 39, 40, 41, 42, 0x42)]
    invalid += [
        ("unassigned opcode", smem(13, 16, 0, policy=GLC), "unknown gfx1013 opcode 13"),
        ("negative immediate", smem(0, 16, 0, 0x1ffffc, 2, GLC), ADDRESS),
        ("buffer immediate sign bit", smem(8, 16, 0, 0x100000, policy=GLC), ADDRESS),
        ("unaligned immediate", smem(0, 16, 0, 2, policy=DLC), ADDRESS),
        ("unaligned destination", smem(1, 17, 0, policy=DLC), ADDRESS),
        ("unaligned buffer base", smem(8, 16, 2, policy=DLC), ADDRESS),
        ("out-of-range base", smem(0, 16, 106, policy=DLC), ADDRESS),
        ("out-of-range destination", smem(4, 92, 0, policy=DLC), "unsupported scalar memory destination range"),
        ("misaligned register offset", [sop1(3, 2, 130), *smem(0, 16, 0, soffset=2, policy=DLC)],
         "unbounded or unaligned root descriptor index"),
        ("unmapped base", smem(0, 16, 6, policy=DLC), "direct descriptor address outside bound table"),
        ("root load exceeds binding span", smem(4, 16, 0, 65504, policy=DLC), "unsupported root descriptor load range"),
    ]
    for name, code, expected in invalid:
        result = translate(pixel([*code, WAIT_LGKM, *(vmove(channel, 128) for channel in range(4))]))
        assert result.returncode and expected in result.stderr and not result.stdout, (name, result.stderr)
    for policy in OPTIONS:
        code = [*smem(0, 16, 0, offset=16, policy=policy), WAIT_LGKM, 0xbf810000]
        guest.write_bytes(compute(words(*code), root_descriptor=True))
        result = run(compute_dump, guest)
        if policy:
            assert result.returncode and ADDRESS in result.stderr and not result.stdout, result.stderr
        else:
            assert result.returncode == 0 and "rawBufferLoad.i32" in result.stdout, result.stderr
    print(f"{len(LOAD_OPS)} load shapes have identical DXIL IR with and without cache policies; {len(invalid)} refusals")


def draw(work, adapter, compiler, renderer, sdk):
    dxc = Path(sdk) / "dxc.exe"
    vertex_src, vertex = work / "vertex.hlsl", work / "vertex.cso"
    vertex_src.write_text("float4 main(uint i:SV_VertexID):SV_Position {"
                          "return float4(i==1?3:-1,i==2?3:-1,0,1);}\n", encoding="ascii")
    subprocess.run([dxc, "-T", "vs_6_0", "-Fo", vertex, vertex_src], check=True)
    # Integer increments on the mantissa yield distinct, exactly representable floats.
    data = [0x3f800000 + 17 * i for i in range(64)]
    srv = ",".join(f"{word:08x}" for word in data)
    expected = work / "expected.bin"
    for op in LOAD_OPS:
        guest, shader = work / f"load-{op}.ps86", work / f"load-{op}.cso"
        root_src = guest.with_suffix(".hlsl")
        root = "DescriptorTable(SRV(t0,numDescriptors=2))" if op >= 8 else "SRV(t0)"
        root_src.write_text(f'#define RS "{root}"\n', encoding="ascii")
        subprocess.run([dxc, "-T", "rootsig_1_1", "-E", "RS", "-Fo", guest.with_suffix(".root"), root_src], check=True)
        guest.write_bytes(fixture(op, OPTIONS))
        built = run(compiler, sdk, work / "cache", "gfx1013-mesh86-ps", guest, shader)
        assert built.returncode == 0, (op, built.stdout, built.stderr)
        last = (1 << (op & 7)) - 1
        rgba = [data[4 + 12 * channel + (2 if channel >= 2 else 0) + last] for channel in range(4)]
        expected.write_bytes(words(*rgba) * 16)
        command = (renderer, adapter, "--startup-pixel-words", vertex, shader, "8", "2", expected, srv)
        result = run(*command)
        if result.returncode == 77:
            print(result.stdout, result.stderr)
            return 77
        assert result.returncode == 0, (op, result.stdout, result.stderr)
        if op == 0:
            print(result.stdout, end="")
            # Check that the comparison detects a channel-order error.
            expected.write_bytes(words(*reversed(rgba)) * 16)
            wrong = run(*command)
            assert wrong.returncode == 1 and "pixel mismatch (0,0)" in wrong.stderr, (wrong.stdout, wrong.stderr)
    print(f"{len(LOAD_OPS)} draws matched all words of all 16 pixels; swapped-channel reference failed as expected")
    return 0


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    with TemporaryDirectory(prefix="graphics-smem-", dir=Path.cwd()) as folder:
        work = Path(folder)
        if mode == "controls":
            controls(work, *args)
        else:
            sys.exit(draw(work, mode, *args))
