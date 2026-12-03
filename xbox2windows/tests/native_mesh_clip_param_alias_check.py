"""Validate reflected mesh clip aliases and reject unproven copies."""

from pathlib import Path
import re
import subprocess
import sys
import tempfile

from native_direct_container_check import mesh
from native_direct_mesh_check import _sop1, triangle
from native_mesh_output_mask_check import guarded_allocation, saveexec_skip
from native_mesh_packed_rows_vcc_check import definitions


def main():
    compiler, sdk = map(Path, sys.argv[1:])
    program = triangle()
    position = (b"SV_Position", 1, 3, 0, 15)
    texcoord = (b"TEXCOORD", 0, 3, 2, 1)
    clip_record = (7, 1, 0, 0, 0, 0)
    generic_record = (6, 2, 1, 0, 0, 0)
    pos = program[11:13]
    clip_sources = pos[1]
    other = [0xf8000211, 1]  # exp param1 v1
    out = Path(__file__).resolve().parents[1] / "out"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)

        def check(name, mask, *, staged=False, middle=(), alias_mask=None,
                  alias_sources=clip_sources, records=(clip_record, generic_record),
                  cull=False, signature_mask=None, refusal=None):
            semantic = (b"SV_CullDistance", 3) if cull else (b"SV_ClipDistance", 2)
            distances = (*semantic, 3, 1, mask if signature_mask is None else signature_mask)
            clip = [0xf80008d0 | mask, clip_sources]
            alias = [0xf8000200 | (mask if alias_mask is None else alias_mask), alias_sources]
            exports = [*pos, *clip, *middle, *alias]
            if staged:
                # Stage the triangle first and export vertices under the
                # same narrowed EXEC mask and whole-wave skip.
                code = [*guarded_allocation(), *program[5:11], *program[13:-1],
                        _sop1(3, 20, 131), *saveexec_skip(exports), program[-1]]
            else:
                code = [*program[:11], *exports, *program[13:]]
            control = (1 << 22) | (mask << (8 if cull else 0))
            source = root / f"{name}.dxbc"
            source.write_bytes(mesh(code, control, (position, distances, texcoord), records))
            dxil = root / f"{name}.dxil"
            result = subprocess.run([compiler, sdk, root / "cache", "gfx1013-container-ms", source, dxil],
                                    capture_output=True, text=True)
            if refusal:
                assert result.returncode and refusal in result.stderr and not dxil.exists(), (name, result.stderr)
                return
            assert result.returncode == 0, (name, result.stdout, result.stderr)
            text = subprocess.check_output([sdk / "dxc.exe", "-dumpbin", dxil], text=True)
            actual = re.findall(
                r"call void @dx\.op\.storeVertexOutput\.f32\(i32 171, i32 (\d+), i32 0, i8 (\d+), "
                r"float (%[\w.]+), i32 %[\w.]+\)", text)
            expected = [(0, c) for c in range(4)] + [(1, c) for c in range(mask.bit_count())] + [(2, 0)]
            assert [(int(e), int(c)) for e, c, _ in actual] == expected, (name, text)
            defs = definitions(text)
            enabled = [i for i in range(4) if mask & (1 << i)]
            assert [defs[value] for _, _, value in actual[4:-1]] == [defs[actual[i][2]] for i in enabled], (name, text)
            components = "".join("xyzw"[i] for i in enabled)
            assert re.search(rf"^;\s*SV_ClipDistance\s+0\s+{components}\s+1\b", text, re.M), (name, text)
            if staged:
                assert "meshPositionWritten" in text and "%mesh_work" in text, (name, text)

        error = "unsupported packed vertex export"
        check("full-clip-after-higher-param", 15, middle=other)
        check("partial-clip-with-padding", 3, middle=other, alias_sources=clip_sources ^ 0xffff0000)
        check("partial-clip-saveexec", 12, middle=other, staged=True)
        check("enabled-source-changed", 3, middle=other, alias_sources=clip_sources ^ 1, refusal=error)
        check("register-rewritten-between", 3, middle=[0x7e020280, *other], refusal=error)  # v_mov_b32 v1, 0
        check("different-mask", 3, middle=other, alias_mask=1, refusal=error)
        check("different-columns", 3, middle=other, signature_mask=12, refusal=error)
        check("different-usage", 3, middle=other, records=((8, *clip_record[1:]), generic_record), refusal=error)
        check("ambiguous-output-record", 3, middle=other, records=(clip_record, generic_record, clip_record),
              refusal=error)
        check("cull-distance", 3, middle=other, cull=True, refusal=error)


if __name__ == "__main__":
    main()
