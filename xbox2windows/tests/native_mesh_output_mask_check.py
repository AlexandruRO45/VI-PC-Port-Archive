"""Check vertex attribute coverage for staged gfx1013 mesh exports."""

from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from native_direct_container_check import pack, signature_rows, words
from native_direct_mesh_check import TRIANGLE_LAYOUT, triangle


def guarded_allocation():
    return [
        0x9396ff03, 0x40018,          # s22 = wave index from s3
        0xd7650000, 0x100c1,          # v0 = mbcnt_lo(-1, 0)
        0xd7660000, 0x200c1,          # v0 = mbcnt_hi(-1, v0)
        0xd7460000, 22 | (134 << 9) | (256 << 18),  # v0 = wave * 64 + lane
        0xbe860383, 0xbe870381,        # s6 = vertex count, s7 = primitive count
        0xbe8c047e,                  # save full EXEC in s[12:13]
        0xbf068116, 0x858e807e,       # fallback mask in s[14:15] from wave == 1
        0xd5010018, 6 | (129 << 9) | (14 << 18),  # fallback vertex count = 1
        0xd5010019, 7 | (129 << 9) | (14 << 18),  # fallback primitive count = 1
        0x7e0c0518, 0x7e0e0519,       # move the two counts back to s6 and s7
        0x7da40080, 0xbf88000d,       # CMPX thread == 0, skip to wait
        0x8f078c07, 0x8aea0e7e, 0x88060607, 0xbefc0306,  # pack counts into m0
        0xbf900009, 0xbf8c0000, 0xbf870006, 0xbf8a0000,  # allocate and skip dummy exports
        0x7e147081, 0xf80008c0, 0, 0xf8000941, 10,      # null POS0 and culled primitive
        0xbf8cff0f, 0xbefe040c, 0xbf8a0000,             # restore EXEC and reconverge
    ]


def reflected_mesh(code, rows, attribute, clip_control=0):
    record = 112
    io = record + 84
    body = bytearray(io + 0x450)
    struct.pack_into('<Q', body, 0, 6)
    for offset in (8, 16, 24, 32, 40, 48, 96):
        struct.pack_into('<Q', body, offset, 0xDEADBEEFDEADBEEF)
    struct.pack_into('<Q', body, 72, record)
    struct.pack_into('<QQ', body, record, len(body), len(code))
    body[io + 0xc8:io + 0xce] = bytes(attribute)
    struct.pack_into('<I', body, io + 0x188, 1)
    struct.pack_into('<I', body, io + 0x194, clip_control)
    struct.pack_into('<HHH', body, io + 0x448, 128, 3, 1)
    body[io + 0x44f] = 2
    position = (b'SV_Position', 1, 3, 0, 15)
    return pack(body + code, ((b'OSG1', signature_rows([position, *rows])),))


def exec_skip(body, compare=0x7da80014, saved=12):
    # Default: v_cmpx_gt_u32 s20, v0. The outer EXEC is already saved.
    return [compare, 0xbf880000 | len(body), *body, 0xbefe0400 | saved]


def saveexec_skip(body):
    # v_cmp_gt_u32 vcc, s20, v0; s_and_saveexec_b64 s[14:15], vcc.
    return [0x7d880014, 0xbe8e246a, 0xbf880000 | len(body), *body, 0xbefe040e]


def main():
    compiler, sdk = map(Path, sys.argv[1:])
    out_dir = Path(__file__).resolve().parents[1] / 'out'
    out_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        root = Path(tmp)
        program = triangle()
        pos = program[11:13]
        param = [0xf8000201, 1]  # exp param0 v1
        # The primitive is staged before any positions. Define the vertex data at full EXEC.
        prefix = guarded_allocation() + program[5:11] + program[13:-1] + [
            0xbe940382,                   # s20 = 2 (strictly below the three allocated vertices)
            0xbe950383,                   # s21 = 3
            0x7e0c0214,                   # v6 = s20
        ]
        mask_error = 'mesh vertex outputs do not share the position mask'

        def run(name, body, *, stores=5, semantic='TEXCOORD', reflection=None, refusal=None):
            code = words(*prefix, *body, program[-1])
            guest = root / (name + ('.dxbc' if reflection else '.m57'))
            kind = 'gfx1013-container-ms' if reflection else 'gfx1013-raw-ms'
            if reflection:
                guest.write_bytes(reflected_mesh(code, *reflection))
            else:
                guest.write_bytes(code)
                guest.with_suffix('.mslayout').write_text(TRIANGLE_LAYOUT)
            out = root / (name + '.dxil')
            result = subprocess.run([compiler, sdk, root / 'cache', kind, guest, out],
                                    capture_output=True, text=True)
            if refusal:
                assert result.returncode and refusal in result.stderr and not out.exists(), (name, result.stderr)
                print(f'{name}: refused with {refusal}')
                return ''
            assert result.returncode == 0, (name, result.stdout, result.stderr)
            dump = subprocess.check_output([sdk / 'dxc.exe', '-dumpbin', out], text=True)
            assert '@meshPositionWritten' in dump and '@meshPackedIndices' in dump, name
            assert 'SV_Position' in dump and semantic in dump, name
            assert dump.count('call void @dx.op.setMeshOutputCounts(') == 1, name
            assert dump.count('call void @dx.op.emitIndices(') == 1, name
            # Dummy vertex stores end in constant 0. Count only the real lane-indexed writes.
            lane_stores = re.findall(r'call void @dx\.op\.storeVertexOutput\.\w+\([^\n]+, i32 %[\w.]+\)', dump)
            assert len(lane_stores) == stores, (name, lane_stores)
            assert dump.rindex(lane_stores[-1]) < dump.index('call void @dx.op.emitIndices('), name
            print(f'{name}: validated DXIL with {stores} lane-indexed vertex stores')
            return dump

        run('param-before-position-same-skip', saveexec_skip(param + pos))
        dump = run('position-skip-param-full', exec_skip(pos) + param)
        # The whole-wave EXECZ condition alone is insufficient when s20 < vertex_count.
        # The store branch must intersect the output bound and the lane predicate.
        assert re.search(r'(?P<mask>%[\w.]+) = and i1 %[\w.]+, %[\w.]+\n'
                         r'\s*br i1 (?P=mask), label %mesh_write\d+, label %mesh_next\d+', dump), dump
        run('param-full-before-position-skip', param + exec_skip(pos))
        run('separate-identical-count-skips', exec_skip(pos) + exec_skip(param))
        gt_v6 = 0x7da80106  # v_cmpx_gt_u32 v6, v0
        run('separate-identical-vgpr-count-skips', exec_skip(pos, gt_v6) + exec_skip(param, gt_v6))
        run('separate-identical-saveexec-skips', saveexec_skip(pos) + saveexec_skip(param))
        # v_cmpx_lt_u32 v0, v6 uses the same count as v_cmpx_gt_u32 s20, v0.
        less_v6 = 0x7da20d00
        run('equivalent-lt-and-gt-skips', exec_skip(pos) + exec_skip(param, less_v6))
        # The inner compare is an extra predicate beneath the outer count mask.
        inner = [0xbe98047e, *exec_skip(pos, 0x7da40080, saved=24)]  # v_cmpx_eq_u32 0, v0
        run('position-under-nested-skip', exec_skip(param + inner))

        clip = [0xf80000df, pos[1]]
        clip_reflection = ([(b'SV_ClipDistance', 2, 3, 1, 15)], (7, 1, 0, 0, 0, 0), 0x40000f)
        run('clip-before-position', exec_skip(clip + pos), stores=8, semantic='SV_ClipDistance',
            reflection=clip_reflection)
        packed = [0xf800020f, pos[1]]
        packed_reflection = ([(b'TEXCOORD', 0, 6, 1, 7), (b'COLOR', 0, 6, 2, 15)], (6, 1, 0, 1, 0, 3))
        run('packed-before-position', packed + exec_skip(pos), stores=11, semantic='COLOR',
            reflection=packed_reflection)

        run('narrower-param', pos + exec_skip(param), refusal=mask_error)
        run('different-counts', exec_skip(pos, 0x7da80015) + exec_skip(param), refusal=mask_error)
        run('redefined-count', exec_skip(pos) + [0xbe940383] + exec_skip(param), refusal=mask_error)
        # Both children share the same outer count bound, but no lane can take both.
        other = exec_skip(param, 0x7da40081, saved=24)  # v_cmpx_eq_u32 1, v0
        run('disjoint-nested-masks', exec_skip(inner + other), refusal=mask_error)
        run('narrower-clip', pos + exec_skip(clip), reflection=clip_reflection, refusal=mask_error)
        run('narrower-packed-param', pos + exec_skip(packed), reflection=packed_reflection, refusal=mask_error)
        run('missing-position', exec_skip(param), refusal='mesh ended without complete position and triangle exports')
        run('duplicate-param', exec_skip(param + pos) + param, refusal='unmapped mesh export target 32')


if __name__ == '__main__':
    main()
