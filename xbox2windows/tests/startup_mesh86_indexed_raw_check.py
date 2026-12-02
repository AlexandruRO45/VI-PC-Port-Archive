"""Exercise reflected indexed raw table buffers through native slot 86 on D3D12."""

import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from native_direct_container_check import pack, patched_pixel, signature, words
from startup_stream_draw_check import vop1


def indexed_use(root):
    # Buffer, descriptor table, offset 0, lower bound 0, stride 16, four descriptor dwords.
    return (0x300, 0, 0, 16, 4 | root << 16)


def mesh_stage():
    record = 112
    io = record + 84
    body = bytearray(io + 0x450)
    struct.pack_into('<Q', body, 0, 6)
    for offset in (8, 16, 24, 32, 40, 48, 96):
        struct.pack_into('<Q', body, offset, 0xDEADBEEFDEADBEEF)
    struct.pack_into('<Q', body, 72, record)
    struct.pack_into('<HHH', body, io + 0x448, 64, 3, 1)
    body[io + 0x44f] = 2
    # Mesh user data begins at s8. The table occupies s16 and its high dword is synthesized.
    struct.pack_into('<Q', body, record + 40, len(body))
    struct.pack_into('<I', body, record + 56, 1)
    body.extend(words(3, 0, 1, 0, 8))
    struct.pack_into('<Q', body, record + 48, len(body))
    struct.pack_into('<I', body, record + 60, 1)
    body.extend(words(*indexed_use(0)))
    code = words(
        0xbefc03ff, 0x1003, 0xbf900009,      # GS_ALLOC_REQ for a triangle with three vertices.
        0xd7650000, 0x100c1,                 # v0 = v_mbcnt_lo_u32_b32(-1, 0), the vertex lane.
        0xbe910380, 0xf4080808, 0xfa000000,   # s17 = 0; s_load_dwordx4 s[32:35], s[16:17], 0
        0xbf8c0000, vop1(1, 1, 132),         # Wait for the descriptor; v1 = 4 (byte offset).
        0xe0303000, 0x80080200,               # buffer_load_dword v2, v[0:1], s[32:35], 0 idxen offen
        0xe0303004, 0x80080300,               # buffer_load_dword v3, v[0:1], s[32:35], 0 idxen offen offset:4
        0xbf8c0000, vop1(1, 4, 128), vop1(1, 5, 242),
        0xf80008cf, 0x05040302,               # POS0 = (record.x, record.y, 0, 1)
        vop1(1, 6, 255), 0x200400, 0xf8000941, 0x80808006, 0xbf810000,
    )
    struct.pack_into('<QQ', body, record, len(body), len(code))
    return pack(body + code, ((b'OSG1', signature(b'SV_Position', 1)),), program_version=(13 << 16) | 0x65)


def pixel_stage():
    code = [
        0xbe810380, 0xf4080200, 0xfa000000,  # s1 = 0; s_load_dwordx4 s[8:11], s[0:1], 0
        0xbf8c0000, vop1(1, 0, 129), vop1(1, 1, 140),  # v0 = record 1; v1 = byte offset 12
        0xe0303000, 0x80020200,             # buffer_load_dword v2, v[0:1], s[8:11], 0 idxen offen
        0xbf8c0000, vop1(1, 0, 128), vop1(1, 1, 242),
    ]
    return patched_pixel(len(code), code, root_inputs=[(3, 0, 1, 0, 1 << 8)], uses=[indexed_use(1)],
                         export=(0xf800180f, 0x01000200))


def check(work, consumer, sdk, adapter):
    (work / 'source.ms.dxbc').write_bytes(mesh_stage())
    (work / 'source.ps.dxbc').write_bytes(pixel_stage())
    env = dict(os.environ, X2W_MESH86_FIXTURE_DIR=str(work), X2W_SHADER_CACHE=str(work),
               X2W_NATIVE_SHADERS=sdk, X2W_NATIVE_SHADERS_ONLY='1', X2W_NATIVE_MESH86='1',
               X2W_D3D12_TRACE_DIRECT_MESH='1')
    for case, stage, stride, reason in (
        ('native', None, 16, None),
        ('token', None, 16, None),
        ('mesh-stride', 'mesh', 24, 'indexed raw SRV record stride mismatch'),
        ('pixel-stride', 'pixel', 24, 'indexed raw SRV record stride mismatch'),
        ('raw', 'pixel', 0, 'indexed raw SRV record stride mismatch'),
        ('unbacked', 'pixel', 0, 'an input is in title memory outside any placed buffer'),
    ):
        run = subprocess.run([consumer, adapter, 'mesh86-indexed-raw', case], env=env,
                             capture_output=True, text=True, timeout=30)
        print(run.stdout, end='')
        if run.returncode == 77:
            return 77
        assert run.returncode == 0, run.stderr
        assert 'PSO created, MS SRVs=1 PS SRVs=1' in run.stderr, run.stderr
        forwarded = 'DispatchMesh recorded through ExecuteIndirect' in run.stderr
        if reason:
            assert f'{case}: 0/8 non-clear pixels' in run.stdout, run.stdout
            assert re.search(rf'material refused .*stage={stage} srv=t0 .*needed=16 .*stride={stride} '
                             rf'.*reason={re.escape(reason)}$', run.stderr, re.MULTILINE), run.stderr
            assert not forwarded, run.stderr
            print(f'{case}: {stage} SRV refused: {reason}')
        else:
            assert f'{case}: 8/8 non-clear pixels' in run.stdout, run.stdout
            assert forwarded and 'bound live resources, physical_views=2' in run.stderr, run.stderr
    return 0


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='mesh86-indexed-raw-', dir=Path.cwd()) as temp:
        sys.exit(check(Path(temp), *sys.argv[1:]))
