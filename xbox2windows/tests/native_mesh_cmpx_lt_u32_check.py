"""Source-built VOPC and VOP3 unsigned CMPX cases for mesh EXEC."""
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from native_direct_mesh_check import (
    _sop1, _sop2, _v_mov_b32, _vopc, assert_cmpx_ne, triangle, v_cmpx_words,
)
from native_mesh_small_alu_pack_check import vop3


def execz(words):
    return 0xBF880000 | len(words)


def nested_cmpx(compare, *, restore=28):
    # The outer skip and SAVEEXEC select the parent lanes. The child's EXEC
    # copy and restore delimit the scope of its less-than compare.
    writes = [_v_mov_b32(1, 133)]
    child = [_v_mov_b32(1, 130), _sop1(4, 28, 126), *compare,
             execz(writes), *writes, _sop1(4, 126, restore)]
    arms = [_vopc(0x84, 21, 0), _sop2(0x0F, 24, 106, 126),
            _sop1(0x24, 22, 24), execz(child), *child,
            _sop2(0x15, 126, 22, 126), _v_mov_b32(1, 131)]
    program = triangle()
    return (program[:7] + [_vopc(0xD2, 129, 0), execz(arms), *arms, _sop1(4, 126, 193)]
            + program[7:])


def check_nested(ir, rhs):
    # The inner write uses parent EXEC & unsigned LT. Its join preserves the
    # incoming value where LT is false before the enclosing arm joins.
    value = r'%[\w.]+'
    pattern = (
        rf'(?P<old>{value}) = select i1 (?P<parent>{value}), i32 2, i32 {value}\n.*?'
        rf'(?P<lt>{value}) = icmp ult i32 {value}, {rhs}\n\s*'
        rf'(?P<mask>{value}) = and i1 (?P=parent), (?P=lt)\n\s*'
        rf'br i1 (?P=lt), label %mesh_then(?P<id>\d+), label %mesh_else(?P=id)\n.*?'
        rf'(?P<new>{value}) = select i1 (?P=mask), i32 5, i32 (?P=old)\n.*?'
        rf'(?P<join>{value}) = phi i32 \[ (?P=new), %mesh_then_end(?P=id) \], '
        rf'\[ (?P=old), %mesh_else_end(?P=id) \]\n.*?'
        rf'= phi i32 \[ (?P=join), %mesh_then_end\d+ \], \[ {value}, %mesh_else_end\d+ \]'
    )
    assert re.search(pattern, ir, re.S), ir


def main():
    compiler, sdk = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = root / 'fixture.m57'
        raw.with_suffix('.mslayout').write_text('mesh1 128 3 1 2 128 64\nconstants 21 0 1', encoding='ascii')

        rs = root / 'root.hlsl'
        rs.write_text('#define RS "RootConstants(num32BitConstants=1,b0)"\n', encoding='ascii')
        subprocess.run([sdk / 'dxc.exe', '-T', 'rootsig_1_1', '-E', 'RS', '-Fo',
                        raw.with_suffix('.root'), rs], check=True)

        def run(name, words, refusal=None):
            raw.write_bytes(struct.pack(f'<{len(words)}I', *words))
            out = root / f'{name}.dxil'
            result = subprocess.run([compiler, sdk, root / 'cache', 'gfx1013-raw-ms', raw, out],
                                    capture_output=True, text=True)
            if refusal:
                assert result.returncode and refusal in result.stderr and not out.exists(), (name, result.stderr)
                return ''
            assert result.returncode == 0, (name, result.stderr)
            return subprocess.check_output([sdk / 'dxc.exe', '-dumpbin', out], text=True)

        # e32 must use a VGPR in src1. e64 can use the inline UINT_MAX directly.
        e32 = [_vopc(0xD1, 256, 2)]
        e64 = vop3(0xD1, 0x7E, 256, 193)
        prepare = [_v_mov_b32(2, 193)]
        for name, compare, setup in [('vopc', e32, prepare), ('vop3', e64, [])]:
            ir = run(name, v_cmpx_words(triangle(), compare, setup))
            assert_cmpx_ne(ir, r'icmp ult i32 %[\w.]+, (?:4294967295|-1)')

        e32_child = [_vopc(0xD1, 256, 0)]
        check_nested(run('nested-vopc', nested_cmpx(e32_child)), r'%[\w.]+')
        check_nested(run('nested-vop3', nested_cmpx(e64)), r'(?:4294967295|-1)')
        check_nested(run('nested-vop3-sgpr', nested_cmpx(vop3(0xD1, 0x7E, 256, 21))), r'%[\w.]+')

        for name, modifiers in [('abs', {'absm': 1}), ('neg', {'neg': 2}), ('clamp', {'clamp': 1}),
                                ('omod', {'omod': 1}), ('op-sel', {'opsel': 1}), ('src2', {'s2': 128})]:
            run(name, nested_cmpx(vop3(0xD1, 0x7E, 256, 193, **modifiers)),
                'unsupported mesh CMPX in a SAVEEXEC then arm')
        run('different-restore', nested_cmpx(e64, restore=30), 'mesh SAVEEXEC then arm depends on EXEC')
        run('signed-vop3', nested_cmpx(vop3(0x91, 0x7E, 256, 193)),
            'unsupported mesh CMPX in a SAVEEXEC then arm')
    print('Mesh unsigned CMPX validated DXIL for 5 cases and 8 refusal controls')


if __name__ == '__main__':
    main()
