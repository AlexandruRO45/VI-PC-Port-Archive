"""Source-built MUBUF typed-load fixtures for the native mesh translator."""
from itertools import product
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from native_direct_mesh_check import (
    _sopc, _v_mov_b32, _vop1, assert_export_column, assert_readfirstlane_broadcast, triangle,
)


TABLE_SETUP = [0xbe910380, 0xf4080608, 0xfa000000]  # zero s17; s_load_dwordx4 s[24:27], s[16:17], 0
HEAP_SETUP = [0xbe9e0317, 0xbe9f0380,              # copy heap base s23, zero the high half
              0x8715ff15, 31, 0x8f158515,          # s21 = (root constant & 31) * 32
              0xf408080f, 0x2a000000]             # s_load_dwordx4 s[32:35], s[30:31], s21
VALUE = r'%[\w.]+'


def formatted_load(width, *, flags=0x2000, index=6, dst=10, resource=24, modifiers=0, soffset=128):
    # AMD RDNA 2 ISA, MUBUF instructions and microcode fields. VADDR is unused when IDXEN is clear.
    return [0xe0000000 | ((width - 1) << 18) | flags,
            (soffset << 24) | modifiers | ((resource // 4) << 16) | (dst << 8) | index]


def lane_skip(body):
    return [0x7da40081, 0xbf880000 | len(body), *body, 0xbefe04c1]  # CMPX, EXECZ, restore EXEC


def with_exports(body, sources, setup=TABLE_SETUP, *, before_alloc=False):
    program = triangle()
    # Replace the designated position components with uint-to-float converts.
    for column, source in enumerate(sources):
        program[7 + column] = _vop1(6, 1 + column, source)
    if before_alloc:
        return [*setup, *program[3:5], *body, *program]
    return [*setup, *program[:7], *body, *program[7:]]


def loaded_components(text, width, index):
    call, = re.findall(rf'({VALUE}) = call %dx\.types\.ResRet\.i32 @dx\.op\.bufferLoad\.i32'
                       rf'\(i32 68, %dx\.types\.Handle {VALUE}, i32 {index}, i32 undef\)', text)
    result = re.findall(rf'({VALUE}) = extractvalue %dx\.types\.ResRet\.i32 {re.escape(call)}, (\d+)', text)
    assert [int(component) for _, component in result] == list(range(width)), text
    return [value for value, _ in result]


def check(compiler, sdk, work):
    counts = {'validated': 0, 'refused': 0}
    root_source = work / 'root.hlsl'
    root_source.write_text('#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED),'
                           'RootConstants(num32BitConstants=1,b0),DescriptorTable(SRV(t0))"\n', encoding='ascii')
    root_signature = work / 'fixture.root'
    subprocess.run([sdk / 'dxc.exe', '-T', 'rootsig_1_1', '-E', 'RS', '-Fo', root_signature, root_source],
                   check=True, timeout=30)
    root = root_signature.read_bytes()

    def run(name, words, *, wave=64, heap=False, error=None):
        raw = work / f'{name}.m57'
        raw.write_bytes(struct.pack(f'<{len(words)}I', *words))
        raw.with_suffix('.root').write_bytes(root)
        layout = ('constants 21 0 1\nresource_heap 23\nvalidate_uint_heap_reads' if heap
                  else 'constants 21 0 1\ntable 16 1')
        raw.with_suffix('.mslayout').write_text(f'mesh1 128 3 1 2 128 {wave}\n{layout}\n', encoding='ascii')
        dxil = raw.with_suffix('.dxil')
        result = subprocess.run([compiler, sdk, work / 'cache', '--dump-ir', 'gfx1013-raw-ms', raw, dxil],
                                capture_output=True, text=True, timeout=30)
        ir_path = dxil.with_suffix('.dxil.ir')
        if error is not None:
            assert result.returncode and error in result.stderr and not dxil.exists() and not ir_path.exists(), (
                name, error, result.stdout, result.stderr)
            counts['refused'] += 1
            return
        assert result.returncode == 0, (name, result.stdout, result.stderr)
        ir = ir_path.read_text(encoding='ascii')
        dump = subprocess.check_output([sdk / 'dxc.exe', '-dumpbin', dxil], text=True, timeout=30)
        assert 'MeshOutputTopology=triangle' in dump and 'call %dx.types.ResRet.i32 @dx.op.bufferLoad.i32' in dump, name
        assert ('createHandleFromHeap' in ir) == heap, name
        if heap:
            assert 'requires_heap_r32_uint root=0 dword=0 mask=31' in result.stdout, name
            assert 'i32 261' in ir, name  # U32, one component in the DXIL resource properties
        else:
            handle = re.search(rf'({VALUE}) = call %dx\.types\.Handle @dx\.op\.createHandleFromBinding\(i32 217, '
                               r'%dx\.types\.ResBind \{ i32 0, i32 0, i32 0, i8 0 \}, i32 0, i1 false\)', ir)
            assert handle, ir
            typed = re.search(rf'({VALUE}) = call %dx\.types\.Handle @dx\.op\.annotateHandle\(i32 216, '
                              rf'%dx\.types\.Handle {re.escape(handle[1])}, '
                              r'%dx\.types\.ResourceProperties \{ i32 10, i32 1029 \}\)', ir)
            assert typed and f'@dx.op.bufferLoad.i32(i32 68, %dx.types.Handle {typed[1]},' in ir, ir
        counts['validated'] += 1
        return ir

    for wave, width, idxen, masked in product((32, 64), range(1, 5), (False, True), (False, True)):
        name = f'w{wave}-n{width}-idx{int(idxen)}-skip{int(masked)}'
        # v6 is undefined in the unindexed program. Each old destination has its own sentinel.
        load = formatted_load(width, flags=0x2000 if idxen else 0)
        index = [_v_mov_b32(6, 131)] if idxen else []
        seed = [_v_mov_b32(10 + j, 135 + j) for j in range(width)] if masked else []
        body = [*index, *seed, *(lane_skip(load) if masked else load)]
        text = run(name, with_exports(body, range(266, 266 + width)), wave=wave)
        for column, value in enumerate(loaded_components(text, width, '3' if idxen else '0')):
            if masked:
                old = 7 + column
                select = re.search(rf'({VALUE}) = select i1 {VALUE}, i32 {re.escape(value)}, i32 {old}\b', text)
                assert select, (name, column, text)
                phi = re.search(rf'({VALUE}) = phi i32 \[ {old}, %mesh_empty\d+ \], '
                                rf'\[ {re.escape(select[1])}, %mesh_done\d+ \]', text)
                assert phi, (name, column, text)
                value = phi[1]
            assert_export_column(text, value, column)

    for wave, width in product((32, 64), range(1, 5)):
        # Each loaded component is read with readfirstlane. The last component also drives an SCC
        # branch. A later varying read after the join needs a broadcast, which requires group flow.
        # End at v5 to check that the load replaces the special entry group value, even from v2-v4.
        dst = 6 - width
        read_first = [_vop1(2, 18 + j, 256 + dst + j) for j in range(width)]
        branch = [_sopc(6, 17 + width, 128), 0xbf840001, 0xbf800000]  # CMP_EQ_U32, SCC0, NOP
        varying_read = _vop1(2, 29, 256)
        body = [_v_mov_b32(6, 21), *formatted_load(width, dst=dst), *read_first, *branch, varying_read]
        words = with_exports(body, range(18, 18 + width), before_alloc=True)
        text = run(f'w{wave}-uniform-n{width}', words, wave=wave)
        (varying_source, _), = assert_readfirstlane_broadcast(text, wave)
        fields = loaded_components(text, width, VALUE)
        assert varying_source not in fields, text
        assert re.search(rf'icmp eq i32 {re.escape(fields[-1])}, 0\b', text), text
        for column, value in enumerate(fields):
            assert_export_column(text, value, column)

    # The fourth component of a varying load must use a per-guest-wave broadcast. A narrower
    # uniform load must leave the next register's varying value and broadcast requirement intact.
    for name, width, index, read in [('varying-index', 4, 0, 13), ('untouched-tail', 3, 6, 13)]:
        body = [_v_mov_b32(13, 256), _v_mov_b32(6, 131), *formatted_load(width, index=index), _vop1(2, 18, 256+read)]
        text = run(name, with_exports(body, [18]))
        (source, result), = assert_readfirstlane_broadcast(text, 64)
        if index == 0:
            assert source == loaded_components(text, width, VALUE)[-1], text
        else:
            assert source not in loaded_components(text, width, '3'), text
        assert_export_column(text, result, 0)

    # This SAVEEXEC diamond writes four VGPRs on both arms inside the outer lane skip.
    saveexec = [0x7d080015, 0x879c7e6a, 0xbe96241c, 0xbf880002, *formatted_load(4, flags=0), 0x8afe7e16]
    seed = [_v_mov_b32(10 + j, 135 + j) for j in range(4)]
    other = [_v_mov_b32(10 + j, 139 + j) for j in range(4)]
    text = run('saveexec-xyzw', with_exports([*seed, *lane_skip(saveexec + other)], range(266, 270)))
    for column, value in enumerate(loaded_components(text, 4, '0')):
        then = re.search(rf'({VALUE}) = select i1 {VALUE}, i32 {re.escape(value)}, i32 {7 + column}\b', text)
        other_value = re.search(rf'({VALUE}) = select i1 {VALUE}, i32 {11 + column}, i32 {7 + column}\b', text)
        assert then and other_value, text
        joined = re.search(rf'({VALUE}) = phi i32 \[ {re.escape(then[1])}, %mesh_then_end\d+ \], '
                           rf'\[ {re.escape(other_value[1])}, %mesh_else_end\d+ \]', text)
        assert joined, text
        resumed = re.search(rf'({VALUE}) = phi i32 \[ {7 + column}, %mesh_empty\d+ \], '
                            rf'\[ {re.escape(joined[1])}, %mesh_done\d+ \]', text)
        assert resumed, text
        assert_export_column(text, resumed[1], column)

    text = run('last-four-vgprs', with_exports(formatted_load(4, dst=252, flags=0), range(508, 512)))
    for column, value in enumerate(loaded_components(text, 4, '0')):
        assert_export_column(text, value, column)

    heap_load = formatted_load(1, flags=0, resource=32)
    for masked in (False, True):
        body = [_v_mov_b32(10, 135), *lane_skip(heap_load)] if masked else heap_load
        text = run(f'heap-x-skip{int(masked)}', with_exports(body, [266], HEAP_SETUP), heap=True)
        value, = loaded_components(text, 1, '0')
        if masked:
            assert re.search(rf'select i1 {VALUE}, i32 {re.escape(value)}, i32 7\b', text), text
        else:
            assert_export_column(text, value, 0)

    addressing = 'formatted load requires zero or a single linear index'
    for name, flags in [('offen', 0x1000), ('offset', 4), ('glc', 0x4000), ('dlc', 0x8000),
                        ('lds', 0x10000), ('reserved-a', 0x20000)]:
        run(name, with_exports(formatted_load(4, flags=0x2000 | flags), []), error=addressing)
    for name, modifiers in [('reserved-b', 1 << 21), ('slc', 1 << 22), ('tfe', 1 << 23)]:
        run(name, with_exports(formatted_load(4, modifiers=modifiers), []), error=addressing)
    for soffset in (21, 125, 129):  # SGPR, NULL encoding, nonzero inline constant
        run(f'soffset-{soffset}', with_exports(formatted_load(4, soffset=soffset), []), error=addressing)
    for width in range(1, 5):
        run(f'd16-n{width}', with_exports(formatted_load(width, flags=1 << 25), []),
            error='unsupported buffer operation')
    run('overflow', with_exports(formatted_load(4, dst=254), []), error='direct buffer data overflow')
    load = formatted_load(4, flags=0)
    run('overwritten-word', with_exports(load, [], TABLE_SETUP + [0xbe9b0380]),
        error='non-contiguous resource descriptor')
    run('unbound', with_exports(formatted_load(4, resource=28), []),
        error='unsupported mesh instruction or EXEC state: buffer_load_format_xyzw')
    run('undefined-after-skip', with_exports(lane_skip(load), [269]),
        error='graphics register undefined on an incoming path: 269')
    for width, suffix in enumerate(('xy', 'xyz', 'xyzw'), start=2):
        for masked in (False, True):
            load = formatted_load(width, flags=0, resource=32)
            run(f'heap-{suffix}-skip{int(masked)}', with_exports(lane_skip(load) if masked else load, [], HEAP_SETUP),
                heap=True, error=f'unsupported mesh instruction or EXEC state: buffer_load_format_{suffix}')
    print(f"Validated {counts['validated']} DXIL modules and observed {counts['refused']} expected refusals.")


if __name__ == '__main__':
    compiler, sdk = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory(prefix='native-mesh-buffer-load-format-', dir=Path.cwd()) as temp:
        check(compiler, sdk, Path(temp))
