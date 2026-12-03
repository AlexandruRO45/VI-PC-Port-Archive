"""Validate direct mesh image loads and descriptor refusal controls."""
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from native_direct_mesh_check import TRIANGLE_LAYOUT, _v_mov_b32, triangle
from native_direct_container_check import pack, signature, words
from native_mesh_image_d16_check import result_words


HEAP_LAYOUT = TRIANGLE_LAYOUT + '\nconstants 21 0 1\nresource_heap 23\nvalidate_uint_heap_reads'
TABLE_LAYOUT = TRIANGLE_LAYOUT + '\ntable 16 1'
HEAP = [
    0xbe9e0317, 0xbe9f0380,  # heap base and zero high word
    0x8f148515,              # s20 = root word s21 << 5
    0xf40c080f, 0x28000000,  # s_load_dwordx8 s[32:39], s[30:31], s20
]


def table_descriptor(offset):
    return [0xbe910380, 0xf40c0808, 0xfa000000 | offset]  # s[32:39] from table s16


def image_load(mask=5, *, dim=0, dst=10, addr=20, mip=False, nsa=(), first=0, second=0):
    return [0xf0000000 | (int(mip) << 18) | (mask << 8) | (dim << 3) | (len(nsa) << 1) | first,
            0x00080000 | (dst << 8) | addr | second, *nsa]


def sentinel(index):
    return 0x41000000 + (index << 20)  # float bits for 8, 9, ...


def program(descriptor, load, *, narrowed=False, dst=10, addr=20, reflected=False):
    words = triangle()
    pos = words.index(0xf80008cf)
    registers = range(dst - 1, min(dst + 5, 256))
    before = [word for index, reg in enumerate(registers)
              for word in (_v_mov_b32(reg, 255), sentinel(index))]
    addresses = [_v_mov_b32(reg, 128 + value) for reg, value in
                 ((addr, 2), (min(addr + 1, 255), 3), (min(addr + 2, 255), 4), (23, 5), (27, 6))]
    body = load
    if narrowed:
        body = [
            0xbe96047e,                 # save EXEC in s[22:23]
            0x7da40080,                 # v_cmpx_eq_u32 0, v0
            0xbf880000 | len(load),     # s_cbranch_execz to restore
            *load,
            0xbefe0416,                 # restore EXEC
        ]
    position = [min(dst + col, 255) for col in range(4)]
    guards = [dst - 1, min(dst + 4, 255)]
    def pack(regs):
        return sum(reg << (8 * column) for column, reg in enumerate(regs))

    guard_export = [] if reflected else [0xf8000203, pack(guards)]
    return (descriptor + words[:pos] + before + addresses + body +
            [words[pos], pack(position)] + guard_export + words[pos + 2:])


def mesh_container(code, uses):
    record = 112
    io = record + 84
    body = bytearray(io + 0x450)
    struct.pack_into('<Q', body, 0, 6)
    for offset in (8, 16, 24, 32, 40, 48, 96):
        struct.pack_into('<Q', body, offset, 0xDEADBEEFDEADBEEF)
    struct.pack_into('<Q', body, 72, record)
    struct.pack_into('<HHH', body, io + 0x448, 64, 3, 1)
    body[io + 0x44f] = 2
    struct.pack_into('<Q', body, record + 40, len(body))
    struct.pack_into('<I', body, record + 56, 1)
    body.extend(words(3, 0, 1, 0, (1 << 8) | 8))  # root 1 in mesh user SGPR s16
    struct.pack_into('<Q', body, record + 48, len(body))
    struct.pack_into('<I', body, record + 60, len(uses))
    for use in uses:
        body.extend(words(*use))
    struct.pack_into('<QQ', body, record, len(body), len(code))
    return pack(body + code, ((b'OSG1', signature(b'SV_Position', 1)),),
                program_version=(13 << 16) | 0x65)


def assert_load(text, mask, arguments, kind, *, heap=False, narrowed=False, at_end=False, reflected=False, d16=False):
    values = {reg: expr.split(';', 1)[0].rstrip()
              for reg, expr in re.findall(r'^\s*(%[\w.]+) = (.*)$', text, re.M)}
    loads = [(name, expr) for name, expr in values.items() if 'call %dx.types.ResRet.f32 @dx.op.textureLoad.f32' in expr]
    assert len(loads) == 1, text
    name, expr = loads[0]
    args = ', '.join(f'i32 {value}' for value in (*arguments, 'undef', 'undef', 'undef'))
    assert expr.endswith(f', {args})'), expr
    if heap:
        assert 'createHandleFromHeap(i32 218' in text and '{ i32 1, i32 1033 }' in text, text
        assert re.search(r'\bt0,space1\s+1\b', text), text
    else:
        assert re.search(rf'\btexture\s+f32\s+{kind}\s+T0\s+t0\s+1\b', text), text
        assert 'createHandleFromHeap(i32 218' not in text, text
    extracted = {int(expr.rsplit(', ', 1)[1]): reg for reg, expr in values.items()
                 if expr.startswith(f'extractvalue %dx.types.ResRet.f32 {name}, ')}
    channels = [ch for ch in range(4) if mask & (1 << ch)]
    assert sorted(extracted) == channels, text
    results = result_words(text, mask)[1] if d16 else [extracted[ch] for ch in channels]

    def origin(value):
        expr = values.get(value, '')
        cast = re.fullmatch(r'bitcast (?:i32|float) (\S+) to (?:i32|float)', expr)
        return origin(cast[1]) if cast else value

    exports = re.findall(r'call void @dx\.op\.storeVertexOutput\.f32\(i32 171, i32 (\d+), i32 0, '
                         r'i8 (\d+), float (\S+),', text)
    assert len(exports) == (4 if reflected else 6), text
    pos = [origin(value) for _, _, value in exports[:4]]
    for col, result in enumerate(results):
        value = pos[col]
        if narrowed:
            old = sentinel(col + 1)
            phi = re.fullmatch(rf'phi i32 \[ {old}, %mesh_empty(\d+) \], \[ (%[\w.]+), %mesh_done\1 \]',
                               values[value])
            assert phi, (value, values[value], text)
            select = re.fullmatch(rf'select i1 %[\w.]+, i32 (\S+), i32 {old}', values[phi[2]])
            assert select, text
            value = origin(select[1])
        assert value == result, text
    if at_end:
        assert pos == results * 4, text
        assert origin(exports[4][2]) == str(sentinel(0)), text
        assert origin(exports[5][2]) == results[0], text
    else:
        assert pos[len(results):] == [str(sentinel(j)) for j in range(1 + len(results), 5)], text
        if not reflected:
            assert [origin(value) for _, _, value in exports[4:]] == [str(sentinel(0)), str(sentinel(5))], text


def check(compiler, sdk, work):
    dxc = sdk / 'dxc.exe'
    root = work / 'root.hlsl'
    root.write_text('#define RS "RootConstants(num32BitConstants=1,b0),'
                    'DescriptorTable(SRV(t0), SRV(t1,offset=2), SRV(t2), UAV(u0))"', encoding='ascii')
    signature = work / 'mesh.root'
    subprocess.run([dxc, '-T', 'rootsig_1_1', '-E', 'RS', '-Fo', signature, root], check=True, timeout=30)
    raw = work / 'mesh.bin'
    remapped = HEAP_LAYOUT + '\ntexture_heap_slot_map'

    def run(name, descriptor, load, *, layout=remapped, expected=None, uses=None, **kwargs):
        code = words(*program(descriptor, load, reflected=uses is not None, **kwargs))
        profile = 'gfx1013-raw-ms'
        if uses is None:
            raw.with_suffix('.mslayout').write_text(layout, encoding='ascii')
        else:
            code = mesh_container(code, uses)
            profile = 'gfx1013-container-ms-texture-heap'
        raw.write_bytes(code)
        output = work / f'{name}.dxil'
        result = subprocess.run([compiler, sdk, work / 'cache', profile, raw, output],
                                capture_output=True, text=True, timeout=30)
        if expected is not None:
            assert result.returncode and expected in result.stderr and not output.exists(), (name, result.stderr)
            return ''
        assert result.returncode == 0, (name, result.stdout, result.stderr)
        if uses is not None:
            assert re.search(r'requires_srv t0 root=1 offset=96 size=0 kind=\d+ dim=1\b', result.stdout), result.stdout
            assert ('d16_float_exact=1' in result.stdout) == bool(load[1] >> 31), result.stdout
        return subprocess.check_output([dxc, '-dumpbin', output], text=True, timeout=30)

    for mask in (1, 3, 5, 7, 15):
        text = run(f'heap-mask-{mask:x}', HEAP, image_load(mask, first=0x1000))
        assert_load(text, mask, (0, 2, 'undef', 'undef'), '1d', heap=True)

    # UNORM is clear here. Read-only GLC, DLC and SLC do not change texel addressing.
    glc_dlc, slc = 0x2080, 1 << 25
    text = run('heap-cache-hints', HEAP, image_load(first=glc_dlc, second=slc))
    assert_load(text, 5, (0, 2, 'undef', 'undef'), '1d', heap=True)
    text = run('heap-mip', HEAP, image_load(mip=True, nsa=(27,), first=glc_dlc, second=slc))
    assert_load(text, 5, (6, 2, 'undef', 'undef'), '1d', heap=True)
    text = run('heap-mip-d16', HEAP, image_load(mip=True, nsa=(27,), second=1 << 31))
    assert_load(text, 5, (6, 2, 'undef', 'undef'), '1d', heap=True, d16=True)
    text = run('heap-last-vgpr', HEAP, image_load(8, dst=255), dst=255)
    assert_load(text, 8, (0, 2, 'undef', 'undef'), '1d', heap=True, at_end=True)

    for name, dim, kind, mip, nsa, args, narrowed in (
        ('table-1d', 0, '1d', False, (), (0, 2, 'undef', 'undef'), False),
        ('table-2d', 1, '2d', False, (), (0, 2, 3, 'undef'), False),
        ('table-2d-mip', 1, '2d', True, (), (4, 2, 3, 'undef'), False),
        ('table-array-mip-nsa', 5, '2darray', True, (0x17151b,), (5, 2, 6, 3), True),
    ):
        text = run(name, table_descriptor(96), image_load(dim=dim, mip=mip, nsa=nsa),
                   layout=TABLE_LAYOUT, narrowed=narrowed)
        assert_load(text, 5, args, kind, narrowed=narrowed)
    text = run('table-array-mip-nsa-d16', table_descriptor(96),
               image_load(7, dim=5, mip=True, nsa=(0x17151b,), second=1 << 31),
               layout=TABLE_LAYOUT, narrowed=True)
    assert_load(text, 7, (5, 2, 6, 3), '2darray', narrowed=True, d16=True)
    text = run('heap-narrowed', HEAP, image_load(), narrowed=True)
    assert_load(text, 5, (0, 2, 'undef', 'undef'), '1d', heap=True, narrowed=True)
    # FSSM UsedResource for an eight-dword texture at byte 96 of root table 1.
    reflected_use = (0x300, 24, 0, 0, 8 | (8 << 8) | (1 << 16))
    text = run('reflected-table-2d', table_descriptor(96), image_load(dim=1), uses=(reflected_use,))
    assert_load(text, 5, (0, 2, 3, 'undef'), '2d', reflected=True)
    text = run('reflected-table-2d-d16', table_descriptor(96), image_load(dim=1, mip=True, second=1 << 31),
               uses=(reflected_use,))
    assert_load(text, 5, (4, 2, 3, 'undef'), '2d', reflected=True, d16=True)

    operands = 'unsupported mesh image load operands'
    heap_contract = 'remapped Texture1D heap contract'
    for name, load, diagnostic in (
        ('no-channels', image_load(0), operands),
        ('destination-overflow', image_load(dst=255), 'mesh image load destination overflow'),
        ('address-overflow', image_load(addr=255, mip=True), 'unsupported mesh image load address list'),
        ('extra-nsa-word', image_load(nsa=(27,)), 'unsupported mesh image load address list'),
        ('too-many-nsa-words', image_load(mip=True, nsa=(27, 23)), 'unsupported mesh image load address list'),
        ('descriptor-overflow', image_load(second=0x00190000), operands),
        ('a16', image_load(second=1 << 30), operands),
        ('lwe', image_load(first=1 << 17), operands),
        ('tfe', image_load(first=1 << 16), operands),
        ('r128', image_load(first=1 << 15), operands),
        ('sampler-field', image_load(second=1 << 23), operands),
        ('heap-2d', image_load(dim=1), heap_contract),
        ('heap-array', image_load(dim=5), heap_contract),
    ):
        run(name, HEAP, load, expected=diagnostic)
    for dim in (2, 3, 4, 6, 7):
        run(f'table-dim-{dim}', table_descriptor(0), image_load(dim=dim), layout=TABLE_LAYOUT,
            expected='unsupported bound mesh image load dimension')
    for name, offset in (('gap', 32), ('uav', 128), ('past-end', 160)):
        run(f'table-{name}', table_descriptor(offset), image_load(), layout=TABLE_LAYOUT,
            expected='mesh image load descriptor is outside its SRV table range')
    run('table-unaligned', table_descriptor(4), image_load(), layout=TABLE_LAYOUT,
        expected='unaligned descriptor table entry')
    run('table-overwritten', table_descriptor(0) + [0xbea70380], image_load(), layout=TABLE_LAYOUT,
        expected='non-contiguous resource descriptor')
    run('table-d16-uav', table_descriptor(128), image_load(second=1 << 31), layout=TABLE_LAYOUT,
        expected='mesh image load descriptor is outside its SRV table range')
    run('heap-overwritten', HEAP + [0xbea70380], image_load(), expected='overwritten mesh texture heap descriptor')
    run('heap-no-map', HEAP, image_load(), layout=HEAP_LAYOUT, expected='unsupported mesh image load or descriptor')
    run('descriptor-unproven', [], image_load(), expected=heap_contract)
    run('table-reflection-missing', table_descriptor(96), image_load(dim=1), uses=(),
        expected='mesh image load descriptor lacks a reflected table record')
    run('table-reflection-short', table_descriptor(96), image_load(dim=1),
        uses=((*reflected_use[:-1], reflected_use[-1] - 4),),
        expected='raw load disagrees with reflected table record')
    print('17 mesh image DXIL fixtures and 29 refusal controls passed')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='native-mesh-image-', dir=Path.cwd()) as temp:
        check(*map(Path, sys.argv[1:]), Path(temp))
