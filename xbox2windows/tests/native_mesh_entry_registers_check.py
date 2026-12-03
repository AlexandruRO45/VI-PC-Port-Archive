"""Validate numeric entry reads and fail-closed boundaries of the merged GS mesh ABI."""
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from native_direct_container_check import pack, signature, words
from native_direct_mesh_check import _sop2, _v_mov_b32, assert_export_column, triangle


def mesh_container(code, *, wave=64, inputs=(), rsrc2=0):
    record = 112
    io = record + 84
    body = bytearray(io + 0x450)
    struct.pack_into('<Q', body, 0, 6)
    for offset in (8, 16, 24, 32, 40, 48, 96):
        struct.pack_into('<Q', body, offset, 0xDEADBEEFDEADBEEF)
    struct.pack_into('<Q', body, 72, record)
    struct.pack_into('<I', body, record + 20, 32 if wave == 32 else 0)
    # Even the flags that enable all three TGID axes for CS do not define
    # inputs at the same IO offset for an MS record.
    struct.pack_into('<I', body, io + 36, rsrc2)
    struct.pack_into('<HHH', body, io + 0x448, 128, 3, 1)
    body[io + 0x44f] = 2
    if inputs:
        struct.pack_into('<Q', body, record + 40, len(body))
        struct.pack_into('<I', body, record + 56, len(inputs))
        for kind, logical, count, param in inputs:
            body.extend(words(kind, 0, count, 0, logical | (param << 8)))
    binary = words(*code)
    struct.pack_into('<QQ', body, record, len(body), len(binary))
    body.extend(binary)
    return pack(body, ((b'OSG1', signature(b'SV_Position', system=1)),))


def position_x(prefix, source):
    program = triangle()
    return program[:7] + list(prefix) + [0x7e020c00 | source] + program[8:]


def wave_bits(offset, count):
    return [0x9396ff03, (count << 16) | offset]  # s_bfe_u32 s22, s3, literal


def wave_mask(mask, reverse=False):
    src = (255, 3) if reverse else (3, 255)
    return [_sop2(14, 22, *src), mask]  # s_and_b32 s22, s3, literal


def assigned(text, expression):
    match = re.search(rf'(%[\w.]+) = {expression}(?: +;[^\n]*)?\n', text)
    assert match, text
    return match[1]


def check_wave_info(run):
    for width in (32, 64):
        for name, code, shift, mask in (
            ('field', wave_bits(24, 4), None, None),
            ('subfield', wave_bits(25, 2), 1, 3),
            ('mask', wave_mask(0x0f000000), 24, None),
            ('mask-reverse', wave_mask(0x03000000, reverse=True), 24, 0x03000000),
        ):
            # Wave-local uniformity survives the SGPR -> VGPR -> SGPR round trip.
            use = [_v_mov_b32(6, 22), 0x7e240506]  # v_readfirstlane_b32 s18, v6
            text = run(f'{name}-{width}', position_x(code + use, 18), wave=width)
            thread = assigned(text, r'call i32 @dx\.op\.flattenedThreadIdInGroup\.i32\(i32 96\)')
            value = assigned(text, rf'lshr i32 {thread}, {width.bit_length() - 1}')
            if shift is not None:
                op = 'shl' if shift == 24 else 'lshr'
                value = assigned(text, rf'{op} i32 {value}, {shift}')
            if mask is not None:
                value = assigned(text, rf'and i32 {value}, {mask}')
            assert re.search(rf'icmp ne i32 {value}, 0\b', text), text
            assert_export_column(text, value, 0)
            assert 'meshReadFirstLane' not in text and 'waveReadLaneFirst' not in text, text

    # Overwriting s3 makes the same encoding read the written value.
    text = run('s3-overwritten', position_x([0xbe830381, *wave_mask(0x0f000000)], 22))
    assert_export_column(text, assigned(text, rf'and i32 1, {0x0f000000}'), 0)

    # Unlike a root constant, the wave field cannot prove group-wide control.
    # The arms rejoin under full EXEC, so each wave still reaches the
    # per-wave broadcast (#3894); the read must not become a plain copy.
    branch = [0xbf068016, 0xbf840001, 0xbf800000, 0x7e240500]  # SCC branch, then readfirstlane(v0)
    program = position_x([], 18)
    branched = program[3:5] + branch + program[:3] + program[5:]
    text = run('wave-varying-branch', wave_mask(0x0f000000) + branched)
    assert 'meshReadFirstLane' in text, text
    text = run('root-uniform-branch', branched, inputs=((0, 14, 1, 0),))
    assert 'meshReadFirstLane' in text, text


def check_refusals(run):
    # Both encodings must reject any read of the rest of the merged-wave word.
    for name, prefix in (
        ('below-wave-field', wave_bits(23, 2)),
        ('above-wave-field', wave_bits(27, 2)),
        ('mask-includes-count', wave_mask(0x0f000001)),
        ('dynamic-mask', [_sop2(14, 22, 3, 16)]),
    ):
        run(name, position_x(prefix, 22), error='unproven mesh entry register 3')

    for reg in (*range(8), 11, 39, 40, 105, *range(256, 262), 511):
        # Use v0 before triangle() writes to it. The otherwise unused move
        # still reads its operand, so it must preserve the entry diagnostic.
        run(f'unassigned-{reg}', [_v_mov_b32(9, reg), *triangle()],
            error=f'unbound numeric SGPR s{reg}' if reg<106 else f'unproven mesh entry register {reg}')
    for flags in (0, 0x80, 0x380):
        for reg in (9, 10, 11):
            run(f'no-cs-tail-{flags}-{reg}', position_x([], reg), rsrc2=flags | 2,
                inputs=((0, 0, 1, 0),), error=f'unbound numeric SGPR s{reg}')

    for name, inputs, error in (
        ('empty-constants', ((0, 8, 0, 0),), 'invalid FSSM mesh user-data range or width'),
        ('wide-table', ((3, 8, 2, 0),), 'invalid FSSM mesh user-data range or width'),
        ('short-root-pair', ((1, 8, 1, 0),), 'invalid FSSM mesh user-data range or width'),
        ('wide-heap', ((5, 8, 2, 0),), 'invalid FSSM mesh user-data range or width'),
        ('outside-user-range', ((0, 32, 1, 0),), 'invalid FSSM mesh user-data range or width'),
        ('cross-user-range', ((1, 31, 2, 0),), 'invalid FSSM mesh user-data range or width'),
        ('overlap-root-pair', ((0, 9, 1, 0), (1, 8, 2, 1)), 'invalid mesh root address pair'),
        ('overlap-heap', ((0, 8, 1, 0), (5, 8, 1, 0)), 'invalid mesh resource heap SGPR'),
    ):
        run(name, triangle(), inputs=inputs, error=error)
    for kind in (2, 4, 6):
        run(f'unsupported-root-kind-{kind}', position_x([], 16), inputs=((kind, 8, 2, 0),),
            error='unbound numeric SGPR s16')


def check_group_exchange(run):
    # Lane zero of wave zero publishes v5 >> 7, then both waves rendezvous.
    exchange = [
        0xbefe0481, 0xbe88047e, 0x870aff03, 0x0f000000, 0xbf850007, 0x2c0a0a87,
        0x7e000280, 0xd8340008, 0x500, 0xbfa3ffe3, 0xbf8a0000, 0xbf820004,
        0xbf8a0000, 0x7e000280, 0xd8d80008, 0x05000000, 0xbefe04c1,
    ]
    read_group = 0x7e240505  # v_readfirstlane_b32 s18, v5
    program = position_x([], 18)
    text = run('proven-group-exchange', exchange + [read_group] + program)
    group = assigned(text, r'call i32 @dx\.op\.groupId\.i32\(i32 94, i32 0\)')
    scaled = assigned(text, rf'mul i32 {group}, 128')
    assert_export_column(text, assigned(text, rf'lshr i32 {scaled}, 7'), 0)
    assert 'meshReadFirstLane' not in text, text

    prologue = [
        0xbefe04c1,                      # s_mov_b64 exec, -1
        0xd7650000, 0x100c1,            # v_mbcnt_lo v0, -1, 0
        0x7e000505,                      # v_readfirstlane_b32 s0, v5
        0x9381ff03, 0x40018,             # s_bfe_u32 s1, s3, WaveInSubgroup
    ]
    entry = position_x([], 0)
    entry[8] = 0x7e040c01  # v_cvt_f32_u32 v2, s1
    text = run('v5-before-exchange', prologue + entry)
    group = assigned(text, r'call i32 @dx\.op\.groupId\.i32\(i32 94, i32 0\)')
    thread = assigned(text, r'call i32 @dx\.op\.flattenedThreadIdInGroup\.i32\(i32 96\)')
    assert_export_column(text, assigned(text, rf'mul i32 {re.escape(group)}, 128'), 0)
    assert_export_column(text, assigned(text, rf'lshr i32 {re.escape(thread)}, 6'), 1)
    assert 'meshReadFirstLane' not in text and 'waveReadLaneFirst' not in text, text


def main():
    compiler, sdk = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)

        def run(name, code, *, error=None, raw_layout=None, **metadata):
            raw = work / (name + '.ms')
            out = work / (name + '.cso')
            profile = 'gfx1013-container-ms'
            if raw_layout is not None:
                profile = 'gfx1013-raw-ms'
                raw.write_bytes(words(*code))
                raw.with_suffix('.mslayout').write_text(raw_layout, encoding='ascii')
                raw.with_suffix('.root').write_bytes(root.read_bytes())
            else:
                raw.write_bytes(mesh_container(code, **metadata))
            result = subprocess.run([compiler, sdk, work / 'cache', profile, raw, out],
                                    capture_output=True, text=True)
            if error:
                assert result.returncode and error in result.stderr and not out.exists(), (name, result.stderr)
                return ''
            assert result.returncode == 0, (name, result.stderr)
            return subprocess.check_output([sdk / 'dxc.exe', '-dumpbin', out], text=True)

        check_wave_info(run)
        check_refusals(run)
        check_group_exchange(run)

        # A two-word root constant block can occupy the last two user SGPRs.
        text = run('last-user-words', position_x([], 39), inputs=((0, 30, 2, 0),))
        word = assigned(text, r'extractvalue %dx\.types\.CBufRet\.i32 %[\w.]+, 1')
        assert_export_column(text, word, 0)

        # An explicit layout may supply roots only in user registers and
        # must agree with the serialized signature's parameter kinds.
        source, root = work / 'root.hlsl', work / 'root.bin'
        source.write_text('#define RS "RootConstants(num32BitConstants=1,b0)"', encoding='ascii')
        subprocess.run([sdk / 'dxc.exe', '-T', 'rootsig_1_1', '-E', 'RS', '-Fo', root, source], check=True)
        layout = 'mesh1 128 3 1 2 128 64\n'
        run('v5-without-entry-seed', position_x([0x7e000505], 0),
            raw_layout='mesh1 128 3 1 2 0 64\n', error='unproven mesh entry register 261')
        run('system-overlap', triangle(), raw_layout=layout + 'constants 7 0 1\n',
            error='mesh root input outside user SGPR range')
        run('wrong-root-kind', triangle(), raw_layout=layout + 'root_address 16 0\n',
            error='mesh root parameter kind or size disagrees with entry')

    print('Verified merged mesh wave-info projections, root entry bounds and unknown-register refusals.')


if __name__ == '__main__':
    main()
