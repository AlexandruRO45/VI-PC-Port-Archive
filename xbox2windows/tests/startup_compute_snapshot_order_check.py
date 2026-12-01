"""Check deferred raw and typed snapshot bindings and pool use on output refusal.

usage: startup_compute_snapshot_order_check.py <startup_stream_consumer> <dxc> <warp|hardware>
"""

import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import startup_gfx2hlsl_compute_check as C
from startup_compute_dispatch_check import dispatch, lines, prepare_case
from startup_stream_check import gfx2hlsl as G


SNAPSHOT_OFFSET = 1536  # The seed takes three 512-byte blocks for either input width.
TYPED_ELEMENT_BYTES = 12
TYPED_RECORDS = C.WORDS // 3


def check_pool_use(result, expected):
    [(before, after)] = re.findall(r'^snapshot pool used bytes: (\d+) -> (\d+)$', result.stdout, re.MULTILINE)
    assert (int(before), int(after)) == expected, (before, after, expected)


def check_accepted(work, consumer, env, expected, element_bytes):
    got, result = dispatch(work, consumer, env, 'dispatch-input-snapshot-after-seed')
    assert len(lines(result, 'Dispatch(3, 2, 2) translated')) == 2, result.stderr[-3000:]
    assert not lines(result, 'refused: '), result.stderr[-3000:]
    check_pool_use(result, (SNAPSHOT_OFFSET, 2 * SNAPSHOT_OFFSET))
    # The first slice contains zeros. Only the second contains the checked input words.
    first_element = SNAPSHOT_OFFSET // element_bytes
    label = 'raw' if element_bytes == 4 else 'typed'
    for i, (actual, want) in enumerate(zip(got, expected, strict=True)):
        assert actual == want, (f'{label} snapshot at byte {SNAPSHOT_OFFSET} (FirstElement {first_element}), '
                                f'word {i} read {actual:08x}, expected {want:08x}')


def publish_typed(cache, key, dxc):
    # Publish a DXC fixture for the same request to isolate typed binding from the translator.
    source = cache / f'{key}.cs.hlsl'
    source.write_text(f'''\
Buffer<uint4> input_words : register(t0);
RWByteAddressBuffer output_words : register(u0);

[numthreads(2, 3, 4)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{{
    uint record = 24 * (group.x + 3 * group.y + 6 * group.z) + lane;
    if (record < {TYPED_RECORDS})
        output_words.Store3({TYPED_ELEMENT_BYTES} * record, input_words[record].xyz);
}}
''', encoding='ascii')
    subprocess.run([dxc, '-T', 'cs_6_0', '-E', 'main', '-Fo', cache / f'{key}.cs.cso', source], check=True)
    (cache / f'{key}.txt').write_text(
        f'x2w-manifest 2\nstage cs\ngroup 2 3 4\nud 0\nsrv 0 typed table 1 0 bytes {TYPED_ELEMENT_BYTES}\nuav 0 table 1 16\n',
        encoding='ascii')


def main(consumer, dxc, adapter):
    with TemporaryDirectory() as temporary:
        work = Path(temporary)
        cache, env = prepare_case(work, adapter)
        for flag in ('X2W_NATIVE_SHADERS', 'X2W_NATIVE_SHADERS_ONLY', 'X2W_TRANSLATED_TITLE_INPUT_SNAPSHOT',
                     'X2W_TEST_DISPATCH_IN'):
            env.pop(flag, None)
        fields = work / 'fields.bin'
        env['X2W_TEST_DISPATCH_FIELDS'] = str(fields)
        fields.write_bytes(struct.pack('<6I', 4, C.WORDS, 0, 4, C.WORDS, 0))
        untouched = [C.SENTINEL] * C.WORDS
        got, result = dispatch(work, consumer, env, 'dispatch', probe=True)
        assert got == untouched and len(lines(result, 'refused: no translation')) == 1, result.stderr[-3000:]
        [request] = cache.glob('req_*.c67')
        key = request.stem.removeprefix('req_')
        compiled = subprocess.run([sys.executable, '-B', G.__file__, '--pending', cache], check=True,
                                  capture_output=True, text=True, env=dict(os.environ, X2W_DXC=dxc))
        assert f'{key}: ok' in compiled.stdout, compiled.stdout

        snapshot_env = dict(env, X2W_TRANSLATED_TITLE_INPUT_SNAPSHOT='1')
        check_accepted(work, consumer, snapshot_env, C.expected('A'), 4)

        # Same input, with an empty output descriptor. Null inputs also reserve from this pool when recorded.
        fields.write_bytes(struct.pack('<6I', 4, C.WORDS, 0, 4, 0, 0))
        for mode, run_env, reason in (
            ('dispatch-input-snapshot', snapshot_env, 'an output buffer descriptor has zero records'),
            ('dispatch-input-null', snapshot_env, 'an output buffer descriptor has zero records'),
            ('dispatch-input-snapshot', env, 'an input is in a placed buffer that does not alias title memory'),
        ):
            got, result = dispatch(work, consumer, run_env, mode)
            assert got == untouched, (mode, got)
            [refusal] = lines(result, 'Dispatch(3, 2, 2) refused: ')
            assert refusal.endswith('refused: ' + reason), refusal
            check_pool_use(result, (0, 0))

        publish_typed(cache, key, dxc)
        # R32G32B32_UINT, identity selects and record bounds. The 1536-byte offset is FirstElement 128.
        fields.write_bytes(struct.pack('<6I', TYPED_ELEMENT_BYTES, TYPED_RECORDS, 0x01000fac | 72 << 12, 4, C.WORDS, 0))
        input_path = work / 'input.bin'
        # Encode each dword's pool position so the readback checks exactly where the typed view began.
        payload = [SNAPSHOT_OFFSET + 4 * i for i in range(C.WORDS)]
        input_path.write_bytes(struct.pack(f'<{C.WORDS}I', *payload))
        written = TYPED_RECORDS * TYPED_ELEMENT_BYTES // 4
        check_accepted(work, consumer, dict(snapshot_env, X2W_TEST_DISPATCH_IN=str(input_path)),
                       payload[:written] + untouched[written:], TYPED_ELEMENT_BYTES)
        print(f'{adapter}: raw and typed snapshots read byte {SNAPSHOT_OFFSET} and refused dispatches used zero pool bytes')


if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[3] not in ('warp', 'hardware'):
        sys.exit(__doc__)
    main(*sys.argv[1:])
