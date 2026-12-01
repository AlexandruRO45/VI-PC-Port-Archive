"""Publish a synthetic slot 67 program with buffer_store_format_* and check its typed buffer output (#3224).

Each lane computes n words from its element index and stores them with buffer_store_format_<n> (IDXEN) to the
output at table byte 32. compile_dxil publishes `uav 0 typed table 1 32 bytes 4n`; the stand-in binds a UINT
typed UAV of the title's 32-bit components. The descriptor has fewer records than lanes, so the stores past its
last element must leave the sentinel.

With `native`, X2W_NATIVE_SHADERS and X2W_NATIVE_SHADERS_ONLY=1 make the stand-in translate each request in-process
(translate_compute_natively), as a default run does: nothing is published, and the same cases and refusals apply.

usage:
  startup_compute_typed_buffer_uav_check.py compile <compile_dxil> <sdk>
  startup_compute_typed_buffer_uav_check.py <compile_dxil> <startup_stream_consumer> <offscreen_check> <sdk> <warp|hardware> [native]
"""

from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from native_dpp_mirror_check import vop2
from native_gather_lod_check import render
from native_scalar_lds_check import scalar, sop1
from startup_compute_dispatch_check import dispatch, lines, prepare_case
from startup_compute_dispatch_native_check import CAPABILITY_REFUSALS
from startup_compute_translate_check import state_a, write_request
from startup_gfx2hlsl_compute_check import SENTINEL, TGID_X, TGID_Y, TGID_Z, USER7, WORDS, root_blob

STATE = state_a((32, 1, 1), USER7 | TGID_X | TGID_Y | TGID_Z)
FLOAT_FORMATS = {1: 22, 2: 64, 3: 74, 4: 77}  # gfx10 BUF_FMT_32[_32[_32[_32]]]_FLOAT
INTEGER_FORMATS = {1: (20, 21), 2: (62, 63), 3: (72, 73), 4: (75, 76)}  # the _UINT and _SINT codes of each width
OUTPUT_OFFSET = 8  # bytes: the consumer's dispatch-records32-output-offset base
KEYS = (0x3f800000, 0x5a5a0000, 0x40000000, 0x00c0ffee)
RECORDS = 50
TOKEN_FIRST, TOKEN_ELEMENTS = 4, WORDS - 8  # the consumer's dispatch-uav-token-typed view: R32_UINT
UINT_FORMATS = {1: 42, 2: 17, 4: 3}  # DXGI R32[G32[B32A32]]_UINT; R32G32B32 has no typed UAV
TOKEN_WORD = 4  # the replaced token views start 16 bytes into the output


def uav_view(channels, elements=RECORDS):
    """D3D12_UNORDERED_ACCESS_VIEW_DESC of a typed buffer: format, dimension, first, count, stride, counter, flags."""
    return struct.pack('<IIQIIQI4x', UINT_FORMATS[channels], 1, TOKEN_WORD // channels, elements, 0, 0, 0)


def value(index, component):
    return (index + KEYS[component]) & 0xffffffff if component % 2 == 0 else index ^ KEYS[component]


def program(channels):
    words = [
        sop1(3, 20, 6), sop1(3, 21, 128),
        0xf408080a, 0xfa000020,                 # output descriptor s[32:35], table byte 32
        0xbf8cc07f,                             # s_waitcnt lgkmcnt(0)
        scalar(0x26, 8, 8, 131),                # 3 * group.y
        scalar(0x26, 9, 9, 134),                # 6 * group.z
        scalar(0, 11, 7, 8), scalar(0, 11, 11, 9),
        scalar(0x1e, 11, 11, 133),              # 32 * flat group index
        vop2(0x25, 8, 11, 0),                   # v8 = element index
        vop2(0x25, 1, 255, 8), KEYS[0],         # v1 = v8 + key 0
        vop2(0x1d, 2, 255, 8), KEYS[1],         # v2 = v8 ^ key 1
        vop2(0x25, 3, 255, 8), KEYS[2],         # v3 = v8 + key 2
        vop2(0x1d, 4, 255, 8), KEYS[3],         # v4 = v8 ^ key 3
        0xe0002000 | (3 + channels) << 18, 0x80080108,  # buffer_store_format_<n> v[1:n], v8, s[32:35] idxen
        0xbf810000,
    ]
    return struct.pack('<%dI' % len(words), *words)


def expected(channels, first_word=0):
    out = [SENTINEL] * WORDS
    for index in range(RECORDS):
        for component in range(channels):
            out[first_word + index * channels + component] = value(index, component)
    return out


def expected_token():
    out = [SENTINEL] * WORDS
    for index in range(TOKEN_ELEMENTS):
        out[TOKEN_FIRST + index] = value(index, 0)
    return out


def check_words(got, want, label):
    first = next(((i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
    if first is not None:
        word, actual, expected_word = first
        raise AssertionError(f'{label}: word {word} expected {expected_word:08x}, read {actual:08x}')


def publish(compile_dxil, sdk, cache, key, channels):
    result = subprocess.run([compile_dxil, sdk, cache.parent / 'native', 'gfx1013-direct-cs@0',
                             '--requests', cache, cache], capture_output=True, text=True, timeout=60)
    manifest = cache / f'{key}.txt'
    assert result.returncode == 0 and manifest.is_file(), (result.stdout, result.stderr)
    text = manifest.read_text().splitlines()
    assert f'uav 0 typed table 1 32 bytes {4 * channels}' in text, text


def check_compiler(compile_dxil, sdk):
    with TemporaryDirectory() as directory:
        for channels in FLOAT_FORMATS:
            cache = Path(directory) / str(channels)
            cache.mkdir()
            key = write_request(cache, program(channels), STATE, root=root_blob(table_range=True))
            publish(compile_dxil, sdk, cache, f'{key:016x}', channels)
    print('compile_dxil publishes uav typed lines for 1 to 4 components')


def check(compile_dxil, consumer, sdk, work, adapter, channels, native):
    cache, env = prepare_case(work, adapter)
    env.pop('X2W_NATIVE_SHADERS', None)
    env.pop('X2W_NATIVE_SHADERS_ONLY', None)
    if native:  # the in-process route a default run takes: X2W_NATIVE_SHADERS_ONLY=1 reads no <key>.txt
        env.update(X2W_NATIVE_SHADERS=sdk, X2W_NATIVE_SHADERS_ONLY='1')
    (work / 'program').write_bytes(program(channels))
    (work / 'state').write_bytes(STATE)
    fields = work / 'fields.bin'
    env['X2W_TEST_DISPATCH_FIELDS'] = str(fields)
    word3 = 0x01000fac | FLOAT_FORMATS[channels] << 12
    untouched = [SENTINEL] * WORDS

    def run(stride=4 * channels, records=RECORDS, descriptor_word=word3, mode='dispatch-records32', *, probe=False,
            uav=None):
        fields.write_bytes(struct.pack('<6I', 4, WORDS, 0, stride, records, descriptor_word))
        if uav is None:
            return dispatch(work, consumer, env, mode, probe=probe)
        (work / 'uav').write_bytes(uav)  # the dispatch-uav-token-typed view, replaced
        return dispatch(work, consumer, dict(env, X2W_TEST_DISPATCH_UAV=str(work / 'uav')), mode, probe=probe)

    if native:
        got, result = run()
        if any(lines(result, reason) for reason in CAPABILITY_REFUSALS):
            check_words(got, untouched, 'capability refusal')
            print(f'{channels} channels: native translation refused for an adapter capability on {adapter}')
            raise SystemExit(77)
    else:
        got, result = run(probe=True)
        check_words(got, untouched, 'before translation')
        assert lines(result, 'Dispatch(3, 2, 2) refused: no translation'), result.stderr[-3000:]
        [request] = cache.glob('req_*.c67')
        key = request.stem.removeprefix('req_')
        publish(compile_dxil, sdk, cache, key, channels)

    def translated(label, want, **options):
        got, result = run(**options)
        check_words(got, want, label)
        assert len(lines(result, 'Dispatch(3, 2, 2) translated')) == 1 and not lines(result, 'refused:'), result.stderr[-3000:]
        native_ok = lines(result, 'translated natively') and not lines(result, 'not translated natively')
        assert not native or native_ok, result.stderr[-3000:]
        assert not [line for line in lines(result, 'x2w-d3d12-debug ') if ' sev=0 ' in line or ' sev=1 ' in line]
        return result

    unsupported = 'an output typed buffer format does not support typed UAV stores'
    got, result = run()
    if channels == 3 and lines(result, 'Dispatch(3, 2, 2) refused: ' + unsupported):
        check_words(got, untouched, '3 channels, unsupported')
        print(f'3 channels: the adapter has no typed UAV store for R32G32B32_UINT; refused on {adapter}')
    else:
        result = translated(f'{channels} channels', expected(channels))
        layers = lines(result, 'x2w-d3d12 debug layer: ')
        layer = 'enabled' if layers and '0x00000000' in layers[0] else 'unavailable'
        print(f'{channels} channels: {RECORDS} typed elements stored, the rest untouched, on {adapter} (debug layer {layer})')
        for code in INTEGER_FORMATS[channels]:
            translated(f'{channels} channels, FORMAT {code}', expected(channels), descriptor_word=0x01000fac | code << 12)
        if OUTPUT_OFFSET % (4 * channels) == 0:
            translated(f'{channels} channels, base {OUTPUT_OFFSET} bytes in', expected(channels, OUTPUT_OFFSET // 4),
                       mode='dispatch-records32-output-offset')
        print(f'{channels} channels: the UINT and SINT FORMATs store the same words'
              + (f', and a base {OUTPUT_OFFSET} bytes in shifts them' if OUTPUT_OFFSET % (4 * channels) == 0 else ''))

    other = FLOAT_FORMATS[channels + 1 if channels < 4 else 3]
    other_channels = channels + 1 if channels < 4 else 3
    refusals = [
        ({'descriptor_word': 0x01038fac}, 'a typed output FORMAT is not 32 bits per channel'),  # 8_8_8_8_UNORM
        ({'stride': 4 * channels + 4}, 'a typed output stride is not its element size'),
        ({'descriptor_word': word3 | 3 << 28}, 'a typed output descriptor is swizzled or not bounds-checked by record'),
        ({'descriptor_word': word3 & ~0x01000000}, 'a typed output descriptor is swizzled or not bounds-checked by record'),
        ({'stride': 0x4000 | 4 * channels}, 'a typed output descriptor is swizzled or not bounds-checked by record'),  # word 1 bit 30
        ({'descriptor_word': 0x01000fac | other << 12, 'stride': 4 * other_channels},
         'a typed output FORMAT has another width than the stored components'),
    ]
    if channels > 1:
        refusals.append(({'descriptor_word': word3 & ~0xfff | 0xfa5}, 'a typed output DST_SEL is not the identity'))
    if OUTPUT_OFFSET % (4 * channels):
        refusals.append(({'mode': 'dispatch-records32-output-offset'},
                         'an output typed buffer is not element-aligned in its resource'))
    if channels == 1:
        translated('view token', expected_token(), mode='dispatch-uav-token-typed')
        refusals.append(({'mode': 'dispatch-uav-token-structured'},
                         'a typed output token is not a typed buffer UAV of the stored width'))
        print(f'1 channel: a slot 19 R32_UINT view token stores {TOKEN_ELEMENTS} elements at element {TOKEN_FIRST}')
    if channels in (2, 4):
        translated(f'{channels} channels, view token', expected(channels, TOKEN_WORD), mode='dispatch-uav-token-typed',
                   uav=uav_view(channels))
        refusals.append(({'mode': 'dispatch-uav-token-typed', 'uav': uav_view(1, RECORDS * channels)},
                         'a typed output token is not a typed buffer UAV of the stored width'))
        print(f'{channels} channels: a slot 19 view token of {channels} 32-bit channels stores {RECORDS} elements, '
              'and an R32_UINT token is refused')
    for options, reason in refusals:
        got, result = run(**options)
        label = {k: v for k, v in options.items() if k != 'uav'}
        check_words(got, untouched, label)
        assert len(lines(result, 'Dispatch(3, 2, 2) refused: ' + reason)) == 1, (label, result.stderr[-3000:])
    print(f'{channels} channels: {len(refusals)} invalid outputs refused and the output remained untouched')


def main(compile_dxil, consumer, renderer, sdk, adapter, route='manifest'):
    assert route in ('manifest', 'native'), route
    wave = render(renderer, adapter, '--shader-wave32')
    assert wave.returncode == 0, wave.stdout + wave.stderr
    with TemporaryDirectory() as directory:
        for channels in FLOAT_FORMATS:
            check(compile_dxil, consumer, sdk, Path(directory) / str(channels), adapter, channels, route == 'native')


if __name__ == '__main__':
    if sys.argv[1] == 'compile':
        check_compiler(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
