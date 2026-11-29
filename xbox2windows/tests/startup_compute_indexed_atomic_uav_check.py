"""Publish a synthetic indexed-atomic slot 67 program and check its token-bound output.

usage: startup_compute_indexed_atomic_uav_check.py <compile_dxil> <startup_stream_consumer>
       <offscreen_check> <dxc directory> <warp|hardware>
       startup_compute_indexed_atomic_uav_check.py compile <compile_dxil> <dxc directory>
       startup_compute_indexed_atomic_uav_check.py
           (no arguments: pure-Python controls for the program encoding and expectations)

The program loads the input descriptor from table byte 0 and the output descriptor from table byte 32
(the 32-byte record layout the direct compiler reads), then every lane adds 1 to the indexed atomic
counter at byte index 4 * lane. Dispatch(3, 2, 2) runs 12 groups of 32 lanes, so each addressed dword
gains 12. The output is a slot-19 token UAV, bound through the published manifest line
`uav 0 atomic table 1 32`; the dispatch binds the view's {stride, count} as root constants at b1.
Three token shapes are checked, each with its own addressed dwords:

- raw (stride 1, byte indices): dwords 0-31;
- structured stride 8 (element indices): dwords 0, 8, ..., 248;
- typed R32_UINT (stride 4, element indices): dwords 0, 4, ..., 124.

Negative controls keep the same published manifest and refuse, each with its own reason and an
untouched output: structured strides 6 and 4096, a typed R16_UINT view, and a view whose first
element is not 16-byte aligned, plus the same output bound from a hardware descriptor instead of
a token. Every negative view is creatable in D3D12 on its buffer (the 1280-byte output buffer, or
the 16 MiB + 64 KiB committed buffer for the 4096-stride view, which needs more than 1280 bytes):
a view D3D12 itself rejects at creation removes the device in slot 19 before the dispatch can
refuse it, so a RAW-flagged view with a non-R32_TYPELESS format and a view past the end of its
buffer are not exercised here. A final native run translates the same program in-process (no
published manifest) and checks the same readback. The check probes
`--shader-wave32` first and exits 77 on adapters without 32-lane waves:
the published DXIL declares WaveSize(32), so pipeline creation fails
there, and the native translator needs them too. Exit 77 also if the
initial probe cannot use the adapter or required heaps.
"""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from native_gather_lod_check import render
from native_scalar_lds_check import sop1
from startup_compute_buffer_atomics_check import mubuf, v_mov_imm, vop2
from startup_compute_dispatch_check import dispatch, lines, prepare_case
from startup_compute_translate_check import state_a, write_request
from startup_gfx2hlsl_compute_check import MASK, SENTINEL, TGID_X, TGID_Y, TGID_Z, USER7, WORDS, root_blob
from startup_stream_check import gfx2hlsl as G

STATE = state_a((32, 1, 1), USER7 | TGID_X | TGID_Y | TGID_Z)
GROUPS = 12  # Dispatch(3, 2, 2)
MANIFEST_LINE = 'uav 0 atomic table 1 32'
NATIVE_LINE = 'translated natively: 2 entry values, 0 inputs, 1 outputs'
NO_WAVES = 'not translated natively: the adapter has no 32-lane waves'
ATOMIC_REASON = 'an indexed atomic output view has an unsupported stride or range'
HARDWARE_REASON = 'an indexed atomic output needs a slot-19 token view'

RAW, R16_UINT, R32_UINT = 39, 57, 42  # DXGI_FORMAT values
STRIDES = {'raw': 1, 'structured': 8, 'typed': 4}


def program():
    code = struct.pack('<2I', sop1(3, 10, 6), sop1(3, 11, 128))
    code += bytes.fromhex('050308f4 000000fa 050408f4 200000fa')  # s_load_dwordx4 s[12:15], s[16:19]
    code += struct.pack('<I', 0xbf8cc07f)                       # s_waitcnt lgkmcnt(0)
    code += vop2(0x1a, 1, 0x82, 0)                              # v_lshlrev_b32 v1, 2, v0
    code += v_mov_imm(2, 1)                                     # v_mov_b32 v2, 1
    code += mubuf(0x32, 2, 1, 16, 0x80, offen=False, idxen=True, glc=True)
    code += bytes.fromhex('000081bf')                           # s_endpgm
    return code


def view(first, elements, fmt, stride=0, flags=0):
    """D3D12_UNORDERED_ACCESS_VIEW_DESC of a buffer: format, dimension, first, count, stride, counter, flags."""
    return struct.pack('<IIQIIQI4x', fmt, 1, first, elements, stride, 0, flags)


VIEWS = {
    'raw': view(0, WORDS, RAW, 0, 1),
    'structured': view(0, WORDS * 4 // 8, 0, 8, 0),
    'typed': view(0, WORDS, R32_UINT, 0, 0),
}

LARGE_BYTES = (16 << 20) + (64 << 10)  # dispatch-uav-token-large committed buffer

# (consumer mode, view, expected refusal). Every view must be creatable in D3D12 on its buffer:
# a view D3D12 rejects at creation removes the device in slot 19 before the dispatch can refuse it.
NEGATIVES = (
    ('dispatch-uav-token-raw', view(0, WORDS * 4 // 8, 0, 6, 0), ATOMIC_REASON),
    ('dispatch-uav-token-large', view(0, WORDS * 4 // 8, 0, 4096, 0), ATOMIC_REASON),
    ('dispatch-uav-token-raw', view(0, WORDS * 2, R16_UINT, 0, 0), ATOMIC_REASON),
    ('dispatch-uav-token-raw', view(1, WORDS - 1, R32_UINT, 0, 0),
     'an output UAV interval is not 16-byte aligned in its buffer'),
)


def check_view_fits(desc, capacity, label):
    """A negative-control view must be creatable in D3D12 on its buffer (offset + bytes <= size)."""
    fmt, _, first, elements, stride, _, flags = struct.unpack('<IIQIIQI4x', desc)
    if flags & 1:
        assert fmt == RAW, (label, 'a raw view needs R32_TYPELESS')
        element = 4
    elif fmt == 0:
        assert stride, (label, 'a structured view needs a stride')
        element = stride
    elif fmt == R16_UINT:
        element = 2
    else:
        element = 4
    assert (first + elements) * element <= capacity, (label, desc, capacity)


def expected(shape):
    out = [SENTINEL] * WORDS
    stride = STRIDES[shape]
    for lane in range(32):
        dword = 4 * lane * stride // 4
        out[dword] = (out[dword] + GROUPS) & MASK
    return out


def check_words(got, want, label):
    first = next(((i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
    if first is not None:
        word, actual, expected_word = first
        raise AssertionError(f'{label}: word {word} expected {expected_word:08x}, read {actual:08x}')


def controls():
    code = program()
    words = struct.unpack(f'<{len(code) // 4}I', code)
    assert words[9] == 0xe0c86000 and words[10] == 0x80040201, [f'{w:08x}' for w in words]
    decoded = [(name, text) for _, _, name, text in G.decode(code)]
    assert [name for name, _ in decoded] == [
        's_mov_b32', 's_mov_b32', 's_load_dwordx4', 's_load_dwordx4', 's_waitcnt',
        'v_lshlrev_b32_e32', 'v_mov_b32_e32', 'buffer_atomic_add', 's_endpgm'], decoded
    assert decoded[2][1] == 's_load_dwordx4 s[12:15], s[10:11], 0x0'
    assert decoded[3][1] == 's_load_dwordx4 s[16:19], s[10:11], 0x20'
    assert decoded[7][1] == 'buffer_atomic_add v2, v1, s[16:19], 0 idxen glc'
    for shape, dwords in (('raw', list(range(32))), ('structured', list(range(0, 256, 8))),
                          ('typed', list(range(0, 128, 4)))):
        want = expected(shape)
        assert [i for i, word in enumerate(want) if word != SENTINEL] == dwords, shape
        assert all(want[i] == (SENTINEL + GROUPS) & MASK for i in dwords), shape
    for shape, desc in VIEWS.items():
        fmt, dimension, first, elements, stride, _, flags = struct.unpack('<IIQIIQI4x', desc)
        assert (dimension, first) == (1, 0) and elements * (stride or 4) == WORDS * 4, (shape, desc)
        assert (fmt, stride, flags) == ({'raw': (RAW, 0, 1), 'structured': (0, 8, 0),
                                         'typed': (R32_UINT, 0, 0)}[shape]), shape
    for mode_name, desc, _reason in NEGATIVES:
        capacity = LARGE_BYTES if mode_name == 'dispatch-uav-token-large' else WORDS * 4
        check_view_fits(desc, capacity, mode_name)
    # The two shapes the first WIN-VERIFY run tried are not creatable in D3D12 and must stay out:
    for desc in (view(0, WORDS, R32_UINT, 0, 1), view(0, WORDS + 1, R32_UINT, 0, 0)):
        try:
            check_view_fits(desc, WORDS * 4, 'uncreatable')
        except AssertionError:
            pass
        else:
            raise AssertionError(f'uncreatable view passed the fit check: {desc!r}')
    print('indexed atomic UAV controls (program encoding, table loads, idxen atomic, '
          'per-shape expectations, token views, creatable negative views) passed')


def publish(compile_dxil, sdk, cache, key):
    result = subprocess.run([compile_dxil, sdk, cache.parent / 'native', 'gfx1013-direct-cs@0',
                             '--requests', cache, cache], capture_output=True, text=True, timeout=30)
    manifest = cache / f'{key}.txt'
    assert result.returncode == 0 and manifest.is_file(), (result.stdout, result.stderr)
    text = manifest.read_text()
    assert MANIFEST_LINE in text.splitlines(), text
    assert not (cache / f'{key}.cs.hlsl').exists(), 'expected native publication'


def check_compiler(compile_dxil, sdk):
    controls()
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory) / 'cache'
        cache.mkdir()
        key = write_request(cache, program(), STATE, root=root_blob(table_range=True))
        publish(compile_dxil, sdk, cache, f'{key:016x}')
        print(f'indexed atomic UAV published as `{MANIFEST_LINE}`')


def run_case(work, consumer, env, mode, uav=None, *, probe=False):
    if uav is not None:
        (work / 'uav').write_bytes(uav)
        env = dict(env, X2W_TEST_DISPATCH_UAV=str(work / 'uav'))
    return dispatch(work, consumer, env, mode, probe=probe)


def check(compile_dxil, consumer, sdk, work, adapter, shape):
    cache, env = prepare_case(work, adapter)
    env.pop('X2W_NATIVE_SHADERS', None)
    env.pop('X2W_NATIVE_SHADERS_ONLY', None)
    (work / 'program').write_bytes(program())
    (work / 'state').write_bytes(STATE)
    env['X2W_TEST_DISPATCH_UAV'] = str(work / 'uav')
    mode = f'dispatch-uav-token-{shape}'
    untouched = [SENTINEL] * WORDS

    got, result = run_case(work, consumer, env, mode, VIEWS[shape], probe=True)
    check_words(got, untouched, f'{shape} before translation')
    assert lines(result, 'Dispatch(3, 2, 2) refused: no translation'), result.stderr[-3000:]
    [request] = cache.glob('req_*.c67')
    key = request.stem.removeprefix('req_')
    publish(compile_dxil, sdk, cache, key)

    got, result = run_case(work, consumer, env, mode, VIEWS[shape])
    check_words(got, expected(shape), shape)
    assert len(lines(result, 'Dispatch(3, 2, 2) translated')) == 1 and not lines(result, 'refused:'), \
        result.stderr[-3000:]
    assert len(lines(result, 'result=bound')) == 1, result.stderr[-3000:]
    assert not [line for line in lines(result, 'x2w-d3d12-debug ') if ' sev=0 ' in line or ' sev=1 ' in line]
    layers = lines(result, 'x2w-d3d12 debug layer: ')
    layer = 'enabled' if layers and '0x00000000' in layers[0] else 'unavailable'
    print(f'{shape}: {GROUPS} adds per addressed dword match on {adapter} (debug layer {layer})')

    if shape == 'raw':
        for mode_name, desc, reason in NEGATIVES:
            got, result = run_case(work, consumer, env, mode_name, desc)
            check_words(got, untouched, f'{shape} {struct.unpack("<IIQIIQI4x", desc)[:5]}')
            refused = lines(result, 'refused: ')
            assert len(refused) == 1 and refused[0].endswith('refused: ' + reason), (desc, result.stderr[-3000:])
        got, result = dispatch(work, consumer, env, 'dispatch-records32')
        check_words(got, untouched, 'hardware descriptor output')
        refused = lines(result, 'refused: ')
        assert len(refused) == 1 and refused[0].endswith('refused: ' + HARDWARE_REASON), result.stderr[-3000:]
        print('raw: 4 token shapes and a hardware descriptor refused, each with its own reason and '
              'an untouched output')


def native_check(consumer, renderer, sdk, work, adapter):
    # main() already probed --shader-wave32, so this re-probe only guards
    # a direct call; it cannot skip here after main() has run.
    wave = subprocess.run([renderer, adapter, '--shader-wave32'],
                          capture_output=True, text=True, timeout=30)
    if wave.returncode == 77:
        print(f'native: SKIP on {adapter}: the adapter has no 32-lane waves')
        return
    assert wave.returncode == 0, wave.stdout + wave.stderr
    _, env = prepare_case(work, adapter)
    env['X2W_NATIVE_SHADERS'] = sdk
    (work / 'program').write_bytes(program())
    (work / 'state').write_bytes(STATE)
    got, result = run_case(work, consumer, env, 'dispatch-uav-token-raw', VIEWS['raw'])
    if lines(result, NO_WAVES):
        print(f'native: SKIP on {adapter}: the adapter has no 32-lane waves')
        return
    check_words(got, expected('raw'), 'native raw')
    assert len(lines(result, NATIVE_LINE)) == 1, result.stderr[-3000:]
    assert len(lines(result, 'Dispatch(3, 2, 2) translated')) == 1 and not lines(result, 'refused:'), \
        result.stderr[-3000:]
    print('native: the same program translated in-process and matched on ' + adapter)


def main(compile_dxil, consumer, renderer, sdk, adapter):
    wave = render(renderer, adapter, '--shader-wave32')
    assert wave.returncode == 0, wave.stdout + wave.stderr
    with tempfile.TemporaryDirectory() as directory:
        for shape in ('raw', 'structured', 'typed'):
            check(compile_dxil, consumer, sdk, Path(directory) / shape, adapter, shape)
        native_check(consumer, renderer, sdk, Path(directory) / 'native', adapter)
    print(f'startup_compute_indexed_atomic_uav: PASS on {adapter}')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        controls()
    elif sys.argv[1] == 'compile':
        check_compiler(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
