"""A native compute program that reads the directly indexed sampler heap runs with the title's sampler heap (#3076, stage 2a).

usage: startup_compute_sampler_heap_check.py <startup_stream_consumer> <compile_dxil> <sdk bin dir> <warp|hardware>

The program is SAMPLE of native_sampler_heap_check.py: it loads the sampler at heap byte 0x430 (entry 67) and samples a
4x4 RGBA32F texture at (1.375, -0.375), outside [0, 1]; one thread group of 32 lanes stores one float4 per lane. The
stand-in's consumer (`sampler-heap` in startup_stream_consumer.cpp) creates it as a slot 67 pipeline under the root
RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | SAMPLER_HEAP_DIRECTLY_INDEXED), DescriptorTable(SRV(t0), UAV(u0)), makes a
sampler heap of 128 title entries (the descriptor words the title writes, 16 bytes each, entry 67 a wrap/point sampler,
every other entry a decoy), sets it on the list with the view heap and records Dispatch(1, 1, 1). Steps:

1. before translation: refused with "no translation", every output word keeps its sentinel;
2. `compile_dxil --requests` publishes <key>.cs.cso and a <key>.txt whose last line before `native` is `smpidx 1088`;
3. reader refusals (no GPU needed), each with its text and an untouched output: `smpidx` 0, 20, 32768, -16, twice, and
   `smpidx 1088 x` (a line that is not whole);
4. the dispatch runs: all 32 lanes equal the CPU model of the wrap/point entry;
5. each decoy in slot 67 (clamp, mirror, border, a bilinear white border) gives another result, the CPU model of that
   decoy where it is a point sampler, and never the sentinel: the title's entry 67 is the one that is sampled;
6. controls: the view heap alone is set -> "no sampler heap is set on the list"; a heap of 67 entries -> "the sampler heap is
   smaller than the program reads"; a heap of exactly 68 entries runs; a manifest span of 1104 on 68 entries is refused;
   the manifest without its `smpidx` line -> "pipeline creation failed" (the root then lacks the sampler heap flag).

Exit 77 when the adapter has no 32-lane waves (WARP): the program is then not translated, steps 1 to 3 have run.
"""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import native_sampler_heap_check as N
import startup_compute_dispatch_check as D
from startup_compute_dispatch_texture_check import clean, run
from startup_compute_request_check import DATA, prepare

ENTRIES = 128
ENTRY = 67
SENTINEL = 0x69696969
LANES = 32
U, V = 1.375, -0.375
WRAP, MIRROR, CLAMP, BORDER = 0, 1, 2, 6
LAYOUT = '<%dI' % (LANES * 4)
SPAN = 16 * (ENTRY + 1)


def texel(x, y):
    """The texture of the consumer: one distinct float4 per texel (the file the consumer copies to the GPU)."""
    return (10.0 * x + 1, 10.0 * y + 2, 100.0 + x + 4 * y, 1000.0)


def title_sampler(address, bilinear=False, white_border=False):
    """SQ_IMG_SAMP words as decode_sampler reads them: clamp modes in word 0, MAX_LOD 0, filters and a point mip filter in
    word 2, border colour type in word 3 (2 = opaque white)."""
    a, f = address, 1 if bilinear else 0
    return (a | a << 3 | a << 6, 0, f << 20 | f << 22 | 1 << 26, 2 << 30 if white_border else 0)


def model(words):
    """The float4 of a point sample at (U, V) of the 4x4 texture, as native_sampler_heap.cpp computes it."""
    index = []
    for coordinate in (U, V):
        i = int(coordinate * 4 // 1)
        mode = words[0] & 7
        if mode == WRAP:
            i %= 4
        elif mode == MIRROR:
            m = i % 8
            i = m if m < 4 else 7 - m
        elif mode == CLAMP:
            i = max(0, min(i, 3))
        index.append(i)
    if any(i < 0 or i >= 4 for i in index):
        white = 1.0 if words[3] >> 30 == 2 else 0.0
        return (white,) * 4
    return texel(*index)


WRAP_POINT = title_sampler(WRAP)
DECOYS = [title_sampler(CLAMP), title_sampler(MIRROR), title_sampler(BORDER), title_sampler(BORDER, True, True)]
WANTED = model(WRAP_POINT)
assert WANTED == texel(1, 2), WANTED  # floor(5.5) wraps to 1, floor(-1.5) = -2 wraps to 2
assert all(model(d) != WANTED for d in DECOYS)


def heap_bytes(count, entry=WRAP_POINT):
    words = []
    for i in range(count):
        words.extend(entry if i == ENTRY else DECOYS[i % len(DECOYS)])
    return struct.pack('<%dI' % len(words), *words)


def lanes(got):
    floats = struct.unpack('<%df' % len(got), struct.pack('<%dI' % len(got), *got))
    return [tuple(floats[4 * lane:4 * lane + 4]) for lane in range(LANES)]


def refusal(result):
    return [line for line in D.lines(result, 'Dispatch(1, 1, 1) refused: ')]


def main(consumer, compile_dxil, sdk, adapter):
    env = dict(X2W_D3D12_LIST_NOOP='1', X2W_D3D12_DEBUG='1')  # guest lists; debug-layer messages go to the log
    if adapter == 'hardware':
        env['X2W_TEST_DISPATCH_HARDWARE'] = '1'
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        cache, base = prepare(directory)
        env = dict(base, **env)
        env.pop('X2W_NATIVE_SHADERS', None)  # the published route
        root_source = directory / 'root.hlsl'
        root_source.write_text(f'#define RS "{N.ROOT_RW}"')
        subprocess.run([Path(sdk) / 'dxc.exe', '-T', 'rootsig_1_1', '-E', 'RS', '-Fo', directory / 'compute_root', root_source],
                       check=True, capture_output=True)
        env['X2W_TEST_COMPUTE_ROOT'] = str(directory / 'compute_root')
        (directory / 'program').write_bytes(struct.pack('<%dI' % len(N.PROGRAMS['sample']), *N.PROGRAMS['sample']))
        (directory / 'data').write_bytes(DATA)
        # Group 32x1x1, seven user SGPRs (s4 table, s5 resource heap, s6 sampler heap), as native_sampler_heap_check.py.
        (directory / 'state').write_bytes(struct.pack('<7I', 0, 0, 0, 32 | (1 << 16), 1, 0, 7 << 1))
        (directory / 'texture').write_bytes(struct.pack('<64f', *[v for y in range(4) for x in range(4) for v in texel(x, y)]))
        env['X2W_TEST_SAMPLER_TEXTURE'] = str(directory / 'texture')
        env['X2W_TEST_SAMPLER_HEAP'] = str(directory / 'sampler_heap')

        def dispatch(mode, heap=None):
            (directory / 'sampler_heap').write_bytes(heap_bytes(ENTRIES) if heap is None else heap)
            return run(directory, consumer, env, mode, LAYOUT)

        untouched = [SENTINEL] * (LANES * 4)

        # 1. no translation yet
        got, result = dispatch('sampler-heap')
        print(result.stdout, end='')
        assert got == untouched and len(D.lines(result, 'Dispatch(1, 1, 1) refused: no translation')) == 1, result.stderr[-3000:]
        key = int(D.lines(result, 'x2w-draw compute request')[0].split()[3], 16)

        # 2. the published manifest
        compiled = subprocess.run([compile_dxil, sdk, directory / 'frontend', 'gfx1013-direct-cs@0', '--requests', cache, cache],
                                  capture_output=True, text=True)
        assert compiled.returncode == 0 and 'requests=1 compiled=1 refused=0' in compiled.stdout, (
            compiled.stdout, compiled.stderr)
        assert (cache / f'{key:016x}.cs.cso').read_bytes().startswith(b'DXBC')
        manifest = cache / f'{key:016x}.txt'
        original = manifest.read_text()
        rows = original.splitlines()
        assert rows[-2] == f'smpidx {SPAN}' and rows[-1].startswith('native '), original
        assert sum(row.startswith('smpidx') for row in rows) == 1, original
        print('published manifest:\n' + original, end='')

        # 3. reader refusals: they come before the pipeline is made, so WARP runs them too
        span_text = 'a sampler heap span that is not 16-byte entries below the fallback'
        line = f'smpidx {SPAN}\n'
        for label, edited, reason in (
                ('span 0', original.replace(line, 'smpidx 0\n'), span_text),
                ('span 20 (not whole entries)', original.replace(line, 'smpidx 20\n'), span_text),
                ('span 32768 (the fallback entry)', original.replace(line, 'smpidx 32768\n'), span_text),
                ('span -16', original.replace(line, 'smpidx -16\n'), span_text),
                ('a second smpidx', original.replace(line, line + 'smpidx 16\n'), span_text),
                ('trailing text', original.replace(line, f'smpidx {SPAN} x\n'), 'a sampler that is not a plain static one')):
            assert edited != original, label
            manifest.write_bytes(edited.encode())
            got, result = dispatch('sampler-heap')
            refused = refusal(result)
            assert got == untouched and len(refused) == 1 and refused[0].endswith('refused: ' + reason), (
                label, refused, result.stderr[-3000:])
        manifest.write_bytes(original.encode())

        # 4. the dispatch with the published manifest
        got, result = dispatch('sampler-heap')
        for capability in ('adapter has no 32-lane waves', 'adapter shader model below 6.6'):
            if D.lines(result, f'not translated: pipeline creation failed ({capability})'):
                assert got == untouched, 'a dispatch without a pipeline wrote the output'
                print(f'sampler heap: manifest and reader refusals verified; dispatch skipped ({capability})')
                return 77
        assert len(D.lines(result, 'Dispatch(1, 1, 1) translated')) == 1 and not refusal(result), result.stderr[-3000:]
        assert all(lane == WANTED for lane in lanes(got)), (lanes(got)[:2], WANTED, result.stderr[-3000:])
        layer = clean(result)

        # 5. a decoy in slot 67 changes the output: entry 67 of the title's heap is the one sampled
        for decoy in DECOYS:
            got, result = dispatch('sampler-heap', heap_bytes(ENTRIES, decoy))
            assert len(D.lines(result, 'Dispatch(1, 1, 1) translated')) == 1 and not refusal(result), result.stderr[-3000:]
            seen = lanes(got)
            assert all(lane == seen[0] for lane in seen) and seen[0] != WANTED and got != untouched, (decoy, seen[0])
            if (decoy[2] >> 20) & 3 == 0:  # a point sampler: the CPU model is exact
                assert seen[0] == model(decoy), (decoy, seen[0], model(decoy))
            clean(result)

        # 6. controls
        got, result = run(directory, consumer, env, 'sampler-heap-views-only', LAYOUT)
        refused = refusal(result)
        assert got == untouched and len(refused) == 1 and refused[0].endswith(
            'refused: no sampler heap is set on the list'), (refused, result.stderr[-3000:])

        got, result = dispatch('sampler-heap', heap_bytes(ENTRY))  # entries 0 to 66: one short of entry 67
        refused = refusal(result)
        assert got == untouched and len(refused) == 1 and refused[0].endswith(
            'refused: the sampler heap is smaller than the program reads'), (refused, result.stderr[-3000:])

        got, result = dispatch('sampler-heap', heap_bytes(ENTRY + 1))  # exactly 68 entries: 1088 bytes
        assert len(D.lines(result, 'Dispatch(1, 1, 1) translated')) == 1 and not refusal(result), result.stderr[-3000:]
        assert all(lane == WANTED for lane in lanes(got)), (lanes(got)[0], WANTED)
        clean(result)

        manifest.write_bytes(original.replace(line, f'smpidx {SPAN + 16}\n').encode())
        got, result = dispatch('sampler-heap', heap_bytes(ENTRY + 1))
        refused = refusal(result)
        assert got == untouched and len(refused) == 1 and refused[0].endswith(
            'refused: the sampler heap is smaller than the program reads'), (refused, result.stderr[-3000:])

        # Without the manifest line the root has no sampler heap flag: the pipeline of the program that reads
        # SamplerDescriptorHeap is not created.
        manifest.write_bytes(original.replace(line, '').encode())
        got, result = dispatch('sampler-heap')
        refused = refusal(result)
        assert got == untouched and len(refused) == 1 and 'refused: pipeline creation failed' in refused[0], (
            refused, result.stderr[-3000:])
        manifest.write_bytes(original.encode())

    print(f'startup_compute_sampler_heap: PASS on {adapter}: entry {ENTRY} of the title heap is sampled in all {LANES} lanes, '
          f'{len(DECOYS)} decoys change it, 6 reader refusals, 4 dispatch refusals and the 68-entry boundary; debug layer: {layer}')
    return 0


if __name__ == '__main__':
    if len(sys.argv) != 5 or sys.argv[4] not in ('warp', 'hardware'):
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
