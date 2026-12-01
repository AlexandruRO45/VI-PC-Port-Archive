"""Publish a comparison-sampling slot 67 program and dispatch it through the stand-in (#3224).

usage: startup_compute_comparison_srv_check.py <compile_dxil> <startup_stream_consumer>
       <dxc directory> <warp|hardware>
       startup_compute_comparison_srv_check.py compile <compile_dxil> <dxc directory>
       startup_compute_comparison_srv_check.py
           (no arguments: pure-Python controls for the program encoding and expectations)

The program is the sampled program of startup_compute_dispatch_native_check.py: four samples of a
two-mip 2x1 R32_FLOAT texture feed a 3D float image store, each through its own constant sampler
(image_sample_lz, two image_sample_l, image_sample_c_lz with LESS). The plain samples bind the
texture as `texture_srv` and the comparison sample binds the same descriptor as
`comparison_texture_srv`, so the published manifest carries two `srv N tex2d` lines for one
descriptor plus `smpl` lines for the first three samplers and an `smpc` line for the fourth:

    srv 0 tex2d table 1 32
    srv 1 tex2d table 1 32
    uav 0 tex3d float table 1 64 channels 4
    smpl 0 00000010 00fff000 04000000 00000000
    smpl 1 00000011 00000000 04000000 00000000
    smpl 2 00000012 00100100 04000000 00000000
    smpc 3 08001012 00000000 00000000 00000000

Every sample in this program passes an explicit LOD to the direct translator's sampler_index
(`src/gfx1013_direct_compute.inl`), so the first three samplers are `smpl`; the fourth is a
comparison sampler, so it is `smpc` even though it also carries LOD limits.

The warp/hardware run dispatches the program through the stand-in without X2W_NATIVE_SHADERS,
so only the published manifest can translate it:

1. Before publication the Dispatch is refused with "no translation" and the volume is untouched.
2. `compile_dxil --requests` publishes the manifest above; the Dispatch then translates and all
   volume words match the CPU model of the four samplers.
3. Wrong-view control: the manifest's `srv 1 tex2d` line rewritten as `tex3d` is refused with
   "an input texture view is not 3D" and the volume is untouched; restoring the line dispatches
   again with the same readback.
4. Cube control: the same program with the comparison sample's dimension changed to cube
   translates (its `.cs.cso` is published) but gets no manifest
   (`SRV kind cube_comparison_srv cube`), so its Dispatch is refused with "no translation" and
   the volume is untouched.

The `compile` mode runs steps 2 and 4 without a device. Without 32-lane waves the published
Dispatch is refused by the pipeline-creation capability reason instead and the check exits 77.
Exit 77 also when the adapter is unavailable.
"""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import startup_compute_dispatch_native_check as N
import startup_compute_dispatch_texture_check as T
import startup_compute_image_store_check as A
import startup_gfx2hlsl_image_store_3d1d_check as V
from startup_compute_dispatch_check import lines, prepare_case
from startup_compute_translate_check import state_a, write_request
from startup_stream_check import gfx2hlsl as G

MODE = 'texture-volume-native-sampled'
MANIFEST_VIEW_LINES = (
    'srv 0 tex2d table 1 32',
    'srv 1 tex2d table 1 32',
    'uav 0 tex3d float table 1 64 channels 4',
)
EXPECTED_SAMPLER_LINES = (
    'smpl 0 00000010 00fff000 04000000 00000000',
    'smpl 1 00000011 00000000 04000000 00000000',
    'smpl 2 00000012 00100100 04000000 00000000',
    'smpc 3 08001012 00000000 00000000 00000000',
)
CUBE_REASON = 'unsupported startup runtime manifest bindings: SRV kind cube_comparison_srv cube'
CAPABILITY_REFUSALS = (
    'pipeline creation failed (adapter has no 32-lane waves)',
    'pipeline creation failed (adapter shader model below 6.6)',
)
STATE = state_a(V.group('volume'), A.RSRC2)


def cube_program():
    """The sampled program with the comparison sample's dimension changed to cube (dim field 1 -> 3)."""
    code = bytearray(N.sampled_program(False))
    decoded = list(G.decode(bytes(code)))
    targets = [offset for offset, _, name, _ in decoded if name == 'image_sample_c_lz']
    assert len(targets) == 1, decoded
    offset = targets[0]
    word0 = struct.unpack_from('<I', code, offset)[0]
    assert (word0 >> 3) & 7 == 1, 'the comparison sample does not start at dim 2D'
    original = bytes(code)
    struct.pack_into('<I', code, offset, word0 | 0x10)
    patched = bytes(code)
    assert sum(1 for a, b in zip(original, patched) if a != b) == 1, 'the patch touched more than one byte'
    before = [text for _, _, _, text in decoded]
    after = [text for _, _, _, text in G.decode(patched)]
    assert len(after) == len(before)
    changed = [(b, a) for b, a in zip(before, after) if b != a]
    assert len(changed) == 1, changed
    old, new = changed[0]
    assert old == 'image_sample_c_lz v11, v[15:17], s[24:31], s[52:55] dmask:0x1 dim:SQ_RSRC_IMG_2D', old
    # A cube sample takes one more address word (the face) than a 2D sample.
    assert new == 'image_sample_c_lz v11, v[15:18], s[24:31], s[52:55] dmask:0x1 dim:SQ_RSRC_IMG_CUBE', new
    return patched


def expected_volume():
    """The volume fixture's initial words and the CPU model of the four samplers (as in sampled_views)."""
    group = V.group('volume')
    plane = 32 * 8 * 4
    initial = [0xbf000000 | (z << 12) | i for z in range(6) for i in range(plane)]
    mips = (initial[:2], initial[128:129])
    expected = initial.copy()
    for y in range(group[1]):
        start = 2 * plane + y * 32 * 4  # view FirstWSlice 1, shader Z 1
        expected[start:start + 32] = [word for x in range(8) for word in N.sampled_reference(x, mips)]
    # The row must tell the cases apart: both texels under wrap and mirror in different threads, both comparison results.
    rows = [expected[2 * plane + 4 * x:2 * plane + 4 * x + 4] for x in range(8)]
    assert all(len({row[c] for row in rows}) == 2 for c in (0, 1, 3)) and len({tuple(row[:2]) for row in rows}) > 2, rows
    return initial, expected


def expected_sampler_lines():
    """The manifest sampler lines derived from the sampled program's sampler words and the tag rule
    (comparison -> smpc, explicit LOD -> smpl, else smp); every sample here passes an explicit LOD."""
    tags = ['smpc' if index == 3 else 'smpl' for index in range(len(N.SAMPLERS))]
    return ['%s %d %08x %08x %08x %08x' % (tag, index, *words)
            for index, (tag, words) in enumerate(zip(tags, N.SAMPLERS))]


def assert_manifest_lines(manifest, label):
    lines_found = manifest.read_text().splitlines()
    for line in MANIFEST_VIEW_LINES + EXPECTED_SAMPLER_LINES:
        assert line in lines_found, f'{label}: missing manifest line {line!r} in:\n{manifest.read_text()}'
    samplers = [line for line in lines_found if line.startswith(('smp ', 'smpl ', 'smpc '))]
    assert samplers == list(EXPECTED_SAMPLER_LINES), f'{label}: sampler lines out of order: {samplers}'


def publish(compile_dxil, sdk, cache):
    return subprocess.run([compile_dxil, sdk, cache.parent / 'native', 'gfx1013-direct-cs@0',
                           '--requests', cache, cache], capture_output=True, text=True, timeout=60)


def two_srv_root(directory):
    path = directory / 'compute_root'
    N.write_two_srv_root(path)
    return path.read_bytes()


def controls():
    code = N.sampled_program(False)  # asserts its own body decodes to SAMPLED_PROGRAM
    cube = cube_program()
    assert cube != code
    assert expected_sampler_lines() == list(EXPECTED_SAMPLER_LINES), expected_sampler_lines()
    initial, expected = expected_volume()
    assert len(initial) == len(expected) == 32 * 8 * 4 * 6
    assert expected != initial
    print('comparison SRV controls (sampled program encoding, cube patch, sampler lines, '
          'volume model) passed')


def check_compiler(compile_dxil, sdk):
    controls()
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        for name, code in (('sampled', N.sampled_program(False)), ('cube', cube_program())):
            cache = directory / name / 'cache'
            cache.mkdir(parents=True)
            key = write_request(cache, code, STATE, root=two_srv_root(directory / name))
            result = publish(compile_dxil, sdk, cache)
            manifest = cache / f'{key:016x}.txt'
            if name == 'sampled':
                assert result.returncode == 0 and 'requests=1 compiled=1 refused=0' in result.stdout, (
                    result.stdout, result.stderr)
                assert manifest.is_file(), result.stdout
                assert_manifest_lines(manifest, name)
                assert not (cache / f'{key:016x}.cs.hlsl').exists(), 'expected native publication'
                print(f'sampled: published as `{MANIFEST_VIEW_LINES[1]}` with an `smpc 3` line')
            else:
                assert result.returncode == 0 and 'requests=1 compiled=1 refused=0' in result.stdout, (
                    result.stdout, result.stderr)
                assert f'no_manifest input=req_{key:016x}.c67 {CUBE_REASON}' in result.stdout, result.stdout
                assert not manifest.exists() and (cache / f'{key:016x}.cs.cso').read_bytes().startswith(b'DXBC'), (
                    result.stdout, result.stderr)
                print('cube: translated to DXIL but refused a manifest (`SRV kind cube_comparison_srv cube`)')


def check(compile_dxil, consumer, sdk, work, adapter):
    cache, env = prepare_case(work, adapter)
    env.pop('X2W_NATIVE_SHADERS', None)  # Exercise published translations.
    env.pop('X2W_NATIVE_SHADERS_ONLY', None)
    N.write_two_srv_root(Path(env['X2W_TEST_COMPUTE_ROOT']))
    (work / 'state').write_bytes(STATE)
    initial, expected = expected_volume()
    layout = '<%dI' % len(initial)

    (work / 'program').write_bytes(N.sampled_program(False))
    got, result = T.run(work, consumer, env, MODE, layout)
    assert got == initial, 'a Dispatch without a translation wrote the volume'
    assert len(lines(result, 'Dispatch(2, 1, 1) refused: no translation')) == 1, result.stderr[-3000:]
    key = int(lines(result, 'x2w-draw compute request')[0].split()[3], 16)

    published = publish(compile_dxil, sdk, cache)
    assert published.returncode == 0 and 'requests=1 compiled=1 refused=0' in published.stdout, (
        published.stdout, published.stderr)
    manifest = cache / f'{key:016x}.txt'
    assert_manifest_lines(manifest, 'sampled')

    got, result = T.run(work, consumer, env, MODE, layout)
    for capability in CAPABILITY_REFUSALS:
        if lines(result, f'not translated: {capability}'):
            assert got == initial and len(lines(result, f'Dispatch(2, 1, 1) refused: {capability}')) == 1, (
                result.stderr[-3000:])
            print(f'sampled: native DXIL and manifest verified; dispatch skipped ({capability})')
            return False
    assert len(lines(result, 'Dispatch(2, 1, 1) translated')) == 1, result.stderr[-3000:]
    wrong = [i for i in range(len(got)) if got[i] != expected[i]]
    assert not wrong, 'sampled: word %d got=%08x expected=%08x (%d words differ)\n%s' % (
        wrong[0], got[wrong[0]], expected[wrong[0]], len(wrong), result.stderr[-3000:])
    T.clean(result)

    # Wrong-view control: the comparison binding under a 3D dimension is refused, then restored.
    original = manifest.read_text()
    manifest.write_bytes(original.replace('srv 1 tex2d table 1 32', 'srv 1 tex3d table 1 32').encode())
    got, result = T.run(work, consumer, env, MODE, layout)
    refusal = lines(result, 'Dispatch(2, 1, 1) refused:')
    assert got == initial and len(refusal) == 1 and refusal[0].endswith('an input texture view is not 3D'), (
        result.stderr[-3000:])
    manifest.write_bytes(original.encode())
    got, result = T.run(work, consumer, env, MODE, layout)
    assert len(lines(result, 'Dispatch(2, 1, 1) translated')) == 1, result.stderr[-3000:]
    assert got == expected, 'restoring the manifest did not restore the readback'
    T.clean(result)
    print(f'sampled: all {len(got)} volume words match the CPU model (wrap, mirror with MAX_LOD, clamp with '
          f'MIN_LOD, LESS comparison); the tex3d view control refuses and the restore dispatches again')

    (work / 'program').write_bytes(cube_program())
    got, result = T.run(work, consumer, env, MODE, layout)
    assert got == initial, 'a Dispatch without a translation wrote the volume'
    assert len(lines(result, 'Dispatch(2, 1, 1) refused: no translation')) == 1, result.stderr[-3000:]
    cube_key = int(lines(result, 'x2w-draw compute request')[0].split()[3], 16)
    refused = publish(compile_dxil, sdk, cache)
    assert refused.returncode == 0 and f'no_manifest input=req_{cube_key:016x}.c67 {CUBE_REASON}' in refused.stdout, (
        refused.stdout, refused.stderr)
    assert not (cache / f'{cube_key:016x}.txt').exists(), 'the cube comparison got a manifest'
    assert (cache / f'{cube_key:016x}.cs.cso').read_bytes().startswith(b'DXBC'), refused.stdout
    got, result = T.run(work, consumer, env, MODE, layout)
    assert got == initial, 'a Dispatch without a translation wrote the volume'
    assert len(lines(result, 'Dispatch(2, 1, 1) refused: no translation')) == 1, result.stderr[-3000:]
    print('cube: translated to DXIL but refused a manifest, so the Dispatch stays refused with no translation')
    return True


def main(compile_dxil, consumer, sdk, adapter):
    with tempfile.TemporaryDirectory() as temporary:
        if not check(compile_dxil, consumer, sdk, Path(temporary), adapter):
            print(f'startup_compute_comparison_srv: SKIP on {adapter} (no 32-lane waves or shader model below 6.6)')
            return 77
    print(f'startup_compute_comparison_srv: PASS on {adapter}')
    return 0


if __name__ == '__main__':
    if len(sys.argv) == 1:
        controls()
    elif len(sys.argv) == 4 and sys.argv[1] == 'compile':
        check_compiler(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 5 and sys.argv[4] in ('warp', 'hardware'):
        sys.exit(main(*sys.argv[1:]))
    else:
        sys.exit(__doc__)
