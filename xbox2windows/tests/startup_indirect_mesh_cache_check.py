"""Publish a synthetic Xbox envelope, then load the source-built desktop stages."""

import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools' / 'startup'))
import mesh86_cache


def source_envelope(stage):
    # The envelope exercises cache transport only. Desktop rendering uses
    # the separate shader sources below.
    image = b'FSSM' + bytes(192)
    compressed = zlib.compress(image)
    native = b'XBCH' + struct.pack('<IQQ', 3, len(compressed), len(image)) + compressed
    program = (struct.pack('<I', (stage << 16) | 0x65) + bytes(20) +
               b'XDAT' + struct.pack('<IIIII', 1, 36, 13, 48, len(native)) + native)
    part = b'DXIL' + struct.pack('<I', len(program)) + program
    return b'DXBC' + bytes(16) + struct.pack('<IIII', 1, 36 + len(part), 1, 36) + part


def trace_paired_submission(cmd, environment):
    # The dual fixture records the missing-writer control, the unsubmitted
    # argument writer, the ordered draw, then each remap and its recovery.
    for ordinal, changed_input in ((2, None), (3, None), (4, 'root-srv'), (6, 'arguments')):
        traced = dict(environment, X2W_MESH86_WRITER_TRACE=str(ordinal))
        result = subprocess.run(cmd, env=traced, stderr=subprocess.PIPE, encoding='utf-8', errors='replace')
        sys.stderr.write(result.stderr)
        if result.returncode:
            return result.returncode
        prefix = f'x2w-mesh86-trace call={ordinal} '
        rows = [line[len(prefix):] for line in result.stderr.splitlines() if line.startswith(prefix)]
        forwarded = [row for row in rows if row.startswith('stage=submit outcome=forwarded')]
        if ordinal == 2:
            assert any(row.startswith('input=root-srv range=fixed-span bytes=4 placement=copy lease=matched')
                       for row in rows), rows
            assert 'input=arguments range=fixed-span bytes=12 placement=copy lease=absent writer-submit=0' in rows, rows
            assert 'stage=record outcome=refused reason=mesh XMem read has no submitted writer for the required size' in rows, rows
            assert not forwarded, rows
            continue
        assert 'stage=record outcome=recorded' in rows, rows
        if changed_input:
            assert f'stage=submit outcome=refused reason={changed_input}-identity-changed' in rows, rows
            assert not forwarded, rows
            continue

        writers = set()
        for name, width, source, queue in (('root-srv', 4, 'upload', 'copy'),
                                           ('arguments', 12, 'default-uav', 'compute')):
            input_row = f'input={name}'
            publication = re.compile(
                rf'{input_row} range=fixed-span bytes={width} placement=copy lease=matched writer-submit=([1-9]\d*)')
            matches = [match for row in rows if (match := publication.fullmatch(row))]
            assert len(matches) == 1, rows
            writer = matches[0][1]
            writers.add(writer)
            assert f'{input_row} copy-slot=15 source={source} queue={queue} submit={writer} range=covers-placement' in rows, rows
            assert f'{input_row} order=wait writer-submit={writer} fence-submit={writer}' in rows, rows
        assert len(writers) == 2, rows
        assert len(forwarded) == 1, rows
        assert re.fullmatch(r'stage=submit outcome=forwarded submit=[1-9]\d* queue=direct signal=enqueued',
                            forwarded[0]), rows
    return 0


def check_trace_disabled(cmd, environment):
    # Both invalid values would select call 3 if the parser accepted a prefix or truncated to UINT.
    for selector in (None, '3x', '4294967299'):
        traced = dict(environment)
        if selector is None:
            traced.pop('X2W_MESH86_WRITER_TRACE', None)
        else:
            traced['X2W_MESH86_WRITER_TRACE'] = selector
        result = subprocess.run(cmd, env=traced, stderr=subprocess.PIPE, encoding='utf-8', errors='replace')
        sys.stderr.write(result.stderr)
        if result.returncode:
            return result.returncode
        trace = [line for line in result.stderr.splitlines() if line.startswith('x2w-mesh86-trace ')]
        assert not trace, f'trace selector {selector!r} emitted unexpected rows: {trace!r}'
        print(f'trace selector {selector!r}: paired readback passed without trace rows')
    return 0


def run(dxc, fixture, backend, work, depth_only, lease_xmem=None, mode=None, depth_pixel=None, constants_wide=False):
    for suffix, stage in (('ms', 13), ('ps', 0)):
        (work / f'source.{suffix}.dxbc').write_bytes(source_envelope(stage))
    environment = dict(os.environ, X2W_MESH86_FIXTURE_DIR=str(work), X2W_SHADER_CACHE=str(work))
    for flag in ('READY', 'DEPTH', 'DEPTH_PIXEL', 'PADDING', 'SAMPLE_MASK', 'CONSTANTS_WIDE'):
        environment.pop(f'X2W_MESH86_FIXTURE_{flag}', None)
    if depth_only:
        environment['X2W_MESH86_FIXTURE_DEPTH'] = '1'
    if depth_pixel:
        environment['X2W_MESH86_FIXTURE_DEPTH_PIXEL'] = depth_pixel
    if constants_wide:
        environment['X2W_MESH86_FIXTURE_CONSTANTS_WIDE'] = '1'
    has_pixel = not depth_only or depth_pixel is not None
    if lease_xmem:
        environment['X2W_MESH86_FIXTURE_XMEM'] = str(lease_xmem)
        for flag in ('X2W_TEST_MESH_XMEM_SKIP_WAIT', 'X2W_TEST_MESH_XMEM_SKIP_SRV_WAIT',
                     'X2W_TEST_MESH_XMEM_SKIP_ARGUMENT_WAIT', 'X2W_MESH86_FIXTURE_DUAL',
                     'X2W_MESH86_FIXTURE_INIT_ONLY', 'X2W_MESH_INDIRECT_XMEM',
                     'X2W_MESH86_FIXTURE_LOOSE_ROOT'):
            environment.pop(flag, None)
        if mode == 'loose-root':
            environment['X2W_MESH86_FIXTURE_LOOSE_ROOT'] = '1'
        elif mode == 'skip-wait':
            environment['X2W_TEST_MESH_XMEM_SKIP_WAIT'] = '1'
        elif mode in ('dual', 'dual-skip-srv', 'dual-skip-argument', 'dual-init-only', 'dual-trace', 'dual-trace-disabled'):
            environment.update(X2W_MESH86_FIXTURE_DUAL='1', X2W_MESH_INDIRECT_XMEM='1')
            if mode == 'dual-skip-srv':
                environment['X2W_TEST_MESH_XMEM_SKIP_SRV_WAIT'] = '1'
            elif mode == 'dual-skip-argument':
                environment['X2W_TEST_MESH_XMEM_SKIP_ARGUMENT_WAIT'] = '1'
            elif mode == 'dual-init-only':
                environment['X2W_MESH86_FIXTURE_INIT_ONLY'] = '1'
    cmd = [fixture, backend, 'mesh']
    capture = subprocess.run(cmd, env=environment)
    if capture.returncode:
        return capture.returncode
    marker = require_request_part(work, capture.returncode)
    key = int(marker.stem.removeprefix('req_'), 16)
    source_ms, source_ps, root, stream = mesh86_cache.load_request(work, key)
    assert source_ms == source_envelope(13) and source_ps == (source_envelope(0) if has_pixel else b'')
    assert root.startswith(b'DXBC') and stream[:16] == bytes(16)
    ms, ps = (work / f'desktop.{suffix}.cso' for suffix in ('ms', 'ps'))
    mesh_source = HERE / ('xmem_mesh_root_srv.hlsl' if lease_xmem else 'startup_indirect_mesh.hlsl')
    defines = ['-D', 'X2W_MESH_DUAL=1'] if environment.get('X2W_MESH86_FIXTURE_DUAL') else []
    subprocess.run([dxc, '-T', 'ms_6_5', '-E', 'mesh', *defines, '-Fo', ms, mesh_source], check=True)
    if lease_xmem:
        subprocess.run([dxc, '-T', 'ps_6_0', '-E', 'pixel', '-D', 'X2W_MESH_LEASE_COLOR=1',
                        '-Fo', ps, mesh_source], check=True)
    elif has_pixel:
        entry = 'depth_only' if depth_pixel else 'main'
        subprocess.run([dxc, '-T', 'ps_6_0', '-E', entry, '-Fo', ps,
                        HERE / 'startup_indirect_mesh_cache.hlsl'], check=True)
    mesh86_cache.publish(work, key, ms, ps if has_pixel else None, srv_dxc=dxc if lease_xmem else None,
                         constants_dxc=dxc if constants_wide else None)
    assert (work / f'{key:016x}.ps.cso').is_file() == has_pixel
    ready = work / f'{key:016x}.mesh86.txt'
    correct = ready.read_bytes()
    if constants_wide:
        assert correct.startswith(b'x2w-mesh86 4 '), correct
        ready.write_bytes(correct.replace(b'mesh86 4', b'mesh86 1', 1))
    else:
        ready.write_bytes(correct.replace(b'mesh86 2' if lease_xmem else b'mesh86 1', b'mesh86 0', 1))
    stale = subprocess.run(cmd, env=dict(environment, X2W_MESH86_FIXTURE_REJECT_MARKER='1') if lease_xmem else environment)
    if stale.returncode:
        return stale.returncode
    ready.write_bytes(correct)
    # WARP keeps the existing MS-only depth refusal.
    if has_pixel or backend == 'hardware':
        environment['X2W_MESH86_FIXTURE_READY'] = '1'
    if mode == 'dual-trace':
        return trace_paired_submission(cmd, environment)
    if mode == 'dual-trace-disabled':
        return check_trace_disabled(cmd, environment)
    if lease_xmem or depth_only:
        return subprocess.run(cmd, env=environment).returncode

    # Change only the blend and depth-stencil object padding between capture
    # and replay. A cache miss leaves the fixture's color attachments clear.
    padded = dict(environment, X2W_MESH86_FIXTURE_PADDING='1')
    replay = subprocess.run(cmd, env=padded)
    if replay.returncode:
        return replay.returncode
    assert list(work.glob('req_*.m86')) == [marker]

    # A real sample-mask change must instead publish a different request and
    # refuse the previously cached PSO, leaving all attachments clear.
    padded.pop('X2W_MESH86_FIXTURE_READY')
    changed = subprocess.run(cmd, env=dict(padded, X2W_MESH86_FIXTURE_SAMPLE_MASK='1'))
    if changed.returncode:
        return changed.returncode
    changed_marker, = set(work.glob('req_*.m86')) - {marker}
    changed_key = int(changed_marker.stem.removeprefix('req_'), 16)
    changed_ms, changed_ps, changed_root, changed_stream = mesh86_cache.load_request(work, changed_key)
    assert (changed_ms, changed_ps, changed_root) == (source_ms, source_ps, root)
    assert stream[-8:] == struct.pack('<II', 9, 0xffffffff)
    assert changed_stream == stream[:-4] + struct.pack('<I', 0xfffffffe)
    print('mesh cache padding replay reused the PSO; sample-mask change generated a new key')
    return 0


def require_request_part(work, result):
    """Report incomplete request publication after a synchronous or asynchronous fixture run. A missing part was
    seen once in CI (#3822) with the shim still reporting the request 'pending'. Report what the
    directory holds instead of an unpack error that says nothing about it."""
    markers = list(work.glob('req_*.m86'))
    if len(markers) != 1:
        entries = sorted(f'{path.name} ({path.stat().st_size} bytes)' for path in work.iterdir())
        raise AssertionError(
            f'expected one req_*.m86 in {work} after the fixture returned {result}, found {len(markers)}; '
            f'directory holds {entries}')
    return markers[0]

def run_heap(dxc, fixture, backend, work, wide=False):
    """A root that indexes the resource heap draws only with a published heap-buffer window. wide adds the title's
    root shape: an SRV table and a root SRV the stages never reference, and sampler-heap indexing."""
    for suffix, stage in (('ms', 13), ('ps', 0)):
        (work / f'source.{suffix}.dxbc').write_bytes(source_envelope(stage))
    environment = dict(os.environ, X2W_MESH86_FIXTURE_DIR=str(work), X2W_SHADER_CACHE=str(work),
                       X2W_MESH86_FIXTURE_HEAP='1')
    for flag in ('READY', 'DEPTH', 'DEPTH_PIXEL', 'PADDING', 'SAMPLE_MASK', 'XMEM', 'HEAP_WIDE'):
        environment.pop(f'X2W_MESH86_FIXTURE_{flag}', None)
    if wide:
        environment['X2W_MESH86_FIXTURE_HEAP_WIDE'] = '1'
    cmd = [fixture, backend, 'mesh']
    if result := subprocess.run(cmd, env=environment).returncode:
        return result
    marker = require_request_part(work, result)
    key = int(marker.stem.removeprefix('req_'), 16)
    ms, ps = (work / f'desktop.{suffix}.cso' for suffix in ('ms', 'ps'))
    subprocess.run([dxc, '-T', 'ms_6_5', '-E', 'mesh', '-Fo', ms, HERE / 'startup_indirect_mesh.hlsl'], check=True)
    subprocess.run([dxc, '-T', 'ps_6_6', '-E', 'main', '-Fo', ps, HERE / 'startup_indirect_mesh_cache_heap.hlsl'],
                   check=True)
    # The pair reads slots 4 and 5: a window that leaves out slot 5 is refused at publication.
    try:
        mesh86_cache.publish(work, key, ms, ps, heap_window=(4, 1), heap_dxc=dxc)
        raise AssertionError('a window without slot 5 was published')
    except ValueError as error:
        assert 'leaves the window 4+1' in str(error), error
    assert not (work / f'{key:016x}.mesh86.txt').exists()
    if wide:
        # A pixel stage that also reads through the root's SRV table would leave that table unset at draw time.
        table_ps = work / 'table.ps.cso'
        source = (HERE / 'startup_indirect_mesh_cache_heap.hlsl').read_text(encoding='utf-8')
        source = source.replace('PixelOutput main(', 'Buffer<float4> table_view : register(t0, space1);\n'
                                'PixelOutput main(', 1).replace('a.z, 1)', 'a.z, table_view[0].w + 1)', 1)
        (work / 'table.hlsl').write_text(source, encoding='utf-8')
        subprocess.run([dxc, '-T', 'ps_6_6', '-E', 'main', '-Fo', table_ps, work / 'table.hlsl'], check=True)
        try:
            mesh86_cache.publish(work, key, ms, table_ps, heap_window=(4, 2), heap_dxc=dxc)
            raise AssertionError('a pair that reads the root SRV table was published')
        except ValueError as error:
            assert 'binds a resource outside the root constants' in str(error), error
        assert not (work / f'{key:016x}.mesh86.txt').exists()
    # The pixel stage reads cb0. Root constants at b0 visible only to the mesh stage leave that read on whatever
    # pixel-visible parameter shares b0 (a CBV table the runtime would leave unset), so the proof refuses them.
    dump = subprocess.run([dxc, '-dumpbin', ps], check=True, capture_output=True, text=True, encoding='utf-8').stdout
    for visibility in (mesh86_cache.VISIBILITY_ALL, mesh86_cache.VISIBILITY_PIXEL):
        mesh86_cache.prove_constants_only([(mesh86_cache.VISIBILITY_PIXEL, dump)], {(0, 0, visibility)})
    try:
        mesh86_cache.prove_constants_only([(mesh86_cache.VISIBILITY_PIXEL, dump)], {(0, 0, mesh86_cache.VISIBILITY_MESH)})
        raise AssertionError('mesh-only root constants were accepted for a pixel cbuffer read')
    except ValueError as error:
        assert 'binds a resource outside the root constants' in str(error), error
    mesh86_cache.publish(work, key, ms, ps, heap_window=(4, 2), heap_dxc=dxc)
    ready = work / f'{key:016x}.mesh86.txt'
    correct = ready.read_bytes()
    assert correct.startswith(b'x2w-mesh86 3 ') and correct.endswith(b' heap-buffer 4 2 f32 constants-only\n'), correct
    # A profile-1 marker for the same stages is not a heap window, and a window without its read type is refused.
    for stale in (correct.replace(b'x2w-mesh86 3', b'x2w-mesh86 1', 1).replace(b' heap-buffer 4 2 f32 constants-only', b''),
                  correct.replace(b' heap-buffer 4 2 f32', b' heap-buffer 4 2')):
        ready.write_bytes(stale)
        if result := subprocess.run(cmd, env=environment).returncode:
            return result
    # A marker published before the constants-only proof: a wide root refuses it until it is republished, and a
    # root of constants only keeps drawing with it.
    legacy = correct.replace(b' constants-only\n', b'\n')
    ready.write_bytes(legacy)
    result = subprocess.run(cmd, env=environment if wide else dict(environment, X2W_MESH86_FIXTURE_READY='1'),
                            stderr=subprocess.PIPE, encoding='utf-8', errors='replace')
    sys.stderr.write(result.stderr)
    if result.returncode:
        return result.returncode
    if wide:
        assert 'wide heap root requires a constants-only heap-buffer window' in result.stderr, 'missing legacy refusal'
    ready.write_bytes(correct)
    result = subprocess.run(cmd, env=dict(environment, X2W_MESH86_FIXTURE_READY='1'), stderr=subprocess.PIPE,
                            encoding='utf-8', errors='replace')
    sys.stderr.write(result.stderr)
    if result.returncode:
        return result.returncode
    for row in ('slot86 heap window 4+2 bound',
                'slot86 heap window 4+2: 1 slot(s) bound as null, first: slot lacks a registered view',
                'slot86 heap window 4+2: 1 slot(s) bound as null, first: slot is not a typed buffer SRV',
                "slot86 heap window 4+2: 1 slot(s) bound as null, first: slot format does not match the window's read type"):
        assert row in result.stderr, f'missing log row: {row}'
    print('heap window: two typed buffers, swapped, empty, raw and uint slots matched; refusals without a window held; '
          + ('a pre-proof marker was refused' if wide else 'a pre-proof marker still drew'))
    return 0


def run_texture_map(dxc, fixture, backend, work):
    for suffix, stage in (('ms', 13), ('ps', 0)):
        (work / f'source.{suffix}.dxbc').write_bytes(source_envelope(stage))
    environment = dict(os.environ, X2W_MESH86_FIXTURE_DIR=str(work), X2W_SHADER_CACHE=str(work),
                       X2W_MESH86_FIXTURE_HEAP='1', X2W_MESH86_FIXTURE_TEXTURE_MAP='1')
    environment.pop('X2W_MESH86_FIXTURE_READY', None)
    cmd = [fixture, backend, 'mesh']
    if result := subprocess.run(cmd, env=environment).returncode:
        return result
    marker = require_request_part(work, result)
    key = int(marker.stem.removeprefix('req_'), 16)
    ms, ps, bad = (work / name for name in ('desktop.ms.cso', 'desktop.ps.cso', 'metadata.ms.cso'))
    source = HERE / 'startup_indirect_mesh_cache_texture1d.hlsl'
    subprocess.run([dxc, '-T', 'ms_6_6', '-E', 'texture_mesh', '-Fo', ms, source], check=True)
    subprocess.run([dxc, '-T', 'ps_6_6', '-E', 'texture_pixel', '-Fo', ps, source], check=True)
    subprocess.run([dxc, '-T', 'ms_6_6', '-E', 'texture_mesh', '-D', 'X2W_TEST_READ_METADATA=1',
                    '-Fo', bad, source], check=True)
    try:
        mesh86_cache.publish(work, key, bad, ps, texture_map_dxc=dxc)
    except ValueError as error:
        assert '16-byte record' in str(error) or 'metadata DWORDs' in str(error), error
    else:
        raise AssertionError('a Texture1D stage that reads metadata as a slot was published')
    mesh86_cache.publish(work, key, ms, ps, texture_map_dxc=dxc)
    environment['X2W_MESH86_FIXTURE_READY'] = '1'
    return subprocess.run(cmd, env=environment).returncode


if __name__ == '__main__':
    dxc, fixture, backend, *lease = sys.argv[1:]
    if lease == ['--constants-wide']:
        with tempfile.TemporaryDirectory(prefix='mesh86-constants-', dir=Path.cwd()) as directory:
            sys.exit(run(dxc, fixture, backend, Path(directory), False, constants_wide=True))
    if lease in (['--heap'], ['--heap', 'wide']):
        with tempfile.TemporaryDirectory(prefix='mesh86-heap-', dir=Path.cwd()) as directory:
            sys.exit(run_heap(dxc, fixture, backend, Path(directory), wide=len(lease) == 2))
    if lease == ['--texture-map']:
        with tempfile.TemporaryDirectory(prefix='mesh86-texture-map-', dir=Path.cwd()) as directory:
            sys.exit(run_texture_map(dxc, fixture, backend, Path(directory)))
    cases = ((False, None),) if lease else (
        (False, None), (True, None), (True, 'write'), (True, 'no-dsv'), (True, 'read-only'),
    )
    for depth_only, depth_pixel in cases:
        with tempfile.TemporaryDirectory(prefix='mesh86-', dir=Path.cwd()) as directory:
            result = run(dxc, fixture, backend, Path(directory), depth_only, Path(lease[0]) if lease else None,
                         lease[1] if len(lease) > 1 else None, depth_pixel)
            if result:
                sys.exit(result)
