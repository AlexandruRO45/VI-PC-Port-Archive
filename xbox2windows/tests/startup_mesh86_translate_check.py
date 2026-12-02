"""A pending slot 86 request becomes a published profile and a desktop PSO.

The fixture writes the request through the runtime's normal slot 86 creation path.  The
``gfx2hlsl.py --pending`` scan then translates the source-built Xbox containers with
``compile_dxil`` and publishes the pair through ``mesh86_cache.publish``.  A second fixture
run must create the desktop PSO from that profile.  Two negative controls keep the
publisher's named refusals: a request whose file name disagrees with its bytes, and a root
that indexes the resource heap without a provable window.
"""

import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'tools' / 'startup'))

import mesh86_cache
import mesh86_translate
from native_direct_container_check import pack, patched_pixel, signature_rows, words
from native_direct_mesh_check import triangle


def program_header(container, stage):
    """Add the console DXIL program word the runtime's slot 86 recognizer reads."""
    data = bytearray(container)
    parts = struct.unpack_from('<I', data, 28)[0]
    for index in range(parts):
        offset = struct.unpack_from('<I', data, 32 + 4 * index)[0]
        if data[offset:offset + 4] == b'DXIL':
            struct.pack_into('<I', data, offset + 8, (stage << 16) | 0x65)
            return bytes(data)
    raise AssertionError('fixture container has no DXIL part')


def mesh_container():
    """One source-built triangle mesh container with a POS export and packed indices."""
    record = 112
    io = record + 84
    body = bytearray(io + 0x450)
    struct.pack_into('<Q', body, 0, 6)
    for offset in (8, 16, 24, 32, 40, 48, 96):
        struct.pack_into('<Q', body, offset, 0xDEADBEEFDEADBEEF)
    struct.pack_into('<Q', body, 72, record)
    struct.pack_into('<HHH', body, io + 0x448, 128, 3, 1)
    body[io + 0x44f] = 2  # D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
    struct.pack_into('<I', body, io + 0x188, 1)
    body[io + 0xc8:io + 0xce] = bytes((7, 1, 0, 0, 0, 0))
    outputs = signature_rows([(b'SV_Position', 1, 3, 0, 15)])
    code = words(*triangle())
    struct.pack_into('<QQ', body, record, len(body), len(code))
    return program_header(pack(body + code, ((b'OSG1', outputs),)), 13)


def run_fixture(fixture, backend, work, ready):
    environment = dict(os.environ, X2W_MESH86_FIXTURE_DIR=str(work), X2W_SHADER_CACHE=str(work),
                       X2W_MESH86_FIXTURE_CREATE_ONLY='1')
    for name in ('X2W_MESH86_FIXTURE_READY', 'X2W_NATIVE_MESH86', 'X2W_NATIVE_SHADERS',
                 'X2W_NATIVE_SHADERS_ONLY'):
        environment.pop(name, None)
    if ready:
        environment['X2W_MESH86_FIXTURE_READY'] = '1'
    result = subprocess.run([str(fixture), backend, 'mesh'], env=environment, capture_output=True,
                            text=True, timeout=120)
    output = result.stdout + result.stderr
    if result.returncode == 77:
        return 77, output
    if result.returncode:
        sys.stderr.write(output)
        return result.returncode, output
    return 0, output


def wait_for_marker(work):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        markers = list(work.glob('req_*.m86'))
        if markers:
            return markers
        time.sleep(0.05)
    return []


def run_scan(gfx2hlsl, compiler, sdk, work):
    environment = dict(os.environ, X2W_MESH86_COMPILER=str(compiler), X2W_MESH86_DXC=str(sdk),
                       X2W_TRANSLATE_JOBS='1')
    environment.pop('X2W_NATIVE_MESH86', None)
    result = subprocess.run([sys.executable, '-B', str(gfx2hlsl), '--pending', str(work), '-j', '1'],
                            env=environment, capture_output=True, text=True, timeout=180)
    if result.returncode:
        sys.stderr.write(result.stdout + result.stderr)
    return result


def request_files(work, key):
    return {suffix: work / f'req_{key:016x}{suffix}' for suffix in ('.m86', '.ps86', '.root', '.stream86')}


def main():
    if len(sys.argv) != 5:
        sys.exit('usage: startup_mesh86_translate_check.py COMPILE_DXIL DXC FIXTURE warp|hardware')
    compiler, dxc, fixture, backend = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    if not compiler.is_file() or not fixture.is_file():
        sys.exit('compile_dxil or fixture is missing')
    sdk = dxc.parent
    gfx2hlsl = HERE.parent / 'tools' / 'startup' / 'gfx2hlsl.py'
    with tempfile.TemporaryDirectory(prefix='mesh86-translate-', dir=Path.cwd()) as directory:
        work = Path(directory)
        (work / 'source.ms.dxbc').write_bytes(mesh_container())
        (work / 'source.ps.dxbc').write_bytes(program_header(patched_pixel(where=1), 0))
        code, output = run_fixture(fixture, backend, work, False)
        if code:
            return code
        markers = wait_for_marker(work)
        if len(markers) != 1:
            sys.exit(f'expected one pending slot 86 request, found {[path.name for path in markers]}')
        key = int(markers[0].stem[4:], 16)
        if f'slot86 mesh request {key:016x} pending' not in output:
            sys.exit(f'the first run did not report request {key:016x} pending:\n{output}')
        result = run_scan(gfx2hlsl, compiler, sdk, work)
        if result.returncode:
            return result.returncode
        ready = work / f'{key:016x}.mesh86.txt'
        if not ready.is_file() or not (work / f'{key:016x}.ms.cso').is_file() or not \
                (work / f'{key:016x}.ps.cso').is_file():
            sys.exit(f'{key:016x}: translation did not publish a complete desktop pair\n{result.stdout}{result.stderr}')
        marker = ready.read_text(encoding='ascii')
        if not marker.startswith('x2w-mesh86 4 '):
            sys.exit(f'{key:016x}: expected the root-constants proof marker, got {marker!r}')
        print(f'{key:016x}: pending request published {marker.strip()}')
        code, output = run_fixture(fixture, backend, work, True)
        if code:
            return code
        if f'x2w-render slot86 mesh {key:016x}: cached pipeline loaded' not in output:
            sys.exit(f'the second run did not load profile {key:016x}:\n{output}')
        print(f'{key:016x}: desktop PSO created from the published profile')

        # The published heap profile names the window the bridge derives from the desktop stages.
        heap_ms, heap_ps = work / 'heap.ms.cso', work / 'heap.ps.cso'
        subprocess.run([str(dxc), '-T', 'ms_6_5', '-E', 'mesh', '-Fo', str(heap_ms),
                        str(HERE / 'startup_indirect_mesh.hlsl')], check=True, capture_output=True)
        subprocess.run([str(dxc), '-T', 'ps_6_6', '-E', 'main', '-Fo', str(heap_ps),
                        str(HERE / 'startup_indirect_mesh_cache_heap.hlsl')], check=True, capture_output=True)
        dumps = [subprocess.check_output([str(dxc), '-dumpbin', str(stage)], text=True)
                 for stage in (heap_ms, heap_ps)]
        if mesh86_translate._heap_window(dumps) != (4, 2):
            sys.exit('heap-window derivation did not cover slots 4 and 5')
        print('heap-window derivation: slots 4+2')

        # A file name that disagrees with its bytes is a named refusal, not a publication.
        malformed = 0x1111111111111111
        for suffix, source in request_files(work, key).items():
            shutil.copyfile(source, work / f'req_{malformed:016x}{suffix}')
        result = run_scan(gfx2hlsl, compiler, sdk, work)
        fail = work / f'{malformed:016x}.fail'
        if result.returncode or not fail.is_file() or 'request key or source identity mismatch' not in \
                fail.read_text(encoding='utf-8'):
            sys.exit(f'malformed request did not keep its named refusal: {result.stdout}{result.stderr}')
        if (work / f'{malformed:016x}.mesh86.txt').exists():
            sys.exit('malformed request published a profile')
        print('malformed key: named refusal, no profile')

        # A resource-heap root with no provable heap read or Texture1D map stays unpublished.
        root_source = work / 'heap-root.hlsl'
        root_source.write_text('#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED),'
                               'RootConstants(num32BitConstants=2,b0)"\n', encoding='utf-8')
        heap_root = work / 'heap-root.bin'
        subprocess.run([str(dxc), '-T', 'rootsig_1_1', '-E', 'RS', '-Fo', str(heap_root), str(root_source)],
                       check=True, capture_output=True, text=True)
        original = request_files(work, key)
        ms, ps, stream = (original[suffix].read_bytes() for suffix in ('.m86', '.ps86', '.stream86'))
        unproved = mesh86_cache.request_key(ms, ps, heap_root.read_bytes(), stream)
        for suffix, data in (('.m86', ms), ('.ps86', ps), ('.root', heap_root.read_bytes()),
                             ('.stream86', stream)):
            (work / f'req_{unproved:016x}{suffix}').write_bytes(data)
        result = run_scan(gfx2hlsl, compiler, sdk, work)
        fail = work / f'{unproved:016x}.fail'
        if result.returncode or not fail.is_file():
            sys.exit(f'unproved heap root did not write a failure: {result.stdout}{result.stderr}')
        message = fail.read_text(encoding='utf-8')
        if 'resource-heap read' not in message and 'heap proof refused' not in message:
            sys.exit(f'unproved heap root kept an unexpected failure: {message}')
        if (work / f'{unproved:016x}.mesh86.txt').exists():
            sys.exit('unproved heap root published a profile')
        print('unproved heap root: named refusal, no profile')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
