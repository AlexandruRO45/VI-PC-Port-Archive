"""A PS-less slot 86 request publishes and binds a proved root SRV.

The fixture creates a mesh-only pipeline whose root is one mesh-visible root
SRV.  The translation bridge publishes profile 6 from the mesh stage alone;
the second run must create the desktop PSO and read the SRV word to write depth
0.5.  A missing or unproved SRV keeps the marker absent.
"""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools' / 'startup'))

import mesh86_cache
from startup_indirect_mesh_cache_check import source_envelope


def run_fixture(fixture, backend, work, ready, direct=False):
    environment = dict(os.environ, X2W_MESH86_FIXTURE_DIR=str(work), X2W_SHADER_CACHE=str(work),
                       X2W_MESH86_FIXTURE_DEPTH='1', X2W_MESH86_FIXTURE_PSLESS_SRV='1')
    for name in ('X2W_MESH86_FIXTURE_READY', 'X2W_NATIVE_MESH86', 'X2W_NATIVE_SHADERS',
                 'X2W_NATIVE_SHADERS_ONLY', 'X2W_MESH86_FIXTURE_DEPTH_PIXEL',
                 'X2W_MESH86_FIXTURE_PSLESS_DIRECT_DISPATCH'):
        environment.pop(name, None)
    if direct:
        environment['X2W_MESH86_FIXTURE_PSLESS_DIRECT_DISPATCH'] = '1'
    if ready:
        environment['X2W_MESH86_FIXTURE_READY'] = '1'
    else:
        environment['X2W_MESH86_FIXTURE_CREATE_ONLY'] = '1'
    result = subprocess.run([str(fixture), backend, 'mesh'], env=environment, capture_output=True,
                            text=True, errors='replace', timeout=120)
    return result.returncode, result.stdout + result.stderr


def depth_word(output):
    """The depth word the fixture reported, or None when it reported none."""
    words = output.split()
    for index in range(1, len(words)):
        if words[index - 1] == 'depth' and words[index].startswith('0x'):
            return int(words[index], 16)
    return None


def wait_for_marker(work):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        markers = list(work.glob('req_*.m86'))
        if markers:
            return markers
        time.sleep(0.05)
    return []


def check_positive(key, backend, code, output, route):
    if code == 77:
        return 77
    if code:
        sys.exit(output)
    if f'x2w-render slot86 mesh {key:016x}: cached pipeline loaded' not in output:
        sys.exit(f'the {route} run did not load the PS-less profile:\n{output}')
    fallback = 'WARP depth-only profile uses the empty pixel-stage fallback' in output
    if backend == 'warp' and not fallback:
        sys.exit(f'the WARP {route} run did not use the empty pixel-stage fallback:\n{output}')
    if backend == 'hardware' and fallback:
        sys.exit(f'the hardware {route} run used the WARP pixel-stage fallback:\n{output}')
    depth = depth_word(output)
    if depth not in (0x7fff, 0x8000):
        sys.exit(f'the PS-less mesh did not read its root SRV into depth 0.5 during {route}:\n{output}')
    print(f'{key:016x}: {route} desktop PSO created and root SRV word wrote depth 0x{depth:04x}')
    return 0


def main():
    if len(sys.argv) != 4:
        sys.exit('usage: startup_mesh86_psless_check.py DXC FIXTURE warp|hardware')
    dxc, fixture, backend = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    if not dxc.is_file() or not fixture.is_file():
        sys.exit('DXC or fixture is missing')
    with tempfile.TemporaryDirectory(prefix='mesh86-psless-', dir=Path.cwd()) as directory:
        work = Path(directory)
        (work / 'source.ms.dxbc').write_bytes(source_envelope(13))
        (work / 'source.ps.dxbc').write_bytes(source_envelope(0))
        code, output = run_fixture(fixture, backend, work, False)
        if code == 77:
            return 77
        if code:
            sys.exit(output)
        markers = wait_for_marker(work)
        if len(markers) != 1:
            sys.exit(f'expected one pending slot 86 request, found {[path.name for path in markers]}')
        key = int(markers[0].stem[4:], 16)
        if f'slot86 mesh request {key:016x} pending' not in output:
            sys.exit(f'the first run did not report request {key:016x} pending:\n{output}')

        mesh = work / 'desktop.ms.cso'
        subprocess.run([str(dxc), '-T', 'ms_6_5', '-E', 'mesh', '-Fo', str(mesh),
                        str(HERE / 'startup_indirect_mesh_psless_srv.hlsl')], check=True, capture_output=True)
        plan = {'constants': [], 'views': [{'shader_register': 0, 'root_parameter': 0, 'byte_offset': 0,
                                            'required_bytes': 4, 'kind': 0, 'image_dimension': 1}]}

        # The proof is required: constants-only and a partial SRV plan both stay unpublished.
        try:
            mesh86_cache.publish(work, key, mesh, None, constants_dxc=dxc)
        except ValueError as error:
            assert 'outside the root constants' in str(error), error
        else:
            sys.exit('a PS-less mesh SRV published through the constants-only proof')
        for bad in ({'constants': [], 'views': []},
                    {'constants': [], 'views': [dict(plan['views'][0], root_parameter=1)]},
                    {'constants': [], 'views': [dict(plan['views'][0], byte_offset=1)]}):
            try:
                mesh86_cache.publish(work, key, mesh, None, mesh_srv_dxc=dxc, mesh_srv_plan=bad)
            except (ValueError, IndexError):
                pass
            else:
                sys.exit(f'a bad PS-less SRV plan was published: {bad}')
        if (work / f'{key:016x}.mesh86.txt').exists():
            sys.exit('a refused PS-less SRV plan left a marker')

        # A pixel stage stays on the existing profiles.
        pixel = work / 'desktop.ps.cso'
        subprocess.run([str(dxc), '-T', 'ps_6_0', '-E', 'pixel', '-Fo', str(pixel),
                        str(HERE / 'xmem_mesh_root_srv.hlsl')], check=True, capture_output=True)
        try:
            mesh86_cache.publish(work, key, mesh, pixel, mesh_srv_dxc=dxc, mesh_srv_plan=plan)
        except ValueError as error:
            assert 'has no pixel stage' in str(error), error
        else:
            sys.exit('the PS-less profile accepted a pixel stage')

        mesh86_cache.publish(work, key, mesh, None, mesh_srv_dxc=dxc, mesh_srv_plan=plan)
        ready = work / f'{key:016x}.mesh86.txt'
        marker = ready.read_text(encoding='ascii')
        if not marker.startswith('x2w-mesh86 6 ') or 'srv 0 0 0 4 0 1' not in marker:
            sys.exit(f'unexpected PS-less marker: {marker!r}')
        print(f'{key:016x}: PS-less request published {marker.strip()}')

        code, output = run_fixture(fixture, backend, work, True)
        # D16_UNORM maps 0.5 to 32767.5, which adapters encode as either of the adjacent words 0x7fff
        # and 0x8000. WARP additionally needs the runtime's empty pixel-stage fallback.
        result = check_positive(key, backend, code, output, 'ExecuteIndirect')
        if result == 77:
            return 77
        code, output = run_fixture(fixture, backend, work, True, direct=True)
        result = check_positive(key, backend, code, output, 'direct DispatchMesh')
        if result == 77:
            return 77
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
