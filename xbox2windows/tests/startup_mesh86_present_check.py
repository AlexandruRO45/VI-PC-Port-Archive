"""Issue #3641: one source-built Mesh86 draw through the target and the presented frame.

Publishes the constants-only slot 86 request of tests/startup_indirect_mesh.hlsl, then runs
startup_indirect_draw_indexed <backend> mesh86-present in three cases:

  draw     one DispatchMesh record with groups (1,1,1) paints the left half of the target red.
           The target is read back before composition and again after the window's plane
           composite; both rows must show the same pixels. With X2W_MESH86_PRESENT_TRACE=1 the
           runtime's record, close and submit rows must name one list pointer, one recording id,
           the published mesh key and groups 1,1,1. The same case with the switch off must print
           no correlation row and keep the same readbacks.
  skip     the same frame without its ExecuteIndirect call: no row, both frames keep the clear
           colour. This is the skipped-draw control.
  refused  the sampled draw's root SRV shape (a 128-byte window with no mapped backing). The
           constants-only profile refuses the root before any record or submission; the exact
           first refusal is printed and both frames stay clear.

A passing run supports the behavior under test; it does not establish full-game startup.
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'tools' / 'startup'))
import mesh86_cache
from startup_indirect_mesh_cache_check import source_envelope

PREFIX = re.compile(r'x2w-mesh86-present (\w+) (.*)')


def rows(text):
    """The correlation rows of one run, keyed by stage."""
    found = []
    for line in text.splitlines():
        match = PREFIX.fullmatch(line)
        if match:
            fields = dict(re.findall(r'([a-z0-9_]+)=([^ ]+)', match.group(2)))
            found.append((match.group(1), fields))
    return found


def fields_of(text, prefix):
    for line in text.splitlines():
        if line.startswith(prefix):
            return line
    raise AssertionError(f'missing line {prefix!r}')


def run_fixture(fixture, backend, work, base_environment, mode, ready, key=None, trace=False):
    environment = dict(base_environment)
    environment['X2W_MESH86_FIXTURE_DIR'] = str(work)
    environment['X2W_SHADER_CACHE'] = str(work)
    # The request publisher is asynchronous on main; this fixture needs the marker before it
    # publishes the matching profile and launches the second process.
    environment['X2W_SYNC_MESH_REQUESTS'] = '1'
    environment['X2W_TEST_MESH86_PRESENT'] = mode
    environment.pop('X2W_MESH86_FIXTURE_READY', None)
    environment.pop('X2W_TEST_MESH86_PRESENT_KEY', None)
    environment.pop('X2W_MESH86_PRESENT_TRACE', None)
    if ready:
        environment['X2W_MESH86_FIXTURE_READY'] = '1'
    if key is not None:
        environment['X2W_TEST_MESH86_PRESENT_KEY'] = f'{key:016x}'
    if trace:
        environment['X2W_MESH86_PRESENT_TRACE'] = '1'
    result = subprocess.run([fixture, backend, 'mesh86-present'], env=environment,
                            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=120)
    if result.stdout:
        sys.stdout.write(result.stdout)
    if result.stderr:
        sys.stderr.write(result.stderr)
    return result


def publish_stages(dxc, work, key, constants_only):
    source_ms, source_ps, root, stream = mesh86_cache.load_request(work, key)
    assert source_ms == source_envelope(13), 'mesh stage request bytes changed'
    assert source_ps == source_envelope(0), 'pixel stage request bytes changed'
    assert root.startswith(b'DXBC') and stream[:16] == bytes(16), 'request enumerates title bytes'
    source = HERE / 'startup_indirect_mesh.hlsl'
    ms = work / 'desktop.ms.cso'
    ps = work / 'desktop.ps.cso'
    subprocess.run([dxc, '-T', 'ms_6_5', '-E', 'mesh', '-Fo', ms, source], check=True)
    subprocess.run([dxc, '-T', 'ps_6_0', '-E', 'pixel', '-Fo', ps, source], check=True)
    # The draw profile is proven to read only its root constants. The refused profile is published
    # without a proof so the runtime, not the driver, reports the first binding refusal.
    mesh86_cache.publish(work, key, ms, ps, constants_dxc=dxc if constants_only else None)
    marker = work / f'{key:016x}.mesh86.txt'
    manifest = marker.read_text(encoding='ascii')
    assert manifest.startswith('x2w-mesh86 4 ' if constants_only else 'x2w-mesh86 1 '), manifest
    return manifest


def check_draw(fixture, backend, work, environment, key):
    for trace in (True, False):
        label = 'trace on' if trace else 'trace off'
        result = run_fixture(fixture, backend, work, environment, 'draw', True, key, trace)
        assert result.returncode == 0, f'draw case ({label}) exited {result.returncode}'
        fields_of(result.stdout, f'mesh86 present profile=draw mesh86={key:016x} native_pso=1 ready=1')
        target = fields_of(result.stdout, f'x2w-mesh86-present target mode=draw mesh86={key:016x} before-composition draw=1')
        assert 'pixel=ff0000ff,ff000000' in target, target
        assert 'painted=4' in target, target
        presented = fields_of(result.stdout, f'x2w-mesh86-present presented mode=draw mesh86={key:016x} draw=1')
        assert 'pixel=ff0000ff,ff000000' in presented, presented
        assert 'painted=4' in presented, presented
        fields_of(result.stdout, 'mesh86 present draw: target ff0000ff presented ff0000ff')
        correlation = rows(result.stderr)
        if not trace:
            assert not correlation, f'trace-off run printed correlation rows: {correlation!r}'
            print(f'draw {label}: target and presented left halves are ff0000ff, no correlation row')
            continue
        stages = dict(correlation)
        assert list(stages) == ['record', 'close', 'submit'], correlation
        record = stages['record']
        assert record['mesh86'] == f'{key:016x}', record
        assert record['groups'] == '1,1,1' and record['groups_known'] == '1', record
        assert record['targets'] == '3' and record['format'] == '28', record
        assert record['guest_pso'] != '0x0000000000000000' and record['pso'] != '0x0000000000000000', record
        for stage in ('close', 'submit'):
            assert stages[stage]['list'] == record['list'], (stage, stages[stage], record)
            assert stages[stage]['recording'] == record['recording'], (stage, stages[stage], record)
        assert stages['close']['hr'] == '0x00000000', stages['close']
        assert stages['submit']['queue'] != '0x0000000000000000', stages['submit']
        print(f'draw {label}: target and presented left halves are ff0000ff; record, close and submit '
              f'share list {record["list"]} recording {record["recording"]} mesh86 {record["mesh86"]} groups 1,1,1')


def check_skip(fixture, backend, work, environment, key):
    result = run_fixture(fixture, backend, work, environment, 'skip', True, key, True)
    assert result.returncode == 0, f'skip case exited {result.returncode}'
    target = fields_of(result.stdout, f'x2w-mesh86-present target mode=skip mesh86={key:016x} before-composition draw=0')
    assert 'pixel=ff000000,ff000000' in target and 'painted=0' in target, target
    presented = fields_of(result.stdout, f'x2w-mesh86-present presented mode=skip mesh86={key:016x} draw=0')
    assert 'pixel=ff000000,ff000000' in presented and 'painted=0' in presented, presented
    fields_of(result.stdout, 'mesh86 present skip: target ff000000 presented ff000000')
    correlation = rows(result.stderr)
    assert not correlation, f'skipped-draw control printed correlation rows: {correlation!r}'
    print('skip: both frames keep the clear colour, no correlation row')


def check_refused(fixture, backend, work, environment, dxc, key):
    first = run_fixture(fixture, backend, work, environment, 'refused', False, None, False)
    assert first.returncode == 0, f'refused request pass exited {first.returncode}'
    markers = [marker for marker in work.glob('req_*.m86') if marker.stem != f'req_{key:016x}']
    assert len(markers) == 1, markers
    refused_key = int(markers[0].stem.removeprefix('req_'), 16)
    manifest = publish_stages(dxc, work, refused_key, constants_only=False)
    print(f'refused profile {refused_key:016x} published without a proof: {manifest.strip()}')
    result = run_fixture(fixture, backend, work, environment, 'refused', True, None, True)
    assert result.returncode == 0, f'refused case exited {result.returncode}'
    profile = fields_of(result.stdout, 'mesh86 present profile=refused')
    assert 'native_pso=0' in profile, profile
    target = fields_of(result.stdout, 'x2w-mesh86-present target mode=refused')
    assert 'pixel=ff000000,ff000000' in target and 'painted=0' in target, target
    presented = fields_of(result.stdout, 'x2w-mesh86-present presented mode=refused')
    assert 'pixel=ff000000,ff000000' in presented and 'painted=0' in presented, presented
    refusal = [line for line in result.stderr.splitlines() if 'root bindings outside supported profile' in line]
    assert refusal, 'the refused root SRV shape printed no first refusal'
    correlation = rows(result.stderr)
    assert not correlation, f'refused draw printed correlation rows: {correlation!r}'
    print(f'refused: {refusal[0].split("x2w-render ", 1)[-1]}')


def main(dxc, fixture, backend):
    with tempfile.TemporaryDirectory(prefix='mesh86-present-') as directory:
        work = Path(directory)
        (work / 'source.ms.dxbc').write_bytes(source_envelope(13))
        (work / 'source.ps.dxbc').write_bytes(source_envelope(0))
        environment = dict(os.environ)
        environment['X2W_NATIVE_SHADERS'] = str(Path(dxc).parent)
        first = run_fixture(fixture, backend, work, environment, 'draw', False)
        assert first.returncode == 0, f'request pass exited {first.returncode}'
        markers = list(work.glob('req_*.m86'))
        assert len(markers) == 1, markers
        key = int(markers[0].stem.removeprefix('req_'), 16)
        manifest = publish_stages(dxc, work, key, constants_only=True)
        print(f'published {manifest.strip()}')
        check_draw(fixture, backend, work, environment, key)
        check_skip(fixture, backend, work, environment, key)
        check_refused(fixture, backend, work, environment, dxc, key)
    print('mesh86 present: draw, skipped-draw control and first refusal passed')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        print('usage: startup_mesh86_present_check.py <dxc> <fixture> <warp|hardware>', file=sys.stderr)
        raise SystemExit(2)
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
