"""Check native worker promotion and unlocked loading of published compute programs."""

from pathlib import Path
import subprocess
import sys
import tempfile
import time

from startup_compute_dispatch_check import C, dispatch, lines, prepare_case
from startup_compute_dispatch_native_check import CAPABILITY_REFUSALS, LOAD_X8, LOADS_X4
from startup_compute_live_retry_check import words


MARKER = 0x51A7C0DE
MISSING = 'Dispatch(3, 2, 2) refused: no translation'
TRANSLATED = 'Dispatch(3, 2, 2) translated:'


def publish_fallback(cache, key, dxc_dir):
    # This published shader writes a distinct value, so the readback identifies which PSO ran.
    hlsl = cache / f'{key}.cs.hlsl'
    hlsl.write_text(f'''RWByteAddressBuffer output_buffer : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    if (all(id == 0)) output_buffer.Store(0, 0x{MARKER:08x}u);
}}
''', encoding='ascii')
    subprocess.run([dxc_dir / 'dxc.exe', '-T', 'cs_6_0', '-E', 'main', '-Fo', cache / f'{key}.cs.cso', hlsl],
                   check=True, timeout=30)
    (cache / f'{key}.txt').write_text('x2w-manifest 2\nstage cs\nud 0\nuav 0 table 1 32\n', encoding='ascii')


def prepare_program(directory, consumer, adapter):
    cache, env = prepare_case(directory, adapter)
    for name in ('X2W_NATIVE_SHADERS', 'X2W_TEST_NATIVE_COMPUTE_WAIT', 'X2W_TEST_NATIVE_COMPUTE_DELAY_MS'):
        env.pop(name, None)
    env['X2W_NATIVE_SHADERS_ONLY'] = '0'
    program = directory / 'program'
    guest = program.read_bytes()
    assert guest.count(LOAD_X8) == 1
    program.write_bytes(guest.replace(LOAD_X8, LOADS_X4))

    dispatch(directory, consumer, env, 'dispatch-none', probe=True)
    request, = cache.glob('req_*.c67')
    return cache, env, program, request.stem.removeprefix('req_')


def run(directory, consumer, dxc_dir, adapter, published, native_only=False):
    cache, env, program, key = prepare_program(directory, consumer, adapter)
    if published:
        publish_fallback(cache, key, dxc_dir)
    allow_fallback = published and not native_only
    env['X2W_NATIVE_SHADERS_ONLY'] = str(int(native_only))

    output = directory / 'out.bin'
    output.unlink()
    pending = [C.SENTINEL] * C.WORDS
    if allow_fallback:
        pending[0] = MARKER
    expected = C.expected('A')
    assert pending != expected
    args = [consumer, directory / 'vertex', directory / 'pixel', directory / 'root', 'slot67',
            program, directory / 'data', directory / 'state', 'dispatch-native-worker']
    stdout, stderr = directory / 'stdout', directory / 'stderr'
    with stdout.open('wb') as out, stderr.open('wb') as err, subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=out, stderr=err,
            env=dict(env, X2W_NATIVE_SHADERS=str(dxc_dir), X2W_TEST_DISPATCH_OUT=str(output))) as process:
        try:
            deadline = time.monotonic() + 20
            while 'first slot 67 Dispatch fenced' not in stdout.read_text():
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise AssertionError(f'first Dispatch did not fence while native was pending\n{stderr.read_text()[-3000:]}')
                time.sleep(0.025)
            log = stderr.read_text()
            assert f'compute pipeline {key} translated natively' not in log, log[-3000:]
            assert log.count(MISSING) == int(not allow_fallback) and log.count(TRANSLATED) == int(allow_fallback), log[-3000:]
            census = f'compute census key {key}: 1 dispatches, {int(allow_fallback)} translated, first refusal: '
            assert census + ('none' if allow_fallback else 'no translation') in log, log[-3000:]
            if not allow_fallback:
                assert 'compute census reason "no translation": 1 keys, 1 dispatches' in log, log[-3000:]
            assert words(output) == pending, f'pending Dispatch used the wrong program (published={published})'
            output.unlink()
            process.communicate(input=b'\n', timeout=45)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    log = stderr.read_text()
    assert process.returncode == 0, log[-3000:]
    capability_refusal = any(reason in log for reason in CAPABILITY_REFUSALS)
    assert log.count(f'compute pipeline {key} translated natively') == int(not capability_refusal), log[-3000:]
    final_translated = int(allow_fallback) + int(allow_fallback or not capability_refusal)
    assert log.count(TRANSLATED) == final_translated and log.count(MISSING) == 2 - final_translated, log[-3000:]
    assert f'compute census key {key}: 2 dispatches, {final_translated} translated' in log, log[-3000:]
    assert words(output) == (pending if capability_refusal else expected), 'second Dispatch used the wrong program'
    errors = [line for line in log.splitlines() if 'x2w-d3d12-debug ' in line and (' sev=0 ' in line or ' sev=1 ' in line)]
    assert not errors, errors
    print(f'{key}: both fenced readbacks and the per-key Dispatch census match '
          f'(published={published}, native_only={native_only})')
    return capability_refusal


def check_published_lock(directory, consumer, dxc_dir, adapter):
    cache, env, _, key = prepare_program(directory, consumer, adapter)
    publish_fallback(cache, key, dxc_dir)
    got, result = dispatch(directory, consumer, env, 'dispatch-published-lock')
    census = lines(result, f'compute census key {key}:')
    assert len(census) == 2, result.stderr[-3000:]
    assert '1 dispatches, 0 translated, first refusal: none' in census[0], census
    assert '1 dispatches, 1 translated, first refusal: none' in census[1], census
    assert got == [MARKER] + [C.SENTINEL] * (C.WORDS - 1), result.stderr[-3000:]
    print(f'{key}: the census acquired draw_lock during published load and the fallback wrote its marker')


def debug_errors(log):
    return [line for line in log.splitlines() if 'x2w-d3d12-debug ' in line and (' sev=0 ' in line or ' sev=1 ' in line)]


def check_published_native(directory, consumer, dxc_dir, adapter):
    # The native worker publishes while the published load is paused, so the loaded candidate must be discarded.
    cache, env, _, key = prepare_program(directory, consumer, adapter)
    publish_fallback(cache, key, dxc_dir)
    got, result = dispatch(directory, consumer, dict(env, X2W_NATIVE_SHADERS=str(dxc_dir)), 'dispatch-published-native')
    log = result.stderr
    fallback = [MARKER] + [C.SENTINEL] * (C.WORDS - 1)
    if any(reason in log for reason in CAPABILITY_REFUSALS):
        assert got == fallback, log[-3000:]
        print('Native completion requires shader model 6.6 and wave32. The published fallback was checked.')
        return True
    assert log.count(f'compute pipeline {key} translated natively') == 1, log[-3000:]
    assert f'compute pipeline {key} translated:' not in log, f'the published candidate replaced the native program\n{log[-3000:]}'
    assert f'compute pipeline {key} not translated:' not in log, log[-3000:]
    assert log.count(TRANSLATED) == 1 and MISSING not in log, log[-3000:]
    assert f'compute census key {key}: 1 dispatches, 1 translated, first refusal: none' in log, log[-3000:]
    assert got == C.expected('A'), 'the Dispatch did not record the native program' + (
        ' (it recorded the published one)' if got == fallback else '')
    assert not debug_errors(log), debug_errors(log)
    print(f'{key}: native completion during the published load kept the native program')
    return False


def check_published_concurrent(directory, consumer, dxc_dir, adapter):
    # A second Dispatch of the key during the paused load waits for it, then records the same program.
    cache, env, _, key = prepare_program(directory, consumer, adapter)
    publish_fallback(cache, key, dxc_dir)
    second_output = directory / 'out2.bin'
    got, result = dispatch(directory, consumer, dict(env, X2W_TEST_DISPATCH_OUT2=str(second_output)),
                           'dispatch-published-concurrent')
    log = result.stderr
    assert 'second published load entered: no' in result.stdout, f'the second Dispatch started its own load\n{log[-3000:]}'
    assert log.count(f'compute pipeline {key} translated:') == 1, f'the key was not loaded exactly once\n{log[-3000:]}'
    assert f'compute pipeline {key} not translated:' not in log, log[-3000:]
    assert log.count(TRANSLATED) == 2 and MISSING not in log, log[-3000:]
    census = lines(result, f'compute census key {key}:')
    assert len(census) == 3, log[-3000:]
    # The first census runs before the load is released: both Dispatch calls are counted and neither is recorded.
    assert '2 dispatches, 0 translated, first refusal: none' in census[0], census
    assert any('2 dispatches, 2 translated, first refusal: none' in line for line in census[1:]), census
    fallback = [MARKER] + [C.SENTINEL] * (C.WORDS - 1)
    assert got == fallback, 'the first Dispatch did not record the published program'
    assert words(second_output) == fallback, 'the second Dispatch did not record the published program'
    assert not debug_errors(log), debug_errors(log)
    print(f'{key}: two Dispatch calls during one published load loaded it once and both wrote the marker')


CHECKS = {
    '--published-lock': check_published_lock,
    '--published-native': check_published_native,
    '--published-concurrent': check_published_concurrent,
}


if __name__ == '__main__':
    args = sys.argv[1:]
    check = CHECKS.get(args[-1]) if args else None
    if check:
        args.pop()
    if len(args) != 3 or args[2] not in ('warp', 'hardware'):
        sys.exit('usage: startup_compute_native_transition_check.py <consumer> <DXC directory> <warp|hardware> '
                 '[--published-lock|--published-native|--published-concurrent]')
    consumer, dxc_dir, adapter = args[0], Path(args[1]), args[2]
    if check:
        with tempfile.TemporaryDirectory() as temporary:
            skipped = check(Path(temporary), consumer, dxc_dir, adapter)
        sys.exit(77 if skipped else 0)
    skipped = False
    for published, native_only in ((True, False), (False, False), (True, True)):
        with tempfile.TemporaryDirectory() as temporary:
            skipped |= run(Path(temporary), consumer, dxc_dir, adapter, published, native_only)
    if skipped:
        print('Native completion requires shader model 6.6 and wave32. All pending paths were checked.')
        sys.exit(77)
