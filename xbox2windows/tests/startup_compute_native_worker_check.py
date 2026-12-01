"""A Dispatch does not wait for the in-process compute translation (#3451).

usage: startup_compute_native_worker_check.py <startup_stream_consumer> <DXC directory> <warp|hardware> [--control]

The program and table are those of step 1 of startup_compute_dispatch_native_check.py (dispatch-records32, which
the C++ compiler translates). X2W_TEST_NATIVE_COMPUTE_DELAY_MS makes the worker sleep 4 s before it translates.
  (a) the consumer process, which records one Dispatch and exits, finishes before that delay has passed;
  (b) that Dispatch is refused with "no translation" and every output word keeps the sentinel, and no native
      translation is logged before the process ends.
--control adds X2W_TEST_NATIVE_COMPUTE_WAIT=1, which makes the Dispatch wait for the worker as a title thread did
before #3451; (a) must then fail.
"""
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import startup_gfx2hlsl_compute_check as C
from startup_compute_dispatch_check import dispatch, lines, prepare_case
from startup_compute_dispatch_native_check import LOAD_X8, LOADS_X4

DELAY_MS = 4000


def main(consumer, dxc_dir, adapter, control):
    failures = 0

    def check(ok, what):
        nonlocal failures
        print(f'{"ok" if ok else "FAIL"}: {what}')
        failures += not ok

    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        _, env = prepare_case(directory, adapter)
        env.update(X2W_NATIVE_SHADERS=dxc_dir, X2W_TEST_NATIVE_COMPUTE_DELAY_MS=str(DELAY_MS))
        env.pop('X2W_TEST_NATIVE_COMPUTE_WAIT', None)
        if control:
            env['X2W_TEST_NATIVE_COMPUTE_WAIT'] = '1'
        case_a = (directory / 'program').read_bytes()
        assert case_a.count(LOAD_X8) == 1
        (directory / 'program').write_bytes(case_a.replace(LOAD_X8, LOADS_X4))
        started = time.monotonic()
        got, result = dispatch(directory, consumer, env, 'dispatch-records32')
        elapsed_ms = (time.monotonic() - started) * 1000
        print(f'consumer finished after {elapsed_ms:.0f} ms (translation delay {DELAY_MS} ms)')
        check(elapsed_ms < DELAY_MS, '(a) the Dispatch returned before the slow translation')
        check(got == [C.SENTINEL] * C.WORDS and len(lines(result, 'Dispatch(3, 2, 2) refused: no translation')) == 1
              and not lines(result, 'translated natively'),
              '(b) the Dispatch stayed untranslated and left every word untouched')
        if failures:
            print(result.stderr[-3000:])
    print(f'startup_compute_native_worker_check: {failures} failed')
    return 1 if failures else 0


if __name__ == '__main__':
    arguments = sys.argv[1:]
    control = '--control' in arguments
    if control:
        arguments.remove('--control')
    if len(arguments) != 3 or arguments[2] not in ('warp', 'hardware'):
        sys.exit(__doc__)
    sys.exit(main(*arguments, control))
