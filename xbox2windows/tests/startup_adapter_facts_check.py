"""The adapter-facts line of the D3D12 stand-in (#3676 d).

  startup_adapter_facts_check.py <startup_descriptor_increment.exe> <warp|hardware>

Runs the descriptor-increment fixture, which creates its device through D3D12XboxCreateDevice with a parameter
block under X2W_D3D12_PERMISSIVE=1 (the runtime's path), and checks its log:

- exactly one `x2w-d3d12 adapter facts:` line, after the device-create line;
- uma, cache_coherent_uma and existing_heaps are 0 or 1, the budgets are non-negative and the LUID is printed;
- on WARP, existing_heaps is 1.

A hardware run passes the fixture's skip (77) through.
"""
import os
import re
import subprocess
import sys

FACTS = re.compile(r'^x2w-d3d12 adapter facts: uma=(-?\d+) cache_coherent_uma=(-?\d+) existing_heaps=(-?\d+) '
                   r'local=(-?\d+) nonlocal=(-?\d+) luid=([0-9a-f]{8}):([0-9a-f]{8})$')
CREATE = 'x2w-d3d12 D3D12XboxCreateDevice adapter='


def main(exe, backend):
    env = dict(os.environ, X2W_D3D12_PERMISSIVE='1', X2W_D3D12_DEBUG='0')
    run = subprocess.run([exe, backend], capture_output=True, text=True, env=env, timeout=60)
    if run.returncode == 77:
        print('no physical adapter: skip')
        return 77
    lines = (run.stderr + run.stdout).splitlines()
    assert run.returncode == 0, (run.returncode, lines[-10:])
    facts = [k for k, line in enumerate(lines) if line.startswith('x2w-d3d12 adapter facts:')]
    creates = [k for k, line in enumerate(lines) if line.startswith(CREATE)]
    assert len(facts) == 1, ('expected one adapter-facts line', [lines[k] for k in facts])
    assert creates and creates[0] < facts[0], ('the facts line must follow the device create', creates, facts)
    match = FACTS.match(lines[facts[0]])
    assert match, lines[facts[0]]
    uma, coherent, heaps, local, non_local = (int(match.group(k)) for k in range(1, 6))
    assert {uma, coherent, heaps} <= {0, 1}, lines[facts[0]]
    assert local >= 0 and non_local >= 0, lines[facts[0]]
    if backend == 'warp':
        assert heaps == 1, ('WARP supports existing heaps', lines[facts[0]])
    print(f'{backend}: {lines[facts[0]]}')
    return 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
