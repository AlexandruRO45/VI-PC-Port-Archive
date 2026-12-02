"""Check the DXIL shader flag, 16-UAV runtime manifest limit, and 16-UAV Dispatch readback (#3224).

DXC sets flag 0x8000 when a module declares more than 8 UAV slots, and the validator
refuses a module whose declared flags differ ("Flags must match usage"). Each program
stores to N buffer descriptors read from one table, so the module declares N UAVs.
- controls:
  - Container path: 8 UAVs compiles without the flag; 9, 16 and 17 compile with it.
  - Request manifest path: 8, 9 and 16 UAVs publish `<key>.txt` with `uav 0`..`uav N-1`
    and `<key>.cs.cso`; 17 UAVs is refused with `more than 16 UAVs`.
- dispatch:
  - Executes a 16-UAV shader (`u0`..`u15`, each lane storing `0x100*(k+1) + lane` to slot `k`)
    through `startup_stream_consumer` (`dispatch-uav16`) with output readback of all 16 * 32 words
    on both the published (disk-loaded) route and the in-process native route
    (`X2W_NATIVE_SHADERS_ONLY=1`).
  - On the published route, also verifies that a 65-DWORD manifest (`ud 32` + 16 atomic UAVs) is
    refused by the runtime manifest reader with `root signature exceeds 64 DWORDs`.

usage:
  native_uav_slots_check.py controls <compile_dxil> <sdk>
  native_uav_slots_check.py dispatch <compile_dxil> <startup_stream_consumer> <sdk> <warp|hardware> [native]
"""
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from native_direct_container_check import compute, words
from native_dpp_mirror_check import vop2
from startup_compute_dispatch_check import lines, prepare_case
from startup_compute_dispatch_native_check import CAPABILITY_REFUSALS
from startup_compute_translate_check import state_a, write_request
from startup_gfx2hlsl_compute_check import SENTINEL, USER7, root_blob

UAVS = 16
LANES = 32
TOTAL_WORDS = UAVS * LANES
STATE = state_a((LANES, 1, 1), USER7)
PUBLISHED_CAPABILITY_REFUSALS = (
    'pipeline creation failed (adapter has no 32-lane waves)',
    'pipeline creation failed (adapter shader model below 6.6)',
)


def program(uavs):
    code = [0xBEFE03C1, 0xBE810380]  # s_mov_b32 exec_lo, -1; s_mov_b32 s1, 0
    for k in range(uavs):
        # s_load_dwordx4 s[4+4k:7+4k], s[0:1], 32*k (table entries are 32-byte aligned)
        code += [0xF4080000 | (4 + 4 * k) << 6, 0xFA000000 | 32 * k]
    code += [
        0xBF8CC07F,                      # s_waitcnt lgkmcnt(0)
        (26 << 25) | (5 << 17) | 130,    # v_lshlrev_b32 v5, 2, v0
    ]
    for k in range(uavs):
        # buffer_store_dword v0, v5, s[4+4k:7+4k], 0 offen
        code += [0xE0701000, 0x80000005 | (1 + k) << 16]
    code.append(0xBF810000)              # s_endpgm
    return compute(words(*code), table=True)


def request_program(uavs):
    # Table 1 base is in s6 (root_blob: param 0 = 2 constants s4..s5, param 1 = table s6).
    # Each lane writes 0x100*(k+1) + lane to UAV k at byte offset 4*lane.
    code = [0xBE940306, 0xBE950380]      # s_mov_b32 s20, s6; s_mov_b32 s21, 0
    for k in range(uavs):
        # s_load_dwordx4 s[24+4k:27+4k], s[20:21], 32*k (srsrc = 6 + k, up to 22 for 17 UAVs)
        code += [0xF408000A | (24 + 4 * k) << 6, 0xFA000000 | 32 * k]
    code += [
        0xBF8CC07F,                      # s_waitcnt lgkmcnt(0)
        (26 << 25) | (5 << 17) | 130,    # v_lshlrev_b32 v5, 2, v0
    ]
    for k in range(uavs):
        code += [
            vop2(0x25, 1, 255, 0), 0x100 * (k + 1),     # v_add_nc_u32 v1, 0x100*(k+1), v0
            0xE0701000, 0x80000105 | (6 + k) << 16,     # buffer_store_dword v1, v5, s[24+4k:27+4k], 0 offen
        ]
    code.append(0xBF810000)              # s_endpgm
    return words(*code)


def check_controls(cli, sdk):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for uavs in (8, 9, 16, 17):
            source = work / f'uav{uavs}.c67'
            source.write_bytes(program(uavs))
            shader = source.with_suffix('.cso')
            run = subprocess.run([cli, sdk, work / 'cache', 'gfx1013-container-cs', source, shader],
                                 capture_output=True, text=True, timeout=60)
            declared = len(re.findall(r'^u\d+ ', run.stdout, re.M))
            assert run.returncode == 0 and shader.is_file(), (uavs, run.stdout, run.stderr)
            assert declared == uavs, (uavs, declared, run.stdout)
            print(f'{uavs} UAVs: compiled and validated')

        # Runtime manifest publication: 8, 9 and 16 UAVs publish; 17 UAVs is refused.
        root = root_blob()
        for uavs in (8, 9, 16, 17):
            req_dir = work / f'req_{uavs}'
            req_dir.mkdir()
            key = f'{write_request(req_dir, request_program(uavs), STATE, root=root):016x}'
            run = subprocess.run([cli, sdk, work / 'cache', 'gfx1013-direct-cs@0', '--requests', req_dir, req_dir],
                                 capture_output=True, text=True, timeout=60)
            manifest = req_dir / f'{key}.txt'
            cso = req_dir / f'{key}.cs.cso'
            fail = req_dir / f'{key}.fail'
            if uavs <= 16:
                assert run.returncode == 0 and manifest.is_file() and cso.is_file() and not fail.exists(), (
                    uavs, run.stdout, run.stderr, fail.read_text() if fail.exists() else '')
                text = manifest.read_text()
                for k in range(uavs):
                    assert f'uav {k} table 1 {32 * k}\n' in text, (uavs, k, text)
                assert f'uav {uavs} ' not in text, (uavs, text)
                print(f'{uavs} UAVs: runtime manifest published')
            else:
                assert not manifest.exists() and cso.is_file(), (uavs, run.stdout, run.stderr)
                assert 'unsupported startup runtime manifest bindings: more than 16 UAVs' in run.stdout, (
                    uavs, run.stdout, run.stderr)
                print(f'{uavs} UAVs: runtime manifest refused (more than 16 UAVs)')


def dispatch_uav16(directory, consumer, env, *, probe=False):
    out = directory / 'out.bin'
    out.unlink(missing_ok=True)
    args = [consumer, directory / 'vertex', directory / 'pixel', directory / 'root', 'slot67',
            directory / 'program', directory / 'data', directory / 'state', 'dispatch-uav16']
    result = subprocess.run(args, env=dict(env, X2W_TEST_DISPATCH_OUT=str(out)), capture_output=True, text=True)
    if 'device removed' in result.stderr.lower():
        raise RuntimeError(f'dispatch-uav16: device removed\n{result.stderr[-3000:]}')
    if result.returncode == 77 and probe:
        print(result.stdout, end='')
        sys.exit(77)
    if result.returncode:
        raise RuntimeError(
            f'dispatch-uav16: consumer exit {result.returncode}\n{result.stdout[-1000:]}\n{result.stderr[-3000:]}')
    return list(struct.unpack(f'<{TOTAL_WORDS}I', out.read_bytes())), result


def check_words(got, want, label):
    first = next(((i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
    if first is not None:
        word, actual, expected_word = first
        raise AssertionError(f'{label}: word {word} (uav {word // LANES}, lane {word % LANES}) '
                             f'expected {expected_word:08x}, read {actual:08x}')


def check_dispatch(cli, consumer, sdk, adapter, native):
    untouched = [SENTINEL] * TOTAL_WORDS
    expected = [0x100 * (k + 1) + lane for k in range(UAVS) for lane in range(LANES)]
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        cache, env = prepare_case(work, adapter)
        env.pop('X2W_NATIVE_SHADERS', None)
        env.pop('X2W_NATIVE_SHADERS_ONLY', None)
        if native:
            env.update(X2W_NATIVE_SHADERS=sdk, X2W_NATIVE_SHADERS_ONLY='1')
        (work / 'program').write_bytes(request_program(UAVS))
        (work / 'state').write_bytes(STATE)

        if native:
            got, result = dispatch_uav16(work, consumer, env, probe=True)
            if any(lines(result, reason) for reason in CAPABILITY_REFUSALS):
                check_words(got, untouched, 'capability refusal')
                print(f'16 UAVs (native): refused for an adapter capability on {adapter}')
                raise SystemExit(77)
            check_words(got, expected, '16 UAVs native dispatch')
            assert len(lines(result, 'Dispatch(1, 1, 1) translated')) == 1 and not lines(result, 'refused:'), (
                result.stderr[-3000:])
            assert lines(result, 'translated natively') and not lines(result, 'not translated natively'), (
                result.stderr[-3000:])
            assert not [line for line in lines(result, 'x2w-d3d12-debug ') if ' sev=0 ' in line or ' sev=1 ' in line], (
                result.stderr[-3000:])
            layers = lines(result, 'x2w-d3d12 debug layer: ')
            layer = 'enabled' if layers and '0x00000000' in layers[0] else 'unavailable'
            print(f'16 UAVs (native): all {UAVS} UAVs x {LANES} lanes matched on {adapter} (debug layer {layer})')
            return

        # Published route: probe first to capture the request key.
        got, result = dispatch_uav16(work, consumer, env, probe=True)
        check_words(got, untouched, 'before translation')
        assert lines(result, 'Dispatch(1, 1, 1) refused: no translation'), result.stderr[-3000:]
        [request] = cache.glob('req_*.c67')
        key = request.stem.removeprefix('req_')

        # Publish the real 16-UAV translation and dispatch it.
        pub = subprocess.run([cli, sdk, work / 'native', 'gfx1013-direct-cs@0', '--requests', cache, cache],
                             capture_output=True, text=True, timeout=60)
        manifest = cache / f'{key}.txt'
        cso = cache / f'{key}.cs.cso'
        assert pub.returncode == 0 and manifest.is_file() and cso.is_file(), (pub.stdout, pub.stderr)
        text = manifest.read_text()
        for k in range(UAVS):
            assert f'uav {k} table 1 {32 * k}\n' in text, (k, text)
        [native_line] = [line for line in text.splitlines() if line.startswith('native ')]

        # Verify the runtime manifest reader refuses a 65-DWORD root signature before pipeline creation.
        over_limit = ['x2w-manifest 2', 'stage cs', 'group 32 1 1', 'ud 32']
        over_limit += [f'udsrc {i} rootconst 0 {i % 2}' for i in range(32)]
        over_limit += [f'uav {k} atomic table 1 {32 * k}' for k in range(16)]
        over_limit.append(native_line)
        manifest.write_text('\n'.join(over_limit) + '\n')
        got, result = dispatch_uav16(work, consumer, env)
        check_words(got, untouched, '65-DWORD manifest refusal')
        assert lines(result, 'root signature exceeds 64 DWORDs'), result.stderr[-3000:]
        print(f'65-DWORD manifest: refused by runtime manifest reader on {adapter}')

        # Restore the real 16-UAV manifest and verify all 16 UAV outputs on the published route.
        manifest.write_text(text)
        got, result = dispatch_uav16(work, consumer, env)
        if any(lines(result, reason) for reason in PUBLISHED_CAPABILITY_REFUSALS):
            check_words(got, untouched, 'capability refusal')
            print(f'16 UAVs (published): refused for an adapter capability on {adapter}')
            raise SystemExit(77)
        check_words(got, expected, '16 UAVs published dispatch')
        assert len(lines(result, 'Dispatch(1, 1, 1) translated')) == 1 and not lines(result, 'refused:'), (
            result.stderr[-3000:])
        assert not [line for line in lines(result, 'x2w-d3d12-debug ') if ' sev=0 ' in line or ' sev=1 ' in line], (
            result.stderr[-3000:])
        layers = lines(result, 'x2w-d3d12 debug layer: ')
        layer = 'enabled' if layers and '0x00000000' in layers[0] else 'unavailable'
        print(f'16 UAVs (published): all {UAVS} UAVs x {LANES} lanes matched on {adapter} (debug layer {layer})')


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'controls':
        check_controls(sys.argv[2], sys.argv[3])
    elif len(sys.argv) in (6, 7) and sys.argv[1] == 'dispatch':
        if len(sys.argv) == 7 and sys.argv[6] != 'native':
            sys.exit('usage: native_uav_slots_check.py dispatch COMPILE_DXIL CONSUMER SDK warp|hardware [native]')
        check_dispatch(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], len(sys.argv) == 7)
    else:
        sys.exit('usage:\n'
                 '  native_uav_slots_check.py controls COMPILE_DXIL DXC_BIN_DIR\n'
                 '  native_uav_slots_check.py dispatch COMPILE_DXIL CONSUMER DXC_BIN_DIR warp|hardware [native]')
