"""Check direct gfx1013 TG_SIZE_EN lowering and per-thread D3D12 readback."""

from pathlib import Path
import re
import subprocess
import sys
import tempfile

from native_compute_clear_check import write_request
from native_direct_container_check import compute, words


CASES = ((256, 64), (32, 64), (128, 32))
CAPACITY = 320  # tests/compute_check.cpp
SENTINEL = 0xC5C5C5C5


def program(table, clear_wave_id):
    tg_size = table + 1
    code = [
        0xBE940300 | table,                   # s_mov_b32 s20, table
        0xBE950380,                           # s_mov_b32 s21, 0
        0xF408080A, 0xFA000000,              # s_load_dwordx4 s[32:35], s[20:21], 0
    ]
    if clear_wave_id:
        # Clear the TG_SIZE field consumed by the shader, as the old shift to bit 20 did.
        code += [0x8700FF00 | tg_size << 16 | tg_size, 0xFFFFF03F]
    return code + [
        0x8718FF00 | tg_size, 0xFC0,         # s_and_b32 s24, TG_SIZE, 0xfc0
        0xD7650002, 193 | 24 << 9,           # v_mbcnt_lo_u32_b32 v2, -1, s24
        0xD7660002, 193 | (256 + 2) << 9,     # v_mbcnt_hi_u32_b32 v2, -1, v2
        0x7E060200 | tg_size,               # v_mov_b32 v3, TG_SIZE
        0x34060688,                         # v_lshlrev_b32 v3, 8, v3
        0x38040503,                         # v_or_b32 v2, v3, v2
        0x8719FF00 | tg_size, 0x80000000,    # s_and_b32 s25, TG_SIZE, first_wave
        0x38040419,                         # v_or_b32 v2, s25, v2
        0x34020082,                         # v_lshlrev_b32 v1, 2, v0
        0xBF8CC07F,                         # s_waitcnt lgkmcnt(0)
        0xE0701000, 0x80080201,             # buffer_store_dword v2, v1, s[32:35], 0 offen
        0xBF810000,
    ]


def compile_shader(cli, sdk, work, threads, width, clear_wave_id=False):
    stem = f'{threads}-wave{width}' + ('-clear-wave-id' if clear_wave_id else '')
    if threads < width:
        # Raw SA wave64 requests with at most 32 threads use the narrow-wave model.
        root_src, root = work / 'root.hlsl', work / 'root.bin'
        root_src.write_text('#define SIG "DescriptorTable(UAV(u0,numDescriptors=8))"\n', encoding='ascii')
        subprocess.run([sdk / 'dxc.exe', '-T', 'rootsig_1_1', '-E', 'SIG', '-Fo', root, root_src],
                       check=True, timeout=30)
        sa = words(0, 0, 0, threads | 1 << 16, 1, 0, (5 << 1) | (1 << 10))
        source = write_request(work, program(4, clear_wave_id), root.read_bytes(), sa)
        profile = 'gfx1013-direct-cs@0'
    else:
        source = work / f'{stem}.c67'
        source.write_bytes(compute(words(*program(0, clear_wave_id)), threads, table=True, wave32=width == 32))
        profile = 'gfx1013-container-cs'
    shader = work / f'{stem}.cso'
    run = subprocess.run([cli, sdk, work / 'cache', profile, source, shader],
                         capture_output=True, text=True, timeout=30)
    assert run.returncode == 0 and shader.is_file(), (stem, run.stdout, run.stderr)
    return shader


def check_ir(sdk, shader, wave_count):
    dump = subprocess.check_output([sdk / 'dxc.exe', '-dumpbin', shader], text=True, timeout=30)
    # Follow the wave ordinal through the two entry ORs and the first-wave predicate.
    pattern = (
        r'(?m)^\s*(%\w+) = shl i32 (%\w+|0), 6$\n'
        rf'\s*(%\w+) = or i32 \1, {wave_count}$\n'
        r'\s*(%\w+) = icmp eq i32 \2, 0$\n'
        r'\s*(%\w+) = select i1 \4, i32 -2147483648, i32 0$\n'
        r'\s*%\w+ = or i32 \3, \5$'
    )
    assert re.search(pattern, dump), (shader.name, dump)
    assert not re.search(r'= shl i32 [^,]+, 20\b', dump), (shader.name, dump)
    assert re.search(r'= and i32 [^,]+, 4032\b', dump), (shader.name, dump)
    assert dump.count('call i32 @dx.op.unaryBits.i32(i32 31,') == 2, (shader.name, dump)
    print(f'{shader.stem}: TG_SIZE packing and both mbcnt instructions verified in DXIL')


def reference(threads, width, clear_wave_id=False):
    count = (threads - 1) // width + 1
    expected = []
    for tid in range(threads):
        wave, lane = divmod(tid, width)
        base = 0 if clear_wave_id else wave * 64
        # Low byte is the mbcnt result. The remaining bits hold count, wave ID and first-wave.
        expected.append((base + lane) | (count + base) * 256 | (1 << 31 if wave == 0 else 0))
    return expected + [SENTINEL] * (CAPACITY - threads)


def dispatch(runner, adapter, shader, path, expected, differences=0, first=None):
    path.write_bytes(words(1, *expected))
    run = subprocess.run([runner, adapter, '--compute-store-sized-case', shader, path],
                         capture_output=True, text=True, timeout=30)
    print(f'{shader.stem}:\n{run.stdout}', end='', flush=True)
    if run.stderr:
        print(run.stderr, end='', file=sys.stderr)
    assert run.returncode == (1 if differences else 0), (shader.name, run.stderr)
    assert f'compared_words={CAPACITY} mismatches={differences}\n' in run.stdout, (shader.name, run.stdout)
    if first:
        assert first in run.stderr, (shader.name, run.stderr)


def main(mode, cli, sdk, runner=None):
    sdk = Path(sdk)
    if runner:
        wave = subprocess.run([runner, mode, '--shader-wave32'], capture_output=True, text=True, timeout=30)
        if wave.returncode == 77:
            print(wave.stdout + wave.stderr, end='')
            raise SystemExit(77)
        assert wave.returncode == 0, (wave.stdout, wave.stderr)
    out = Path(__file__).resolve().parents[1] / 'out'
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        work = Path(folder)
        for threads, width in CASES:
            shader = compile_shader(cli, sdk, work, threads, width)
            if mode == 'ir':
                check_ir(sdk, shader, (threads - 1) // width + 1)
                continue
            expected = reference(threads, width)
            path = work / 'reference.bin'
            dispatch(runner, mode, shader, path, expected)
            if threads > width:
                control = compile_shader(cli, sdk, work, threads, width, clear_wave_id=True)
                cleared = reference(threads, width, clear_wave_id=True)
                dispatch(runner, mode, control, path, expected, threads - width,
                         f'word={width} expected={expected[width]:08x} actual={cleared[width]:08x}')


if __name__ == '__main__':
    main(*sys.argv[1:])
