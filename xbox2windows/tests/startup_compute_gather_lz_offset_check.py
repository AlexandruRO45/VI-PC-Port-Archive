"""Read back a gfx1013 compute image_gather4_lz_o (packed per-lane XY offset) through the startup translator.

The non-sequential address is [vOFF, vU, vV]; vOFF holds sx in bits [5:0] and sy in bits [13:8], each
sign-extended, the same unpacking as the direct C++ lowering (src/gfx1013_direct_compute.inl)."""

import argparse
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import startup_compute_gather_lz_check as plain
from compute_gather4_l_check import HEIGHT, ORDER, SENTINEL, WIDTH, run_case, texel
from startup_gfx2hlsl_compute_check import G, USER7, WORDS, assemble, refused, root_blob


# vOFF = (sx & 0x3f) | ((sy & 0x3f) << 8), the RDNA 2 MIMG offset packing.
def offset_word(sx, sy):
    return (sx & 0x3f) | ((sy & 0x3f) << 8)


def gather_words(mask, w0_extra=0, w1_extra=0, nsa=True, dim_code=1):
    # image_gather4_lz_o v[4:7], [v6, v0, v1], s[16:23], s[24:27] dmask:<m> dim:SQ_RSRC_IMG_2D,
    # built from the cached word pair 0xf15c010a / 0x00c40406 with the NSA extra-dword list [v0, v1].
    w0 = (0xf15c010a & ~0x0f3a) | (1 if nsa else 0) << 1 | (dim_code << 3) | ((mask & 0xf) << 8) | w0_extra
    return struct.pack('<III', w0, 0x00c40406 | w1_extra, 0x00000100)


def shader(offset=0x201f, mask=2, prefix=plain.PREFIX, *, words=None):
    body = words if words is not None else gather_words(mask)
    return prefix + struct.pack('<II', 0x7e0c02ff, offset & 0xffffffff) + body + plain.SUFFIX


def pipeline(code):
    return G.ComputePipeline(code, root_blob(), USER7, (1, 1, 1))


SOURCE = """\
s_mov_b32 s10, s6
s_mov_b32 s11, 0
s_load_dwordx8 s[16:23], s[10:11], 0
s_load_dwordx4 s[28:31], s[10:11], 32
s_mov_b32 s24, 0x12
s_mov_b32 s25, 0
s_mov_b32 s26, 0x04500000
s_mov_b32 s27, 0
v_mov_b32 v0, 0.5
v_mov_b32 v1, 0.5
v_mov_b32 v2, 0
s_waitcnt lgkmcnt(0)
v_mov_b32_e32 v6, {offset:#x}
image_gather4_lz_o v[4:7], [v6, v0, v1], s[16:23], s[24:27] dmask:{mask:#x} dim:SQ_RSRC_IMG_2D
s_waitcnt vmcnt(0)
buffer_store_dwordx4 v[4:7], v2, s[28:31], 0 offen
s_endpgm
"""
UNPACK = 'int2(asint(v6 << 26) >> 26, asint(v6 << 18) >> 26)'
DXC = os.environ.get('X2W_DXC') or (
    'C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/dxc.exe'
    if os.path.isfile('C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/dxc.exe') else None)


def controls(llvm_mc):
    for channel, name in enumerate(plain.CHANNELS):
        mask = 1 << channel
        code = shader(0x201f, mask)
        if llvm_mc:
            assert code == assemble(llvm_mc, SOURCE.format(offset=0x201f, mask=mask)), (name, code.hex())
        pipe = pipeline(code)
        want = 'r0.Gather%s(q0, float2(F(v0), F(v1)), %s);' % (name, UNPACK)
        assert want in pipe.hlsl_cs(), (name, pipe.hlsl_cs())
        assert pipe.manifest().splitlines()[-3:] == [
            'srv 0 tex2d table 1 0', 'uav 0 table 1 32', 'smp 0 0x12 0x0 0x4500000 0x0']
    # The unpacking is sign-extending, so (31, -32) is the positive/negative edge of both six-bit fields.
    assert UNPACK in pipeline(shader(offset_word(31, -32))).hlsl_cs()

    # A destination that overlaps the address is accepted: the gather reads the address before it writes
    # the result, and every cached gather4_lz_o request uses it (v[4:7] with [vOFF, v4, v5]).
    overlap = plain.PREFIX + struct.pack('<II', 0x7e0402ff, offset_word(2, 1))
    overlap += struct.pack('<III', 0xf15c010a, 0x00c40404, 0x00000100) + plain.SUFFIX  # [v4, v0, v1]
    assert UNPACK.replace('v6', 'v4') in pipeline(overlap).hlsl_cs()

    # Regression: image_gather4_lz (no _o) keeps its contiguous address and no offset argument.
    plain_cs = pipeline(plain.shader(2)).hlsl_cs()
    assert 't = r0.GatherGreen(q0, float2(F(v0), F(v1)));' in plain_cs
    assert 'int2(' not in plain_cs.split('GatherGreen')[1].split(';')[0]

    refused('one-hot dmask', lambda: pipeline(shader(mask=3)))
    refused('requires a 2D texture', lambda: pipeline(shader(words=gather_words(2, dim_code=3))))
    # A repeated address register feeds one dword into two slots.
    refused('three address registers', lambda: pipeline(
        shader(words=struct.pack('<III', 0xf15c010a, 0x00c40406, 0x00000000))))
    # A packed (non-NSA) address prints as v[6:8], not the bracketed [vOFF, vU, vV] list.
    refused('three address registers', lambda: pipeline(shader(words=gather_words(2, nsa=False))))
    refused('requires a 2D texture', lambda: pipeline(shader(words=gather_words(2, dim_code=2))))
    refused('requires a 2D texture', lambda: pipeline(shader(words=gather_words(2, dim_code=4))))
    # unorm (w0 bit 12) prints as a modifier the gather-2D contract refuses; d16 (w1 bit 31) too.
    refused('modifier unorm', lambda: pipeline(shader(words=gather_words(2, w0_extra=1 << 12))))
    refused('modifier bits', lambda: pipeline(shader(words=gather_words(2, w1_extra=1 << 31))))
    # Bits the disassembler does not print (LWE 6, bit 14, R128 15, TFE 16, A16 w1:30) are checked in the words.
    refused('modifier bits', lambda: pipeline(shader(words=gather_words(2, w0_extra=1 << 6))))
    refused('modifier bits', lambda: pipeline(shader(words=gather_words(2, w0_extra=1 << 14))))
    refused('modifier bits', lambda: pipeline(shader(words=gather_words(2, w0_extra=1 << 15))))
    refused('modifier bits', lambda: pipeline(shader(words=gather_words(2, w0_extra=1 << 16))))
    refused('modifier bits', lambda: pipeline(shader(words=gather_words(2, w1_extra=1 << 30))))
    # GLC (w0 bit 13) is a cache hint on a read and passes, as for image_gather4_lz and the direct path.
    glc_cs = pipeline(shader(words=gather_words(2, w0_extra=1 << 13))).hlsl_cs()
    assert UNPACK in glc_cs
    # The gather-2D sampler profile still applies: MIN_LOD outside the profile is refused.
    bad_sampler = plain.PREFIX.replace(bytes.fromhex('800399be'), bytes.fromhex('810399be'))
    refused('requires normalized clamp', lambda: pipeline(shader(mask=2, prefix=bad_sampler)))
    refused('constant sampler', lambda: pipeline(
        shader(mask=2, prefix=plain.PREFIX.replace(bytes.fromhex('80039bbe'), b''))))
    refused('fixed table image descriptor', lambda: pipeline(
        shader(mask=2, prefix=plain.PREFIX.replace(bytes.fromhex('05040cf4000000fa'), b''))))
    print('Compute gather4_lz_o channels, sign-extended offsets, regression and refusal controls passed')


def reference_offset(level, channel, sx, sy):
    # At (0.5, 0.5) the footprint starts at (x, y); the offset shifts every tap, clamped by the address mode.
    width, height = WIDTH >> level, HEIGHT >> level
    x, y = width // 2 - 1, height // 2 - 1
    taps = [texel(level, min(max(x + sx + dx, 0), width - 1), min(max(y + sy + dy, 0), height - 1), channel)
            for dx, dy in ORDER]
    return taps + [SENTINEL] * (WORDS - len(taps))


def dispatch(directory, compiler, renderer, adapter):
    for level in (0, 1):
        for channel in range(4):
            for label, sx, sy in (('zero', 0, 0), ('pos', 2, 1), ('neg', -1, -2), ('edge', 31, -32)):
                source = pipeline(shader(offset_word(sx, sy), 1 << channel)).hlsl_cs()
                result = run_case(directory, compiler, renderer, adapter,
                                  f'mip{level}_{plain.CHANNELS[channel]}_{label}',
                                  source, reference_offset(level, channel, sx, sy), level)
                if result.returncode == 77:
                    return 77
                assert result.returncode == 0 and 'compared_words=320 mismatches=0' in result.stdout, (
                    label, sx, sy, result.stdout, result.stderr)

    # Dropping the offset argument must change the readback, so the emitted int2(...) is load-bearing.
    source = pipeline(shader(offset_word(2, 1), 2)).hlsl_cs()
    want = reference_offset(0, 1, 2, 1)
    no_offset = source.replace(', ' + UNPACK, '')
    assert no_offset != source
    result = run_case(directory, compiler, renderer, adapter, 'dropped_offset', no_offset, want, 0)
    mismatches = sum(a != b for a, b in zip(want, reference_offset(0, 1, 0, 0)))
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert f'compared_words={WORDS} mismatches={mismatches}' in result.stdout, result.stdout
    return 0


def compile_cases(directory, compiler):
    """Real DXC cs_6_0 compilation of the translated programs, the profile translate_compute uses."""
    for label, code in (('edge', shader(offset_word(31, -32), 8)), ('zero', shader(0, 1))):
        source = pipeline(code).hlsl_cs()
        hlsl, cso = directory / f'{label}.hlsl', directory / f'{label}.cso'
        hlsl.write_text(source, encoding='ascii')
        result = subprocess.run([compiler, '-T', 'cs_6_0', '-E', 'main', '-Fo', str(cso), str(hlsl)],
                                capture_output=True, text=True)
        assert result.returncode == 0 and cso.stat().st_size > 0, (label, result.stdout, result.stderr)
    print('Two translated gather4_lz_o programs compiled through dxc cs_6_0')


def cache_check(cache_dir):
    """Every cached gather4_lz_o request: the op itself never refuses, and the translated program compiles.

    Four of the five requests stop earlier on unrelated forms (SDWA v_add_co_ci_u32, per-lane
    s_cbranch_execz blocks, v_fma lane-mask reads); refusals mode collects those and none may name
    gather4_lz_o. The one request that lowers fully is compiled with the same dxc cs_6_0 profile
    translate_compute uses."""
    keys = ('06d720335a37f4f2', '6bcf4665a6f2a953', '64a79503da1f6e13', '107aaaec157bc5ce', '34623b0c85ffe77b')
    for key in keys:
        if not Path(cache_dir, 'req_%s.c67' % key).is_file():
            raise AssertionError('cached request %s missing from %s' % (key, cache_dir))
        refusals = []
        try:
            source = G.load_compute_request(cache_dir, int(key, 16), refusals=refusals).hlsl_cs()
        except G.Unsupported as reason:
            source, refusals = None, refusals + [(str(reason), 'late')]
        assert not [r for r in refusals if 'gather4_lz_o' in r[0]], (key, refusals)
        if source is None or DXC is None:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            hlsl = Path(tmp, 'cs.hlsl')
            hlsl.write_text(source, encoding='ascii')
            result = subprocess.run([DXC, '-T', 'cs_6_0', '-E', 'main', '-Fo', str(Path(tmp, 'cs.cso')), str(hlsl)],
                                    capture_output=True, text=True)
            assert result.returncode == 0, (key, result.stderr[:400])
    print('Five cached gather4_lz_o requests pass the op and their translated programs compile')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--llvm-mc')
    mode.add_argument('--dispatch', nargs=3, metavar=('DXC', 'RENDERER', 'ADAPTER'))
    mode.add_argument('--compile', action='store_true', help='compile two translated programs with dxc')
    mode.add_argument('--cache', metavar='CACHE_DIR', help='dry-run the five cached gather4_lz_o requests')
    args = parser.parse_args()
    if args.cache:
        raise SystemExit(cache_check(args.cache))
    if args.compile:
        assert DXC is not None, 'dxc not found (X2W_DXC)'
        with tempfile.TemporaryDirectory() as tmp:
            raise SystemExit(compile_cases(Path(tmp), DXC))
    if args.dispatch:
        out = Path(__file__).resolve().parents[1] / 'out'
        out.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            raise SystemExit(dispatch(Path(tmp), *args.dispatch))
    controls(args.llvm_mc)
