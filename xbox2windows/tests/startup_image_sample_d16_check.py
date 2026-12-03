"""D16 image_sample and image_sample_lz lowering in tools/startup/gfx2hlsl.py.

  (no arguments)                       emitted-HLSL, odd-dmask and refusal controls, pure Python
  binary <llvm-mc>                     reassemble every fixture source and compare it with the recorded words
  draw <dxc> <offscreen_check> <warp|hardware> [fxc]
                                       translate, compile (DXC ps_6_0, and FXC ps_5_1 when given) and draw against
                                       the 2x2 R32G32B32A32_FLOAT Texture2D of startup_image_3d.cpp: the packed
                                       halves, widened back by v_cvt_f32_f16, must name the sampled texel, while
                                       swapped-half, unshifted and wrong-channel mutants fail readback

On RDNA 2 (gfx1013), image_sample and image_sample_lz with d16 narrow the enabled dmask channels of the filtered
result to IEEE binary16 and pack them pairwise into ceil(popcount(dmask) / 2) consecutive VGPRs (low half first).
When popcount(dmask) is odd, bits 31:16 of the final VGPR are left undefined. The native compute frontend already
lowers this form (d16_sample_srv, packed_half_rne); gfx2hlsl.py now packs the Sample / SampleLevel channels with
the same binary32-to-binary16 RNE (pack16_rne) in graphics stages. a16 together with d16, cube and 1D d16 samples
and compute stages stay refused by name.
"""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
sys.path.insert(0, str(HERE.parent / 'tools' / 'startup'))
sys.path.insert(0, str(HERE))
import gfx2hlsl as G  # noqa: E402
from startup_image_3d_check import FULLSCREEN_VS, VS_WORDS, assemble, compile_hlsl, root_blob, texel  # noqa: E402
from startup_image_sample_a16_check import (  # noqa: E402
    DIM_1D, IMG_SAMPLE, IMG_SAMPLE_LZ, PRE, PRE_WORDS, encode_mimg, expect_refused)

DIM_CUBE = 3

# The shared preamble leaves v0 = s9 (ud1, the draw's u coordinate as binary32), v1 = 0.75 and v3 = 0.25, so
# [v0, v3] samples row 0 and v[0:1] row 1 of the 2x2 texture.
MIMG_LLVM_MC = {
    'lz_xyzw_nsa': (
        'image_sample_lz v[4:5], [v0, v3], s[16:23], s[24:27] dmask:0xf dim:SQ_RSRC_IMG_2D d16',
        encode_mimg(IMG_SAMPLE_LZ, dmask=0xf, nsa=1, extra_addrs=(3,), d16=1),
    ),
    'sample_xyzw': (
        'image_sample v[4:5], v[0:1], s[16:23], s[24:27] dmask:0xf dim:SQ_RSRC_IMG_2D d16',
        encode_mimg(IMG_SAMPLE, dmask=0xf, d16=1),
    ),
    'lz_xyz': (
        'image_sample_lz v[4:5], v[0:1], s[16:23], s[24:27] dmask:0x7 dim:SQ_RSRC_IMG_2D d16',
        encode_mimg(IMG_SAMPLE_LZ, dmask=0x7, d16=1),
    ),
    'lz_y_nsa': (
        'image_sample_lz v4, [v0, v3], s[16:23], s[24:27] dmask:0x2 dim:SQ_RSRC_IMG_2D d16',
        encode_mimg(IMG_SAMPLE_LZ, dmask=0x2, nsa=1, extra_addrs=(3,), d16=1),
    ),
}

# dmask 0xf: widen x, y from v4 and z, w from v5, then export (x, y, z, w).
POST_XYZW = """\
s_waitcnt vmcnt(0)
v_lshrrev_b32_e32 v7, 16, v4
v_cvt_f32_f16_e32 v7, v7
v_cvt_f32_f16_e32 v4, v4
v_lshrrev_b32_e32 v6, 16, v5
v_cvt_f32_f16_e32 v6, v6
v_cvt_f32_f16_e32 v5, v5
exp mrt0 v4, v7, v5, v6 done vm
s_endpgm
"""
POST_XYZW_WORDS = bytes.fromhex(
    '703f8cbf' '90080e2c' '07170e7e' '0417087e' '900a0c2c' '06170c7e' '05170a7e' '0f1800f804070506' '000081bf')

# dmask 0x7: v5 holds z in its low half only, so it is widened by v_cvt_f32_f16 alone and w is exported as 0.
POST_XYZ = """\
s_waitcnt vmcnt(0)
v_lshrrev_b32_e32 v7, 16, v4
v_cvt_f32_f16_e32 v7, v7
v_cvt_f32_f16_e32 v4, v4
v_cvt_f32_f16_e32 v5, v5
v_mov_b32_e32 v6, 0
exp mrt0 v4, v7, v5, v6 done vm
s_endpgm
"""
POST_XYZ_WORDS = bytes.fromhex(
    '703f8cbf' '90080e2c' '07170e7e' '0417087e' '05170a7e' '80020c7e' '0f1800f804070506' '000081bf')

# dmask 0x2: v4 holds the green channel in its low half only; it is exported to all four channels.
POST_Y = """\
s_waitcnt vmcnt(0)
v_cvt_f32_f16_e32 v4, v4
exp mrt0 v4, v4, v4, v4 done vm
s_endpgm
"""
POST_Y_WORDS = bytes.fromhex('703f8cbf' '0417087e' '0f1800f804040404' '000081bf')

# A whole-word read of the odd tail (bits 31:16 undefined) must be refused.
POST_XYZ_LEAK_WORDS = POST_XYZW_WORDS

FIXTURES = {
    'lz_xyzw_nsa': POST_XYZW_WORDS,
    'sample_xyzw': POST_XYZW_WORDS,
    'lz_xyz': POST_XYZ_WORDS,
    'lz_y_nsa': POST_Y_WORDS,
}
SOURCES = {
    'lz_xyzw_nsa': POST_XYZW,
    'sample_xyzw': POST_XYZW,
    'lz_xyz': POST_XYZ,
    'lz_y_nsa': POST_Y,
}


def translate(key, post_words=None):
    words = PRE_WORDS + MIMG_LLVM_MC[key][1] + (FIXTURES[key] if post_words is None else post_words)
    return G.Pipeline(VS_WORDS, words, root_blob())


def check_lowering():
    full = translate('lz_xyzw_nsa').hlsl_ps()
    assert 't = r0.SampleLevel(q0, float2(F(v0), F(v3)), 0);' in full, full
    assert 'v4 = pack16_rne(t.x) | (pack16_rne(t.y) << 16);' in full, full
    assert 'v5 = pack16_rne(t.z) | (pack16_rne(t.w) << 16);' in full, full
    assert 'uint pack16_rne(float value) {' in full, full
    # pack16_rne's helper block also defines pack16_d16; only a call on the sample result would be wrong.
    assert 'U(t.' not in full and 'pack16_d16(t.' not in full, full

    implicit = translate('sample_xyzw').hlsl_ps()
    assert 't = r0.Sample(q0, float2(F(v0), F(v1)));' in implicit, implicit
    assert 'v5 = pack16_rne(t.z) | (pack16_rne(t.w) << 16);' in implicit, implicit

    odd = translate('lz_xyz').hlsl_ps()
    assert 'v4 = pack16_rne(t.x) | (pack16_rne(t.y) << 16);' in odd, odd
    assert 'v5 = pack16_rne(t.z);' in odd, odd
    assert 'pack16_rne(t.w)' not in odd, odd

    single = translate('lz_y_nsa').hlsl_ps()
    assert 'v4 = pack16_rne(t.y);' in single, single
    assert 'pack16_rne(t.x)' not in single and 'pack16_rne(t.z)' not in single, single

    # 3D and 2D-array samples take three address VGPRs and pack the same way (translation only, no draw).
    for dim, kind in ((2, 'tex3d'), (5, 'tex2da')):
        for op in (IMG_SAMPLE, IMG_SAMPLE_LZ):
            pipe = G.Pipeline(VS_WORDS, PRE_WORDS + encode_mimg(op, dim=dim, dmask=0xf, d16=1) + POST_XYZW_WORDS,
                              root_blob())
            source = pipe.hlsl_ps()
            assert 'float3(F(v0), F(v1), F(v2))' in source, source
            assert 'v4 = pack16_rne(t.x) | (pack16_rne(t.y) << 16);' in source, source
            assert 'v5 = pack16_rne(t.z) | (pack16_rne(t.w) << 16);' in source, source
            assert 'srv 0 %s table 0 0' % kind in pipe.manifest(), pipe.manifest()

    # The non-d16 form keeps one binary32 channel per VGPR.
    plain = G.Pipeline(VS_WORDS, PRE_WORDS + encode_mimg(IMG_SAMPLE_LZ, dmask=0xf, nsa=1, extra_addrs=(3,))
                       + bytes.fromhex('703f8cbf' '0f1800f804050607' '000081bf'), root_blob()).hlsl_ps()
    assert 'v4 = U(t.x);' in plain and 'v7 = U(t.w);' in plain and 'pack16_rne(t.' not in plain, plain
    print('lowering: d16 sample and sample_lz pack x|y and z|w, odd tails keep the low half, plain samples unchanged')


def check_refusals():
    expect_refused(lambda: translate('lz_xyz', POST_XYZ_LEAK_WORDS), 'whole-word read of v5',
                   'odd d16 sample tail read as a whole word')
    for name, op in (('image_sample', IMG_SAMPLE), ('image_sample_lz', IMG_SAMPLE_LZ)):
        expect_refused(lambda o=op: G.Pipeline(VS_WORDS, PRE_WORDS + encode_mimg(o, a16=1, d16=1) + POST_XYZW_WORDS,
                                               root_blob()),
                       f'{name} with a16 and d16', f'{name} a16+d16')
        expect_refused(lambda o=op: G.Pipeline(VS_WORDS, PRE_WORDS + encode_mimg(o, dim=DIM_CUBE, d16=1)
                                               + POST_XYZW_WORDS, root_blob()),
                       'SQ_RSRC_IMG_CUBE with d16', f'{name} cube d16')
        expect_refused(lambda o=op: G.Pipeline(VS_WORDS, PRE_WORDS + encode_mimg(o, dim=DIM_1D, dmask=0x1, d16=1)
                                               + POST_Y_WORDS, root_blob()),
                       '1D image', f'{name} 1D d16')
        for mod in ('tfe', 'lwe', 'r128', 'unorm'):
            expect_refused(lambda o=op, m=mod: G.Pipeline(
                VS_WORDS, PRE_WORDS + encode_mimg(o, d16=1, **{m: 1}) + POST_XYZW_WORDS, root_blob()),
                f'{name} modifier', f'{name} d16+{mod}')

    pipe = translate('lz_xyzw_nsa')
    for dst, dmask in (('v[4:7]', '0xf'), ('v4', '0xf'), ('v[4:6]', '0x7'), ('v[4:5]', '0x1')):
        how = 'lz'
        expect_refused(
            lambda d=dst, m=dmask: pipe.ps.image([d, '[v0, v3]', 's[16:23]', 's[24:27]'],
                                                 ['dim:SQ_RSRC_IMG_2D', 'dmask:' + m, 'd16'], how),
            f'image_sample_lz d16 destination {dst} for dmask {dmask}', f'{dst} on dmask {dmask}')
    expect_refused(
        lambda: pipe.ps.image(['v[4:5]', '[v0, v3]', 's[16:23]', 's[24:27]'],
                              ['dim:SQ_RSRC_IMG_2D', 'dmask:0xf', 'd16', 'd16'], 'lz'),
        'image_sample_lz with a repeated d16 modifier', 'repeated d16')
    cs_stage = G.Stage.__new__(G.Stage)
    cs_stage.kind = 'cs'
    expect_refused(
        lambda: cs_stage.image(['v[4:5]', 'v[0:1]', 's[16:23]', 's[24:27]'],
                               ['dim:SQ_RSRC_IMG_2D', 'dmask:0xf', 'd16'], 'lz'),
        'compute d16 image', 'compute d16 sample_lz')
    print('refusals: a16+d16, cube and 1D d16, tfe/lwe/r128/unorm, wrong destination widths, compute and odd-tail '
          'whole-word reads refused')


def controls():
    check_lowering()
    check_refusals()


def check_binary(llvm_mc):
    for key, (inst, expected) in sorted(MIMG_LLVM_MC.items()):
        built = assemble(llvm_mc, inst + '\n')
        if built != expected:
            raise AssertionError(f'{key}: assembled {built.hex()}, recorded {expected.hex()}')
        source = PRE + inst + '\n' + SOURCES[key]
        words = PRE_WORDS + expected + FIXTURES[key]
        if assemble(llvm_mc, source) != words:
            raise AssertionError(f'{key}: pixel fixture differs from its recorded words')
    print(f'llvm-mc: {len(MIMG_LLVM_MC)} MIMG encodings and their pixel fixtures match recorded words')


def run_draw_case(renderer, adapter, vs, ps, u, expected_rgba, expect_fail=False):
    run = subprocess.run([renderer, adapter, '--startup-image-2d', str(vs), str(ps), u, expected_rgba],
                         capture_output=True, text=True)
    if run.returncode == 77:
        print(run.stdout + run.stderr, end='', flush=True)
        sys.exit(77)
    if 'debug_layer=enabled' in run.stdout:
        assert 'debug_errors=0 debug_warnings=0' in run.stdout, (run.stdout, run.stderr)
    if expect_fail:
        assert run.returncode == 1, f'mutant unexpectedly passed (u={u}):\n{run.stdout}{run.stderr}'
    else:
        assert run.returncode == 0, f'draw failed (u={u}):\n{run.stdout}{run.stderr}'
    return run


def words(*floats):
    return ','.join('%08x' % struct.unpack('<I', struct.pack('<f', f))[0] for f in floats)


def check_draw(dxc, renderer, adapter, fxc=None):
    # texel(x, y, 0) = ((1 + x + 2y) / 8, x, y, 0): every channel is exact in binary16, so the widened halves
    # equal the texel. u = 0.25 selects column 0, u = 0.75 column 1; [v0, v3] is row 0 and v[0:1] row 1.
    cases = {
        'lz_xyzw_nsa': (('0.25', texel(0, 0, 0)), ('0.75', texel(1, 0, 0))),
        'sample_xyzw': (('0.25', texel(0, 1, 0)), ('0.75', texel(1, 1, 0))),
        'lz_xyz': (('0.25', texel(0, 1, 0)), ('0.75', texel(1, 1, 0))),
        'lz_y_nsa': (('0.25', words(0.0, 0.0, 0.0, 0.0)), ('0.75', words(1.0, 1.0, 1.0, 1.0))),
    }
    sources = {key: translate(key).hlsl_ps() for key in MIMG_LLVM_MC}
    full = 'v4 = pack16_rne(t.x) | (pack16_rne(t.y) << 16);'
    mutants = (
        ('swapped halves', 'lz_xyzw_nsa', full, 'v4 = pack16_rne(t.y) | (pack16_rne(t.x) << 16);',
         '0.75', texel(1, 0, 0)),
        ('dropped << 16', 'lz_xyzw_nsa', full, 'v4 = pack16_rne(t.x) | pack16_rne(t.y);', '0.75', texel(1, 0, 0)),
        ('high pair in the low register', 'sample_xyzw', full,
         'v4 = pack16_rne(t.z) | (pack16_rne(t.w) << 16);', '0.75', texel(1, 1, 0)),
        ('red instead of green', 'lz_y_nsa', 'v4 = pack16_rne(t.y);', 'v4 = pack16_rne(t.x);',
         '0.75', words(1.0, 1.0, 1.0, 1.0)),
    )
    compilers = [('dxc', dxc, 'vs_6_0', 'ps_6_0')] + ([('fxc', fxc, 'vs_5_1', 'ps_5_1')] if fxc else [])
    out_dir = HERE.parent / 'out'
    out_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='image-sample-d16-', dir=out_dir) as tmp:
        directory = Path(tmp)
        for kind, compiler, vs_profile, ps_profile in compilers:
            vs = compile_hlsl(compiler, kind, FULLSCREEN_VS, f'vs_{kind}', vs_profile, directory)
            for key, source in sources.items():
                ps = compile_hlsl(compiler, kind, source, f'{key}_{kind}', ps_profile, directory)
                for u, expected in cases[key]:
                    run_draw_case(renderer, adapter, vs, ps, u, expected)
                print(f'{kind} {key}: {len(cases[key])} sampled texels matched', flush=True)
            for index, (label, key, old, new, u, expected) in enumerate(mutants):
                mutated = sources[key].replace(old, new, 1)
                assert mutated != sources[key], label
                ps = compile_hlsl(compiler, kind, mutated, f'mut_{index}_{kind}', ps_profile, directory)
                run_draw_case(renderer, adapter, vs, ps, u, expected, expect_fail=True)
                print(f'{kind} negative control ({label}): rejected as expected', flush=True)


def main():
    if len(sys.argv) == 1:
        controls()
        return
    mode, *args = sys.argv[1:]
    if mode == 'binary' and len(args) == 1:
        check_binary(args[0])
    elif mode == 'draw' and len(args) in (3, 4):
        controls()
        check_draw(*args)
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
