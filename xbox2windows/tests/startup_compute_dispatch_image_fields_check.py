"""A published native compute program reading the width, base mip and emptiness of a 2D texture descriptor from a table.

usage: startup_compute_dispatch_image_fields_check.py <compile_dxil> <startup_stream_consumer> <offscreen_check> <dxc dir> <warp|hardware>
       startup_compute_dispatch_image_fields_check.py compile <compile_dxil> <dxc dir>
       startup_compute_dispatch_image_fields_check.py binary <llvm-mc>

The program loads the eight words of the table descriptor at byte 64 (a texture SRV) and the output UAV at byte 32, then
reads the fields of the texture's V# with scalar instructions: width - 1 as (word 2 & 0x3fff) << 2 | bfe(word 1, 0x2001e)
(PAL gfx10 sq_img_rsrc_t: width_lo at word 1 bits 31:30, width_hi at word 2 bits 13:0), the base mip as
bfe(word 3, 0x4000c) (bits 15:12), and an emptiness test s_cmp_eq_u32 word 1, 0 that branches over a store of 0xdeadbeef. It
stores width, base and the texel (1, 1) of the view's mip 0 (image_load) to words 0, 1 and 3 of the raw UAV. A second
test s_cmp_lg_u32 word 1, 0 branches over a store of 0x600df00d to word 4 when the view is empty, and two more field reads
(the base and the width_hi mask) are each followed by s_cbranch_scc0 over a store of base to word 5 and width to word 6,
so the SCC each replaced read writes (its result != 0) is consumed. The base read is seen with both SCC values (base 1
and, on the undescribed view, base 0); the width_hi read only with SCC 1, since both views have width 8. Last,
s_cmp_eq_i32 and s_cmp_lg_i32 word 1, 0 each branch over a store of 0x600df00d (words 7 and 8) that runs for a
non-empty view. The translator
replaces those descriptor reads with entry words the runtime fills from the bound view, so the published manifest lists
`udsrc 2 imgwidth 0` and `udsrc 3 imgbase 0` after `ud 4` (two root constants come first), and the input as
`srv 0 tex2d table 1 64`.
The consumer (dispatch-texdim-fields) creates a committed R32_FLOAT 8x4 texture with three mips (texel (x, y) of mip m =
100 m + x + y width_m) and a TEXTURE2D view of it at table byte 64 with MostDetailedMip 1, MipLevels 2. Expected output:
word 0 = 8 (the mip-0 width, not the view's 4), word 1 = 1, word 2 = the sentinel (the emptiness branch is taken, so the
store does not run), word 3 = 105.0, word 4 = 0x600df00d, word 5 = 1, word 6 = 8, words 7 and 8 = 0x600df00d; every
other word keeps the sentinel.
With the view created without a description (-undescribed) the view starts at mip 0: width 8, base 0, texel 9.0, and
word 5 keeps the sentinel (base 0 sets SCC to 0, so its store is skipped).

Controls (translation, through compile_dxil): `s_and_b32 ..., 0x3ff`, `s_bfe_u32 ..., 0x90014` (the format field of word 1)
and a program without the image op each keep the refusal of an unmodelled descriptor word read.
Control (run, hardware): with s_cbranch_scc1 for the first (emptiness) s_cbranch_scc0 the store runs and word 2 is 0xdeadbeef, which shows that the
store is live and that the null check is the translator's constant.
Exit 77 when the adapter is not available. On hardware without wave32 the run fails (the translated module needs it).

The translator's DXIL is [WaveSize(32)], which WARP cannot create. On warp the published manifest is kept and the program's
<key>.cs.cso is replaced by IMAGE_HLSL below, the same program in HLSL for cs_6_0 reading its entry words from b0, with
both emptiness branches resolved for a non-empty view (the store of word 2 dropped, that of word 4 unconditional): that
run covers the manifest lines, the reader and the runtime's fill from the bound view on WARP, not the translator (hardware
covers it).
"""
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from native_gather_lod_check import render
from startup_compute_dispatch_check import dispatch, lines, prepare_case
from startup_compute_translate_check import state_a, write_request
from startup_gfx2hlsl_compute_check import SENTINEL, TGID_X, TGID_Y, TGID_Z, USER7, WORDS, root_blob

GROUP = (8, 1, 1)
STATE = state_a(GROUP, USER7 | TGID_X | TGID_Y | TGID_Z)
MODE = 'dispatch-texdim-fields'
MARKER = 0xdeadbeef
INPUT_LINE = 'srv 0 tex2d table 1 64'
OUTPUT_LINE = 'uav 0 table 1 32'
MANIFEST_FIELDS = ['ud 4', 'udsrc 2 imgwidth 0', 'udsrc 3 imgbase 0']

# (assembly, machine words recorded from llvm-mc 15 for gfx1013). `binary <llvm-mc>` assembles every line again.
PROGRAM = [
    ('s_mov_b32 s20, s6', '060394be'),
    ('s_mov_b32 s21, 0', '800395be'),
    ('s_load_dwordx8 s[24:31], s[20:21], 0x40', '0a060cf4400000fa'),
    ('s_load_dwordx4 s[32:35], s[20:21], 0x20', '0a0808f4200000fa'),
    ('v_mov_b32 v1, 0', '8002027e'),
    ('s_waitcnt lgkmcnt(0)', '7fc08cbf'),
    ('s_bfe_u32 s36, s25, 0x2001e', '19ffa4931e000200'),
    ('s_and_b32 s37, s26, 0x3fff', '1aff2587ff3f0000'),
    ('s_lshl_b32 s37, s37, 2', '2582258f'),
    ('s_or_b32 s36, s36, s37', '24252488'),
    ('s_add_u32 s36, s36, 1', '24812480'),
    ('s_bfe_u32 s38, s27, 0x4000c', '1bffa6930c000400'),
    ('v_mov_b32 v2, s36', '2402047e'),
    ('v_mov_b32 v3, s38', '2602067e'),
    ('buffer_store_dword v2, v1, s[32:35], 0 offen', '001070e001020880'),
    ('buffer_store_dword v3, v1, s[32:35], 0 offen offset:4', '041070e001030880'),
    ('s_cmp_eq_u32 s25, 0', '198006bf'),
    ('s_cbranch_scc0 4', '040084bf'),  # over the next two instructions (4 dwords)
    ('v_mov_b32 v4, 0xdeadbeef', 'ff02087eefbeadde'),
    ('buffer_store_dword v4, v1, s[32:35], 0 offen offset:8', '081070e001040880'),
    ('s_cmp_lg_u32 s25, 0', '198007bf'),
    ('s_cbranch_scc0 4', '040084bf'),  # not taken: the view is not empty, so the store of 0x600df00d runs
    ('v_mov_b32 v8, 0x600df00d', 'ff02107e0df00d60'),
    ('buffer_store_dword v8, v1, s[32:35], 0 offen offset:16', '101070e001080880'),
    # The SCC of a replaced field read is its result != 0: base 0 skips the store of word 5, width 8 runs that of word 6.
    ('s_bfe_u32 s39, s27, 0x4000c', '1bffa7930c000400'),
    ('s_cbranch_scc0 2', '020084bf'),
    ('buffer_store_dword v3, v1, s[32:35], 0 offen offset:20', '141070e001030880'),
    ('s_and_b32 s40, s26, 0x3fff', '1aff2887ff3f0000'),
    ('s_cbranch_scc0 2', '020084bf'),
    ('buffer_store_dword v2, v1, s[32:35], 0 offen offset:24', '181070e001020880'),
    # The _i32 forms of both emptiness tests: neither branch is taken, so words 7 and 8 get 0x600df00d.
    ('s_cmp_eq_i32 s25, 0', '198000bf'),
    ('s_cbranch_scc1 2', '020085bf'),
    ('buffer_store_dword v8, v1, s[32:35], 0 offen offset:28', '1c1070e001080880'),
    ('s_cmp_lg_i32 s25, 0', '198001bf'),
    ('s_cbranch_scc0 2', '020084bf'),
    ('buffer_store_dword v8, v1, s[32:35], 0 offen offset:32', '201070e001080880'),
    ('v_mov_b32 v6, 1', '81020c7e'),
    ('v_mov_b32 v7, 1', '81020e7e'),
    ('image_load v5, v[6:7], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D', '080100f006050600'),
    ('s_waitcnt vmcnt(0)', '703f8cbf'),
    ('buffer_store_dword v5, v1, s[32:35], 0 offen offset:12', '0c1070e001050880'),
    ('s_endpgm', '000081bf'),
]
# Mutants: line -> (replacement assembly, replacement words)
MUTANTS = {
    'scc1': ('s_cbranch_scc0 4', ('s_cbranch_scc1 4', '040085bf')),
    'mask': ('s_and_b32 s37, s26, 0x3fff', ('s_and_b32 s37, s26, 0x3ff', '1aff2587ff030000')),
    'format': ('s_bfe_u32 s36, s25, 0x2001e', ('s_bfe_u32 s36, s25, 0x90014', '19ffa49314000900')),
    'no-image': ('image_load v5, v[6:7], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D', None),
}
# What each translation control must say (the existing refusal of a numeric read of a descriptor word).
REFUSALS = {'mask': 'unbound numeric SGPR s26', 'format': 'unbound numeric SGPR s25',
            'no-image': 'unbound numeric SGPR s25'}


def program(mutant=None):
    out = b''
    pending = mutant
    for line, words in PROGRAM:
        # A mutant replaces the first line it names; `s_cbranch_scc0 4` occurs twice.
        if pending and MUTANTS[pending][0] == line:
            replacement = MUTANTS[pending][1]
            words = replacement[1] if replacement else ''
            pending = None
        out += bytes.fromhex(words)
    assert pending is None, mutant
    return out


def bits(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


# The program as HLSL: the entry words are b0 (width - 1, base mip); the texel is read from the view's mip 0.
IMAGE_HLSL = """cbuffer Entry : register(b0) { uint4 field; };  // two root constants, then width - 1 and the base mip
Texture2D<float> r0 : register(t0);
RWByteAddressBuffer w0 : register(u0);
[numthreads(8, 1, 1)] void main()
{
    const uint lo = field.z & 3, hi = (field.z >> 2) & 0x3fff;
    w0.Store(0, ((hi << 2) | lo) + 1);
    w0.Store(4, field.w & 15);
    w0.Store(12, asuint(r0.Load(int3(1, 1, 0))));
    w0.Store(16, 0x600df00d);
    if ((field.w & 15) != 0) w0.Store(20, field.w & 15);
    if (hi != 0) w0.Store(24, ((hi << 2) | lo) + 1);
    w0.Store(28, 0x600df00d);
    w0.Store(32, 0x600df00d);
}
"""
LG_MARKER = 0x600df00d


def expected(width, base, texel, marker=SENTINEL):
    words = [SENTINEL] * WORDS
    # Words 4-6: the s_cmp_lg_u32 store, then base and width stored only when the field read's SCC (result != 0) is 1.
    # Words 7 and 8: the stores after s_cmp_eq_i32 and s_cmp_lg_i32 on a non-empty view.
    words[:9] = [width, base, marker, bits(texel), LG_MARKER, base or SENTINEL,
                 width if ((width - 1) >> 2) & 0x3fff else SENTINEL, LG_MARKER, LG_MARKER]
    return words


def assemble(llvm_mc, source):
    from startup_flat_param_check import assemble as run
    return run(llvm_mc, source)


def check_binary(llvm_mc):
    for line, words in PROGRAM:
        built = assemble(llvm_mc, line + '\n').hex()
        assert built == words, f'{line}: assembled {built}, recorded {words}'
    for name, (_, replacement) in MUTANTS.items():
        if replacement:
            built = assemble(llvm_mc, replacement[0] + '\n').hex()
            assert built == replacement[1], f'{name}: {replacement[0]}: assembled {built}, recorded {replacement[1]}'
    print('startup_compute_dispatch_image_fields binary: fixture words match llvm-mc')


def publish(compile_dxil, sdk, cache, key, expect_failure=False):
    result = subprocess.run([compile_dxil, sdk, cache.parent / 'native', 'gfx1013-direct-cs@0',
                             '--requests', cache, cache], capture_output=True, text=True, timeout=60)
    manifest = cache / f'{key}.txt'
    if expect_failure:
        assert result.returncode != 0 and not manifest.exists(), (result.stdout, result.stderr)
        return result
    assert result.returncode == 0 and manifest.is_file(), (result.stdout, result.stderr)
    text = manifest.read_text()
    assert not (cache / f'{key}.cs.hlsl').exists(), 'expected native publication'
    return manifest, text


def check_manifest(text):
    found = text.splitlines()
    for line in (INPUT_LINE, OUTPUT_LINE, *MANIFEST_FIELDS):
        assert found.count(line) == 1, (line, text)
    assert found.index('udsrc 2 imgwidth 0') + 1 == found.index('udsrc 3 imgbase 0')


def check_compiler(compile_dxil, sdk):
    with TemporaryDirectory() as directory:
        cache = Path(directory) / 'cache'
        cache.mkdir()
        key = write_request(cache, program(), STATE, root=root_blob(table_range=True))
        _, text = publish(compile_dxil, sdk, cache, f'{key:016x}')
        check_manifest(text)
        for name, reason in REFUSALS.items():
            mutant = Path(directory) / name
            mutant.mkdir()
            work = mutant / 'cache'
            work.mkdir()
            key = write_request(work, program(name), STATE, root=root_blob(table_range=True))
            result = publish(compile_dxil, sdk, work, f'{key:016x}', expect_failure=True)
            assert reason in result.stderr + result.stdout, (name, reason, result.stdout, result.stderr)
        # The scc1 mutant is a program the translator accepts; only its run tells it from the original.
        mutant = Path(directory) / 'scc1'
        mutant.mkdir()
        work = mutant / 'cache'
        work.mkdir()
        key = write_request(work, program('scc1'), STATE, root=root_blob(table_range=True))
        _, text = publish(compile_dxil, sdk, work, f'{key:016x}')
        check_manifest(text)
    print('startup_compute_dispatch_image_fields compile: PASS')


def hlsl_program(sdk, cache, key):
    source = cache / 'image.hlsl'
    source.write_text(IMAGE_HLSL)
    result = subprocess.run([Path(sdk) / 'dxc.exe', '-T', 'cs_6_0', '-E', 'main', '-Fo', cache / f'{key}.cs.cso', source],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def check_words(got, want, label):
    first = next(((i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
    if first is not None:
        word, actual, wanted = first
        raise AssertionError(f'{label}: word {word} expected {wanted:08x}, read {actual:08x} '
                             f'({sum(a != b for a, b in zip(got, want))} words differ)')


def check(compile_dxil, consumer, sdk, work, adapter):
    cache, env = prepare_case(work, adapter)
    env.pop('X2W_NATIVE_SHADERS', None)
    env.pop('X2W_NATIVE_SHADERS_ONLY', None)
    (work / 'program').write_bytes(program())
    (work / 'state').write_bytes(STATE)
    untouched = [SENTINEL] * WORDS
    want = expected(8, 1, 105.0)
    assert want != untouched and want[2] == SENTINEL

    got, result = dispatch(work, consumer, env, MODE, probe=True)
    check_words(got, untouched, 'before translation')
    assert len(lines(result, 'Dispatch(3, 2, 2) refused: no translation')) == 1, result.stderr[-3000:]
    [request] = cache.glob('req_*.c67')
    key = request.stem.removeprefix('req_')
    manifest, text = publish(compile_dxil, sdk, cache, key)
    check_manifest(text)
    if adapter == 'warp':
        hlsl_program(sdk, cache, key)

    def clean(result, label):
        errors = [line for line in lines(result, 'x2w-d3d12-debug ') if ' sev=0 ' in line or ' sev=1 ' in line]
        assert not errors, (label, errors[0])

    got, result = dispatch(work, consumer, env, MODE)
    check_words(got, want, 'width, base, empty check and texel')
    assert len(lines(result, 'Dispatch(3, 2, 2) translated')) == 1 and not lines(result, 'refused'), result.stderr[-3000:]
    clean(result, MODE)
    layers = lines(result, 'x2w-d3d12 debug layer: ')
    assert layers and '0x00000000' in layers[0], ('debug layer not enabled', layers)
    print(f'{adapter}: width 8 (mip 0 of the texture, not the view\'s 4), base 1, the empty-check store skipped and '
          f'texel 105.0 match; debug layer: enabled, no error message', flush=True)

    # A view without a description starts at mip 0: base 0 and the texel (1, 1) of mip 0.
    got, result = dispatch(work, consumer, env, MODE + '-undescribed')
    check_words(got, expected(8, 0, 9.0), 'undescribed view')
    assert len(lines(result, 'Dispatch(3, 2, 2) translated')) == 1, result.stderr[-3000:]
    clean(result, MODE + '-undescribed')

    # The entry words are the manifest's: an image source over a buffer slot is not a texture input and must be refused
    # when the manifest is read, and the output stays untouched.
    original = text
    manifest.write_bytes(original.replace('udsrc 2 imgwidth 0', 'udsrc 2 stride 0').encode())
    got, result = dispatch(work, consumer, env, MODE)
    check_words(got, untouched, 'manifest rewritten to stride')
    assert not lines(result, 'Dispatch(3, 2, 2) translated'), result.stderr[-3000:]
    manifest.write_bytes(original.replace('udsrc 2 imgwidth 0', 'udsrc 2 imgwidth 1').encode())
    got, result = dispatch(work, consumer, env, MODE)
    check_words(got, untouched, 'manifest names a missing SRV')
    assert not lines(result, 'Dispatch(3, 2, 2) translated'), result.stderr[-3000:]
    manifest.write_bytes(original.encode())
    got, result = dispatch(work, consumer, env, MODE)
    check_words(got, want, 'restored manifest')

    if adapter == 'hardware':
        # With the branch inverted the store runs: the sentinel word is written, so the skipped store above was the null
        # check's constant and not a dead store.
        (work / 'program').write_bytes(program('scc1'))
        got, result = dispatch(work, consumer, env, MODE)
        # The request is keyed by the program, so a new key needs its own publication.
        if lines(result, 'refused: no translation'):
            [request] = [p for p in cache.glob('req_*.c67') if p.stem.removeprefix('req_') != key]
            publish(compile_dxil, sdk, cache, request.stem.removeprefix('req_'))
            got, result = dispatch(work, consumer, env, MODE)
        check_words(got, expected(8, 1, 105.0, MARKER), 'branch inverted')
        print('hardware: with s_cbranch_scc1 the store runs and word 2 is 0xdeadbeef', flush=True)

        # The in-process route (X2W_NATIVE_SHADERS) fills the same entry words from the program's own bindings.
        native = work / 'inprocess'
        native.mkdir()
        _, env = prepare_case(native, adapter)
        env.update(X2W_NATIVE_SHADERS=sdk, X2W_NATIVE_SHADERS_ONLY='1')
        (native / 'program').write_bytes(program())
        (native / 'state').write_bytes(STATE)
        got, result = dispatch(native, consumer, env, MODE)
        check_words(got, want, 'in-process translation')
        assert len(lines(result, 'translated natively: 4 entry values, 1 inputs, 1 outputs')) == 1, result.stderr[-3000:]
        assert len(lines(result, 'Dispatch(3, 2, 2) translated')) == 1, result.stderr[-3000:]
        clean(result, 'in-process translation')
        print('hardware: the in-process translation fills the same words (4 entry values, 1 input, 1 output)', flush=True)
    print(f'{adapter}: the manifest rewritten to a buffer source or a missing SRV is refused with the output untouched',
          flush=True)


def main(compile_dxil, consumer, renderer, sdk, adapter):
    if adapter == 'hardware':
        wave = render(renderer, adapter, '--shader-wave32')
        assert wave.returncode == 0, wave.stdout + wave.stderr
    with TemporaryDirectory() as directory:
        check(compile_dxil, consumer, sdk, Path(directory) / adapter, adapter)
    print(f'startup_compute_dispatch_image_fields: PASS on {adapter}')


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'compile':
        check_compiler(*sys.argv[2:])
    elif len(sys.argv) == 3 and sys.argv[1] == 'binary':
        check_binary(sys.argv[2])
    elif len(sys.argv) == 6 and sys.argv[5] in ('warp', 'hardware'):
        main(*sys.argv[1:])
    else:
        sys.exit(__doc__)
