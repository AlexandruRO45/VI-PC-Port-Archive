"""A D16 sample input published as a runtime manifest for direct compute (#3224).

usage:
  startup_compute_d16_sample_srv_check.py compile <compile_dxil> <sdk>
  startup_compute_d16_sample_srv_check.py <compile_dxil> <startup_stream_consumer> <offscreen_check> <sdk> <warp|hardware>

Case A of startup_gfx2hlsl_compute_check.py with one D16 image operation spliced before its store: the
sampled f32 texel is packed to binary16 (round to nearest even) in the low half of v12 and XORed
into every stored word. The translator lowers the operation to ComputeViewKind::d16_sample_srv, and
format_compute_runtime_manifest publishes it as `srv 1 tex<dim> table 1 64`, the same line a plain texture
input gets, so the runtime binds the title's view the same way:

- 1d: a level-zero sample at the centre of texel 5 of the 8-texel R32_FLOAT texture (1.5);
- 2d: a level-zero sample at the centre of texel (1, 0) of the 2x1 R32_FLOAT texture (2.5);
- 2da: a level-zero sample at the centre of texel (1, 2, relative slice 2) of the 4x4x6 texture, whose view starts at slice 1 (14.5);
- 3d: a level-zero sample at the centre of texel (3, 1, 2) of the 4x4x4 texture (10.0).

The 2D case also runs a dmask:0x3 sample from the 2x1 RGBA8_UNORM texture (consumer mode
dispatch-sampled-2x1): the right texel at (0.75, 0.5) holds R = 1.0 and G = 64/255, so the packed word is
0x34043c00 (RNE(1.0) = 0x3c00 in the low half, RNE(64/255) = 0x3404 shifted into the high half), pinning
the two-channel pack and the `<< 16` second-half shift in src/gfx1013_direct_compute.inl. Note:
truncating 64/255 to binary16 also gives 0x3404, so this case pins the packing, not RNE against
truncation for G. It reuses the 2D refusal structure (unbound view, tex1d/tex3d manifest mutants).

The operation is a level-zero sample in every dimension: the native decoder only admits D16 on sample
opcodes, so an image_load with d16 is refused.

The Python translator refuses a compute D16 image load (`compute d16 image load requires validated SRV
formats`), so both the controls and the dispatches publish through compile_dxil --requests, the native
translator, as startup_compute_half_buffer_uav_check.py does; no .cs.hlsl fallback is published.
The native compiler refuses a descriptor at a table offset that is not 32-byte aligned, so the programs
load their descriptors with two dwordx4 loads (input SRV at byte 0, output UAV at byte 32, texture at
byte 64) and the dispatches set X2W_TEST_RECORDS32=1 so the consumer places the output descriptor at
byte 32; the published manifest must name `uav 0 table 1 32` alongside `srv 0 buf table 1 0`.
Case A's (2, 3, 4) group is 24 threads, a partial wave under WaveSize(32) that fails
WaveActiveBallot(true) on WARP 1.0.22 (#3160), so no store reaches the UAV; the fixture therefore uses
a full 32-thread wave (8, 4, 1) with 3x3x1 groups, and the dispatches set X2W_TEST_FULL_WAVE=1 so the
consumer dispatches 3x3x1 groups instead of its default 3x2x2. The index is
(tgid_x + 3 * tgid_y) * 32 + (v0 + 8 * v1), so 9 groups x 32 threads cover the same 288 words with
the same 32 trailing sentinels.

Per dimension, before translation the dispatch is refused with "no translation" and writes nothing; after
publishing, all 320 words equal case A's words XORed with the packed half on the 288 written words (the rest
keep the sentinel). Controls, each refused with one logged reason and an untouched output: the title's view
is of another dimension (-mismatch), the view has no description (-undescribed), the view does not fit its
texture (-clamped), and the published manifest line rewritten to another dimension (the runtime must read
the manifest's dimension, not the title's). The 2D case has no -mismatch/-undescribed/-clamped consumer
mode, so it uses the unbound view instead and the same manifest mutants. The compile controls also refuse
cube D16 reads, a legacy 2D D16 load, a D16 load without a format-aware runtime manifest
and an a16 D16 sample by name.
A failure after publication prints the refused: line, the x2w-d3d12-debug and x2w-draw compute lines
and the compute census, so it names whether the runtime refused the dispatch or ran it without writing.
Exit 77 when the adapter is not available.
"""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import startup_compute_dispatch_texture_check as T
import startup_gfx2hlsl_compute_check as C
from native_gather_lod_check import render
from startup_compute_dispatch_check import dispatch, lines, prepare_case
from startup_compute_translate_check import state_a, write_request
from startup_gfx2hlsl_compute_check import root_blob

DIM_FIELD = {'1D': 0, '2D': 1, '3D': 2, '2D_ARRAY': 5}
# Case A's s_load_dwordx8 puts the output UAV at table byte 16, which the native compiler refuses
# (unaligned descriptor table entry: every descriptor offset must be 32-byte aligned). Two dwordx4 loads
# put the input SRV at byte 0 and the output UAV at byte 32; the consumer moves the output descriptor
# there when X2W_TEST_RECORDS32=1. Case A has no branches across the prologue, so lengthening it by
# 8 bytes moves nothing else.
LOAD_X8 = bytes.fromhex('05030cf4' '000000fa')
LOADS_X4 = bytes.fromhex('050308f4' '000000fa' '050408f4' '200000fa')
STORE = bytes.fromhex('001070e004050480')  # buffer_store_dword v5, v4, s[16:19], 0 offen

# Case A's index sequence in WORDS_A: the local index is v3 = v1*2 + v0, then v3 = v2*6 + v3,
# and the group offset is s20 = (s7 + 3*s8 + 6*s9) * 24, with s7/s8/s9 the X/Y/Z group IDs.
# The full-wave program drops the Z axis (one group in Z, four lanes in Y): v3 = v1*8 + v0 and
# s20 = (s7 + 3*s8) * 32, so the word index is (tgid_x + 3 * tgid_y) * 32 + (v0 + 8 * v1).
INDEX_OLD = bytes.fromhex(
    '030043d5' '01050104'  # v_mad_u32_u24 v3, v1, 2, v0
    '030043d5' '020d0d04'  # v_mad_u32_u24 v3, v2, 6, v3
    '08831493'            # s_mul_i32 s20, s8, 3
    '14071480'            # s_add_u32 s20, s20, s7
    '09861593'            # s_mul_i32 s21, s9, 6
    '14151480'            # s_add_u32 s20, s20, s21
    '14981493'            # s_mul_i32 s20, s20, 24
    '1406064a')           # v_add_nc_u32 v3, s20, v3
INDEX_NEW = bytes.fromhex(
    '030043d5' '01110104'  # v_mad_u32_u24 v3, v1, 8, v0
    '08831493'            # s_mul_i32 s20, s8, 3
    '14071480'            # s_add_u32 s20, s20, s7
    '14a01493'            # s_mul_i32 s20, s20, 32
    '1406064a')           # v_add_nc_u32 v3, s20, v3


def with_full_wave_index(code):
    """Case A's index sequence rewritten for the (8, 4, 1) group; the old sequence must occur once."""
    assert code.count(INDEX_OLD) == 1, code.hex()
    return code.replace(INDEX_OLD, INDEX_NEW)


def splice_x4(*lines):
    """Case A with its descriptor loads split into aligned dwordx4 loads, and `lines` spliced before the store.

    Returns (code, splice_offset, spliced_block_bytes).
    """
    assert C.WORDS_A.count(LOAD_X8) == 1 and C.WORDS_A.count(STORE) == 1
    base = C.WORDS_A.replace(LOAD_X8, LOADS_X4)
    at = base.index(STORE)
    block = b''.join(bytes.fromhex(C.SPLICE[line]) for line in lines)
    return base[:at] + block + base[at:], at, len(block)
# name: (manifest word, image dim, texel coordinates, expected texel value, refusal word for the view,
#        manifest line, consumer mode)
KINDS = {
    '1d': ('tex1d', '1D', (5,), 1.5, '1D', 'srv 1 tex1d table 1 64', 'dispatch-texdim-1d'),
    '2d': ('tex2d', '2D', (1, 0), 2.5, '2D', 'srv 1 tex2d table 1 64', 'dispatch-sampled-depth'),
    '2da': ('tex2da', '2D_ARRAY', (1, 2, 2), 14.5, '2D array', 'srv 1 tex2da table 1 64', 'dispatch-texdim-2da'),
    '3d': ('tex3d', '3D', (3, 1, 2), 10.0, '3D', 'srv 1 tex3d table 1 64', 'dispatch-texdim-3d'),
}
FIRST_SLICE = {'1d': 0, '2d': 0, '2da': 1, '3d': 0}
_, _, RSRC2, _, _ = C.CASES['A']
# A full 32-thread wave: case A's (2, 3, 4) group is 24 threads, a partial wave under WaveSize(32)
# that hits the WARP 1.0.22 WaveActiveBallot(true) failure (#3160), so no store reaches the UAV.
# (8, 4, 1) with 3x3x1 groups covers the same 288 words, and the consumer dispatches 3x3x1
# groups when X2W_TEST_FULL_WAVE=1.
GROUP = (8, 4, 1)
GROUPS = (3, 3, 1)
WRITTEN = 32 * 3 * 3 * 1  # threads per group times groups; the words past them keep the sentinel
assert GROUP[0] * GROUP[1] * GROUP[2] == 32, GROUP
assert GROUPS[0] * GROUPS[1] * GROUPS[2] * 32 == WRITTEN, (GROUPS, WRITTEN)
assert (C.KEY, C.STRIDE) == (0x01234567, 0x9e3779b9), 'the consumer hard-codes case A'
STATE = state_a(GROUP, RSRC2)


def half_word(value):
    # Binary16 round-to-nearest-even of the texel value. The four dimension texels below are exact
    # in binary16, so for them this is not a rounding choice; 64/255 is not exact (0x3404).
    return struct.unpack('<H', struct.pack('<e', value))[0]


# Two-channel sample from the 2x1 RGBA8_UNORM texture (dispatch-sampled-2x1): the right texel holds
# R = 1.0 and G = 64/255, packed R-low / G-high, pinning the two-half pack and the << 16 shift.
DMASK3_PACKED = half_word(1.0) | (half_word(64 / 255) << 16)
assert DMASK3_PACKED == 0x34043c00, hex(DMASK3_PACKED)


def texel(kind, coordinates):
    if kind == '2d':
        return 2.5  # the consumer's dispatch-sampled-depth texture holds depths (1.0, 2.5)
    x, y, z = (*coordinates, 0, 0)[:3]
    return 0.25 * (x + 4 * y + 16 * (z + FIRST_SLICE[kind]) + 1)


def vmov(register, value):
    return bytes([0x80 + value, 0x02, register * 2, 0x7e]).hex()  # v_mov_b32_e32 v<register>, <inline constant>


SIZES = {'1d': (8,), '2d': (2, 1), '2da': (4, 4), '3d': (4, 4, 4)}


def sample_centers(kind, coordinates):
    """Normalized texel-centre coordinates for a level-zero sample; the 2D-array slice stays an
    unnormalized float index, as the translator only scales the spatial axes."""
    sizes = SIZES[kind]
    centers = [(coordinates[j] + 0.5) / sizes[j] for j in range(len(sizes))]
    if kind == '2da':
        centers.append(float(coordinates[2]))
    return centers


def fmov(register, value):
    bits = struct.unpack('<I', struct.pack('<f', value))[0]
    return bytes([0xff, 0x02, register * 2, 0x7e]).hex() + struct.pack('<I', bits).hex()


def program(kind, dmask=0x1):
    _, dim, coordinates, value, _, _, _ = KINDS[kind]
    assert texel(kind, coordinates) == value, (kind, texel(kind, coordinates))
    C.SPLICE.update({T.XOR: '05190a3a', 's_waitcnt vmcnt(0)': '703f8cbf'})
    # The native decoder only admits D16 on sample opcodes, so every dimension reads its texel with a
    # level-zero sample at its centre under the all-zero (wrap, point) sampler, as in the
    # texture-dimensions check.
    centers = sample_centers(kind, coordinates)
    registers = 'v8' if len(coordinates) == 1 else 'v[8:%d]' % (7 + len(coordinates))
    load = 'image_sample_lz v12, %s, s[24:31], s[20:23] dmask:0x%x dim:SQ_RSRC_IMG_%s d16' % (registers, dmask, dim)
    # dmask is word 0 bits [11:8] (tools/disasm_rdna2.py); the D16 bit is word 1 bit 31.
    C.SPLICE[load] = bytes([DIM_FIELD[dim] << 3, dmask, 0x9c, 0xf0]).hex() + '080ca680'
    moves = []
    for j, center in enumerate(centers):
        bits = struct.unpack('<I', struct.pack('<f', center))[0]
        move = 'v_mov_b32 v%d, 0x%08x' % (8 + j, bits)
        C.SPLICE[move] = fmov(8 + j, center)
        moves.append(move)
    steps = ['s_mov_b64 s[20:21], 0', 's_mov_b64 s[22:23], 0', 's_load_dwordx8 s[24:31], s[10:11], 0x40', *moves,
             's_waitcnt lgkmcnt(0)', load, 's_waitcnt vmcnt(0)', T.XOR]
    code, at, block_len = splice_x4(*steps)
    # The index rewrite shortens the code before the spliced block, so the block (and the
    # store) move by the length difference; the decoded window below must move with it.
    code = with_full_wave_index(code)
    at += len(INDEX_NEW) - len(INDEX_OLD)
    prologue = [i[3] for i in C.G.decode(code)[:4]]
    assert prologue == ['s_mov_b32 s10, s6', 's_mov_b32 s11, 0',
                        's_load_dwordx4 s[12:15], s[10:11], 0x0',
                        's_load_dwordx4 s[16:19], s[10:11], 0x20'], prologue
    decoded = [i[3].replace('_e32', '') for i in C.G.decode(code) if at <= i[0] < at + block_len]
    assert decoded == [step.replace('_e32', '') for step in steps], decoded
    return code


def publish(compile_dxil, sdk, cache, key, line):
    result = subprocess.run([compile_dxil, sdk, cache.parent / 'native', 'gfx1013-direct-cs@0',
                             '--requests', cache, cache], capture_output=True, text=True, timeout=30)
    manifest = cache / f'{key}.txt'
    assert result.returncode == 0 and manifest.is_file(), (result.stdout, result.stderr)
    text = manifest.read_text()
    assert line in text.splitlines(), text
    assert 'srv 0 buf table 1 0' in text.splitlines(), text
    assert 'uav 0 table 1 32' in text.splitlines(), text
    assert not (cache / f'{key}.cs.hlsl').exists(), 'expected native publication'


def check_compiler(compile_dxil, sdk):
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        for kind in KINDS:
            _, _, _, _, _, line, _ = KINDS[kind]
            cache = work / kind
            cache.mkdir()
            key = write_request(cache, program(kind), STATE, root=root_blob(table_range=True))
            publish(compile_dxil, sdk, cache, f'{key:016x}', line)
        # A two-channel sample publishes the same srv line, pinning the native compiler's acceptance
        # of dmask:0x3 with d16_sample_srv; the packed word itself is pinned by the GPU dispatch.
        cache = work / '2d-dmask3'
        cache.mkdir()
        key = write_request(cache, program('2d', dmask=0x3), STATE, root=root_blob(table_range=True))
        publish(compile_dxil, sdk, cache, f'{key:016x}', 'srv 1 tex2d table 1 64')
        # Cube D16 reads are refused by the decoder. The translator refuses packed A16 explicit samples.
        refusals = (
            ('image_sample_lz v12, v[8:10], s[24:31], s[20:23] dmask:0x1 dim:SQ_RSRC_IMG_CUBE d16',
             bytes([3 << 3, 1, 0x9c, 0xf0]).hex() + '080ca680', (0, 0, 0), True,
             'unsupported image dimension or D16', False),
            ('image_load v12, v[8:10], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_CUBE d16',
             bytes([3 << 3, 1, 0, 0xf0]).hex() + '080c0680', (1, 0, 0), False,
             'unsupported image dimension or D16', False),
            ('image_load v12, v[8:9], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D d16',
             '080100f0080c0680', (1, 0), False, 'unsupported image dimension or D16', True),
            ('image_load v12, v[8:9], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D d16',
             '080100f0080c0680', (1, 0), False, 'SRV kind d16_load_srv', False),
            ('image_sample_l v12, v8, s[24:31], s[20:23] dmask:0x1 dim:SQ_RSRC_IMG_2D a16 d16',
             '080190f0080ca6c0', (0,), True, 'packed image addressing', False),
        )
        for index, (load, encoding, coordinates, sampler, reason, legacy) in enumerate(refusals):
            C.SPLICE.update({T.XOR: '05190a3a', 's_waitcnt vmcnt(0)': '703f8cbf', load: encoding})
            C.SPLICE.update({'v_mov_b32 v%d, %d' % (8 + i, value): vmov(8 + i, value)
                             for i, value in enumerate(coordinates)})
            movs = ['v_mov_b32 v%d, %d' % (8 + i, value) for i, value in enumerate(coordinates)]
            prefix = ['s_mov_b64 s[20:21], 0', 's_mov_b64 s[22:23], 0'] if sampler else []
            code, _, _ = splice_x4('s_load_dwordx8 s[24:31], s[10:11], 0x40', *prefix, *movs,
                                   's_waitcnt lgkmcnt(0)', load, 's_waitcnt vmcnt(0)', T.XOR)
            # The aligned loads must be in place, or the program would stop at the descriptor-alignment
            # refusal before reaching the image refusal below.
            assert code[8:24] == LOADS_X4, code[:24].hex()
            cache = work / f'bad-{index}'
            cache.mkdir()
            if legacy:
                # Isolate the image from the direct-only arithmetic in the fixture prefix.
                code = bytes.fromhex(encoding + '000081bf')
            write_request(cache, code, STATE, root=root_blob(table_range=True))
            command = [compile_dxil, sdk, work / 'native']
            if legacy:
                request, = cache.glob('req_*.c67')
                command += ['gfx1013-compute-wave32@0', request, cache / 'legacy.cso']
            else:
                command += ['gfx1013-direct-cs@0', '--requests', cache, cache]
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            if reason == 'SRV kind d16_load_srv':
                assert result.returncode == 0 and 'no_manifest' in result.stdout and reason in result.stdout, result
                assert len(list(cache.glob('*.cs.cso'))) == 1, list(cache.iterdir())
            else:
                assert result.returncode and reason in result.stdout + result.stderr, (load, result.stdout, result.stderr)
                assert not list(cache.glob('*.cso')), list(cache.iterdir())
            assert not list(cache.glob('*.txt')), list(cache.iterdir())
    print('startup_compute_d16_sample_srv controls: 4 dimensions publish their srv line, a 2D dmask:0x3 '
          'sample publishes its srv line, and D16 dimension, legacy, manifest and A16 refusals passed')


def controls():
    """No-arg pure-Python controls: the full-wave program encoding, the dmask:0x3 pack and the texel model.

    The Python translator refuses the D16 sample itself (it needs validated SRV formats), so the
    [numthreads(8, 4, 1)] check runs on the same code without the spliced sample: the base program
    with the full-wave index, translated by the Python translator.
    """
    for kind in KINDS:
        code = program(kind)
        decoded = [i[3].replace('_e32', '') for i in C.G.decode(code)]
        assert 'v_mad_u32_u24 v3, v1, 8, v0' in decoded, decoded
        assert 's_mul_i32 s20, s20, 32' in decoded, decoded
        assert 'v_mad_u32_u24 v3, v2, 6, v3' not in decoded, decoded
        assert 's_mul_i32 s21, s9, 6' not in decoded, decoded
        assert 's_mul_i32 s20, s20, 24' not in decoded, decoded
        base, _, _ = splice_x4()
        pipe = C.G.ComputePipeline(with_full_wave_index(base), root_blob(table_range=True), RSRC2, GROUP)
        assert '[numthreads(8, 4, 1)]' in pipe.hlsl_cs(), pipe.hlsl_cs()
        assert 'group 8 4 1' in pipe.manifest().splitlines(), pipe.manifest()
    for kind, (_, _, coordinates, value, _, _, _) in KINDS.items():
        assert texel(kind, coordinates) == value, (kind, texel(kind, coordinates))
    assert DMASK3_PACKED == 0x34043c00, hex(DMASK3_PACKED)
    print('startup_compute_d16_sample_srv controls: the (8, 4, 1) program encodes the full-wave index, '
          'its HLSL names [numthreads(8, 4, 1)], the dmask:0x3 pack is 0x34043c00 and the texel model '
          'matches all four dimensions')


def check_words(got, want, label, result=None):
    first = next(((i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
    if first is not None:
        word, actual, expected_word = first
        # A translated dispatch that wrote the wrong words is as diagnostic as a refused one:
        # the draw lines carry the entry values the dispatch bound, so name them alongside the
        # mismatch instead of leaving the cause to a re-run.
        detail = (lines(result, 'x2w-draw compute '), result.stderr[-3000:]) if result is not None else ()
        raise AssertionError(f'{label}: word {word} expected {expected_word:08x}, read {actual:08x}', detail)


def assert_translated(result, label):
    # Before comparing words: an untouched output (the sentinel) only says the dispatch did not
    # write, not whether the runtime refused it after publication or ran it without the stores
    # reaching the output. Name the cause in the failure instead of hiding it behind check_words.
    # Print every line that can name it: the refused: line, the debug-layer lines, the draw lines
    # (pipeline translated/refused) and the compute census (first refusal and its descriptor words).
    translated = lines(result, 'Dispatch(3, 3, 1) translated')
    assert len(translated) == 1, (
        label, lines(result, 'refused: '), lines(result, 'x2w-d3d12-debug '),
        lines(result, 'x2w-draw compute '), lines(result, 'x2w-render compute census'), result.stderr[-3000:])


def check(compile_dxil, consumer, sdk, work, adapter, kind, dmask=0x1, packed=None, mode=None):
    name, dim, coordinates, value, refusal, line, kind_mode = KINDS[kind]
    mode = mode or kind_mode
    # The four dimensions pack one exact binary16 texel; the dmask:0x3 case packs two halves
    # (R low, G high) from the 2x1 RGBA8_UNORM texture, so its expectation is a whole word.
    if packed is None:
        bits = half_word(value)
        label = f'{kind} texel {value}'
        expectation = f'the packed half of texel {value}'
    else:
        bits = packed
        label = f'{kind} dmask:0x{dmask:x} texel (1.0, 64/255)'
        expectation = f'the packed word 0x{packed:08x} of the dmask:0x{dmask:x} texel (1.0, 64/255)'
    cache, env = prepare_case(work, adapter)
    env.pop('X2W_NATIVE_SHADERS', None)
    env.pop('X2W_NATIVE_SHADERS_ONLY', None)
    # The program loads the output UAV from table byte 32, so the consumer must place it there; the
    # full-wave program also needs 3x3x1 groups, so the consumer dispatches those instead of its
    # default 3x2x2 (a 24-thread partial wave fails WaveActiveBallot(true) on WARP 1.0.22, #3160).
    env['X2W_TEST_RECORDS32'] = '1'
    env['X2W_TEST_FULL_WAVE'] = '1'
    (work / 'program').write_bytes(program(kind, dmask))
    (work / 'state').write_bytes(STATE)
    untouched, plain = [C.SENTINEL] * C.WORDS, C.expected('A')
    assert plain[WRITTEN:] == untouched[WRITTEN:]
    expected = [word ^ bits for word in plain[:WRITTEN]] + plain[WRITTEN:]

    got, result = dispatch(work, consumer, env, mode, probe=True)
    check_words(got, untouched, 'before translation', result)
    assert len(lines(result, 'Dispatch(3, 3, 1) refused: no translation')) == 1, result.stderr[-3000:]
    [request] = cache.glob('req_*.c67')
    key = request.stem.removeprefix('req_')
    publish(compile_dxil, sdk, cache, key, line)

    got, result = dispatch(work, consumer, env, mode)
    assert_translated(result, label)
    check_words(got, expected, label, result)
    layer = T.clean(result)
    assert sum(a != b for a, b in zip(got, plain)) == WRITTEN, 'the packed value must change every written word'

    def refused(label, control_mode, reason):
        got, result = dispatch(work, consumer, env, control_mode)
        logged = lines(result, 'refused: ')
        assert got == untouched and len(logged) == 1 and logged[0].endswith('refused: ' + reason), (
            label, logged, result.stderr[-3000:])
        assert not lines(result, 'Dispatch(3, 3, 1) translated'), label
        errors = [line for line in lines(result, 'x2w-d3d12-debug ') if ' sev=0 ' in line or ' sev=1 ' in line]
        assert not errors, (label, errors[0])

    if kind == '2d':
        refused('unbound view', 'dispatch-sampled-unbound',
                'an input texture entry is not the token of a shader resource view')
        others = ('tex1d', 'tex3d')
    else:
        refused('view dimension', mode + '-mismatch', f'an input texture view is not {refusal}')
        refused('no description', mode + '-undescribed',
                f'an input {refusal} texture has no recorded view description')
        refused('view does not fit', mode + '-clamped', 'an input texture view does not fit its texture')
        others = ('tex2d', 'tex1d' if kind != '1d' else 'tex3d')

    # Mutants: the dimension is the manifest's. The title's view is of this kind, so another name must be refused.
    manifest = cache / f'{key}.txt'
    original = manifest.read_text()
    for other in others:
        reason = {'tex1d': 'an input texture view is not 1D', 'tex2d': 'an input texture view is not 2D',
                  'tex3d': 'an input texture view is not 3D'}[other]
        assert original.count(line) == 1, original
        manifest.write_bytes(original.replace(line, line.replace(name, other)).encode())
        refused('manifest ' + other, mode, reason)
    manifest.write_bytes(original.encode())
    got, result = dispatch(work, consumer, env, mode)
    assert_translated(result, label + ' after restoring the manifest')
    check_words(got, expected, f'{kind} after restoring the manifest', result)
    print(f'{adapter}: {kind}: {C.WORDS} words match {expectation} ({WRITTEN} written words '
          f'changed); wrong-dimension, undescribed and out-of-fit views and manifest lines rewritten to another '
          f'dimension are each refused with the output untouched; debug layer: {layer}', flush=True)


def main(compile_dxil, consumer, renderer, sdk, adapter):
    wave = render(renderer, adapter, '--shader-wave32')
    assert wave.returncode == 0, wave.stdout + wave.stderr
    with tempfile.TemporaryDirectory() as directory:
        for kind in KINDS:
            check(compile_dxil, consumer, sdk, Path(directory) / kind, adapter, kind)
        check(compile_dxil, consumer, sdk, Path(directory) / '2d-dmask3', adapter, '2d',
              dmask=0x3, packed=DMASK3_PACKED, mode='dispatch-sampled-2x1')
    print(f'startup_compute_d16_sample_srv: PASS on {adapter}')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        controls()
    elif len(sys.argv) >= 2 and sys.argv[1] == 'compile':
        check_compiler(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
