"""Check direct D16 image load packing and refusal paths in source-built shaders."""
import re
from pathlib import Path
import subprocess
import sys
import tempfile

from native_direct_container_check import compute, patched_pixel, vertex, words
from native_direct_mesh_check import TRIANGLE_LAYOUT, triangle


MESH_LAYOUT = TRIANGLE_LAYOUT + '\nconstants 21 0 1\nresource_heap 23\nvalidate_uint_heap_reads'
HEAP_SETUP = [
    0xbe9e0317, 0xbe9f0380,           # heap base and zero high word
    0x8f148515,                      # s20 = s21 << 5
    0xf40c080f, 0x28000000,          # s_load_dwordx8 s[32:39], s[30:31], s20
    0x9394ff23, 0x4000c, 0x7e100214, # v8 = base mip from descriptor word 3
]
TABLE_SETUP = [
    0xbe810380, 0xf40c0800, 0xfa000000,  # s_load_dwordx8 s[32:39], s[0:1], 0
    0x7e100285, 0x7e120286, 0x7e280287,  # v8=5, v9=6, v20=7
]
END = 0xbf810000
WAIT = 0xbf8c3f70
SENTINELS = (41, 42, 43, 44)
SEED = [0x7e000280 | ((10 + j) << 17) | value for j, value in enumerate(SENTINELS)]
SSA = r'%[\w.]+'


def image(mask=15, *, op=0, dim=0, dst=10, addr=8, mod=0, data_mod=0):
    return [0xf0001000 | (op << 18) | (mask << 8) | (dim << 3) | mod,
            0x80080000 | (dst << 8) | addr | data_mod]


def mesh(load, *, narrowed=False, setup=HEAP_SETUP, destination=(10, 11, 12, 13)):
    work = [*load, WAIT]
    if narrowed:
        # v_cmpx_eq_u32 1, v0; s_cbranch_execz over the load; restore EXEC.
        work = [0x7da40081, 0xbf880000 | len(work), *work, 0xbefe04c1]
    to_float = [0x7e000c00 | (j << 17) | (256 + src) for j, src in enumerate(destination)]
    program = triangle()
    return words(*setup, *program[:11], *SEED, *work, *to_float, program[11], 0x03020100, *program[13:])


def pixel(load):
    prefix = [*TABLE_SETUP, *SEED, *load, WAIT]
    return patched_pixel(len(prefix), prefix, table=True, export=(0xf800180f, 0x0d0c0b0a))


def compute_shader(load):
    program = [
        *TABLE_SETUP, *SEED, *load, WAIT,
        0xf4080a00, 0xfa000020,       # s_load_dwordx4 s[40:43], s[0:1], 32
        0xe0781000, 0x800a0a00,       # buffer_store_dwordx4 v[10:13], off, s[40:43], 0
        END,
    ]
    return compute(words(*program), table=True)


def result_words(ir, mask):
    defs = dict(re.findall(rf'({SSA}) = ([^\n]+)', ir))
    load, = [ref for ref, expr in defs.items() if '@dx.op.textureLoad.f32(' in expr]
    components = [ch for ch in range(4) if mask & (1 << ch)]
    extracts = {int(match[1]): ref for ref, expr in defs.items()
                if (match := re.fullmatch(rf'extractvalue %dx.types.ResRet.f32 {re.escape(load)}, (\d)', expr))}
    assert sorted(extracts) == components, (mask, extracts, ir)

    def find(expr):
        ref, = [ref for ref, rhs in defs.items() if rhs == expr]
        return ref

    def match_expr(pattern):
        ref, = [ref for ref, rhs in defs.items() if re.fullmatch(pattern, rhs)]
        return ref

    # Identify the existing RNE conversion through the extracted channel,
    # sign path, and nearest-even significand rounding.
    halves = []
    for ch in components:
        bits = find(f'bitcast float {extracts[ch]} to i32')
        sign = find(f'and i32 {find(f"lshr i32 {bits}, 16")}, 32768')
        mag = find(f'and i32 {bits}, 2147483647')
        adjusted = find(f'sub i32 {mag}, 939524096')
        odd = find(f'and i32 {find(f"lshr i32 {adjusted}, 13")}, 1')
        bias = match_expr(rf'add i32 {SSA}, {re.escape(odd)}')
        bias_base = defs[bias].split(', ', 1)[0].removeprefix('add i32 ')
        assert defs[bias_base] == 'sub i32 4096, 1', ir
        rounded = find(f'lshr i32 {find(f"add i32 {adjusted}, {bias}")}, 13')
        assert any(expr.endswith(f', i32 {rounded}') for expr in defs.values()), ir
        halves.append(match_expr(rf'or i32 {SSA}, {re.escape(sign)}'))
    packed = [find(f'or i32 {low}, {find(f"shl i32 {high}, 16")}')
              for low, high in zip(halves[::2], halves[1::2])]
    if len(halves) % 2:
        packed.append(halves[-1])
    return defs, packed


def check_graphics(ir, mask, *, narrowed=False, stage='mesh'):
    defs, packed = result_words(ir, mask)
    method = 'storeVertexOutput' if stage == 'mesh' else 'storeOutput'
    exports = re.findall(rf'@dx\.op\.{method}\.f32\(i32 \d+, i32 \d+, i32 0, i8 (\d), float ([^,)]+)', ir)
    assert [int(col) for col, _ in exports] == list(range(len(SENTINELS))), ir
    for col, (_, value) in enumerate(exports):
        export = re.fullmatch(r'bitcast i32 (\S+) to float', defs[value])
        assert export, ir
        bits = export[1]
        if stage == 'mesh':
            reg = re.fullmatch(r'bitcast float (\S+) to i32', defs[bits])
            assert reg, ir
            source = re.fullmatch(r'uitofp i32 (\S+) to float', defs[reg[1]])
            assert source, ir
            bits = source[1]
        if col >= len(packed):
            assert bits == str(SENTINELS[col]), ir
        elif narrowed:
            merge = re.fullmatch(rf'phi i32 \[ {SENTINELS[col]}, %mesh_empty\d+ \], '
                                 rf'\[ ({SSA}), %mesh_done\d+ \]', defs[bits])
            assert merge, ir
            select = re.fullmatch(rf'select i1 ({SSA}), i32 {re.escape(packed[col])}, i32 {SENTINELS[col]}',
                                  defs[merge[1]])
            assert select and re.fullmatch(rf'icmp eq i32 1, {SSA}', defs[select[1]]), ir
        else:
            assert bits == packed[col], ir


def main():
    compiler, sdk, build = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory(prefix='native-mesh-image-d16-', dir=build) as tmp:
        work = Path(tmp)
        root_source = work / 'root.hlsl'
        root_source.write_text('#define RS "RootConstants(num32BitConstants=1,b0)"', encoding='ascii')
        root = work / 'mesh.root'
        subprocess.run([sdk / 'dxc.exe', '-T', 'rootsig_1_1', '-E', 'RS', '-Fo', root, root_source],
                       check=True, timeout=10)
        root_bytes = root.read_bytes()

        def run(name, profile, shader, *, refusal=None, heap=True, frontend_hit=False):
            source = work / (name + '.m57')
            binary = source.with_suffix('.dxil')
            if profile == 'gfx1013-raw-ms':
                layout = MESH_LAYOUT + ('\ntexture_heap_slot_map' if heap else '')
                source.with_suffix('.mslayout').write_text(layout, encoding='ascii')
                source.with_suffix('.root').write_bytes(root_bytes)
            source.write_bytes(shader)
            result = subprocess.run([compiler, sdk, work / 'cache', profile, source, binary],
                                    capture_output=True, text=True, timeout=20)
            if refusal:
                assert result.returncode and refusal in result.stderr and not binary.exists(), (name, result.stderr)
                return ''
            assert result.returncode == 0, (name, result.stdout, result.stderr)
            if profile == 'gfx1013-raw-ms':
                assert 'requires_mesh_texture1d_float_exact_srv' in result.stdout, result.stdout
            if frontend_hit:
                assert 'frontend_cache_hit=1' in result.stdout, result.stdout
            return subprocess.check_output([sdk / 'dxc.exe', '-dumpbin', binary], text=True, timeout=10)

        ms = 'gfx1013-raw-ms'
        cs = 'gfx1013-container-cs'
        ps = 'gfx1013-container-ps'
        for mask in (1, 3, 5, 7, 15):
            check_graphics(run(f'mesh-{mask:x}', ms, mesh(image(mask))), mask)
        check_graphics(run('mesh-narrowed', ms, mesh(image(), narrowed=True)), 15, narrowed=True)
        edge = mesh(image(3, dst=255), destination=(255, 11, 12, 13))
        check_graphics(run('mesh-v255', ms, edge), 3)
        mip_setup = [*HEAP_SETUP, 0x7e120283, 0x7e280284]  # v9 = 3, v20 = 4
        for name, load, level in (('mesh-mip', image(5, op=1), 3),
                                  ('mesh-mip-nsa', image(5, op=1, mod=2) + [20], 4)):
            ir = run(name, ms, mesh(load, setup=mip_setup))
            check_graphics(ir, 5)
            assert re.search(rf'@dx\.op\.textureLoad\.f32\(i32 66, %dx\.types\.Handle {SSA}, '
                             rf'i32 {level}, i32 {SSA},', ir), ir

        for dim in (0, 2, 4, 5):
            load = image(5, op=1, dim=dim, mod=2) + [9 | (20 << 8) | (8 << 16)]
            check_graphics(run(f'pixel-mip-dim{dim}', ps, pixel(load)), 5, stage='pixel')
        packed_address = image(3, dim=1, data_mod=0x40000000)
        check_graphics(run('pixel-a16', ps, pixel(packed_address)), 3, stage='pixel')

        vs_load = image(3, dim=1)
        vs = vertex(program=[*TABLE_SETUP, *SEED, *vs_load, WAIT, 0xf80008cf, 0x0d0c0b0a, END], table=True)
        check_graphics(run('vertex-load', 'gfx1013-container-vs', vs), 3, stage='vertex')

        for op in (0, 1):
            load = image(op=op, dim=1, mod=2, addr=8) + [9 | (20 << 8)]
            ir = run(f'pixel-{op}', ps, pixel(load))
            check_graphics(ir, 15, stage='pixel')
            level = 7 if op else 0
            assert re.search(rf'@dx\.op\.textureLoad\.f32\(i32 66, %dx\.types\.Handle {SSA}, '
                             rf'i32 {level}, i32 5, i32 6, i32 undef,', ir), ir
            compute_case = compute_shader(load)
            ir = run(f'compute-{op}', cs, compute_case)
            assert run(f'compute-{op}-cached', cs, compute_case, frontend_hit=True) == ir
            defs, packed = result_words(ir, 15)
            store = re.search(rf'@dx\.op\.rawBufferStore\.i32\(i32 140, %dx\.types\.Handle {SSA}, '
                              rf'i32 {SSA}, i32 undef, (.*), i8 15, i32 4\)', ir)
            assert store, ir
            values = store[1].split(', ')
            assert len(values) == 4, ir
            for col, value in enumerate(values):
                address = f'%r{266 + col}'
                assert defs[value.removeprefix('i32 ')] == f'load i32, i32* {address}, align 4', ir
                writes = re.findall(rf'store i32 (\S+), i32\* {address}, align 4', ir)
                assert re.fullmatch(rf'select i1 {SSA}, i32 {SENTINELS[col]}, i32 {SSA}', defs[writes[0]]), ir
                if col < len(packed):
                    assert len(writes) == 2 and re.fullmatch(
                        rf'select i1 {SSA}, i32 {re.escape(packed[col])}, i32 {SSA}', defs[writes[1]]), ir
                else:
                    assert len(writes) == 1, ir

        decode = 'unsupported image dimension or D16'
        overflow = 'image destination overflow'
        operands = 'unsupported mesh image load operands'
        for name, load, refusal in (
            ('atomic', image(op=0x11), decode),
            ('gather', image(1, op=0x47, dim=1), decode),
            ('cube', image(dim=3), decode),
            ('msaa', image(dim=6), decode),
            ('empty', image(0), operands),
            ('overflow', image(dst=255), 'mesh image load destination overflow'),
            ('tfe', image(mod=0x10000), operands),
            ('lwe', image(mod=0x20000), operands),
            ('r128', image(mod=0x8000), operands),
            ('a16', image(data_mod=0x40000000), operands),
            ('wrong-dimension', image(dim=1), 'remapped Texture1D heap contract'),
        ):
            run(f'bad-{name}', ms, mesh(load), refusal=refusal)
        overwritten = [*HEAP_SETUP[:5], 0xbea70380, *HEAP_SETUP[5:]]
        run('bad-overwritten', ms, mesh(image(), setup=overwritten), refusal='overwritten mesh texture heap descriptor')
        # Main can fetch the full descriptor without a remap. Give the load
        # a plain coordinate so the refusal tests D16 at the consumer.
        no_map_setup = [*HEAP_SETUP[:5], 0x7e100280]  # v8 = 0
        run('bad-no-map', ms, mesh(image(7), setup=no_map_setup), heap=False,
            refusal='unsupported mesh image load or descriptor')
        run('bad-compute-dmask', cs, compute_shader(image(0, dim=1)), refusal='direct image opcode or descriptor modifiers')
        run('bad-pixel-overflow', ps, pixel(image(dim=1, dst=255)), refusal=overflow)
    print('Direct D16 mesh, compute, vertex and pixel image packing and refusal controls passed')


if __name__ == '__main__':
    main()
