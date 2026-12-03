"""Source-built mesh ISA, direct DXIL validation and fail-closed controls."""
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


TRIANGLE_LAYOUT = 'mesh1 128 3 1 2 128 64'


def triangle():
    return [
        0xbefc03ff, 0x1003, 0xbf900009,  # m0 = (1 primitive << 12) | 3 vertices; GS_ALLOC_REQ
        0xd7650000, 0x100c1,             # v0 = mbcnt_lo(-1, 0)
        0x36020081, 0x2c040081,          # v1 = v0 & 1; v2 = v0 >> 1
        0x7e020d01, 0x7e040d02,          # convert to f32
        0x7e060280, 0x7e0802f2,          # z = 0; w = 1
        0xf80008cf, 0x04030201,          # POS0
        0x7e0a02ff, 0x200400,            # triangle indices 0,1,2
        0xf8000941, 0x80808005, 0xbf810000,
    ]


def assert_position_x(text, result_op):
    value = r'%[\w.]+'
    assert re.search(
        rf'(?P<result>{value}) = {result_op}[^\n]*\n.*?'
        rf'(?P<x>{value}) = uitofp i32 (?P=result) to float\s+'
        rf'(?P<bits>{value}) = bitcast float (?P=x) to i32\b.*?'
        rf'(?P<export>{value}) = bitcast i32 (?P=bits) to float\s+'
        r'call void @dx\.op\.storeVertexOutput\.f32\(i32 171, i32 \d+, i32 0, i8 0, float (?P=export),',
        text, re.S,
    ), result_op


def assert_readfirstlane_broadcast(text, width, count=1):
    value = r'%[\w.]+'
    thread = re.search(rf'({value}) = call i32 @dx\.op\.flattenedThreadIdInGroup\.i32\(i32 96\)', text)
    assert thread, text
    lane = re.search(rf'({value}) = and i32 {re.escape(thread[1])}, {width - 1}\b', text)
    wave = re.search(rf'({value}) = lshr i32 {re.escape(thread[1])}, {width.bit_length() - 1}\b', text)
    assert lane and wave, text
    assert 'waveReadLaneFirst' not in text, text

    slots = re.findall(r'(@meshReadFirstLane\d+) = internal addrspace\(3\) global \[(\d+) x i32\]', text)
    assert len(slots) == count and text.count('call void @dx.op.barrier(i32 80, i32 9)') == count, text
    results = []
    for slot, size in slots:
        assert int(size) == 128 // width, text
        address = re.search(rf'({value}) = getelementptr(?: inbounds)? [^\n]*{slot}, i32 0, i32 {re.escape(wave[1])}\b',
                            text)
        assert address, text
        ptr = rf'i32 addrspace\(3\)\* {re.escape(address[1])}'
        flow = re.search(
            rf'(?P<leader>{value}) = icmp eq i32 {re.escape(lane[1])}, 0\n\s*'
            r'br i1 (?P=leader), label %(?P<publish>mesh_publish\d+), label %(?P<join>mesh_broadcast\d+)\n\s*'
            rf'(?P=publish):[^\n]*\n\s*store i32 (?P<source>{value}), {ptr}, align 4\n\s*'
            r'br label %(?P=join)\n\s*(?P=join):[^\n]*\n\s*call void @dx\.op\.barrier\(i32 80, i32 9\)[^\n]*\n\s*'
            rf'(?P<result>{value}) = load i32, {ptr}, align 4', text)
        assert flow, text
        results.append((flow['source'], flow['result']))
    return results


def _sop1(op, dst, src):
    return 0xBE800000 | ((dst & 0x7F) << 16) | ((op & 0xFF) << 8) | (src & 0xFF)


def assert_export_column(text, value, column):
    """A 32-bit SSA value reaches one POS0 column through uitofp and bitcasts."""
    value_re = r"%[\w.]+"
    as_float = re.search(rf"(?P<float>{value_re}) = uitofp i32 {re.escape(value)} to float\n", text)
    assert as_float, text
    bits = re.search(rf"(?P<bits>{value_re}) = bitcast float {re.escape(as_float['float'])} to i32\n", text)
    assert bits, text
    back = re.search(rf"(?P<back>{value_re}) = bitcast i32 {re.escape(bits['bits'])} to float\n", text)
    assert back, text
    assert re.search(rf"call void @dx\.op\.storeVertexOutput\.f32\(i32 171, i32 \d+, i32 0, i8 {column}, "
                     rf"float {re.escape(back['back'])},", text), text


def _sop2(op, dst, src0, src1):
    return 0x80000000 | ((op & 0x7F) << 23) | ((dst & 0x7F) << 16) | ((src1 & 0xFF) << 8) | (src0 & 0xFF)


def _sopc(op, src0, src1):
    return 0xBF000000 | ((op & 0x7F) << 16) | ((src1 & 0xFF) << 8) | (src0 & 0xFF)


def _sop1_literal(op, dst, value):
    return [_sop1(op, dst, 255), value & 0xFFFFFFFF]


def _inline_u32(value):
    if 0 <= value <= 64:
        return 128 + value
    if value == 0xFFFFFFFF:
        return 193
    raise ValueError(value)


def _ir_u32(value):
    return r'(?:-1|4294967295)' if value == 0xFFFFFFFF else str(value)


def s_cmp_le_u32_words(program, left, right):
    """s20/s21 hold the operands; SCC selects 1 or 0 into the position export."""
    moves = [
        _sop1(3, 20, _inline_u32(left)),   # s_mov_b32 s20, left
        _sop1(3, 21, _inline_u32(right)),  # s_mov_b32 s21, right
        0xBF0B0000 | (21 << 8) | 20,       # s_cmp_le_u32 s20, s21
        0x85168081,                        # s_cselect_b32 s22, 1, 0
        0x7E020216,                        # v_mov_b32 v1, s22
    ]
    return program[:5] + moves + program[6:]


def signed_le_refusal(program):
    words = s_cmp_le_u32_words(program, 1, 2)
    words[7] = 0xBF051514  # s_cmp_le_i32 s20, s21
    return words, 'unsupported mesh instruction or EXEC state: s_cmp_le_i32'


def assert_unsigned_le(text, left, right):
    value = r'%[\w.]+'
    ule = re.search(rf'(?P<ule>{value}) = icmp ule i32 {_ir_u32(left)}, {_ir_u32(right)}\n', text)
    assert ule, text
    assert 'icmp sle' not in text
    scc = re.search(rf'(?P<scc>{value}) = zext i1 {re.escape(ule["ule"])} to i32\n', text)
    assert scc, text
    take = re.search(rf'(?P<take>{value}) = icmp ne i32 {re.escape(scc["scc"])}, 0\n', text)
    assert take, text
    chosen = rf'select i1 {re.escape(take["take"])}, i32 1, i32 0'
    assert re.search(rf'{value} = {chosen}\n', text), text
    assert_position_x(text, chosen)


def v_cmpx_ne_u32_words(program, compare):
    # Save EXEC, replace it with the compare, skip the mov where the mask is empty, then restore.
    body = [
        0xBE96047E,  # s_mov_b64 s[22:23], exec
        compare,
        0xBF880001,  # s_cbranch_execz +1
        0x7E020282,  # v_mov_b32 v1, 2
        0xBEFE0416,  # s_mov_b64 exec, s[22:23]
    ]
    return program[:7] + body + program[7:]


def cmpx_ne_cases(program):
    return (
        ('v-cmpx-ne-narrow', v_cmpx_ne_u32_words(program, 0x7DAA0080), r'icmp ne i32 0, %[\w.]+'),
        ('v-cmpx-ne-empty', v_cmpx_ne_u32_words(program, 0x7DAA0100), r'icmp ne i32 (?P<same>%[\w.]+), (?P=same)'),
    )


def _v_mov_b32(dst, src):
    return (63 << 25) | ((dst & 0xFF) << 17) | (1 << 9) | (src & 0x1FF)



def _vop1(op, dst, src):
    return (63 << 25) | ((dst & 0xFF) << 17) | ((op & 0xFF) << 9) | (src & 0x1FF)


def _vop3(op, dst, src0, src1, src2):
    return [0xD4000000 | ((op & 0x3FF) << 16) | (dst & 0xFF),
            (src0 & 0x1FF) | ((src1 & 0x1FF) << 9) | ((src2 & 0x1FF) << 18)]


def _vop3b(op, dst, sdst, src0, src1, src2=0):
    """VOP3B: the scalar destination is word0[14:8]. VCC is 106."""
    return [0xD4000000 | ((op & 0x3FF) << 16) | ((sdst & 0x7F) << 8) | (dst & 0xFF),
            (src0 & 0x1FF) | ((src1 & 0x1FF) << 9) | ((src2 & 0x1FF) << 18)]


def _vopc(opcode, src0, vsrc1):
    return (62 << 25) | ((opcode & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | (src0 & 0x1FF)


def v_cmpx_lt_u32_words(program, src0, vsrc1, prepare=()):
    # Save EXEC, optionally set the VGPR source, replace EXEC with the compare,
    # skip v_mov v1, 2 where that mask is empty, then restore EXEC.
    body = [
        0xBE96047E,  # s_mov_b64 s[22:23], exec
        *prepare,
        _vopc(0xD1, src0, vsrc1),  # v_cmpx_lt_u32
        0xBF880001,  # s_cbranch_execz +1
        0x7E020282,  # v_mov_b32 v1, 2
        0xBEFE0416,  # s_mov_b64 exec, s[22:23]
    ]
    return program[:7] + body + program[7:]


def v_cmpx_words(program, compare, prepare=()):
    # Like v_cmpx_lt_u32_words, for any VOPC (or VOP3) CMPX encoding.
    body = [
        0xBE96047E,  # s_mov_b64 s[22:23], exec
        *prepare,
        *compare,
        0xBF880001,  # s_cbranch_execz +1
        0x7E020282,  # v_mov_b32 v1, 2
        0xBEFE0416,  # s_mov_b64 exec, s[22:23]
    ]
    return program[:7] + body + program[7:]


def assert_cmpx_ne(text, predicate):
    value = r'%[\w.]+'
    pred = re.search(rf'(?P<pred>{value}) = {predicate}\n', text)
    assert pred, text
    # CMPX replaces EXEC. It does not emit a VCC ballot or an SGPR destination.
    assert 'waveActiveBallot' not in text
    assert re.search(
        rf'br i1 {re.escape(pred["pred"])}, label %mesh_work\d+, label %mesh_empty\d+\n', text), text
    old = re.search(rf'(?P<old>{value}) = and i32 (?:1, {value}|{value}, 1)\n', text)
    assert old, text
    chosen = re.search(
        rf'(?P<chosen>{value}) = select i1 {re.escape(pred["pred"])}, i32 2, i32 {re.escape(old["old"])}\n',
        text)
    assert chosen, text
    joined = (rf'phi i32 \[ {re.escape(old["old"])}, %mesh_empty\d+ \], '
              rf'\[ {re.escape(chosen["chosen"])}, %mesh_done\d+ \]')
    assert re.search(rf'{value} = {joined}\n', text), text
    assert_position_x(text, joined)


def assert_export_column(text, value, column):
    """A 32-bit SSA value reaches one POS0 column through uitofp and bitcasts."""
    value_re = r'%[\w.]+'
    as_float = re.search(rf'(?P<float>{value_re}) = uitofp i32 {re.escape(value)} to float\n', text)
    assert as_float, text
    bits = re.search(rf'(?P<bits>{value_re}) = bitcast float {re.escape(as_float["float"])} to i32\n', text)
    assert bits, text
    back = re.search(rf'(?P<back>{value_re}) = bitcast i32 {re.escape(bits["bits"])} to float\n', text)
    assert back, text
    assert re.search(rf'call void @dx\.op\.storeVertexOutput\.f32\(i32 171, i32 \d+, i32 0, i8 {column}, '
                     rf'float {re.escape(back["back"])},', text), text


def assert_scalar_export(text, result):
    """SCC = (D != 0) drives POS0.y while the scalar result D drives POS0.x."""
    value = r'%[\w.]+'
    nonzero = re.search(rf'(?P<nonzero>{value}) = icmp ne i32 {re.escape(result)}, 0\n', text)
    assert nonzero, text
    scc = re.search(rf'(?P<scc>{value}) = zext i1 {re.escape(nonzero["nonzero"])} to i32\n', text)
    assert scc, text
    take = re.search(rf'(?P<take>{value}) = icmp ne i32 {re.escape(scc["scc"])}, 0\n', text)
    assert take, text
    chosen = re.search(rf'(?P<chosen>{value}) = select i1 {re.escape(take["take"])}, i32 1, i32 0\n', text)
    assert chosen, text
    assert_export_column(text, result, 0)
    assert_export_column(text, chosen['chosen'], 1)


def assert_half_narrowing(text, source):
    """The shared nearest-even binary16 narrowing and the destination merge."""
    value = r'%[\w.]+'
    head = re.search(
        rf'(?P<shift>{value}) = lshr i32 {source}, 16\n'
        rf'\s*(?P<sign>{value}) = and i32 (?P=shift), 32768\n'
        rf'\s*(?P<mag>{value}) = and i32 {source}, 2147483647\n'
        rf'\s*(?P<exp>{value}) = lshr i32 (?P=mag), 23\n'
        rf'\s*(?P<frac>{value}) = and i32 (?P=mag), 8388607\n', text)
    assert head, text
    tail = re.search(
        rf'(?P<over>{value}) = icmp ugt i32 {re.escape(head["exp"])}, 142\n'
        rf'\s*(?P<inf>{value}) = select i1 (?P=over), i32 31744, i32 {value}\n'
        rf'\s*(?P<nan>{value}) = icmp ugt i32 {re.escape(head["mag"])}, 2139095040\n'
        rf'\s*(?P<quiet_shift>{value}) = lshr i32 {re.escape(head["frac"])}, 13\n'
        rf'\s*(?P<quiet>{value}) = or i32 (?P=quiet_shift), 32256\n'
        rf'\s*(?P<narrow>{value}) = select i1 (?P=nan), i32 (?P=quiet), i32 (?P=inf)\n'
        rf'\s*(?P<half>{value}) = or i32 (?P=narrow), {re.escape(head["sign"])}\n'
        rf'\s*(?P<keep>{value}) = and i32 {value}, -65536\n'
        rf'\s*(?P<result>{value}) = or i32 (?P=half), (?P=keep)\n', text)
    assert tail, text
    assert_export_column(text, tail['result'], 0)


def check_offen_raw_loads(run, program):
    # Table s16 -> s[24:25]; fetch the V# into s[32:35].
    table = [0xbe980310, 0xbe990380, 0xf408080c, 0xfa000000, 0xbf8cc07f]
    # Clear stride, convert NUM_RECORDS to bytes, and set raw OOB_SELECT.
    byte_window = table + [0x93a8ff21, 0x000e0010, 0x84a88128, 0x93222822,
                           0x8721ff21, 0xc000ffff, 0x8723ff23, 0xcfffffff, 0x8823ff23, 0x30000000]
    # Build an unbounded V# from the root SRV in s[17:18].
    root = [0xbea00311, 0xbea10312, 0xbea203c1, 0xbea303ff, 0x31016fac]
    root_stride = root[:2] + [0xbea11d90] + root[2:-1] + [0x11014fac]

    def load(width, offset=0, soffset=128, address=0, dst=1):
        opcode = (0x0c, 0x0d, 0x0f, 0x0e)[width - 1]
        return [0xe0001000 | (opcode << 18) | offset, (soffset << 24) | 0x80000 | (dst << 8) | address]

    def check(name, descriptor, instruction, *, body=(), lane_skip=False, error=None):
        work = [*instruction, 0xbf8c3f70]  # s_waitcnt vmcnt(0)
        if lane_skip:
            # v_cmpx_eq_u32 1, v0; s_cbranch_execz over the raw load; restore EXEC.
            work = [0x7da40081, 0xbf880000 | len(work), *work, 0xbefe04c1]
        return run('offen-' + name, descriptor + program[:11] + list(body) + work + program[11:], error)

    value = r'%[\w.]+'

    def check_bounds(text, width):
        dimensions = re.search(rf'(?P<dim>{value}) = call %dx\.types\.Dimensions @dx\.op\.getDimensions'
                               rf'\(i32 72, %dx\.types\.Handle (?P<handle>{value}), i32 undef\)', text)
        assert dimensions, text
        aligned = re.search(rf'(?P<addr>{value}) = and i32 (?P<sum>{value}), -4\b', text)
        assert aligned, text
        size = re.search(rf'({value}) = extractvalue %dx\.types\.Dimensions {re.escape(dimensions["dim"])}, 0', text)
        assert size, text
        addr, length = re.escape(aligned['addr']), re.escape(size[1])
        available = re.search(rf'({value}) = sub i32 {length}, {addr}\b', text)
        assert available and re.search(rf'icmp ult i32 {addr}, {length}\b', text), text
        safe = re.search(rf'({value}) = select i1 {value}, i32 {addr}, i32 {length}\b', text)
        assert safe, text
        raw = re.search(rf'({value}) = call %dx\.types\.ResRet\.i32 @dx\.op\.rawBufferLoad\.i32'
                        rf'\(i32 139, %dx\.types\.Handle {re.escape(dimensions["handle"])}, '
                        rf'i32 {re.escape(safe[1])}, i32 undef, i8 {(1 << width) - 1}, i32 4\)', text)
        assert raw, text
        for component in range(width):
            fits = re.search(rf'({value}) = icmp uge i32 {re.escape(available[1])}, {4 * (component + 1)}\b', text)
            word = re.search(rf'({value}) = extractvalue %dx\.types\.ResRet\.i32 {re.escape(raw[1])}, {component}\b', text)
            assert fits and word, text
            pred = re.search(rf'({value}) = and i1 {value}, {re.escape(fits[1])}\b', text)
            assert pred and f'select i1 {pred[1]}, i32 {word[1]}, i32 0' in text, text
        return aligned['sum']

    descriptors = (('table', table), ('byte-window', byte_window), ('root', root),
                   ('root-stride', root_stride), ('root-stride-byte-bounds', root_stride[:-1] + [root[-1]]))
    for name, descriptor in descriptors:
        for width in range(1, 5):
            for offset in (0, 7):
                text = check(f'{name}-x{width}-{offset}', descriptor, load(width, offset))
                summed = check_bounds(text, width)
                if offset:
                    addition = re.search(rf'{re.escape(summed)} = add i32 ({value}), {offset}\b', text)
                    assert addition and f'icmp uge i32 {summed}, {addition[1]}' in text, text

    for name, descriptor in (('table', table), ('root', root)):
        # SGPR s19 comes from the first root constant, and v1 aliases the first destination.
        text = check(name + '-scalar-exec', descriptor, load(4, 7, soffset=19, address=1),
                     body=[0x7e020300], lane_skip=True)  # v_mov_b32 v1, v0
        summed = check_bounds(text, 4)
        scalar = re.search(rf'({value}) = extractvalue %dx\.types\.CBufRet\.i32 {value}, 0', text)
        assert scalar, text
        immediate = re.search(rf'({value}) = add i32 ({value}), 7\b', text)
        assert immediate and f'{summed} = add i32 {immediate[1]}, {scalar[1]}' in text, text
        assert f'icmp uge i32 {summed}, {immediate[1]}' in text, text
        # The inactive edge keeps the pre-load v1, which also supplied vaddr.
        assert re.search(rf'phi i32 \[ {re.escape(immediate[2])}, %mesh_empty\d+ \]', text), text

    for name, descriptor, instruction, error in (
        ('unproven', [], load(1), 'unproven mesh raw buffer descriptor'),
        ('clobbered', table + [0xbea30380], load(1), 'non-contiguous resource descriptor'),
        ('finite-root', root[:2] + [0xbea20390] + root[3:], load(1), 'unsupported raw root buffer descriptor'),
        ('wrong-root-high', [root[0], 0xbea10380, *root[2:]], load(1), 'unsupported raw root buffer descriptor'),
        ('root-idxen', root, [load(1)[0] | 0x2000, load(1)[1]], 'indexed raw load needs a reflected table SRV'),
        ('literal-soffset', root, load(1, soffset=255), 'raw graphics load requires linear addressing'),
        ('symbolic-soffset', root, load(1, soffset=17), 'unbound numeric SGPR s17'),
        ('lds', table, [load(1)[0] | 0x10000, load(1)[1]], 'raw graphics load requires linear addressing'),
        ('tfe', table, [load(1)[0], load(1)[1] | 0x800000], 'raw graphics load requires linear addressing'),
        ('vgpr-overflow', table, load(3, dst=254), 'direct buffer data overflow'),
    ):
        check(name, descriptor, instruction, error=error)


def check_profile_writer(folder, archive, profile, blob):
    # Desktop state from the one-RTV native fixture in startup_indirect_draw_indexed.cpp.
    state = {
        "version": 2,
        "mesh": dict(threads=64, vertices=3, primitives=1, topology=2, group_stride=64, wave_size=64),
        "blend": dict(alpha_to_coverage=0, independent=0, targets=[
            dict(blend_enable=0, logic_op_enable=0, src=2, dest=1, op=1,
                 src_alpha=2, dest_alpha=1, op_alpha=1, logic_op=4, write_mask=15)]),
        "rasterizer": dict(fill_mode=3, cull_mode=1, front_ccw=0, depth_bias=0, depth_bias_clamp=0,
                           slope_scaled_depth_bias=0, depth_clip=1, multisample=0, antialiased_line=0,
                           forced_sample_count=0, conservative_raster=0),
        "depth_stencil": {
            "depth_enable": 0, "depth_write_mask": 0, "depth_func": 8, "stencil_enable": 0,
            "stencil_read_mask": 0, "stencil_write_mask": 0,
            "front_face": {"fail": 0, "depth_fail": 0, "pass": 0, "func": 0},
            "back_face": {"fail": 0, "depth_fail": 0, "pass": 0, "func": 0},
        },
        "rt_formats": [28],
        "depth_format": 0,
        "samples": dict(count=1, quality=0, mask=0xffffffff),
        "pixel": dict(enable=0, address=0, wave_size=64),
    }
    reviewed = folder / "reviewed.json"
    output = folder / "authored"
    output.mkdir()
    tool = Path(__file__).resolve().parents[1] / "tools" / "startup" / "mesh57_profile.py"

    def run(record, error=None):
        reviewed.write_text(json.dumps(record), encoding="utf-8")
        result = subprocess.run([sys.executable, "-B", tool, archive, reviewed, output], capture_output=True, text=True)
        if error:
            assert result.returncode and error in result.stderr and not list(output.iterdir()), result
        else:
            assert result.returncode == 0, result.stderr
            assert (output / profile.name).read_bytes() == blob
            (output / profile.name).unlink()

    run(state)
    run(dict(state, samples=dict(count=1, mask=0xffffffff)), "missing ['quality']")
    run(dict(state, version=7), "expected profile version")
    run(dict(state, version=1), "unexpected ['pixel']")
    run(dict(state, version=3, constant=dict(sgpr=12, root_parameter=4, count=1)),
        "creation root disagrees with profile version")
    capture = archive.read_bytes()
    archive.write_bytes(capture[:-1])
    run(state, "creation archive lengths disagree")
    archive.write_bytes(capture)


def checked_pixel_entry(folder, compiler, sdk):
    from mesh57_pixel_entry import pixel_entry
    from gfx2hlsl import fnv, mesh57_key

    # One source-built v_mov/EXP pixel program. Only a reviewed version 2
    # profile with all six exact spans may supply its entry to the offline compiler.
    ms = struct.pack("<%dI" % len(triangle()), *triangle())
    ps = struct.pack("<8I", *([0x7e0002f2] * 5), 0xf800180f, 0, 0xbf810000)
    root_source = folder / "checked-root.hlsl"
    root_source.write_text('#define RS "RootFlags(0)"')
    root_file = folder / "checked-root.bin"
    subprocess.run([sdk / "dxc.exe", "-T", "rootsig_1_1", "-E", "RS", "-Fo", root_file, root_source], check=True)
    root, state_a, state_b = root_file.read_bytes(), b"abcd", b"efgh"
    key = mesh57_key(ms, ps, root)
    request = folder / f"req_{key:016x}.ps57"
    for ext, part in ((".m57", ms), (".ps57", ps), (".root", root)):
        request.with_suffix(ext).write_bytes(part)
    desc = bytearray(0x300)
    for word, length in ((2, len(state_a)), (4, len(state_b)), (6, len(ps)), (14, len(ms))):
        struct.pack_into("<Q", desc, 8 * word, length)
    fixed = [desc, state_a, state_b]
    variant = key
    for part in fixed:
        variant = fnv(part, fnv(struct.pack("<Q", len(part)), variant))
    archive = folder / f"req_{variant:016x}.s57"
    archive.write_bytes(struct.pack("<Q3I", key, *map(len, fixed)) + b"".join(fixed))
    parts = fixed + [root, ms, ps]
    header = bytearray(532)
    struct.pack_into("<8s6I", header, 0, b"X2WM572", *map(len, parts))
    struct.pack_into("<6I", header, 32, 64, 3, 1, 2, 64, 64)
    struct.pack_into("<9IB", header, 64, 0, 0, 2, 1, 1, 2, 1, 1, 4, 15)
    for offset, value in ((384, 3), (388, 1), (408, 1), (436, 8), (480, 28), (512, 1),
                          (520, 1), (528, 0xffffffff)):
        struct.pack_into("<I", header, offset, value)
    profile = folder / f"{variant:016x}.mesh57-state"
    blob = header + struct.pack("<3I", 0, 0, 64) + b"".join(parts)
    check_profile_writer(folder, archive, profile, blob)
    profile.write_bytes(blob)
    layout = pixel_entry(request, archive, profile)
    assert layout == "meshps1 0 0 64"
    request.with_suffix(".pslayout").write_text(layout)
    out = folder / "checked-pixel.dxil"
    subprocess.run([compiler, sdk, folder / "cache", "gfx1013-raw-mesh-ps", request, out], check=True)
    assert out.read_bytes()[:4] == b"DXBC"
    # The v6 profile has the same exact-span requirement and enables the captured guest root.
    header[:8] = b"X2WM576\0"
    extra = struct.pack("<8I", 12, 4, 1, 1, 16, 0, 0, 47)
    profile.write_bytes(header + struct.pack("<3I", 0, 0, 64) + extra + b"".join(parts))
    assert pixel_entry(request, archive, profile) == "meshps1 0 0 64 guest_root"
    # The first 24 stage bytes and profile filename still match, but the hardware variant differs.
    blob[-1] ^= 1
    profile.write_bytes(blob)
    try:
        pixel_entry(request, archive, profile)
    except ValueError as error:
        assert "bytes differ" in str(error)
    else:
        raise AssertionError("accepted another hardware variant")


def main():
    compiler, sdk = map(Path, sys.argv[1:])
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "startup"))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        checked_pixel_entry(root, compiler, sdk)
        raw = root / 'fixture.m57'
        layout = raw.with_suffix('.mslayout')
        layout.write_text(TRIANGLE_LAYOUT)
        def compile_mesh(name, words):
            raw.write_bytes(struct.pack('<%dI' % len(words), *words))
            out = root / (name + '.dxil')
            result = subprocess.run([compiler, sdk, root/'cache', 'gfx1013-raw-ms', raw, out],
                                    capture_output=True, text=True)
            return result, out

        def run(name, words, expected=None):
            result, out = compile_mesh(name, words)
            if expected is not None:
                assert result.returncode and expected in result.stderr and not out.exists(), (name,result.stdout,result.stderr)
                return ''
            assert result.returncode == 0, result.stderr
            return subprocess.check_output([sdk/'dxc.exe','-dumpbin',out], text=True)

        program = triangle()
        text = run('triangle',program)
        for marker in ('MeshOutputTopology=triangle','setMeshOutputCounts(i32 168, i32 3, i32 1)',
                       'storeVertexOutput.f32','emitIndices','flattenedThreadIdInGroup'):
            assert marker in text, marker
        # Both literal FMAs read v1 and v2, with K = 2.5 in a trailing DWORD.
        # The v1 result replaces the original POS0.x while v2 still feeds POS0.y.
        literal = 0x40200000
        for name, opcode, order in (('v-fmamk-f32', 0x58020501, 'xky'), ('v-fmaak-f32', 0x5a020501, 'xyk')):
            text = run(name, program[:11] + [opcode, literal] + program[11:])
            value = r'%[\w.]+'
            source = (rf'(?P<{{0}}cast>{value}) = uitofp i32 {value} to float\s+'
                      rf'(?P<{{0}}bits>{value}) = bitcast float (?P={{0}}cast) to i32')
            bits = {'x': r'(?P=xbits)', 'y': r'(?P=ybits)', 'k': str(literal)}
            casts = ''.join(rf'(?P<{arg}>{value}) = bitcast i32 {bits[arg]} to float\s+' for arg in order)
            args = ', '.join(f'float (?P={arg})' for arg in order)
            assert re.search(
                source.format('x') + r'.*?' + source.format('y') + r'.*?' + casts +
                rf'(?P<fma>{value}) = call float @dx\.op\.tertiary\.f32\(i32 46, {args}\)[^\n]*\n\s*'
                rf'(?P<bits>{value}) = bitcast float (?P=fma) to i32.*?'
                rf'(?P<out>{value}) = bitcast i32 (?P=bits) to float\s+'
                r'call void @dx\.op\.storeVertexOutput\.f32\(i32 171, i32 0, i32 0, i8 0, float (?P=out),',
                text, re.S,
            ), text
            run(name + '-undefined-src0', program[:11] + [(opcode & ~511) | 286, literal] + program[11:],
                'unproven mesh entry register 286')
            # v20 is written only in its low half. VOP2 vsrc1 must read all 32 bits.
            half = [0xcc210014, 242 | (242 << 9) | (242 << 18)]
            run(name + '-partial-src1', program[:11] + half + [(opcode & ~(255 << 9)) | (20 << 9), literal] + program[11:],
                'graphics register read includes undefined bits: 276')
            # With both sources uniform, readfirstlane reuses the uniform FMA without a broadcast barrier.
            # With a varying vsrc1, full EXEC must emit the groupshared broadcast and a lane skip must refuse.
            readfirstlane = [0x7e240501, 0x7e020212]  # s18 = readfirstlane(v1); v1 = s18
            uniform_src0 = (opcode & ~511) | 242  # inline float 1.0
            uniform_text = run(name + '-uniform',
                               program[:11] + [0x7e0402f4, uniform_src0, literal, *readfirstlane] + program[11:])
            assert '@meshReadFirstLane' not in uniform_text and 'dx.op.barrier' not in uniform_text, uniform_text
            varying_text = run(name + '-varying-src1',
                               program[:11] + [uniform_src0, literal, *readfirstlane] + program[11:])
            assert_readfirstlane_broadcast(varying_text, 64)
            skip_body = [uniform_src0, literal, *readfirstlane]
            run(name + '-varying-src1-in-skip',
                program[:11] + [0x7da40081, 0xbf880000 | len(skip_body), *skip_body, 0xbefe04c1] + program[11:],
                'unsupported mesh instruction or EXEC state: v_readfirstlane_b32')
        run('raw-pos1-unverified', program[:13] + [0xf80000d1, 3] + program[13:], 'unmapped mesh export target 13')
        # VOP3 0x16a, destination v1, sources v0 and a literal.
        mul_hi = [0xd56a0001, 0x0001ff00, 0x80010001]
        text = run('v-mul-hi-u32', program[:5] + program[6:7] + mul_hi + program[7:])
        assert 'mul i32' in text
        assert_position_x(text, r'add i32')
        # VOP3 0x363: v_bfm_b32 v1, v0, 2 gives ((1 << (v0 & 31)) - 1) << 2.
        bfm = [0xd7630001, 256 | (130 << 9)]
        text = run('v-bfm-b32', program[:5] + program[6:7] + bfm + program[7:])
        value = r'%[\w.]+'
        width = re.search(rf'(?P<one>{value}) = shl i32 1, {value}\n\s*(?P<mask>{value}) = sub i32 (?P=one), 1\n'
                          rf'\s*(?P<at>{value}) = and i32 2, 31\n\s*{value} = shl i32 (?P=mask), (?P=at)\n', text)
        assert width, text
        assert_position_x(text, rf'shl i32 {re.escape(width["mask"])}, {re.escape(width["at"])}')
        # VOP3 0x364: v_bcnt_u32_b32 v1, v0, 5 adds 5 to the bit count of v0.
        bcnt = [0xd7640001, 256 | (133 << 9)]
        text = run('v-bcnt-u32-b32', program[:5] + program[6:7] + bcnt + program[7:])
        count = re.search(rf'(?P<count>{value}) = call i32 @dx\.op\.unaryBits\.i32\(i32 31, i32 {value}\)', text)
        assert count, text
        assert_position_x(text, rf'add i32 {re.escape(count["count"])}, 5\b')
        # v_cvt_f32_u32 v1, v0 feeds v_cvt_i32_f32 v1, v1 (VOP1 op 8): a saturating fptosi with NaN mapped to 0.
        to_float = 0x7e020d00
        text = run('v-cvt-i32-f32', program[:5] + program[6:7] + [to_float, 0x7e021101] + program[7:])
        assert re.search(r'fptosi float [^\n]* to i32', text) and 'fcmp ord float' in text, text
        assert_position_x(text, r'select i1')
        # The VOP3 form with clamp (word 0 bit 15) keeps the shared refusal.
        run('v-cvt-i32-f32-clamp', program[:5] + program[6:7] + [to_float, 0xd5888001, 257] + program[7:],
            'integer conversion output modifier')
        # v_mad_f32 v1, v1, 2.0, -1.0 (VOP3 0x141) is unfused: a separate multiply and add, not fma.
        mad = [to_float, 0xd5410001, 257 | (244 << 9) | (243 << 18), 0x7e020f01]  # then v_cvt_u32_f32 v1, v1
        text = run('v-mad-f32', program[:5] + program[6:7] + mad + program[7:])
        assert re.search(r'fmul float', text) and re.search(r'fadd float', text), text
        assert '@dx.op.tertiary.f32' not in text, text
        # VOP2 0x18: v_ashrrev_i32 v1, 2, v0 shifts v0 right by 2, keeping the sign (ashr, not lshr).
        text = run('v-ashrrev-i32', program[:5] + program[6:7] + [0x30020082] + program[7:])
        shifted = re.search(rf'(?P<amount>{value}) = and i32 2, 31\n\s*(?P<out>{value}) = ashr i32 {value}, (?P=amount)\n', text)
        assert shifted, text
        assert_position_x(text, rf'ashr i32 {value}, {re.escape(shifted["amount"])}')
        # VOP1 0x2b: v_rcp_iflag_f32 v1, v0 is the same reciprocal as v_rcp_f32; the flag only
        # changes IEEE exception reporting, which DXIL does not expose.
        text = run('v-rcp-iflag-f32', program[:5] + program[6:7] + [0x7e025700] + program[7:])
        reciprocal = re.search(rf'(?P<rcp>{value}) = fdiv float 1\.000000e\+00, {value}\n', text)
        assert reciprocal, text
        # The reciprocal's bits are v1, which the fixture converts and exports as X.
        assert_position_x(text, rf'bitcast float {re.escape(reciprocal["rcp"])} to i32')
        # Pack the thread ID, the inline constant 2 and the sign-extended immediate in s7.
        pack_position = [0xb0078000, 0xd7720001, 256 | (130 << 9) | (7 << 18)]
        text = run('v-or3-b32', program[:5] + program[6:7] + pack_position + program[7:])
        value = r'%[\w.]+'
        packed = rf'or i32 (?P<low>{value}), (?:-32768|4294934528)\b'
        assert_position_x(text, packed)
        low = re.search(packed, text)["low"]
        assert re.search(rf'{re.escape(low)} = or i32 {value}, 2\b', text), text
        # SOPC s_cmp_le_u32 writes SCC as an unsigned <=. Equal and ordered
        # pairs agree with a signed compare; 0 versus all-ones does not.
        for name, left, right in (
            ('s-cmp-le-equal', 5, 5),
            ('s-cmp-le-less', 1, 2),
            ('s-cmp-le-greater', 2, 1),
            ('s-cmp-le-unsigned-zero', 0, 0xFFFFFFFF),
            ('s-cmp-le-unsigned-ones', 0xFFFFFFFF, 0),
        ):
            assert_unsigned_le(run(name, s_cmp_le_u32_words(program, left, right)), left, right)
        signed_le, reason = signed_le_refusal(program)
        run('s-cmp-le-i32-refused', signed_le, reason)
        # V_CMPX replaces EXEC with the per-lane predicate and does not write a VCC ballot.
        for name, words, predicate in cmpx_ne_cases(program):
            assert_cmpx_ne(run(name, words), predicate)
        # v_cmpx_lt_u32 writes EXEC from icmp ult and leaves VCC unused.
        # Lane id < 2 is true for the lower lanes, false when the lane is equal or greater.
        lane = r'%[\w.]+'
        less = v_cmpx_lt_u32_words(program, 256, 2, (_v_mov_b32(2, _inline_u32(2)),))
        assert_cmpx_ne(run('v-cmpx-lt-lanes', less), rf'icmp ult i32 {lane}, 2')
        equal = v_cmpx_lt_u32_words(program, 256, 2, (_v_mov_b32(2, 256),))
        assert_cmpx_ne(run('v-cmpx-lt-equal', equal), rf'icmp ult i32 (?P<same>{lane}), (?P=same)')
        greater = v_cmpx_lt_u32_words(program, _inline_u32(2), 2, (_v_mov_b32(2, _inline_u32(1)),))
        assert_cmpx_ne(run('v-cmpx-lt-greater', greater), r'icmp ult i32 2, 1')
        wrap = v_cmpx_lt_u32_words(program, _inline_u32(0), 2, (_v_mov_b32(2, _inline_u32(0xFFFFFFFF)),))
        assert_cmpx_ne(run('v-cmpx-lt-unsigned', wrap),
                       rf'icmp ult i32 0, {_ir_u32(0xFFFFFFFF)}')
        wrap_back = v_cmpx_lt_u32_words(program, _inline_u32(0xFFFFFFFF), 2, (_v_mov_b32(2, _inline_u32(0)),))
        assert_cmpx_ne(run('v-cmpx-lt-unsigned-ones', wrap_back),
                       rf'icmp ult i32 {_ir_u32(0xFFFFFFFF)}, 0')
        assert_cmpx_ne(run('v-cmpx-lt-empty', v_cmpx_lt_u32_words(program, 256, 0)),
                       rf'icmp ult i32 (?P<same>{lane}), (?P=same)')
        signed = v_cmpx_lt_u32_words(program, 256, 2, (_v_mov_b32(2, _inline_u32(2)),))
        signed[9] = _vopc(0x91, 256, 2)  # v_cmpx_lt_i32 v0, v2 stays refused
        run('v-cmpx-lt-i32-refused', signed, 'unsupported mesh instruction or EXEC state: v_cmpx_lt_i32')
        # v_cmpx_gt_u32 outside the lane-linear count form narrows EXEC per lane with icmp ugt.
        assert_cmpx_ne(run('v-cmpx-gt-u32-lanes', v_cmpx_words(
            program, [_vopc(0xD4, 256, 2)], (_v_mov_b32(2, _inline_u32(2)),))), rf'icmp ugt i32 {lane}, 2')
        assert_cmpx_ne(run('v-cmpx-gt-u32-unsigned', v_cmpx_words(
            program, [_vopc(0xD4, _inline_u32(0xFFFFFFFF), 2)], (_v_mov_b32(2, _inline_u32(0)),))),
            rf'icmp ugt i32 {_ir_u32(0xFFFFFFFF)}, 0')
        assert_cmpx_ne(run('v-cmpx-gt-u32-empty', v_cmpx_words(program, [_vopc(0xD4, 256, 0)])),
                       rf'icmp ugt i32 (?P<same>{lane}), (?P=same)')
        run('v-cmpx-gt-i32-refused', v_cmpx_words(program, [_vopc(0x94, 256, 0)]),
            'unsupported mesh instruction or EXEC state: v_cmpx_gt_i32')
        # v_cmpx_gt_f32 1.0, v2 (VOPC 0x14) and v_cmpx_lg_f32 1.0, v2 (0x15) are ordered:
        # a NaN in v2 fails both, so that lane leaves EXEC.
        half = (_v_mov_b32(2, 240),)  # v_mov_b32 v2, 0.5
        nan = (_v_mov_b32(2, 255), 0x7FC00000)  # v_mov_b32 v2, quiet NaN
        for name, opcode, predicate in (('gt', 0x14, 'ogt'), ('lg', 0x15, 'one')):
            for case, prepare in (('half', half), ('nan', nan)):
                text = run(f'v-cmpx-{name}-f32-{case}', v_cmpx_words(program, [_vopc(opcode, 242, 2)], prepare))
                assert_cmpx_ne(text, rf'fcmp {predicate} float {lane}, {lane}')
                assert not re.search(r'fcmp u\w+ float', text), text
        # |v2| on the VOP3 form stays refused: the shared compare ignores float modifiers.
        abs_lg = [0xD415026A, 242 | (258 << 9)]  # v_cmpx_lg_f32 vcc, 1.0, |v2|
        run('v-cmpx-lg-f32-abs', v_cmpx_words(program, abs_lg, half),
            'unsupported mesh instruction or EXEC state: v_cmpx_lg_f32')
        # Two scalar tests select either EXEC or zero. Their OR still gives
        # every active lane the same bit for CNDMASK and READFIRSTLANE.
        wave = [0x9396ff03, 0x40018]  # s_bfe_u32 s22, s3, 0x40018
        first = [0xbf068016, 0x859e807e]  # s22 == 0; select s[30:31]
        second = [0xbf068216, 0x85a0807e]  # s22 == 2; select s[32:33]
        select = [
            0x88a2201e,  # s_or_b64 s[34:35], s[30:31], s[32:33]
            0xd5010006, 128 | (129 << 9) | (34 << 18),  # v_cndmask_b32 v6, 0, 1, s34
            0x7e240506,  # v_readfirstlane_b32 s18, v6
            0x7e020c12,  # v_cvt_f32_u32 v1, s18
        ]
        prefix = program[:7] + wave
        text = run('or-uniform-exec-masks', prefix + first + second + select + program[8:])
        assert_position_x(text, r'select i1 %\w+, i32 1, i32 0')
        invert = [0x89a2c122]  # s_xor_b64 s[34:35], s[34:35], -1
        text = run('invert-uniform-exec-mask', prefix + first + second + select[:1] + invert + select[1:] + program[8:])
        assert re.search(r'xor i1 %\w+, true', text), text
        assert_position_x(text, r'select i1 %\w+, i32 1, i32 0')
        varying = [0xd4c2001e, 0x20080]  # v_cmp_eq_u32 s[30:31], 0, v0
        text = run('or-varying-exec-mask', prefix + varying + second + select + program[8:])
        assert_readfirstlane_broadcast(text, 64)
        # The EXEC-or-zero mask is selected under full EXEC, then read inside a per-lane CMPX skip. Every lane
        # still active there has the same mask bit, so READFIRSTLANE needs no broadcast inside the skip.
        def in_lane_skip(mask_setup):
            body = [
                0xd5010006, 128 | (129 << 9) | (30 << 18),  # v_cndmask_b32 v6, 0, 1, s[30:31]
                0x7e240506,  # v_readfirstlane_b32 s18, v6
                0x7e020c12,  # v_cvt_f32_u32 v1, s18
            ]
            return prefix + mask_setup + [program[7], 0xbe98047e,  # s_mov_b64 s[24:25], exec
                                          0x7da40081, 0xbf880000 | len(body), *body,  # narrow to lane 0, skip if empty
                                          0xbefe0418] + program[8:]  # s_mov_b64 exec, s[24:25]
        text = run('uniform-exec-mask-in-lane-skip', in_lane_skip(first))
        assert '@meshReadFirstLane' not in text and 'dx.op.barrier' not in text, text
        assert re.search(r'select i1 %\w+, i32 1, i32 0', text), text
        # A per-lane compare mask differs between active lanes; the read in the skip is still refused.
        run('varying-exec-mask-in-lane-skip', in_lane_skip(varying),
            'unsupported mesh instruction or EXEC state: v_readfirstlane_b32')
        readfirst = 0x7e240506  # v_readfirstlane_b32 s18, v6
        readfirstlane_error = 'unsupported mesh instruction or EXEC state: v_readfirstlane_b32'
        position_from_s18 = [0x7e020c12] + program[8:]  # v_cvt_f32_u32 v1, s18
        for width in (64, 32):
            layout.write_text(f'mesh1 128 3 1 2 128 {width}')
            linear = [
                *wave, *program[3:5], 0xd7660000, 0x200c1,  # v0 = guest lane index
                0xd7460000, 22 | ((128 + width.bit_length() - 1) << 9) | (256 << 18),  # v0 = flat thread
                0x4a0c0081,  # v_add_nc_u32 v6, 1, v0
            ]
            # Two varying sources have distinct slots. Moving the first SGPR back into a
            # VGPR and reading it again uses the wave-uniform fast path.
            use_both = [readfirst, 0x7e0c0212, readfirst, 0x7e260500, 0x80121312]  # s18 += readfirst(v0)
            text = run(f'readfirstlane-wave{width}', program[:3] + linear + use_both + program[6:7] + position_from_s18)
            (first_source, first_result), (_, second_result) = assert_readfirstlane_broadcast(text, width, 2)
            assert re.search(rf'{re.escape(first_source)} = add i32 1, %[\w.]+', text), text
            assert_position_x(text, rf'add i32 {re.escape(first_result)}, {re.escape(second_result)}')

        layout.write_text('mesh1 128 3 1 2 128 64')
        varying_add = 0x4a0c0016  # v_add_nc_u32 v6, s22 (wave number), v0
        varying_source = wave + program[3:5] + [varying_add]
        limits = [0x83948112, 0x85148014]  # s_min_u32 s20, s18, 1; s_cselect_b32 s20, s20, 0
        # Use s24 for the wave number so the comparison fixture can save EXEC in s[22:23].
        limit_setup = [0x9398ff03, 0x40018, 0x4a0c0018, readfirst, *limits]
        text = run('readfirstlane-exec-limit', v_cmpx_lt_u32_words(program, 20, 0, limit_setup))
        (_, result), = assert_readfirstlane_broadcast(text, 64)
        minimum = re.search(rf'(%[\w.]+) = select i1 [^\n]*, i32 {re.escape(result)}, i32 1', text)
        assert minimum, text
        limit = re.search(rf'(%[\w.]+) = select i1 [^\n]*, i32 {re.escape(minimum[1])}, i32 0', text)
        assert limit, text
        assert_cmpx_ne(text, rf'icmp ult i32 {re.escape(limit[1])}, %[\w.]+')
        text = run('readfirstlane-partial-exec',
                   varying_source + [0x7da40081, readfirst, 0xbefe04c1] + program)
        assert 'atomicrmw umin' in text and text.count('call void @dx.op.barrier(i32 80, i32 9)') == 3, text
        run('readfirstlane-scalar-source', [0xbe860381, 0x7e240406] + program, readfirstlane_error)
        run('readfirstlane-special-destination', varying_source + [0x7ed40506] + program,
            'invalid scalar lane read destination')
        run('readfirstlane-wave-branch', varying_source + [0xbf068016, 0xbf840001, readfirst] + program,
            readfirstlane_error)
        # A wave-varying SCC branch can leave group_flow false after its arms join. The join itself
        # is converged and EXEC stayed full, so lane 0 is active in each guest wave and the read
        # broadcasts through one shared slot instead of refusing.
        wave_branch = [0xbf068016, 0xbf840001, 0xbf800000]
        text = run('readfirstlane-after-wave-branch', varying_source + wave_branch + [readfirst] + program)
        assert_readfirstlane_broadcast(text, 64)
        # The same join with EXEC narrowed to one lane per wave still refuses: the shared-memory
        # broadcast is only valid when every guest lane is active.
        run('readfirstlane-after-wave-branch-partial-exec',
            varying_source + wave_branch + [0x7da40081, readfirst, 0xbefe04c1] + program,
            readfirstlane_error)
        # Changing a literal bit in a per-wave scalar leaves the scalar per-wave, but the branch
        # rejoins under full EXEC and lane 0 is still active. The second read broadcasts too.
        varying_scc = [0xbe921d81, 0xbf068212, 0xbf840001, 0xbf800000]  # bitset1 s18,1; s18 == 2; skip nop
        text = run('readfirstlane-broadcast-scc',
                   varying_source + [readfirst] + varying_scc + [0x7e260506] + program)
        assert_readfirstlane_broadcast(text, 64, 2)

        flat = [
            *wave, 0xd7650000, 0x100c1,  # mbcnt_lo v0, -1, 0
            0xd7660000, 0x200c1,  # mbcnt_hi v0, -1, v0
            0xd7460000, 22 | (134 << 9) | (256 << 18),  # v0 = wave * 64 + lane
            0xbe860383, 0xbe870381,  # vertex count 3 and primitive count 1
            0xbe8c047e,  # s[12:13] = EXEC
            0xbf068116, 0x858e807e,  # fallback flag from wave == 1
            0xd5010018, 6 | (129 << 9) | (14 << 18),  # fallback vertex count = 1
            0xd5010019, 7 | (129 << 9) | (14 << 18),  # fallback primitive count = 1
            0x7e0c0518, 0x7e0e0519,
        ]
        guarded_alloc = [
            0x7da40080, 0xbf88000d,  # CMPX on flat thread zero; skip to the wait
            0x8f078c07, 0x8aea0e7e, 0x88060607, 0xbefc0306,  # pack counts into m0
            0xbf900009, 0xbf8c0000, 0xbf870006, 0xbf8a0000,  # allocate; valid counts skip the dummy exports
            0x7e147081, 0xf80008c0, 0, 0xf8000941, 10,  # v10 = cull bit; null position and culled primitive
            0xbf8cff0f, 0xbefe040c, 0xbf8a0000,  # restore s[12:13] and reconverge
        ]
        # A wave64 broadcast uses two words for 128 threads. Leave two words
        # for the guarded allocation counts, then verify its export scratch is counted too.
        run('readfirstlane-shared-budget',
            flat + [0x7e240500] * 4095 + guarded_alloc + program[3:],
            'mesh groupshared storage exceeds 32 KiB')
        text = run('lane-zero-allocation', flat + guarded_alloc + program[3:])
        assert text.count('call void @dx.op.setMeshOutputCounts') == 1
        assert re.search(r'store i32 [^\n]+\n.*?dx\.op\.barrier.*?setMeshOutputCounts\(i32 168, i32 %\w+, i32 %\w+\)',
                         text, re.S), text
        run('lane-zero-allocation-trailing-wait',flat+guarded_alloc[:-1]+[0xbf8c0f70,guarded_alloc[-1]]+program[3:])
        invalid_fallback = guarded_alloc.copy()
        invalid_fallback[14] = 11  # Dummy primitive would use a register without a proven cull bit.
        run('lane-zero-allocation-wrong-cull', flat + invalid_fallback + program[3:],
            'mesh scalar branch crosses allocation')
        wrong_counts = flat.copy()
        wrong_counts[-3] = 7 | (130 << 9) | (14 << 18)
        run('lane-zero-allocation-wrong-count', wrong_counts + guarded_alloc + program[3:],
            'mesh scalar branch crosses allocation')
        narrow_after_alloc = [
            0xd4c2000e, 0x20080,  # v_cmp_eq_u32 s[14:15], 0, v0
            0xbe8e240e,  # s_and_saveexec_b64 s[14:15], s[14:15]
            0xbf880001, 0x7e320281,  # skip or write a scratch VGPR
            0xbefe040e,  # restore the pre-SAVEEXEC mask
        ]
        text = run('mesh-saveexec-aliased', flat + guarded_alloc + narrow_after_alloc + program[3:])
        assert 'br i1' in text and 'mesh_resume' in text
        produce = [
            0xb0140003, 0xb0150004,  # s20 = 3, s21 = 4
            0xbe8c047e, 0x7da80014,  # save EXEC; restrict to flat thread < s20
            0xbf880001, 0x7e380281,  # only active lanes write v28 = 1
            0xbefe040c,
        ]
        consume = [
            0x7d880014, 0xbe8e246a,  # compare against s20 and save EXEC
            0xbf880001, 0x7e3c031c,  # only active lanes read v28
            0xbefe040e,
        ]
        prefix = flat + guarded_alloc + produce
        text = run('mesh-retains-bounded-vgpr', prefix + consume + program[3:])
        assert 'phi i32 [ 0, %mesh_empty' in text, text
        wider = [0x7d880015] + consume[1:]  # consume under flat thread < s21
        reader = 'mesh register read outside its proven lane range: 284'
        run('mesh-refuses-wider-vgpr-read', prefix + wider + program[3:], reader)
        run('mesh-refuses-unmasked-vgpr-read', prefix + [consume[3]] + program[3:], reader)
        overwrite = [
            0xbe8c047e, 0x7da80015, 0xbf880002,  # flat thread < s21
            0x7e380282, 0x7e3a031c, 0xbefe040c,  # overwrite and read v28 before restoring EXEC
        ]
        run('mesh-replaces-bounded-vgpr', prefix + overwrite + wider + program[3:])
        # POS and indices may be exported from an EXEC arm that skips
        # directly to ENDPGM. The group must reconverge before emitting indices.
        flagged_program = program.copy()
        flagged_program[14] = 0x20280600  # Indices 0, 1, 2 with all three edge flags set.
        outputs = flagged_program[5:-1]
        mask_outputs = [0xb0140003, 0x7d880014, 0xbe8e246a, 0xbf880000 | len(outputs)]
        text = run('mesh-masked-outputs', flat + guarded_alloc + mask_outputs + outputs + program[-1:])
        assert '@meshPositionWritten' in text and '@meshPackedIndices' in text
        assert text.index('call void @dx.op.storeVertexOutput') < text.index('call void @dx.op.emitIndices')
        assert len(re.findall(r'= and i32 %[\w.]+, 511\b', text)) == 3, text
        assert not re.search(r'= and i32 %[\w.]+, 1023\b', text), text
        from native_direct_container_check import mesh, pack, signature_rows, words as isa_words
        record = 112
        io = record + 84
        body = bytearray(io + 0x450)
        struct.pack_into('<Q', body, 0, 6)
        for offset in (8, 16, 24, 32, 40, 48, 96):
            struct.pack_into('<Q', body, offset, 0xDEADBEEFDEADBEEF)
        struct.pack_into('<Q', body, 72, record)
        struct.pack_into('<HHH', body, io + 0x448, 128, 3, 1)
        body[io + 0x44f] = 2
        offen_body = body.copy()
        struct.pack_into('<Q', offen_body, record + 40, len(offen_body))
        struct.pack_into('<I', offen_body, record + 56, 3)
        offen_body.extend(isa_words(3, 0, 1, 0, 8,              # table root 0 at s16
                                    1, 0, 2, 0, 9 | (1 << 8),   # root SRV 1 at s[17:18]
                                    0, 0, 2, 0, 11 | (2 << 8))) # root constants 2 at s[19:20]
        offen_outputs = signature_rows([(b'SV_Position', 1, 3, 0, 15)])

        def run_offen(name, words, error=None):
            code = isa_words(*words)
            struct.pack_into('<QQ', offen_body, record, len(offen_body), len(code))
            guest = root / (name + '.dxbc')
            guest.write_bytes(pack(offen_body + code, ((b'OSG1', offen_outputs),)))
            out = root / (name + '.cso')
            result = subprocess.run([compiler, sdk, root/'cache', 'gfx1013-container-ms', guest, out],
                                    capture_output=True, text=True)
            if error:
                assert result.returncode and error in result.stderr and not out.exists(), result.stderr
                return ''
            assert result.returncode == 0, result.stderr
            return subprocess.check_output([sdk/'dxc.exe', '-dumpbin', out], text=True)

        check_offen_raw_loads(run_offen, program)

        outputs = [(b'SV_Position', 1, 3, 0, 15), (b'SV_ClipDistance', 2, 3, 1, 15)]
        for name, control, alias, error in (
            ('exact', 0x40000f, program[12], None),
            ('wrong-mask', 0x400007, program[12], 'unmapped mesh export target 13'),
            ('wrong-alias', 0x40000f, 0, 'unsupported packed vertex export'),
        ):
            code = program[:11] + [0xf80000cf, program[12], 0xf80008df, program[12],
                                   0xf800020f, alias] + program[13:]
            guest = root / 'clip.dxbc'
            guest.write_bytes(mesh(code, control, outputs, [(7, 1, 0, 0, 0, 0)]))
            out = root / f'clip-{name}.cso'
            result = subprocess.run([compiler, sdk, root/'cache', 'gfx1013-container-ms', guest, out],
                                    capture_output=True, text=True)
            if error:
                assert result.returncode and error in result.stderr and not out.exists(), result.stderr
            else:
                assert result.returncode == 0, result.stderr
                text = subprocess.check_output([sdk/'dxc.exe', '-dumpbin', out], text=True)
                assert 'SV_ClipDistance' in text and 'storeVertexOutput.f32(i32 171, i32 1' in text, text
        # An odd-width FP16 row leaves its last high half unused. The next row
        # starts at the next whole DWORD and consumes both halves of each source.
        code = program[:11] + [0xf80000cf, program[12], 0xf800020f, program[12]] + program[13:]
        for name, component in (('packed', 6), ('packed-missing-half-row', 3)):
            outputs = [(b'SV_Position', 1, 3, 0, 15), (b'TEXCOORD', 0, 6, 1, 7), (b'COLOR', 0, component, 2, 15)]
            guest = root / f'{name}.dxbc'
            guest.write_bytes(mesh(code, 0, outputs, [(6, 1, 0, 1, 0, 3)]))
            out = root / f'{name}.cso'
            result = subprocess.run([compiler, sdk, root/'cache', 'gfx1013-container-ms', guest, out],
                                    capture_output=True, text=True)
            if component != 6:
                assert result.returncode and 'unproven packed mesh signature rows' in result.stderr
                assert not out.exists()
            else:
                assert result.returncode == 0, result.stderr
                text = subprocess.check_output([sdk/'dxc.exe', '-dumpbin', out], text=True)
                assert text.count('call float @dx.op.legacyF16ToF32') == 7, text
                assert 'TEXCOORD' in text and 'COLOR' in text, text
        # A DXIL row has one interpolation mode. A float packed beside an
        # integer is constant; a float beside another float stays linear.
        # The refactor that moved the sibling cases onto mesh() dropped this count write, so the
        # shared `body` kept zero attributes and the export at target 32 had no row to map (#3856).
        struct.pack_into('<I', body, io + 0x188, 1)
        body[io + 0xc8:io + 0xce] = bytes((6, 1, 0, 0, 0, 0))
        code = isa_words(*program[:11], 0xf80000cf, program[12],
                         0xf8000203, program[12], *program[13:])
        struct.pack_into('<QQ', body, record, len(body), len(code))
        for name, component, mode in (('integer-row', 1, 1), ('float-row', 3, 2)):
            outputs = signature_rows([(b'SV_Position', 1, 3, 0, 15),
                                      (b'COLOR', 0, component, 1, 1), (b'TEXCOORD', 0, 3, 1, 2)])
            guest = root / f'{name}.dxbc'
            guest.write_bytes(pack(body + code, ((b'OSG1', outputs),)))
            out = root / f'{name}.cso'
            result = subprocess.run([compiler, sdk, root/'cache', 'gfx1013-container-ms', guest, out],
                                    capture_output=True, text=True)
            assert result.returncode == 0, result.stderr
            text = subprocess.check_output([sdk/'dxc.exe', '-dumpbin', out], text=True)
            assert re.search(rf'!"TEXCOORD", i8 9, i8 0, ![0-9]+, i8 {mode},', text), text
        # A VALU write changes only active lanes; other lanes keep their earlier value.
        nested_or_widen = [
            0x7d880080, 0x7da40480, 0xbe96047e,  # Clear VCC, narrow to lanes 0 and 1, save EXEC.
            0x02140281, 0x7da40280, 0x02140282,  # Write v10, narrow to lane 0, write v10 again.
            0x88fe167e, 0x7d841482,              # Widen to lanes 0 and 1 and read v10.
            0xbefe04c1, 0x02020285,
        ]
        run('nested-or-widen', program[:7] + nested_or_widen + program[7:],
            '+0x38: graphics register undefined on an incoming path: 266')
        else_arm_widen = [
            0x7d880080, 0xbe96047e, 0x7da40280,  # Clear VCC, save EXEC, narrow to even lanes.
            0x02140281, 0x8afe7e16, 0x02140282,  # Write v10 in even lanes, then in odd lanes.
            0x88fe167e, 0x7d841482,              # Widen to all lanes and read v10.
            0xbefe04c1, 0x02020285,
        ]
        run('else-arm-widen', program[:7] + else_arm_widen + program[7:],
            '+0x38: graphics register undefined on an incoming path: 266')
        merged_or_widen = nested_or_widen[:1] + [0x02140283] + nested_or_widen[1:]  # Full-EXEC v10 write.
        assert 'select i1' in run('merged-or-widen', program[:7] + merged_or_widen + program[7:])
        # v_cvt_f16_f32 keeps its destination's high half. When that register has no value on an incoming
        # path, the low half it writes is still defined; only a read that needs the high half is refused.
        half_over_widen = nested_or_widen[:7] + [
            0xbefe04c1,                    # Full EXEC.
            _vop1(0x0A, 10, 242),          # v_cvt_f16_f32 v10, 1.0
        ]
        text = run('cvt-f16-over-widen-low-half', program[:7] + half_over_widen +
                   [0xd7110001, 266 | (266 << 9)] + program[7:])  # v_pack_b32_f16 v1, v10, v10
        # The nearest-even narrowing of 1.0, with no merge of an old high half.
        assert 'lshr i32 1065353216, 16' in text and '-65536' not in text, text
        run('cvt-f16-over-widen-full-read', program[:7] + half_over_widen + [_v_mov_b32(1, 266)] + program[7:],
            'graphics register read includes undefined bits: 266')
        run('cvt-f16-over-widen-high-half', program[:7] + half_over_widen +
            [0xd7110001 | 0x800, 266 | (266 << 9)] + program[7:],  # op_sel: pack the high half of v10
            'graphics register read includes undefined bits: 266')
        # An SDWA WORD_1 write with UNUSED_PRESERVE keeps the low half only where it is defined. Over the
        # low half written above it defines the whole register; over no low half, a full read is refused.
        def cvt_f16_sdwa_high(dst, src):  # v_cvt_f16_f32_sdwa dst, src dst_sel:WORD_1 dst_unused:PRESERVE
            return [_vop1(0x0A, dst, 0xF9), src | (5 << 8) | (2 << 11) | (6 << 16)]
        high_over_low = half_over_widen + [_vop1(1, 12, 240)] + cvt_f16_sdwa_high(10, 12)  # v12 = 0.5
        text = run('cvt-f16-sdwa-high-over-low', program[:7] + high_over_low + [_v_mov_b32(1, 266)] + program[7:])
        # The narrowed 0.5 is placed above the low half the narrowed 1.0 left.
        assert 'lshr i32 1065353216, 16' in text and 'lshr i32 1056964608, 16' in text, text
        assert re.search(r'(?P<hi>%t\d+) = shl i32 %t\d+, 16\s+(?P<lo>%t\d+) = and i32 %t\d+, 65535\s+'
                         r'%t\d+ = or i32 (?P=hi), (?P=lo)', text), text
        high_only = nested_or_widen[:7] + [0xbefe04c1, _vop1(1, 12, 240)] + cvt_f16_sdwa_high(10, 12)
        run('cvt-f16-sdwa-high-only', program[:7] + high_only + [_v_mov_b32(1, 266)] + program[7:],
            'graphics register read includes undefined bits: 266')
        # A plain scalar write to either EXEC word would leave the CMPX predicate stale.
        scalar_exec_prefix = [
            0x7d880080, 0x02140283,  # Clear VCC and set v10 to 3 under full EXEC.
            0x7da40480, 0x02140281,  # Narrow to lanes 0 and 1 and set v10 to 1 there.
        ]
        scalar_exec_suffix = [
            0x7d841483, 0xbefe04c1,  # Compare v10 with 3 under current EXEC, then restore full EXEC.
            0x02020285,              # v1 = VCC ? v1 : 5.
        ]
        for scalar_exec_case, scalar_exec_word in (
            ('scalar-exec-pack-ll-lo', 0x997ec1c1),
            ('scalar-exec-pack-hh-hi', 0x9a7fc1c1),
            ('scalar-exec-max-lo', 0x84fe80c1),
            ('scalar-exec-max-hi', 0x84ff80c1),
            ('scalar-exec-min-lo', 0x83fec1c1),
        ):
            run(scalar_exec_case,
                program[:7] + scalar_exec_prefix + [scalar_exec_word] + scalar_exec_suffix + program[7:],
                '+0x2c: mesh scalar write to EXEC')
        run('scalar-exec-nop',
            program[:7] + scalar_exec_prefix + [0xbf800000] + scalar_exec_suffix + program[7:])
        for scalar_vcc_case, scalar_vcc_word in (
            ('scalar-vcc-pack-ll-lo', 0x996a8085),
            ('scalar-vcc-max-hi', 0x84eb80c1),
            ('scalar-vcc-min-lo', 0x83ea8585),
        ):
            run(scalar_vcc_case,
                program[:7] + [0x7d880080, scalar_vcc_word, 0x02020285] + program[7:],
                '+0x20: mesh scalar write to VCC')
        # s_movk_i32 s20, 0xfffe sign-extends to -2; s_xor_b32 s21, s20, -1 gives 1, which feeds
        # v_and_b32 v1, s21, v0 and so the exported X position.
        text = run('scalar-movk-xor', program[:5] + [0xb014fffe, 0x8915c114, 0x36020015] + program[6:])
        xor = re.search(r'(%[\w.]+) = xor i32 -2, -1\n', text)
        assert xor, text
        assert_position_x(text, r'and i32 ' + re.escape(xor[1]) + ',')
        # s_not_b32, s_brev_b32 and s_bfe_i32 on the same s20 = -2 go through the shared scalar ALU.
        movk = 0xb014fffe  # s_movk_i32 s20, 0xfffe
        use = 0x36020015   # v_and_b32 v1, s21, v0
        text = run('scalar-not', program[:5] + [movk, 0xbe950714, use] + program[6:])  # s_not_b32 s21, s20
        inverted = re.search(r'(%[\w.]+) = xor i32 -2, -1\n', text)
        assert inverted, text
        assert_position_x(text, r'and i32 ' + re.escape(inverted[1]) + ',')
        text = run('scalar-brev', program[:5] + [movk, 0xbe950b14, use] + program[6:])  # s_brev_b32 s21, s20
        reversed_bits = re.search(r'(%[\w.]+) = call i32 @dx\.op\.unary\.i32\(i32 30, i32 -2\)', text)
        assert reversed_bits, text
        assert_position_x(text, r'and i32 ' + re.escape(reversed_bits[1]) + ',')
        # s_bfe_i32 s21, s20, 0x80004: 8 bits from bit 4, sign-extended (an arithmetic shift, not a logical one).
        text = run('scalar-bfe-i32', program[:5] + [movk, 0x9415ff14, 0x00080004, use] + program[6:])
        signed = re.search(r'(?P<shifted>%[\w.]+) = ashr i32 -2, %[\w.]+\n.*?'
                           r'(?P<up>%[\w.]+) = shl i32 (?P=shifted), (?P<pad>%[\w.]+)\n'
                           r'\s*%[\w.]+ = ashr i32 (?P=up), (?P=pad)\n', text, re.S)
        assert signed and not re.search(r'= lshr i32 -2,', text), text
        # SCC: s_cmp_eq_u32 s20, 0 sets it, then s_cselect_b32 s21, 1, 0 reads it after the op.
        # s_brev_b32 leaves the compare's SCC; s_not_b32 replaces it with (result != 0).
        compare, cselect = 0xbf068014, 0x85158081
        text = run('scalar-brev-keeps-scc', program[:5] + [movk, compare, 0xbe960b14,  # s_brev_b32 s22, s20
                                                          cselect, use] + program[6:])
        kept_scc = re.search(r'(?P<cmp>%[\w.]+) = icmp eq i32 -2, 0\n\s*(?P<scc>%[\w.]+) = zext i1 (?P=cmp) to i32\n.*?'
                             r'(?P<test>%[\w.]+) = icmp ne i32 (?P=scc), 0\n\s*'
                             r'(?P<pick>%[\w.]+) = select i1 (?P=test), i32 1, i32 0\n', text, re.S)
        assert kept_scc, text
        assert_position_x(text, r'and i32 ' + re.escape(kept_scc['pick']) + ',')
        text = run('scalar-not-sets-scc', program[:5] + [movk, compare, 0xbe960714,  # s_not_b32 s22, s20
                                                         cselect, use] + program[6:])
        not_scc = re.search(r'(?P<not>%[\w.]+) = xor i32 -2, -1\n.*?'
                            r'(?P<nz>%[\w.]+) = icmp ne i32 (?P=not), 0\n\s*(?P<scc>%[\w.]+) = zext i1 (?P=nz) to i32\n.*?'
                            r'(?P<test>%[\w.]+) = icmp ne i32 (?P=scc), 0\n\s*'
                            r'(?P<pick>%[\w.]+) = select i1 (?P=test), i32 1, i32 0\n', text, re.S)
        assert not_scc, text
        assert_position_x(text, r'and i32 ' + re.escape(not_scc['pick']) + ',')
        for scalar_k_case, scalar_k_word, scalar_k_reason in (
            ('scalar-not-exec', 0xbefe0714, 'mesh scalar write to EXEC'),    # s_not_b32 exec_lo, s20
            ('scalar-brev-vcc', 0xbeea0b14, 'mesh scalar write to VCC'),     # s_brev_b32 vcc_lo, s20
            ('scalar-not-vcc-hi', 0xbeeb0714, 'mesh scalar write to VCC'),   # s_not_b32 vcc_hi, s20
            ('scalar-movk-vcc', 0xb06afffe, 'unsupported mesh instruction or EXEC state: s_movk_i32'),
            ('scalar-movk-exec', 0xb07efffe, 'unsupported mesh instruction or EXEC state: s_movk_i32'),
            ('scalar-movk-m0', 0xb07cfffe, 'unsupported mesh instruction or EXEC state: s_movk_i32'),
            ('scalar-xor-exec', 0x897ec114, 'unsupported mesh instruction or EXEC state: s_xor_b32'),
            ('scalar-xor-vcc', 0x896ac114, 'unsupported mesh instruction or EXEC state: s_xor_b32'),
        ):
            run(scalar_k_case, program[:5] + [scalar_k_word] + program[5:], '+0x14: ' + scalar_k_reason)
        # VOP3 v_and_or_b32 v1, v0, s20, s21 is (S0 & S1) | S2 through the
        # shared three-source rule; s20 is 0x0000ffff and s21 0x00ff0000.
        and_or = program[:5] + [
            *_sop1_literal(3, 20, 0x0000FFFF), *_sop1_literal(3, 21, 0x00FF0000),
            *_vop3(0x371, 1, 256, 20, 21)] + program[6:]
        text = run('v-and-or-b32', and_or)
        masked = re.search(r'(?P<low>%[\w.]+) = and i32 (?P<value>%[\w.]+), 65535\n'
                           r'\s*(?P<result>%[\w.]+) = or i32 (?P=low), 16711680\n', text)
        assert masked, text
        assert_export_column(text, masked['result'], 0)
        run('v-and-or-b32-unproven', program[:5] + [
            *_sop1_literal(3, 20, 0x0000FFFF), *_vop3(0x371, 1, 256, 20, 24)] + program[6:],
            '+0x1c: unbound numeric SGPR s24')
        # VOP3 v_xad_u32 v1, v0, s20, s21 is (S0 ^ S1) + S2 through the
        # shared three-source rule; s20 is 0x0000ffff and s21 0x00ff0000.
        xad = program[:5] + [
            *_sop1_literal(3, 20, 0x0000FFFF), *_sop1_literal(3, 21, 0x00FF0000),
            *_vop3(0x345, 1, 256, 20, 21)] + program[6:]
        text = run('v-xad-u32', xad)
        xored = re.search(r'(?P<low>%[\w.]+) = xor i32 %[\w.]+, 65535\n'
                          r'\s*(?P<sum>%[\w.]+) = add i32 (?P=low), 16711680\n', text)
        assert xored, text
        assert_export_column(text, xored['sum'], 0)
        run('v-xad-unproven', program[:5] + [
            *_sop1_literal(3, 20, 0x0000FFFF), *_vop3(0x345, 1, 256, 20, 24)] + program[6:],
            '+0x1c: unbound numeric SGPR s24')
        # VOP1 0x27: v_log_f32 v1, v0 is DXIL Log (dx.op.unary.f32 opcode 23).
        text = run('v-log-f32', program[:5] + program[6:7] + [_vop1(0x27, 1, 256)] + program[7:])
        logarithm = re.search(r'(?P<log>%[\w.]+) = call float @dx\.op\.unary\.f32\(i32 23, float [^\n]+\)[^\n]*\n',
                              text)
        assert logarithm, text
        assert_position_x(text, rf'bitcast float {re.escape(logarithm["log"])} to i32')
        # VOP3B v_sub_co_u32 v3, vcc, 0, 1 writes the wrapped difference and the
        # borrow lane bit to VCC. v_cndmask_b32 v1, 4, 9, vcc reads that bit.
        sub_co = program[:5] + program[6:7] + [
            *_vop3b(0x310, 3, 106, 128, 129),
            *_vop3(0x101, 1, 132, 137, 106),
        ] + program[7:]
        text = run('v-sub-co-u32-vcc-cndmask', sub_co)
        borrowed = re.search(
            r'(?P<diff>%[\w.]+) = sub i32 0, 1\n'
            r'\s*(?P<borrow>%[\w.]+) = icmp ult i32 0, 1\n'
            r'\s*(?P<bit>%[\w.]+) = zext i1 (?P=borrow) to i32\n'
            r'.*?(?P<take>%[\w.]+) = icmp ne i32 (?P=bit), 0\n'
            r'\s*(?P<pick>%[\w.]+) = select i1 (?P=take), i32 9, i32 4\n',
            text, re.S)
        assert borrowed, text
        assert_position_x(text, r'select i1 ' + re.escape(borrowed['take']) + r', i32 9, i32 4')
        # v_subrev_co_u32 v1, vcc, 3, 8 subtracts the sources in reverse: 8 - 3.
        text = run('v-subrev-co-u32-swapped', program[:5] + program[6:7] + [
            *_vop3b(0x319, 1, 106, 131, 136)] + program[7:])
        assert re.search(r'%[\w.]+ = sub i32 8, 3\n', text), text
        assert 'sub i32 3, 8' not in text
        assert re.search(r'%[\w.]+ = icmp ult i32 8, 3\n', text), text
        assert_position_x(text, r'sub i32 8, 3\b')
        # v_cvt_f16_f32 narrows with the shared nearest-even integer conversion
        # and keeps the destination's high half; POS0.x exports the whole word.
        for name, source, bits in (
            ('v-cvt-f16-f32-normal', 242, '1065353216'),     # 1.0f
            ('v-cvt-f16-f32-zero', 128, '0'),                # 0.0f
            ('v-cvt-f16-f32-negative', 245, '-1073741824'),  # -2.0f
        ):
            words = program[:6] + [_vop1(1, 3, source), _vop1(0x0A, 1, 259)] + program[6:]
            assert_half_narrowing(run(name, words), bits)
        run('v-cvt-f16-f32-unproven-source',
            program[:6] + [_vop1(1, 3, 242), _vop1(0x0A, 1, 280)] + program[6:],
            '+0x1c: unproven mesh entry register 280')
        # A destination never written has no defined high half to keep. v5 is overwritten before any read,
        # so the conversion translates; a read of the undefined high half is refused (cvt-f16-over-widen-*).
        text = run('v-cvt-f16-f32-unwritten-destination',
                   program[:6] + [_vop1(1, 3, 242), _vop1(0x0A, 5, 259)] + program[6:])
        assert '-65536' not in text, text
        # The three primitive slots are 9-bit indices with the edge flag in
        # bit 9. 0x20280600 encodes (0,1,2) with all three edge flags set.
        edge = program.copy()
        edge[14] = 0x20280600
        text = run('edge-flags', edge)
        assert 'and i32 %t22, 511' in text
        assert 'and i32 %t26, 511' in text
        assert 'and i32 %t30, 511' in text
        assert '1023' not in text
        # A per-vertex raw PARAM0.xy must have the same semantic/channel
        # indices as the corresponding fixed PS reads.
        varying = program[:13] + [0xf8000203,0x00000201] + program[13:]
        text = run('varyings',varying)
        assert 'TEXCOORD' in text and 'storeVertexOutput.f32(i32 171, i32 2' in text
        # Runtime root constants select an actual scalar diamond. Each path
        # defines s20, consumed by a vertex export after the join.
        rs = root / 'fixture.hlsl'
        root_signature = raw.with_suffix('.root')
        rs.write_text('#define RS "RootConstants(num32BitConstants=1,b0),DescriptorTable(SRV(t0)),'
                      'RootConstants(num32BitConstants=2,b1)"')
        subprocess.run([sdk/'dxc.exe','-T','rootsig_1_1','-E','RS','-Fo',root_signature,rs], check=True)
        branch_root = root_signature.read_bytes()
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 21 0 1\ntable 16 1')
        controlled = program.copy()
        controlled[7] = 0x7e020c14  # read joined s20
        # Clear the high address. Read the four-word V# at table byte
        # offset zero, then fetch a word from that SRV only on the else arm.
        words = [0xbe910380,0xf4080608,0xfa000000,
                 0xbf0c8015,0xbf840002,0xbe940381,0xbf820002,
                 0xf420050c,0xfa000000]
        text = run('root-branch',words+controlled)
        for marker in ('cbufferLoadLegacy','rawBufferLoad','phi i32','storeVertexOutput'):
            assert marker in text, marker

        # A load through a descriptor-table texture (#3703): s_load_dwordx8 s[24:31], s[16:17], 0 reads the eight
        # descriptor words; image_load v1, v[1:2], s[24:31] dmask:0x2 dim:2D unorm reads one channel at (v1, v2).
        texture_load = [0xbe910380, 0xf40c0608, 0xfa000000, 0xbf8cc07f]  # s_mov_b32 s17, 0; load; s_waitcnt
        def table_texture(image=(0xf0001208, 0x00060101), extra=(), skip=False, after=()):
            body = [*extra, *image]
            if skip:  # v3 = 0 for every lane; then under v_cmpx_eq_u32 1, v0 and an EXECZ skip; then full EXEC
                body = [0x7e060280, 0x7da40081, 0xbf880000 | len(body), *body, 0xbefe04c1, *after]
            return texture_load + program[:7] + body + program[7:]
        texture_2d = r'%dx\.types\.ResourceProperties \{ i32 2, i32 1033 \}'  # Texture2D<4 x f32>
        texture_read = r'@dx\.op\.textureLoad\.f32\(i32 66, %dx\.types\.Handle %[\w.]+, i32 0, i32 %[\w.]+, i32 %[\w.]+, i32 undef'
        skip_into_v3 = (0xf0001208, 0x00060301)  # the same load into v3
        for name, words_in in (('table-texture-load', table_texture()),
                               ('table-texture-load-xy', table_texture(image=(0xf0001308, 0x00060101))),
                               ('table-texture-load-skip', table_texture(image=skip_into_v3, skip=True))):
            text = run(name, words_in)
            assert re.search(texture_2d, text) and re.search(texture_read, text), text
        # With a reaching value, the narrowed load selects the old value for inactive lanes.
        text = run('table-texture-load-skip-read-after',
                   table_texture(image=skip_into_v3, skip=True, after=[0x7e020303]))  # v_mov_b32 v1, v3
        merged = re.search(r'(%[\w.]+) = select i1 %[\w.]+, i32 %[\w.]+, i32 0\b', text)
        assert merged, text
        assert_position_x(text, rf'phi i32 \[ 0, %mesh_empty\d+ \], '
                                rf'\[ {re.escape(merged[1])}, %mesh_done\d+ \]')
        run('table-texture-load-skip-unseeded',
            table_texture(image=(0xf0001208, 0x00061e01), skip=True, after=[0x7e02031e]),  # v_mov_b32 v1, v30
            'graphics register undefined on an incoming path: 286')
        text = run('table-texture-load-d16', table_texture(image=(0xf0001308, 0x80060101)))
        assert re.search(texture_2d, text) and re.search(texture_read, text), text
        high = re.search(r'(%[\w.]+) = shl i32 %[\w.]+, 16\b', text)
        assert high and re.search(rf'or i32 %[\w.]+, {re.escape(high[1])}\b', text), text
        run('table-texture-load-overwritten', table_texture(extra=[0xbe990380]),  # s_mov_b32 s25, 0
            'non-contiguous resource descriptor')

        # s20 = root0[0]; v_cmp_gt_u32_e64 vcc, s20, 6.
        copy_root = [0xbe940315]
        compare_root = [0xd4c4006a, 0x00010c14]
        choose_output = [0xbf860002, 0xbe940381, 0xbf820001, 0xbe940382]
        text = run('root-vcc-branch', copy_root+compare_root+choose_output+controlled)
        assert 'cbufferLoadLegacy' in text and 'storeVertexOutput' in text
        root_word = re.search(r'(%[\w.]+) = extractvalue %dx.types.CBufRet.i32 %[\w.]+, 0', text)
        assert root_word, text
        compares_root = r'(?P<cmp>%[\w.]+) = icmp u(?:gt|le) i32 ' + re.escape(root_word[1]) + r', 6\b'
        branches_on_compare = r'br i1 (?P=cmp),'
        branches_on_zero = (r'(?P<word>%[\w.]+) = zext i1 (?P=cmp) to i32.*?'
                            r'(?P<zero>%[\w.]+) = icmp eq i32 (?P=word), 0\b.*?br i1 (?P=zero),')
        assert re.search(compares_root + r'.*?(?:' + branches_on_compare + '|' + branches_on_zero + ')',
                         text, re.DOTALL), text
        text = run('scalar-buffer-vcc-branch', words[:3]+words[7:]+compare_root+choose_output+controlled)
        assert 'rawBufferLoad' in text and 'br i1' in text
        # A buffer load whose address is the same in every lane is uniform, so READFIRSTLANE reads it
        # directly instead of broadcasting lane 0 through groupshared memory.
        uniform_read = [0x7e280506]  # v_readfirstlane_b32 s20, v6
        for name, load in (('uniform-load-off', [0xe0300014, 0x80060600]),  # buffer_load_dword v6, off, s[24:27], 0 offset:20
                           ('uniform-load-root-soffset', [0xe0300014, 0x15060600])):  # ... s[24:27], s21 offset:20
            text = run(name, words[:3] + load + uniform_read + controlled)
            loaded = re.search(r'(%[\w.]+) = extractvalue %dx\.types\.ResRet\.i32 %[\w.]+, 0\n', text)
            assert 'rawBufferLoad' in text and loaded and '@meshReadFirstLane' not in text, text
            assert re.search(r'uitofp i32 ' + re.escape(loaded[1]) + r' to float', text), text
        # A per-lane offset is not uniform, even from a uniform VGPR, so lane 0 is broadcast.
        text = run('uniform-load-offen', words[:3] + [0x7e020215, 0xe0301014, 0x80060601] +  # v1 = s21; ... v1 offen
                   uniform_read + controlled)
        assert '@meshReadFirstLane' in text, text
        # Convert a whole-wave scalar through a VGPR before READFIRSTLANE.
        wave_body = words[7:] + [0x7e340e14, 0x7e30051a] + compare_root + choose_output
        wave_range = [0xb0140003, 0xbe8c047e, 0x7da80014, 0xbf880000 | len(wave_body)]
        run('scalar-buffer-vcc-under-wave-skip', flat[:8]+words[:3]+wave_range+wave_body+[0xbefe040c]+program)

        vcc_refusal = 'VCC branch without a whole-wave mask'
        lane_id = program[3:5]  # v0 = mbcnt_lo(-1, 0)
        compare_lane = [0x7d880014]  # v_cmp_gt_u32_e32 vcc, s20, v0
        run('lane-vcc-branch', copy_root+lane_id+compare_lane+choose_output+controlled, vcc_refusal)
        # v_cmpx_eq_u32 0, v0 narrows EXEC without proving wave nonemptiness.
        # Restore full EXEC before the scalar branch to isolate the VCC check.
        run('narrowed-vcc-branch', copy_root+lane_id+[0x7da40080]+compare_root+
            [0xbefe04c1]+choose_output+controlled, vcc_refusal)
        run('overwritten-vcc-branch', copy_root+lane_id+compare_root+compare_lane+
            choose_output+controlled, vcc_refusal)

        # Seed VCC so both edges have a value to merge. A VCC write inside
        # a per-lane skip or diamond cannot supply a whole-wave branch mask.
        seed_vcc = [0xbeea04c1]  # s_mov_b64 vcc, -1
        restore_full_exec = [0xbefe04c1]
        run('skip-uniform-vcc', copy_root+lane_id+seed_vcc+[0x7da40080, 0xbf880002]+
            compare_root+restore_full_exec+choose_output+controlled, vcc_refusal)

        diamond_body = ([0xbe9e047e, 0x7d280014, 0xbf880002]+compare_root+
                        [0x8afe7e1e, 0xbf880001, 0xbf800000, 0xbefe041e]+choose_output)
        wave_skip = [0xbf061414, 0x85a080c1, 0x87fe7e20, 0xbf880000 | len(diamond_body)]
        run('diamond-known-vcc', copy_root+lane_id+seed_vcc+wave_skip+diamond_body+
            restore_full_exec+controlled, vcc_refusal)

        # Inside an entered lane skip, a scalar buffer load from a uniform address is the same in
        # every running thread, so a compare of it is a wave-uniform VCC once ANDed with EXEC.
        lane_load = words[7:]  # s_buffer_load_dword s20, s[24:27], 0
        lane_test = [0xd4010004, 0x00010014,  # v_cmp_lt_f32_e64 s[4:5], s20, 0
                     0x87ea047e,              # s_and_b64 vcc, exec, s[4:5]
                     0xbf870001, 0x7e0602f2]  # s_cbranch_vccnz over v_mov_b32 v3, 1.0
        def lane_skip(body):
            # Before the allocation: v3 = 0 for every lane; v_cmpx_eq_u32 1, v0 and an EXECZ skip;
            # full EXEC. After it, v1 = v3.
            return (words[:3] + lane_id + [0x7e060280, 0x7da40081, 0xbf880000 | len(body), *body, 0xbefe04c1] +
                    program[:7] + [0x7e020303] + program[7:])
        text = run('scalar-buffer-vcc-under-lane-skip', lane_skip(lane_load + lane_test))
        loaded = re.search(r'(%[\w.]+) = extractvalue %dx\.types\.ResRet\.i32 %[\w.]+, 0\n', text)
        assert 'rawBufferLoad' in text and loaded, text
        # The skip body branches on the compare of the loaded word alone.
        assert re.search(r'mesh_work\d+:.*?(?P<f>%[\w.]+) = bitcast i32 ' + re.escape(loaded[1]) + r' to float\n'
                         r'.*?(?P<c>%[\w.]+) = fcmp olt float (?P=f), %[\w.]+\n'
                         r'.*?(?P<w>%[\w.]+) = zext i1 (?P=c) to i32\n'
                         r'.*?(?P<t>%[\w.]+) = icmp ne i32 (?P=w), 0\n'
                         r'\s*br i1 (?P=t), label %mesh_edge\d+, label %mesh_fall\d+', text, re.S), text
        # Loaded under a narrower EXEC than the skip's guard, the value is missing in the other
        # guard lanes after the restore, so the compare stays unproven.
        narrowed_load = [0xbe88047e, 0x7da40080, *lane_load, 0xbefe0408]  # save EXEC; CMPX 0 == v0; load; restore
        run('scalar-buffer-vcc-narrowed-load', lane_skip(narrowed_load + lane_test), vcc_refusal)
        # Under an open scalar branch the load is not recorded as uniform.
        open_branch = [0xbf068015, 0xbf850000 | (len(lane_load) + len(lane_test))]  # s21 == 0 skips to the restore
        run('scalar-buffer-vcc-open-branch', lane_skip(open_branch + lane_load + lane_test), vcc_refusal)

        # SOP2 0x09, s20 = max(s20, 31). The joined input stays dynamic.
        scalar_max = [0x8494ff14, 31]
        text = run('s-max-u32', words + scalar_max + controlled)
        assert 'icmp ugt i32' in text
        assert_position_x(text, r'select i1 [^\n]*, i32 31')
        typed = [0xbe9e0317,0xbe9f0380,          # copy the heap base; zero high address
                 0x8715ff15,31,0x8f158515,        # (root0[0] & 31) * descriptor size
                 0xf408080f,0x2a000000,           # load V# into s32:s35
                 0x7e020280,0xe0002000,0x80080a01] # v10 = formatted element v1 (index zero)
        exported = program.copy()
        exported[7] = 0x7e020d0a  # v_cvt_f32_u32 v1,v10
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 21 0 1\ntable 16 1\nresource_heap 23')
        run('unknown-heap-view',typed+exported,'selected GPU slot')
        typed_layout = layout.read_text() + '\nvalidate_uint_heap_reads'
        layout.write_text(typed_layout)
        text=run('typed-heap',typed+exported)
        for marker in ('createHandleFromHeap', 'bufferLoad.i32', 'i32 261'):
            assert marker in text, marker
        overwritten = typed[:7] + [0xbea10380] + typed[7:]
        run('overwritten-heap-word',overwritten+exported,'overwritten mesh heap descriptor')
        # The slot 57 descriptor load may be eight dwords wide: the same heap
        # address and proven selector fetch one 32-byte descriptor, and the
        # first four words stay the V# a typed load consumes.
        x8_fetch = [0xf40c080f, 0x2a000000]  # s_load_dwordx8 s[32:39], s[30:31], s21
        x8_load = [0x7e020280,0xe0002000,0x80080a01]  # v1 = 0; buffer_load_format_x v10, v1, s[32:35] idxen
        text = run('typed-heap-descriptor-x8', typed[:5] + x8_fetch + x8_load + exported)
        for marker in ('createHandleFromHeap', 'bufferLoad.i32', 'i32 261'):
            assert marker in text, marker
        run('typed-heap-descriptor-x16', typed[:5] + [0xf410080f, 0x2a000000] + x8_load + exported,
            '+0x14: unsupported mesh heap descriptor address')
        run('typed-heap-descriptor-unproven',
            [0xbe9e0317,0xbe9f0380,0x8f148415] + [0xf40c080f, 0x28000000] + x8_load + exported,
            '+0xc: mesh heap slot lacks masked root constant provenance')
        # Unindexed buffer_load_format_x reads element 0 without touching vaddr, and its result is uniform under full EXEC.
        heap_setup = typed[:7]
        load_idxen = [0xe0002000, 0x80080a01]  # buffer_load_format_x v10, v1, s[32:35], 0 idxen
        load_elem0 = [0xe0000000, 0x80080a0f]  # buffer_load_format_x v10, off, s[32:35], 0 (v15 deliberately undefined)
        text = run('typed-heap-element-zero', heap_setup + load_elem0 + exported)
        assert re.search(r'bufferLoad\.i32\(i32 68, %dx\.types\.Handle %[\w.]+, i32 0, i32 undef\)', text), text
        readfirst_exported = exported.copy()
        readfirst_exported[7] = 0x7e020c12  # v_cvt_f32_u32 v1, s18
        text = run('typed-heap-element-zero-uniform', heap_setup + load_elem0 + [0x7e24050a] + readfirst_exported)
        assert re.search(r'bufferLoad\.i32\(i32 68, %dx\.types\.Handle %[\w.]+, i32 0, i32 undef\)', text), text
        assert 'addrspace(3)' not in text and '@dx.op.barrier' not in text, text

        # The root-derived SCC selects a lane-indexed buffer load or a literal,
        # with the broadcast in the full-EXEC join that both paths reach.
        join_load = [0xbf068015, 0xbf840002, 0x7e140285, 0xbf820002,  # s21 == 0; v10 = 5 on one arm
                     0xe0002000, 0x80080a00]  # v10 = typed load at v0 on the other arm
        text = run('readfirstlane-buffer-phi',
                   heap_setup + program[3:5] + join_load + [0x7e24050a] + readfirst_exported)
        (source, result), = assert_readfirstlane_broadcast(text, 64)
        loaded = re.search(r'(%[\w.]+) = call %dx\.types\.ResRet\.i32 @dx\.op\.bufferLoad\.i32\(', text)
        assert loaded, text
        word = re.search(r'(%[\w.]+) = extractvalue %dx\.types\.ResRet\.i32 ' + re.escape(loaded[1]) + r', 0', text)
        assert word, text
        phi = re.search(rf'{re.escape(source)} = phi i32 [^\n]*', text)
        assert phi and f'[ {word[1]},' in phi[0] and '[ 5,' in phi[0], text
        assert_position_x(text, rf'load i32, i32 addrspace\(3\)\*')
        assert re.search(rf'uitofp i32 {re.escape(result)} to float', text), text
        run('readfirstlane-heap-selector',
            varying_source + [0x7e2a0506] + heap_setup + load_elem0 + exported,  # overwrite root s21
            'mesh heap slot lacks masked root constant provenance')
        # buffer_load_format_x inside a per-lane EXECZ skip preserves inactive lanes' pre-skip value via select + phi.
        def skip_load(body, seed=True):
            pre = [0x7e140287] if seed else []  # v_mov_b32 v10, 7
            return heap_setup + exported[:7] + pre + [0x7da40081, 0xbf880000 | len(body), *body, 0xbefe04c1] + exported[7:]
        text = run('typed-heap-lane-skip', skip_load(load_idxen))
        for marker in ('createHandleFromHeap', 'bufferLoad.i32', 'i32 261'):
            assert marker in text, marker
        assert re.search(r'select i1 %[\w.]+, i32 %[\w.]+, i32 7\b', text), text
        assert re.search(r'phi i32 \[ 7, %mesh_empty\d+ \]', text), text
        text = run('typed-heap-lane-skip-element-zero', skip_load(load_elem0))
        assert re.search(r'bufferLoad\.i32\(i32 68, %dx\.types\.Handle %[\w.]+, i32 0, i32 undef\)', text), text
        assert re.search(r'select i1 %[\w.]+, i32 %[\w.]+, i32 7\b', text), text
        # Negative controls: fresh VGPR read after non-limit skip, narrowed EXEC without EXECZ, per-lane readfirstlane,
        # multi-channel _xy, and nonzero immediate offset.
        run('typed-heap-lane-skip-undef', skip_load(load_idxen, seed=False),
            'graphics register undefined on an incoming path: 266')
        run('typed-heap-no-skip', heap_setup + exported[:7] + [0x7e140287, 0x7da40081, *load_idxen, 0xbefe04c1] + exported[7:],
            'unsupported mesh instruction or EXEC state: buffer_load_format_x')
        run('typed-heap-per-lane-readfirstlane', skip_load(load_elem0 + [0x7e24050a]),
            'unsupported mesh instruction or EXEC state: v_readfirstlane_b32')
        run('typed-heap-xy-full', heap_setup + [0x7e020280, 0xe0042000, 0x80080a01] + exported,
            'unsupported mesh instruction or EXEC state: buffer_load_format_xy')
        run('typed-heap-xy-skip', skip_load([0xe0042000, 0x80080a01]),
            'unsupported mesh instruction or EXEC state: buffer_load_format_xy')
        # The same load from a V# read whole out of a bound descriptor table (root parameter 1, t0) goes
        # through the shared typed-buffer SRV path instead of the resource heap.
        heap_layout = layout.read_text()
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 21 0 1\ntable 16 1')
        table_setup = [0xbe910380, 0xf4080608, 0xfa000000]  # s_mov_b32 s17, 0; s_load_dwordx4 s[24:27], s[16:17], 0
        table_idxen = [0xe0002000, 0x80060a01]               # buffer_load_format_x v10, v1, s[24:27], 0 idxen
        def table_load(body, seed=True):
            pre = [0x7e140287] if seed else []  # v_mov_b32 v10, 7
            return table_setup + exported[:7] + pre + [0x7da40081, 0xbf880000 | len(body), *body, 0xbefe04c1] + exported[7:]
        text = run('typed-table', table_setup + [0x7e020280] + table_idxen + exported)  # v1 = 0
        assert 'bufferLoad.i32' in text and 'createHandleFromHeap' not in text, text
        text = run('typed-table-lane-skip', table_load(table_idxen))
        assert 'bufferLoad.i32' in text and 'createHandleFromHeap' not in text, text
        assert re.search(r'select i1 %[\w.]+, i32 %[\w.]+, i32 7\b', text), text
        assert re.search(r'phi i32 \[ 7, %mesh_empty\d+ \]', text), text
        run('typed-table-lane-skip-undef', table_load(table_idxen, seed=False),
            'graphics register undefined on an incoming path: 266')
        text = run('typed-table-xy', table_setup + [0x7e020280, 0xe0042000, 0x80060a01] + exported)
        assert 'bufferLoad.i32' in text and 'createHandleFromHeap' not in text, text
        run('typed-table-no-skip', table_setup + exported[:7] + [0x7e140287, 0x7da40081, *table_idxen, 0xbefe04c1] +
            exported[7:], 'unsupported mesh instruction or EXEC state: buffer_load_format_x')
        # Under full EXEC a table load at a uniform index is uniform, so READFIRSTLANE may read it; the index is
        # read before the load, which may overwrite it.
        for name, load in (('typed-table-uniform-index', [0x7e020215] + table_idxen + [0x7e24050a]),  # v1 = s21
                           ('typed-table-uniform-index-in-place', [0x7e020215, 0xe0002000, 0x80060101,  # v1 = load at v1
                                                                   0x7e240501])):  # v_readfirstlane_b32 s18, v1
            text = run(name, table_setup + load + readfirst_exported)
            loaded = re.search(r'(%[\w.]+) = extractvalue %dx\.types\.ResRet\.i32 %[\w.]+, 0\n', text)
            assert 'bufferLoad.i32' in text and loaded and '@meshReadFirstLane' not in text, text
            assert re.search(r'uitofp i32 ' + re.escape(loaded[1]) + r' to float', text), text
        text = run('typed-table-lane-index-readfirstlane', table_setup + readfirst_exported[:7] +
                   [0xe0002000, 0x80060a00, 0x7e24050a] + readfirst_exported[7:])  # index v0, the lane's thread
        assert '@meshReadFirstLane' in text, text
        layout.write_text(heap_layout)
        run('typed-heap-offset-skip', skip_load([0xe0002004, 0x80080a01]),
            'formatted load requires zero or a single linear index')
        # Inside a whole-wave lane-limit skip (v_cmpx_gt_u32 + s_cbranch_execz), a fresh destination VGPR keeps its
        # lane-count bound across EXEC restore, uniform element-0 loads permit readfirstlane inside the skip, and
        # unmasked reads after restore are still refused.
        wave_limit_body = load_elem0 + [0x7e24050a]  # element 0 -> v10; v_readfirstlane_b32 s18, v10
        wave_limit_prefix = (
            heap_setup + flat + guarded_alloc +
            [0xb0140003, 0xbe8c047e, 0x7da80014, 0xbf880000 | len(wave_limit_body), *wave_limit_body, 0xbefe040c]
        )
        wave_limit_consume = [0x7d880014, 0xbe8e246a, 0xbf880001, 0x7e38030a, 0xbefe040e]  # v28 = v10 under thread < s20
        text = run('typed-heap-whole-wave-bounded', wave_limit_prefix + wave_limit_consume + program[3:])
        assert 'phi i32 [ 0, %mesh_empty' in text and 'bufferLoad.i32' in text, text
        run('typed-heap-whole-wave-unmasked-refused', wave_limit_prefix + [0x7e38030a] + program[3:],
            'mesh register read outside its proven lane range: 266')
        # Inside a SAVEEXEC then arm within an enclosing lane skip, buffer_load_format_x lowers cleanly.
        saveexec_load = [
            0x7d080015,  # v_cmp_gt_i32_e32 vcc, s21, v0
            0x87987e6a,  # s_and_b64 s[24:25], vcc, exec
            0xbe962418,  # s_and_saveexec_b64 s[22:23], s[24:25]
            0xbf880002, *load_idxen,
            0x8afe7e16, 0x7e140283,  # else: v10 = 3
        ]
        text = run('typed-heap-saveexec-then', skip_load(saveexec_load))
        assert 'bufferLoad.i32' in text and 'mesh_then' in text and 'phi i32' in text, text
        # Use the second dword of a separate root parameter so the report
        # and the DXIL both have to select the correct word.
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 20 2 2\nresource_heap 23\nvalidate_uint_heap_reads')
        masked = [0x8715ff15, 31]  # s_and_b32 s21, s21, 31
        shift5 = [0x8f158515]  # s_lshl_b32 s21, s21, 5
        extract = [0x9395ff15, 0x50006]  # s_bfe_u32 s21, s21, (5 << 16) | 6
        right6 = [0x90158615]  # s_lshr_b32 s21, s21, 6
        copied = [
            0xbe960315,  # s_mov_b32 s22, s21
            0x87159f16,  # s_and_b32 s21, s22, 31
            0x7e0c0215,  # v_mov_b32 v6, s21
            0xbe950380,  # overwrite s21 before restoring the slice
        ]
        read_lane = [0x7e2a0506]  # v_readfirstlane_b32 s21, v6
        cases = (
            ('bfe-shift', extract + shift5, 31, 6, 0),
            ('bfe-mul', extract + [0x9315a015], 31, 6, 0),  # s_mul_i32 s21, s21, 32
            ('right-and-shift', right6 + masked + shift5, 31, 6, 0),
            ('and-right-shift', [0x8715ff15, 0x1540] + right6 + shift5, 0x55, 6, 0),
            ('and-imm-first', [0x871515ff, 31] + shift5, 31, 0, 0),
            ('mul-imm-first', masked + [0x931515a0], 31, 0, 0),
            ('copied-slice', copied + read_lane + shift5, 31, 0, 0),
            ('copied-offset', masked + shift5 + [0x7e0c0215, 0xbe950380] + read_lane, 31, 0, 0),
            ('add-slot', extract + shift5 + [0x8015a015], 31, 6, 1),  # s_add_u32 s21, s21, 32
            ('or-slot', masked + shift5 + [0x881515ff, 1024], 31, 0, 32),  # s_or_b32 s21, 1024, s21
        )
        value = r'%[\w.]+'

        def heap_slot(seq):
            return typed[:2] + seq + typed[5:] + exported

        for name, seq, mask, shift, base in cases:
            result, out = compile_mesh(f'heap-{name}', heap_slot(seq))
            assert result.returncode == 0, result.stderr
            guard = f'requires_heap_r32_uint root=2 dword=1 mask={mask}'
            if shift:
                guard += f' shift={shift}'
            if base:
                guard += f' base={base}'
            assert [line for line in result.stdout.splitlines() if line.startswith('requires_heap_')] == [guard]
            text = subprocess.check_output([sdk/'dxc.exe', '-dumpbin', out], text=True)
            cbuffer = re.search(
                rf'(?P<row>{value}) = call %dx\.types\.CBufRet\.i32 @dx\.op\.cbufferLoadLegacy\.i32'
                rf'\(i32 59, %dx\.types\.Handle {value}, i32 0\)', text)
            assert cbuffer, text
            root_word = re.search(
                rf'({value}) = extractvalue %dx\.types\.CBufRet\.i32 {re.escape(cbuffer["row"])}, 1\b', text)
            assert root_word, text
            heap = re.search(
                rf'({value}) = call %dx\.types\.Handle @dx\.op\.createHandleFromHeap'
                rf'\(i32 218, i32 ({value}), i1 false, i1 true\)', text)
            assert heap, text
            selector = heap[2]
            ops = [('lshr', shift)] if shift else []
            ops += [('and', mask)]
            if base:
                ops += [('add', base)]
            for op, imm in reversed(ops):
                step = re.search(rf'{re.escape(selector)} = {op} i32 ({value}), {imm}\b', text)
                assert step, (op, imm, selector, text)
                selector = step[1]
            assert selector == root_word[1], (selector, root_word[1], text)
            view = re.search(
                rf'({value}) = call %dx\.types\.Handle @dx\.op\.annotateHandle'
                rf'\(i32 216, %dx\.types\.Handle {re.escape(heap[1])}, '
                r'%dx\.types\.ResourceProperties \{ i32 10, i32 261 \}\)', text)
            assert view and f'bufferLoad.i32(i32 68, %dx.types.Handle {view[1]},' in text, text

        missing_root_bits = 'mesh heap slot lacks masked root constant provenance'
        for name, seq in (
            ('unmasked', shift5),
            ('unmasked-right', right6 + shift5),
            ('all-bits-mask', right6 + [0x8715c115] + shift5),
            ('high-mask', [0x8715ff15, 0x0800001f] + shift5),
            ('wide-bfe', [0x9395ff15, 0x1c0000] + shift5),
            ('dynamic-bfe', [0x93951415] + shift5),
            ('dynamic-mask', [0x87151415] + shift5),
            ('shift4', masked + [0x8f158415]),
            ('shift6', masked + [0x8f158615]),
            ('mul16', masked + [0x93159015]),
            ('unscaled', extract),
            ('overwritten-copy', copied + [0x7e0c0280] + read_lane + shift5),
            ('unaligned-add', masked + shift5 + [0x80158115]),
            ('overlapping-or', masked + shift5 + [0x8815a015]),
            ('wrapping-add', masked + shift5 + [0x8015ff15, 0xffffffe0]),
        ):
            run(f'heap-{name}', heap_slot(seq), missing_root_bits)
        layout.write_text(typed_layout)
        texture = [
            0xbe9e0317, 0xbe9f0380,  # heap base and zero high word
            0x8f148515,  # s20 = s21 << 5
            0xf40c080f, 0x28000000,  # s_load_dwordx8 s[32:39], s[30:31], s20
            0x9394ff23, 0x4000c, 0x7e020214,  # v1 = base mip from descriptor word 3
            0xf0001f00, 0x00080a01,  # image_load 1D v[10:13] at v1
        ]
        texture_fetch = [
            0xbe9e0317, 0xbe9f0380,  # heap base and zero high word
            0x8715ff15, 31,          # mask the root selector
            0x8f148515,              # s20 = s21 << 5
            0xf40c080f, 0x28000000,  # s_load_dwordx8 s[32:39], s[30:31], s20
        ]
        texture_zero = [0x7e020280]  # v1 = 0
        texture_load = [0xf0001f00, 0x00080a01]  # image_load 1D v[10:13] at v1
        texture_numeric = [0x9394ff21, 0x4000c, 0x7e020214]  # v1 = field from word 1
        texture_export = program.copy()
        texture_export[7] = 0x7e020214  # v1 = s20; POS0.x exports the numeric descriptor word
        texture_gpu = [
            0xbe9e0317, 0xbe9f0380,
            0x8f148515,
            0xf40c080f, 0x28000000,
        ]
        # The runtime table supplies guest V# words to numeric scalar reads.
        result, out = compile_mesh('mesh-descriptor-word-1', texture_fetch + texture_numeric + texture_export)
        assert result.returncode == 0, result.stderr
        assert 'requires_mesh_descriptor_words root=1 t0,space2 entries=1024 words=8' in result.stdout, result.stdout
        text = subprocess.check_output([sdk/'dxc.exe','-dumpbin',out], text=True)
        for marker in ('bufferLoad.i32', 'createHandleFromBinding', 'icmp ult i32'):
            assert marker in text, marker
        text = run('mesh-descriptor-word-5',
                   texture_fetch + [0x9394ff25, 0x4000c, 0x7e020214] + texture_export)
        assert 'bufferLoad.i32' in text, text
        # A typed four-word heap fetch is not a V# table entry: its words keep refusing as numbers.
        typed_fetch = [0xbe9e0317, 0xbe9f0380, 0x8715ff15, 31, 0x8f158515, 0xf408080f, 0x2a000000]
        run('mesh-descriptor-non-descriptor',
            typed_fetch + [0x9394ff21, 0x4000c, 0x7e020214] + texture_export,
            'unbound numeric SGPR s33')
        # A 1D UNORM three-channel image uses the full V# consumer, with a root
        # or GPU-selected fetch, without the slot map. Four channels stay out.
        texture_load3 = [0xf0001700, 0x00080a01]  # image_load 1D v[10:13] at v1, dmask 0x7
        text = run('mesh-image-full-descriptor-root',
                   texture_fetch + texture_zero + texture_load3 + texture_export)
        assert 'createHandleFromHeap' in text and 'textureLoad.f32' in text, text
        text = run('mesh-image-full-descriptor-gpu',
                   texture_gpu + texture_zero + texture_load3 + texture_export)
        assert 'createHandleFromHeap' in text and 'textureLoad.f32' in text, text
        run('mesh-image-four-channel-without-map',
            texture_fetch + texture_zero + texture_load + texture_export,
            'unsupported mesh image load or descriptor')
        # An image consumer needs the slot map even with a zero coordinate, so
        # the descriptor-word read cannot refuse before the image does.
        run('mesh-texture-heap-without-map',
            texture_fetch + texture_zero + texture_load + texture_export,
            'unsupported mesh image load or descriptor')
        # The unmasked selector reaches the GPU-selected branch through the
        # proven 32-byte shift; its four-channel load stays outside the full-V#
        # consumer and still needs the remapped view.
        run('mesh-texture-heap-gpu-without-map',
            texture_gpu + texture_zero + texture_load + texture_export,
            'unsupported mesh image load or descriptor')
        with layout.open('a') as meta:
            meta.write('\ntexture_heap_slot_map')
        texture_mapped = texture_fetch + texture_numeric + texture_load
        text = run('mesh-texture-heap-slot-map', texture_mapped + texture_export)
        for marker in ('t0,space1', 'RawBuffer', 'createHandleFromHeap', 'textureLoad.f32', 'texture1d'):
            assert marker.lower() in text.lower(), marker
        text = run('mesh-texture-heap-gpu-slot-map',
                   texture_gpu + texture_zero + texture_load + texture_export)
        assert 'textureLoad.f32' in text and 'createHandleFromHeap' in text, text
        bad_shift = texture_mapped.copy()
        bad_shift[4] = 0x8f148415
        run('mesh-texture-heap-unaligned', bad_shift + texture_export, '32-byte alignment proof')
        bad_dim = texture_mapped.copy()
        bad_dim[-2] |= 8
        run('mesh-texture-heap-wrong-dimension', bad_dim + texture_export,
            'remapped Texture1D heap contract')
        run('mesh-texture-heap-overwritten',
            texture_mapped[:7] + [0xbea70380] + texture_mapped[7:] + texture_export,
            'overwritten mesh texture heap descriptor')
        # A full V# fetched from the resource heap drives a 1D UNORM load of
        # three channels without the slot map: createHandleFromHeap selects the
        # guest descriptor and textureLoad reads it at the VGPR coordinate.
        saved_layout = layout.read_text()
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 21 0 1\nresource_heap 23\nvalidate_uint_heap_reads')
        full_image = [
            0xbe9e0317, 0xbe9f0380,  # heap base and zero high word
            0x8715ff15, 31,          # mask the root selector
            0x8f158515,              # s21 = s21 << 5
            0xf40c080f, 0x2a000000,  # s_load_dwordx8 s[32:39], s[30:31], s21
            0x7e160280,              # v11 = 0
            0xf0001700, 0x0008130b,  # image_load v[19:21], v11, s[32:39] dmask:0x7 1D unorm
        ]
        image_export = program.copy()
        image_export[5] = 0x7e020313  # v_mov_b32 v1, v19
        image_export[6] = 0x7e040314  # v_mov_b32 v2, v20
        text = run('mesh-image-full-descriptor', full_image + image_export)
        assert 'createHandleFromHeap' in text, text
        loaded = re.search(r'(?P<load>%[\w.]+) = call %dx\.types\.ResRet\.f32 @dx\.op\.textureLoad\.f32'
                           r'\(i32 66, %dx\.types\.Handle %[\w.]+, i32 0, i32 (?:%[\w.]+|-?\d+)', text)
        assert loaded, text
        first = re.search(rf'(?P<value>%[\w.]+) = extractvalue %dx\.types\.ResRet\.f32 '
                          rf'{re.escape(loaded["load"])}, 0\n\s*'
                          rf'(?P<bits>%[\w.]+) = bitcast float (?P=value) to i32\n', text)
        assert first, text
        assert_position_x(text, rf'bitcast float {re.escape(first["value"])} to i32')
        for channel in (1, 2):
            assert re.search(rf'= extractvalue %dx\.types\.ResRet\.f32 '
                             rf'{re.escape(loaded["load"])}, {channel}\n', text), text
        unsupported_dim = full_image.copy()
        unsupported_dim[-2] = 0xf0001708  # dim 2D stays refused
        run('mesh-image-unsupported-dimension', unsupported_dim + image_export,
            'unsupported mesh image load or descriptor')
        layout.write_text(saved_layout)
        half_frontend = [0xcc210014, 242 | (242 << 9) | (242 << 18)]  # v_fma_mixlo_f16 v20, 1, 1, 1
        half_pack = [0xd711001a, 276 | (276 << 9)]  # pack the defined low half of v20 twice
        text = run('mesh-pack-from-defined-half',half_frontend+half_pack+program)
        assert 'legacyF32ToF16' in text
        run('mesh-pack-from-undefined-half',half_frontend+[half_pack[0] | 0x800, half_pack[1]]+program,
            'graphics register read includes undefined bits: 276')
        run('mesh-full-read-of-partial-half',half_frontend+[0x7e340314]+program,
            'graphics register read includes undefined bits: 276')
        # A mixed f16 pair writes the low and high halves of one VGPR; only
        # both together make the whole word readable.
        half_pair = [0xcc210014, 242 | (242 << 9) | (242 << 18),  # v_fma_mixlo_f16 v20, 1, 1, 1
                     0xcc220014, 242 | (242 << 9) | (242 << 18)]  # v_fma_mixhi_f16 v20, 1, 1, 1
        layout.write_text('mesh1 128 3 1 2 128 64')
        text = run('mesh-mixed-half-pair', program[:5] + half_pair + [0x7e020314] + program[6:])
        assert 'legacyF32ToF16' in text
        packed = re.findall(r'(%[\w.]+) = or i32 ', text)
        assert len(packed) >= 2, text
        assert_export_column(text, packed[-1], 0)
        run('mesh-mixed-half-single', program[:5] + half_frontend + [0x7e020314] + program[6:],
            'graphics register read includes undefined bits: 276')
        # GPU-selected slot through a view token: the heap byte offset is a dword read from a root-table buffer SRV,
        # times 32. The token at that address names the view; the shader checks it before reading the heap.
        select_word = [0xbe910380,                # s_mov_b32 s17, 0 (table high word)
                       0xf4080808,0xfa000000,     # s_load_dwordx4 s[32:35], s[16:17], 0 (table 1, slot 0)
                       0xf4200910,0xfa0007f8]     # s_buffer_load_dword s36, s[32:35], 0x7f8
        times_32 = [0x8f248524]                   # s_lshl_b32 s36, s36, 5
        heap_base = [0xbe9e0317,0xbe9f0380]       # s[30:31] = heap base s23, high word 0
        selected_fetch = [0xf4080a0f,0x48000000]  # s_load_dwordx4 s[40:43], s[30:31], s36
        formatted = [0x7e020280,0xe0002000,0x800a0a01]  # v1 = 0; buffer_load_format_x v10, v1, s[40:43] idxen
        selected = select_word + times_32 + heap_base + selected_fetch + formatted
        gpu_layout = 'mesh1 128 3 1 2 128 64\ntable 16 1\nresource_heap 23\nvalidate_uint_heap_reads'
        layout.write_text(gpu_layout)
        run('token-no-contract',selected+exported,missing_root_bits)
        masked_gpu_word = [0x87249f24]  # s_and_b32 s36, s36, 31
        run('masked-non-root',select_word+masked_gpu_word+times_32+heap_base+selected_fetch+formatted+exported,
            missing_root_bits)
        # A GPU-selected eight-dword descriptor fetch records its slot. The typed
        # consumer has no heap or token fetch and an image needs the slot map;
        # numeric reads take the runtime descriptor-word table.
        selected_x8 = select_word + times_32 + heap_base + [0xf40c080f, 0x48000000]
        run('gpu-heap-descriptor-x8-typed', selected_x8 + formatted + exported,
            'formatted mesh load lacks an R32_UINT resource heap contract')
        run('gpu-heap-descriptor-x8-image',
            selected_x8 + [0x7e020280, 0xf0001f00, 0x00080a01] + texture_export,
            'unsupported mesh image load or descriptor')
        text = run('gpu-heap-descriptor-word-1',
                   selected_x8 + [0x9394ff21, 0x4000c, 0x7e020214] + texture_export)
        assert 'bufferLoad.i32' in text, text
        text = run('gpu-heap-descriptor-word-5',
                   selected_x8 + [0x9394ff25, 0x4000c, 0x7e020214] + texture_export)
        assert 'bufferLoad.i32' in text, text
        # Without a guest descriptor-table root there is no register or space to bind the table.
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 21 0 1\nresource_heap 23\nvalidate_uint_heap_reads')
        run('gpu-heap-descriptor-word-no-table',
            heap_base + [0x8f158515, 0xf40c080f, 0x2a000000,
                         0x9394ff21, 0x4000c, 0x7e020214] + texture_export,
            'mesh descriptor word table requires a guest descriptor table')
        layout.write_text(gpu_layout)
        # A sixteen-dword table fetch is refused by the shared table bounds;
        # a sixteen-dword heap fetch without the validated branch still reaches
        # the write loop, which must stay inside the eight-word record.
        wide_table = [0xf4100808, 0xfa000000]
        run('mesh-table-wide-load', program[:5] + wide_table + [0x7e020220] + program[6:],
            'direct descriptor address outside bound table')
        layout.write_text('mesh1 128 3 1 2 128 64\nresource_heap 23')
        run('mesh-heap-wide-load',
            program[:5] + [0xbe9e0317, 0xbe9f0380, 0xf410080f, 0xfa000000] +
            [0x7e020220] + program[6:],
            'direct resource-heap load requires the selected GPU slot and its view type')
        layout.write_text('mesh1 128 3 1 2 128 64\ntable 16 1\nresource_heap 23\nheap_tokens')
        run('token-unvalidated',selected+exported,'mesh heap tokens require validated heap reads')
        token_layout = gpu_layout + '\nheap_tokens'

        def token_module(name, words, report):
            result, out = compile_mesh(name, words)
            assert result.returncode == 0, result.stderr
            assert report in result.stdout, result.stdout
            return subprocess.check_output([sdk/'dxc.exe','-dumpbin',out], text=True)

        def assert_token_guard(text, reads):
            # Token words (magic, id) and the kind word come from raw views; base, count and null from cbuffer b1.
            assert re.search(rf'icmp eq i32 [^\n]*, {0x56573258}\n', text), text  # heap_token_magic
            # heap_token_r32_uint_buffer as a bit test: (kind & 16) != 0, so other kind bits on the id still pass.
            typed = re.search(r'(%[\w.]+) = and i32 [^\n]*, 16\n', text)
            assert typed and re.search(r'icmp ne i32 ' + re.escape(typed[1]) + r', 0\n', text), text
            assert not re.search(r'icmp eq i32 [^\n]*, 16\n', text), text
            assert re.search(r'icmp ult i32', text), text
            assert 'waveIsFirstLane' in text and 'atomicBinOp.i32(i32 78' in text, text
            assert 'cbufferLoadLegacy' in text, text
            heaps = re.findall(r'createHandleFromHeap\(i32 218, i32 (%[\w.]+), i1 false, i1 (true|false)\)', text)
            assert len(heaps) == reads and all(u == 'false' for _, u in heaps), heaps
            for slot, _ in heaps:  # the slot is base + id or the null word, never the title's dword
                assert re.search(re.escape(slot) + r' = select i1 ', text), (slot, text)
            assert 'i32 10, i32 261' in text and 'bufferLoad.i32' in text, text

        layout.write_text(token_layout)
        text = token_module('token', selected+exported,
                            'requires_heap_tokens srv=1 kinds_srv=2 miss_uav=0 words=b1 reads=1')
        assert_token_guard(text, 1)
        # The token is read at the computed byte address: the selector dword shifted left by 5.
        loaded = re.search(r'(%[\w.]+) = call %dx\.types\.ResRet\.i32 @dx\.op\.rawBufferLoad\.i32\(i32 139, '
                           r'%dx\.types\.Handle %[\w.]+, i32 2040,', text)
        assert loaded, text
        selector = re.search(r'(%[\w.]+) = extractvalue %dx\.types\.ResRet\.i32 ' + re.escape(loaded[1]) + r', 0', text)
        assert selector, text
        shifted = re.search(r'(%[\w.]+) = shl i32 ' + re.escape(selector[1]) + r', ', text)  # amount: 5 & 31
        assert shifted, text
        assert re.search(r'rawBufferLoad\.i32\(i32 139, %dx\.types\.Handle %[\w.]+, i32 ' + re.escape(shifted[1]) + ',',
                         text), text
        # Two guarded reads share one set of token views and words.
        second = [0xf4080b0f,0x48000000, 0xe0002000,0x800b0b01]  # s[44:47] at the same offset; v11 from it
        text = token_module('token-twice', selected+second+exported,
                            'requires_heap_tokens srv=1 kinds_srv=2 miss_uav=0 words=b1 reads=2')
        assert_token_guard(text, 2)
        # wave32: the same chain with 32-lane waves.
        layout.write_text(token_layout.replace(' 128 64\n', ' 128 32\n', 1))
        assert_token_guard(token_module('token-wave32', selected+exported,
                                        'requires_heap_tokens srv=1 kinds_srv=2 miss_uav=0 words=b1 reads=1'), 1)
        # Token-guarded buffer_load_format_x inside a lane skip preserves inactive lanes and keeps the guard.
        layout.write_text(token_layout)
        token_in_skip = (select_word + times_32 + heap_base + selected_fetch + exported[:7] +
                         [0x7e140287, 0x7da40081, 0xbf880002, 0xe0002000, 0x800a0a01, 0xbefe04c1] + exported[7:])
        text = token_module('token-in-skip', token_in_skip,
                            'requires_heap_tokens srv=1 kinds_srv=2 miss_uav=0 words=b1 reads=1')
        assert_token_guard(text, 1)
        assert re.search(r'select i1 %[\w.]+, i32 %[\w.]+, i32 7\b', text), text
        # The root-constant route is unchanged with heap_tokens on: no token views.
        layout.write_text(typed_layout + '\nheap_tokens')
        result, out = compile_mesh('token-root-route', typed+exported)
        assert result.returncode == 0 and 'requires_heap_tokens' not in result.stdout, result.stdout + result.stderr
        # Negative controls: another scale, no scale, a raw read and an overwritten descriptor word.
        layout.write_text(token_layout)
        unaligned = 'mesh heap token byte offset is not a proven multiple of 32'
        run('token-shift4',select_word+[0x8f248424]+heap_base+selected_fetch+formatted+exported,unaligned)
        run('token-unshifted',select_word+heap_base+selected_fetch+formatted+exported,unaligned)
        run('token-raw-read',select_word+times_32+heap_base+selected_fetch+[0x7e020280,0xe0302000,0x800a0a01]+
            exported,'indexed raw load needs a reflected table SRV')
        run('token-overwritten',select_word+times_32+heap_base+selected_fetch+[0xbea90380]+formatted+exported,
            'overwritten mesh heap descriptor')
        table_in_skip = (select_word[:3] + exported[:7] +
                         [0x7e140287, 0x7da40081, 0xbf880002, 0xe0002000, 0x80080a01, 0xbefe04c1] + exported[7:])
        # A V# read from a bound table is not a heap slot: with heap tokens on, it still takes the typed table
        # SRV route (see typed-table above) and needs no token view.
        result, out = compile_mesh('typed-table-in-skip', table_in_skip)
        assert result.returncode == 0 and 'requires_heap_tokens' not in result.stdout, result.stdout + result.stderr
        assert 'bufferLoad.i32' in subprocess.check_output([sdk/'dxc.exe','-dumpbin',out], text=True)
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 21 0 1')
        widen_only = [
            0xbe96047e,  # s_mov_b64 s[22:23], exec
            0x7da40085,  # v_cmpx_eq_u32_e32 5, v0
            0xbf880002,  # s_cbranch_execz +2 to the restore
            0x88fe167e,  # s_or_b64 exec, exec, s[22:23]
            0x7e020215,  # v_mov_b32_e32 v1, s21
            0xbefe04c1,  # s_mov_b64 exec, -1
        ]
        inside_mov = [
            0xbe96047e,  # s_mov_b64 s[22:23], exec
            0x7da40085,  # v_cmpx_eq_u32_e32 5, v0
            0xbf880004,  # s_cbranch_execz +4 to the restore
            0x7e0c0215,  # v_mov_b32_e32 v6, s21
            0x88fe167e,  # s_or_b64 exec, exec, s[22:23]
            0x7e240506,  # v_readfirstlane_b32 s18, v6
            0x7e020212,  # v_mov_b32_e32 v1, s18
            0xbefe04c1,  # s_mov_b64 exec, -1
        ]
        exec_write = 'mesh EXEC write inside a lane-skip block'
        run('widen-only', program[:7]+widen_only+program[7:], f'+0x28: {exec_write}')
        run('inside-mov', program[:7]+inside_mov+program[7:], f'+0x2c: {exec_write}')
        early_restore = widen_only.copy()
        early_restore[3] = 0xbefe0416  # s_mov_b64 exec, s[22:23] before the skip closes
        run('early-exec-restore', program[:7]+early_restore+program[7:], f'+0x28: {exec_write}')

        def lane_skip(name, body):
            wrapped = [0x7da40081,              # v_cmpx_eq_u32_e32 1, v0
                       0xbf880000 | len(body),  # s_cbranch_execz to the outer reset
                       *body,
                       0xbefe04c1]             # s_mov_b64 exec, -1
            return run(name, program[:7]+wrapped+program[7:])

        # Both arms fit the gather matcher. The nop keeps the diamond join
        # strictly inside the outer EXECZ skip so the join exemption is required.
        diamond_tail = [0xbf880002,  # s_cbranch_execz to the inverse
                        0x7e020282,  # v_mov_b32_e32 v1, 2
                        0xbf8c3f70,  # s_waitcnt
                        0x8afe7e16,  # s_andn2_b64 exec, s[22:23], exec
                        0xbf880002,  # s_cbranch_execz to the join restore
                        0x7e020283,  # v_mov_b32_e32 v1, 3
                        0xbf8c3f70,  # s_waitcnt
                        0xbefe0416,  # s_mov_b64 exec, s[22:23]
                        0xbf800000]  # s_nop 0
        gather = [0xbe96047e,  # s_mov_b64 s[22:23], exec
                  0x7d080015,  # v_cmp_gt_i32_e32 vcc, s21, v0
                  0x87987e6a,  # s_and_b64 s[24:25], vcc, exec
                  0x87fe7e18]  # s_and_b64 exec, s[24:25], exec
        assert 'phi i32' in lane_skip('gather-exec-restore', gather+diamond_tail)
        # CMPX supplies its own predicate. Its pure-lane arms use nops in
        # place of the gather waits and join at the same saved-parent move.
        cmpx_tail = diamond_tail.copy()
        cmpx_tail[2] = cmpx_tail[6] = 0xbf800000  # s_nop 0
        cmpx = [0xbe96047e,  # s_mov_b64 s[22:23], exec
                0x7d280015]  # v_cmpx_gt_i32_e32 s21, v0
        assert 'phi i32' in lane_skip('signed-cmpx-exec-restore', cmpx+cmpx_tail)

        # A compiler may place EXEC-independent scalar work between the join
        # and the restore: a table load, its wait and SALU run once per wave
        # whatever EXEC holds, so the restore still closes the diamond.
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 21 0 1\ntable 16 1')
        scalar_gap = [0xbe910380,              # s_mov_b32 s17, 0
                      0xf4080608, 0xfa000000,  # s_load_dwordx4 s[24:27], s[16:17], 0
                      0xbf8c3f70,              # s_waitcnt
                      0xf420078c, 0xfa000000,  # s_buffer_load_dword s30, s[24:27], 0
                      0xbf8c3f70,              # s_waitcnt
                      0x800c8415]              # s_add_u32 s12, s21, 4
        def gap_diamond(gap):
            # The else arm's EXECZ target, index 7 of the tail, is the join.
            return cmpx+cmpx_tail[:7]+gap+cmpx_tail[7:]
        assert 'phi i32' in lane_skip('signed-cmpx-scalar-gap', gap_diamond(scalar_gap))
        # The join is body word 9 after the outer CMPX and EXECZ at +0x1c.
        def gap_refused(name, gap):
            body = gap_diamond(gap)
            wrapped = [0x7da40081, 0xbf880000 | len(body), *body, 0xbefe04c1]
            restore = 0x24 + 4 * (9 + len(gap))
            run(name, program[:7]+wrapped+program[7:], f'+0x{restore:x}: {exec_write}')
        # Writes to VCC, a branch, an overwritten saved mask or a read of
        # EXEC in the gap keep the restore refused.
        gap_refused('gap-vcc-write', scalar_gap + [0xbeea04c1])        # s_mov_b64 vcc, -1
        gap_refused('gap-branch', scalar_gap + [0xbf820000])           # s_branch to the next word
        gap_refused('gap-saved-mask', scalar_gap + [0xbe960380])       # s_mov_b32 s22, 0
        gap_refused('gap-exec-read', scalar_gap + [0xbe9c047e])        # s_mov_b64 s[28:29], exec
        gap_refused('gap-salu-b64', scalar_gap + [0xbe9e0480])        # s_mov_b64 s[30:31], 0: not on the SALU allowlist
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 21 0 1')
        # Inside a lane skip, SAVEEXEC opens an if/else on s[24:25]. Body words start at +0x24
        # (after the outer CMPX and EXECZ); the SAVEEXEC is at +0x2c.
        def saveexec_skip(name, body, expected=None, end=0xbefe04c1, guard=0x7da40081):
            wrapped = [guard, 0xbf880000 | len(body), *body, end]
            return run(name, program[:7]+wrapped+program[7:], expected)
        saveexec_head = [0x7d080015,  # v_cmp_gt_i32_e32 vcc, s21, v0
                         0x87987e6a,  # s_and_b64 s[24:25], vcc, exec
                         0xbe962418]  # s_and_saveexec_b64 s[22:23], s[24:25]
        def saveexec_open(then, other):
            # The else arm writes only VGPRs and joins at the skip's full EXEC restore.
            return saveexec_head + [0xbf880000 | len(then), *then,
                                    0x8afe7e16,  # s_andn2_b64 exec, s[22:23], exec
                                    *other]
        then_v1, else_v1 = [0x7e020282], [0x7e020283]  # v_mov_b32_e32 v1, 2 / 3
        saveexec_skip('saveexec-readfirstlane', saveexec_open([0x7e240500], else_v1), readfirstlane_error)
        text = saveexec_skip('saveexec-skip-end', saveexec_open(then_v1, else_v1))
        arms = r'= phi i32 \[ 2, %mesh_then_end\d+ \], \[ 3, %mesh_else_end\d+ \]'
        # The s[24:25] lanes branch to the then arm (2); the others to the else arm (3).
        take = r'br i1 %\w+, label %mesh_then(\d+), label %mesh_else\1\n'
        assert re.search(arms, text) and re.search(take, text), text
        # The paired-EXECZ form restores the saved mask before the skip ends.
        paired = saveexec_head + [0xbf880001, *then_v1, 0x8afe7e16,
                                  0xbf880001, *else_v1,
                                  0xbefe0416,  # s_mov_b64 exec, s[22:23]
                                  0xbf800000]  # s_nop 0 keeps the join inside the skip
        text = saveexec_skip('saveexec-paired', paired)
        assert re.search(arms, text) and re.search(take, text), text
        # A scalar written in the then arm only stays out of the else arm.
        then_scalar = [0xbe9e0387, 0x7e02021e]  # s_mov_b32 s30, 7; v_mov_b32_e32 v1, s30
        assert 'phi i32' in saveexec_skip('saveexec-then-scalar', saveexec_open(then_scalar, else_v1))
        # A then-arm VCC write leaves VCC clobbered at the join; the arm itself may still use it.
        for name, vcc_write in (('saveexec-then-vopc', [0x7d080015]),  # v_cmp_gt_i32_e32 vcc, s21, v0
                                ('saveexec-then-vop3-vcc', [0xd484006a, 0x00020015]),  # v_cmp_gt_i32_e64 vcc, s21, v0
                                ('saveexec-then-carry', [0x50020281])):  # v_add_co_ci_u32_e32 v1, vcc, 1, v1, vcc
            text = saveexec_skip(name, saveexec_open(vcc_write + then_v1, else_v1))
            assert re.search(arms, text) and re.search(take, text), text
        vcc_after = saveexec_head + [0xbf880002, 0x7d080015, *then_v1, 0x8afe7e16,
                                     0xbf880001, *else_v1,
                                     0xbefe0416,  # s_mov_b64 exec, s[22:23]
                                     0x02020285]  # v_cndmask_b32 v1, 5, v1, vcc: reads the clobbered VCC
        saveexec_skip('saveexec-then-vcc-read-after', vcc_after, '+0x4c: graphics register undefined on an incoming path: 106')
        for name, then, other, at, reason in (
            ('saveexec-then-exec-read', [0xbe9c047e] + then_v1, else_v1, 0x34,  # s_mov_b64 s[28:29], exec
             'mesh SAVEEXEC then arm depends on EXEC'),
            ('saveexec-then-cmpx', [0x7da40081] + then_v1, else_v1, 0x34, 'mesh SAVEEXEC then arm depends on EXEC'),
            ('saveexec-then-lds', [0xd8340008, 0x500] + then_v1, else_v1, 0x34,  # ds_write
             'mesh SAVEEXEC then arm has a wave or memory side effect'),
            ('saveexec-then-readlane', [0xd760001e, 0x00010101] + then_v1, else_v1, 0x34,  # v_readlane_b32 s30, v1, 0
             'mesh SAVEEXEC then arm reads another lane'),
            ('saveexec-then-saved-mask', [0xbe960380] + then_v1, else_v1, 0x2c,  # s_mov_b32 s22, 0
             'mesh SAVEEXEC then arm overwrites the saved EXEC'),
            ('saveexec-else-reads-then', then_scalar, [0x7e02021e], 0x40,  # v_mov_b32_e32 v1, s30
             'mesh SAVEEXEC else arm reads a scalar the then arm writes'),
            ('saveexec-else-scalar', then_v1, [0xbe9e0381], 0x3c,  # s_mov_b32 s30, 1
             'mesh SAVEEXEC else arm is not vector-only'),
            ('saveexec-else-cndmask', then_v1, [0x02020285], 0x3c,  # v_cndmask_b32 v1, 5, v1, vcc
             'mesh SAVEEXEC else arm is not vector-only'),
        ):
            saveexec_skip(name, saveexec_open(then, other), f'+0x{at:x}: {reason}')
        # A 32-bit scalar write in the then arm writes one SGPR: the else arm may read its neighbour.
        text = saveexec_skip('saveexec-then-b32-neighbour',
                             [0xbe9e0383] +  # s_mov_b32 s30, 3
                             saveexec_open([0xbe9d0387, 0x7e02021d],  # s_mov_b32 s29, 7; v_mov_b32_e32 v1, s29
                                           [0x7e02021e]))             # v_mov_b32_e32 v1, s30
        assert re.search(r'= phi i32 \[ 7, %mesh_then_end\d+ \], \[ 3, %mesh_else_end\d+ \]', text), text
        # A 64-bit one still writes both.
        saveexec_skip('saveexec-then-b64-pair',
                      [0xbe9e0383] + saveexec_open([0xbe9e0480],    # s_mov_b64 s[30:31], 0
                                                   [0x7e02021f]),   # v_mov_b32_e32 v1, s31
                      '+0x40: mesh SAVEEXEC else arm reads a scalar the then arm writes')
        no_inverse = saveexec_open(then_v1, else_v1)
        no_inverse[5] = 0xbf800000  # s_nop 0 in place of the inverse
        saveexec_skip('saveexec-no-inverse', no_inverse, '+0x2c: mesh SAVEEXEC else arm lacks the saved-mask inverse')
        saveexec_skip('saveexec-skip-end-restores-saved', saveexec_open(then_v1, else_v1),
                      '+0x2c: mesh SAVEEXEC else arm does not end at a full EXEC restore', end=0xbefe0416)
        wrong_restore = paired.copy()
        wrong_restore[8] = 0xbefe0418  # s_mov_b64 exec, s[24:25]: not the saved mask
        saveexec_skip('saveexec-paired-wrong-restore', wrong_restore,
                      '+0x2c: mesh SAVEEXEC else arm does not restore the saved EXEC')
        # Inside the then arm, an EXEC copy, a CMPX, EXECZ and the copy's restore are an if-only region on
        # the compare: lanes where 3 > v0 take 5, the other then lanes keep 2, the else lanes take 3.
        def cmpx_region(prefix=(), cmpx=0x7da80083, skip=None, restore=0xbefe041c, region=(0x7e020285,)):
            return ([0x7e020282,      # v_mov_b32_e32 v1, 2
                     0xbe9c047e,      # s_mov_b64 s[28:29], exec (+0x38)
                     *prefix, cmpx,   # v_cmpx_gt_u32_e32 3, v0
                     0xbf880000 | len(region) if skip is None else skip, *region,  # s_cbranch_execz to the restore
                     restore])        # s_mov_b64 exec, s[28:29]
        # The DXIL branch takes the compare; the region's write selects on the then arm's lanes and the compare,
        # and the region's join merges it with the value from before the CMPX, which then leaves the then arm.
        region = (r'(?P<old>%\w+) = select i1 (?P<arm>%\w+), i32 {}, i32 %\w+\n.*?'
                  r'(?P<take>%\w+) = icmp ugt i32 3, %\w+\n\s*(?P<lane>%\w+) = and i1 (?P=arm), (?P=take)\n'
                  r'\s*br i1 (?P=take), label %mesh_then56, label %mesh_else56\n.*?'
                  r'(?P<new>%\w+) = select i1 (?P=lane), i32 5, i32 (?P=old)\n.*?'
                  r'(?P<join>%\w+) = phi i32 \[ (?P=new), %mesh_then_end56 \], \[ (?P=old), %mesh_else_end56 \]\n.*?'
                  r'= phi i32 \[ (?P=join), %mesh_then_end44 \], \[ %\w+, %mesh_else_end44 \]')
        # The prefix runs before the CMPX, so its value reaches the lanes that skip the region.
        for name, then, before in (('saveexec-cmpx-region', cmpx_region(), 2),
                                   ('saveexec-cmpx-region-prefix', cmpx_region(prefix=(0x7e020284,)), 4)):  # v_mov v1, 4
            text = saveexec_skip(name, saveexec_open(then, else_v1))
            assert re.search(region.format(before), text, re.S), text
        # The region needs its own restore inside the arm, of the copied register, with nothing in between
        # touching EXEC, the copy or control flow; otherwise the copy stays an EXEC read.
        for name, then in (
            ('saveexec-cmpx-region-other-restore', cmpx_region(restore=0xbefe041e)),  # s_mov_b64 exec, s[30:31]
            ('saveexec-cmpx-region-no-skip', cmpx_region(skip=0xbf800000)),  # s_nop 0 in place of EXECZ
            ('saveexec-cmpx-region-prefix-copy', cmpx_region(prefix=(0xbe9c0380,))),  # s_mov_b32 s28, 0
            ('saveexec-cmpx-region-prefix-branch', cmpx_region(prefix=(0xbf820000,))),  # s_branch to the next word
            ('saveexec-cmpx-region-no-cmpx', cmpx_region(cmpx=0x7d880083)),  # v_cmp_gt_u32 vcc: no EXEC write
        ):
            saveexec_skip(name, saveexec_open(then, else_v1), '+0x38: mesh SAVEEXEC then arm depends on EXEC')
        # An EXECZ past the restore leaves the region; the restore is then an arm EXEC write.
        saveexec_skip('saveexec-cmpx-region-skip-past', saveexec_open(cmpx_region(skip=0xbf880002) + [0x7e020286],
                                                                      else_v1),
                      '+0x38: mesh SAVEEXEC then arm depends on EXEC')
        # The region's own arm follows the then-arm rules.
        saveexec_skip('saveexec-cmpx-region-exec-read',
                      saveexec_open(cmpx_region(region=(0xbe9e047e,)), else_v1),  # s_mov_b64 s[30:31], exec
                      '+0x44: mesh SAVEEXEC then arm depends on EXEC')
        saveexec_skip('saveexec-cmpx-region-lds',
                      saveexec_open(cmpx_region(region=(0xd8340008, 0x500)), else_v1),  # ds_write
                      '+0x44: mesh SAVEEXEC then arm has a wave or memory side effect')
        # Only a 32-bit VOPC compare opens the region.
        saveexec_skip('saveexec-cmpx-region-u16', saveexec_open(cmpx_region(cmpx=0x7d780083), else_v1),
                      '+0x3c: unsupported mesh CMPX in a SAVEEXEC then arm')
        # In an if-only arm the EXECZ may skip to the arm's end and leave the copy unrestored: the rest of the
        # arm is the region, and the SAVEEXEC restore ends both. Regions chain the same way.
        def if_only(then):
            return saveexec_head + [0xbf880000 | len(then), *then,
                                    0xbefe0416,  # s_mov_b64 exec, s[22:23]
                                    0xbf800000]  # s_nop 0 keeps the join inside the skip
        def chain(rest):
            return [0x7e020282, 0xbe9c047e, 0x7da80083,  # v1 = 2; copy EXEC; v_cmpx_gt_u32 3, v0
                    0xbf880000 | len(rest), *rest]       # s_cbranch_execz to the arm's end
        chain_join = (r'(?P<take>%\w+) = icmp ugt i32 3, %\w+\n\s*(?P<lane>%\w+) = and i1 %\w+, (?P=take)\n'
                      r'\s*br i1 (?P=take), label %mesh_then56, label %mesh_else56\n.*?'
                      r'(?P<new>%\w+) = select i1 (?P=lane), i32 {}, i32 (?P<old>%\w+)\n.*?'
                      r'(?P<join>%\w+) = phi i32 \[ (?P=new), %mesh_then_end56 \], \[ (?P=old), %mesh_else_end56 \]\n'
                      r'\s*br label %mesh_then_end44\n.*?'
                      r'= phi i32 \[ (?P=join), %mesh_then_end44 \], \[ %\w+, %mesh_else_end44 \]')
        text = saveexec_skip('saveexec-cmpx-chain', if_only(chain([0x7e020285])))  # v_mov_b32 v1, 5
        assert re.search(chain_join.format(5), text, re.S), text
        # A second copy and CMPX in the region narrow it again; both join at the arm's end.
        text = saveexec_skip('saveexec-cmpx-chain-twice',
                             if_only(chain([0xbe9e047e, 0x7daa0080, 0xbf880001,  # copy; v_cmpx_ne_u32 0, v0; EXECZ
                                            0x7e020286])))                       # v_mov_b32 v1, 6
        inner = (r'(?P<take>%\w+) = icmp ne i32 0, %\w+\n\s*(?P<lane>%\w+) = and i1 %\w+, (?P=take)\n'
                 r'\s*br i1 (?P=take), label %mesh_then68, label %mesh_else68\n.*?'
                 r'(?P<new>%\w+) = select i1 (?P=lane), i32 6, i32 %\w+\n.*?'
                 r'(?P<join>%\w+) = phi i32 \[ (?P=new), %mesh_then_end68 \], \[ %\w+, %mesh_else_end68 \]\n'
                 r'\s*br label %mesh_then_end56\n.*?'
                 r'= phi i32 \[ (?P=join), %mesh_then_end56 \], \[ %\w+, %mesh_else_end56 \]\n'
                 r'\s*br label %mesh_then_end44\n')
        assert re.search(inner, text, re.S), text
        # With an else arm the inverse would read the narrowed EXEC, so the copy stays an EXEC read.
        saveexec_skip('saveexec-cmpx-chain-else', saveexec_open(chain([0x7e020285]), else_v1),
                      '+0x38: mesh SAVEEXEC then arm depends on EXEC')
        # The compiler also saves EXEC against VCC directly, without the s_and_b64 copy.
        vcc_open = [0x7d080015, 0xbe96246a] + saveexec_open(then_v1, else_v1)[3:]  # s_and_saveexec_b64 s[22:23], vcc
        text = saveexec_skip('saveexec-vcc', vcc_open)
        assert re.search(arms, text) and re.search(take, text), text
        vcc_hi = vcc_open.copy()
        vcc_hi[1] = 0xbe96246b  # s_and_saveexec_b64 s[22:23], vcc_hi: not a mask pair
        saveexec_skip('saveexec-vcc-hi', vcc_hi, '+0x28: unsupported mesh SAVEEXEC operands')
        # "If not VCC": the compiler inverts the compare into a pair, then saves EXEC against it.
        # Lanes with s21 > v0 now take the else arm (3), the others the then arm (2).
        not_vcc = saveexec_open(then_v1, else_v1)
        not_vcc[1] = 0x8998c16a  # s_xor_b64 s[24:25], vcc, -1
        text = saveexec_skip('saveexec-not-vcc', not_vcc)
        assert re.search(arms, text), text
        # The VCC bit is the compare under the skip guard; the branch takes its complement.
        inverted = re.search(r'(?P<cmp>%[\w.]+) = icmp sgt i32 %[\w.]+, %[\w.]+\n'
                             r'\s*(?P<lane>%[\w.]+) = and i1 (?P=cmp), %[\w.]+\n'
                             r'\s*(?P<bit>%[\w.]+) = zext i1 (?P=lane) to i32\n.*?'
                             r'(?P<not>%[\w.]+) = xor i32 (?P=bit), 1\n.*?'
                             r'(?P<take>%[\w.]+) = icmp ne i32 (?P=not), 0\n'
                             r'(?:\s*%[\w.]+ = [^\n]*\n)*\s*br i1 (?P=take), label %mesh_then\d+', text, re.S)
        assert inverted, text
        # The paired form opens the same way (the if-only form is checked below).
        not_vcc_paired = paired.copy()
        not_vcc_paired[1] = 0x8998c16a
        assert re.search(arms, saveexec_skip('saveexec-paired-not-vcc', not_vcc_paired))
        # The complement's SCC comes from VCC's wave words, not from the lane bit. A wave-uniform compare
        # (s20 > 0) records those words; read SCC with s_cselect_b32 s21, 1, 0 right after the xor.
        not_vcc_scc = [0xb014fffe,              # s_movk_i32 s20, 0xfffe
                       0xd4c4006a, 0x00010014,  # v_cmp_gt_u32_e64 vcc, s20, 0
                       0x8998c16a,              # s_xor_b64 s[24:25], vcc, -1
                       0x85158081,              # s_cselect_b32 s21, 1, 0
                       0x36020015]              # v_and_b32 v1, s21, v0
        text = run('not-vcc-scc', program[:5] + not_vcc_scc + program[6:])
        scc_words = re.search(r'(?P<lo>%[\w.]+) = xor i32 %[\w.]+, -1\n\s*'
                          r'(?P<hi>%[\w.]+) = xor i32 %[\w.]+, -1\n.*?'
                          r'(?P<any>%[\w.]+) = or i32 (?P=lo), (?P=hi)\n.*?'
                          r'(?P<scc>%[\w.]+) = icmp ne i32 (?P=any), 0\n', text, re.S)
        assert scc_words, text
        assert_position_x(text, r'and i32 %[\w.]+,')
        # A per-lane compare (0 > v0) has no known wave words, so SCC after the xor stays unknown.
        per_lane_scc = not_vcc_scc[:1] + [0x7d880080] + not_vcc_scc[3:]  # v_cmp_gt_u32 vcc, 0, v0
        run('not-vcc-scc-per-lane', program[:5] + per_lane_scc + program[6:],
            '+0x20: graphics register undefined on an incoming path: 128')
        # Only the full complement of the VCC pair is a lane mask.
        for name, word, reason in (
            ('saveexec-not-vcc-hi', 0x8998c16b, 'unsupported mesh instruction or EXEC state: s_xor_b64'),  # vcc_hi
            ('saveexec-xor-vcc-one', 0x8998816a, 'unsupported mesh instruction or EXEC state: s_xor_b64'),  # vcc ^ 1
        ):
            body = saveexec_open(then_v1, else_v1)
            body[1] = word
            saveexec_skip(name, body, f'+0x28: {reason}')
        # An if without an else: EXECZ skips the then arm straight to the saved-mask restore,
        # with or without scalar waits between them. Untaken lanes keep their old v1.
        def saveexec_if(gap, restore=0xbefe0416):  # s_mov_b64 exec, s[22:23]
            return saveexec_head + [0xbf880000 | len(then_v1), *then_v1, *gap, restore]
        kept = (r'(?P<then>%[\w.]+) = select i1 %[\w.]+, i32 2, i32 (?P<old>%[\w.]+)\n.*?'
                r'= phi i32 \[ (?P=then), %mesh_then_end\d+ \], \[ (?P=old), %mesh_else_end\d+ \]')
        for inside_skip in (False, True):
            suffix = '-in-skip' if inside_skip else '-standalone'

            def straight(name, arm, expected=None):
                body = saveexec_head + arm
                if inside_skip:
                    return saveexec_skip(name + suffix, body, expected)
                return run(name + suffix, program[:7] + body + program[7:], expected)

            for name, restore in (('mov', 0xbefe0416), ('or', 0x88fe167e)):  # s_or_b64 exec, exec, s[22:23]
                text = straight('saveexec-straight-if-' + name, then_v1 + [restore])
                assert re.search(kept, text, re.S) and re.search(take, text), text
            for name, inverse, skip in (('andn2', 0x8afe7e16, []), ('xor', 0x89fe167e, [0xbf880001])):
                text = straight('saveexec-straight-pair-' + name, then_v1 + [inverse] + skip + else_v1 + [0xbefe0416])
                tag = re.search(take, text)
                assert tag, text
                then_end, else_end = f'%mesh_then_end{tag[1]}', f'%mesh_else_end{tag[1]}'
                pair = rf'phi i32 \[ (?P<left>2|%[\w.]+), {then_end} \], \[ (?P<right>3|%[\w.]+), {else_end} \]'
                joined = re.search(pair, text)
                assert joined, text
                for arm_value, constant in ((joined['left'], '2'), (joined['right'], '3')):
                    assert arm_value == constant or re.search(rf'{re.escape(arm_value)} = select i1 [^\n]+, i32 {constant},', text), text
                assert_position_x(text, re.escape(joined[0]) if not inside_skip else r'phi i32')
            for name, arm, reason in (
                    ('missing-restore', then_v1, 'then arm lacks a saved-mask restore or inverse'),
                    ('clobber', [0xbe960380, *then_v1, 0xbefe0416], 'then arm overwrites the saved EXEC'),
                    ('export', [0xf80008cf, program[12], 0xbefe0416], 'then arm has a wave or memory side effect'),
                    ('barrier', [0xbf8a0000, *then_v1, 0xbefe0416], 'then arm has a wave or memory side effect'),
                    ('exec-write', [0xbefe04c1, *then_v1, 0xbefe0416], 'then arm depends on EXEC'),
                    ('branch', [0xbf820002, *then_v1, 0xbefe0416], 'then arm is not straight-line'),
                    ('else-scalar', [*then_v1, 0x8afe7e16, 0xbe9e0381, 0xbefe0416], 'else arm is not vector-only')):
                straight('saveexec-straight-' + name, arm, reason)
        text = saveexec_skip('saveexec-straight-skip-end', saveexec_head + then_v1 + [0x8afe7e16] + else_v1)
        assert re.search(take, text) and re.search(arms, text), text
        run('saveexec-straight-pair-missing-restore', program[:7] + saveexec_head + then_v1 +
            [0x8afe7e16] + else_v1 + program[7:], 'else arm does not end at a full EXEC restore')
        # A scheduled wait before a standalone EXECZ uses the existing skip path.
        run('saveexec-before-execz-wait', program[:7] + saveexec_head +
            [0xbf8c3f70, 0xbf880001, *then_v1, 0xbefe0416] + program[7:])
        for name, gap in (('saveexec-if', []), ('saveexec-if-gap', [0xbf8c3f70, 0xbf800000])):  # s_waitcnt; s_nop
            text = saveexec_skip(name, saveexec_if(gap))
            assert re.search(kept, text, re.S) and re.search(take, text), text
        saveexec_skip('saveexec-if-exec-gap', saveexec_if([0xbe9e047e]),  # s_mov_b64 s[30:31], exec
                      '+0x2c: mesh SAVEEXEC else arm lacks the saved-mask inverse')
        saveexec_skip('saveexec-if-wrong-restore', saveexec_if([], 0xbefe0418),  # s_mov_b64 exec, s[24:25]
                      '+0x2c: mesh SAVEEXEC else arm lacks the saved-mask inverse')
        # Without an else arm only the clobber keeps a then-arm VCC write from reaching a later read.
        vcc_if = saveexec_head + [0xbf880002, 0x7d080015, *then_v1,  # v_cmp_gt_i32_e32 vcc, s21, v0
                                  0xbefe0416]  # s_mov_b64 exec, s[22:23]
        assert re.search(take, saveexec_skip('saveexec-if-then-vcc', vcc_if))
        saveexec_skip('saveexec-if-vcc-read-after', vcc_if + [0x02020285],  # v_cndmask_b32 v1, 5, v1, vcc
                      '+0x40: graphics register undefined on an incoming path: 106')
        # "If not VCC" without an else arm: lanes with s21 <= v0 take 2, the others keep v1.
        not_vcc_if = saveexec_if([])
        not_vcc_if[1] = 0x8998c16a  # s_xor_b64 s[24:25], vcc, -1
        text = saveexec_skip('saveexec-if-not-vcc', not_vcc_if)
        assert re.search(kept, text, re.S) and re.search(take, text), text
        assert re.search(r'(?P<not>%[\w.]+) = xor i32 %[\w.]+, 1\n\s*%[\w.]+ = icmp ne i32 (?P=not), 0\n', text), text

        # Both active lanes under v2 == 1 can reach these arms. Independent root
        # constants in s20 and s21 select the inner and outer masks.
        rs.write_text('#define RS "RootConstants(num32BitConstants=2,b0),DescriptorTable(SRV(t0))"')
        subprocess.run([sdk/'dxc.exe', '-T', 'rootsig_1_1', '-E', 'RS', '-Fo', root_signature, rs], check=True)
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 20 0 2')
        def outer_if(then):
            return saveexec_head + [0xbf880000 | len(then), *then, 0xbefe0416]

        uniform_mask = [0xbf088014,  # s_cmp_gt_u32 s20, 0
                        0x859c80c1]  # s_cselect_b64 s[28:29], -1, 0
        and_vcc = 0x87ea1c7e  # s_and_b64 vcc, exec, s[28:29]
        and_vcc_reverse = 0x87ea7e1c  # s_and_b64 vcc, s[28:29], exec
        vccnz, vccz = 0xbf870000, 0xbf860000
        scalar_skip = [0xbe9e0383, and_vcc, vccnz | 1, 0xbe9e0387, 0x7e02021e]

        def checked_vcc_skip(name, mask, and_mask, jump, predicate):
            body = scalar_skip.copy()  # s30 starts at 3, becomes 7 on fallthrough; v1 reads the phi.
            body[1:3] = [and_mask, jump | 1]
            text = saveexec_skip(name, outer_if(mask + body))
            dispatch = re.search(rf'(?P<take>{value}) = icmp {predicate} i32 {value}, 0\n'
                                 r'\s*br i1 (?P=take), label %(mesh_edge\d+), label %mesh_fall\d+', text)
            assert dispatch, text
            joined = re.search(rf'({value}) = phi i32 \[ 3, %{dispatch[2]} \], \[ 7, %mesh_edge\d+ \]', text)
            assert joined, text
            assert re.search(rf'select i1 {value}, i32 {joined[1]}, i32 {value}', text), text

        checked_vcc_skip('saveexec-vccnz-uniform-skip', uniform_mask, and_vcc, vccnz, 'ne')
        checked_vcc_skip('saveexec-vccz-uniform-skip', uniform_mask, and_vcc_reverse, vccz, 'eq')
        scalar_compare_mask = [0xd4c4001c, 0x00010014]  # v_cmp_gt_u32_e64 s[28:29], s20, 0
        checked_vcc_skip('saveexec-vccnz-uniform-compare', scalar_compare_mask, and_vcc_reverse, vccnz, 'ne')
        layout.write_text('mesh1 128 3 1 2 128 32\nconstants 20 0 2')
        checked_vcc_skip('saveexec-vccz-wave32', uniform_mask, 0x876a1c7e, vccz, 'eq')  # s_and_b32 vcc_lo, exec_lo, s28
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 20 0 2')

        choose_scalar = uniform_mask + [and_vcc, vccnz | 2,
                                        0xbe9e0387, 0xbf820001,  # s30 = 7; s_branch to the join
                                        0xbe9e0384, 0x7e02021e]  # s30 = 4; join: v1 = s30
        text = saveexec_skip('saveexec-vccnz-local-diamond', outer_if(choose_scalar))
        joined = re.search(rf'({value}) = phi i32 \[ 7, %mesh_edge\d+ \], \[ 4, %mesh_edge\d+ \]', text)
        assert joined and re.search(rf'select i1 {value}, i32 {joined[1]}, i32 {value}', text), text

        exit_test = uniform_mask + else_v1 + [and_vcc, vccnz | 1] + then_v1
        text = saveexec_skip('saveexec-vccnz-then-exit', saveexec_open(exit_test, [0x7e020284]))  # else v1 = 4
        taken = re.search(rf'(?P<skip>{value}) = select i1 (?P<guard>{value}), i32 3, i32 (?P<old>{value})\n.*?'
                          rf'br i1 {value}, label %(?P<edge>mesh_edge\d+), label %mesh_fall\d+\n.*?'
                          rf'(?P<fall>{value}) = select i1 (?P=guard), i32 2, i32 (?P=skip)\n.*?'
                          rf'(?P<join>{value}) = phi i32 \[ (?P=skip), %(?P=edge) \], \[ (?P=fall), %mesh_edge\d+ \]\n.*?'
                          rf'(?P<other>{value}) = select i1 (?P=guard), i32 4, i32 (?P=old)\n.*?'
                          rf'(?P<outer>{value}) = phi i32 \[ (?P=join), %mesh_then_end\d+ \], '
                          r'\[ (?P=other), %mesh_else_end\d+ \]', text, re.S)
        assert taken, text
        assert_position_x(text, rf'phi i32 \[ {taken["old"]}, %mesh_empty\d+ \], \[ {taken["outer"]}, %mesh_done\d+ \]')

        # Also pin a paired-EXECZ else arm (branch->lane_else != 0, after GS_ALLOC_REQ) and a pre-allocation arm.
        paired_vcc_then = uniform_mask + scalar_skip
        paired_vcc = saveexec_head + [0xbf880000 | len(paired_vcc_then), *paired_vcc_then,
                                      0x8afe7e16, 0xbf880001, *else_v1, 0xbefe0416, 0xbf800000]
        text = saveexec_skip('saveexec-vccnz-paired-else', paired_vcc)
        joined = re.search(rf'({value}) = phi i32 \[ 3, %mesh_edge\d+ \], \[ 7, %mesh_edge\d+ \]', text)
        assert joined, text
        assert re.search(rf'(?P<then>{value}) = select i1 {value}, i32 {re.escape(joined[1])}, i32 {value}\n.*?'
                         rf'(?P<other>{value}) = select i1 {value}, i32 3, i32 {value}\n.*?'
                         r'= phi i32 \[ (?P=then), %mesh_then_end\d+ \], \[ (?P=other), %mesh_else_end\d+ \]',
                         text, re.S), text
        pre_alloc_body = outer_if(uniform_mask + scalar_skip)
        pre_alloc_skip = [0x7da40081, 0xbf880000 | len(pre_alloc_body), *pre_alloc_body, 0xbefe04c1]
        text = run('saveexec-vccnz-pre-alloc', program[3:7] + pre_alloc_skip + program[:3] + program[7:])
        joined = re.search(rf'({value}) = phi i32 \[ 3, %mesh_edge\d+ \], \[ 7, %mesh_edge\d+ \]', text)
        assert joined and re.search(rf'select i1 {value}, i32 {joined[1]}, i32 {value}', text), text

        lane_compare_mask = [0xd484001c, 0x00020014]  # v_cmp_gt_i32_e64 s[28:29], s20, v0
        saveexec_skip('saveexec-vccnz-lane-mask', outer_if(lane_compare_mask + scalar_skip),
                      'mesh SAVEEXEC VCC branch requires a wave-uniform mask')
        for name, then, reason in (
            ('vcc-backward', uniform_mask + [and_vcc, vccnz | 0xfffe],
             'mesh SAVEEXEC VCC branch must jump forward within the then arm'),
            ('scc-backward', uniform_mask + [0xbf84fffe], 'mesh SAVEEXEC then arm branches out of the arm'),
            ('vcc-escape', uniform_mask + [and_vcc, vccnz | 2] + then_v1,
             'mesh SAVEEXEC VCC branch must jump forward within the then arm'),
            ('vcc-split', uniform_mask + [and_vcc, vccnz | 1] + lane_compare_mask,
             'mesh branch target splits instruction'),
            ('vcc-no-branch', uniform_mask + [and_vcc, 0xbf800000] + then_v1,
             'mesh SAVEEXEC VCC test requires a VCC or SCC branch with an independent schedule'),
            ('vcc-enter-test', uniform_mask + [0xbf820001, and_vcc, vccnz | 1] + then_v1,
             'mesh scalar branch enters a SAVEEXEC VCC test'),
            ('vcc-enter-test-with-fallthrough', uniform_mask + [and_vcc, vccnz | 1, and_vcc, vccnz | 1] + then_v1,
             'mesh scalar branch enters a SAVEEXEC VCC test'),
            ('vcc-use-after-test', uniform_mask + [and_vcc, vccnz | 1, 0x02020285] + then_v1,
             'graphics register undefined on an incoming path: 106'),
        ):
            saveexec_skip(f'saveexec-{name}', outer_if(then), reason)
        saveexec_skip('saveexec-vcc-use-after-join', outer_if(exit_test) + [0x02020285],
                      'graphics register undefined on an incoming path: 106')
        stale_vcc_body = outer_if(exit_test) + [vccnz | 1, 0xbf800000]
        stale_vcc_skip = [0xbeea04c1, 0x7da40081, 0xbf880000 | len(stale_vcc_body), *stale_vcc_body, 0xbefe04c1]
        run('saveexec-vcc-stale-branch-after-join',
            program[3:7] + stale_vcc_skip + program[:3] + program[7:],
            vcc_refusal)

        inner_compare = 0x7d080014  # v_cmp_gt_i32 vcc, s20, v0
        inner_head = [inner_compare, 0xbe9a246a]  # s_and_saveexec_b64 s[26:27], vcc
        inner_reset = 0xbefe041a  # s_mov_b64 exec, s[26:27]
        inner_xor = 0x89fe7e1a  # s_xor_b64 exec, s[26:27], exec
        inner_or = 0x88fe1a7e  # s_or_b64 exec, exec, s[26:27]
        def nested_if(then, reset=inner_reset):
            return inner_head + [0xbf880000 | len(then), *then, reset]

        def nested_pair(then, other):
            return inner_head + [0xbf880000 | len(then), *then, inner_xor,
                                 0xbf880000 | len(other), *other, inner_or]

        def checked_nested(name, body, paired_inner=False, outer_else=True, shared_exit=False):
            # This THEN instruction must read the inner join's v1, and write
            # under the restored outer THEN mask. A shared exit joins directly.
            then = body if shared_exit else body + [0x36020287]  # v_and_b32 v1, 7, v1
            outer = saveexec_open(then, [0x36020283]) if outer_else else outer_if(then)
            text = saveexec_skip(name, outer, guard=0x7da40481)  # v_cmpx_eq_u32 1, v2
            ssa = r'%[\w.]+'
            def match(pattern):
                found = re.search(pattern, text)
                assert found, (name, pattern, text)
                return found

            (outer_take, outer_tag), (inner_take, inner_tag) = re.findall(
                rf'br i1 ({ssa}), label %mesh_then(\d+), label %mesh_else\2\b', text)
            old = match(rf'({ssa}) = and i32 1, {ssa}\n')[1]
            outer_mask = match(rf'({ssa}) = and i1 {ssa}, {outer_take}\n')[1]
            inner_mask = match(rf'({ssa}) = and i1 {outer_mask}, {inner_take}\n')[1]
            inner_then = match(rf'({ssa}) = select i1 {inner_mask}, i32 2, i32 {old}\n')[1]
            inner_other = old
            if paired_inner:
                inv = match(rf'({ssa}) = xor i1 {inner_take}, true\n')[1]
                mask = match(rf'({ssa}) = and i1 {outer_mask}, {inv}\n')[1]
                inner_other = match(rf'({ssa}) = select i1 {mask}, i32 3, i32 {old}\n')[1]
            joined = match(rf'({ssa}) = phi i32 \[ {inner_then}, %mesh_then_end{inner_tag} \], '
                           rf'\[ {inner_other}, %mesh_else_end{inner_tag} \]')[1]
            outer_then = joined
            if not shared_exit:
                after = match(rf'({ssa}) = and i32 7, {joined}\n')[1]
                outer_then = match(rf'({ssa}) = select i1 {outer_mask}, i32 {after}, i32 {joined}\n')[1]
            outer_other = old
            if outer_else:
                other = match(rf'({ssa}) = and i32 3, {old}\n')[1]
                inv = match(rf'({ssa}) = xor i1 {outer_take}, true\n')[1]
                mask = match(rf'({ssa}) = and i1 {ssa}, {inv}\n')[1]
                outer_other = match(rf'({ssa}) = select i1 {mask}, i32 {other}, i32 {old}\n')[1]
            result = match(rf'({ssa}) = phi i32 \[ {outer_then}, %mesh_then_end{outer_tag} \], '
                           rf'\[ {outer_other}, %mesh_else_end{outer_tag} \]')[1]
            assert_position_x(text, rf'phi i32 \[ {old}, %mesh_empty\d+ \], \[ {result}, %mesh_done\d+ \]')

        checked_nested('saveexec-nested-if', nested_if(then_v1))
        shared_then = nested_if(then_v1)[:-1]  # Inner EXECZ lands on the outer s_mov_b64 exec, s[22:23].
        checked_nested('saveexec-nested-shared-exit', shared_then, outer_else=False, shared_exit=True)
        saveexec_skip('saveexec-nested-shared-inverse', saveexec_open(shared_then, else_v1),
                      'nested mesh SAVEEXEC cannot share exit with an enclosing inverse')
        saveexec_skip('saveexec-nested-shared-gap',
                      saveexec_head + [0xbf880000 | len(shared_then), *shared_then, 0xbf800000, 0xbefe0416],
                      'nested mesh SAVEEXEC cannot share exit without a direct parent restore')
        saveexec_skip('saveexec-vcc-crosses-nested',
                      outer_if(uniform_mask + [and_vcc, vccnz | len(nested_if(then_v1)), *nested_if(then_v1), *then_v1]),
                      'mesh scalar branch crosses a nested SAVEEXEC region')
        saveexec_skip('saveexec-vcc-crosses-shared-nested',
                      outer_if(uniform_mask + [and_vcc, vccnz | len(shared_then), *shared_then]),
                      'mesh scalar branch crosses a nested SAVEEXEC region')
        saveexec_skip('saveexec-nested-shared-overwrite-outer', outer_if(nested_if([0xbe960380] + then_v1)[:-1]),
                      'mesh SAVEEXEC then arm overwrites the saved EXEC')  # inner THEN writes s22
        saveexec_skip('saveexec-nested-shared-extra-exec-write', outer_if(nested_if(then_v1 + [inner_reset])[:-1]),
                      'mesh SAVEEXEC then arm depends on EXEC')
        checked_nested('saveexec-nested-pair', nested_pair(then_v1, else_v1), paired_inner=True)
        unpaired_inner = nested_pair(then_v1, else_v1)
        del unpaired_inner[5]  # Omit the ELSE EXECZ and retain the local restore.
        checked_nested('saveexec-nested-pair-no-else-execz', unpaired_inner, paired_inner=True)
        checked_nested('saveexec-if-nested-pair', nested_pair(then_v1, else_v1), paired_inner=True, outer_else=False)
        # Materialize an explicit copy of the current lane mask before the inner save.
        mask_copy = [inner_compare, 0x879c7e6a, 0xbe9a241c]  # s_and_b64 s[28:29], vcc, exec; save from s[28:29]
        checked_nested('saveexec-nested-mask-copy', mask_copy + nested_if(then_v1)[2:])

        # Uniform predicates let the child compute wave-wide SCC in the THEN
        # arm. A lane-varying predicate leaves that scalar result unavailable.
        choose_scc = [0x851e8081, 0x7e02021e]  # s_cselect_b32 s30, 1, 0; v_mov_b32 v1, s30
        uniform_child = [0xd4c4006a, 0x00010014] + nested_if(choose_scc)[1:]  # v_cmp_gt_u32 vcc, s20, 0
        uniform_outer = [0xd4c4006a, 0x00010015, 0xbe96246a] + saveexec_open(uniform_child, else_v1)[3:]
        text = saveexec_skip('saveexec-nested-wave-scc', uniform_outer)
        assert re.search(r'zext i1 %[\w.]+ to i32\n\s*(%[\w.]+) = icmp ne i32 %[\w.]+, 0\n'
                         r'\s*%[\w.]+ = select i1 \1, i32 1, i32 0', text), text
        saveexec_skip('saveexec-nested-unknown-scc', saveexec_open(nested_if(choose_scc), else_v1),
                      'graphics register undefined on an incoming path: 128')

        def nested_control(name, body, reason, other=else_v1):
            saveexec_skip(name, saveexec_open(body, other), reason)

        nested_control('saveexec-nested-wrong-restore', nested_if(then_v1, 0xbefe0416),
                       'mesh SAVEEXEC else arm lacks the saved-mask inverse')
        nested_control('saveexec-nested-overwritten', nested_if([0xbe9b0380] + then_v1),
                       'mesh SAVEEXEC then arm overwrites the saved EXEC')  # s_mov_b32 s27, 0
        overlap = nested_if(then_v1)
        overlap[1] = 0xbe96246a  # Save into the outer pair.
        overlap[-1] = 0xbefe0416
        nested_control('saveexec-nested-overlapping-save', overlap,
                       'mesh SAVEEXEC then arm overwrites the saved EXEC')
        escape = nested_if(then_v1)
        escape[2] = 0xbf880002  # Inner EXECZ lands on the outer inverse.
        nested_control('saveexec-nested-escaping-then', escape,
                       'nested mesh SAVEEXEC cannot share exit with an enclosing inverse')
        escape_past = nested_if(then_v1)
        escape_past[2] = 0xbf880003  # Inner EXECZ lands past the outer inverse.
        nested_control('saveexec-nested-escaping-past-inverse', escape_past,
                       'mesh SAVEEXEC then arm lacks an EXECZ skip')
        escape = nested_pair(then_v1, else_v1)
        escape[5] = 0xbf880002  # Inner else EXECZ lands on the outer inverse.
        nested_control('saveexec-nested-escaping-else', escape, 'mesh SAVEEXEC else arm leaves the lane skip')
        interior = nested_if([0xd484006a, inner_reset])  # A restore bit pattern inside a VOP3 word.
        interior[2] = 0xbf880001  # Inner EXECZ lands in the compare's second word.
        nested_control('saveexec-nested-split', interior, 'mesh SAVEEXEC then arm splits an instruction')
        unproven = nested_if(then_v1)
        unproven[1] = 0xbe9a241c  # s[28:29] has no reaching mask definition.
        nested_control('saveexec-nested-unproven', unproven, 'unproven mesh SAVEEXEC mask')
        nested_control('saveexec-nested-extra-restore', nested_if(then_v1) + [inner_reset],
                       'mesh SAVEEXEC then arm depends on EXEC')
        nested_control('saveexec-nested-else-reads-then',
                       nested_if([0xbe9e0387] + then_v1), 'mesh SAVEEXEC else arm reads a scalar the then arm writes',
                       other=[0x7e02021e])  # v_mov_b32 v1, s30
        root_signature.write_bytes(branch_root)
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 21 0 1')

        # No diamond follows either write. The generic mask ALU must use
        # the narrowed lane predicate for the following v1 update.
        narrowing = [0x7d080015,  # v_cmp_gt_i32_e32 vcc, s21, v0
                     0x87fe6a7e,  # s_and_b64 exec, exec, vcc
                     0x7e020282]  # v_mov_b32_e32 v1, 2
        assert 'select i1' in lane_skip('and-exec', narrowing)
        narrowing[1] = 0x8afe6a7e  # s_andn2_b64 exec, exec, vcc
        assert 'select i1' in lane_skip('andn2-exec', narrowing)

        # The identity cannot widen past the skip guard, so it is allowed.
        lane_skip('or-exec-identity', [0x88fe7e7e, 0x7e020282])

        # With EXEC only as src1, the OR can widen, so it is refused.
        reversed_or = [0x7da40081,  # v_cmpx_eq_u32_e32 1, v0
                       0xbf880003,  # s_cbranch_execz to the outer reset
                       0xbe96047e,  # s_mov_b64 s[22:23], exec
                       0x88fe7e16,  # s_or_b64 exec, s[22:23], exec
                       0x7e020282,  # v_mov_b32_e32 v1, 2
                       0xbefe04c1]  # s_mov_b64 exec, -1
        run('or-exec-reversed', program[:7]+reversed_or+program[7:], f'+0x28: {exec_write}')

        # At the inner target the outer skip is still open and its saved
        # guard is restored before the next outer-body instruction.
        nested_exec = [0xbe96047e,  # s_mov_b64 s[22:23], exec
                       0x7da40015,  # v_cmpx_eq_u32_e32 s21, v0
                       0xbf880001,  # s_cbranch_execz to the inner restore
                       0xbf800000,  # s_nop 0
                       0xbefe0416,  # s_mov_b64 exec, s[22:23]
                       0x7e020282]  # v_mov_b32_e32 v1, 2
        lane_skip('nested-exec-restore', nested_exec)


        # Read the table and root SRV, use the first constant to select a
        # heap descriptor, and include the second constant in a vertex output.
        mapped = [
            0xbe980310, 0xbe990380,             # table s16 -> s24:s25
            0xf408080c, 0xfa000000,             # s_load_dwordx4 s[32:35], s[24:25], 0
            0xf4200310, 0xfa000004,             # s_buffer_load_dword s12, s[32:35], 4
            0xbe9a0311, 0xbe9b0312,             # root SRV s17:s18 -> s26:s27
            0xbe9c03ff, 128, 0xbe9d03ff, 0x31016fac,
            0xf420034d, 0xfa000004,             # s_buffer_load_dword s13, s[26:29], 4
            0x880c0d0c, 0x880c140c,             # s12 |= s13 | s20
            0xbe9e0315, 0xbe9f0380,             # heap s21 -> s30:s31
            0x8716ff13, 31, 0x8f168516,         # s22 = (s19 & 31) * 32
            0xf408080f, 0x2c000000,             # heap descriptor into s32:s35
            0x7e020280, 0xe0002000, 0x80080a01, # formatted uint load into v10
        ]
        mapped_export = exported.copy()
        mapped_export[8] = 0x7e040c0c  # v_cvt_f32_u32 v2,s12
        mapped += mapped_export

        table = 'DescriptorTable(SRV(t0), visibility=SHADER_VISIBILITY_MESH)'
        srv = 'SRV(t1)'
        constants = 'RootConstants(num32BitConstants=2,b0)'

        def write_mesh_root(*params, root_flags='CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED'):
            rs.write_text('#define RS "' + ','.join((f'RootFlags({root_flags})', *params)) + '"')
            subprocess.run([sdk/'dxc.exe', '-T', 'rootsig_1_1', '-E', 'RS',
                            '-Fo', root_signature, rs], check=True)

        base_layout = 'mesh1 128 3 1 2 128 64\nvalidate_uint_heap_reads\n'
        explicit = 'table 16 0\nroot_address 17 1\nconstants 19 2 2\nresource_heap 21\n'
        write_mesh_root(table, srv, constants)
        layout.write_text(base_layout + explicit)
        text = run('explicit-mesh-root', mapped)
        for marker in ('cbufferLoadLegacy', 'rawBufferLoad', 'createHandleFromHeap'):
            assert marker in text, marker
        # A stride-one byte window over the root SRV: bit 16 of the high address word set with s_or_b32 or with
        # s_bitset1_b32 (SOP1 0x1d, inline constant 16), and an unbounded byte count. Both forms read the same view.
        def stride_one(*set_bit):
            return mapped[:8] + list(set_bit) + [0xbe9c03c1, 0xbe9d03ff, 0x11014fac] + mapped[12:]
        run('root-stride-one-or', stride_one(0x881bff1b, 0x10000))      # s_or_b32 s27, s27, 0x10000
        run('root-stride-one-bitset1', stride_one(0xbe9b1d90))          # s_bitset1_b32 s27, 16
        assert (root/'root-stride-one-bitset1.dxil').read_bytes() == (root/'root-stride-one-or.dxil').read_bytes()
        # s_or_b32 sets SCC (its result is nonzero); s_bitset1_b32 keeps the SCC of s_cmp_eq_u32 s19, 0 for
        # s_cselect_b32 s20, 1, 2, whose result reaches the exported s12.
        scc = {name: run(f'root-stride-one-scc-{name}', stride_one(0xbf068013, *bit, 0x85148281))
               for name, bit in (('or', (0x881bff1b, 0x10000)), ('bitset1', (0xbe9b1d90,)))}
        assert 'icmp ne i32 1, 0' in scc['or'], scc['or']
        assert 'icmp ne i32 1, 0' not in scc['bitset1'], scc['bitset1']
        for name, word in (('bit15', 0xbe9b1d8f),    # s_bitset1_b32 s27, 15
                           ('low', 0xbe9a1d90),      # s_bitset1_b32 s26, 16: the low address word
                           ('bitset0', 0xbe9b1b90)): # s_bitset0_b32 s27, 16
            run(f'root-stride-one-{name}', stride_one(word), 'unbound numeric SGPR')
        layout.write_text(base_layout + 'guest_root\n')
        run('derived-mesh-root', mapped)
        assert (root/'derived-mesh-root.dxil').read_bytes() == (root/'explicit-mesh-root.dxil').read_bytes()

        write_mesh_root(table, srv, constants,
                        root_flags='CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | DENY_MESH_SHADER_ROOT_ACCESS')
        run('deny-mesh-root-access', mapped, 'guest root denies mesh shader root access')

        write_mesh_root(srv, constants)
        run('shifted-mesh-root', mapped, 'verified guest root mapping')
        write_mesh_root('DescriptorTable(SRV(t0), visibility=SHADER_VISIBILITY_PIXEL)', srv, constants)
        run('pixel-only-mesh-root', mapped, 'verified guest root mapping')
        write_mesh_root('DescriptorTable(SRV(t2), visibility=SHADER_VISIBILITY_PIXEL)', table, srv, constants)
        # The pixel-only table occupies s16, so the mesh table starts at s17.
        shifted_table_load = [0xbe980311] + mapped[1:6]
        root_export = program.copy()
        root_export[7] = 0x7e020c0c  # export the value in s12
        assert 'rawBufferLoad' in run('skip-pixel-mesh-root', shifted_table_load + root_export)
        run('unmapped-pixel-mesh-root', mapped[:6] + root_export,
            'native compute +0x8: mesh scalar memory needs a verified guest root mapping: s_load_dwordx4')

        # Each root descriptor occupies s17:s18 between the table and root SRV.
        srv_export = program.copy()
        srv_export[7] = 0x7e020c0d  # export the value in s13
        for name, descriptor in (('cbv', 'CBV(b1)'), ('uav', 'UAV(u0)')):
            write_mesh_root(table, descriptor, srv, constants)
            shifted_srv_load = [0xbe9a0313, 0xbe9b0314] + mapped[8:14]
            text = run(f'shifted-mesh-root-{name}', shifted_srv_load + srv_export)
            assert 'rawBufferLoad' in text, text
            # Use the same load with the reserved, unmapped CBV/UAV pair.
            run(f'unmapped-mesh-root-{name}', mapped[6:14] + srv_export,
                'native compute +0x18: unproven resource descriptor s26')

        write_mesh_root(table, srv, constants)
        layout.write_text(base_layout + 'guest_root\nguest_root\n')
        run('duplicate-mesh-root', mapped, 'duplicate guest_root')
        for i, line in enumerate(explicit.splitlines()):
            for j, mapping in enumerate((f'guest_root\n{line}', f'{line}\nguest_root')):
                layout.write_text(base_layout + mapping)
                run(f'conflicting-mesh-root-{i}-{j}', mapped, 'guest_root excludes explicit root mapping lines')

        root_signature.write_bytes(branch_root)
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 21 0 1')
        # Three incoming scalar edges share one join. Distinct reaching
        # values of s20 must all be linked to the post-join mesh position.
        nested = [0xbf0c8015,0xbf840006,0xbf0c8115,0xbf840002,
                  0xbe940381,0xbf820003,0xbe940382,0xbf820001,0xbe940383]
        text=run('multi-edge',nested+controlled)
        assert text.count('phi i32')>=2
        # A uniform scalar loop (#3703): s20 counts from 0 while s20 < root0[0] (s21), leaving early when s20 == 5.
        # The exits set s20 to 7 (bound reached) or 9 (early exit) and join before the export reads s20.
        def sopp(op, at, target):
            return 0xbf800000 | (op << 16) | (((target - at - 4) // 4) & 0xffff)
        def scalar_loop(extra=(), back_op=4, second_back=False, enter=False, scc_exit=None):
            w = [0xbf068015, None] if enter else []  # s_cmp_eq_u32 s21, 0; s_cbranch_scc1 into the body
            if scc_exit == 'known': w += [0xbf068015]  # s_cmp_eq_u32 s21, 0: SCC is known before the loop
            w += [0xbe940380]                        # s_mov_b32 s20, 0
            head = 4*len(w)
            if scc_exit == 'after-move': w += [0xbe970314]  # s_mov_b32 s23, s20 leaves SCC unchanged
            if scc_exit: exit_at = 4*len(w); w += [None]  # s_cbranch_scc1 found, before the body defines SCC
            w += [0x81148114, *extra, 0xbf068514]    # s_add_i32 s20, s20, 1; s_cmp_eq_u32 s20, 5
            early = 4*len(w); w += [None]            # s_cbranch_scc1 found
            if second_back: w += [None]              # s_cbranch_scc1 back to the header
            w += [0xbf091514]                        # s_cmp_ge_u32 s20, s21
            back = 4*len(w); w += [None]             # s_cbranch_scc0 header (back_op 4) or another branch
            w += [0xbe940387]; jump = 4*len(w); w += [None]  # s_mov_b32 s20, 7; s_branch join
            found = 4*len(w); w += [0xbe940389]               # found: s_mov_b32 s20, 9
            w[early//4] = sopp(5, early, found)
            w[back//4] = sopp(back_op, back, head)
            w[jump//4] = sopp(2, jump, 4*len(w))
            if second_back: w[early//4+1] = sopp(5, early+4, head)
            if enter: w[1] = sopp(5, 4, head+4)
            if scc_exit: w[exit_at//4] = sopp(5, exit_at, found)
            return w + controlled
        text = run('scalar-loop', scalar_loop())
        # The back-edge scan stops at a word without a known opcode (zero words here, after s_endpgm)
        # instead of refusing a stage whose forward pass never reaches it.
        run('trailing-data', [0xbe940387, *controlled, 0, 0])  # s_mov_b32 s20, 7
        run('scalar-loop-trailing-data', scalar_loop() + [0, 0])
        # s20 is carried through a local slot; the bound s21 is read in place. The body defines SCC before
        # reading it, so SCC needs no slot.
        assert re.search(r'%mesh_loop4_s20 = alloca i32', text) and re.search(r'load i32, i32\* %mesh_loop4_s20', text)
        assert '%mesh_loop4_s21' not in text and '%mesh_loop4_scc' not in text, text
        # Stored before the header and again at the back edge.
        assert len(re.findall(r'store i32 [%\w.]+, i32\* %mesh_loop4_s20', text)) == 2, text
        back = re.search(r'br i1 (%[\w.]+), label %mesh_loop4, label %mesh_loop_exit4', text)
        assert back and re.search(rf'{re.escape(back[1])} = icmp eq i32 %[\w.]+, 0', text), text
        assert re.search(r'icmp eq i32 %[\w.]+, 5', text) and re.search(r'icmp uge i32 %[\w.]+, %[\w.]+', text), text
        assert 'storeVertexOutput' in text and text.count('phi i32') >= 1, text
        # An unconditional back edge (s_branch) leaves only through the early exit.
        text = run('scalar-loop-branch-back', scalar_loop(back_op=2))
        assert re.search(r'br label %mesh_loop4\n', text) and 'mesh_loop_exit4' not in text, text
        for name, loop_words, expected in (
                ('scalar-loop-vector', scalar_loop(extra=[0x7e040214]),
                 'mesh loop body holds an unsupported instruction: v_mov_b32'),
                ('scalar-loop-vcc-back', scalar_loop(back_op=6), 'mesh loop back edge needs SCC or an unconditional branch'),
                ('scalar-loop-two-back', scalar_loop(second_back=True), 'mesh loop needs exactly one back edge'),
                ('scalar-loop-enter-body', scalar_loop(enter=True), 'mesh loop is entered other than at its header'),
                # The header exits on SCC before the body defines it, and nothing before the loop set SCC.
                ('scalar-loop-scc-unknown', scalar_loop(scc_exit='unknown'),
                 'mesh loop reads SCC before the body defines it, without a known entry value'),
                ('scalar-loop-scc-after-move', scalar_loop(scc_exit='after-move'),
                 'mesh loop reads SCC before the body defines it, without a known entry value')):
            run(name, loop_words, expected)
        # The same exit with SCC set from the root constant before the loop: SCC is carried, entering with the
        # compare result and stored again at the back edge.
        text = run('scalar-loop-scc-known', scalar_loop(scc_exit='known'))
        assert re.search(r'%mesh_loop8_scc = alloca i32', text), text
        assert len(re.findall(r'store i32 %[\w.]+, i32\* %mesh_loop8_scc', text)) == 2, text
        assert not re.search(r'store i32 0, i32\* %mesh_loop8_scc', text), text
        # A value read only at an early exit: s22 = 7 before the loop, the header leaves when s20 >= bound, the
        # body sets s22 = 9, and only the export after the exit reads s22. The guest exports 7 after zero
        # iterations and 9 after one. The exported x must come from the header's load of the s22 slot, whose only
        # stores are 7 before the loop and 9 at the back edge: zero trips read the entry store, one trip the
        # back-edge store. Bounds: immediate 0 (no trip), immediate 1 (one trip) and the root constant s21.
        def exit_read(bound, entry=0xbe960387, export=0x7e020c16):
            w = [entry, 0xbe940380]                  # s_mov_b32 s22, 7; s_mov_b32 s20, 0
            head = 4*len(w)
            w += [0xbf090014 | bound << 8, None,          # s_cmp_ge_u32 s20, bound; s_cbranch_scc1 exit
                  0xbe960389, 0x81148114, None]      # s_mov_b32 s22, 9; s_add_i32 s20, s20, 1; s_branch head
            w[3] = sopp(5, 12, 4*len(w)); w[6] = sopp(2, 24, head)
            tail = controlled.copy(); tail[7] = export     # export s22 instead of s20
            return w + tail
        for bound in (0x80, 0x81, 0x15):
            text = run(f'scalar-loop-exit-read-{bound:x}', exit_read(bound))
            defs = dict(re.findall(r'^\s*(%[\w.]+) = (.+)$', text, re.M))
            value = re.search(r'storeVertexOutput\.f32\(i32 \d+, i32 \d+, i32 \d+, i8 0, float (%[\w.]+),', text)[1]
            while not defs[value].startswith('load '):
                value = re.match(r'(?:bitcast|uitofp) \w+ (%[\w.]+) to \w+$', defs[value])[1]
            assert defs[value] == 'load i32, i32* %mesh_loop8_s22, align 4', (defs[value], text)
            header = text.split('\nmesh_loop8:', 1)[1].split('\n\n', 1)[0]
            assert f'{value} = load' in header, text
            stores = re.findall(r'store i32 (\S+), i32\* %mesh_loop8_s22', text)
            assert stores == ['7', '9'], (stores, text)
            assert re.search(r'store i32 9, i32\* %mesh_loop8_s22, align 4\n  br label %mesh_loop8\n', text), text
        # Without a value before the loop (s_nop in place of s22 = 7), s22 cannot be carried. The loop still
        # translates while nothing reads s22 after it; a read at the exit refuses instead of using a value.
        text = run('scalar-loop-exit-unset', exit_read(0x15, entry=0xbf800000, export=0x7e020c14))
        assert '%mesh_loop8_s22' not in text and 'storeVertexOutput' in text, text
        run('scalar-loop-exit-unset-read', exit_read(0x15, entry=0xbf800000), 'unbound numeric SGPR s22')
        # Count active lanes in both halves of a guest wave using the
        # logical workgroup index. The unsigned root parameter is the bound.
        # Use source-built encodings for the group index and range test.
        masks=[0x9380ff03 | (22<<16),0x40018,0x8f008616 | (28<<16),
               0xd7650000,0x000038c1,0xd7660000,0x000200c1,
               0x7da80015,0xbea8047e,0xbefe04c1,0xbe941028]
        text=run('mesh-range-mask',masks+controlled)
        assert 'unaryBits.i32' in text
        # Two guest waves share their output counts in LDS. s34 and s35
        # are bounded by source masks on the dynamic root input. Lane 0
        # writes both LDS slots; wave 1 reads the same pair after rendezvous.
        count_setup=[0x9380ff03|(22<<16),0x40018,0xbe880381,0xbe890380,
                     0x87228315,0x87238115]
        def movv(v,s): return 0x7e000200|(v<<17)|s
        p_reg,v_reg=35,34
        allocate=[0xbf8a0000,0xbf008016,0xbf840010,0xbefe0408,0xbf880007,
                  movv(2,p_reg),movv(3,128),movv(4,v_reg),0xd8340000,0x0203,
                  0xd8340004,0x0403,0xbefe04c1,0xbfa3ffe3,0xbf8a0000,
                  0x8f088c00|p_reg,0x887c0008|(v_reg<<8),0xbf900009,0xbf82000d,
                  0xbf8a0000,0xbefe0408,0xbf880009,movv(6,128),0xd8d80000,
                  (7<<24)|6,0xd8d80004,(6<<24)|6,0xbf8cc17f,
                  0x7e000500|(p_reg<<17)|7,0xbf8cc07f,0x7e000500|(v_reg<<17)|6,0xbefe04c1]
        text=run('group-counts',count_setup+allocate+program[3:])
        assert '@meshCounts' in text and 'setMeshOutputCounts(i32 168, i32 %' in text
        bad_slot=allocate.copy()
        bad_slot[25]=0xd8d80008
        run('wrong-count-slot',count_setup+bad_slot+program[3:],'mesh count exchange shape or entry state is not covered')
        overflow=count_setup.copy()
        overflow[-1]=0x87238315
        # Counts above the declared output range are clamped to it (#3537): at most 3 vertices and 1 primitive.
        text=run('too-many-primitives',overflow+allocate+program[3:])
        clamped={}
        for limit in ('3','1'):
            compare=re.search(r'(%[\w.]+) = icmp ugt i32 (%[\w.]+), '+limit+r'\n', text)
            assert compare, text
            chosen=re.search(r'(%[\w.]+) = select i1 '+re.escape(compare[1])+r', i32 '+limit+', i32 '+
                             re.escape(compare[2])+r'\n', text)
            assert chosen, text
            clamped[limit]=chosen[1]
        assert ('setMeshOutputCounts(i32 168, i32 %s, i32 %s)' % (clamped['3'], clamped['1'])) in text, text

        # Write v10 for threads 0..2, then export it after the count exchange.
        # v10 is outside the exchange's scratch set but its write is partial.
        # Restoring full EXEC invalidates it for either vertex count.
        layout.write_text('mesh1 128 4 1 2 128 64')
        narrowed_exec = [
            0xbe970383,                    # s_mov_b32 s23, 3 (writer bound)
            0x8f1c8616,                    # s_lshl_b32 s28, s22, 6 (wave base)
            0xd7650000, 0x000038c1,        # v_mbcnt_lo_u32_b32 v0, -1, s28
            0xd7660000, 0x000200c1,        # v_mbcnt_hi_u32_b32 v0, -1, v0 (thread)
            0x7e0202f2,                    # v_mov_b32 v1, 1.0
            0x7d840080,                    # v_cmp_eq_u32 vcc, 0, v0
            0x7da80017,                    # v_cmpx_gt_u32 s23, v0
            0x02140280,                    # v_cndmask_b32 v10, 0, v1, vcc
        ]
        vertex_exports = program[3:13] + [0xf8000201, 0x0000000a] + program[13:]
        for name, count in [('count-exceeds-writer-bound', 4), ('count-equals-writer-bound', 3)]:
            # Scalar ANDs give the count matcher unsigned bounds on s34/s35.
            inline_count = 128 + count
            counts = [0x87220000 | (inline_count << 8) | inline_count,
                      0x87238181]         # s35 = 1 & 1 (primitive count)
            result, out = compile_mesh(name, count_setup[:4] + counts + narrowed_exec + allocate + vertex_exports)
            diagnostic = result.stderr.rstrip('\r\n')
            reason = 'graphics register undefined on an incoming path: 266'
            assert result.returncode and diagnostic.endswith(': ' + reason) and not out.exists(), (
                name, result.stdout, result.stderr)
            print(f'{name}: refused: {diagnostic}', flush=True)

        # A vertex skip writes v10 for threads below V, full EXEC returns and the count exchange
        # shares select(V == 0, 0, V). An export of v10 under that count reads only writing lanes,
        # provided V is equal in every wave: here it comes from the root constant in s21.
        layout.write_text('mesh1 128 4 1 2 128 64\nconstants 21 0 1')
        def bounded(v=(0x8717ff15, 0x3), select=0x85221780, guard=(0x7d280022, 0xbf880002), before_export=()):
            return (count_setup[:4] + list(v) +       # s_and_b32 s23, s21, 3: V
                    [0xbf068017, select,               # s_cmp_eq_u32 s23, 0; s_cselect_b32 s34, 0, s23
                     0xbea30381,                       # s_mov_b32 s35, 1
                     0x8f1c8616,                       # s_lshl_b32 s28, s22, 6 (wave base)
                     0xd7650000, 0x000038c1, 0xd7660000, 0x000200c1,  # v0 = thread
                     0x7da80017, 0xbf880001,           # v_cmpx_gt_u32 s23, v0; s_cbranch_execz
                     0x7e1402f2,                       # v_mov_b32 v10, 1.0 for threads below V
                     0xbefe04c1] + allocate +          # full EXEC, then the count exchange
                    list(guard) + list(before_export) +  # v_cmpx_gt_i32 s34, v0; s_cbranch_execz
                    [0xf8000201, 0x0000000a,           # exp param0 v10
                     0xbefe04c1] + program[3:])
        text = run('bounded-export', bounded())
        assert 'storeVertexOutput' in text, text
        lane_range = 'mesh register read outside its proven lane range: 266'
        # The inner arm can read a previously bounded VGPR. Its mask is a
        # subset of the same count guard, which must still hold at the export.
        bounded_read = nested_if([0x7e12030a])  # v_mov_b32 v9, v10
        bounded_read[0] = 0x7d080015  # v_cmp_gt_i32 vcc, s21, v0
        bounded_region = saveexec_head + [0xbf880000 | len(bounded_read), *bounded_read, 0x8afe7e16,
                                          0xbf880001, *else_v1, 0xbefe0416]
        bounded_guard = (0x7d280022, 0xbf880000 | (2 + len(bounded_region)))
        assert 'storeVertexOutput' in run('bounded-nested-saveexec',
                                         bounded(guard=bounded_guard, before_export=bounded_region))
        run('bounded-nested-saveexec-widened',
            bounded(select=0x85221784, guard=bounded_guard, before_export=bounded_region), lane_range)

        # V from the wave index differs between waves; wave 0's count says nothing about this wave.
        run('bounded-export-wave-v', bounded(v=(0x8717ff16, 0x3)), lane_range)  # s_and_b32 s23, s22, 3
        # s_cselect_b32 s34, 4, s23 can exceed V.
        run('bounded-export-select-4', bounded(select=0x85221784), lane_range)
        # Without the count guard the export reads every lane.
        run('bounded-export-full-exec', bounded(guard=()), lane_range)
        # A merge keeps V group-uniform only behind a group-uniform branch condition.
        def merged(condition):
            return (0x8717ff15, 0x3, condition, 0xbf850001,  # s_cbranch_scc1 over the next write
                    0xbe970382)                           # s_mov_b32 s23, 2
        assert 'storeVertexOutput' in run('bounded-export-root-branch', bounded(v=merged(0xbf068015)))  # s21 == 0
        run('bounded-export-wave-branch', bounded(v=merged(0xbf068016)), lane_range)  # s22 == 0

        # Inside the vertex skip, the title saves EXEC, narrows it with one CMPX and no EXECZ, runs
        # straight-line VALU work and restores the saved vertex mask. Every register is exact for the
        # vertex lanes when the CMPX runs, so a write under the narrowed mask is merged per lane with
        # the old value and the restore keeps it. v10 is then read and written under the vertex mask.
        lane_skip_exec = 'mesh EXEC write inside a lane-skip block'
        def narrowed(region, restore=0xbefe0426, after=(0x061414f2,)):  # v_add_f32 v10, 1.0, v10
            body = ([0xbea6047e,                          # s_mov_b64 s[38:39], exec (the vertex mask)
                     0x7e1402f2,                          # v_mov_b32 v10, 1.0
                     0x7daa0080] + list(region) +         # v_cmpx_ne_u32 0, v0
                    [restore] + list(after))              # s_mov_b64 exec, s[38:39]
            return (count_setup[:4] + [0x8717ff15, 0x3, 0xbf068017, 0x85221780, 0xbea30381, 0x8f1c8616,
                                       0xd7650000, 0x000038c1, 0xd7660000, 0x000200c1] +
                    [0x7da80017, 0xbf880000 | len(body)] + body +  # v_cmpx_gt_u32 s23, v0; the vertex skip
                    [0xbefe04c1] + allocate + [0x7d280022, 0xbf880002,
                                               0xf8000201, 0x0000000a,  # exp param0 v10
                                               0xbefe04c1] + program[3:])
        base = run('skip-narrow-empty', narrowed([]))
        text = run('skip-narrow-merge', narrowed([0x061414f2]))  # v_add_f32 v10, 1.0, v10 under v0 != 0
        assert 'storeVertexOutput' in text and text.count('select ') == base.count('select ') + 1, text
        # A register first written under the narrowed mask has no value for thread 0 at the restore.
        run('skip-narrow-new-register', narrowed([0x7e1602f4],                 # v_mov_b32 v11, 2.0
                                                  after=(0x0614150b,)),        # v_add_f32 v10, v11, v10
            'graphics register undefined on an incoming path: 267')
        # A merged value is exact only in the register it was merged into: a copy of it is not.
        run('skip-narrow-merged-copy', narrowed([0x061414f2, 0x7e16030a],     # v_mov_b32 v11, v10
                                                 after=(0x0614150b,)),         # v_add_f32 v10, v11, v10
            'graphics register undefined on an incoming path: 267')
        # The same register merged again stays exact.
        text = run('skip-narrow-merge-twice', narrowed([0x061414f2, 0x061414f2]))
        assert 'storeVertexOutput' in text and text.count('select ') == base.count('select ') + 2, text
        # A second narrowing is not merged against the vertex mask, so its restore stays refused.
        run('skip-narrow-twice', narrowed([0x7daa0080, 0x061414f2]), lane_skip_exec)
        # So is a restore of a mask saved under the narrowed EXEC.
        run('skip-narrow-inner-save', narrowed([0xbea8047e, 0x061414f2], restore=0xbefe0428), lane_skip_exec)

        # Item 6 of #3703: a nested CMPX skip inside the vertex skip overwrites v10 for thread 0, and
        # both EXECZ exits land on the same restore. Each thread below V still holds an exact v10 there
        # (1.0, or 2.0 for thread 0), so the export under the count guard is accepted.
        def nested(narrow=(0x7da40080,),  # v_cmpx_eq_u32 0, v0
                   save=(), restore=0xbefe04c1, guard=(0x7d280022, 0xbf880002)):
            inner = list(narrow) + [0xbf880001,           # s_cbranch_execz to the restore
                                    0x7e1402f4]           # v_mov_b32 v10, 2.0
            return (count_setup[:4] + [0x8717ff15, 0x3,   # s_and_b32 s23, s21, 3: V
                     0xbf068017, 0x85221780,              # s_cmp_eq_u32 s23, 0; s_cselect_b32 s34, 0, s23
                     0xbea30381,                          # s_mov_b32 s35, 1
                     0x8f1c8616,                          # s_lshl_b32 s28, s22, 6 (wave base)
                     0xd7650000, 0x000038c1, 0xd7660000, 0x000200c1] +  # v0 = thread
                    list(save) +
                    [0x7da80017, 0xbf880000 | (1 + len(inner)),  # v_cmpx_gt_u32 s23, v0; s_cbranch_execz
                     0x7e1402f2] + inner +                # v_mov_b32 v10, 1.0, then the nested skip
                    [restore] + allocate +                # both exits restore EXEC, then the count exchange
                    list(guard) +
                    [0xf8000201, 0x0000000a,              # exp param0 v10
                     0xbefe04c1] + program[3:])
        for name, nested_words in (('nested-skip-export', nested()),
                                   # The title restores a saved full EXEC instead of exec = -1.
                                   ('nested-skip-saved-exec', nested(save=(0xbea4047e,), restore=0xbefe0424))):
            text = run(name, nested_words)  # s_mov_b64 s[36:37], exec / s_mov_b64 exec, s[36:37]
            assert 'storeVertexOutput' in text and '1073741824' in text and '1065353216' in text, text
        undefined = 'graphics register undefined on an incoming path: 266'
        # A write between the nested CMPX and its EXECZ runs for every thread below V with a value only
        # valid under the narrowed mask, so nothing is carried to the outer skip.
        run('nested-skip-write-before-execz', nested(narrow=(0x7da40080, 0x7e1402f6)), undefined)  # v10 = 4.0
        # A narrowing that is not a CMPX directly before the EXECZ is not carried either.
        run('nested-skip-and-exec', nested(narrow=(0x7d840080, 0x87fe6a7e)), undefined)  # v_cmp; s_and_b64 exec
        # The export still needs the count guard.
        run('nested-skip-full-exec', nested(guard=()), lane_range)

        # A chain of nested CMPX skips inside the vertex skip, each opened straight after a CMPX that
        # narrows the one around it. All of them exit to one restore of the vertex mask saved in
        # s[38:39], and the vertex skip then goes on: v10 is read and written again under the vertex
        # mask before the export. Each thread below V holds an exact v10 at that restore.
        def chain(depth, restore=True, narrow=(0x7da40080,)):  # v_cmpx_eq_u32 0, v0
            body = [0xbea6047e,                           # s_mov_b64 s[38:39], exec (the vertex mask)
                    0x7e1402f2]                           # v_mov_b32 v10, 1.0
            exits = []
            for level in range(depth):
                body += list(narrow) if level == depth - 1 else [0x7da40080]
                exits.append(len(body))
                body += [0, 0x061414f2]                   # s_cbranch_execz; v_add_f32 v10, 1.0, v10
            end = len(body)
            for at in exits:
                body[at] = 0xbf880000 | (end - at - 1)    # every exit lands on the restore (or the skip end)
            if restore:
                body += [0xbefe0426,                      # s_mov_b64 exec, s[38:39]
                         0x061414f2]                      # v_add_f32 v10, 1.0, v10 under the vertex mask
            return (count_setup[:4] + [0x8717ff15, 0x3, 0xbf068017, 0x85221780, 0xbea30381, 0x8f1c8616,
                                       0xd7650000, 0x000038c1, 0xd7660000, 0x000200c1] +
                    [0x7da80017, 0xbf880000 | len(body)] + body +  # v_cmpx_gt_u32 s23, v0; the vertex skip
                    [0xbefe04c1] + allocate + [0x7d280022, 0xbf880002,
                                               0xf8000201, 0x0000000a,  # exp param0 v10
                                               0xbefe04c1] + program[3:])
        for depth in (1, 3):
            text = run(f'nested-skip-chain-restore-{depth}', chain(depth))
            assert 'storeVertexOutput' in text and text.count('fadd') >= depth + 1, text
        # Two nested skips that close where the vertex skip closes carry the lane set through both.
        assert 'storeVertexOutput' in run('nested-skip-chain-end', chain(2, restore=False))
        # A write between the innermost CMPX and its EXECZ runs for every thread of the skip around it
        # with a value only valid under the narrowed mask, so the chain is broken at the restore.
        run('nested-skip-chain-write-before-execz', chain(3, narrow=(0x7da40080, 0x7e1402f6)), undefined)
        # So is a narrowing that is not a CMPX (v_cmp; s_and_b64 exec, vcc).
        run('nested-skip-chain-and-exec', chain(3, narrow=(0x7d840080, 0x87fe6a7e)), undefined)

        layout.write_text('mesh1 128 3 1 2 128 64\ntable 16 0')
        run('mistyped-root',words+controlled,'root parameter kind')
        layout.write_text('mesh1 128 3 1 2 128 64')
        # A second allocation request/invalid maxima and unknown descriptors never emit partial bytecode.
        run('second-allocation', program[:3]+[0xbf900009]+program[3:], 'requires one uniform')
        run('over-limit', [program[0],0x1004]+program[2:], 'exceeds declared')
        run('unknown-root', [0xf4080308,0xfa000b20]+program, 'verified guest root')
        run('standalone-barrier', [0xbf8a0000]+program, 'mesh group memory outside a proven exchange')
        run('standalone-ds-write', [0xd8340008,0x500]+program, 'mesh group memory outside a proven exchange')
        run('standalone-ds-swizzle', [0xd8d40000,0x18000002],
            'unsupported mesh instruction or EXEC state: ds_swizzle_b32')
        run('standalone-ds-permute', [0xdac80000,0x18000002],
            'unsupported mesh instruction or EXEC state: ds_permute_b32')
        run('standalone-ds-bpermute', [0xdacc0000,0x18000002],
            'unsupported mesh instruction or EXEC state: ds_bpermute_b32')
        run('unsupported-sleep', [0xbf8e0001]+program, 'unsupported mesh instruction or EXEC state: s_sleep')

        # Lane zero of wave zero stores its group identifier, then both
        # waves rendezvous before the other wave reads the word.
        exchange = [0xbefe0481,0xbe88047e,0x870aff03,0x0f000000,0xbf850007,0x2c0a0a87,
                    0x7e000280,0xd8340008,0x500,0xbfa3ffe3,0xbf8a0000,0xbf820004,
                    0xbf8a0000,0x7e000280,0xd8d80008,0x05000000,0xbefe04c1,0x7e240505]
        reads_group = program.copy()
        reads_group[7] = 0x7e020c12  # v_cvt_f32_u32 v1,s18 uses the readfirstlane result
        assert 'call i32 @dx.op.groupId.i32' in run('group',exchange+reads_group)
        no_save = exchange[:1] + exchange[2:]
        assert 'call i32 @dx.op.groupId.i32' in run('group-no-save',no_save+reads_group)
        invalid_restore = no_save.copy()
        invalid_restore[-2] = 0xbefe0416  # s_mov_b64 exec, s[22:23]
        run('group-no-save-restore',invalid_restore+reads_group,'mesh EXEC restore lacks a still-valid reaching mask')
        # src/gfx1013_direct_mesh.inl:1133 refuses an unmatched group-index exchange opener.
        near_tail = no_save.copy()
        near_tail[2] ^= 1  # 0x0f000000 is the first fixed tail word, directly after the AND mask.
        run('group-no-save-near-tail',near_tail+reads_group,'mesh group-index exchange shape or entry state is not covered')
        near_mask = no_save.copy()
        near_mask[1] ^= 1  # Flip a compared bit outside the destination field.
        run('group-no-save-near-mask',near_mask+reads_group,'mesh group-index exchange shape or entry state is not covered')
        broken = exchange.copy()
        broken[12] = 0xbf800000  # missing rendezvous on the reading wave
        run('mismatched-barriers',broken+reads_group,'mesh group-index exchange shape or entry state is not covered')
        broken_save = exchange.copy()
        broken_save[1] = 0xbf800000  # missing saved EXEC immediately after s_mov_b64 exec, 1
        run('missing-exec-save',broken_save+reads_group,'mesh group-index exchange shape or entry state is not covered')

        # The SCC branch lands on the literal dword of the initial m0 move.
        run('split-branch-target', [0xbf840001]+program,
            'mesh branch target splits instruction')
        # The unconditional branch hits the same literal (src/gfx1013_direct_mesh.inl:649).
        run('split-unconditional-branch-target', [0xbf820001]+program,  # s_branch +1
            'mesh branch target splits instruction')
        # This branch skips a whole NOP, but entry has no VCC definition.
        run('unproven-vcc-branch', [0xbf860001, 0xbf800000]+program,
            vcc_refusal)
        # s_load_dwordx4 s[12:15], s[106:107], 0xb20
        run('scalar-memory-base-out-of-range', [0xf4080335, 0xfa000b20]+program,
            'unsupported mesh scalar memory address')
        # Count low lanes into v0, then restrict EXEC to lanes where v0 == 0.
        # The inner EXECZ exit at byte 28 extends beyond the outer exit at 24.
        overlapping_execz = program[3:5] + [0x7da40080, 0xbf880002, 0xbf880002,
                                             0xbf800000, 0xbf800000]
        run('overlapping-execz-exits', overlapping_execz+program,
            'overlapping mesh EXECZ exits')

        # Reuse the root-branch descriptor load with s0 as its scalar offset.
        layout.write_text('mesh1 128 3 1 2 128 64\ntable 16 1')
        run('indexed-root-table', [words[1], 0x00000000]+program,
            'indexed mesh descriptor table lacks a binding contract')
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 21 0 1')
        reciprocal = [
            0x7e0c0c15,              # v_cvt_f32_u32 v6, s21
            0x7e0c5506,              # v_rcp_f32 v6, v6
            0x100c0cff, 0x4f7ffffe,  # v_mul_f32 v6, 0x4f7ffffe, v6
            0x7e0c0f06,              # v_cvt_u32_f32 v6, v6
        ]
        refine = [
            0x7e240506,  # v_readfirstlane_b32 s18, v6
            0x93131512,  # s_mul_i32 s19, s18, s21
            0x81931380,  # s_sub_i32 s19, 0, s19
            0x9a931312,  # s_mul_hi_u32 s19, s18, s19
        ]
        tail = program[5:]
        tail[2] = 0x7e020c13  # v_cvt_f32_u32 v1, s19 feeds POS0.x
        text = run('uniform-udiv',program[:5]+reciprocal+refine+tail)
        assert 'storeVertexOutput.f32' in text
        assert 'addrspace(3)' not in text and '@dx.op.barrier' not in text, text
        varying_reciprocal = reciprocal.copy()
        varying_reciprocal[0] = 0x7e0c0d00  # v_cvt_f32_u32 v6, v0 (lane index saturated at 32)
        assert_readfirstlane_broadcast(run('varying-udiv', program[:5]+varying_reciprocal+refine+tail), 64)
        overwrite = [0x7e0c0300]  # v_mov_b32 v6, v0
        assert_readfirstlane_broadcast(run('overwritten-udiv', program[:5]+reciprocal+overwrite+refine+tail), 64)

        guard_tail = refine[:1] + reads_group[5:]  # Read v6 into s18 and export it.
        varying_accumulator = [
            0x7e0c0d00,  # v_cvt_f32_u32 v6, v0 (lane-varying accumulator)
            movv(7,242),  # v_mov_b32 v7, 1.0
            0x560c0ef2,  # v_fmac_f32 v6, 1.0, v7 (also reads old v6)
        ]
        assert_readfirstlane_broadcast(
            run('varying-accumulator', program[:5]+varying_accumulator+guard_tail), 64)

        varying_pair_high = [
            movv(8,128),             # v_mov_b32 v8, 0 (uniform low word)
            movv(9,256),             # v_mov_b32 v9, v0 (lane-varying high word)
            0xd7000006, 0x000210a0,  # v_lshrrev_b64 v[6:7], 32, v[8:9]
        ]
        assert_readfirstlane_broadcast(
            run('varying-pair-high', program[:5]+varying_pair_high+guard_tail), 64)

        sdwa_source = [
            movv(7,21),              # v_mov_b32 v7, s21 (uniform root constant)
            0x360c0ef9, 0x06000607,  # v_and_b32 v6, v7, v7 SDWA (src0 BYTE_0, src1 and dst DWORD)
        ]
        assert_readfirstlane_broadcast(
            run('sdwa-uniform-source', program[:5]+sdwa_source+guard_tail), 64)

        # DPP cannot prove a uniform result even when both inputs are uniform.
        dpp_source = [movv(7,21), 0x360c0efa, 0xff00e407]
        assert_readfirstlane_broadcast(
            run('dpp-uniform-source', program[:5]+dpp_source+guard_tail), 64)

        partial_write = [
            0xbe96047e,  # s_mov_b64 s[22:23], exec (save EXEC)
            0x7da40085,  # v_cmpx_eq_u32 5, v0 (lane 5 only)
            0xbf880002,  # s_cbranch_execz to the saved EXEC restore
            0x7e0c0c15,  # v_cvt_f32_u32 v6, s21 (lane 5 only)
            0x7e240506,  # v_readfirstlane_b32 s18, v6 (inside the lane-skip block)
            0xbefe0416,  # s_mov_b64 exec, s[22:23] (restore EXEC at the branch target)
            0xbefe04c1,  # s_mov_b64 exec, -1 (enable all lanes)
        ]
        run('partial-exec-write', program[:5]+partial_write+reads_group[5:],
            'native compute +0x24: '+readfirstlane_error)
    print('mesh allocation, indexed outputs, group exchange and negative controls passed')


if __name__ == '__main__':
    main()
