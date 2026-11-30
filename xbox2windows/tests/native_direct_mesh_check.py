"""Source-built mesh ISA, direct DXIL validation and fail-closed controls."""
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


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
        layout.write_text('mesh1 128 3 1 2 128 64')
        def compile_mesh(name, words):
            raw.write_bytes(struct.pack('<%dI' % len(words), *words))
            out = root / (name + '.dxil')
            result = subprocess.run([compiler, sdk, root/'cache', 'gfx1013-raw-ms', raw, out],
                                    capture_output=True, text=True)
            return result, out

        def run(name, words, expected=None):
            result, out = compile_mesh(name, words)
            if expected is not None:
                assert result.returncode and expected in result.stderr and not out.exists(), (result.stdout,result.stderr)
                return ''
            assert result.returncode == 0, result.stderr
            return subprocess.check_output([sdk/'dxc.exe','-dumpbin',out], text=True)

        program = triangle()
        text = run('triangle',program)
        for marker in ('MeshOutputTopology=triangle','setMeshOutputCounts(i32 168, i32 3, i32 1)',
                       'storeVertexOutput.f32','emitIndices','flattenedThreadIdInGroup'):
            assert marker in text, marker
        # VOP3 0x16a, destination v1, sources v0 and a literal.
        mul_hi = [0xd56a0001, 0x0001ff00, 0x80010001]
        text = run('v-mul-hi-u32', program[:5] + program[6:7] + mul_hi + program[7:])
        assert 'mul i32' in text
        assert_position_x(text, r'add i32')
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
        rs.write_text('#define RS "RootConstants(num32BitConstants=1,b0),DescriptorTable(SRV(t0))"')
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

        vcc_refusal = 'mesh VCC branch lacks a proven guest whole-wave mask'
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
        layout.write_text('mesh1 128 3 1 2 128 64\nconstants 21 0 1\nresource_heap 23')
        run('unknown-heap-view',typed+exported,'selected GPU slot')
        with layout.open('a') as meta:
            meta.write('\nvalidate_uint_heap_reads')
        text=run('typed-heap',typed+exported)
        for marker in ('createHandleFromHeap', 'bufferLoad.i32', 'i32 261'):
            assert marker in text, marker
        overwritten = typed[:7] + [0xbea10380] + typed[7:]
        run('overwritten-heap-word',overwritten+exported,'overwritten mesh heap descriptor')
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
        run('too-many-primitives',overflow+allocate+program[3:],'exceeds declared range')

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
            'mesh VCC branch lacks a proven guest whole-wave mask')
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
        varying_reciprocal = reciprocal.copy()
        varying_reciprocal[0] = 0x7e0c0d00  # v_cvt_f32_u32 v6, v0 (lane index saturated at 32)
        readfirstlane_error = 'unsupported mesh instruction or EXEC state: v_readfirstlane_b32'
        run('varying-udiv',program[:5]+varying_reciprocal+refine+tail,readfirstlane_error)
        overwrite = [0x7e0c0300]  # v_mov_b32 v6, v0
        run('overwritten-udiv',program[:5]+reciprocal+overwrite+refine+tail,readfirstlane_error)

        guard_tail = refine[:1] + reads_group[5:]  # Read v6 into s18 and export it.
        varying_accumulator = [
            0x7e0c0d00,  # v_cvt_f32_u32 v6, v0 (lane-varying accumulator)
            movv(7,242),  # v_mov_b32 v7, 1.0
            0x560c0ef2,  # v_fmac_f32 v6, 1.0, v7 (also reads old v6)
        ]
        run('varying-accumulator', program[:5]+varying_accumulator+guard_tail,
            'native compute +0x20: '+readfirstlane_error)

        varying_pair_high = [
            movv(8,128),             # v_mov_b32 v8, 0 (uniform low word)
            movv(9,256),             # v_mov_b32 v9, v0 (lane-varying high word)
            0xd7000006, 0x000210a0,  # v_lshrrev_b64 v[6:7], 32, v[8:9]
        ]
        run('varying-pair-high', program[:5]+varying_pair_high+guard_tail,
            'native compute +0x24: '+readfirstlane_error)

        sdwa_source = [
            movv(7,21),              # v_mov_b32 v7, s21 (uniform root constant)
            0x360c0ef9, 0x06000607,  # v_and_b32 v6, v7, v7 SDWA (src0 BYTE_0, src1 and dst DWORD)
        ]
        run('sdwa-uniform-source', program[:5]+sdwa_source+guard_tail,
            'native compute +0x20: '+readfirstlane_error)

        # DPP cannot prove a uniform result even when both inputs are uniform.
        dpp_source = [movv(7,21), 0x360c0efa, 0xff00e407]
        run('dpp-uniform-source', program[:5]+dpp_source+guard_tail,
            'native compute +0x20: '+readfirstlane_error)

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
