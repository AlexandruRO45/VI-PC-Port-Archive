"""Source-built mesh SAVEEXEC schedules, restore tails and refusal controls."""

from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from native_direct_mesh_check import TRIANGLE_LAYOUT, triangle


SAVE = [
    0x7D080015,  # v_cmp_gt_i32 vcc, s21, v0
    0x87987E6A,  # s_and_b64 s[24:25], vcc, exec
    0xBE962418,  # s_and_saveexec_b64 s[22:23], s[24:25]
]
UNIFORM_MASK = [
    0xBF088014,  # s_cmp_gt_u32 s20, 0
    0x859C80C1,  # s_cselect_b64 s[28:29], -1, 0
]
AND_VCC = 0x87EA1C7E  # s_and_b64 vcc, exec, s[28:29]
AND_TMP = 0x879E7E1C  # s_and_b64 s[30:31], s[28:29], exec
WAIT = 0xBF8C3F70       # s_waitcnt vmcnt(0) lgkmcnt(0)
CLAUSE = 0xBFA10000     # s_clause 0
NOP = 0xBF800000        # s_nop 0
MOV_V1_3 = 0x7E020283  # v_mov_b32 v1, 3
MOV_V1_7 = 0x7E020287  # v_mov_b32 v1, 7
RESTORE = 0xBEFE0416   # s_mov_b64 exec, s[22:23]
OR_RESTORE = 0x88FE167E  # s_or_b64 exec, exec, s[22:23]
SSA = r'%[\w.]+'


def region(then, *, otherwise=None, tail=(), restore=RESTORE):
    body = [*SAVE, 0xBF880000 | len(then), *then]
    if otherwise is not None:
        body.extend([0x8AFE7E16, 0xBF880000 | len(otherwise), *otherwise])
    return [*body, *tail, restore]


def main():
    compiler, sdk = map(Path, sys.argv[1:])
    base = triangle()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = root / 'fixture.m57'
        raw.with_suffix('.mslayout').write_text(TRIANGLE_LAYOUT + '\nconstants 20 0 2')
        signature = root / 'fixture.hlsl'
        signature.write_text('#define RS "RootConstants(num32BitConstants=2,b0)"')
        subprocess.run([sdk / 'dxc.exe', '-T', 'rootsig_1_1', '-E', 'RS',
                        '-Fo', raw.with_suffix('.root'), signature], check=True)

        def run(name, body, error=None):
            wrapped = [0x7DA40081, 0xBF880000 | len(body), *body, 0xBEFE04C1]
            words = [*base[:7], *wrapped, *base[7:]]
            raw.write_bytes(struct.pack(f'<{len(words)}I', *words))
            out = root / f'{name}.dxil'
            result = subprocess.run([compiler, sdk, root / 'cache', 'gfx1013-raw-ms', raw, out],
                                    capture_output=True, text=True)
            if error:
                assert result.returncode and error in result.stderr and not out.exists(), (name, result.stderr)
                return ''
            assert result.returncode == 0, (name, result.stdout, result.stderr)
            text = subprocess.check_output([sdk / 'dxc.exe', '-dumpbin', out], text=True)
            assert 'storeVertexOutput' in text, (name, text)
            return text

        # The schedule must execute before either edge. The fallthrough alone writes 7.
        # For VCC, s_or_b32 overwrites SCC and its SGPR. Both branch edges must retain that SGPR.
        mov_v1_s32 = 0x7E020220
        salu = 0x88208214  # s_or_b32 s32, s20, 2
        for jump, pred in ((0xBF860000, 'eq'), (0xBF870000, 'ne')):
            text = run(f'scheduled-vcc-{pred}', region([
                *UNIFORM_MASK, AND_VCC, WAIT, CLAUSE, NOP, salu, mov_v1_s32, jump | 1, MOV_V1_7,
                0x85218985, 0x7E040221,  # s_cselect_b32 s33, 5, 9; v_mov_b32 v2, s33
            ]))
            mask = re.search(rf'(?P<bit>{SSA}) = select i1 {SSA}, i32 1, i32 0', text)
            assert mask, text
            dispatch = re.search(rf'(?P<take>{SSA}) = icmp {pred} i32 {re.escape(mask["bit"])}, 0\n'
                                 rf'\s*br i1 (?P=take), label %(?P<edge>mesh_edge\d+), label %mesh_fall\d+', text)
            assert dispatch, text
            before = text[:dispatch.start()]
            scalar = re.search(rf'({SSA}) = or i32 {SSA}, 2', before)
            assert scalar, text
            moved = re.search(rf'({SSA}) = select i1 {SSA}, i32 {re.escape(scalar[1])}, i32 {SSA}', before)
            assert moved and re.search(rf'phi i32 \[ {re.escape(moved[1])}, %{dispatch["edge"]} \]', text), text
            scc = re.search(rf'({SSA}) = icmp ne i32 {re.escape(scalar[1])}, 0\n'
                            rf'\s*({SSA}) = zext i1 \1 to i32', before)
            assert scc and re.search(rf'({SSA}) = icmp ne i32 {re.escape(scc[2])}, 0\n'
                                     r'\s*'+SSA+r' = select i1 \1, i32 5, i32 9', text[dispatch.end():]), text

        for dest, test in (('vcc', AND_VCC), ('sgpr', AND_TMP)):
            for jump, pred in ((0xBF840000, 'eq'), (0xBF850000, 'ne')):
                for schedule in ([], [WAIT, CLAUSE, NOP, MOV_V1_3]):
                    text = run(f'{dest}-scc-{pred}-{len(schedule)}', region([
                        *UNIFORM_MASK, MOV_V1_3, test, *schedule, jump | 1, MOV_V1_7,
                    ], otherwise=[MOV_V1_3]))
                    assert re.search(rf'({SSA}) = icmp {pred} i32 {SSA}, 0\n'
                                     r'\s*br i1 \1, label %mesh_edge\d+, label %mesh_fall\d+', text), text

        text = run('then-uniform-scalar-compare', region([
            MOV_V1_3, UNIFORM_MASK[0], 0xBF840001, MOV_V1_7,
        ], otherwise=[MOV_V1_3]))
        assert re.search(rf'({SSA}) = icmp ugt i32 {SSA}, 0\n'
                         rf'\s*({SSA}) = zext i1 \1 to i32\n'
                         rf'\s*({SSA}) = icmp eq i32 \2, 0\n'
                         r'\s*br i1 \3, label %mesh_edge\d+, label %mesh_fall\d+', text), text
        run('then-unproven-scalar-compare', region([
            *UNIFORM_MASK, 0xBEA00383, AND_VCC, 0xBF870001, 0xBEA00387,  # s32 joins 3 and 7
            0xBF088020, 0xBF840001, MOV_V1_7,  # compare s32 with 0
        ], otherwise=[MOV_V1_3]), 'mesh SAVEEXEC SCC branch requires wave-uniform compare inputs')
        run('then-backward-scc', region([UNIFORM_MASK[0], 0xBF84FFFE, MOV_V1_7]),
            'mesh SAVEEXEC then arm branches out of the arm')

        for name, test, schedule, jump in (
            ('compare-clobbers-vcc', AND_VCC, [0x7D080015], 0xBF870000),
            ('move-clobbers-vcc', AND_VCC, [0xBEEA0480], 0xBF870000),
            ('add-clobbers-scc', AND_VCC, [0x80208114], 0xBF850000),
            ('write-mask-source', AND_VCC, [0xBE9D0381], 0xBF870000),
            ('exec-read-in-schedule', AND_VCC, [0x7E02027E], 0xBF870000),
            ('exec-write-in-schedule', AND_VCC, [0xBEFE04C1], 0xBF870000),
            ('memory-side-effect-in-schedule', AND_VCC, [0xD8340008, 0x500], 0xBF870000),
            ('branch-in-schedule', AND_VCC, [0xBF820000], 0xBF870000),
        ):
            run(name, region([*UNIFORM_MASK, test, *schedule, jump | 1, MOV_V1_7]),
                'mesh SAVEEXEC VCC test requires a VCC or SCC branch with an independent schedule')

        run('enter-schedule', region([*UNIFORM_MASK, 0xBF820001, AND_VCC, WAIT, 0xBF870001, MOV_V1_7]),
            'mesh scalar branch enters a SAVEEXEC VCC test')
        lane_mask = [0xD484001C, 0x00020014]  # v_cmp_gt_i32 s[28:29], s20, v0
        for test, jump in ((AND_VCC, 0xBF870001), (AND_TMP, 0xBF850001)):
            run(f'nonuniform-{test:x}', region([*lane_mask, test, WAIT, jump, MOV_V1_7]),
                'mesh SAVEEXEC VCC branch requires a wave-uniform mask')
        run('temporary-is-saved-exec', region([*UNIFORM_MASK, 0x87967E1C, 0xBF850001, MOV_V1_7]),
            'mesh SAVEEXEC then arm overwrites the saved EXEC')
        run('temporary-is-live', region([*UNIFORM_MASK, AND_TMP, 0xBF850001, MOV_V1_7, 0x7E02021E]),
            'unbound numeric SGPR s30')

        # Common scalar tail defines an SGPR after the lane join, before either restore form.
        for name, otherwise, restore in (('if', None, RESTORE), ('else', [WAIT, NOP, MOV_V1_3], OR_RESTORE)):
            text = run(f'{name}-restore-tail', [
                *region([MOV_V1_7], otherwise=otherwise, tail=[WAIT, CLAUSE, NOP, salu], restore=restore),
                mov_v1_s32,
            ])
            assert re.search(r'mesh_join\d+:.*?or i32 .*?, 2', text, re.S), text
        run('tail-clobbers-saved-exec', region([MOV_V1_7], tail=[0xBE960380]),
            'mesh SAVEEXEC restore lacks its reaching parent EXEC')
        run('tail-reads-then-scalar', region([0xBEA00381, MOV_V1_7], tail=[0x80208220]),
            'unbound numeric SGPR s32')
        run('arm-scalar-leaks', [*region([0xBEA00381, MOV_V1_7]), mov_v1_s32],
            'unbound numeric SGPR s32')
        for name, word in (('exec-read', 0xBE9E047E), ('exec-write', 0xBEFE04C1)):
            run(name, region([word, MOV_V1_7]), 'mesh SAVEEXEC then arm depends on EXEC')
        run('wave-side-effect', region([0xBF8A0000, MOV_V1_7]),
            'mesh SAVEEXEC then arm has a wave or memory side effect')

        # The new EXEC copies expose only the proven mask data. The CNDMASK reads its lane bit,
        # including when the wave's two numeric mask words are unknown.
        cndmask = [0xD5010001, 131 | (130 << 9) | (30 << 18)]  # v_cndmask_b32_e64 v1, 3, 2, s[30:31]
        for name, mask in (('and', [*UNIFORM_MASK, AND_TMP]),
                           ('select', [0xBF088014, 0x859E807E])):  # s_cselect_b64 s[30:31], exec, 0
            text = run(f'arm-exec-{name}', region([*mask, *cndmask]))
            assert re.search(r'select i1 .*?, i32 2, i32 3', text), text

        mix = [0xCC200001, 242 | (242 << 9) | (242 << 18)]  # v_fma_mix_f32 v1, 1.0, 1.0, 1.0
        text = run('else-mix', region([MOV_V1_7], otherwise=[WAIT, CLAUSE, NOP, *mix]))
        assert re.search(r'mesh_else\d+:.*?call float @dx.op.tertiary.f32\(i32 46,', text, re.S), text
        mix[1] = (mix[1] & ~511) | 32  # The inverse arm may run after the then arm writes s32.
        run('else-mix-reads-then-scalar', region([0xBEA00381, MOV_V1_7], otherwise=mix),
            'mesh SAVEEXEC else arm reads a scalar the then arm writes')
    print('mesh SAVEEXEC schedules, arm masks and restore tails passed DXIL and refusal checks')


if __name__ == '__main__':
    main()
