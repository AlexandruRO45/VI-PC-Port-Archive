"""SCC of a 64-bit scalar logic op on plain numeric SGPR pairs in tools/startup/gfx2hlsl.py.

usage: startup_gfx2hlsl_salu64_scc_witness_check.py

S_AND_B64 computes D = S0 & S1 on 64 bits and sets SCC = (D != 0). Stage.scalar() names each pair by its low register
and treats every _b64 form as a lane-mask op (is_mask = pair or ...): the low word is cut to bit 0, the high word of
the destination is written as 0, and SCC is read from the cut low word only. On numeric pairs whose low words are 0 and
whose high words are 1 the guest result is 0x1_00000000, so SCC = 1, while the lowering gives SCC = 0.

Each witness program sets the pairs with s_mov_b32 (lo = 0, hi = 1), runs the 64-bit logic op, then
s_cbranch_scc0 / s_cbranch_scc1 into two arms that write different constants to s20 (the fall-through arm writes 1,
the taken arm 2). The whole program is translated by Stage (pixel stage), and the emitted blocks are run in order by
the integer evaluator of startup_gfx2hlsl_bit_alu_check.py. Correct behaviour: either a refusal by the 64-bit op or by
the branch that reads its SCC, or a translation that takes the arm that SCC = 1 selects. The witnesses fail while the
defect exists.

Witnesses: s_and_b64 of two s_mov_b32 pairs; the same with the second pair copied by s_mov_b64; s_and_b64 of a pair
with the inline -1 (sign-extended to 64 bits).

Controls (must pass today): the same programs with s_and_b32 on the high words (SCC = 1) and on the low words
(SCC = 0) translate and take the right arm, which proves the harness and the block evaluator; and a real lane mask
(v_cmp into vcc_lo, then s_and_b64 s[10:11], vcc, exec) still lowers as a mask op (the lane's bit).

The instruction words are built here from the field layouts tools/disasm_rdna2.py decodes, and the decoded text of
every word is checked first:
  SOP1 [31:23] = 0b101111101, [22:16] sdst, [15:8] op, [7:0] ssrc0 (s_mov_b32 0x03, s_mov_b64 0x04)
  SOP2 [31:30] = 0b10, [29:23] op, [22:16] sdst, [15:8] ssrc1, [7:0] ssrc0 (s_and_b32 0x0e, s_and_b64 0x0f)
  SOPP [31:23] = 0b101111111, [22:16] op, [15:0] simm16; branch target = PC + 4 + 4 * simm16
       (s_endpgm 0x01, s_cbranch_scc0 0x04, s_cbranch_scc1 0x05)
  VOPC [31:25] = 0b0111110, [24:17] op, [16:9] vsrc1, [8:0] src0 (v_cmp_eq_u32 0xc2)
Synthetic words only.
"""
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
sys.path.insert(0, str(HERE.parent / 'tools' / 'startup'))
sys.path.insert(0, str(HERE))
import gfx2hlsl as G  # noqa: E402
from startup_gfx2hlsl_bit_alu_check import Expr  # noqa: E402

failures = []


def check(label, ok, detail=''):
    print('%s: %s' % (label, 'ok' if ok else 'MISMATCH'), flush=True)
    if not ok:
        failures.append(label)
        if detail:
            print('  %s' % (detail,))


def word(value):
    return struct.pack('<I', value)


def sop1(op, sdst, ssrc0):
    return word(0xBE800000 | ((sdst & 0x7F) << 16) | ((op & 0xFF) << 8) | (ssrc0 & 0xFF))


def sop2(op, sdst, ssrc0, ssrc1):
    return word((0b10 << 30) | ((op & 0x7F) << 23) | ((sdst & 0x7F) << 16) | ((ssrc1 & 0xFF) << 8) | (ssrc0 & 0xFF))


def sopp(op, simm=0):
    return word(0xBF800000 | ((op & 0x7F) << 16) | (simm & 0xFFFF))


def vopc(op, src0, vsrc1):
    return word(0x7C000000 | ((op & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | (src0 & 0x1FF))


MOV_B32, MOV_B64 = 0x03, 0x04
AND_B32, AND_B64 = 0x0E, 0x0F
ENDPGM, CBRANCH_SCC0, CBRANCH_SCC1 = 0x01, 0x04, 0x05
CMP_EQ_U32 = 0xC2
INLINE_0, INLINE_1, INLINE_2, INLINE_M1 = 128, 129, 130, 193
VCC_LO, EXEC_LO = 106, 126
FALL, TAKEN = 1, 2          # the constant each arm writes to s20
SCC_UNSET = 2               # not a value SCC can take

PAIRS = [  # s[4:5] = 0x1_00000000, s[6:7] = 0x1_00000000
    (sop1(MOV_B32, 4, INLINE_0), 's_mov_b32 s4, 0'),
    (sop1(MOV_B32, 5, INLINE_1), 's_mov_b32 s5, 1'),
    (sop1(MOV_B32, 6, INLINE_0), 's_mov_b32 s6, 0'),
    (sop1(MOV_B32, 7, INLINE_1), 's_mov_b32 s7, 1'),
]
FIRST_PAIR = PAIRS[:2]


def program(prefix, branch_op):
    """prefix; s_cbranch_sccX over the fall-through arm; two arms that write FALL / TAKEN to s20 and end."""
    branch_name = {CBRANCH_SCC0: 's_cbranch_scc0', CBRANCH_SCC1: 's_cbranch_scc1'}[branch_op]
    at = 4 * len(prefix)
    target = at + 4 + 4 * 2
    body = list(prefix) + [
        (sopp(branch_op, 2), '%s label_0x%x' % (branch_name, target)),
        (sop1(MOV_B32, 20, INLINE_0 + FALL), 's_mov_b32 s20, %d' % FALL),
        (sopp(ENDPGM), 's_endpgm'),
        (sop1(MOV_B32, 20, INLINE_0 + TAKEN), 's_mov_b32 s20, %d' % TAKEN),
        (sopp(ENDPGM), 's_endpgm'),
    ]
    return b''.join(w for w, _ in body), [text for _, text in body]


class Pipe:
    """Just enough pipeline state for Stage(): no root parameters, no resources."""
    sampler_heap = False
    root = {'params': [], 'flags': 0}

    def __init__(self):
        self.resources, self.notes = {}, set()
        self.modified, self.other_modified = set(), set()

    def ud(self, source):
        return 0


def decoded_text(code):
    return [asm for _off, _n, _name, asm in G.decode(code)]


def run_blocks(stage):
    """Run the emitted blocks of a translated stage: (env, None) or (env, problem)."""
    order = [off for off, _lines, _term in stage.blocks]
    blocks = {off: (lines, term) for off, lines, term in stage.blocks}
    env = {'scc': SCC_UNSET, 'exec': 1, 'vcc': 0}
    off = order[0] if order else None
    for _ in range(64):
        if off not in blocks:
            return env, 'no block at +0x%s' % (off,)
        lines, term = blocks[off]
        for line in lines:
            m = re.fullmatch(r'(\w+) = (.*);', line)
            if not m:
                return env, 'unmodelled line %r' % line
            try:
                env[m.group(1)] = Expr(m.group(2)).run(env)[0]
            except (AssertionError, KeyError) as error:
                return env, 'cannot evaluate %r: %r' % (line, error)
        following = order[order.index(off) + 1] if order.index(off) + 1 < len(order) else None
        if term is None:
            if following is None:
                return env, None
            off = following
        elif term[0] == 'end':
            return env, None
        elif term[0] == 'jump':
            off = term[1]
        elif term[0] == 'branch':
            if re.search(r'\bscc\b', term[1]) and env['scc'] == SCC_UNSET:
                return env, 'branch %r reads an SCC no line wrote' % (term[1],)
            try:
                taken = Expr(term[1]).run(env)[0]
            except (AssertionError, KeyError) as error:
                return env, 'cannot evaluate branch %r: %r' % (term[1], error)
            off = term[2] if taken else following
        else:
            return env, 'unknown terminator %r' % (term,)
    return env, 'no s_endpgm reached'


def translate(code):
    """(stage, None) or (None, Unsupported)."""
    try:
        return G.Stage(Pipe(), 'ps', code), None
    except G.Unsupported as error:
        return None, error


def expected_arm(branch_op, scc):
    return TAKEN if (scc == 1) == (branch_op == CBRANCH_SCC1) else FALL


SCC_REFUSERS = ('s_and_b64', 's_mov_b64', 's_cbranch_scc0', 's_cbranch_scc1')


def witness(label, prefix, scc, high=None):
    """The guest takes the arm that SCC selects. Accept a refusal at the 64-bit op or the SCC branch."""
    for branch_op in (CBRANCH_SCC0, CBRANCH_SCC1):
        code, texts = program(prefix, branch_op)
        name = '%s, %s' % (label, texts[len(prefix)].split()[0])
        got = decoded_text(code)
        check('%s: words decode as built' % name, got == texts, got)
        if got != texts:
            continue
        stage, refusal = translate(code)
        if refusal is not None:
            where = getattr(refusal, 'instruction', None)
            check('%s: refused at the 64-bit op or the SCC reader (%s: %s)' % (name, where, refusal),
                  where in SCC_REFUSERS or 'scc' in str(refusal).lower(), refusal)
            continue
        env, problem = run_blocks(stage)
        lines = [line for _off, block, _term in stage.blocks for line in block]
        if problem:
            check('%s: emitted blocks run' % name, False, '%s; %s' % (problem, lines))
            continue
        want = expected_arm(branch_op, scc)
        check('%s: the arm of SCC = %d is taken (s20 = %d)' % (name, scc, want), env.get('s20') == want,
              'got s20 = %s, scc = %s; %s' % (env.get('s20'), env.get('scc'), lines))
        if high is not None and 's%d' % high[0] in env:
            check('%s: high word s%d of the result is 0x%x' % (name, high[0], high[1]), env['s%d' % high[0]] == high[1],
                  'got 0x%x; %s' % (env['s%d' % high[0]], lines))


def harness_control(label, prefix, scc):
    """A 32-bit form the translator models exactly today: it must translate and take the right arm."""
    for branch_op in (CBRANCH_SCC0, CBRANCH_SCC1):
        code, texts = program(prefix, branch_op)
        name = 'control: %s, %s' % (label, texts[len(prefix)].split()[0])
        got = decoded_text(code)
        check('%s: words decode as built' % name, got == texts, got)
        stage, refusal = translate(code)
        if refusal is not None:
            check('%s: translates' % name, False, '%s at %s' % (refusal, getattr(refusal, 'instruction', None)))
            continue
        env, problem = run_blocks(stage)
        lines = [line for _off, block, _term in stage.blocks for line in block]
        if problem:
            check('%s: emitted blocks run' % name, False, '%s; %s' % (problem, lines))
            continue
        want = expected_arm(branch_op, scc)
        check('%s: the arm of SCC = %d is taken (s20 = %d)' % (name, scc, want), env.get('s20') == want,
              'got s20 = %s, scc = %s; %s' % (env.get('s20'), env.get('scc'), lines))


def lane_mask_control():
    """A real lane mask: v_cmp into vcc_lo, then s_and_b64 s[10:11], vcc, exec keeps the mask lowering (lane bit)."""
    words = [(vopc(CMP_EQ_U32, INLINE_0, 0), 'v_cmp_eq_u32_e32 vcc_lo, 0, v0'),
             (sop2(AND_B64, 10, VCC_LO, EXEC_LO), 's_and_b64 s[10:11], vcc, exec')]
    code = b''.join(w for w, _ in words)
    got = decoded_text(code)
    check('control: lane mask: words decode as built', got == [t for _, t in words], got)
    stage = G.Stage(Pipe(), 'ps', sopp(ENDPGM))
    stage.lines = []
    try:
        for off, _n, name, asm in G.decode(code):
            stage.pc = off
            stage.one(name, asm)
    except G.Unsupported as error:
        check('control: lane mask: s_and_b64 of vcc and exec translates', False, error)
        return
    low = [line for line in stage.lines if line.startswith('s10 = ')]
    check('control: lane mask: s10 is the lane bit of vcc & exec',
          len(low) == 1 and re.search(r'\bvcc\b', low[0]) and re.search(r'\bexec\b', low[0])
          and low[0].endswith('& 1;'), stage.lines)
    check('control: lane mask: s10 stays a lane mask', 10 in stage.masks, stage.masks)
    check('control: lane mask: SCC is written', any(line.startswith('scc = ') for line in stage.lines), stage.lines)
    env = {'vcc': 1, 'exec': 1, 'scc': SCC_UNSET}
    for line in stage.lines:
        m = re.fullmatch(r'(\w+) = (.*);', line)
        if m and m.group(1) in ('s10', 's11', 'scc'):
            env[m.group(1)] = Expr(m.group(2)).run(env)[0]
    check('control: lane mask: an active lane with its compare bit set gives s10 = 1, SCC = 1',
          env.get('s10') == 1 and env.get('scc') == 1, env)


def main():
    and64 = (sop2(AND_B64, 10, 4, 6), 's_and_b64 s[10:11], s[4:5], s[6:7]')
    witness('s_and_b64 of two numeric pairs (lo 0, hi 1)', PAIRS + [and64], scc=1, high=(11, 1))
    witness('s_and_b64 after an s_mov_b64 copy of a numeric pair',
            FIRST_PAIR + [(sop1(MOV_B64, 6, 4), 's_mov_b64 s[6:7], s[4:5]'), and64], scc=1, high=(11, 1))
    witness('s_and_b64 of a numeric pair and inline -1',
            FIRST_PAIR + [(sop2(AND_B64, 10, 4, INLINE_M1), 's_and_b64 s[10:11], s[4:5], -1')], scc=1, high=(11, 1))

    harness_control('s_and_b32 of the high words (1 & 1)', PAIRS + [(sop2(AND_B32, 10, 5, 7), 's_and_b32 s10, s5, s7')],
                    scc=1)
    harness_control('s_and_b32 of the low words (0 & 0)', PAIRS + [(sop2(AND_B32, 10, 4, 6), 's_and_b32 s10, s4, s6')],
                    scc=0)
    lane_mask_control()

    if failures:
        print('FAILED: %d check(s)' % len(failures))
        for label in failures:
            print('  ' + label)
        return 1
    print('salu64 scc witness: every 64-bit logic op on numeric pairs is refused or sets SCC from all 64 bits')
    return 0


if __name__ == '__main__':
    sys.exit(main())
