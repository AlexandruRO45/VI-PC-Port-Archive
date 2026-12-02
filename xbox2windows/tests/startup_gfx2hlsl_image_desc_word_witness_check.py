"""Provenance of an image descriptor after a scalar write to one of its later words in tools/startup/gfx2hlsl.py.

usage: startup_gfx2hlsl_image_desc_word_witness_check.py

s_load_dwordx8 s[16:23] reads an eight-word image descriptor (T#) from a descriptor table; Stage records one symbol per
word, ('desc', ('table', 0), 0, i). Stage.descriptor() names the resource by the first word only, and image() binds that
resource without reading the other words back. An s_mov_b32 of an immediate goes through set_s, which replaces the
word's symbol with a constant but does not mark the descriptor in pipe.modified. So after
`s_mov_b32 s17, <literal>` (word 1: base high bits and format) or `s_mov_b32 s18, <literal>` (word 2: width and
height), an image_sample_lz or image_load through s[16:23] is still bound to the original table image, whose format
and size are no longer the ones the guest samples.

Correct behaviour: a refusal (at the scalar write or at the image instruction), or a binding that differs from the
one of the unmodified descriptor. The witnesses fail while the defect exists.

Controls (must pass today): the unmodified descriptor binds the table image for both instructions; a write to an SGPR
outside the descriptor changes nothing; a write to the first word is refused (descriptor() finds no descriptor there).

The instruction words are built here from the field layouts tools/disasm_rdna2.py decodes, and the decoded text of
every word is checked first:
  SMEM w0 [31:26] = 0b111101, [25:18] op (s_load_dwordx8 0x03), [16] glc, [14] dlc, [12:6] sdata, [5:0] sbase / 2;
       w1 [31:25] soffset (125 = none), [20:0] byte offset
  SOP1 [31:23] = 0b101111101, [22:16] sdst, [15:8] op (s_mov_b32 0x03), [7:0] ssrc0 (255: literal dword follows)
  MIMG w0 [31:26] = 0b111100, [24:18] opcode low 7 bits, [0] opcode bit 7, [11:8] dmask, [5:3] dim, [2:1] NSA
       w1 [7:0] vaddr, [15:8] vdata, [20:16] srsrc / 4, [25:21] ssamp / 4
       (image_load 0x00, image_sample_lz 0x27; dim 1 = 2D)
Synthetic words and symbols only.
"""
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
sys.path.insert(0, str(HERE.parent / 'tools' / 'startup'))
import gfx2hlsl as G  # noqa: E402

failures = []


def check(label, ok, detail=''):
    print('%s: %s' % (label, 'ok' if ok else 'MISMATCH'), flush=True)
    if not ok:
        failures.append(label)
        if detail:
            print('  %s' % (detail,))


def s_load(op, sdata, sbase, offset=0):
    w0 = 0xF4000000 | (op << 18) | ((sdata & 0x7F) << 6) | ((sbase // 2) & 0x3F)
    w1 = (125 << 25) | (offset & 0x1FFFFF)
    return struct.pack('<II', w0, w1)


def s_load_dwordx8(sdata, sbase, offset=0):
    return s_load(0x03, sdata, sbase, offset)


def s_load_dwordx4(sdata, sbase, offset=0):
    return s_load(0x02, sdata, sbase, offset)


def s_mov_b32_literal(sdst, literal):
    return struct.pack('<II', 0xBE800000 | ((sdst & 0x7F) << 16) | (0x03 << 8) | 255, literal)


def s_mov_b32_reg(sdst, ssrc0):
    return struct.pack('<I', 0xBE800000 | ((sdst & 0x7F) << 16) | (0x03 << 8) | (ssrc0 & 0xFF))


def s_and_b32_literal(sdst, ssrc0, literal):
    # SOP2 [31:30] = 0b10, [29:23] op (s_and_b32 0x0e), [22:16] sdst, [15:8] ssrc1 = 255 (literal), [7:0] ssrc0
    return struct.pack('<II', (0b10 << 30) | (0x0E << 23) | ((sdst & 0x7F) << 16) | (255 << 8) | (ssrc0 & 0xFF),
                       literal)


def mimg(op, *, dmask=0xF, dim=1, vaddr=0, vdata=4, srsrc=16, ssamp=24):
    w0 = (0b111100 << 26) | ((op & 0x7F) << 18) | ((op >> 7) & 1) | ((dmask & 0xF) << 8) | ((dim & 0x7) << 3)
    w1 = (vaddr & 0xFF) | ((vdata & 0xFF) << 8) | (((srsrc // 4) & 0x1F) << 16) | (((ssamp // 4) & 0x1F) << 21)
    return struct.pack('<II', w0, w1)


IMAGE_LOAD, IMAGE_SAMPLE_LZ = 0x00, 0x27
TABLE = ('table', 0)
BOUND = (TABLE, 0)          # descriptor() key of the T# at byte 0 of table 0
LOAD = (s_load_dwordx8(16, 2), 's_load_dwordx8 s[16:23], s[2:3], 0x0')
LOAD_OTHER = (s_load_dwordx8(40, 2, 0x20), 's_load_dwordx8 s[40:47], s[2:3], 0x20')   # the next T# of the table
SPLIT_LOW = (s_load_dwordx4(16, 2), 's_load_dwordx4 s[16:19], s[2:3], 0x0')
SPLIT_HIGH = (s_load_dwordx4(20, 2, 0x10), 's_load_dwordx4 s[20:23], s[2:3], 0x10')
CONSUMERS = {
    'image_sample_lz': (mimg(IMAGE_SAMPLE_LZ),
                        'image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27] dmask:0xf dim:SQ_RSRC_IMG_2D',
                        'r0.SampleLevel('),
    'image_load': (mimg(IMAGE_LOAD), 'image_load v[4:7], v[0:1], s[16:23] dmask:0xf dim:SQ_RSRC_IMG_2D', 'r0.Load('),
}
FORMAT_WORD = 0x12345678    # an arbitrary word 1 (base address high bits, format)
SIZE_WORD = 0x001FF0FF      # an arbitrary word 2 (width - 1 = 255, height - 1 = 511)


class Pipeline:
    """Just enough pipeline state for a descriptor-table load and an image access."""

    def __init__(self):
        self.resources, self.notes, self.modified, self.other_modified = {}, set(), set(), set()
        self.lod_unvalidated = set()
        self.uses_sampler_heap = False
        self.sampler_heap = False

    def resource(self, key, kind):
        entry = self.resources.setdefault(key, dict(index=len(self.resources), kind=kind))
        return 'r%d' % entry['index']

    def sampler(self, key, comparison=False, lod_limits=False):
        return 'smp%d' % (1 if comparison else 0)

    def ud(self, source):
        return 0


class Stage(G.Stage):
    """A pixel Stage with a descriptor-table pointer in s[2:3] and a constant sampler in s[24:27]."""

    def __init__(self):
        self.lines, self.sym = [], {}
        self.used_s, self.used_v, self.uniform_v = set(), set(), set()
        self.masks = set()
        self.exec_known = True
        self.exports = {}
        self.pipe = Pipeline()
        self.kind = 'ps'
        self.blocks = []
        self.sym[2] = ('ptr', TABLE)
        self.sym[3] = ('ptrhi', TABLE)
        for i in range(4):
            self.sym[24 + i] = ('const', 0)


def run(parts):
    """Translate each word in order: (decoded texts, stage, None) or (texts, stage, (instruction, Unsupported))."""
    code = b''.join(w for w, _ in parts)
    decoded = G.decode(code)
    texts = [asm for _o, _n, _name, asm in decoded]
    stage = Stage()
    for off, _n, name, asm in decoded:
        stage.pc = off
        try:
            stage.one(name, asm)
        except G.Unsupported as error:
            return texts, stage, (name, error)
    return texts, stage, None


def decodes(label, parts, texts):
    want = [t for _, t in parts]
    check('%s: words decode as built' % label, texts == want, texts)
    return texts == want


def main():
    for consumer, (code, text, call) in CONSUMERS.items():
        # Control: the unmodified descriptor binds the table image.
        parts = [LOAD, (code, text)]
        texts, stage, refusal = run(parts)
        if decodes('control: %s, unmodified descriptor' % consumer, parts, texts):
            check('control: %s, unmodified descriptor translates' % consumer, refusal is None, refusal)
            check('control: %s, unmodified descriptor binds the table image' % consumer,
                  list(stage.pipe.resources) == [BOUND] and any(call in line for line in stage.lines),
                  (stage.pipe.resources, stage.lines))

        # Control: a write to an SGPR outside the descriptor changes nothing.
        parts = [LOAD, (s_mov_b32_literal(30, FORMAT_WORD), 's_mov_b32 s30, 0x%x' % FORMAT_WORD), (code, text)]
        texts, stage, refusal = run(parts)
        if decodes('control: %s, write outside the descriptor' % consumer, parts, texts):
            check('control: %s, write outside the descriptor still binds the table image' % consumer,
                  refusal is None and list(stage.pipe.resources) == [BOUND], (refusal, stage.pipe.resources))

        # Control: a write to the first word leaves no descriptor to name: refused today.
        parts = [LOAD, (s_mov_b32_literal(16, FORMAT_WORD), 's_mov_b32 s16, 0x%x' % FORMAT_WORD), (code, text)]
        texts, stage, refusal = run(parts)
        if decodes('control: %s, first word rewritten' % consumer, parts, texts):
            check('control: %s, first word rewritten is refused' % consumer,
                  refusal is not None and refusal[0] in ('s_mov_b32', consumer), (refusal, stage.pipe.resources))

        # Witness: the table pointer copied over word 0 of the loaded T#, words 1-7 still loaded. descriptor() would name
        # the operand by the pointer, ((table, 0), None); the mixed operand must be refused.
        parts = [LOAD, (s_mov_b32_reg(16, 2), 's_mov_b32 s16, s2'), (code, text)]
        texts, stage, refusal = run(parts)
        if decodes('%s after s_mov_b32 of the table pointer into word 0' % consumer, parts, texts):
            check('%s after s_mov_b32 of the table pointer into word 0 is refused' % consumer,
                  refusal is not None and refusal[0] in ('s_mov_b32', consumer)
                  and (refusal[0] == 's_mov_b32' or 'mixes a pointer in word 0' in str(refusal[1])),
                  (refusal, stage.pipe.resources))

        # Control: the same pointer operand with no descriptor loaded in its range is accepted as before, named by
        # the pointer.
        parts = [(s_mov_b32_reg(16, 2), 's_mov_b32 s16, s2'), (code, text)]
        texts, stage, refusal = run(parts)
        if decodes('control: %s, untouched pointer operand' % consumer, parts, texts):
            check('control: %s, untouched pointer operand binds the pointer table' % consumer,
                  refusal is None and list(stage.pipe.resources) == [(TABLE, None)], (refusal, stage.pipe.resources))

        # Control: a T# loaded in two halves by two s_load_dwordx4 (words 0-3, then 4-7 at +16 bytes) still binds.
        parts = [SPLIT_LOW, SPLIT_HIGH, (code, text)]
        texts, stage, refusal = run(parts)
        if decodes('control: %s, descriptor loaded in two halves' % consumer, parts, texts):
            check('control: %s, descriptor loaded in two halves binds the table image' % consumer,
                  refusal is None and list(stage.pipe.resources) == [BOUND], (refusal, stage.pipe.resources))

        # Witnesses: a later word rewritten, the first word intact. Each is refused at the write or the access, or
        # bound to something other than the unmodified table image.
        witnesses = [('s_mov_b32 into %s' % what,
                      [LOAD, (s_mov_b32_literal(reg, value), 's_mov_b32 s%d, 0x%x' % (reg, value))])
                     for reg, value, what in ((17, FORMAT_WORD, 'word 1 (format)'), (18, SIZE_WORD, 'word 2 (size)'))]
        witnesses += [
            ('s_and_b32 of a word of another descriptor into word 2',
             [LOAD, LOAD_OTHER, (s_and_b32_literal(18, 40, 0xFFFF), 's_and_b32 s18, s40, 0xffff')]),
            ('s_mov_b32 of a pointer into word 1',
             [LOAD, (s_mov_b32_reg(17, 2), 's_mov_b32 s17, s2')]),
            ('s_mov_b32 of descriptor-derived data (descnum) into word 1',
             [LOAD, LOAD_OTHER, (s_and_b32_literal(30, 40, 0xFFFF), 's_and_b32 s30, s40, 0xffff'),
              (s_mov_b32_reg(17, 30), 's_mov_b32 s17, s30')]),
            ('in-place s_and_b32 of word 2',
             [LOAD, (s_and_b32_literal(18, 18, 0xFFFF), 's_and_b32 s18, s18, 0xffff')]),
        ]
        for what, prefix in witnesses:
            parts = prefix + [(code, text)]
            texts, stage, refusal = run(parts)
            label = '%s after %s' % (consumer, what)
            if not decodes(label, parts, texts):
                continue
            if refusal is not None:
                check('%s: refused at the write or the access (%s: %s)' % (label, refusal[0], refusal[1]),
                      refusal[0] in ('s_mov_b32', 's_and_b32', consumer), refusal)
                continue
            check('%s: is refused or not bound to the unmodified table image' % label,
                  list(stage.pipe.resources) != [BOUND], (stage.pipe.resources, stage.lines))

    if failures:
        print('FAILED: %d check(s)' % len(failures))
        for label in failures:
            print('  ' + label)
        return 1
    print('image descriptor word witness: a rewritten later word is refused or changes the binding')
    return 0


if __name__ == '__main__':
    sys.exit(main())
