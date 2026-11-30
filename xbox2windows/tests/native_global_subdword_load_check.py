"""Sub-DWORD GLOBAL loads through a root SRV or root UAV in the direct C++ compute path.

  native_global_subdword_load_check.py encodings
  native_global_subdword_load_check.py <compile_dxil> <native_store_replay> <sdk bin dir>

ADDR = SADDR + zext(VADDR) + sext(OFFSET[11:0]) (RDNA 2 ISA, FLAT/GLOBAL). The direct frontend admits
global_load_ubyte, global_load_sbyte, global_load_ushort and global_load_sshort in the saddr form, with a
scalar aligned SGPR pair as SADDR. A root SRV or a root UAV is read; glc, slc and dlc are accepted. The
immediate offset may be any signed 12-bit byte value for these widths, unlike the DWORD loads and stores,
which still refuse an unaligned immediate. _d16 loads, byte/short stores and atomics stay refused with the
existing "only DWORD loads and stores with a scalar address pair" substring.

The byte or halfword is extracted from the aligned DWORD at ADDR & ~3. A halfword at ADDR & 3 == 3
straddles two DWORDs: its low byte is byte 3 of the first DWORD and its high byte is byte 0 of the next
DWORD, which the lowering loads only when that lane is cross-DWORD; a lane whose wrap guard fails still
loads it, but the result is discarded by the guard select. The module shares one "nounwind"
rawBufferLoad declaration for the SRV (readonly) and UAV (plain) loads: DxilModule::invoke()
downgrades the readonly declaration instead of throwing "inconsistent DXIL declaration"
(see tests/dxil_module_invoke_check.py for both orders and the mismatch controls).
The 32-bit wrap guard covers the last byte (offset + width - 1): a negative offset reads 0 when VADDR is
below -offset, a positive last byte reads 0 when VADDR is above 2^32 - 1 - last_offset. The lower guard is
not observable in the readback on its own: a wrapped negative offset lies near 2^32, outside any view
below 4 GiB, and reads 0 either way, as for the DWORD loads. The upper guard is observable where the
wrapped address would land in the view, for example VADDR 0xfffffff4 with offset 16 wrapping to byte 4.

Words are built from the FLAT bit layout in tools/disasm_rdna2.py. `encodings` checks those words with the
disassembler. The dispatch needs shader model 6.6 with wave32 (native_store_replay returns 77 otherwise).

Two groups of 32 lanes. Lane id N = group * 32 + lane. The root SRV is filled by native_store_replay with
0x51aa0000 + dword index and is sized to 65 dwords by two scalar loads at bytes 252 and 256. The root UAV
u0 holds one 28-byte pattern region per lane at byte 32*N, written first with global_store_dword:

  bytes 0..3   0x00 0x7f 0x80 0xff
  bytes 4..7   0xff 0x80 0x7f 0x00
  bytes 8..11  0x00 0x00 0xff 0x7f   (halfwords 0x0000, 0x7fff)
  bytes 12..15 0x00 0x80 0xff 0xff   (halfwords 0x8000, 0xffff)
  bytes 16..19 0x80 0x7f 0x00 0x00
  bytes 20..23 0x80 0x7f 0x00 0xff
  bytes 24..27 0x7f 0x80 0xff 0x00

Each lane stores 29 results, one per case below, into the root UAV u1 at byte 128*N + 4*slot. Slots 29..31
stay at the 0x69696969 sentinel. The readback holds the pattern UAV window first, then the output window.
"""
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'tools'))

import disasm_rdna2 as D  # noqa: E402
from native_compute_clear_check import write_request
from native_dpp_mirror_check import vop2
from native_scalar_lds_check import scalar, sop1, vmove


SENTINEL = 0x69696969
GUARD = 8
VIEW_DWORDS = 2048
READBACK = VIEW_DWORDS + 2 * GUARD
ROOT_SIG = 'SRV(t0), UAV(u0), UAV(u1)'
# s[4:5] root SRV, s[6:7] root UAV, s[8:9] root UAV, s10 = TGID_X. Wave32, one wave per group.
SA = struct.pack('<7I', 0, 0, 0, 32 | 1 << 16, 1 | (1 << 20), 0, 0x80 | 10 << 1)
# s_load_dword s30, s[4:5], 0xfc / s_load_dword s30, s[4:5], 0x100: size the root SRV to 65 dwords.
SIZE_LOADS = [0xf4000782, 0xfa0000fc, 0xf4000782, 0xfa000100]
PATTERN = [0xff807f00, 0x007f80ff, 0x7fff0000, 0xffff8000, 0x00007f80, 0xff007f80, 0x00ff807f]
PATTERN_BYTES = list(b''.join(struct.pack('<I', word) for word in PATTERN))
# (opcode, address register, offset, saddr, glc, slc, dlc)
# Address registers: v1 = 4*N, v3 = 4*N + 1, v2 = 0xfffffff0 | 4*(lane & 3), v6 = 32*N,
# v7 = v2 - 1 (0xffffffef, 0xfffffff3, 0xfffffff7 or 0xfffffffb).
CASES = [
    (0x08, 1, 0, 4, 0, 0, 0),    # ubyte, SRV byte 0 of dword N
    (0x09, 1, 2, 4, 0, 0, 0),    # sbyte, SRV byte 2 (0xaa -> -86)
    (0x08, 1, 3, 4, 0, 0, 0),    # ubyte, SRV byte 3 (0x51)
    (0x0a, 1, 0, 4, 0, 0, 0),    # ushort, SRV low half (N)
    (0x0b, 1, 2, 4, 0, 0, 0),    # sshort, SRV high half (0x51aa)
    (0x0a, 3, 0, 4, 0, 0, 0),    # ushort, SRV at 4*N + 1 (0xaa00)
    (0x0b, 3, 0, 4, 0, 0, 0),    # sshort, SRV at 4*N + 1 (-22016)
    (0x0a, 1, 3, 4, 0, 0, 0),    # ushort, SRV cross-DWORD at 4*N + 3
    (0x0b, 1, 3, 4, 0, 0, 0),    # sshort, SRV cross-DWORD at 4*N + 3
    (0x08, 1, -1, 4, 0, 0, 0),   # ubyte, SRV at 4*N - 1 (0 for N == 0)
    (0x0a, 1, -1, 4, 0, 0, 0),   # ushort, SRV at 4*N - 1 (0 for N == 0)
    (0x08, 2, 16, 4, 1, 1, 1),   # ubyte, SRV wrap upper, glc slc dlc (0)
    (0x0a, 2, 16, 4, 0, 0, 0),   # ushort, SRV wrap upper (0)
    (0x0b, 1, -3, 4, 0, 0, 0),   # sshort, SRV at 4*N - 3 (0 for N == 0)
    (0x08, 6, 1, 6, 0, 0, 0),    # ubyte, UAV pattern byte 1 (0x7f)
    (0x09, 6, 2, 6, 0, 0, 0),    # sbyte, UAV pattern byte 2 (0x80 -> -128)
    (0x08, 6, 3, 6, 0, 0, 0),    # ubyte, UAV pattern byte 3 (0xff)
    (0x09, 6, 3, 6, 0, 0, 0),    # sbyte, UAV pattern byte 3 (0xff -> -1)
    (0x0a, 6, 0, 6, 0, 0, 0),    # ushort, UAV pattern halfword 0 (0x7f00)
    (0x0b, 6, 4, 6, 0, 0, 0),    # sshort, UAV pattern halfword at 4 (0x80ff)
    (0x0a, 6, 10, 6, 0, 0, 0),   # ushort, UAV pattern halfword at 10 (0x7fff)
    (0x0b, 6, 12, 6, 0, 0, 0),   # sshort, UAV pattern halfword at 12 (0x8000)
    (0x0a, 6, 14, 6, 0, 0, 0),   # ushort, UAV pattern halfword at 14 (0xffff)
    (0x0b, 6, 14, 6, 0, 0, 0),   # sshort, UAV pattern halfword at 14 (-1)
    (0x0a, 6, 3, 6, 0, 0, 0),    # ushort, UAV cross-DWORD at 3 (0xffff)
    (0x0a, 6, 19, 6, 0, 0, 0),   # ushort, UAV cross-DWORD at 19 (0x8000)
    (0x0b, 6, 23, 6, 0, 0, 0),   # sshort, UAV cross-DWORD at 23 (0x7fff)
    (0x08, 6, -1, 6, 0, 0, 0),   # ubyte, UAV at 32*N - 1 (0 for N == 0, 0x69 otherwise)
    (0x0a, 7, 16, 4, 0, 0, 0),   # ushort, SRV wrap upper at v7 + 16 (0; last_offset 17, not 16)
]
SRV_DWORDS = 65


def encode_global(op, vdst, addr, saddr, data=0, offset=0, glc=0, slc=0, dlc=0, lds=0, seg=2):
    w0 = (0xdc000000 | ((op & 0x7f) << 18) | ((slc & 1) << 17) | ((glc & 1) << 16)
          | ((seg & 3) << 14) | ((lds & 1) << 13) | ((dlc & 1) << 12) | (offset & 0xfff))
    w1 = ((vdst & 0xff) << 24) | ((saddr & 0x7f) << 16) | ((data & 0xff) << 8) | (addr & 0xff)
    return [w0, w1]


def prologue():
    code = SIZE_LOADS + [
        # s12 is the group*32 temporary: s9 would clobber the high half of s[8:9] (root UAV u1).
        scalar(0x1e, 12, 10, 128 + 5),  # s_lshl_b32 s12, s10, 5 (group * 32)
        vop2(0x25, 9, 12, 0),           # v_add_nc_u32 v9, s12, v0 (N)
        vop2(0x1a, 1, 128 + 2, 9),      # v_lshlrev_b32 v1, 2, v9 (4*N)
        vop2(0x1a, 8, 128 + 7, 9),      # v_lshlrev_b32 v8, 7, v9 (128*N, output base)
        vop2(0x1a, 6, 128 + 5, 9),      # v_lshlrev_b32 v6, 5, v9 (32*N, pattern base)
        vop2(0x25, 3, 128 + 1, 1),      # v_add_nc_u32 v3, 1, v1 (4*N + 1)
        vop2(0x1b, 2, 128 + 3, 0),      # v_and_b32 v2, 3, v0
        vop2(0x1a, 2, 128 + 2, 2),      # v_lshlrev_b32 v2, 2, v2
        vop2(0x1c, 2, 255, 2), 0xfffffff0,  # v_or_b32 v2, -16, v2
        vop2(0x25, 7, 193, 2),      # v_add_nc_u32 v7, -1, v2
    ]
    for k, word in enumerate(PATTERN):
        code += [vmove(20, 255), word, vop2(0x25, 21, 128 + 4 * k, 6)]
        code += encode_global(0x1c, 0, 21, 6, data=20)
    code.append(0xbf8c0070)  # s_waitcnt vmcnt(0) lgkmcnt(0)
    return code


def program():
    code = prologue()
    for slot, (op, addr, offset, saddr, glc, slc, dlc) in enumerate(CASES):
        code += encode_global(op, 20 + slot, addr, saddr, offset=offset, glc=glc, slc=slc, dlc=dlc)
    code.append(0xbf8c0070)  # s_waitcnt vmcnt(0) lgkmcnt(0)
    for slot, (_, _, _, _, _, _, _) in enumerate(CASES):
        code += encode_global(0x1c, 0, 8, 8, data=20 + slot, offset=4 * slot)
    code.append(0xbf810000)
    return code


def alias_program():
    code = SIZE_LOADS + [
        # s12 is the group*32 temporary: s9 would clobber the high half of s[8:9] (root UAV u1).
        scalar(0x1e, 12, 10, 128 + 5),
        vop2(0x25, 9, 12, 0),
        vop2(0x1a, 1, 128 + 2, 9),
        vop2(0x1a, 8, 128 + 7, 9),
        vop2(0x25, 10, 128, 1),         # v_add_nc_u32 v10, 0, v1 (alias copy)
        vop2(0x25, 11, 128, 1),         # v_add_nc_u32 v11, 0, v1
    ]
    code += encode_global(0x08, 10, 10, 4, offset=2)   # global_load_ubyte v10, v10, s[4:5] offset:2
    code += encode_global(0x0a, 11, 11, 4, offset=3)   # global_load_ushort v11, v11, s[4:5] offset:3
    code.append(0xbf8c0070)
    code += encode_global(0x1c, 0, 8, 8, data=10, offset=0)
    code += encode_global(0x1c, 0, 8, 8, data=11, offset=4)
    code.append(0xbf810000)
    return code


def extent_program(op, offset):
    return encode_global(op, 20, 1, 4, offset=offset) + [0xbf810000]


def reverse_program():
    # Compile-only: a root UAV load first, then a root SRV load. Before the DxilModule::invoke()
    # readonly widening, the second load threw "inconsistent DXIL declaration" because the two
    # loads declare the same rawBufferLoad intrinsic with different attributes.
    code = prologue()
    code += encode_global(0x0a, 20, 6, 6)  # global_load_ushort v20, v6, s[6:7]
    code += encode_global(0x08, 21, 1, 4)  # global_load_ubyte v21, v1, s[4:5]
    code.append(0xbf8c0070)  # s_waitcnt vmcnt(0) lgkmcnt(0)
    code.append(0xbf810000)
    return code


def srv_byte(addr):
    dword = addr // 4
    word = 0x51aa0000 + dword if 0 <= dword < SRV_DWORDS else 0
    return (word >> ((addr % 4) * 8)) & 0xff


def uav_byte(addr):
    if addr < 0:
        return 0
    region, at = divmod(addr, 32)
    if region >= 64:
        return 0
    return PATTERN_BYTES[at] if at < len(PATTERN_BYTES) else 0x69


def load_value(op, vaddr, offset, saddr):
    width = 1 if op in (0x08, 0x09) else 2
    signed = op in (0x09, 0x0b)
    if offset < 0 and vaddr < -offset:
        return 0
    last_offset = offset + width - 1
    if last_offset > 0 and vaddr > 0xffffffff - last_offset:
        return 0
    # The lowering adds in i32, so an address that passes the guard never wraps; masking here keeps
    # the model faithful for a guard that was dropped or narrowed, where the add does wrap.
    addr = (vaddr + offset) & 0xffffffff
    byte_at = srv_byte if saddr == 4 else uav_byte
    if width == 1:
        value = byte_at(addr)
        return value - 256 if signed and value >= 0x80 else value
    value = byte_at(addr) | (byte_at((addr + 1) & 0xffffffff) << 8)
    return value - 65536 if signed and value >= 0x8000 else value


def reference():
    pattern = [SENTINEL] * READBACK
    output = [SENTINEL] * READBACK
    for lane in range(64):
        for k, word in enumerate(PATTERN):
            pattern[GUARD + 8 * lane + k] = word
        for slot, (op, addr, offset, saddr, _, _, _) in enumerate(CASES):
            if addr == 1:
                vaddr = 4 * lane
            elif addr == 3:
                vaddr = 4 * lane + 1
            elif addr == 2:
                vaddr = 0xfffffff0 | 4 * (lane & 3)
            elif addr == 6:
                vaddr = 32 * lane
            elif addr == 7:
                vaddr = (0xfffffff0 | 4 * (lane & 3)) - 1
            else:
                raise AssertionError(addr)
            output[GUARD + 32 * lane + slot] = load_value(op, vaddr, offset, saddr) & 0xffffffff
    return pattern + output


def alias_reference():
    expected = [SENTINEL] * READBACK
    for lane in range(64):
        expected[GUARD + 32 * lane] = 0xaa
        addr = 4 * lane + 3
        expected[GUARD + 32 * lane + 1] = srv_byte(addr) | (srv_byte(addr + 1) << 8)
    return expected


def encodings():
    text = []
    blob = struct.pack('<' + 'I' * len(program()), *program())
    at = 0
    while at < len(blob):
        size, name, asm, _ = D.decode_instruction(blob, at)
        text.append(asm)
        at += size
    joined = '\n'.join(text)
    reverse = []
    blob = struct.pack('<' + 'I' * len(reverse_program()), *reverse_program())
    at = 0
    while at < len(blob):
        size, name, asm, _ = D.decode_instruction(blob, at)
        reverse.append(asm)
        at += size
    reverse_joined = '\n'.join(reverse)
    if 'global_load_ushort v20, v6, s[6:7]' not in reverse_joined:
        raise AssertionError('reverse program is missing the UAV load\n' + reverse_joined)
    if reverse_joined.index('global_load_ushort v20, v6, s[6:7]') > \
            reverse_joined.index('global_load_ubyte v21, v1, s[4:5]'):
        raise AssertionError('reverse program loads the SRV before the UAV\n' + reverse_joined)
    for needle in (
        's_load_dword s30, s[4:5], 0xfc',
        's_load_dword s30, s[4:5], 0x100',
        's_lshl_b32 s12, s10, 5',
        'v_add_nc_u32_e32 v9, s12, v0',
        'v_lshlrev_b32_e32 v1, 2, v9',
        'v_lshlrev_b32_e32 v6, 5, v9',
        'v_or_b32_e32 v2, 0xfffffff0, v2',
        'v_add_nc_u32_e32 v7, -1, v2',
        'global_store_dword v21, v20, s[6:7]',
        'global_load_ubyte v20, v1, s[4:5]',
        'global_load_sbyte v21, v1, s[4:5] offset:2',
        'global_load_ubyte v22, v1, s[4:5] offset:3',
        'global_load_ushort v23, v1, s[4:5]',
        'global_load_sshort v24, v1, s[4:5] offset:2',
        'global_load_ushort v25, v3, s[4:5]',
        'global_load_sshort v26, v3, s[4:5]',
        'global_load_ushort v27, v1, s[4:5] offset:3',
        'global_load_sshort v28, v1, s[4:5] offset:3',
        'global_load_ubyte v29, v1, s[4:5] offset:-1',
        'global_load_ushort v30, v1, s[4:5] offset:-1',
        'global_load_ubyte v31, v2, s[4:5] offset:16 glc slc dlc',
        'global_load_ushort v32, v2, s[4:5] offset:16',
        'global_load_sshort v33, v1, s[4:5] offset:-3',
        'global_load_ubyte v34, v6, s[6:7] offset:1',
        'global_load_sbyte v35, v6, s[6:7] offset:2',
        'global_load_ubyte v36, v6, s[6:7] offset:3',
        'global_load_sbyte v37, v6, s[6:7] offset:3',
        'global_load_ushort v38, v6, s[6:7]',
        'global_load_sshort v39, v6, s[6:7] offset:4',
        'global_load_ushort v40, v6, s[6:7] offset:10',
        'global_load_sshort v41, v6, s[6:7] offset:12',
        'global_load_ushort v42, v6, s[6:7] offset:14',
        'global_load_sshort v43, v6, s[6:7] offset:14',
        'global_load_ushort v44, v6, s[6:7] offset:3',
        'global_load_ushort v45, v6, s[6:7] offset:19',
        'global_load_sshort v46, v6, s[6:7] offset:23',
        'global_load_ubyte v47, v6, s[6:7] offset:-1',
        'global_load_ushort v48, v7, s[4:5] offset:16',
        'global_store_dword v8, v20, s[8:9]',
        'global_store_dword v8, v48, s[8:9] offset:112',
        's_waitcnt vmcnt(0) lgkmcnt(0)',
        's_endpgm',
    ):
        if needle not in joined:
            raise AssertionError(needle + '\n' + joined)
    negatives = {
        'global_store_byte v1, v10, s[4:5]': encode_global(0x18, 0, 1, 4, data=10),
        'global_store_short v1, v10, s[4:5]': encode_global(0x1a, 0, 1, 4, data=10),
        'global_load_ubyte_d16 v20, v1, s[4:5]': encode_global(0x20, 20, 1, 4),
        'global_load_short_d16 v20, v1, s[4:5]': encode_global(0x24, 20, 1, 4),
        'global_atomic_add v1, v10, s[4:5]': encode_global(0x32, 0, 1, 4, data=10),
        'global_load_dword v20, v1, s[4:5] offset:2': encode_global(0x0c, 20, 1, 4, offset=2),
        'global_load_ubyte v20, v1, s[4:5] offset:1': encode_global(0x08, 20, 1, 4, offset=1),
        'global_load_sbyte v20, v1, s[4:5] offset:-3': encode_global(0x09, 20, 1, 4, offset=-3),
        'global_load_ushort v20, v1, s[4:5] offset:-2048': encode_global(0x0a, 20, 1, 4, offset=-2048),
        'global_load_sshort v20, v1, s[4:5] offset:2047': encode_global(0x0b, 20, 1, 4, offset=2047),
        'global_load_ubyte v20, v[1:2], off': encode_global(0x08, 20, 1, 0x7d),
        'global_load_ubyte v20, v1, exec_hi': encode_global(0x08, 20, 1, 127),
        'global_load_ubyte v1, s[4:5] lds': encode_global(0x08, 20, 1, 4, lds=1),
        'flat_load_ubyte v20, v[1:2]': encode_global(0x08, 20, 1, 4, seg=0),
        'scratch_load_ubyte v20, off, s4': encode_global(0x08, 20, 1, 4, seg=1),
        'global_load_ushort v20, v2, s[4:5] offset:16 glc slc dlc':
            encode_global(0x0a, 20, 2, 4, offset=16, glc=1, slc=1, dlc=1),
    }
    for asm, words in negatives.items():
        blob = struct.pack('<2I', *words)
        got = D.decode_instruction(blob, 0)[2]
        if got != asm:
            raise AssertionError((asm, got))
    # The reference model must distinguish the wrap-guard cases: a dropped upper guard would read a
    # non-zero byte at the wrapped address, and a dropped lower guard would read the sentinel byte.
    assert load_value(0x08, 0xfffffff4, 16, 4) == 0
    assert load_value(0x0a, 0xfffffff4, 16, 4) == 0
    assert load_value(0x08, 0, -1, 4) == 0
    assert load_value(0x0a, 0xffffffff, 0, 4) == 0
    assert load_value(0x0a, 0xffffffff, -1, 4) == 0
    assert load_value(0x0a, 0, 3, 6) == 0xffff
    print('encodings: four sub-DWORD opcodes, all four byte alignments, cross-DWORD, odd and extreme '
          'offsets, policy bits, the pattern stores, the alias-free dispatch program, and the '
          'UAV-then-SRV reverse program')


def main(compiler, replay, sdk):
    encodings()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)

        def root_sig(text):
            source, binary = work / 'root.hlsl', work / 'root.bin'
            source.write_text('#define SIG "%s"' % text)
            subprocess.run([Path(sdk) / 'dxc.exe', '-T', 'rootsig_1_1', '-E', 'SIG', '-Fo', binary, source], check=True)
            return binary.read_bytes()

        root = root_sig(ROOT_SIG)

        def compile_words(code, sa=SA):
            marker = write_request(work, code, root, sa)
            return marker, subprocess.run([compiler, sdk, work / 'cache', 'gfx1013-direct-cs@0', marker,
                                           marker.with_suffix('.cso')], capture_output=True, text=True)

        negatives = [
            (encode_global(0x18, 0, 1, 4, data=10), 'only DWORD loads and stores with a scalar address pair'),
            (encode_global(0x1a, 0, 1, 4, data=10), 'only DWORD loads and stores with a scalar address pair'),
            (encode_global(0x20, 20, 1, 4), 'only DWORD loads and stores with a scalar address pair'),
            (encode_global(0x24, 20, 1, 4), 'only DWORD loads and stores with a scalar address pair'),
            (encode_global(0x32, 0, 1, 4, data=10), 'only DWORD loads and stores with a scalar address pair'),
            (encode_global(0x0c, 20, 1, 4, offset=2), 'global load at an unaligned immediate offset'),
            (encode_global(0x08, 20, 1, 0x7d), 'VGPR address pair is not a root buffer offset'),
            (encode_global(0x08, 20, 1, 127), 'scalar address is not an SGPR pair'),
            (encode_global(0x08, 20, 1, 4, lds=1), 'does not lower an LDS result'),
            (encode_global(0x08, 20, 1, 4, seg=0), 'flat or scratch memory is not a global root access'),
            (encode_global(0x08, 20, 1, 4, seg=1), 'flat or scratch memory is not a global root access'),
            (encode_global(0x08, 20, 1, 10), 'global load base is not a root buffer address'),
            ([sop1(3, 5, 128)] + encode_global(0x08, 20, 1, 4), 'advanced or mismatched root address'),
            ([scalar(0, 4, 4, 128 + 16)] + encode_global(0x08, 20, 1, 4), 'unbound numeric SGPR s4'),
        ]
        for code, message in negatives:
            _, run = compile_words(code + [0xbf810000])
            if run.returncode == 0 or message not in (run.stdout + run.stderr):
                raise AssertionError((message, run.returncode, run.stdout, run.stderr))
        _, policy = compile_words(encode_global(0x0a, 20, 1, 4, offset=16, glc=1, slc=1, dlc=1) + [0xbf810000])
        if policy.returncode != 0:
            raise AssertionError((policy.stdout, policy.stderr))
        print('refused: byte/short stores, _d16 loads, an atomic, a DWORD load at offset 2, saddr 125/127, '
              'lds, flat and scratch segments, a non-root base, a replaced high half and an advanced pointer; '
              'glc slc dlc accepted')

        _, extent = compile_words(extent_program(0x08, 2047))
        if extent.returncode != 0 or 't0 root=0 bytes=0 min_size=2048' not in extent.stdout:
            raise AssertionError((extent.stdout, extent.stderr))
        _, extent2 = compile_words(extent_program(0x0a, 2047))
        if extent2.returncode != 0 or 't0 root=0 bytes=0 min_size=2052' not in extent2.stdout:
            raise AssertionError((extent2.stdout, extent2.stderr))
        for op, offset, size in ((0x08, 1, 4), (0x0a, 3, 8)):
            _, span_run = compile_words(extent_program(op, offset))
            if span_run.returncode != 0 or f't0 root=0 bytes=0 min_size={size}' not in span_run.stdout:
                raise AssertionError((op, offset, span_run.stdout, span_run.stderr))
        print('extent: ubyte at offset 2047 sizes the view to 2048 bytes, ushort to 2052 bytes; '
              'ubyte at offset 1 to 4 bytes and ushort at offset 3 to 8 bytes')

        def replay_words(marker, dwords):
            dest = work / 'readback.bin'
            result = subprocess.run([replay, sdk, marker, work / 'cache', '0', dest, '--direct'],
                                    capture_output=True, text=True)
            if result.returncode == 77:
                print(result.stdout + result.stderr)
                sys.exit(77)
            if result.returncode != 0:
                raise AssertionError((result.stdout, result.stderr))
            return list(struct.unpack('<%dI' % dwords, dest.read_bytes()))

        marker, run = compile_words(program())
        if run.returncode != 0:
            raise AssertionError((run.stdout, run.stderr))
        for line in ('t0 root=0 bytes=0 min_size=260', 'u0 root=1 bytes=0 min_size=28',
                     'u1 root=2 bytes=0 min_size=116'):
            if line not in run.stdout:
                raise AssertionError((line, run.stdout, run.stderr))
        dump = subprocess.run([Path(sdk) / 'dxc.exe', '-dumpbin', marker.with_suffix('.cso')],
                              capture_output=True, text=True, check=True).stdout
        raw = dump.count('rawBufferLoad.i32(i32 139')
        upper = dump.count('icmp ule i32') + dump.count('icmp ult i32')
        lower = dump.count('icmp uge i32') + dump.count('icmp ugt i32')
        # The counts are module-wide: upper is 24 sub-DWORD load guards (last_offset > 0) plus 28
        # upper guards from the output global_store_dword instructions at offsets 4*slot
        # (slots 1..28, offsets 4..112); the slot-0 store has offset 0 and emits no guard.
        if (raw, upper, lower) != (50, 52, 4):
            raise AssertionError(('module counts', raw, upper, lower))
        # The ushort wrap guard covers the last byte (offset 16 + width 2 - 1 = 17): the bound is
        # 2^32 - 1 - 17, printed as i32 -18, or -17 if ule becomes ult. A last_offset of 16 would
        # print -17 (ule) / -16 (ult) instead and admit VADDR 0xffffffef.
        if not re.search(r'icmp ule i32 %\S+,\s+(?:i32\s+)?(?:-18|4294967278)\b'
                         r'|icmp ult i32 %\S+,\s+(?:i32\s+)?(?:-17|4294967279)\b', dump):
            raise AssertionError('ushort wrap guard does not cover the last byte')
        print('module: 50 raw buffer loads (29 sub-DWORD loads, 19 of them cross-DWORD second loads, '
              'plus 2 scalar size loads), 52 upper-bound wrap guards (24 sub-DWORD loads plus 28 '
              'nonzero-offset output stores) and 4 lower-bound wrap guards, with the '
              'ushort wrap bound at -18')
        actual = replay_words(marker, 2 * READBACK)
        expected = reference()
        diff = [(i, hex(a), hex(b)) for i, (a, b) in enumerate(zip(actual, expected, strict=True)) if a != b]
        if diff:
            raise AssertionError(diff[:12])
        print('sub-DWORD loads: 29 cases per lane matched, root SRV and root UAV, all four alignments, '
              'cross-DWORD, boundary bytes and halfwords, odd negative and positive offsets, and both '
              '32-bit wrap guards')

        alias_marker, alias_run = compile_words(alias_program())
        if alias_run.returncode != 0:
            raise AssertionError((alias_run.stdout, alias_run.stderr))
        alias_actual = replay_words(alias_marker, READBACK)
        alias_expected = alias_reference()
        diff = [(i, hex(a), hex(b)) for i, (a, b) in enumerate(zip(alias_actual, alias_expected, strict=True))
                if a != b]
        if diff:
            raise AssertionError(diff[:12])
        print('alias: vdst == vaddr for a byte load and a cross-DWORD halfword load matched')

        reverse_marker, reverse_run = compile_words(reverse_program())
        if reverse_run.returncode != 0:
            raise AssertionError((reverse_run.stdout, reverse_run.stderr))
        print('reverse: a UAV sub-DWORD load followed by an SRV sub-DWORD load compiles '
              '(single nounwind rawBufferLoad declaration)')


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] == 'encodings':
        encodings()
    else:
        main(*sys.argv[1:])
