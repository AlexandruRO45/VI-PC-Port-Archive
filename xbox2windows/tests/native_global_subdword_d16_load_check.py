"""Sub-DWORD D16 GLOBAL loads through a root SRV or root UAV in the direct C++ compute path.

  native_global_subdword_d16_load_check.py encodings
  native_global_subdword_d16_load_check.py <compile_dxil> <native_store_replay> <sdk bin dir>

Exercises the six GFX10 D16 sub-DWORD GLOBAL loads in the saddr form:
  0x20 global_load_ubyte_d16     0x21 global_load_ubyte_d16_hi
  0x22 global_load_sbyte_d16     0x23 global_load_sbyte_d16_hi
  0x24 global_load_short_d16     0x25 global_load_short_d16_hi

Each instruction loads 1 byte (zero- or sign-extended to 16 bits) or 1 halfword into either the low
16 bits (`_d16`) or high 16 bits (`_d16_hi`) of `v_dst`, preserving the untouched 16-bit half of
`v_dst`. When the 32-bit address wrap guard triggers, the target 16-bit half becomes 0 while the
untouched half stays preserved. Cross-DWORD halfwords (`ADDR & 3 == 3`), chained low+high loads into
the same VGPR, self-aliasing (`v_dst == v_addr`), and both root SRV and root UAV bases are verified
on hardware against an independent CPU model.
"""
from pathlib import Path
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
from native_global_subdword_load_check import (
    GUARD,
    PATTERN,
    PATTERN_BYTES,
    READBACK,
    ROOT_SIG,
    SA,
    SENTINEL,
    SRV_DWORDS,
    VIEW_DWORDS,
    encode_global,
    prologue,
)
from native_scalar_lds_check import scalar, vmove

# (opcode, address register, offset, saddr, glc, slc, dlc)
CASES = [
    (0x20, 1, 0, 4, 0, 0, 0),    # ubyte_d16, SRV byte 0 of dword N
    (0x20, 1, 2, 4, 0, 0, 0),    # ubyte_d16, SRV byte 2 (0xaa)
    (0x20, 6, 3, 6, 0, 0, 0),    # ubyte_d16, UAV byte 3 (0xff)
    (0x20, 2, 16, 4, 1, 1, 1),   # ubyte_d16, SRV upper wrap (low=0, high preserved), glc slc dlc
    (0x20, 1, -1, 4, 0, 0, 0),   # ubyte_d16, SRV lower wrap (N==0 -> low=0, high preserved)
    (0x21, 1, 2, 4, 0, 0, 0),    # ubyte_d16_hi, SRV byte 2 (0xaa)
    (0x21, 6, 2, 6, 0, 0, 0),    # ubyte_d16_hi, UAV byte 2 (0x80)
    (0x21, 2, 16, 4, 0, 0, 0),   # ubyte_d16_hi, SRV upper wrap (high=0, low preserved)
    (0x22, 1, 2, 4, 0, 0, 0),    # sbyte_d16, SRV byte 2 (0xaa -> 0xffaa, high preserved)
    (0x22, 6, 1, 6, 0, 0, 0),    # sbyte_d16, UAV byte 1 (0x7f -> 0x007f)
    (0x22, 6, 2, 6, 0, 0, 0),    # sbyte_d16, UAV byte 2 (0x80 -> 0xff80)
    (0x22, 6, 3, 6, 0, 0, 0),    # sbyte_d16, UAV byte 3 (0xff -> 0xffff)
    (0x23, 1, 2, 4, 0, 0, 0),    # sbyte_d16_hi, SRV byte 2 (0xaa -> 0xffaa in high, low preserved)
    (0x23, 6, 1, 6, 0, 0, 0),    # sbyte_d16_hi, UAV byte 1 (0x7f -> 0x007f in high)
    (0x23, 6, 2, 6, 0, 0, 0),    # sbyte_d16_hi, UAV byte 2 (0x80 -> 0xff80 in high)
    (0x23, 6, 3, 6, 0, 0, 0),    # sbyte_d16_hi, UAV byte 3 (0xff -> 0xffff in high)
    (0x24, 1, 0, 4, 0, 0, 0),    # short_d16, SRV aligned
    (0x24, 3, 0, 4, 0, 0, 0),    # short_d16, SRV unaligned 4*N + 1
    (0x24, 1, 3, 4, 0, 0, 0),    # short_d16, SRV cross-DWORD 4*N + 3
    (0x24, 6, 3, 6, 0, 0, 0),    # short_d16, UAV cross-DWORD at 3 (0xffff)
    (0x24, 6, 19, 6, 0, 0, 0),   # short_d16, UAV cross-DWORD at 19 (0x8000)
    (0x24, 7, 16, 4, 0, 0, 0),   # short_d16, SRV upper wrap at v7 + 16 (low=0, high preserved)
    (0x25, 1, 2, 4, 0, 0, 0),    # short_d16_hi, SRV aligned high half
    (0x25, 1, 3, 4, 0, 0, 0),    # short_d16_hi, SRV cross-DWORD 4*N + 3
    (0x25, 6, 23, 6, 0, 0, 0),   # short_d16_hi, UAV cross-DWORD at 23 (0x7fff)
    (0x25, 7, 16, 4, 0, 0, 0),   # short_d16_hi, SRV upper wrap at v7 + 16 (high=0, low preserved)
]
# Extra slots after CASES:
# slot 26: chained ubyte_d16 (low) + sbyte_d16_hi (high) into the same VGPR
# slot 27: self-aliasing short_d16_hi v10, v10, s[4:5] offset:3 (v10 starts as 4*N)
TOTAL_SLOTS = len(CASES) + 2


def init_sentinel(slot):
    """Distinct non-zero low and high 16-bit halves per slot."""
    hi = (0xabcd ^ ((slot * 0x0137) & 0xffff)) & 0xffff
    lo = (0x1357 ^ ((slot * 0x0251) & 0xffff)) & 0xffff
    return (hi << 16) | lo


def srv_byte(index):
    if index < 0 or index >= SRV_DWORDS * 4:
        return 0
    return ((0x51aa0000 + (index >> 2)) >> (8 * (index & 3))) & 0xff


def uav_byte(index):
    if index < 0 or index >= VIEW_DWORDS * 4:
        return 0
    within = index & 31
    return PATTERN_BYTES[within] if within < len(PATTERN_BYTES) else (SENTINEL >> (8 * (within & 3))) & 0xff


def d16_load_value(op, vaddr, offset, saddr, old_dst):
    width = 2 if op in (0x24, 0x25) else 1
    sign_extend = op in (0x22, 0x23)
    hi = (op & 1) != 0
    eff = vaddr + offset
    if eff < 0 or eff + width > (1 << 32):
        half = 0
    else:
        reader = srv_byte if saddr == 4 else uav_byte
        if width == 1:
            b = reader(eff)
            half = (b - 256 if sign_extend and b >= 128 else b) & 0xffff
        else:
            half = reader(eff) | (reader(eff + 1) << 8)
    if hi:
        return (old_dst & 0x0000ffff) | (half << 16)
    return (old_dst & 0xffff0000) | half


def program():
    code = prologue()
    for slot, (op, addr, offset, saddr, glc, slc, dlc) in enumerate(CASES):
        code += [vmove(20 + slot, 255), init_sentinel(slot)]
        code += encode_global(op, 20 + slot, addr, saddr, offset=offset, glc=glc, slc=slc, dlc=dlc)
    # Slot 26: chain ubyte_d16 (low) then sbyte_d16_hi (high) into v50.
    code += [vmove(50, 255), init_sentinel(len(CASES))]
    code += encode_global(0x20, 50, 1, 4, offset=0)
    code.append(0xbf8c0070)  # s_waitcnt vmcnt(0) lgkmcnt(0)
    code += encode_global(0x23, 50, 6, 6, offset=2)
    # Slot 27: self-aliasing vdst == vaddr (v10 starts as 4*N, low half preserved, high half = cross-DWORD at 4*N + 3).
    code += [vmove(10, 256 + 1)]
    code += encode_global(0x25, 10, 10, 4, offset=3)
    code.append(0xbf8c0070)  # s_waitcnt vmcnt(0) lgkmcnt(0)
    for slot in range(len(CASES)):
        code += encode_global(0x1c, 0, 8, 8, data=20 + slot, offset=4 * slot)
    code += encode_global(0x1c, 0, 8, 8, data=50, offset=4 * len(CASES))
    code += encode_global(0x1c, 0, 8, 8, data=10, offset=4 * (len(CASES) + 1))
    code.append(0xbf810000)
    return code


def reference():
    u0 = [SENTINEL] * VIEW_DWORDS
    u1 = [SENTINEL] * VIEW_DWORDS
    for group in range(2):
        for lane in range(32):
            n = group * 32 + lane
            u0[8 * n:8 * n + len(PATTERN)] = PATTERN
            v2 = 0xfffffff0 | (4 * (lane & 3))
            addrs = {1: 4 * n, 2: v2, 3: 4 * n + 1, 6: 32 * n, 7: v2 - 1}
            for slot, (op, addr, offset, saddr, _, _, _) in enumerate(CASES):
                u1[32 * n + slot] = d16_load_value(op, addrs[addr], offset, saddr, init_sentinel(slot))
            chained = d16_load_value(0x20, addrs[1], 0, 4, init_sentinel(len(CASES)))
            chained = d16_load_value(0x23, addrs[6], 2, 6, chained)
            u1[32 * n + len(CASES)] = chained
            u1[32 * n + len(CASES) + 1] = d16_load_value(0x25, addrs[1], 3, 4, addrs[1])
    return [SENTINEL] * GUARD + u0 + [SENTINEL] * GUARD + [SENTINEL] * GUARD + u1 + [SENTINEL] * GUARD


def encodings():
    blob = struct.pack('<%dI' % len(program()), *program())
    lines = []
    pos = 0
    while pos < len(blob):
        size, _, text, _ = D.decode_instruction(blob, pos)
        lines.append(text)
        pos += size
    joined = '\n'.join(lines)
    for needle in (
        'global_load_ubyte_d16 v20, v1, s[4:5]',
        'global_load_ubyte_d16 v23, v2, s[4:5] offset:16 glc slc dlc',
        'global_load_ubyte_d16_hi v25, v1, s[4:5] offset:2',
        'global_load_sbyte_d16 v28, v1, s[4:5] offset:2',
        'global_load_sbyte_d16_hi v32, v1, s[4:5] offset:2',
        'global_load_short_d16 v36, v1, s[4:5]',
        'global_load_short_d16 v38, v1, s[4:5] offset:3',
        'global_load_short_d16_hi v42, v1, s[4:5] offset:2',
        'global_load_short_d16_hi v10, v10, s[4:5] offset:3',
    ):
        if needle not in joined:
            raise AssertionError(needle + '\n' + joined)
    # Reference model invariants: wrap guard zeroes ONLY the target half, preserving the untouched half.
    assert d16_load_value(0x20, 0xfffffff4, 16, 4, 0xabcd1234) == 0xabcd0000
    assert d16_load_value(0x21, 0xfffffff4, 16, 4, 0xabcd1234) == 0x00001234
    assert d16_load_value(0x24, 0xffffffef, 16, 4, 0xabcd1234) == 0xabcd0000
    assert d16_load_value(0x25, 0xffffffef, 16, 4, 0xabcd1234) == 0x00001234
    # Signed byte sign-extension fills only the target 16-bit half.
    assert d16_load_value(0x22, 0, 2, 6, 0x12345678) == 0x1234ff80
    assert d16_load_value(0x23, 0, 2, 6, 0x12345678) == 0xff805678
    print('encodings: all six global_load_*_d16 opcodes, chaining, self-aliasing, and model invariants verified')


def main(compiler, replay, sdk):
    encodings()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        source, binary = work / 'root.hlsl', work / 'root.bin'
        source.write_text('#define SIG "%s"' % ROOT_SIG)
        subprocess.run([Path(sdk) / 'dxc.exe', '-T', 'rootsig_1_1', '-E', 'SIG', '-Fo', binary, source], check=True)
        root = binary.read_bytes()

        marker = write_request(work, program(), root, SA)
        compiled = subprocess.run([compiler, sdk, work / 'cache', 'gfx1013-direct-cs@0', marker,
                                   marker.with_suffix('.cso')], capture_output=True, text=True)
        if compiled.returncode != 0:
            raise AssertionError((compiled.stdout, compiled.stderr))

        dest = work / 'readback.bin'
        result = subprocess.run([replay, sdk, marker, work / 'cache', '0', dest, '--direct'],
                                capture_output=True, text=True)
        if result.returncode == 77:
            print(result.stdout + result.stderr)
            sys.exit(77)
        if result.returncode != 0:
            raise AssertionError((result.stdout, result.stderr))
        actual = list(struct.unpack('<%dI' % (2 * READBACK), dest.read_bytes()))
        expected = reference()
        diff = [(i, hex(a), hex(b)) for i, (a, b) in enumerate(zip(actual, expected, strict=True)) if a != b]
        if diff:
            raise AssertionError(diff[:12])
        print(f'global_load_*_d16: {TOTAL_SLOTS} cases per lane across 64 lanes matched (all 6 opcodes, '
              f'preserved halves, cross-DWORD, wrap guards, chaining, and vdst==vaddr)')


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] == 'encodings':
        encodings()
    else:
        main(*sys.argv[1:])
