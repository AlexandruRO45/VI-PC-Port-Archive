"""Direct compute s_andn2_wrexec_b64 and s_andn1_wrexec_b64 with VCC (#3224, #2935)."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from native_compute_clear_check import write_request
from native_dpp_mirror_check import vop2
from native_scalar_lds_check import scalar, sop1, vmove


ANDN1_WREXEC_B64, ANDN2_WREXEC_B64 = 0x39, 0x3A
MOV_B32, MOV_B64 = 3, 4
ZERO, ONE, NEG_ONE, M0, LITERAL = 128, 129, 193, 124, 255
VCC_LO, EXEC_LO, EXEC_HI = 106, 126, 127
MASK32 = (1 << 32) - 1
GUARD_WORDS, OUTPUT_WORDS = 8, 2064
GROUP_WORDS, PLANE_WORDS = 128, 256
PLANE_BYTES = PLANE_WORDS * 4
SENTINEL = 0x69696969
END = 0xBF810000
ACTIVE_SENTINEL = 0x11110000
SENTINEL_PAIR = (0xDEADBEEF, 0xCAFEBABE)
SRC_A = (0x80000084, 0xC0000021)
EXEC_A = (0x80000012, 0x40000009)


def op_kind(name):
    return name.split("_")[1]


def combine_bits(op, a, b, width=64):
    mask = (1 << width) - 1
    if op == "andn2":
        return a & (b ^ mask)
    if op == "andn1":
        return (a ^ mask) & b
    raise ValueError(op)


def set_pair(base, words):
    return [sop1(MOV_B32, base, LITERAL), words[0],
            sop1(MOV_B32, base + 1, LITERAL), words[1]]


def set_scc(value):
    # s_cmp_eq_u32 0, (0 for true, 1 for false)
    return 0xBF060080 | ((ZERO if value else ONE) << 8)


def store(vgpr, plane):
    return [0xE0701000 | (plane * PLANE_BYTES), 0x80080008 | (vgpr << 8)]


def request(work, root, wave_size, threads, words):
    z = 1 | (1 << 20 if wave_size == 32 else 0)
    sa = struct.pack("<7I", 0, 0, 0, threads | (1 << 16), z, 0, 0x8A)
    return write_request(work, words, root, sa)


def eval_case(name, src_pair, old_exec, *, swap=False, drop_not=False,
              stale_dst=False, invert_scc=False, stale_exec=False):
    op = op_kind(name)
    if swap:
        op = "andn1" if op == "andn2" else "andn2"
    src64 = src_pair[0] | (src_pair[1] << 32)
    old64 = old_exec[0] | (old_exec[1] << 32)
    if drop_not:
        new64 = src64 & old64
    else:
        new64 = combine_bits(op, src64, old64)
    new_exec = (new64 & MASK32, new64 >> 32)
    dst_val = old_exec if stale_dst else new_exec
    if stale_exec:
        new_exec = old_exec
    scc = int(new64 != 0)
    if invert_scc:
        scc = 1 - scc
    return new_exec, dst_val, scc


def program(case):
    _, name, opcode, dst_kind, src_kind, src_pair, old_exec = case
    new_exec, _, scc = eval_case(name, src_pair, old_exec)
    dst = VCC_LO if dst_kind == "vcc" else 24
    src_enc = VCC_LO if src_kind == "vcc" else 22
    # v8 = 512 * group.x + 4 * local.x; v1 = 0x11110000 + local.x
    prog = [
        sop1(MOV_B64, EXEC_LO, NEG_ONE),
        sop1(MOV_B32, 20, 4), sop1(MOV_B32, 21, ZERO),
        0xF408080A, 0xFA000020,          # s_load_dwordx4 s[32:35], s[20:21], 0x20
        scalar(0x1E, 7, 5, ZERO + 9),    # s_lshl_b32 s7, s5, 9
        vop2(0x1A, 8, ZERO + 2, 0),      # v_lshlrev_b32 v8, 2, v0
        vop2(0x25, 8, 7, 8),             # v_add_nc_u32 v8, s7, v8
        vop2(0x25, 1, LITERAL, 0), ACTIVE_SENTINEL,  # v_add_nc_u32 v1, ACTIVE_SENTINEL, v0
        0xBF8CC07F,                      # s_waitcnt lgkmcnt(0)
        sop1(MOV_B32, EXEC_LO, LITERAL), old_exec[0],
        sop1(MOV_B32, EXEC_HI, LITERAL), old_exec[1],
    ]
    # All of vcc_lo/vcc_hi (a, ah) and exec (bl, bh) are read before any
    # destination word is written, so in-place s_andn*_wrexec_b64 vcc, vcc
    # keeps its original input values.
    if src_kind == "vcc":
        prog += set_pair(VCC_LO, src_pair)
    else:
        prog += set_pair(22, src_pair)
    if dst_kind == "sgpr":
        prog += set_pair(24, SENTINEL_PAIR)
    elif src_kind == "sgpr":
        prog += set_pair(VCC_LO, SENTINEL_PAIR)
    prog += [
        set_scc(1 - scc),
        sop1(opcode, dst, src_enc),
        *store(1, 0),                    # plane 0: active lanes under new EXEC
        scalar(0x0A, 26, ONE, ZERO),     # s26 = SCC
        sop1(MOV_B64, 28, EXEC_LO),      # s[28:29] = new EXEC
        sop1(MOV_B64, EXEC_LO, NEG_ONE),
    ]
    for plane, reg in ((1, dst), (2, dst + 1), (3, 26)):
        prog += [vmove(2, reg), *store(2, plane)]
    # Advance v8 by 4096 so planes 4 and 5 stay within the 12-bit MUBUF offset field.
    prog += [0x4A1010FF, 0x1000]
    for plane, reg in ((0, 28), (1, 29)):
        prog += [vmove(2, reg), *store(2, plane)]
    prog.append(END)
    return prog, new_exec, scc


def cases():
    # (label, name, opcode, dst_kind, src_kind, src_pair, old_exec)
    return [
        ("andn2 sgpr src",  "s_andn2_wrexec_b64", ANDN2_WREXEC_B64, "sgpr", "sgpr", SRC_A, EXEC_A),
        ("andn1 sgpr src",  "s_andn1_wrexec_b64", ANDN1_WREXEC_B64, "sgpr", "sgpr", SRC_A, EXEC_A),
        ("andn2 vcc dst",   "s_andn2_wrexec_b64", ANDN2_WREXEC_B64, "vcc", "sgpr", SRC_A, EXEC_A),
        ("andn1 vcc dst",   "s_andn1_wrexec_b64", ANDN1_WREXEC_B64, "vcc", "sgpr", SRC_A, EXEC_A),
        ("andn2 vcc src",   "s_andn2_wrexec_b64", ANDN2_WREXEC_B64, "sgpr", "vcc", SRC_A, EXEC_A),
        ("andn1 vcc src",   "s_andn1_wrexec_b64", ANDN1_WREXEC_B64, "sgpr", "vcc", SRC_A, EXEC_A),
        ("andn2 vcc inplace", "s_andn2_wrexec_b64", ANDN2_WREXEC_B64, "vcc", "vcc", SRC_A, EXEC_A),
        ("andn1 vcc inplace", "s_andn1_wrexec_b64", ANDN1_WREXEC_B64, "vcc", "vcc", SRC_A, EXEC_A),
        ("andn2 zero",      "s_andn2_wrexec_b64", ANDN2_WREXEC_B64, "vcc", "sgpr", EXEC_A, EXEC_A),
        ("andn1 zero",      "s_andn1_wrexec_b64", ANDN1_WREXEC_B64, "sgpr", "vcc",
         (0xFFFFFFFF, 0xFFFFFFFF), EXEC_A),
        ("andn2 hi only",   "s_andn2_wrexec_b64", ANDN2_WREXEC_B64, "vcc", "sgpr",
         (0x80000012, 0x40000021), EXEC_A),
        ("andn1 hi only",   "s_andn1_wrexec_b64", ANDN1_WREXEC_B64, "sgpr", "vcc",
         (0x000000FF, 0x0000000F), (0x000000FF, 0x80000010)),
    ]


def full_reference(**mutant_flags):
    return [eval_case(name, src_pair, old_exec, **mutant_flags)
            for _, name, _, _, _, src_pair, old_exec in cases()]


def refused_programs():
    # Prime the SGPR source pair (and M0 where it is the source) so only the
    # invalid operand triggers refusal: the guard runs after the source word
    # is read, but an unbound source would refuse earlier in require_numeric.
    init = [sop1(MOV_B64, 22, NEG_ONE)]
    prime_m0 = [sop1(MOV_B32, M0, ZERO)]
    error = "unsupported wave64 scalar operation"
    return [
        (64, init + [sop1(ANDN2_WREXEC_B64, EXEC_LO, 22), END], error),
        (64, init + [sop1(ANDN1_WREXEC_B64, EXEC_LO, 22), END], error),
        (64, init + prime_m0 + [sop1(ANDN2_WREXEC_B64, 24, M0), END], error),
        (64, init + prime_m0 + [sop1(ANDN1_WREXEC_B64, 24, M0), END], error),
        (64, init + [sop1(ANDN2_WREXEC_B64, 25, 22), END], error),
        (64, init + [sop1(ANDN1_WREXEC_B64, 24, 23), END], error),
        (64, [sop1(ANDN2_WREXEC_B64, 24, ZERO), END], error),
        (64, [sop1(ANDN1_WREXEC_B64, VCC_LO, LITERAL), 0x0F0F0F0F, END], error),
        (32, init + [sop1(ANDN2_WREXEC_B64, 24, 22), END], error),
    ]


def controls(cli, sdk, work, root):
    # Compile both ops with a VCC destination, a VCC source, and in place
    # into VCC, and check the DXIL combines the source with old EXEC using
    # a complement (xor) and an and, then sets SCC from the merged result.
    for label in ("andn2 vcc dst", "andn1 vcc dst", "andn2 vcc src",
                  "andn1 vcc src", "andn2 vcc inplace", "andn1 vcc inplace"):
        case = next(c for c in cases() if c[0] == label)
        prog, _, _ = program(case)
        marker = request(work, root, 64, 64, prog)
        output = marker.with_suffix(f".{label.replace(' ', '-')}.cso")
        result = subprocess.run([cli, sdk, work / "cache", "gfx1013-direct-cs@0", marker, output],
                                capture_output=True, text=True)
        assert result.returncode == 0 and output.is_file(), (label, result.stdout, result.stderr)
        dump = subprocess.run([Path(sdk) / "dxc.exe", "-dumpbin", output],
                              capture_output=True, text=True, check=True).stdout
        for required in ("and i32", "xor i32", "icmp ne i32"):
            assert required in dump, (label, required, dump)

    for n, (wave_size, words, error) in enumerate(refused_programs()):
        marker = request(work, root, wave_size, wave_size, words)
        output = marker.with_suffix(f".refused{n}.cso")
        result = subprocess.run([cli, sdk, work / "cache", "gfx1013-direct-cs@0", marker, output],
                                capture_output=True, text=True)
        assert result.returncode != 0 and error in result.stderr, (n, error, result.stdout, result.stderr)
        assert not output.exists(), output

    baseline = full_reference()
    for label, flags in (
        ("swapped n1/n2", {"swap": True}),
        ("dropped complement", {"drop_not": True}),
        ("stale destination", {"stale_dst": True}),
        ("inverted SCC", {"invert_scc": True}),
        ("stale EXEC", {"stale_exec": True}),
    ):
        assert full_reference(**flags) != baseline, label

    print("compiled s_andn2_wrexec_b64 and s_andn1_wrexec_b64 with VCC destination, "
          "VCC source and in-place VCC; 9 invalid operand/mode forms refused; "
          "5 reference mutants differ")
    return 0


def hardware(replay, sdk, work, root):
    cache = work / "cache"
    for case in cases():
        label = case[0]
        prog, new_exec, scc = program(case)
        dst_val = new_exec  # WREXEC stores the new mask in the destination pair.
        marker = request(work, root, 64, 64, prog)
        out = work / f"{label.replace(' ', '-')}.bin"
        run = subprocess.run([replay, sdk, marker, cache, "0", out, "--direct"])
        if run.returncode == 77:
            return 77
        run.check_returncode()
        actual = list(struct.unpack(f"<{OUTPUT_WORDS}I", out.read_bytes()))
        expected = [SENTINEL] * OUTPUT_WORDS
        for group in range(2):
            for local in range(64):
                lane = local % 64
                pos = GUARD_WORDS + group * GROUP_WORDS + local
                if new_exec[lane // 32] & (1 << (lane % 32)):
                    expected[pos] = ACTIVE_SENTINEL | local
                expected[pos + 1 * PLANE_WORDS] = dst_val[0]
                expected[pos + 2 * PLANE_WORDS] = dst_val[1]
                expected[pos + 3 * PLANE_WORDS] = scc
                expected[pos + 4 * PLANE_WORDS] = new_exec[0]
                expected[pos + 5 * PLANE_WORDS] = new_exec[1]
        assert actual == expected, (label, [
            (i, hex(a), hex(b)) for i, (a, b) in enumerate(zip(actual, expected)) if a != b
        ][:10])
        print(f"{label}: VCC result, new EXEC, SCC and lane masking matched")
    return 0


def main(mode, tool, sdk):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        shader = work / "root.hlsl"
        shader.write_text('#define SIG "DescriptorTable(UAV(u0,numDescriptors=8))"')
        root = work / "root.bin"
        subprocess.run([Path(sdk) / "dxc.exe", "-T", "rootsig_1_1", "-E", "SIG",
                        "-Fo", root, shader], check=True)
        return {"controls": controls, "hardware": hardware}[mode](tool, sdk, work, root.read_bytes())


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
