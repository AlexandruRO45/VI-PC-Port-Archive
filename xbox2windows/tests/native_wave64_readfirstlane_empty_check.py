"""v_readfirstlane_b32 under an empty EXEC in a split-halves guest wave64 of the direct compute path.

Usage: native_wave64_readfirstlane_empty_check.py controls|hardware|warp COMPILE_DXIL NATIVE_STORE_REPLAY DXC_DIR

RDNA returns lane 0 of the wave for v_readfirstlane_b32 when EXEC is 0. A guest wave64 that runs as split
halves (two host wave32s exchanging words through group memory) must return guest lane 0, not lane 32 of
the upper half. The program runs with 64 threads (one guest wave, split halves) and with 128 threads under
the packed slot-67 state, where the branch and the lane read make a virtual-wave group whose waves each
run as split halves. Only the last guest wave of the group takes the branch.
"""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from native_compute_clear_check import write_request


SENTINEL = 0x69696969
GUARD = 8
OUTPUT_WORDS = 2048 + 2 * GUARD
GROUPS = 2           # native_store_replay dispatches two groups
GROUP_WORDS = 512    # s_lshl_b32 s7, s5, 11: each group stores at a 2048-byte offset
THREAD_WORDS = 4     # v_lshlrev_b32 v8, 4, v0: each thread stores at a 16-byte offset
REFUSAL = "multi-wave64 exchange requires converged group control flow"

# RSRC2: 5 user SGPRs (s4 = UAV table), TGID x in s5, TG_SIZE in s6.
RSRC2 = (5 << 1) | 0x80 | 0x400
# Slot-67 dwords 0 and 1 that select the packed state (see native_wave_virtual_derivative_check.py).
PACKED = (0x4005CF00, 0x6C090102)

# Assembled with LLVM 15.0.7: clang -cc1as -triple amdgcn-amd-amdhsa -target-cpu gfx1013
# -target-feature +wavefrontsize64.
PROGRAM = (
    0xBE940304,              # s_mov_b32 s20, s4
    0xBE950380,              # s_mov_b32 s21, 0
    0xF408080A, 0xFA000020,  # s_load_dwordx4 s[32:35], s[20:21], 0x20
    0x8F078B05,              # s_lshl_b32 s7, s5, 11          (group byte offset)
    0x34100084,              # v_lshlrev_b32_e32 v8, 4, v0     (thread byte offset)
    0x4A101007,              # v_add_nc_u32_e32 v8, s7, v8
    0x90098606,              # s_lshr_b32 s9, s6, 6           wave index is TG_SIZE[11:6]
    0x8709BF09,              # s_and_b32 s9, s9, 63          compare with the wave count minus one
    0x870ABF06,              # s_and_b32 s10, s6, 63
    0x808A810A,              # s_sub_u32 s10, s10, 1
    0xBF060A09,              # s_cmp_eq_u32 s9, s10
    0xBF84000A,              # s_cbranch_scc0 END
    0x34040088,              # v_lshlrev_b32_e32 v2, 8, v0
    0x38040485,              # v_or_b32_e32 v2, 5, v2
    0xBE92047E,              # s_mov_b64 s[18:19], exec
    0xBEFE0480,              # s_mov_b64 exec, 0
    0x7E200502,              # v_readfirstlane_b32 s16, v2     (empty EXEC)
    0xBEFE0412,              # s_mov_b64 exec, s[18:19]
    0x7E060210,              # v_mov_b32_e32 v3, s16
    0xBF8CC07F,              # s_waitcnt lgkmcnt(0)
    0xE0701000, 0x80080308,  # buffer_store_dword v3, v8, s[32:35], 0 offen
    0xBF810000,              # END: s_endpgm
)
# (title, threads, slot-67 dwords 0 and 1)
CASES = (("split halves", 64, (0, 0)), ("virtual waves", 128, PACKED))


def value(tid):
    return (tid << 8) | 5


def model(threads, lane=0):
    """Every lane of the last guest wave stores lane LANE's value of that wave."""
    base, out = threads - 64, [SENTINEL] * OUTPUT_WORDS
    for group in range(GROUPS):
        for l in range(64):
            out[GUARD + group * GROUP_WORDS + (base + l) * THREAD_WORDS] = value(base + lane)
    return out


def first_mismatch(actual, expected):
    return next(((k, got, want) for k, (got, want) in enumerate(zip(actual, expected)) if got != want), None)


def sa(threads, state):
    return struct.pack("<7I", *state, 0, threads | (1 << 16), 1, 0, RSRC2)  # dword 4 bit 20 clear: wave64


def compile_case(cli, sdk, work, threads, state):
    directory = work / f"request_{threads}_{state[0]:x}"
    directory.mkdir()
    marker = write_request(directory, PROGRAM, (work / "root.bin").read_bytes(), sa(threads, state))
    cache, output = directory / "cache", directory / "cs.cso"
    result = subprocess.run([cli, sdk, cache, "gfx1013-direct-cs@0", marker, output], capture_output=True, text=True)
    return result, marker, cache, output


def dumpbin(sdk, cso):
    return subprocess.run([Path(sdk) / "dxc.exe", "-dumpbin", cso], check=True, capture_output=True, text=True).stdout


def controls(cli, tool, sdk, work):
    del tool
    for title, threads, state in CASES:
        result, _, _, output = compile_case(cli, sdk, work, threads, state)
        assert result.returncode == 0 and output.is_file(), (title, result.stdout, result.stderr)
        ir = dumpbin(sdk, output)
        # Both layouts run 64 host threads per guest wave64 pass and exchange words through group memory.
        assert "NumThreads=(64,1,1)" in ir and "waveExchange" in ir, (title, ir)
        print(f"{threads} threads: {title} (64 host threads, exchange memory present)")
    # Without the packed state the 128-thread program is refused, so that state is what selects virtual waves.
    result, _, _, output = compile_case(cli, sdk, work, 128, (0, 0))
    assert result.returncode and REFUSAL in result.stdout + result.stderr and not output.exists(), result
    print(f"128 threads without the packed state: refused ({REFUSAL})")
    return 0


def readback(cli, tool, sdk, work, adapter_mode):
    adapter, failures = False, []
    for title, threads, state in CASES:
        result, marker, cache, _ = compile_case(cli, sdk, work, threads, state)
        assert result.returncode == 0, (title, result.stdout, result.stderr)
        output = work / f"{threads}.bin"
        run = subprocess.run([tool, sdk, marker, cache, "0", output, adapter_mode], capture_output=True, text=True)
        if not adapter:  # forward the hardware adapter report once, before a capability skip
            print("\n".join(line for line in run.stderr.splitlines() if line.startswith(("adapter=", "driver="))))
            adapter = True
        if run.returncode == 77:
            return 77
        assert run.returncode == 0, (title, run.stdout, run.stderr)
        words = struct.unpack(f"<{OUTPUT_WORDS}I", output.read_bytes())
        # Both requests are reported before the assertion, so one failing run shows each first mismatch.
        mismatch = first_mismatch(words, model(threads))
        if mismatch:
            failures.append((title, threads, mismatch))
            print(f"{threads} threads ({title}): mismatch at word {mismatch[0]} "
                  f"(got {mismatch[1]:#010x}, expected {mismatch[2]:#010x})")
        else:
            print(f"{threads} threads ({title}): {OUTPUT_WORDS} words with guards matched the model")
        # Negative control: the readback must differ from the upper half's lane 32.
        negative = first_mismatch(words, model(threads, lane=32))
        if negative:
            print(f"negative, {threads} threads ({title}), lane 32 expected: mismatch at word {negative[0]} "
                  f"(got {negative[1]:#010x}, expected {negative[2]:#010x})")
        else:
            failures.append((title, threads, "readback equals the lane-32 expectation"))
    assert not failures, failures
    return 0


def main(mode, cli, tool, sdk):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        shader, root = work / "root.hlsl", work / "root.bin"
        shader.write_text('#define SIG "DescriptorTable(UAV(u0,numDescriptors=8))"')
        subprocess.run([Path(sdk) / "dxc.exe", "-T", "rootsig_1_1", "-E", "SIG", "-Fo", root, shader], check=True)
        cli, tool = Path(cli).resolve(), Path(tool).resolve()
        if mode == "controls":
            return controls(cli, tool, sdk, work)
        adapter_mode = {"hardware": "--direct", "warp": "--direct-warp"}[mode]
        return readback(cli, tool, sdk, work, adapter_mode)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
