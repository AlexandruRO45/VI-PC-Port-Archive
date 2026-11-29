"""The virtual-wave scheduler loop has one back edge, through %latch.

A wave64 request with more than one guest wave, a branch and a synchronizing
instruction runs on the virtual-wave scheduler.  Its outer loop used to re-enter
%cycle from both %checkCycle and %rendezvous.  vkd3d-proton overflowed its
thread stack in CreateComputePipelineState on such a shader once the body held a
waveReadLaneAt (from v_readfirstlane_b32).  The emitter now routes both exits
through one %latch block.

This source-built request has a readfirstlane, an execz branch and an s_barrier
in a 128-thread packed group.  The check reads the DXIL disassembly: %cycle has
exactly one predecessor inside the loop, and %latch only branches to %cycle.
The same program in a 64-thread group is the control: it must not build the
scheduler, so the check observes the scheduler rather than passing on a shader
without one.  This test checks the shape only and creates no pipeline: D3D12
on Windows does not go through vkd3d-proton.  Under vkd3d-proton, the 128-thread
shader from the two-back-edge emitter overflowed the stack, and the %latch
form created the pipeline.
"""
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from native_compute_clear_check import write_request


PROGRAM = [
    0xBEFE04C1,  # s_mov_b64 exec, -1 (wave64)
    0x7E280500,  # v_readfirstlane_b32 s20, v0
    0xBF880001,  # s_cbranch_execz 1 (skips the barrier)
    0xBF8A0000,  # s_barrier
    0xBF810000,  # s_endpgm
]


def blocks(dump):
    """Map each basic block of @main to the labels its terminator names."""
    body = dump[dump.index("define void @main()"):]
    body = body[:body.index("\n}")]
    out, name = {}, None
    for line in body.splitlines()[1:]:
        label = re.match(r"^([A-Za-z0-9_.]+):", line)
        if label:
            name = label.group(1)
            out[name] = []
        elif name is not None:
            out[name] += re.findall(r"label %([A-Za-z0-9_.]+)", line)
    return out


def loop_entries(graph, header="cycle", entry="entry"):
    """Blocks other than the function entry that branch to the loop header."""
    return sorted(b for b, succ in graph.items() if b != entry and header in succ)


def pin_helpers():
    two = ("define void @main() {\nentry:\n  br label %cycle\ncycle:\n  br label %checkCycle\n"
           "checkCycle:\n  br i1 %a, label %cycle, label %rendezvous\n"
           "rendezvous:\n  br i1 %b, label %cycle, label %finished\nfinished:\n  ret void\n}\n")
    assert loop_entries(blocks(two)) == ["checkCycle", "rendezvous"], blocks(two)
    one = two.replace("label %cycle, label %rendezvous", "label %latch, label %rendezvous")
    one = one.replace("label %cycle, label %finished\n",
                      "label %latch, label %finished\nlatch:\n  br label %cycle\n")
    assert loop_entries(blocks(one)) == ["latch"], blocks(one)
    print("helper pinned: two-latch text -> 2 loop entries, one-latch text -> 1")


def compile_dump(cli, sdk, work, root, threads, name):
    # Tagged slot-67 state as in native_wave_virtual_derivative_check.py:
    # dword 3 is X|Y<<16 and dword 4 holds Z with wave64.
    sa = struct.pack("<7I", 0x4005cf00, 0x6c090102, 0, threads | (1 << 16), 1, 0, 0x8d8c)
    marker = write_request(work, PROGRAM, root, sa)
    output = work / f"{name}.cso"
    run = subprocess.run([cli, sdk, work / "cache", "gfx1013-direct-cs@0", marker, output],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and output.is_file(), (name, run.stdout, run.stderr)
    return subprocess.run([Path(sdk) / "dxc.exe", "-dumpbin", output], check=True,
                          capture_output=True, text=True, timeout=30).stdout


def main(cli, sdk):
    pin_helpers()
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        source, root = work / "root.hlsl", work / "root.bin"
        source.write_text('#define SIG "DescriptorTable(UAV(u0,numDescriptors=8))"', encoding="ascii")
        subprocess.run([Path(sdk) / "dxc.exe", "-T", "rootsig_1_1", "-E", "SIG", "-Fo", root, source],
                       check=True)

        control = blocks(compile_dump(cli, sdk, work, root.read_bytes(), 64, "single"))
        assert "cycle" not in control and "latch" not in control, sorted(control)
        print(f"64 threads: no scheduler ({len(control)} blocks)")

        dump = compile_dump(cli, sdk, work, root.read_bytes(), 128, "virtual")
        graph = blocks(dump)
        assert "dx.op.waveReadLaneAt" in dump, "readfirstlane lowering missing"
        assert "switch i32 %resume" in dump, "scheduler dispatch missing"
        entries = loop_entries(graph)
        assert entries == ["latch"], f"blocks re-entering %cycle: {entries}"
        assert graph["latch"] == ["cycle"], graph["latch"]
        assert sorted(b for b, succ in graph.items() if "latch" in succ) == ["checkCycle", "rendezvous"], graph
        print(f"128 threads: %cycle re-entered only from {entries}, "
              f"%latch preds checkCycle+rendezvous ({len(graph)} blocks)")
    print("virtual-wave latch check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
