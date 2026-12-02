"""Observe the SCC of a buffer stride extraction and scalar min/max."""

from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from native_compute_clear_check import write_request
from native_scalar_lds_check import scalar, sop1, vmove
from startup_compute_dispatch_check import dispatch, lines, prepare_case
from startup_compute_translate_check import state_a
from startup_gfx2hlsl_compute_check import KEY, SENTINEL, TGID_X, TGID_Y, TGID_Z, USER7, WORDS


MINMAX_CASES = (
    # Unequal operands are root constant s5 (3) and inline -1 (selector 193).
    ("s_min_u32", 0x07, 5, 193),
    ("s_min_i32", 0x06, 193, 5),
    ("s_max_u32", 0x09, 193, 5),
    ("s_max_i32", 0x08, 5, 193),
)


def program(*, runtime=False):
    offset = 0 if runtime else 32
    table, constant = (6, 4) if runtime else (4, 5)
    words = [sop1(3, 20, table), sop1(3, 21, 128),
             0xf408040a, 0xfa000000 | offset,          # input SRV in s[16:19]
             0xf408080a, 0xfa000000 | (offset + 32),  # output UAV in s[32:35]
             0xbf8cc07f,
             scalar(0x27, 25, 17, 255), 0xe0010, # s_bfe_u32: 14-bit stride
             sop1(3, 26, 253),
             scalar(9, 27, 25, 129), sop1(3, 28, 253),
             scalar(9, 29, 129, 25), sop1(3, 30, 253)]
    if runtime:
        # Flatten the 3x2x2 Dispatch so each group owns four output words.
        words += [scalar(0x26, 8, 8, 131), scalar(0x26, 9, 9, 134),
                  scalar(0, 6, 7, 8), scalar(0, 6, 6, 9)]
    group_shift = 132 if runtime else 134  # 16 or 64 bytes per group
    words += [scalar(0x1e, 7, 6, group_shift), vmove(8, 7), sop1(3, 126, 129)]
    for i, reg in enumerate((26, 28, 30, constant)):
        words += [vmove(10, reg), 0xe0701000 | (4 * i), 0x80080a08]
    if not runtime:
        words.append(scalar(0x10, 31, 129, 128))  # s_or_b32: seed SCC=1
        # MIN sets SCC for S0 < S1 and MAX for S0 > S1. Equal operands clear SCC.
        for i, (_, op, lhs, rhs) in enumerate(MINMAX_CASES):
            for j, (a, b) in enumerate(((constant, constant), (lhs, rhs))):
                offset = 16 + 8 * i + 4 * j
                words += [scalar(op, 31, a, b), scalar(0x0a, 31, 129, 128),  # s_cselect_b32 s31, 1, 0
                          vmove(10, 31), 0xe0701000 | offset, 0x80080a08]
    return words + [0xbf810000]


def sopc(op, lhs, rhs):
    return 0xbf000000 | op << 16 | rhs << 8 | lhs


def mixed_program(runtime=False):
    offset = 0 if runtime else 32
    table = 6 if runtime else 4
    words = [sop1(3, 20, table), sop1(3, 21, 128),
             0xf408040a, 0xfa000000 | offset,
             0xf408080a, 0xfa000000 | (offset + 32),
             0xbf8cc07f,
             scalar(0x27, 24, 17, 255), 0xe0010,  # input stride
             scalar(0x27, 25, 33, 255), 0xe0010,  # output stride
             sop1(3, 26, 253),
             scalar(9, 27, 25, 129), sop1(3, 28, 253),
             scalar(9, 29, 129, 25), sop1(3, 30, 253),
             sopc(6, 25, 128), sop1(3, 36, 253),  # s_cmp_eq_u32 stride, 0
             sopc(7, 24, 25), sop1(3, 37, 253),   # s_cmp_lg_u32 between slots
             sopc(8, 27, 24), sop1(3, 38, 253),   # s_cmp_gt_u32 byte_stride, stride
             sopc(2, 27, 193), sop1(3, 39, 253),  # s_cmp_gt_i32 byte_stride, -1
             0xb4800001 | 27 << 16,              # s_cmpk_eq_u32 byte_stride, 1
             sop1(3, 40, 129), 0xbf850001, sop1(3, 40, 128)]  # branch on SCC1
    if runtime:
        words += [scalar(0x26, 8, 8, 131), scalar(0x26, 9, 9, 134),
                  scalar(0, 6, 7, 8), scalar(0, 6, 6, 9)]
    words += [scalar(0x1e, 7, 6, 134), vmove(8, 7), sop1(3, 126, 129),
              scalar(0x0e, 33, 33, 255), 0xc000ffff,  # SCC overwritten by the next AND
              scalar(0x0e, 35, 35, 255), 0xcfffffff,  # SCC overwritten by the OR
              scalar(0x10, 35, 35, 255), 0x30000000,
              sop1(3, 41, 253),                      # the OR always sets SCC
              scalar(0x26, 34, 34, 27)]              # count * max(output_stride, 1)
    for i, reg in enumerate((26, 28, 30, 36, 37, 38, 39, 40, 41)):
        words += [vmove(10, reg), 0xe0701000 | (4 * i), 0x80080a08]
    return words + [0xbf810000]


def mixed_expected(input_stride, output_stride):
    input_stride &= 0x3fff
    output_stride &= 0x3fff
    byte_stride = max(1, output_stride)
    return [int(output_stride != 0), int(output_stride > 1), int(1 > output_stride),
            int(output_stride == 0), int(input_stride != output_stride),
            int(byte_stride > input_stride), int(byte_stride > -1), int(byte_stride == 1), 1]


def make_root(dxc, work, signature):
    source, root = work / "root.hlsl", work / "root.bin"
    source.write_text(f'#define RS "{signature}"\n', encoding="ascii")
    subprocess.run([dxc, "-T", "rootsig_1_1", "-E", "RS", source, "-Fo", root], check=True)
    return root.read_bytes()


def mixed_replay(replay, dxc, work, prefix, mode, sa, *, writable_srv=False):
    label = "writable-srv" if writable_srv else "mixed"
    requests = work / label
    requests.mkdir()
    output_range = "SRV(t2)" if writable_srv else "UAV(u0)"
    root = make_root(dxc, work, f"DescriptorTable(SRV(t0),SRV(t1),{output_range}),RootConstants(num32BitConstants=1,b0)")
    marker = write_request(requests, mixed_program(), root, sa)
    for hit in (0, 1):
        published = work / f"{label}-{hit}"
        result = subprocess.run([*prefix, "--requests", requests, published], capture_output=True, text=True)
        assert result.returncode == 0 and f"frontend_cache_hit={hit}" in result.stdout, result.stdout + result.stderr
        [manifest] = published.glob("*.txt")
        assert [line for line in manifest.read_text().splitlines() if not line.startswith("native ")] == [
            "x2w-manifest 2", "stage cs", "group 32 1 1", "ud 3",
            "udsrc 0 rootconst 1 0", "udsrc 1 stride 0", "udsrc 2 uav_stride 0",
            "srv 0 buf table 0 32", "uav 0 table 0 64",
        ], manifest.read_text()
        if not hit:
            [binary] = published.glob("*.cso")
            ir = subprocess.check_output([dxc, "-dumpbin", binary], text=True)
            assert len(re.findall(r"and i32 %\w+, 16383\b", ir)) == 2, ir
            assert re.search(r"br i1 %\w+, label %pc\d+, label %pc\d+", ir), ir
            for instruction in ("@dx.op.cbufferLoadLegacy.i32", "icmp ugt", "icmp ult",
                                "icmp sgt", "icmp eq", "icmp ne", "@dx.op.rawBufferStore.i32"):
                assert instruction in ir, instruction
    readback, metadata = work / "mixed.bin", work / "mixed.txt"
    stride_pairs = ((4, 16),) if writable_srv else (
        (0, 0), (0, 1), (4, 16), (16, 4), (16, 16), (1, 0x4000), (0x7fff, 0x7fff))
    for input_stride, output_stride in stride_pairs:
        metadata.write_text(f"{input_stride} {output_stride}", encoding="ascii")
        result = subprocess.run([replay, dxc.parent, marker, work / "cache", "0", readback, mode, metadata],
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        expected = [0x69696969] * 2064
        values = mixed_expected(input_stride, output_stride)
        for group in range(2):
            start = 8 + group * 16
            expected[start:start + len(values)] = values
        actual = list(struct.unpack("<2064I", readback.read_bytes()))
        assert actual == expected, next((i, a, b) for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
        print(f"{label}: strides {input_stride}/{output_stride}, two groups match {values} and all guards")


def refusal_controls(work, dxc, prefix, sa):
    root = make_root(dxc, work, "DescriptorTable(CBV(b1,offset=1),UAV(u0,offset=2)),RootConstants(num32BitConstants=1,b0)")
    buffer_root = make_root(dxc, work, "DescriptorTable(SRV(t0,numDescriptors=2),UAV(u0)),RootConstants(num32BitConstants=1,b0)")
    base = program()[:7]  # two fixed loads and their wait
    scc_read = [sop1(3, 26, 253), 0xbf810000]
    bfe = [scalar(0x27, 25, 17, 255), 0xe0010]
    indexed_load = [0xf408040a, 5 << 25 | 32, 0xbf8cc07f]  # a root-constant index into the same range
    indexed = base[:2] + indexed_load + base[4:]
    for name, code, signature in (
        ("CBV stride", base + bfe + scc_read, root),
        ("zero stride word", base + [scalar(0x0e, 25, 17, 255), 0xc000ffff] + scc_read, buffer_root),
        ("cleared OOB word", base + [scalar(0x0e, 25, 19, 255), 0xcfffffff] + scc_read, buffer_root),
        ("indexed stride SCC", indexed + bfe + scc_read, buffer_root),
        ("indexed explicit compare", indexed + bfe + [sopc(6, 25, 128)] + scc_read, buffer_root),
        ("indexed stride with fixed metadata for the same slot",
         base + bfe + [sop1(3, 26, 253)] + indexed_load + bfe + scc_read, buffer_root),
        ("VCC branch with live SCC on a successor",
         base + [scalar(0x0e, 25, 19, 255), 0xcfffffff, 0xbf860001, 0xbf810000] + scc_read,
         buffer_root),
    ):
        directory = work / name
        directory.mkdir()
        marker = write_request(directory, code, signature, sa)
        result = subprocess.run([*prefix, marker, work / "bad.cso"], capture_output=True, text=True)
        assert result.returncode and "numeric SCC from a symbolic descriptor field" in result.stderr, (name, result.stderr)
        print(f"{name}: numeric SCC from a symbolic descriptor field")


def main(compile_dxil, replay, sdk, backend):
    with TemporaryDirectory() as directory:
        work = Path(directory)
        dxc = Path(sdk) / "dxc.exe"
        source, root = work / "root.hlsl", work / "root.bin"
        requests = work / "requests"
        requests.mkdir()
        # s5 is one root constant and s6 is the X group ID. Exercise b0 with
        # the descriptor metadata appended to a regular root constant.
        sa = struct.pack("<7I", 0, 0, 0, 32 | 1 << 16, 1, 0, 0x80 | 6 << 1)

        def root_bytes(srv_count):
            source.write_text(f'#define RS "DescriptorTable(SRV(t0,numDescriptors={srv_count}),'
                              f'UAV(u0,numDescriptors={3 - srv_count},offset={srv_count})),'
                              'RootConstants(num32BitConstants=1,b0)"\n', encoding="ascii")
            subprocess.run([dxc, "-T", "rootsig_1_1", "-E", "RS", source, "-Fo", root], check=True)
            return root.read_bytes()

        marker = write_request(requests, program(), root_bytes(2), sa)
        prefix = [compile_dxil, sdk, work / "cache", "gfx1013-direct-cs@0"]
        for hit in (0, 1):
            published = work / f"published-{hit}"
            result = subprocess.run([*prefix, "--requests", requests, published],
                                    capture_output=True, text=True)
            assert result.returncode == 0 and f"frontend_cache_hit={hit}" in result.stdout, result.stdout + result.stderr
            [manifest] = published.glob("*.txt")
            # The native output revision line (#3006) is checked separately; the binding lines stay exact.
            lines = manifest.read_text().splitlines()
            assert sum(line.startswith("native ") for line in lines) == 1, manifest.read_text()
            assert [line for line in lines if not line.startswith("native ")] == [
                "x2w-manifest 2", "stage cs", "group 32 1 1", "ud 2",
                "udsrc 0 rootconst 1 0", "udsrc 1 stride 0",
                "srv 0 buf table 0 32", "uav 0 table 0 64",
            ], manifest.read_text()
        print("cold and warm manifests both bind the stride of SRV 0 after the root constant")

        refusal_controls(work, dxc, prefix, sa)

        mode = "--direct-warp" if backend == "warp" else "--direct"
        readback, metadata = work / "readback.bin", work / "stride.txt"
        for value in (0, 1, 4, 16, 0x4000, 0x7fff):
            metadata.write_text(str(value), encoding="ascii")
            result = subprocess.run([replay, sdk, marker, work / "cache", "0", readback, mode, metadata],
                                    capture_output=True, text=True)
            if result.returncode == 77:
                print(result.stderr.strip())
                return 77
            assert result.returncode == 0, result.stdout + result.stderr
            stride = value & 0x3fff
            expected = [0x69696969] * 2064
            for group in range(2):
                start = 8 + group * 16
                expected[start:start + 4] = [int(stride != 0), int(stride > 1), int(1 > stride), 3]
                expected[start + 4:start + 12] = [0, 1] * len(MINMAX_CASES)
            actual = list(struct.unpack("<2064I", readback.read_bytes()))
            for group in range(2):
                start = 8 + group * 16 + 4
                for i, (name, _, _, _) in enumerate(MINMAX_CASES):
                    equal, unequal = actual[start + 2 * i:start + 2 * i + 2]
                    assert (equal, unequal) == (0, 1), (
                        f"{name} group {group}: SCC for equal operands={equal}, unequal operands={unequal}; expected 0, 1"
                    )
            assert actual == expected, next((i, a, b) for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
            print(f"stride word {value}: two groups match {expected[8:12]}, min/max SCC pairs and all guards")
        result = subprocess.run([replay, sdk, marker, work / "cache", "0", readback, mode],
                                capture_output=True, text=True)
        assert result.returncode == 1 and "compute descriptor stride metadata missing" in result.stderr, result.stderr
        print("missing stride metadata is rejected before dispatch")
        mixed_replay(replay, dxc, work, prefix, mode, sa)
        mixed_replay(replay, dxc, work, prefix, mode, sa, writable_srv=True)
        return 0


def runtime_main(compile_dxil, consumer, sdk, backend):
    with TemporaryDirectory() as directory:
        work = Path(directory)
        cache, env = prepare_case(work, backend)
        env.pop("X2W_NATIVE_SHADERS", None)
        env.pop("X2W_NATIVE_SHADERS_ONLY", None)
        env["X2W_TEST_DISPATCH_FIELDS"] = str(work / "descriptor.bin")
        fields = Path(env["X2W_TEST_DISPATCH_FIELDS"])
        fields.write_bytes(struct.pack("<6I", 4, 64, 0, 4, WORDS, 0))
        code = program(runtime=True)
        (work / "program").write_bytes(struct.pack(f"<{len(code)}I", *code))
        (work / "state").write_bytes(state_a((32, 1, 1), USER7 | TGID_X | TGID_Y | TGID_Z))
        got, result = dispatch(work, consumer, env, "dispatch-records32", probe=True)
        assert got == [SENTINEL] * WORDS and lines(result, "refused: no translation"), result.stderr
        [marker] = cache.glob("req_*.c67")

        for route in ("native", "published"):
            selected = dict(env)
            if route == "native":
                selected["X2W_NATIVE_SHADERS"] = sdk
            else:
                subprocess.run([compile_dxil, sdk, work / "frontend", "gfx1013-direct-cs@0",
                                "--requests", cache, cache], check=True)
                manifest = cache / (marker.stem.removeprefix("req_") + ".txt")
                assert "udsrc 2 stride 0\n" in manifest.read_text(), manifest.read_text()
            for stride in (0, 1, 4, 16):
                fields.write_bytes(struct.pack("<6I", stride, 64, 0, 4, WORDS, 0))
                got, result = dispatch(work, consumer, selected, "dispatch-records32")
                if lines(result, "the adapter has no 32-lane waves"):
                    assert got == [SENTINEL] * WORDS
                    print("skip: runtime adapter has no wave32")
                    return 77
                expected = [int(stride != 0), int(stride > 1), int(1 > stride), KEY] * 12
                expected += [SENTINEL] * (WORDS - len(expected))
                assert got == expected, (
                    next((i, a, b) for i, (a, b) in enumerate(zip(got, expected)) if a != b), result.stderr[-3000:]
                )
                assert bool(lines(result, "translated natively: 3 entry values, 1 inputs, 1 outputs")) == (
                    route == "native"
                ), result.stderr[-3000:]
                assert lines(result, "Dispatch(3, 2, 2) translated") and not lines(result, "refused: "), result.stderr
                assert not [line for line in lines(result, "x2w-d3d12-debug ") if " sev=0 " in line or " sev=1 " in line]
                print(f"{route}: stride {stride}, 12 groups match {expected[:4]} and all guards")
        # Both views now have declared slots. The same writable descriptor
        # supplies the UAV window and the original stride entry word.
        (work / "compute_root").write_bytes(make_root(
            Path(sdk) / "dxc.exe", work,
            "RootConstants(num32BitConstants=2,b0),DescriptorTable(SRV(t0),UAV(u0))"))
        code = mixed_program(runtime=True)
        (work / "program").write_bytes(struct.pack(f"<{len(code)}I", *code))
        got, result = dispatch(work, consumer, env, "dispatch-records32", probe=True)
        assert got == [SENTINEL] * WORDS and lines(result, "refused: no translation"), result.stderr
        for route in ("native", "published"):
            selected = dict(env)
            if route == "native":
                selected["X2W_NATIVE_SHADERS"] = sdk
            else:
                subprocess.run([compile_dxil, sdk, work / "frontend", "gfx1013-direct-cs@0",
                                "--requests", cache, cache], check=True)
                manifests = [p.read_text() for p in cache.glob("*.txt")]
                assert sum("udsrc 2 stride 0\nudsrc 3 uav_stride 0\n" in text for text in manifests) == 1
            for input_stride, output_stride in ((0, 0), (16, 1), (4, 16), (16, 4), (16, 16)):
                fields.write_bytes(struct.pack("<6I", input_stride, 64, 0,
                                               output_stride, WORDS * 4 // max(output_stride, 1), 0))
                got, result = dispatch(work, consumer, selected, "dispatch-records32")
                values = mixed_expected(input_stride, output_stride)
                expected = [SENTINEL] * WORDS
                for group in range(12):
                    expected[group * 16:group * 16 + len(values)] = values
                assert got == expected, (
                    next((i, a, b) for i, (a, b) in enumerate(zip(got, expected)) if a != b), result.stderr[-3000:]
                )
                assert bool(lines(result, "translated natively: 4 entry values, 1 inputs, 1 outputs")) == (
                    route == "native"
                ), result.stderr[-3000:]
                assert lines(result, "Dispatch(3, 2, 2) translated") and not lines(result, "refused: "), result.stderr
                assert not [line for line in lines(result, "x2w-d3d12-debug ") if " sev=0 " in line or " sev=1 " in line]
                print(f"{route}: mixed SRV/UAV strides {input_stride}/{output_stride}, 12 groups match {values} and all guards")
        return 0


if __name__ == "__main__":
    if sys.argv[1] == "runtime":
        sys.exit(runtime_main(*sys.argv[2:]))
    sys.exit(main(*sys.argv[1:]))
