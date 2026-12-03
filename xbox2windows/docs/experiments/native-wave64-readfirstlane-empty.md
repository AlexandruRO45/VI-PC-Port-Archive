# `v_readfirstlane_b32` under an empty EXEC in split-halves guest wave64s

RDNA returns lane 0 of the wave for `v_readfirstlane_b32` when EXEC is 0. In direct compute a guest wave64 runs
as split halves: two host wave32s, each with one EXEC word, that exchange their first-active-lane values through
group memory. Each half answers with its own lane 0 when its word is zero. The final select took the upper half's
value whenever EXEC's low word was zero, so an empty EXEC returned guest lane 32.

The select now takes the upper half's value only when EXEC's high word is not zero, and the lower half's value
otherwise, so an empty EXEC returns lane 0. A group of one guest wave, a converged group and a virtual-wave group
(packed slot-67 state, more than one guest wave, a branch and a synchronizing instruction) all go through this
select.

## Fixture

`tests/native_wave64_readfirstlane_empty_check.py` holds one program, assembled with LLVM 15.0.7
(`clang -cc1as`, gfx1013, `+wavefrontsize64`). The last guest wave of the group saves EXEC, sets it to 0, runs
`v_readfirstlane_b32` on `(v0 << 8) | 5`, restores EXEC and stores the result for every lane. The CPU model
expects the value of the wave's lane 0. All 2,064 output words of the two dispatched groups are compared, guards
included.

| Request | Layout |
|---|---|
| 64×1×1, slot-67 dwords 0 and 1 zero | one guest wave, split halves |
| 128×1×1, packed slot-67 state (`0x4005cf00`, `0x6c090102`) | two virtual waves, each as split halves |

`native_wave64_readfirstlane_empty_controls` needs no GPU. It checks that both requests compile to 64 host
threads with exchange memory, and that the 128-thread request without the packed state is refused ("multi-wave64
exchange requires converged group control flow"). The `_hardware` and `_warp` readbacks return 77 when
replay reports that the adapter lacks the required capabilities. Each prints, for each request, the first word
at which the readback differs from a lane-32 expectation.

```powershell
cmake --build --preset dev --target compile_dxil native_store_replay
ctest --preset dev --no-tests=error -j 1 -R '^native_wave64_readfirstlane_empty_' -V
```

## Result

`main` `212d4b5f` plus this change, Debug build. Windows 11 build 26300, NVIDIA GeForce RTX 4090 (driver
32.0.16.1088), DXC from Windows SDK 10.0.26100. The debug layer was not enabled. No capability skips.

- `native_wave64_readfirstlane_empty_controls` passed.
- `native_wave64_readfirstlane_empty_hardware` passed. Both requests matched the model in all 2,064 words. Against
  the lane-32 expectation, 64 threads differ at word 8 (got `0x00000005`, expected `0x00002005`) and 128 threads at
  word 264 (got `0x00004005`, expected `0x00006005`).
- With the old select put back in the same tree, the hardware test failed on both requests: 64 threads at word 8
  (got `0x00002005`, expected `0x00000005`) and 128 threads at word 264 (got `0x00006005`, expected `0x00004005`).
  Both readbacks equalled the lane-32 expectation.

## Fixture correction after the TG_SIZE update

The 128-thread fixture originally read the wave index from bits 25:20. Since #3796, direct DXIL writes
the gfx1013 wave index to `TG_SIZE[11:6]` and the wave count to `TG_SIZE[5:0]`.
On `d2e6a4ed`, the old extraction produced zero for both guest waves, so neither took the branch into
the store block. Word 264 retained `0x69696969` where the model expected `0x00004005`, on both the
RTX 5080 and app-local WARP 1.0.22. The 64-thread case passed because wave index zero is correct for its single wave.

The fixture now reads the wave index from bits 11:6. The WARP entry uses `--direct-warp` and can
run on wave32-capable [app-local WARP](native-compute-warp.md).

On `a44d1967`, the corrected fixture passed all three checks in Debug and Release, with no skips.
Each adapter matched all 2,064 words for each request, including the guards. The run used
Windows 11 build 26200.9974, an NVIDIA GeForce RTX 5080 with driver 32.0.16.2140 (621.40),
Microsoft Basic Render Driver with app-local WARP 1.0.22.0, and DXC 1.9.2602.17 (`21d28f727`).
The replay ran with the D3D12 debug layer disabled.

## Limits

The fixture covers an EXEC of 0 only. A non-empty EXEC with a zero low word (first active lane in the upper half)
takes the same path as before.
