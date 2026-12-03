# Direct gfx1013 LDS subtract on the RTX 5080

On `d2e6a4ed`, `native_scalar_lds_hardware` fails at `CreateComputePipelineState`.
A reduced module with scalar arithmetic and ordinary LDS loads and stores creates a PSO.
Adding a groupshared atomic add of a negated operand reproduces `0x8007000e`.
The same failure occurs with a standalone `cs_6_6` shader built by DXC from
`InterlockedAdd(lds[tid], -tid, old)`. Replacing the atomic operand with an
unnegated value or a literal negative value lets the PSO be created.
This reproduces the driver behavior observed in the
[AOT group-shared LDS experiment](../experiments.md#group-shared-lds-on-gfx1013) (#2954).

Direct DXIL now lowers `ds_sub_u32` and `ds_sub_rtn_u32` with a groupshared
compare-exchange retry. The replacement subtracts from the observed word
with 32-bit wraparound. The returning form writes the value from the
successful exchange to the destination VGPR.

The [fixture](../../tests/native_scalar_lds_check.py) checks a returning
subtract whose result aliases its input VGPR. A second case has 32 lanes
subtract from one LDS DWORD per group. It checks all 64 returned old values,
both final values after the non-returning subtract, and the untouched guard
words. The existing signed-multiply mutation still changes two result words.

```powershell
ctest --preset dev --no-tests=error -j 1 -R '^native_scalar_lds_' -V
ctest --preset release --no-tests=error -j 1 -R '^native_scalar_lds_' -V
```

The `_warp` test uses `--direct-warp` and needs wave32-capable
[app-local WARP](native-compute-warp.md).

## Debug and Release readback

On `a44d1967` with the corrected LDS wait order, both tests passed in Debug and Release. Each
adapter matched all 64 old values, both final words, and the guards in the contended case.
Windows 11 build 26200.9974, NVIDIA GeForce RTX 5080 driver 32.0.16.2140 (621.40),
Microsoft Basic Render Driver with app-local WARP 1.0.22.0, and DXC 1.9.2602.17
(`21d28f727`). The replay ran with the D3D12 debug layer disabled. There were zero capability skips.
