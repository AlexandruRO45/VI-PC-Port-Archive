# Indexed atomic UAVs in the direct compute runtime path

The direct gfx1013 compute translator lowers an indexed `buffer_atomic_*`
(`idxen`) to an `atomicBinOp`/`atomicCompareExchange` on a raw buffer UAV,
reading the view's `{stride, count}` from the constant buffer at
`b(uav register + 1)` and testing the lane index against the count before
multiplying by the stride. That binding, `ComputeViewKind::indexed_atomic_uav`,
previously had no runtime manifest, so `compile_dxil` reported
`compiled, no runtime manifest: UAV kind indexed_atomic_uav` and the dispatch
path never bound it.

## Contract

`format_compute_runtime_manifest` publishes the view only as a single
4-byte view:

```text
uav <register> atomic table <parameter> <byte>
```

Any other shape (a descriptor array, or a `required_bytes` other than 4)
stays refused by name as `UAV kind indexed_atomic_uav`.

The startup dispatch path (`src/startup_stubs/d3d12_compute_dispatch.inl`)
parses that line and builds a root signature with one extra 32-bit-constants
parameter per indexed atomic UAV, after the view table and in UAV order,
with `ShaderRegister = uav register + 1` and two values — the same layout
`NativeComputePipeline` builds. The in-process native translation classifies
the binding as an output the same way, so a program translated in-process
binds identically.

Binding is token-only: the output must be a slot-19 token view. At dispatch
time the shared `native_buffer_store_view` check derives `{stride, count}`
from that view — structured views need a stride that is a multiple of 4 and
at most 2048 bytes, raw views need `R32_TYPELESS` with no stride, typed views
need `R32_UINT` or `R32_SINT` — and rewrites it to the raw `R32_TYPELESS`
view the atomic operates on. A view that fails that check is refused as
`an indexed atomic output view has an unsupported stride or range`. An
indexed atomic output bound from a hardware descriptor instead of a token is
refused as `an indexed atomic output needs a slot-19 token view`. Multiple
indexed atomic UAVs each get their own root-constants parameter; the
manifest's existing caps (8 UAVs, 32 user-data words) keep the root
signature inside the root-cost budget.

## Verification

`startup_compute_indexed_atomic_uav_controls` publishes the synthetic
program through `compile_dxil` and checks the manifest line, with no
`.cs.hlsl` sidecar. `startup_compute_indexed_atomic_uav_warp` and
`_hardware` dispatch it through the stand-in's command list: every lane
adds 1 to the indexed counter at byte index `4 * lane` over
`Dispatch(3, 2, 2)`, so each addressed dword gains 12. Raw, structured
stride-8 and typed `R32_UINT` token views are checked, each with its own
addressed dwords, plus four token shapes and a hardware descriptor that must
each refuse with their own reason and leave the output untouched, and a
native in-process translation of the same program. Every negative-control
view is creatable in D3D12 on its buffer: the 4096-stride view is created on
the 16 MiB + 64 KiB committed buffer, since a view D3D12 rejects at creation
removes the device in slot 19 before the dispatch can refuse it. The
published path needs 32-lane waves too: the published DXIL declares
WaveSize(32), so `CreateComputePipelineState` fails on 4-lane WARP, and
the check probes `--shader-wave32` first and exits 77 without them. The
pure-Python controls (program encoding, table loads, `idxen` atomic,
per-shape expectations, token views, and that every negative view fits its
buffer) run without Windows.

```powershell
cmake --build --preset dev --target compile_dxil startup_stream_consumer offscreen_check
ctest --preset dev --no-tests=error -R '^startup_compute_indexed_atomic_uav_(controls|warp|hardware)$' --output-on-failure
```
