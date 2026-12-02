# Buffer-stride condition code in direct compute

The direct DXIL frontend can carry a guest buffer descriptor symbolically
while calculating SCC from its bound stride. It recognizes a 14-bit stride
extraction from descriptor word 1 and the subsequent unsigned max with 1. The
first sets SCC when the extracted stride is nonzero. The max sets SCC when its
first operand wins strictly, so both operand orders have meaningful tests.

Fixed buffer SRV and raw UAV slots must each belong to one declared table
range visible to compute. The compiler appends one stride word per slot to
the root constants. Native dispatch and published manifests bind input stride
as `stride` and output stride as `uav_stride`. The output word comes from the
original guest UAV record before the raw view is created. A buffer read and
write through the same raw slot share the UAV binding.

A 32-bit scalar compare or compare-immediate can read the 14-bit stride or
its byte-window form, `max(stride, 1)`. The symbolic fields retain their slot
identity for buffer addressing. Numeric SCC reads from dynamically indexed
strides, CBV slots, and the AND masks that clear stride or OOB bits are refused.
An output token without original ISA words cannot supply the UAV stride.

The [source-built fixture](../../tests/native_descriptor_scc_check.py) checks
the layout, cache replay, and validated DXIL. The isolated replay tests 14-bit
extraction and refuses dispatch if a stride input is missing. The runtime
fixture varies SRV and UAV strides independently between runs of the same
shader through the in-process and published paths. It compares every written
word, including the SCC branch result, and every guard word. The fixtures use the repository's MIT license.

```powershell
cmake --build --preset release --target compile_dxil native_store_replay startup_stream_consumer
ctest --preset release --no-tests=error -R '^(native_descriptor_scc|startup_compute_descriptor_scc)_' -V
```

The direct shaders require Shader Model 6.6 and 32-lane waves. An available
adapter without wave32 reports a skip. The instruction behavior follows the
[AMD RDNA 2 ISA, revision 1.0](https://docs.amd.com/v/u/en-US/rdna2-shader-instruction-set-architecture).
