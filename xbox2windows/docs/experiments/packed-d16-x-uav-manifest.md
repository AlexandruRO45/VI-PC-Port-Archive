# Published manifest for a one-component packed D16 buffer store

A direct compute `buffer_store_format` with the D16 bit and one component,
including the same store reached through an MTBUF opcode, is
`packed_d16_x_uav`. The integer store is `value & 65535` then
`bufferStore.i32`. `format_compute_runtime_manifest` publishes

`uav <register> packed_d16_x table <parameter> <byte>`

when that binding is one register and the payload is two bytes.
`load_compute_translation` reads the line. The placed buffer view is checked
with `native_buffer_store_view`: `R16_FLOAT` and `R16_UINT` are bound as
`R16_UINT`, and `R32_UINT` stays `R32_UINT` with a 4-byte element. A
descriptor that matches none of those keeps the refusal
`a half buffer store requires matching format, stride and structured bounds`.

Two- and four-component D16 stores stay `half_buffer_uav` and publish
`bufhalf`.

The source-built fixture is `tests/startup_compute_packed_d16_x_uav_check.py`.
It has no title data. Thirteen lanes write `0x3c00 + lane` at byte 8. An
`R32_UINT` view writes those values zero-extended to dwords. A stride other
than the element size, and a descriptor with the swizzle flag set, must refuse
by the name above and leave the buffer untouched. Before the manifest exists
the dispatch is `no translation`. The one-channel half-buffer fixture, MUBUF
and both MTBUF forms, expects the same manifest line.

On Linux the reference half of the fixture runs with no compiler and no device:

```bash
./out/pe-env/bin/python -B tests/startup_compute_packed_d16_x_uav_check.py
```

The compile and dispatch halves need Windows, DXC and the stand-in.

```powershell
ctest --preset dev --no-tests=error -R 'native_compute_manifest_reasons|startup_compute_half_buffer_uav.*|native_compile_dxil.*|.*packed_d16.*|.*store_d16_x.*' -V
```

A 900 s start-up run of a retail title on the Windows test PC, runtime built from `main`
`aec2e08`, counted 23 shaders and 86,436 untranslated dispatches (5.7% of that run's
untranslated compute dispatches) whose published-route refusal was
`unsupported startup runtime manifest bindings: UAV kind unknown` for this binding.
Those counts are from that run. Windows results for this manifest line are not in this note.
