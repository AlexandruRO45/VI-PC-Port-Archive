# `.fail` diagnostics and read-only `--refusals` summary in `compile_dxil`

[The test fixture](../../tests/native_compile_dxil_refusals_check.py) verifies two diagnostics in
`tools/startup/compile_dxil.cpp` and their ingestion by `tools/startup/triage_run.py` on `cpp-migration`
(part of #2935):

1. **Per-request `.fail` lifecycle in `--requests` batch mode:**
   - Refused graphics (`req_<key>.a`) and slot-67 compute (`req_<key>.c67`) requests atomically publish a
     single-line `<key>.fail` file alongside withdrawing any prior `<key>.txt`, while publishing no stage
     `.cso` bytecode.
   - Re-running `--requests` after fixing a refused request removes the stale `<key>.fail` once `<key>.txt`
     is published.
   - `tools/startup/triage_run.py` classifies native `.fail` entries under allowlisted categories in
     `SHADER_REASONS` without echoing private strings or raw instruction bytes.
2. **Read-only `--refusals REQUEST_DIRECTORY [--jobs N] [--json] [--mesh-layout FILE]`:**
   - Summarizes first-refusal counts across graphics (`req_<key>.a`), slot-67 compute (`req_<key>.c67`)
     and slot-57 mesh (`req_<key>.m57`) requests without invoking DXC or writing cache or output files.
   - Strips PC offsets and normalizes hex words, byte offsets, and register indices so repeated failures
     across different instructions or requests aggregate into one row.

3. **Compute programs without a runtime manifest (#3224):**
   - A slot-67 compute program that translates but that `format_compute_runtime_manifest`
     (`src/direct_compute_cache.cpp`) cannot describe gets one fixed reason, for example
     `unsupported startup runtime manifest bindings: SRV kind cube_comparison_srv cube`. The reasons name the
     exit: a zero group dimension, root constants above parameter 15 or more than 8 in one parameter,
     more than 32 user data words, a resource or sampler heap view, a view above root parameter 15,
     non-contiguous SRV or UAV registers, an SRV or UAV kind with no manifest line (the kind, and for
     images the dimension and `array`; a texture SRV of dimension 1D, 2D, 3D or 2D array has a line, as
     has a comparison texture SRV of dimension 2D or 2D array, a cube sample of one cube
     (`srv N texcubearr table R B`) and a root buffer SRV at byte offset 0, as one view, without
     `identity_dst_sel`, for a root SRV parameter (`srv N buf root R`) — a root CBV has no line and
     refuses the whole program as `SRV kind root_buffer_srv`; a 1D or 3D comparison, a cube comparison,
     a cube array and a multisampled one do not, and an `image_load` on a cube is refused earlier by the
     translator), more than 32 SRVs or 8 UAVs, and stride words from a view that is not one raw vector
     SRV. A comparison sampler is published as `smpc`, never as `smpl`. No register numbers, offsets or keys.
   - `--requests` still publishes `<key>.cs.cso` and no `<key>.txt`, still counts the request as
     compiled and still removes `<key>.fail`. It prints the reason in that job's report as
     `no_manifest input=req_<key>.c67 <reason line>`. It writes no `.fail`, because `.fail` is the retry
     marker of both watchers: with `X2W_SKIP_FAILED=1` / `--skip-failed` the Python watcher keeps
     selecting such a key in a live cache. A root CBV is refused this way too: it compiles to DXIL with
     no manifest, so Dispatch never sees a manifest naming it.
   - `--watch`, which refuses the key, writes the same line to `<key>.fail` instead of the former
     reasonless one. `--refusals` counts the request under it instead of under no refusal.
     `triage_run.py` reports the `.fail` line as `runtime manifest: <reason>`.

## Verification

```powershell
.\tools\dev.ps1
cmake --preset release
cmake --build --preset release --target compile_dxil native_compute_manifest_reasons
ctest --preset release --no-tests=error -V -R "^(native_compile_dxil_refusals|native_compute_manifest_reasons(_requests)?)$"
.\out\pe-env\Scripts\python.exe -B tests/startup_triage_run_check.py
```

## Limits

- `--refusals` reports the first refusal reached per request by `read_graphics_request` /
  `prepare_direct_graphics(..., /*write_cache=*/false)` and `read_compute_request` / `translate_compute`; it
  does not walk past the first refusal or invoke DXC.
- Graphics requests use `req_<key>.a` and `req_<key>.rtv` ([RTV variant note](native-rtv-variant-requests.md));
  when both markers share a key, the variant takes precedence.
- Run `compile_dxil --refusals REQUEST_DIRECTORY [--jobs N] [--json] [--mesh-layout FILE]` to include
  slot-57 mesh requests. The census verifies each key against its `.m57`, `.ps57` and `.root` files.
  It uses `<key>.mslayout` or `req_<key>.mslayout` if present, then the caller-supplied layout if
  provided. The layout format matches `gfx1013-raw-ms`, and the mesh frontend's first refusal is counted;
  a request it translates counts under "No refusal recorded". Without a layout the request is refused
  with `mesh request has no entry layout`.
