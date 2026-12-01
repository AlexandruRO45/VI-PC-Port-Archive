# Root buffer SRVs in the compute runtime manifest (#3224)

In the `#3224` census, `SRV kind root_buffer_srv` was an unclaimed `compiled, no
runtime manifest` item (10 shaders / 47,110 dispatches). The dispatch reader
(`src/startup_stubs/d3d12_compute_dispatch.inl`) and the graphics manifest
already parsed and executed `srv <i> buf root <param>`; only the compute
manifest publisher refused it.

## Contract

`format_compute_runtime_manifest` (`src/direct_compute_cache.cpp`) publishes
a `root_buffer_srv` view exactly like the graphics manifest does:

```text
srv <register> buf root <parameter>
```

The view is published only at byte offset 0, as one view
(`array_count == 1`), and without `identity_dst_sel` (the dispatch reader's
`buf root` line carries no such flag). Any other shape stays refused by name
as `SRV kind root_buffer_srv` (with ` array` appended when `array_count != 1`),
and a `root_buffer_srv` named in `stride_srvs` stays refused as `stride words
from a view that is not one raw vector SRV`, since the stride check only admits
`raw_vector_srv`.

A root CBV has no manifest line: `compile_dxil` still accepts a CBV or SRV root descriptor for the
binding at translate time, but it records the parameter type on the binding (`scalar_table`) and
`format_compute_runtime_manifest` refuses the CBV binding as `SRV kind root_buffer_srv`, so the whole
program compiles without a runtime manifest instead of publishing one that Dispatch would always
refuse. A program whose root descriptors are all SRVs publishes one line per root parameter (for
example `srv 0 buf root 1` and `srv 1 buf root 2`). The Dispatch runtime still refuses a root CBV at
dispatch time (`a compute root input is not a shader resource view parameter`) as defense in depth;
it is no longer reachable from a published manifest.

The single-root-SRV program loads its output UAV descriptor from table byte
32 (`uav 0 table 1 32`): the native C++ compiler reads descriptor-table
entries as 32-byte records (`src/gfx1013_compute_native.cpp`), so a load from
byte 16 is refused as `unaligned descriptor table entry`. The consumer's
`dispatch-root-srv-records32` mode places the descriptor at byte 32 and
zeroes byte 16; the plain `dispatch-root-srv` layout keeps it at byte 16.

## Tests

- `tests/native_compute_manifest_reasons.cpp` publishes a `root_buffer_srv`
  at byte offset 0 and keeps the byte-offset, array, `identity_dst_sel` and
  `stride_srvs` refusals, refuses a root CBV (`declared_cbv` and
  `reflected_cbv`) as `SRV kind root_buffer_srv`, and still publishes a root
  SRV (`srv`, and `unknown` with no root signature seen).
- `tests/native_compute_manifest_reasons_check.py` now uses the cube comparison
  sample as one no-manifest case (`SRV kind cube_comparison_srv cube`) and the
  raw-root program (root CBV at parameter 1) as the other
  (`SRV kind root_buffer_srv`) through `--requests`, `--refusals`, `--watch`
  and `triage_run.py`, and keeps a control verifying the same code under a
  pure-SRV root signature publishes `srv 0 buf root 1` and `srv 1 buf root 2`.
- `tests/startup_compute_root_srv_native_check.py` (no arguments: pure-Python
  controls) publishes the single-root-SRV program through
  `compile_dxil --requests` in its `compile` mode and dispatches it through
  the stand-in without `X2W_NATIVE_SHADERS` in its warp/hardware modes
  (`dispatch-root-srv-records32`, `uav 0 table 1 32` + `srv 0 buf root 2`),
  with the root-CBV wrong-kind control (compiles to DXIL with no manifest,
  Dispatch stays refused with `no translation`), the plain-layout control (no
  descriptor at byte 32 refuses at bind time), and the byte-16 compile refusal
  control (`unaligned descriptor table entry`).

## Verification

Linux (this change, `origin/main` `77d63db8`): `form_coverage_check.py`,
`docs_links_check.py` and `bidi_controls_check.py` pass, `py_compile` passes,
`git diff --check` is clean, the new check's pure-Python controls pass, and the
manifest-reasons unit test passes `0 of 59 manifest reasons wrong` against a
verbatim extract of the formatter (the full C++ build needs Windows).
Spot-mutations on throwaway copies are all killed: five on the formatter
(reverting the `root_buffer_srv` branch, dropping the `array_count == 1` or
`byte_offset == 0` guard, admitting `requires_identity_dst_sel`, admitting
`root_buffer_srv` in `stride_srvs`) — the formatter is unchanged since those
were verified, and three were re-run on this head — and two on the new check's
controls (loading the UAV descriptor from byte 16 while expecting the byte-32
manifest, and expecting the byte-16 manifest for the byte-32 program).

Windows verification of `1cc8caa7` (dev): `native_compute_manifest_reasons`,
`native_compute_manifest_reasons_requests`,
`startup_compute_root_srv_dispatch_(warp|hardware)` and the form/docs/bidi
checks passed; `startup_compute_root_srv_native_(controls|warp|hardware)`
failed at `compile_dxil`: the program loaded its output UAV descriptor from
table byte 16 and the native compiler refused it with `unaligned descriptor
table entry` (`tests/startup_compute_root_srv_native_check.py:71`). This head
moves the load to table byte 32 and adds the refusal as a control; the new
head (`5c686870`) passed Windows verification, as recorded below.

Windows verification of `5c686870` passed on hardware: `dev` 6 passed, 1
skipped and `release` 6 passed, 1 skipped, plus the repo health checks, with
`startup_compute_root_srv_native_warp` skipping 77 on Win11 4-lane WARP
(`adapter has no 32-lane waves`). The next head hardens the native check for
WARP 1.0.22 (Server 2025, which has 32-lane waves): the native program now
uses a full 32-thread wave `(8, 4, 1)` instead of the dispatch check's
`(2, 3, 4)` (24 threads is a partial wave under `WaveSize(32)` and hits the
`WaveActiveBallot(true)` failure, #3160), with the consumer dispatching
`Dispatch(3, 3, 1)` (9 groups) for `dispatch-root-srv-records32`; the 288
active words and 32 trailing sentinels still match
`reference(two_srvs=False, offset0=0)`.

Windows verification of `ec98a658` passed: `dev` 6 passed, 1 skipped and `release` 6 passed, 1 skipped,
with hardware passing. That head addressed the review of `ec98a658`: a root CBV no longer
publishes a manifest that Dispatch always refuses — `compile_dxil` records the root parameter type on
the binding and the publisher refuses the CBV as `SRV kind root_buffer_srv`.

Windows verification of `39390070` passed: `dev` 8 passed, 2 skipped and `release` 8 passed, 2 skipped,
before this merge with `upstream/main` (`844e57da`); the merge head itself is unverified.
