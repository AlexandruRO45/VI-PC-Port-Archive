# Stand-in export catalog tests

[`tools/standin_exports.py`](../../tools/standin_exports.py) builds
the static export catalogs behind
[`tools/compat_report.py`](../../tools/compat_report.py):
`load_catalogs()` reads the shim `.def` files in `DEFAULT_DEFS`
([`tools/gdk_shim_coverage.py`](../../tools/gdk_shim_coverage.py))
plus the `xgameruntime` thunk table, and `export_coverage()` classifies
one import as `implemented`, `trap`, `absent` or `unmeasured`. The
source itself is unchanged by this change; only tests are added.

[`tests/standin_exports_check.py`](../../tests/standin_exports_check.py)
covers the catalog builders against the real repository and against
synthetic temporary repository trees, then runs a self-contained
mutation harness over copy-mutations of the source in a temporary
sandbox. There are 470 cases and 6 mutations killed. Every refusal
pins the exact exception type and message substring, and every
temporary directory is removed in a `finally` block.

## Real repository catalogs

`load_catalogs()` over all eight `DEFAULT_DEFS` stems, plus
`xgameruntime.dll` and an unknown DLL, gives nine catalogs (the
unknown DLL and a differently-cased `XMem.DLL` are ignored, and a
repeated `xmem.dll` is deduplicated):

| Module | Entries | Statuses | `ordinals_source` |
| --- | ---: | --- | --- |
| `xmem.dll` | 54 | 52 implemented, 2 unmeasured | `src/xmem_shim.def:3` |
| `d3d12_xs.dll` | 79 | 35 implemented, 44 unmeasured | None |
| `acphal.dll` | 10 | 9 trap, 1 implemented | None |
| `chad.dll` | 5 | 5 trap | None |
| `xapu.dll` | 6 | 5 trap, 1 implemented | None |
| `xcrdapi.dll` | 3 | 3 implemented | None |
| `xg_xs.dll` | 2 | 2 trap | None |
| `gameinput.dll` | 2 | 2 implemented | `src/startup_stubs/gameinput.def:3` |
| `xgameruntime.dll` | 38 | 38 implemented | None |

Every entry status is in `STATUSES`, every `.def` name and ordinal
appears in its catalog with the same evidence for both spellings, and
every catalog cites its first `.def` export (line 3) as
`names_source`. Only `xmem` and `gameinput` have complete ordinal
lists, so only they set `ordinals_source`; the other stems leave it
unset.

Spot checks pin the reviewed behavior sources:

- `xmem`: `XMemAlloc` is implemented with behavior
  `src/xmem_shim.cpp:84`, shared by ordinal 1 and by
  `XMemAllocDefault` (ordinal 5); `XMemTransferMemory` is unreviewed
  (`unmeasured`, no behavior source).
- `gameinput`: `GameInputCreate` is implemented with behavior
  `src/startup_stubs/gameinput.cpp:964`, shared by ordinal 1.
- `acphal`: `AcpHalCreate` is a trap with behavior
  `src/startup_stubs/acphal.cpp:425`;
  `x2w_acphal_xma_activity` is implemented.
- `chad` / `xapu` / `xg_xs`: `XDspActivate`, `XApuConnect` and
  `XGCreateTextureComputer` are traps; `x2w_xapu_command_counts` is
  implemented.
- `xcrdapi`: `DStorageGetFactory` is implemented.
- `d3d12_xs`: the `DATA` exports `IID_ID3D12Device`,
  `IID_ID3D12CommandAllocator` and `WKPDID_D3DDebugObjectNameW` are
  implemented with behavior `src/d3d12_xs_iids.cpp:1`;
  `D3D12SerializeVersionedRootSignature` is implemented; the direct
  export `x2w_d3d12_compute_census` is unmeasured with source
  `src/startup_stubs/d3d12_compute_dispatch.inl:1744` (reached through
  an `#include` in the device source).

The absent/unmeasured distinction is pinned both ways: an absent
name in a catalog with a `names_source` is `absent` (source
`src/xmem_shim.def:3`), while an absent ordinal is `absent` only
when the ordinal list is complete (`xmem` ordinal 999 and 65535)
and `unmeasured` with no source when it is incomplete (`acphal`,
`d3d12_xs` ordinal 999).

For `xgameruntime.dll` the catalog cites
`src/xgameruntime_shim.cpp:197` as `names_source` and holds 38
entries: the 36 thunk-table rows plus `XGameRuntimeShimGetLog` and
`XGameRuntimeShimClearLog`, all implemented. The real table has no
`stub` row, so the `stub` -> `trap` mapping is covered synthetically
below, not by the real table. `XUserAddAsync` is implemented with
behavior `src/xgameruntime_shim.cpp:198`, and
`XGameRuntimeShimGetLog` with behavior
`src/xgameruntime_shim.cpp:1636`.

## `export_coverage` shape

Each row has exactly the keys `export_status`, `standin_module`,
`standin_kind`, `export_source` and `behavior_source`, pinned for
every status:

- implemented: `xmem.dll` / `XMemAlloc` (`shim`,
  `src/xmem_shim.def:3`, `src/xmem_shim.cpp:84`) and
  `xgameruntime.dll` / `XUserAddAsync` (`fixture_only`).
- trap: `acphal.dll` / `AcpHalCreate` (`startup`,
  `src/startup_stubs/acphal.def:4`,
  `src/startup_stubs/acphal.cpp:425`).
- absent: `xmem.dll` / `NoSuchExport` and ordinal 999, and
  `xgameruntime.dll` / `NoSuchExport`.
- unmeasured: `acphal.dll` ordinal 999 (no source),
  `xmem.dll` / `XMemTransferMemory`, and the `d3d12_xs` direct
  export `x2w_d3d12_compute_census`.
- unknown: an unknown DLL, or a module with no catalog at all, gives
  `unmeasured` with `standin_module` and `standin_kind` both `None`
  and no sources.

## Synthetic trees: direct exports and reviewed sources

Synthetic temporary trees patch the module `ROOT` and cover the
parser helpers directly:

- `_direct_exports`: a valid direct export yields
  `("Foo", "src/x.cpp:1")`, a line ending in a backslash is skipped,
  and a marker line with no export throws
  `src/x.cpp:1: malformed direct export` (and
  `src/x.cpp:2: malformed direct export` on the second line).
- `_add`: a second add of the same key throws
  `src/x.cpp:2: duplicate export 'DupFn'`.
- `_direct_exports_with_includes`: a header beside the source wins
  over the `src/` include root, the `src/` root is the fallback when
  no beside-source header exists, a header included twice yields its
  export once, and a header that includes the source back does not
  loop.
- `_reviewed_sources`: `X2W_TRAP_EXPORT(7, TrappedFn)` extracts
  `TrappedFn` at its line alongside a plain function definition, and
  a missing target throws
  `src/a.cpp: missing reviewed export 'Nope'`. The real sources pin
  `XMemAlloc` at `src/xmem_shim.cpp:84` and `AcpHalCreate` at
  `src/startup_stubs/acphal.cpp:425`.
- `_source_lines`: a UTF-8 BOM file is accepted with the BOM stripped,
  and invalid UTF-8 throws `src/bad.cpp: invalid source encoding`.

## Synthetic trees: runtime catalog

A synthetic `xgameruntime` tree (one `LIBRARY xgameruntime`
directive, a thunk table, and direct exports) pins the state table:
`stub` -> `trap`, `implemented_hr` / `implemented_void` /
`implemented_value` -> `implemented`, an unknown macro state ->
`unmeasured` with no behavior source, `XGameRuntimeShimGetLog` ->
`implemented` with its own line as behavior source, and a direct
export outside the reviewed pair -> `unmeasured`. Its
`names_source` is the thunk-table header line.

Its error paths pin the exact messages:

- a wrong library, a second directive, or an empty `.def` throws
  `src/xgameruntime_shim.def: expected the xgameruntime library declaration`.
- a source without the table header throws
  `src/xgameruntime_shim.cpp: missing XGAMERUNTIME_THUNK_TABLE`.
- a non-row line throws
  `src/xgameruntime_shim.cpp:2: malformed runtime export row`.
- rows that all end in a backslash throw
  `src/xgameruntime_shim.cpp: unterminated runtime export table`.
- a repeated table name throws `duplicate export 'DupFn'`.

## Synthetic trees: DEF catalogs and the OSError fallback

- `NONAME`: a `GameInputCreate @1 NONAME` export is ordinal-only in
  the catalog (entries `[1]`), the name lookup is `absent`, the
  ordinal lookup is `implemented`, and the ordinal list is still
  complete.
- Incomplete ordinals: a `gameinput` DEF with no ordinal gives
  `ordinals_source` None and an absent ordinal lookup of
  `unmeasured` with no source.
- Invalid DEF encoding: a DEF file that is not valid UTF-8 throws
  `src/startup_stubs/gameinput.def: invalid DEF encoding`.
- A synthetic `d3d12_xs` tree whose device source repeats a direct
  export throws `duplicate export 'DupFn'` from `_def_catalog`.
- `load_catalogs` on an empty tree (no `.def` or runtime files at
  all) returns an empty `Catalog()` for both `xmem.dll` and
  `xgameruntime.dll`, and `export_coverage` on it reports
  `unmeasured` with `standin_module` set and no sources. An empty
  `Catalog()` lookup is `unmeasured` with no source for names and
  ordinals alike.

## Mutation controls

[`tests/cmake/standin_exports.cmake`](../../tests/cmake/standin_exports.cmake)
registers `standin_exports_check` (CTest `^standin_exports`). The
check itself runs six copy-mutations of
`tools/standin_exports.py` in a temporary sandbox, each loaded as a
separate module and run against its control case, which must fail
under the mutation. The task lists five mutations; its fifth item
splits into the two distinct guards below, so the harness runs six:

| Mutation | Dropped guard | Control case |
| --- | --- | --- |
| `duplicate_export_guard_dropped` | the `if key in entries` raise in `_add` | a second add of `DupFn` must raise `duplicate export` |
| `incomplete_ordinals_still_absent` | the `all(item.ordinal is not None ...)` clause in `_def_catalog` | a synthetic ordinal-free `gameinput` DEF must leave an absent ordinal `unmeasured` |
| `unknown_runtime_state_implemented` | the `"unmeasured"` default in `_RUNTIME_STATES.get` | a synthetic unknown-state row must be `unmeasured` |
| `d3d_data_classification_dropped` | the `_D3D_DATA` branch in `_def_catalog` | `IID_ID3D12Device` must be `implemented` with behavior `src/d3d12_xs_iids.cpp:1` |
| `malformed_runtime_row_regex_loosened` | `_RUNTIME_ROW.fullmatch` becomes `match` | a row with trailing junk must raise `malformed runtime export row` |
| `oserror_fallback_dropped` | `except OSError` becomes `except ValueError` in `load_catalogs` | a missing `.def` must yield an empty `Catalog()` instead of raising |

Each mutation is also runnable alone:

```bash
/tmp/pe-env/bin/python -B tests/standin_exports_check.py --mutate duplicate_export_guard_dropped
```

## Linux audit

[`tests/standin_exports_check.py`](../../tests/standin_exports_check.py)
(no-arg, listed in
[`tests/checks/python-linux/standin_exports.txt`](../../tests/checks/python-linux/standin_exports.txt))
runs the real-repo, synthetic and mutation cases above. Run the
Linux checks with:

```bash
/tmp/pe-env/bin/python -B tests/standin_exports_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Observed on Linux at this head: `standin_exports: 470 cases, 6/6
mutations killed PASS`, and the form, docs-links and bidi checks
pass.

Windows execution (MSVC) awaits Windows verification:

```powershell
ctest --preset dev --no-tests=error -R '^standin_exports' -V
```
