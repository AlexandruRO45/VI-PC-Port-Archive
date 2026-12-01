# Refusal and mutation tests for gfx1013_compute_clear

`x2w::replay_group_clear` in
[`src/gfx1013_compute_clear.cpp`](../../src/gfx1013_compute_clear.cpp)
replays a group-clear compute program from a synthetic
`req_<key>.c67` request: it checks the entry offset alignment and the
256-thread group layout in state block A, deserializes the
two-descriptor-table root signature, and walks the code word by word,
refusing every guard in the loop (`s_mov_b32`, `s_load_dwordx4`,
`s_and_b32`, `v_lshrrev_b64`, `v_mbcnt_lo`/`v_mbcnt_hi`,
`buffer_store_format_d16_x`) before sorting and deduping the clears it
found into `RWBuffer<uint>` bindings and HLSL. The source itself is
unchanged by this change; only tests are added.

[`tests/gfx1013_compute_clear_check.cpp`](../../tests/gfx1013_compute_clear_check.cpp)
calls `replay_group_clear` directly on synthetic requests built in a
per-case temporary directory (removed by a guard on every exit, pass
or fail): the code words, the 28-byte state block A, the 96-byte
descriptor and the root signature are all written by the check, and
the request key is the same FNV-1a key `read_compute_request`
verifies, so a tampered part is refused before the clear replay runs.
The root signature is serialized with
`D3D12SerializeVersionedRootSignature`; no GPU, no device, and no
dxc.exe is needed. The default state block is `x=32, y=8, z=1`
(256 threads) with dword 6 equal to `(6<<1)|(1<<10)`, and the default
root signature is two descriptor tables (`UAV(u0, numDescriptors=8)`
and `UAV(u8, numDescriptors=8)`). Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, and a refusal case
pins the exact `std::runtime_error` substring, including the byte
offset for the loop refusals.

## Cases

Valid programs, each compared by exact bindings and exact HLSL:

- `valid_sorted_dedup`: stores arrive at offsets 96, 32, 96; the
  replay sorts by (parameter, offset) and drops the duplicate, so the
  bindings are `(0,32)` then `(0,96)`, with
  `[numthreads(32,8,1)]` and `out0[bin]=0; out1[bin]=0;`.
- `valid_two_parameters`: `s22:23` is table 1, so the `s40`
  descriptor binds parameter 1; stores arrive `(0,32)`, `(1,64)`,
  `(0,96)`, and sorting by (parameter, offset) puts the
  parameter-1 binding last.
- `valid_entry_offset`: the word at byte 0 is `s_endpgm`, but the
  entry starts at byte 4, so the replay skips it and clears exactly
  as the base program.
- `valid_noop_words`: a prefetch (`0xbfa0...`), a clause
  (`0xbfa1...`) and extra `s_waitcnt` words are no-ops.
- `valid_descriptor_rewrite`: writing `s33` (zero) invalidates the
  `s32:35` descriptor, so the store after it would refuse; reloading
  `s32:35` at offset 32 first makes the same stores valid again with
  the rewritten offset.

Refusals, each pinning its exact error substring:

- `refuse_entry_offset_unaligned`: entry offset 2 throws
  `unaligned entry offset`.
- `refuse_group_not_256`, `refuse_group_zero_dim`, `refuse_sa24_wrong`:
  512 threads, a zero x dimension, and a dword 6 of 0 each throw
  `unsupported group-clear entry layout`.
- `refuse_root_invalid`: a root blob that is not a root signature
  throws `invalid compute root signature`.
- `refuse_root_one_param`, `refuse_root_three_params`: one and three
  descriptor tables throw `expected two descriptor tables`.
- `refuse_root_cbv_param`, `refuse_root_srv_param`: a CBV and an SRV
  root parameter throw `compute parameter is not a descriptor table`.
- `refuse_mov_bad_dst`, `refuse_mov_unknown_src`,
  `refuse_mov_descriptor_src`: `s_mov_b32` to `s102`, from the
  never-written `s10`, and from the descriptor in `s32` each throw
  `unsupported group-clear operand or instruction at byte 0`, `... at
  byte 0`, and `... at byte 16`.
- `refuse_load_unaligned_dst`, `refuse_load_dst_too_high`,
  `refuse_load_bad_imm`, `refuse_load_non_table`,
  `refuse_load_nonzero_hi`: an `s_load_dwordx4` to `s33`, to `s100`,
  with an immediate of `0xfb000000`, from the `s6:7` pair (whose low
  half is `tg_size`, not a table), and from the `s20:21` pair whose
  high half is `tg_size` instead of zero, each throw
  `unsupported group-clear operand or instruction at byte 8`.
- `refuse_s_and_wrong_literal`, `refuse_s_and_non_tg_size_src`: an
  `s_and_b32` with literal `0xfc1` instead of `0xfc0`, and one whose
  source is the table in `s4` instead of `tg_size`, each throw
  `... at byte 24`.
- `refuse_lshr_wrong_imm`, `refuse_lshr_dst_255`: a
  `v_lshrrev_b64` with immediate `0x10081` instead of `0x10080`, and
  one with destination `v255`, each throw `... at byte 32`.
- `refuse_mbcnt_lo_wrong_operands`, `refuse_mbcnt_lo_wrong_src`,
  `refuse_mbcnt_hi_wrong_operands`, `refuse_mbcnt_hi_wrong_src`: a
  `v_mbcnt_lo` with operands `192` instead of `193|(24<<9)`, one
  whose source is `tg_size` instead of the wave base, a `v_mbcnt_hi`
  with operands `192`, and one whose source is the zero vector `v10`
  instead of the low count in `v7`, throw `... at byte 40`, `...
  at byte 40`, `... at byte 48`, and `... at byte 48`.
- `refuse_store_wrong_args`, `refuse_store_offset_16`,
  `refuse_store_non_descriptor`, `refuse_store_wrong_bin`,
  `refuse_store_wrong_zero`: a `buffer_store_format_d16_x` whose
  arguments do not start with `0x80000000`, whose descriptor is at
  offset 16 (not a multiple of 32), whose resource is the table in
  `s4` instead of a descriptor, whose bin vector is the low count in
  `v7` instead of the bin in `v8`, and whose zero vector is `v7`
  instead of the zero in `v10`, each throw
  `... at byte 60`.
- `refuse_zero_clears`: a program that is only `s_endpgm` throws
  `compute program has no clears`.
- `refuse_truncated`, `refuse_truncated_load_imm`: a program with no
  `s_endpgm`, and an `s_load_dwordx4` with no immediate word after
  it, each throw `truncated compute request`.

## Mutation controls

[`tests/cmake/gfx1013_compute_clear.cmake`](../../tests/cmake/gfx1013_compute_clear.cmake)
registers one CTest test per case plus `gfx1013_compute_clear_all`,
and five `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`src/gfx1013_compute_clear.cpp` with one guard dropped (the fragment
fails configure if the anchor is gone), and runs the case that guard
must catch. The edits keep the replay compiling and the request
well-formed, so a control fails because the replay accepts (or
mis-refuses) the bad program, not because the build or the request
key fails.

| Control | Dropped guard | Control case |
| --- | --- | --- |
| `gfx1013_compute_clear_entry_offset_mut` | the entry-offset check accepts even offsets (`%4` becomes `%2`): offset 2 no longer throws `unaligned entry offset` | `refuse_entry_offset_unaligned` |
| `gfx1013_compute_clear_sa24_mut` | the `sa[24]` layout check is dropped: a state block with dword 6 equal to 0 is accepted | `refuse_sa24_wrong` |
| `gfx1013_compute_clear_s_and_literal_mut` | the `s_and_b32` literal check is inverted: a literal of `0xfc1` is accepted and the program clears | `refuse_s_and_wrong_literal` |
| `gfx1013_compute_clear_store_offset_mut` | the buffer-store offset alignment check is inverted: a descriptor at offset 16 is accepted and stored | `refuse_store_offset_16` |
| `gfx1013_compute_clear_empty_stores_mut` | the empty-stores check only fires for more than one store: a program with no clears returns empty bindings instead of throwing | `refuse_zero_clears` |

The check links only `d3d12`: `gfx1013_compute_clear.cpp` needs
`D3D12CreateVersionedRootSignatureDeserializer` and the check itself
needs `D3D12SerializeVersionedRootSignature`, both in `d3d12.lib`,
and `shader_compute_request.cpp` needs no Windows library.

## Checks

[`tests/gfx1013_compute_clear_meta_check.py`](../../tests/gfx1013_compute_clear_meta_check.py)
audits the contract on Linux and then runs a mutation audit on a
Python transliteration of `replay_group_clear()`: every case must
match its expectation under the correct model, and each of the 8
targeted mutations must be killed by its designated control case
(the 5 CMake controls above, plus 3 model-only mutations pinning the
`s_load_dwordx4` immediate check, the `v_mbcnt_hi` low-count source
check, and the buffer-store bin check). All 8 mutations are killed
on Linux.

Run the Linux checks with:

```text
python -B tests/gfx1013_compute_clear_meta_check.py
python -B tests/form_coverage_check.py
python -B tests/docs_links_check.py
python -B tests/bidi_controls_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^gfx1013_compute_clear' -V
```
