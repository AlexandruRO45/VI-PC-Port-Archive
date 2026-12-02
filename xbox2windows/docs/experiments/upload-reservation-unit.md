# Unit, boundary, and mutation tests for upload_reservation queues, recycling, snapshot pools, and totals

`UploadQueue`, `UploadRingChunk`, `release_upload_chunks_at_submit`,
`resubmitted_upload_chunks`, `SnapshotPoolTotals`,
`reserve_upload_chunk`, `reuse_upload_chunk`, and
`reserve_existing_upload_chunk` in
[`src/startup_stubs/upload_reservation.h`](../../src/startup_stubs/upload_reservation.h)
are the upload reservation bookkeeping for the ring and the
title-input snapshot pool: per-chunk fence values, holds and
discards, release-at-submit and resubmit splits, pool totals,
and tail-before-recycle chunk selection. The source itself is
unchanged by this change; only tests are added. The existing
`tests/upload_reservation_check.cpp` and `CMakeLists.txt`
are untouched, and the new check uses the disjoint
`upload_reservation_unit` prefix so test names do not collide
with `upload_reservation`.

[`tests/upload_reservation_unit_check.cpp`](../../tests/upload_reservation_unit_check.cpp)
includes only `startup_stubs/upload_reservation.h` and exercises
the header directly. No GPU, no device and no title data is
needed: the check is portable C++17 and header-only against
`src`, pure in-memory, with a fake fence supplying
`GetCompletedValue()`, no temp files, and no lambdas
capturing constants (the values are namespace-scope
`constexpr`). Every mismatch prints `FAIL: <case>: ...` to
stderr and exits non-zero, and a valid case pins the exact
returned index, generation, cursor, or totals count.
[`tests/upload_reservation_unit_meta_check.py`](../../tests/upload_reservation_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux (or `cl` where `g++` is absent; it
fails naming both compilers when neither is present), and
compiles each of the six CMake mutation copies the same way.

## UploadQueue

A queue records, per chunk index, the fence value a signalled
submit left behind, or `UINT64_MAX` for an unsignalled submit.
`completed()` returns true for a never-used index (target 0)
without touching the fence, false for a target of
`UINT64_MAX`, false when the fence itself reports
`UINT64_MAX` (device removal is not completion), and
otherwise compares the fence value against the target.

- `queue_unsignaled_sticky`: an unsignalled submit records
  `UINT64_MAX` for bit 0 and stays incomplete; a later
  signalled submit at the same value leaves it sticky, even
  once the fence reaches that value. The other direction also
  sticks: signalled, then unsignalled, then signalled again
  still records `UINT64_MAX`.
- `queue_completed_zero_null_fence`: target 0 is complete
  with a null fence, for a never-used index (0 and 39) and
  after a signalled submit at value 0; a signalled submit at
  value 7 records target 7 (its `completed()` call is not
  made, since it would dereference the null fence).
- `queue_completed_max_target`: target `UINT64_MAX` is
  incomplete even when the fence reports `UINT64_MAX`, and
  with a null fence (no dereference).
- `queue_completed_bounds`: target 5 is incomplete at fence
  0 and 4, complete at fence 5 (`==`) and 6 (`>`), incomplete
  again at fence `UINT64_MAX`, and complete at
  `UINT64_MAX - 1`; a never-submitted index is complete at any
  fence value.
- `queue_signaled_value_and_mask`: mask `0x5` records value 2
  for bits 0 and 2 and leaves bit 1 at 0; a later submit at
  value 7 overwrites bit 0 only; an empty mask submits
  nothing; bit 39 (the last snapshot index) records value 3
  and completes at fence 3.

## Bitmask and snapshot pool split

The snapshot pool's chunks are numbered after the ring's in
the same recording mask: `snapshot_chunk_base` is 32, so
snapshot chunks are indices 32..39. `hold()` counts a
recording once per chunk; `discard_upload_chunks()` clears
the mask and decrements both pools;
`release_upload_chunks_at_submit()` records the released
chunks and their generations, and
`resubmitted_upload_chunks()` splits them into intact vs
recycled by comparing generations.

- `hold_duplicate_no_double_count`: a first hold of index 3
  sets bit 3 and counts once; a duplicate hold leaves the
  mask and the count unchanged; holds of indices 5, 32, and
  39 each add their bit and count once more.
- `discard_clears_both_pools`: holds of ring indices 0 and 1
  and snapshot indices 32 and 39 set bits 0, 1, 32, and 39;
  discard clears the mask to 0 and releases all four chunks.
  A ring-only discard works without a snapshot pool, and an
  empty discard stays empty.
- `release_and_resubmit_split`: chunks 0 (generation 0) and 1
  (generation 5) are held, fenced at value 1, and released:
  the mask clears, both holds drop, `released.chunks` is 3,
  and the generations 0 and 5 are saved. The fence still
  guards chunk 0 until it reaches 1, when chunk 0 is reused
  at generation 1; a resubmit then finds chunk 1 intact and
  chunk 0 recycled. Resubmitting the intact chunk fences it
  again (value 2), after which it is reused at generation 6,
  and a further resubmit finds both chunks recycled.
- `release_snapshot_boundary`: the boundary chunks at indices
  31 (ring, generation 2) and 39 (snapshot, generation 3)
  are held, fenced, and released together; a resubmit finds
  both intact, the fence guards the snapshot until value 1,
  when it is reused at generation 4, and a resubmit then
  finds only the ring chunk intact and only the snapshot
  recycled.

## SnapshotPoolTotals

`note_reserved()` computes `used_bytes - recycled + rounded`
and tracks the high water; `note_refusal()` counts every
refusal, never logs `invalid_size`, and logs at most eight
others in total, shared across causes; `report()` spells the
counters.

- `totals_note_reserved`: 512, then 1024 with 512 recycled
  (used 1024, high water 1024, reserved 1536), then 256 with
  1024 recycled (used 256, high water stays 1024, reserved
  1792), then 0 (used unchanged, still counts), then 2048
  with 256 recycled (used 2048, high water 2048, reserved
  3840, five reservations).
- `totals_note_refusal_budget`: two `invalid_size` refusals
  never log and leave the budget at 0 while counting twice;
  the first eight `no_unused_capacity` refusals log and the
  ninth and tenth do not, while all ten count; `no_device`,
  `create_failed`, two `map_failed`, and
  `bookkeeping_failed` refusals after the cap do not log but
  count, and the budget stays at eight.
- `totals_report`: after reservations of 1536 and 2048 with
  512 recycled, and refusals of one `invalid_size`, two
  `no_unused_capacity`, and one `no_device`, the report is
  exactly `snapshot pool: used 3072 bytes, high-water 3072
  bytes, chunks 3, reserved 3584 bytes in 2 reservations,
  refusals (invalid_size 1, no_unused_capacity 2, no_device 1,
  create_failed 0, map_failed 0, bookkeeping_failed 0)`;
  fresh totals report all zeroes.

## reserve_upload_chunk

A reservation owns previously unused bytes only, with
overflow-safe subtraction (`capacity - used` is never computed
when `used > capacity`).

- `reserve_exact_capacity`: a 2048-byte reservation fills a
  2048-byte chunk at offset 0 with generation 7; one more byte
  refuses and preserves the cursor; a reservation of exactly
  the remaining 1024-byte tail starts at offset 1024; a zero
  reservation returns the base pointer at offset 0 and leaves
  the cursor at 0.
- `reserve_overflow_safe`: a chunk used 4096 of 2048 refuses
  without wrapping the subtraction; `UINT64_MAX`, 2049, and
  1025 past a 1024-byte tail all refuse and preserve the
  cursor; 1024 exactly fits the tail; a zero-capacity chunk
  refuses one byte.

## reuse_upload_chunk

Reuse is called after unused tails have been tried. It blocks
on `recordings != 0` or any incomplete queue, clears `used`,
bumps `generation`, notes the recycled bytes in the totals
exactly once, and then reserves the rounded size.

- `reuse_blocks_on_recordings`: a chunk with `recordings` 1
  (then 2) blocks reuse even when the queue is complete, and
  leaves the generation, `used`, and totals untouched.
- `reuse_blocks_on_incomplete_queue`: with two queues, one
  complete at fence 5 and one incomplete at fence 4, reuse
  blocks; once the second fence reaches 5, reuse succeeds at
  generation 1.
- `reuse_success_bumps_generation`: a 1024-byte reservation
  (totals used 1024, reserved 1024, one reservation) reused
  for 512 bytes restarts at offset 0 with generation 3 -> 4,
  `used` 512, totals used 512 (1024 - 1024 recycled + 512),
  high water still 1024, reserved 1536, and reservations 2
  (exactly one more). Reuse without totals still bumps the
  generation; a rounded size past capacity refuses without
  touching the chunk or totals; an exact-capacity reuse
  restarts the whole chunk at the next generation.

## reserve_existing_upload_chunk

Existing safe space is preferred before allocating another
chunk: the first pass tries `reserve_upload_chunk()` on every
chunk, and only the second pass tries `reuse_upload_chunk()`.

- `reserve_existing_prefers_tail`: a 512-byte tail in chunk 0
  wins at index 0 over a recyclable chunk 1 (which stays at
  generation 5); a tail in chunk 1 wins over recycling chunk
  0, at index 1, leaving chunk 0 at generation 0.
- `reserve_existing_recycles_first_completed`: with chunk 0
  held, chunk 1 (generation 2) is recycled first, at index 1
  and generation 3, leaving chunks 0 and 2 untouched; in the
  snapshot pool, with base 32, the first snapshot chunk is
  recycled at queue index 32 and index 0, generation 5.
- `reserve_existing_refuses_when_blocked`: a held chunk plus
  an in-flight chunk refuse, leaving the index at the chunk
  count (2) and both generations at 0; an empty chunk list
  refuses with index 0.

## snapshot_pool_numbering

- `snapshot_pool_numbering`: the initial chunk is 16 MiB, the
  ring 256 MiB, the released ring 512 MiB, the snapshot pool
  128 MiB, the ring holds 32 chunks, the snapshot pool 8
  chunks, `snapshot_chunk_base` is 32, and
  `upload_chunk_bits` is 40. `upload_chunk_at()` maps index 0
  to ring chunk 0, 31 to the last ring chunk, 32 to snapshot
  chunk 0, and 39 to the last snapshot chunk; holds of
  snapshot indices 32..39 set bits 32..39 (`0xff << 32`)
  with no ring chunk held.

## Mutation controls

[`tests/cmake/upload_reservation_unit.cmake`](../../tests/cmake/upload_reservation_unit.cmake)
registers one CTest test per case plus `upload_reservation_unit_all`,
and six `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`src/startup_stubs/upload_reservation.h` with one guard dropped (the
fragment fails configure if the anchor is gone), and runs the case
that guard must catch. The edits keep the header compiling, so a
control fails because the result is wrong, not because the build
fails. None of the replacements uses a literal constant condition,
so the mutants stay clean under MSVC `/W4` as well as
`-Werror` on `g++`.

- `upload_reservation_unit_unsignaled_sticky_mut`: an
  unsignalled submit is not sticky (the `last_use[i] !=
  UINT64_MAX` guard is dropped);
  `queue_unsignaled_sticky` then completes the chunk once the
  fence reaches the signalled value.
- `upload_reservation_unit_fence_max_complete_mut`: a fence of
  `UINT64_MAX` counts as completion (the `completed !=
  UINT64_MAX` guard is dropped); `queue_completed_bounds`
  then completes at target 5 with a `UINT64_MAX` fence.
- `upload_reservation_unit_resubmit_gen_check_mut`: the
  resubmit split is inverted (`==` becomes `!=`);
  `release_and_resubmit_split` then reports chunk 0 intact
  and chunk 1 recycled, swapped from the truth.
- `upload_reservation_unit_refusal_log_budget_mut`: the refusal
  log budget is nine instead of eight;
  `totals_note_refusal_budget` then logs the ninth capacity
  refusal.
- `upload_reservation_unit_reuse_rec_guard_mut`: reuse drops
  its recordings guard; `reuse_blocks_on_recordings` then
  recycles a chunk with `recordings` 1.
- `upload_reservation_unit_reuse_double_count_mut`: reuse passes
  totals into `reserve_upload_chunk()` as well as noting the
  recycled reservation itself;
  `reuse_success_bumps_generation` then counts reservations
  1 -> 3 instead of 1 -> 2, with used and reserved bytes
  inflated by the second note.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/upload_reservation_unit_meta_check.py
PASS: upload_reservation_unit: 21 cases, 6/6 mutations killed (g++)
```

Scratch CMake + CTest (standalone configure of the fragment,
via symlinked `src`/`tests`; the full configure needs DXC,
unavailable on Linux):

```text
ctest --test-dir /tmp/upload-reservation-scratch/build --no-tests=error -R '^upload_reservation_unit'
100% tests passed, 0 tests failed out of 28
```

That is 21 per-case tests, `upload_reservation_unit_all`, and the
6 `WILL_FAIL TRUE` mutation controls. `form_coverage_check.py`
passes, `docs_links_check.py` passes (225 files, 874 links),
`bidi_controls_check.py` passes (2877 files), and
`git diff --check` is clean. The full `python-linux`
suite (`tools/run_checks_parallel.py`, from the CI workflow) passes:

```text
all 316 checks passed
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^upload_reservation_unit' -V
```
