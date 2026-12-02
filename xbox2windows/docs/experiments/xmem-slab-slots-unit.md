# Unit, exception-safety, and mutation tests for x2w_xmem::SlabSlots

`x2w_xmem::SlabSlots` in
[`src/xmem_slab_slots.h`](../../src/xmem_slab_slots.h)
is the slot bookkeeping for the shared slabs behind the physical
pages (#1199): a slab holds 4096 slots (256 MiB of 64 KiB pages),
slots are handed out in order from the newest slab, a released
slot goes back to an ordered set and is reused lowest first, and
slabs are reclaimed explicitly via `reclaim_empty_slabs()` once
all of their slots are released. The source itself is unchanged
by this change; only tests are added. The existing
`tests/xmem_slab_slots_check.cpp` coverage is untouched, and the
new check uses the disjoint `xmem_slab_slots_unit` prefix so test
names do not collide with `xmem_slab_slots`.

[`tests/xmem_slab_slots_unit_check.cpp`](../../tests/xmem_slab_slots_unit_check.cpp)
includes only `xmem_slab_slots.h` and exercises the header
directly. No GPU, no device and no title data is needed: the
check is portable C++17 and header-only against `src`, pure
in-memory, with no temp files. The fake slab factory hands out
int handles (100, 101, ...), and a throwing handle type proves
the `take_fresh()` rollback. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, so a valid case
pins the exact handle, index, offset, counters, or refusal.
[`tests/xmem_slab_slots_unit_meta_check.py`](../../tests/xmem_slab_slots_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux (or `cl` where `g++` is absent; it
fails naming both compilers when neither is present), and
compiles each of the six CMake mutation copies the same way.

`slots_free` is `slab_count() * slots_per_slab - slots_in_use()`,
so the `counters()` helper in the C++ check pins that invariant
at every step it is called, in every case below.

## fresh_rollover

`take_fresh()` hands out never-used slots in order from the
newest slab, opening a new slab when the newest is full.

- `fresh_rollover`: `slots_per_slab` is 4096 and `slab_bytes()`
  is `4096 * 65536` (268435456). The first 4096 slots all carry
  handle 100 on slab index 0 at offsets `i * 65536`, with one
  slab made and counters (1, 4096, 0). The 4097th slot carries
  handle 101 on slab index 1 at offset 0, with two slabs made
  and counters (2, 4097, 4095), and the next slot stays on slab
  1 at offset 65536.

## make_false

When `make()` returns false, `take_fresh()` returns false and
the state is unchanged, without calling `discard()`.

- `make_false`: on an empty `SlabSlots` a failing make leaves
  counters (0, 0, 0), no slabs, no made handle and no discard,
  and the retry succeeds at offset 0. On a full first slab a
  failing second make leaves counters (1, 4096, 0), one slab
  and no discard, and the retry opens slab 1.

## throw_discard

When recording a new slab throws, `take_fresh()` calls
`discard(handle)` and the exception continues, leaving the
state intact.

- `throw_discard`: a `ThrowHandle` whose copy constructor and
  copy assignment throw while `throw_on_copy` is set (its move
  operations are `noexcept`, so reallocation, reclaim and
  assignment from a temporary never throw) is used as the
  handle type. On an empty `SlabSlots` the throwing copy
  propagates as a `runtime_error`, discards once, and leaves
  counters (0, 0, 0) and no slabs; the retry carries handle
  101 on slab 0. On a full first slab the throwing second-slab
  copy propagates, discards once, and leaves counters
  (1, 4096, 0), one slab and handle 100 intact; the retry
  carries handle 102 on slab 1. The discard callback takes its
  handle by const reference: taking it by value would copy it,
  and that copy would throw again before the callback runs.

## unwind_fresh

`unwind_fresh()` undoes the last `take_fresh()`; anything else
is a no-op, and the slab stays open.

- `unwind_fresh`: unwinding on an empty `SlabSlots` is a
  no-op. Unwinding the only slot gives it back (counters
  (1, 0, 4096)), `release(0, 0)` then refuses it as never
  handed out, and the next fresh slot sits at offset 0 again
  without opening a new slab. With three slots, unwinding the
  first slot, a slot with a wrong slab index, or a slot with a
  wrong offset are all no-ops; only the last slot unwinds, and
  unwinding it a second time is a no-op. A slot from an older
  slab never unwinds, even at that slab's last offset: only the
  newest slab's last slot does.

## release_validation

`release()` returns false, with nothing changed, for a slot
that was never handed out or is already free.

- `release_validation`: with three slots handed out, release
  refuses a bad slab index (5 and 1, where no slab 1 exists
  yet), misaligned offsets (1, 65535 and 65537), offsets at or
  past `slab_bytes` (4096 * 65536 and one slot past it), and
  unallocated fresh slots (offsets 3 and 100 slots in, with
  only 3 handed out), all with counters unchanged at
  (1, 3, 4093). Releasing offset 0 succeeds, a duplicate
  release of it is refused with counters unchanged, and
  releasing offset 65536 succeeds. A tombstone sub-case fills
  slab 0 and takes one slot on slab 1, releases all of slab 0,
  reclaims it (closing handle 100), and then refuses release
  on slab 0 at offsets 0 and `4095 * 65536` while release on
  the live slab 1 still succeeds.

## lowest_free

`lowest_free()` reports the released slot with the lowest
(slab, offset) without consuming it; `take_lowest_free()`
consumes it and increments the used counters.

- `lowest_free`: on an empty `SlabSlots`, `lowest_free()` is
  false and leaves its output alone, and `take_lowest_free()`
  is a no-op. With slab 0 full and 10 slots on slab 1, freeing
  (1, 4), (0, 9), (1, 0) and (0, 0) in that order makes the
  lowest free slot (0, 0): calling `lowest_free()` twice
  returns the same slot with counters unchanged, then taking
  them in order returns (0, 9), (1, 0) and (1, 4), with
  counters stepping back up to (2, 4106, 4086). After the last
  take, `lowest_free()` is false again and `take_lowest_free()`
  is a no-op.

## reclaim_tombstone

`reclaim_empty_slabs()` closes open slabs with zero used slots
and drops their free entries; a non-trailing slab becomes a
`Handle{}` tombstone to preserve existing slab indices.

- `reclaim_tombstone`: with slab 0 full and 10 slots on slab
  1, releasing every slot of slab 0 and reclaiming closes
  exactly handle 100, leaves counters (1, 10, 4086), keeps the
  slab vector at size 2 with `slabs()[0] == 0` and
  `slabs()[1] == 101`, and `lowest_free()` finds nothing free
  (slab 0's free entries went with it). Release on the
  tombstone is refused, and the next acquire skips it: it
  carries handle 101 on slab 1 at offset `10 * 65536`, with no
  new slab made.

## reclaim_trailing

Trailing empty slabs are popped, and `fresh_used_` resets to
`slots_per_slab` when an earlier slab remains, or to 0 when
every slab is reclaimed.

- `reclaim_trailing`: with slab 0 full and 5 slots on slab 1,
  releasing slab 1 and reclaiming closes handle 101, leaves
  counters (1, 4096, 0) and one slab, and the next fresh slot
  opens a new slab 1 with handle 102 at offset 0 (it does not
  reuse slab 0's offset 0). Releasing every slot of two slabs
  and reclaiming closes handles 100 then 101, leaves counters
  (0, 0, 0) and no slabs, and the next fresh slot starts a new
  slab 0 with handle 102 at offset 0. With three slabs (two
  full, one with 5 slots), releasing all of them and reclaiming
  closes handles 100, 101 and 102 in index order, pops the
  consecutive tombstones to an empty slab vector, and the next
  fresh slot starts slab 0 with handle 103.

## reclaim_free_entries

Reclaim frees the `free_` entries of the reclaimed slab, so its
slots are never handed out again.

- `reclaim_free_entries`: with slab 0 full and 10 slots on
  slab 1, freeing offsets 0, 5 and 100 on slab 0 and offsets 0
  and 3 on slab 1 makes the lowest free slot (0, 0). Releasing
  the rest of slab 0 and reclaiming it closes handle 100 and
  leaves counters (1, 8, 4088) with slab 0 a tombstone; the
  lowest free slot is now slab 1's offset 0, then offset 3,
  and after taking both `lowest_free()` is false. If the
  lowest free slot after reclaim is still slab 0, the case
  stops there instead of taking the stale entries. Releasing
  slab 1 and reclaiming it closes handle 101, pops the
  tombstone, and leaves counters (0, 0, 0) with no slabs;
  that second reclaim runs on a fresh `Slots` so a stale
  `free_` entry cannot drive `lowest_free()` into an emptied
  `slabs_` vector.

## Mutation controls

[`tests/cmake/xmem_slab_slots_unit.cmake`](../../tests/cmake/xmem_slab_slots_unit.cmake)
registers one CTest test per case plus `xmem_slab_slots_unit_all`,
and six `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each
control builds the same check against a configure-time copy
of `src/xmem_slab_slots.h` with one guard dropped (the
fragment fails configure if the anchor is gone), and runs the
case that guard must catch. The edits keep the header
compiling, so a control fails because the result is wrong,
not because the build fails.

- `xmem_slab_slots_unit_throw_discard_mut`: the `discard(slab)`
  call in `take_fresh()`'s catch is dropped; `throw_discard`
  then sees the discarded count stay 0 instead of 1. The
  replacement still references `discard`, so the mutant still
  compiles under `-Werror=unused-parameter`.
- `xmem_slab_slots_unit_unwind_match_mut`: the
  `unwind_fresh()` offset match is inverted from `==` to `!=`;
  `unwind_fresh` then sees the last slot stay handed out
  instead of being given back.
- `xmem_slab_slots_unit_dup_release_mut`: the duplicate-release
  check in `release()` is dropped; `release_validation` then
  sees the second release of a slot succeed and decrement the
  counters again.
- `xmem_slab_slots_unit_tombstone_index_mut`: the tombstone
  write `slabs_[i] = Handle{};` in `reclaim_empty_slabs()` is
  dropped; `reclaim_tombstone` then sees `slabs()[0]` still
  carry handle 100 instead of `Handle{}`. The replacement
  still references `slabs_[i]`, so the mutant still compiles.
- `xmem_slab_slots_unit_trailing_pop_reset_mut`: the
  trailing-pop `fresh_used_` reset becomes 0 unconditionally;
  `reclaim_trailing` then sees the next fresh slot reuse the
  live slab's offset 0 instead of opening a new slab.
- `xmem_slab_slots_unit_reclaim_free_erase_mut`: the `free_`
  erase loop in `reclaim_empty_slabs()` is dropped;
  `reclaim_free_entries` then sees the lowest free slot after
  reclaim still be slab 0's offset 0 instead of slab 1's
  offset 0, and stops there instead of taking the stale
  entries. The replacement still references `it`, so the
  mutant still compiles.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/xmem_slab_slots_unit_meta_check.py
PASS: xmem_slab_slots_unit: 9 cases, 6/6 mutations killed (g++)
```

Scratch CMake + CTest (standalone configure of the fragment,
via symlinked `src`/`tests` under `out/xmem-slab-slots-scratch`;
the full configure needs DXC, unavailable on Linux):

```text
ctest --test-dir out/xmem-slab-slots-scratch/build --no-tests=error -R '^xmem_slab_slots_unit'
100% tests passed, 0 tests failed out of 16
```

That is 9 per-case tests, `xmem_slab_slots_unit_all`, and the
6 `WILL_FAIL TRUE` mutation controls. `form_coverage_check.py`
passes, `docs_links_check.py` passes (225 files, 874 links),
`bidi_controls_check.py` passes (2877 files), and
`git diff --check` is clean. The full `python-linux` suite
(`tools/run_checks_parallel.py`, from the CI workflow) passes:

```text
all 315 checks passed
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^xmem_slab_slots_unit' -V
```
