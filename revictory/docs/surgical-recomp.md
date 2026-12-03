# Surgical Recompilation (`VICTORY_RECOMP`)

Rather than lifting the entire ~100 MiB x86-64 title executable to C/IR (the binary is already
native x86-64 PE32+), ReVIctory's surgical recompilation replaces selected hot render-path
functions whole with clean-room compiled Rust implementations in `crates/victory-loader/src/recomp/`,
connected directly to `victory-gpu`'s descriptor and submission machinery.

## Replaced Functions (`game_scarlett_master.exe` 1.0.2.1 — 29 functions)

### 1. Descriptor-Table Builders (`VICTORY_RECOMP_TABLES=1`)

| Title function | Image RVA | Size | What the Rust replacement changes |
|---|---:|---:|---|
| `vic_FillGraphicsDescriptorTable` | `+0x4d9efd0` | 544 B | Replaces 3 per-record asm trampolines (`descriptor_sites`), hoists `MARKS` bounds check once per table, zero-TLS sharded counters |
| `vic_FillComputeDescriptorTable` | `+0x4eec8e0` | 565 B | Same for compute (replaces the other 3 per-record trampolines) |
| `vic_CopySrvRecordGated` | `+0x4fd2b50` | 143 B | Persistent-table SRV copy — previously untracked by port #2; now marks `MARKS` directly |
| `vic_CopyCbvRecordGated` | `+0x4fd2bf0` | 110 B | Persistent-table CBV copy — now marks `MARKS` directly |
| `vic_CopyUavRecordGated` | `+0x4fd2c60` | 143 B | Persistent-table UAV copy — now marks `MARKS` directly |

**Identical-write elision (`VICTORY_RECOMP_SKIP_SAME`, default `0`):**
A 1-bit-per-slot `seen` bitmap (155 KiB for a 1.24M-slot heap) can elide unchanged 32-byte stores,
but live gameplay telemetry showed only `0.5%` elision (`~2.8k / 554k` descriptors/frame) on the
advancing ring, so it defaults to `0` (opt-in via `VICTORY_RECOMP_SKIP_SAME=1`).

**Paired `victory-gpu` optimizations:**
- `port_descriptors::take()` replaces ~96k per-slot `LOCK XCHG` (`swap(0, AcqRel)`) operations per frame
  with relaxed slot clears + one trailing `SeqCst` fence while keeping per-chunk `swap(0, AcqRel)` ordering.
- `HostHeap::texture_slot_made_from()` (`crates/victory-gpu/src/descriptor/host.rs`) adds a lock-free
  seqlock fast path using `self.quick` + `self.keeps(index)` and raises `Made::PADDED` from 12 → 14
  (16,384 stripes), cutting `VICTORY_THIN` `slot lock waits` by 26× (`34.92 ms → 1.34 ms`).

### 2. Constant-Ring Allocator (`VICTORY_RECOMP_RING=1`)

| Title function | Image RVA | Size | What the Rust replacement changes |
|---|---:|---:|---|
| `vic_ConstantRingBumpAllocFast` | `+0x4d9d9a0` | 69 B | Native Rust top-down aligned bump allocator (also inlined directly into `render` table binders) |
| `vic_ConstantRingIncPageUsers` | `+0x4d9f420` | 39 B | Replaces hardware 64-bit `div` with single-cycle right shift for power-of-two page sizes (256 KiB) |
| `vic_ConstantRingAllocGraphics` | `+0x4d9f3e0` | 30 B | Collapses 5 nested calls + `div` into one inlined Rust fast path + optional 256 B CBV alignment |
| `vic_ConstantRingAllocCompute` | `+0x4e32420` | 30 B | Same for compute |

### 3. Resource Memory Classification & Readback Elimination (`VICTORY_RECOMP_READBACK=1|2`, Milestone 2)

| Title function | Image RVA | Size | What the Rust replacement changes |
|---|---:|---:|---|
| `vic_AllocResourceMemoryFromHeap0or2` | `+0x2474690` | 61 B | Calls the title's Heap 0 / Heap 2 allocator and records `(addr, size, cpu_access, heap_bits)` in `victory-gpu::recomp_mem` |
| `vic_FreeResourceMemoryFromHeap0or2` | `+0x1086b0` | 61 B | Removes `addr` from `victory-gpu::recomp_mem` and calls the matching Heap 0 / Heap 2 deallocator |

In RAGE (`vic_SetResourceHeaderMemFlags` at `+0x320090`), `cpu_access` encodes exact title intent:
`0` = GPU-only, `1` = CPU-write only, `2` = CPU-readback, `3` = CPU-RW. Live gameplay confirmed
**98.5% of Heap 0/2 memory (956 / 971 MB)** is non-readback, cutting `copying back` **17.6×**
(`8.8 ms → 0.5 ms` in Mode 2) and GPU compare passes from `42–44` down to `1`.

`victory-gpu::recomp_mem` uses this live interval map (with a lock-free 4-entry thread-local cache) to:
1. **Skip GPU→CPU buffer copy-backs** (`Shadow::gpu_writes` + `picked::declare`) for allocations where
   `(cpu_access & 2) == 0`, including exact sub-range subtraction when a wide UAV spans mixed allocations.
   - **Mode 1 (`VICTORY_RECOMP_READBACK=1`, default with `VICTORY_RECOMP=1`)**: conservative — skips
     `cpu_access == 0` buffers that are either 4 KiB page-isolated or backed by a dedicated buffer `Shadow`,
     plus non-CPU-read textures in `texback::wanted`.
   - **Mode 2 (`VICTORY_RECOMP_READBACK=2`, or `VICTORY_RECOMP=2`)**: aggressive — skips all allocations
     with `(cpu_access & 2) == 0` (both `cpu_access == 0` GPU-only and `cpu_access == 1` CPU-write-only
     in Heap 2 WC) without requiring 4 KiB page isolation.
2. **Short-circuit post-init CPU→GPU refreshes end-to-end** (`Shadow::is_recomp_gpu_only_synced()` in
   `Shadow::refresh`, `Shadow::asked_ahead`, `Shadow::nothing_new`, `Shadow::try_early_lock`, and
   `Shadow::update`) so synced `cpu_access == 0` buffers (~38k/frame) bypass `HostList::defer_refresh`
   and `GetWriteWatch` (`ask_once`) while keeping their `ID3D12Resource` alive on the list.
3. **Skip non-CPU-read texture readbacks** in `texback::wanted` whenever a texture's backing memory is
   classified as `(cpu_access & 2) == 0` (~50% of texture readbacks eliminated).

### 4. Core Concurrency & Lock-Free Primitives (`VICTORY_RECOMP_SYNC=1`, Milestones 3–4)

| Title function | Image RVA | Size | What the Rust replacement changes |
|---|---:|---:|---|
| `vic_CriticalSectionLock` | `+0x4b40` | 201 B | #2 hottest function across the entire binary (14,586 call sites): replaces `tls::redirect` thunk call + out-of-line `PAUSE; RET` (`+0x4f4b620`) + unconditional `LOCK CMPXCHG` spin with inline `gs:[0x58]` TLS read + TTAS (read-only spin before CAS) + inline `PAUSE` |
| `vic_MpmcPriorityPop` | `+0x4d9d9f0` | 88 B | #8 hottest self: inlines `+0x4d9da50` (empty check) and `+0x4d9da60` (bounded 2048-slot Vyukov MPMC dequeue) into a single flat loop |
| `vic_MpmcDrainQueue` | `+0x4d9d900` | 140 B | #12 hottest self: replaces implicit-`LOCK` `XCHG [mem], reg` sequence release with a plain `Release` store (`MOV` on x86-64) and hoists ring metadata |
| `vic_MarkStreamingBit` | `+0x4d9ed60` | 53 B | #19 hottest self: flattens 4 nested calls (`+0x4d9eda0` → `+0x4d9edb0` → `+0x4d9ede0` → `+0x4d9edf0`) into one leaf function with test-before-`LOCK OR` |
| `vic_MarkStreamingBitRaw` | `+0x4d9edf0` | 93 B | Same test-before-`LOCK OR` for direct callers, avoiding exclusive cache-line RFOs when a streaming bit is already set |

### 5. Render-Thread Shader/Descriptor Binders, AVX2 Clear & Indirect Draw (`VICTORY_RECOMP_RENDER=1`, Milestones 3–4)

| Title function | Image RVA | Size | What the Rust replacement changes |
|---|---:|---:|---|
| `vic_BindShaderMaterialParams` | `+0x4da8bd0` | 568 B | #4 hottest self on render threads: inlines texture handle lookup (`+0x4ee12a0`), base subtraction (`+0x4da8e10`), 4-byte root constant updates (`+0x4da1210` / `+0x4e89080`), dynamic CBV record writes (`+0x4da8e30` → `+0x4da8e40` → `+0x4da8e70`), and null-slot fast paths for `+0x6b10` / `+0x4430` |
| `vic_ClearBoundDescriptorSlots` | `+0x4da9ec0` | 129 B | Replaces 2,248 scalar qword loads across `0xdb40..0x12180` (18 KiB) with AVX2 `_mm256_testz_si256` 32-byte zero-skipping |
| `vic_BindGraphicsDescriptorTables` | `+0x248c2a0` | 1,027 B | Collapses the 7-hop ring-alloc thunk chain (`+0x2484aa0` → … → `+0x4d9d9a0`) into inline `bump_alloc_fast_inner` and calls `tables::fill_graphics_direct` directly in Rust |
| `vic_BindComputeDescriptorTables` | `+0x248c6b0` | 935 B | Same for compute (`+0x248ca60` → … → `tables::fill_compute_direct`) |
| `vic_IndirectDrawDispatch` | `+0x4e33e10` | 497 B | #5 hottest self on render threads (`8,887` incl): replaces two `LOCK CMPXCHG` retry loops with single `fetch_add`/`fetch_sub` (`LOCK XADD`) around dirty-state flush + `ExecuteIndirect` |
| `vic_IndirectDrawOffset` | `+0x555e800` | 475 B | #11 hottest self on render threads (`9,980` incl): shared flush prefix + direct `ExecuteIndirect` with heap-relative offset |

### 6. Compact Lookup Primitives (`VICTORY_RECOMP_LOOKUP=1`, Milestone 3)

| Title function | Image RVA | Size | What the Rust replacement changes |
|---|---:|---:|---|
| `vic_LookupShaderParamSet` | `+0x1d7580` | 94 B | #18 hottest self across render & worker threads: inlines `+0x4f42210` → `+0x4f42240` directly into the entry loop and hoists the 30-bit key mask |
| `vic_OpenHashLookupU32` | `+0x47dc0` | 161 B | #29 hottest self: replaces pointer-subtraction probing with clean `(idx + 1) & mask` open-addressed lookup |

### 7. LCM Double-Ended Bump Allocator & Relative Aligners (`VICTORY_RECOMP_ALLOC=1`, Milestone 4)

| Title function | Image RVA | Size | What the Rust replacement changes |
|---|---:|---:|---|
| `vic_AllocLcmBump` | `+0x31e30` | 684 B | #5 hottest self across the entire binary (`3,252` samples): eliminates up to 5 hardware 64-bit `DIV` instructions (Euclid GCD + `LCM` + out-of-line align-up/down `DIV`s) and out-of-line `swap` with `a.max(b)` + bitmask alignment for power-of-two alignments (exact fallback otherwise) |
| `vic_AlignDownRel` | `+0x55b0c00` | 16 B | Replaces 64-bit `DIV` with bitmask for power-of-two alignments across all callers |
| `vic_AlignUpRel` | `+0x55b0890` | 45 B | Replaces two 64-bit `DIV`s with bitmask for power-of-two alignments across all callers |

### 8. LOD Scale & Multiplier Lookups (`VICTORY_RECOMP_LOD=1`, Milestone 4)

| Title function | Image RVA | Size | What the Rust replacement changes |
|---|---:|---:|---|
| `vic_ComputeLodScale` | `+0x5070530` | 104 B | #15 hottest self (`1,898` samples): collapses 7 nested calls (`+0x4ef3620`, `+0x4e67210`, `+0x4e67250`, `+0x1a7930`, and 3 `tls::redirect` thunks) and constant-folds category `0x23` into 1 inline TLS read + 4 FP ops |
| `vic_GetLodMultipliers` | `+0x1a7930` | 312 B | Replaces 3 separate `tls::redirect` thunk calls with 1 inline `gs:[0x58]` TLS read for all categories |

## Switches & How to Benchmark

| Switch | Values | Effect |
|---|---|---|
| `VICTORY_RECOMP` | `1` / `2` / `all` / `tables` / `ring` / `readback` / `sync` / `render` / `lookup` / `alloc` / `lod` / `0` | Master switch (`1`/`all` enables all 29 functions with readback mode 1; `2` uses readback mode 2) |
| `VICTORY_RECOMP_TABLES` | `1` / `0` | Override descriptor-table surgical recomp (5 functions) |
| `VICTORY_RECOMP_RING` | `1` / `0` | Override constant-ring surgical recomp (4 functions) |
| `VICTORY_RECOMP_READBACK` | `0` / `1` / `2` | Override resource memory classification & readback skip mode (2 functions) |
| `VICTORY_RECOMP_SYNC` | `1` / `0` | Override core lock / MPMC / streaming-bit surgical recomp (5 functions) |
| `VICTORY_RECOMP_RENDER` | `1` / `0` | Override render-thread binder, AVX2 slot-clear & indirect-draw surgical recomp (6 functions) |
| `VICTORY_RECOMP_LOOKUP` | `1` / `0` | Override hot lookup surgical recomp (2 functions) |
| `VICTORY_RECOMP_ALLOC` | `1` / `0` | Override LCM bump allocator & relative aligners (3 functions) |
| `VICTORY_RECOMP_LOD` | `1` / `0` | Override LOD scale & multiplier lookups (2 functions) |
| `VICTORY_RECOMP_SKIP_SAME` | `0` (default) / `1` | Toggle 32-byte identical-write elision inside `tables` |

Run with `scripts/play.ps1`:

```powershell
# All 29 surgically recompiled functions + readback mode 2 (fastest)
.\scripts\play.ps1 -Exe "C:\Games\GTA6\game_scarlett_master.exe" -Log -More @{VICTORY_RECOMP='2'}

# Conservative readback mode 1 with all 29 functions
.\scripts\play.ps1 -Exe "C:\Games\GTA6\game_scarlett_master.exe" -Log -More @{VICTORY_RECOMP='1'}

# A/B isolate Milestone 4 alloc/lod toggles if needed
.\scripts\play.ps1 -Exe "C:\Games\GTA6\game_scarlett_master.exe" -Log -More @{VICTORY_RECOMP='2'; VICTORY_RECOMP_ALLOC='0'}
```

Look for these log lines (logged at startup and **every 5 seconds live** via the GPU meter):
- Startup: `surgical recomp [tables]`, `[ring]`, `[mem]`, `[sync]`, `[render]`, `[lookup]`, `[alloc]`, `[lod]` — verifying all 29 targets replaced.
- Live 5s telemetry:
  - `surgical recomp per frame`: table fills, persistent copies, descriptors written (`cbv marks elided`), ring allocs, Heap 0/2 alloc/free rates.
  - `surgical recomp [readback=1|2] per frame`: skipped/kept `gpu_writes`, post-init refreshes skipped (dedicated + sub-range), `picked` skipped, `texback` skipped/kept, and live Heap 0/2 breakdown by `cpu_access`.
- Port #2 fallback line: verify `missed` stays `0`.

## Recomp-to-`victory-gpu` Bypasses & Direct `victory-gpu` Wall Optimizations

Targeting the measured 22–37 ms/frame `victory-gpu` critical path (`VICTORY_THIN` translation + `victory-submit` prep):

- **Recomp-to-`victory-gpu` bypasses** (reusing the 29 already-recompiled functions to delete work inside `victory-gpu`):
  - **Sub-range `cpu_access == 0` GPU-only refresh bypass** (`crates/victory-gpu/src/recomp_mem.rs`, `shadow.rs`, `watch.rs`): tracks per-allocation `synced` state on 4 KiB-isolated `cpu_access == 0` Heap 0/2 sub-allocations so `Shadow::refresh`, `Shadow::nothing_new`, and `Shadow::update` skip post-init refreshes even inside large multi-buffer Heap 0/2 slabs and windows (automatically invalidated by `watch::wrote`, `title_memory_written`, `remapped`, `unmapping`, `freed`, `on_free`, and `on_alloc`).
  - **CBV-over-CBV mark elision** (`crates/victory-loader/src/recomp/tables.rs`, `crates/victory-gpu/src/descriptor.rs`): when `vic_FillGraphicsDescriptorTable` / `vic_FillComputeDescriptorTable` overwrites an inline CBV slot with another inline CBV, writes the 32-byte record directly while skipping `port_descriptors::MARKS` (`slots` + `chunks`), eliminating tens of thousands of wasted `sync_heaps` mark scans and `copied_wait` churn per frame.
- **Direct `victory-gpu` optimizations**:
  - **Split `HostList` epochs & drop `Entry::Vacant` bump** (`crates/victory-gpu/src/host.rs`, `draw.rs`, `host/place.rs`): stops first-use texture insertions from invalidating draw memos; splits `buffer_epoch` from texture `epoch` so texture transitions no longer invalidate vertex/index/root/buffer-entry memos; expands `Deferred::recent_refreshes` to a 32-slot direct-mapped cache; batches `retire_resource` per thread (flushed every 64 items, on list completion/idle, and on thread exit).
  - **`MirrorCache` metadata caching, shrunk `Made::lock`, & direct-CBV fast path** (`crates/victory-gpu/src/descriptor/host.rs`, `descriptor.rs`, `draw.rs`): caches `BufferMeta` (`stride`, `kind`, `address`, `size`, `stamp_range`) in `MirrorCache`; moves `view_at`, `copies_stamp`, `MIRROR_CACHE`, and `make_twinned` outside `Made::lock` for `for_draw` buffer views; decodes inline CBV size without `VIEWS` lookup on already-made direct CBV slots; eliminates COM `AddRef`/`Release` on direct CBVs via `make_twinned_keep`.
  - **Range-scoped `Batch::title_written_range`** (`crates/victory-gpu/src/host.rs`): `Step::Copy` and `Step::Placed` flush only overlapping pending refreshes and `retain` non-overlapping `batch.ahead` entries (accounting for `inplace::shown_elsewhere_into` physical aliases) instead of wiping the whole submission's `ahead` map.
  - **Coalesced `VirtualProtect` runs, shared lock on `title_memory_written`, & guided `shadow::wide_each`** (`crates/victory-gpu/src/watch.rs`, `shadow.rs`): batches contiguous 64 KiB blocks into single `VirtualProtect` calls in `guard_soft_aliases_in` (`protect_aliases_batch`) and `unguard` (with single-block fallback across view boundaries); fixes failed bulk `protect_here` double-counting; switches `title_memory_written` to `guards_shared()` + `open_range_shared()` under port 6; upgrades `shadow::wide_each` to guided chunking (stride 1 for the `longest_first` head, up to 32 for uniform tails) and lowers `Shadow::take_all`'s `LONG` threshold to 512 KiB.

## Safety & Fallback

- Every target verifies its 15–24 byte prologue before installing a zero-clobber 14-byte tail-jump
  detour (`jmp qword ptr [rip + 0]`). Targets containing `mov r64, gs:[0x58]` (`vic_CriticalSectionLock`,
  `vic_GetLodMultipliers`) verify the bytes strictly preceding the TLS load so verification succeeds
  both before and after `crate::tls::redirect`.
- If either primary table filler fails verification (e.g., another build), both are left untouched
  and `apps/victory` automatically falls back to `descriptor_sites::apply`.
- If the constant-ring entries are owned by surgical recomp, `constant_ring::apply_asked_without_entries`
  still patches the 6 immediate CBV alignment sites and ring page count without colliding on `+0x4d9f3e0`/`+0x4e32420`.
- `Shadow::gpu_writes` always marks `Shadow::written = true` even when skipping `defer_gpu_write`, and
  `Shadow::refresh` always keeps `&self.buffer` alive on the `HostList` even when short-circuiting a
  synced `cpu_access == 0` refresh.

## Next Surgical Recomp Candidates (Milestone 5)

1. **`FUN_140033cc0` (`+0x33cc0`, 1,952 B — #2 hottest self on render threads, `2,184` samples)**:
   Contains **16 `tls::redirect` thunk calls** to fetch the same thread-local graphics context pointer;
   hoisting one inline `current_title_tls_block()` load removes all 16 out-of-line calls per draw.
2. **`FUN_1454c03e0` (`+0x54c03e0`, 327 B — #18 hottest self, `1,740` samples)**:
   AVX2 spatial radius-culling kernel (`distance_sq <= r_sq` + `VPERMPS` stream compaction).
3. **`FUN_144e4af00` (`+0x4e4af00`, 1,829 B — #8 hottest self, `2,621` samples, 4 TLS loads)**:
   Hot render + worker state helper with 4 `tls::redirect` thunk calls.
