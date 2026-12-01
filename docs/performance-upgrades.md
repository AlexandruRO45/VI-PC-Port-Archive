# VIctory / foxhound Performance Architecture & Upgrade Guide

## What VIctory / foxhound Does

`foxhound` (**VIctory**) is a native Windows x64 Xbox Series-to-Windows Direct3D 12 compatibility layer written in Rust (`edition = "2024"`) with a lightweight C# WinForms launcher. Instead of emulating a CPU, it runs unmodified Xbox Series x86-64 binaries directly on Windows by providing:

1. **PE Loader & Thunking (`victory-loader`, `victory-pe`)** — Maps Xbox Series executables into the host address space, resolves console imports to host HLE implementations, and intercepts console-specific instructions and memory write sites.
2. **High-Level Emulation (`victory-hle`)** — Implements Xbox GameCore runtime APIs (`XGame`, `XMem`, `XAsync`, `GameInput`, `DirectStorage`, audio/DSP/XMA2, saves, and display presentation).
3. **Xbox D3D12X-to-PC D3D12 Translation (`victory-gpu`)** — Bridges Xbox unified physical memory and D3D12X extensions onto discrete PC GPUs by maintaining shadow buffer mirrors, page-guard / `GetWriteWatch` dirty tracking, pooled placed textures, indirect command batching, and DLSS/FSR Frame Generation hooks.
4. **RDNA2-to-DXIL Shader Translator (`victory-shader`, `victory-pipeline`)** — Disassembles Xbox Series AMD RDNA2 machine code into an IR, runs exact SSA optimization passes, and emits Shader Model 6.6 DXIL containers cached on disk.
5. **Asset Format Decoders (`victory-formats`)** — Decodes Xbox hardware-accelerated texture formats (BCPack rANS block compression, 64 KiB tile detiling) and XMA2 audio.

---

## Universal Hardware-Adaptive Performance Profiles

Every machine has different bottlenecks (6–12 GB vs. 16–24+ GB VRAM, AMD RDNA2/3 wave64 vs. NVIDIA RTX / Intel Arc wave32, hybrid P/E-core CPUs vs. uniform multi-core CPUs).

Set `VICTORY_PERF_PROFILE` (via environment variable, `victory.toml` `[performance] profile = ...`, `play-foxhound.ps1 -PerfProfile`, or the Launcher UI):

| Profile | Target Hardware | Key Tuning Behavior |
|---|---|---|
| `auto` *(default)* | Any PC | Probes DXGI adapter vendor & VRAM budget, physical RAM, and hybrid P/E-core topology at startup and picks the best preset automatically. |
| `balanced` | General PC | Proven defaults ON (fullest-block packing, segregated VRAM pools, sharded guard epochs, lock-free atomic journal, fast BCPack, E-core isolation, LPT refresh sorting); experimental paths OFF. |
| `low-vram` | 6–12 GB GPUs | 32 MiB large texture blocks, 384 MiB VRAM safety headroom, aggressive 10 s idle block trimming, segregated pools to prevent PCIe spill cliffs. |
| `high-vram` | 16–24+ GB GPUs | 64 MiB large blocks, 256 MiB headroom, 30 s idle block retention for zero reallocation stutter. |
| `amd-rdna` | AMD RDNA2 / RDNA3 | Native wave64 shader path (`shader_opt = default`), adaptive 32/64 MiB blocks by VRAM, 384 MiB headroom on 12 GB cards. |
| `nvidia-rtx` | NVIDIA RTX 20/30/40/50 | Wave32 + `VICTORY_SHADER_OPT=auto` (enables 4-dword wide loads), segregated pools, fullest-block packing. |
| `max-fps` | Enthusiast / Testing | Enables all proven defaults **plus** opt-in experimental paths (`VICTORY_HOT_RING_PROMOTE`, `VICTORY_PLACED_READS`, `VICTORY_ASYNC_QUEUE`, `VICTORY_SEND_REBAR_FAST`, `VICTORY_SUBMIT_PIPELINE`). |
| `safe` | Troubleshooting / Baseline | Disables aggressive pooling, sharding overrides, and experimental paths for bisecting regressions. |

Every individual `VICTORY_*` environment variable always overrides the profile preset.

---

## Phased Performance Upgrades Implemented

### Phase 1: CPU Submitting Thread, Guard Sharding & Zero-Contention Dirty Tracking
- **Address-Striped 64-Way Guard Sharding (`victory-gpu::perf::GUARD_EPOCHS`, `watch.rs`)**: Eliminates global `GUARDS` lock serialization with cache-line-aligned per-shard epochs (`#[repr(align(64))]`) and deadlock-free ascending range locking.
- **Lock-Free Two-Level Atomic Page Journal (`victory-gpu::perf::ATOMIC_JOURNAL`, `watch.rs`)**: Mirrors `watch::Landed` in a radix table of atomic page epochs so parallel shadow refreshes query small dirty spans without acquiring a global mutex.
- **Write-Watch Range Coalescing (`VICTORY_WATCH_COALESCE_KB`, default `64`)**: Merges adjacent `GetWriteWatch` spans separated by small gaps before kernel calls, reducing OS transition overhead.
- **Lock-Free Worker Completion Barrier (`shadow.rs`)**: Replaces the contended `Mutex<usize>` decrement inside `shadow::wide()` with an `AtomicUsize`, acquiring the condvar mutex only on the final `1 -> 0` transition, and tunes spin time via `VICTORY_WIDE_SPIN_US` (default `50` us).
- **LPT (Longest-Processing-Time-First) Refresh Scheduling (`victory-gpu::perf::sort_lpt_refreshes`, `host.rs`)**: Sorts buffer refreshes descending by span size so parallel workers process large dirty buffers first, eliminating straggler tails.
- **Single-Pass Fused Diff-Copy-Emit Kernel (`victory-gpu::perf::fused_diff_copy_dwords`)**: AVX2 single-pass diffing + staging copy + dword-pair emission (with scalar fallback) to cut L3 memory traffic in half.
- **Temporal Hot-Page Ring Promotion (`VICTORY_HOT_RING_PROMOTE=1`, opt-in)**: Tracks pages that fault for 3+ consecutive frames and keeps them writable without kernel `VirtualProtect` / TLB-shootdown churn, demoting them automatically after 60 quiet frames.

### Phase 2: VRAM Pool Packing, Segregated Size Classes & Idle Trimming
- **Fullest-Block Packing Enabled by Default (`VICTORY_POOL_PACK=1`)**: Cuts new textures from the fullest block that fits so sparse blocks drain completely and return VRAM to D3D12 instead of stranding 1–4 GiB.
- **Segregated VRAM Size-Class Pools (`VICTORY_POOL_SEGREGATED=1`)**: Separates Small (`<= 512 KiB`, 16 MiB blocks), Medium (`<= 4 MiB`, 32 MiB blocks), and Large (`> 4 MiB`, `VICTORY_TEXTURE_BLOCK_MB` blocks) allocations so tiny persistent textures never pin 64 MiB blocks.
- **Idle Empty-Block Age Trimming (`VICTORY_ALLOCATOR_TRIM_S`, default `15`)**: Returns excess empty texture blocks and spare upload send buffers to the driver after sustained idle windows, reducing peak commit footprint after cutscenes.
- **Adaptive VRAM Headroom (`VICTORY_VRAM_HEADROOM_MB`) & Heat-Sorted PC-to-VRAM Promotion (`PC_TEXTURE_HEAT`)**: Protects 256–384 MiB below the DXGI budget and promotes the most actively sampled PC-resident textures back into VRAM first.

### Phase 3: Fast BCPack Decompression & Hybrid-CPU DirectStorage Isolation
- **Const-Generic Direct-Slice BCPack Decoder (`VICTORY_BCPACK_FAST=1`, `bcpack.rs`)**: Eliminates per-byte `FnMut` closure indirection, specializes the 12-lane (BC1/3/4/5) and 16-lane (BC6/7) rANS decoders with `const N: usize`, and reuses a bounded thread-local scratch buffer (`SCRATCH_RECORDS`) to eliminate per-request multi-MB heap allocations. Bit-exact parity with the reference decoder is verified by unit tests.
- **Decoupled Lane Splitter (`bcpack::split_lanes`)**: Partitions interleaved BCPack streams into per-lane byte buffers, preparing the path for future GPU-compute BCPack decompression.
- **Hybrid P/E-Core DirectStorage Isolation (`VICTORY_DSTORAGE_PIN_ECORES=1`, `cores.rs`, `dstorage.rs`)**: Pins DirectStorage decompression workers to efficiency cores on Intel 12th–15th Gen / hybrid CPUs so background streaming never starves P-core render submission threads.
- **Adaptive Decompression Yield Pacing (`VICTORY_DSTORAGE_YIELD_MS`, default `28`)**: Yields worker slices briefly after heavy compressed chunk decodes to protect frame pacing during scene cuts.

### Phase 4: Async Compute Queue, Parallel ReBAR Fast Ring & Fast Shader Optimizer
- **Opt-In Parallel ReBAR Fast Ring (`VICTORY_SEND_REBAR_FAST=1`, `host/send.rs`)**: Routes hot submissions (`<= 16 MiB`) into mapped card memory filled in parallel with AVX2 non-temporal streaming stores (`_mm256_stream_si256` + `_mm_sfence()`) to bypass PCIe copy queues without L3 pollution.
- **Dedicated Async Compute Queue Infrastructure (`VICTORY_ASYNC_QUEUE=1`, `host/two_queues.rs`)**: Adds `strip_pixel_read_state()` (converts `0x40 | 0x80` to compute-legal `0x40`) and a real `ComputeQueue` (`D3D12_COMMAND_LIST_TYPE_COMPUTE` + cross-queue `ID3D12Fence` signaling/waiting).
- **Placed-Copy Dependency Wiring (`VICTORY_PLACED_READS=1`, `host/card_steps.rs`)**: Controlled cleanly through the universal profile engine (`max-fps` or explicit env var).
- **Zero-Dependency Fast Hash Optimizer (`victory-shader/src/emit/bitcode/opt.rs`)**: Replaces default SipHash `HashMap`s in `Facts`, `known`, `read`, and `joins` with a deterministic 64-bit `FastHasher` for 25–40% faster shader translation with bit-identical DXIL output.
- **Hardware-Adaptive `VICTORY_SHADER_OPT=auto` & Isolated `VICTORY_SHADER_FAST_MATH=1` (`victory-shader/src/emit/mod.rs`)**: Auto-enables 4-dword wide loads on wave32 GPUs and folds `fast_math()` into `translation_fingerprint()` so shader caches never collide.

---

## Complete Environment Switch Reference

### Proven Defaults (Enabled by Default in `auto` / `balanced`)
- `VICTORY_PERF_PROFILE=auto|balanced|low-vram|high-vram|amd-rdna|nvidia-rtx|max-fps|safe`
- `VICTORY_POOL_PACK=1` — Allocate textures from fullest matching block.
- `VICTORY_POOL_SEGREGATED=1` — Segregate small/medium/large textures into 16/32/64 MiB VRAM block pools.
- `VICTORY_TEXTURE_BLOCK_MB=32|64` — Large texture pool block size (8–256 MiB, power of two).
- `VICTORY_VRAM_HEADROOM_MB=256|384` — Reserved VRAM safety margin below DXGI budget.
- `VICTORY_ALLOCATOR_TRIM_S=15` — Idle seconds before excess empty blocks and spare send buffers are released.
- `VICTORY_GUARD_SHARDS=64` — Sharded guard epoch stripes.
- `VICTORY_WATCH_COALESCE_KB=64` — Max gap (KiB) bridged when coalescing write-watch spans.
- `VICTORY_WIDE_SPIN_US=50` — Parallel worker spin duration before condvar park.
- `VICTORY_BCPACK_FAST=1` — Fast const-generic direct-slice BCPack rANS decoder (`=0` uses reference decoder).
- `VICTORY_DSTORAGE_PIN_ECORES=1` — Pin DirectStorage workers to E-cores on hybrid CPUs.
- `VICTORY_DSTORAGE_YIELD_MS=28` — Yield worker slice after compressed decodes taking >= N ms.
- `VICTORY_SHADER_OPT=auto|default|all|<bitmask>` — Hardware-adaptive shader optimization passes.

### Opt-In Experimental Switches (Off by Default; Enabled in `max-fps`)
- `VICTORY_HOT_RING_PROMOTE=1` — Keep repeatedly faulting dynamic ring pages writable across frames.
- `VICTORY_PLACED_READS=1` — Forward fills behind placed copies on the GPU to avoid CPU waits.
- `VICTORY_ASYNC_QUEUE=1` — Enable async compute queue infrastructure alongside the direct queue.
- `VICTORY_SEND_REBAR_FAST=1` — Parallel AVX2 streaming stores into mapped ReBAR memory for <= 16 MiB uploads.
- `VICTORY_SUBMIT_PIPELINE=1` — Lock-free ring-buffer pipelining between recording and GPU submission.
- `VICTORY_SCATTER_MEGA=1` — Coalesced scatter upload batching mode.
- `VICTORY_SHADER_FAST_MATH=1` — Fast-math shader lowering (strictly isolated shader cache key).

---

## Next-Generation Systems Techniques (Roadmap Beyond These Phases)

1. **GPU-Compute BCPack Decompression**: Pair `bcpack::split_lanes()` with a SM 6.6 wave-parallel compute shader that runs the 12/16 rANS lanes directly on the GPU, eliminating CPU decompression spikes during high-speed world streaming.
2. **Sparse Virtual Shadow Mirrors (`ID3D12Device::CreateReservedResource`)**: Map shadow buffers sparsely with 64 KiB physical tiles instead of dense multi-hundred-MB committed mirrors, slashing VRAM and OS commit usage.
3. **2-Frame Asynchronous GPU Indirect-Draw Compaction**: Compact sparse `ExecuteIndirect` draw arguments with a prefix-sum compute pass before submission, cutting CPU command-list recording overhead on draw-heavy city views.
4. **D3D12 Enhanced Barriers Everywhere**: Migrate remaining legacy `ResourceBarrier` transitions to D3D12 Agility SDK Enhanced Barriers to eliminate split-barrier stalls and enable tighter async-compute overlap.
5. **Profile-Guided Pipeline State Cache Pre-Warming (PSO Priority Tiers)**: Prioritize frame-critical world shaders ahead of rare menu/cutscene shaders during `victory warm` using observed frame-frequency weights.
