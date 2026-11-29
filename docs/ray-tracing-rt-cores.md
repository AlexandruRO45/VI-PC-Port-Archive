# The title's ray tracing on RT cores (DXR 1.1 RayQuery, opt-in)

Status, 2026-11-29: **off by default.** With `VICTORY_NATIVE_RT=1` (launcher: `-RayTracing`) the title's
indirect light and ray-traced shadows run on the card's ray-tracing hardware: rooms are lit by their lamps and
windows, not by the estimate. Measured on an RTX 4090 only. It costs about a quarter of the frame rate in the city.

The code is a port of the work of **aleksesipenko** in
[VIctory-RTX](https://github.com/aleksesipenko/VIctory-RTX) (GPL-3.0), which builds on
**maren-halv**'s VIctory-DXR (GPL-3.0; the ABI of the title's builder, the instance patching and the ray loop
policy). Ported commits: d9e411e, 32a6462, 6bfcaee/32f6686, 41d8a1e, 16d0f76, c695a0f (799fba8), 3e75555,
123009c, 43e5a29, bbc3f6c. New here: the decoder for the console's compressed index streams, wave64 trace
programs, the texture queue keeping room for the structures, and the launcher switch.

## How it works

[fork-ray-tracing.md](fork-ray-tracing.md) says what the title does: its traversal loops are ordinary compute code
over structures in the console GPU's own node format, built by the title's `XboxBvhBuilder.dll`. This path does not
emulate that. It does two things instead:

1. **The builder's calls become host DXR builds (`crates/victory-gpu/src/dxr*`).** `victory-hle`'s
   `modules/bvh_builder.rs` checks the seven exports of the title's `XboxBvhBuilder.dll` and wraps the build, copy
   and rehydrate calls. Each batch is captured, the title's list is cut at the call (`list::queue_dxr`; with
   `VICTORY_THIN=1` one more stream op), and the host sends the batch to a sidecar right after the part that
   produced its inputs, on the same queue: bottom levels from the title's triangles, top levels from its
   instances (patched to host addresses, `dxr/patch.hlsl`), compaction, copies and rehydration. A top level is
   reused in place where it can be. A title view of a structure becomes a view of the sidecar's top level with the
   same guest address (`descriptor/host/native.rs`; the empty one until it is built), and those slots are pointed
   at the newest one before each submission.
2. **The traversal loops become `RayQuery` (`crates/victory-shader/src/emit/rayquery_*`, `ray_query.rs`).** A
   recognizer finds the title's traversal loops in a trace program (the GFX10 stack loops over 64- and 32-bit box
   nodes, a shared top-level stack, opaque, front/back tracking, AnyHit) and proves what the loop reads and writes;
   a recognized loop is lowered to an SM 6.6 inline ray query against the sidecar's top level (root SRV slots
   249-251, the `RAYTRACING_1_1` flag). What it does not prove stays the software loop. A program the RT
   translation refuses is translated as with the switch off, so turning it on never drops a program.

**Compressed index streams.** Most of the title's geometry gives the builder an R16_TYPELESS "index buffer" that
is a compressed meshlet stream, not indices. `VICTORY_NATIVE_RT_DECODE=1` expands it on the card
(`dxr/decode.hlsl`) into R32 indices, every read bounds-checked and every triangle checked (a bad one becomes
(0, 0, 0) and is counted). Without it those builds are refused (fail closed). The layout, little endian:

| at | what |
|---|---|
| 0 | u16 clusters, u16 flags (not needed to decode) |
| 4 | u32 triangles (= index count / 3) |
| 8 | u32 vertex-list entries |
| 12 | 16 bytes a cluster: u32 with vertices - 1 in bits 0-6 and triangles - 1 in bits 7-14; u32 with the vertex-list base (bits 0-15) and the triangle base (bits 16-31); 8 bytes not needed |
| 12 + 16 x clusters | a u32 a triangle: three local vertex numbers in bits 0-6, 7-13, 14-20, the cluster in bits 21-31 |
| then | the vertex list, u16 each: vertex = list[base of the cluster + local number] |

The vertices are 8 bytes: 4 x u16, x, y and z in words 1-3 as UNORM16 under the title's instance transforms
(`DECODE=1` binds them as R16G16B16A16_UNORM two bytes in). The tests build streams of this layout themselves; no
title data is in the repository.

**Memory.** The sidecar refuses an allocation when the process's card memory would pass its budget less
max(10 %, 1 GiB), or its own bytes `VICTORY_DXR_VRAM_CAP_MB`. With the sidecar on, the texture queue leaves it
room (`VICTORY_CARD_ROOM_FOR_DXR_MB`, 2 GB): without that the textures filled the card to 95 % of its budget and
late builds were refused. Every two seconds the log has the sidecar's counts (built, refused and why, decoded and
rejected triangles) and where its own bytes are (`own_mb`, `blas_live_mb`, `tlas_mb`, `scratch_mb`, ...).

## Turning it on

```
.\scripts\play-foxhound.ps1 -Exe ... -RayTracing
```

sets `VICTORY_NATIVE_RT=1`, `VICTORY_NATIVE_RT_DECODE=1` and `VICTORY_DXR_VRAM_CAP_MB=22000`. The run needs a card
and driver with DXR 1.1 (the host refuses to start without it when asked) and the title's `XboxBvhBuilder.dll`. The
shader cache keys on the switch, so the first run with it translates the trace programs again (the launcher's
prepare step does that). The light estimate (`VICTORY_AMBIENT`) stays as it is; compare with `VICTORY_AMBIENT=0`.

| variable | default | does |
|---|---|---|
| `VICTORY_NATIVE_RT=1` | off | the switch: the lift in the translator and the sidecar |
| `VICTORY_NATIVE_RT_DECODE=1` / `=idx` | off | decode the compressed index streams on the card; `idx`: indices only, vertices as named |
| `VICTORY_DXR_VRAM_CAP_MB` | 12800 | the most of the card the sidecar's own bytes take |
| `VICTORY_CARD_ROOM_FOR_DXR_MB` | 2048 | what the texture queue leaves for the sidecar (`0`: nothing) |
| `VICTORY_NATIVE_RT_FILTER=<id>,..` | all | lift only these programs (16 hex digits of the container's BLAKE3, or a part of its DXBC digest) |
| `VICTORY_NATIVE_RT_ANYHIT=1` | off | also lift traversals with an AnyHit body |
| `VICTORY_NATIVE_RT_TWO_PASS=0` | on | no two-pass (opaque, then non-opaque) candidate loop |
| `VICTORY_NATIVE_RT_FBT_TWOPASS=1` | off | the two-pass loop for front/back-tracking traversals too |
| `VICTORY_NATIVE_RT_REFIT=1`, `_REFIT_PERIOD=<n>` | off, 64 | refit dynamic bottom levels instead of building them again |
| `VICTORY_DXR_STRICT_TLAS=1` | off | no top level reused in place |
| `VICTORY_NATIVE_RT_DUMP_INDICES=<dir>[,<n>]` | off | diagnostics: write the first n typeless index streams and their vertices to `<dir>` (layout in `dxr/dump.rs`) |
| `VICTORY_NATIVE_RT_TYPELESS_AS_UINT=1` | off | a refuted experiment: typeless streams taken as plain indices, clamped (65 % of the triangles came out degenerate) |
| `VICTORY_WAVE_WHY=1` | off | the translator says per program what was lifted, and why not |

## Measured (RTX 4090, 24 GB, DLSS Quality, nothing else running)

| where | RT off | `-RayTracing` |
|---|---|---|
| city, standing (two runs each, alternating) | 23.6 / 23.9 fps | 18.4 / 18.3 fps (-23 %) |
| city, 10 minutes, with the texture room | | 18.5 fps; 517,225 structures built, 2,349 refused (0.45 %), own 1.9 GB |
| boat | | 26.5 fps; 319,883 built, 544 refused; picture clean |
| an interior (a house, standing) | 27.9 fps, the room black but for a lamp and the TV | 19.7 fps; 346,093 built, 0 refused; lit by its lamps and the window, soft shadows, geometry in place |

- 53 of the title's 64 trace programs are lifted to ray queries (the 46 VIctory-RTX lifts, the particles'
  collision program through the wave64 peel, the two deferred-gather programs, and two of the three traversals
  of the four screen-probe BVH traces). The rest stay software loops (with this layer's empty-structure answer:
  a miss), see below.
- The decoder: 1.49 billion triangles decoded in a city run, 0 rejected; all 200 streams of a dump decode
  (94,021 triangles, every index below the vertex count, every vertex used).
- No device hang or removal in any run.
- RT off: `victory translate --list` over the title's `shaders.rpf` gives the same 52,192 program lines (outcome
  and DXIL hash of every program) as FoxHound v0.8.1 without this code.

## Known gaps

- **17 of 64 trace programs are not lifted.** Two are refused for their LDS use (a later read of the group's
  shared memory might see the traversal's stack words; proving it cannot is not done). The rest are not
  recognized: AnyHit shapes, front/back tracking the recognizer does not take, ray flags it cannot prove, or
  scratch values of the traversal live through a later loop. Five shadow-mask programs do not translate at all,
  with RT on or off (a structure's descriptor used only as an address).
- **Cost.** About 5.4 fps in the city (-23 %).
- **Speckles.** A few warm single-sample spots of indirect light on dark surfaces (the denoiser leaves some).
- **Not ported from VIctory-RTX:** its paired-lane Wave64 form (this layer runs a console wave64 as two host
  waves with a lane a thread, so each lane's query is its own; the wave64 parity test runs all 64 lanes), the
  frame recorder's DXR packets, budget admission of title-buffer copies, reusable-list replay, and its software
  twin of the replay kernel.
- Measured on one card. Other vendors' DXR 1.1 should work but have not been tried.

## Off by default, and what it changes when off

With `VICTORY_NATIVE_RT` unset: no program is lifted (`rt_selected` is false, the lift plan empty), there is no
sidecar (`Host::dxr` is `None`, every submission is the `ExecuteCommandLists` it was), no title structure view is
treated differently, no native slot map is made, the shader cache key is unchanged and the thin stream never holds
a DXR op. What remains is one `OnceLock` check in `joinable` and in descriptor creation.

## Tests

- `cargo test --release -p victory-shader`: the recognizer and lowering, the wave64 fixture (all 64 lanes
  compared, on a card with SM 6.6), the RayQuery GPU tests and DXIL validation.
- `cargo test --release -p victory-gpu --lib -- dxr native_rt`: the sidecar on the card under the D3D12 debug
  layer (builds, compaction, top level, rehydrate, refit, inline traces, the decoder against synthetic streams
  with two corrupted triangles, steady rebuilds keeping the sidecar's memory flat).

The hardware tests skip without a card that has DXR 1.1.
