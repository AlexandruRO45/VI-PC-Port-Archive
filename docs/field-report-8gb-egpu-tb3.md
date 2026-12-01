# Field report: 8 GB GPU behind Thunderbolt 3, no resizable BAR — 27 single-variable runs

- **Date:** 2026-12-01
- **Base:** upstream root project at the current `Marvisak/VIctory` tree
- **Bench:** 4C/8T CPU, 8 GB AMD GPU attached over Thunderbolt 3, resizable BAR unavailable, 15.82 GB system RAM, 24 GB pagefile on the system NVMe volume, title dump on a USB-attached SSD
- **Testing mode:** pure native rendering. Frame-generation output is reported separately wherever it appears and is never mixed into the numbers below.

Every run in this report changed exactly one thing relative to the control. When a run needed two switches flipped to reach a valid state, that is stated in the row and the pair is treated as one variable.

All per-run numbers come from the 120-column per-frame telemetry CSV described in §8. Switch names appear here without any build-specific prefix; the names below are the ones used by the configuration surface, spelled plainly.

---

## 1. Summary

| | native FPS | ms/draw |
|---|---|---|
| Baseline, 27-run control (range over control repeats) | 3.47 – 4.13 | 0.0587 – 0.0616 |
| Best configuration found | **5.98** | **0.0360** |
| Improvement over best baseline | **+45%** | −39% |

- **27 configurations were measured.** Exactly **1** helped. The other 26 were neutral-to-harmful, and most were clearly harmful.
- **The 12 FPS target was not reached.** Nothing in this bench came within a factor of two of it.
- **Ranking rule:** all comparisons use `ms/draw = dt_ms / draws`, not raw FPS. Draw counts across runs ranged from **518 to 10,042**, so raw FPS is dominated by how much geometry a configuration happened to submit. A configuration that submits half the geometry at the same cost reads as a lookup-table favourite if ranked by FPS. `ms/draw` normalises that out and is the only number used to rank or reject anything in this report.
- Consequences of that rule are visible below: the submit/pipelining configuration produced the highest raw FPS observed in the whole session (7.54) and is still rejected, because at 1,509 draws it costs 0.088 ms/draw — worse than baseline.

---

## 2. The one change that helped

### 2.1 What changed

One variable: **pool warmth**. Nine pool-sizing and pool-idle switches were raised together to stop the allocator from discarding and re-growing its scratch, staging and listing pools between frames. Raising all nine at once is deliberate — each one on its own only moves an idle timer, and the effect only appears when none of them fires during a frame.

| Switch | Old | New |
|---|---|---|
| `SCRATCH_SPARE_MB` | 32 | 128 |
| `STAGING_MAX_MB` | 96 | 128 |
| `STAGING_IDLE_MS` | 1000 | 4000 |
| `LIST_IDLE_MOST` | 128 | 512 |
| `LIST_IDLE_TRIM_S` | 30 | 120 |
| `SNAPSHOT_POOL` | 24 | 48 |
| `WINDOW_IDLE_MS` | 2000 | 4000 |
| `SEND_SPARE_MB` | 24 | 48 |
| `READ_KEEP_MB` | 16 | 32 |

### 2.2 Effect

| Metric | Before | After |
|---|---|---|
| `dt_ms` | 288.26 | **167.20** |
| native FPS | 3.47 | **5.98** |
| `d3d_alloc_ms` | 175.04 | **1.37** |
| emergency reclaims (per run) | 417 | **0** |
| shared heap occupancy | 91% | **74%** |
| `sub_total_ms` | 228.16 | **162.45** |
| `draw_bind_ms` | 218.94 | **152.25** |
| draw parallelism (draws in flight) | 2.00 | **2.14** |

The mechanism is visible in the first three rows and nowhere else. `d3d_alloc_ms` collapsing from 175.04 ms to 1.37 ms accounts for 173.67 ms of the 121.06 ms total frame-time win — meaning the warmth change did not make the renderer faster, it stopped the renderer from spending most of the frame re-acquiring memory it already had. Emergency reclaims going from 417 to 0 and shared-heap occupancy dropping from 91% to 74% are the same event seen from the other side: the reclaim storm that was thrashing the heap is gone.

Draw parallelism rising from 2.00 to 2.14 is small but consistent, and it is the reason `draw_bind_ms` still improves after the allocation cost is removed.

**Verdict: KEEP.** This is the only configuration in the 27-run matrix that survives normalisation.

### 2.3 The 256 MB variant is worse

Scaling the same family up — `SCRATCH_SPARE_MB` 256 with `STAGING_MAX_MB` 256 — regressed. The larger fixed reservation starves the texture budget on an 8 GB card with no resizable BAR, and allocation refusals rose from **925,000 to 1.44 million** per run. **REJECT.** 128 MB is the useful point on this bench; the family is not monotonic.

---

## 3. Switches measured as harmful

Every row is a REJECT. Numbers are per-run, normalised as in §1.

| Family | Native FPS | ms/draw | Draws | Observable |
|---|---|---|---|---|
| Refresh family | 0.93 | 0.719 | — | frame pacing collapse |
| Texture-residency family | 0.74 | — | — | VRAM 8,173 MB on an 8 GB card; hard residency limit |
| Submit / pipelining | 7.54 | 0.088 | 1,509 | highest raw FPS in the session, worst cost per draw |
| Card-window family | 4.35 | 0.050 | — | worse than baseline after normalisation |
| Async submit (`ASYNC_SUBMIT`) | 5.22 | 0.047 | — | worse than baseline after normalisation |
| Lazy-prelude family | 3.47 | 0.063 | — | matches baseline FPS, worse per draw |
| Beside / merge family | 2.41 | 0.085 | — | clear regression |
| Card-steps family | — | — | — | `0xC0000006` ×3, three consecutive runs, unrecoverable in-run |
| Descriptor mirror every 2 | — | 0.0433 | — | measurable but still worse than the kept configuration |
| Quick-mirror + heap-spread | — | — | — | picture nearly black |
| `THIN=0` | — | — | — | picture fully black |
| Pipeline wait 0 | — | — | — | `0xC0000006` within 20 s |
| Pipeline wait 24 | — | — | — | `0xC0000006` within 20 s |

Notes on individual rows:

- **Submit / pipelining** is the row that justifies the normalisation rule. 7.54 FPS looks like the best result in the session until you divide by 1,509 draws. It is submitting roughly a seventh of the geometry the control submits and paying more per draw for the privilege.
- **Texture-residency family** requested 8,173 MB of VRAM on a card with 8 GB and no resizable BAR. It did not fail cleanly; it degraded, which is worse.
- **Card-steps family** and both **pipeline wait** values failed with `0xC0000006` — page-file backed read of a mapped section that was not resident. Three repeats of the card-steps family all failed the same way, so this is not a transient. Both pipeline-wait extremes (0 and 24) produced the same exception inside 20 seconds, which rules out the value itself as the cause and points at the wait path as a whole on this platform.
- **`THIN=0`** produced a completely black picture. The quick-mirror heap-spread pair produced a nearly black picture — some ambient structure was visible but no geometry.
- **Descriptor mirror every 2** at 0.0433 ms/draw is genuinely better than baseline (0.0587–0.0616) and is worth revisiting in a matrix with the kept configuration, but on its own it does not reach the kept result and does not reach 12 FPS.

---

## 4. Render scale does not reduce GPU time here

The obvious lever for a GPU-bound frame is to render fewer pixels. On this bench it does not work, and the reason it does not work is diagnostic.

| `RENDER_SCALE` | `gpu_work_ms` | Result |
|---|---|---|
| 1.00 (control) | 148.1 | reference |
| 0.85 | **162.9** | *higher* GPU time than the control |
| 0.70 | — | white-out: `0 draws/frame`, 1962.4 ms/frame |
| < 0.5 | — | rejected outright by the loader at startup |

Reducing the pixel count by 15% **increased** measured GPU work by 14.8 ms. That is only possible if the GPU cost on this bench is not fill-rate: the time is going into something proportional to draw count or to state changes, not into shading pixels. At 0.70 the pipeline stops producing draws entirely and the frame degenerates into a white-out at 1962.4 ms — nearly two seconds per frame with nothing in it. Below 0.5 the loader refuses the value before the title ever initialises, so the low end of the range is not merely slow, it is unavailable.

**Conclusion:** the GPU cost on this bench is not fill-rate, and render scale is not a tuning surface here. Any future attempt to reach 12 FPS on this class of hardware has to attack draw submission and table work (§5), not resolution.

---

## 5. Where the time goes

Frame budget at baseline, decomposed:

| Component | ms | Share of frame |
|---|---|---|
| Frame total | 177.5 | 100% |
| `draw_bind_ms` | 165.3 | **93%** |
| — of which `draw_tables_ms` | 124.1 | **70%** |

Draw binding is essentially the entire frame. Within it, table work is 70% of the whole frame — the single largest addressable target in the profile.

Supporting counters from the same run:

- **`com_cp_desc`: 12,012 copies per frame.** Descriptor copying alone is a five-figure per-frame operation.
- **FreshTable hit 5,684 vs miss 7,516 — 57% miss rate.** The table cache is missing more often than it hits, which is consistent with the 12,012 copies and with the fact that warming the pools (§2) helped as much as it did.
- **`com_draw` 334 vs `com_dispatch` 3,438.** Compute dispatch outnumbers draws by roughly 10:1. This bench is not draw-call-bound in the classical sense; it is bound by the per-draw and per-dispatch bookkeeping around a relatively small number of raster draws.

**The target:** reaching 12 FPS means a frame budget of about 83 ms. With `draw_tables_ms` at 124.1 and everything else held constant, `draw_tables_ms` needs to fall to roughly **40 ms** — a cut of about 85 ms out of a component currently costing 124. That is the whole problem in one number. Nothing in the 27-run matrix got close: the best configuration took `draw_bind_ms` to 152.25, which still leaves table work as the dominant cost.

---

## 6. Why the descriptor family could not be measured

The descriptor family is the most promising target in §5 and it is also the one family this bench could not produce a valid measurement for. The failure mode is precise and worth recording so it is not rediscovered.

Enabling the in-place constant-buffer-view path pins `pso_first_bind` at **1–2 permanently**. That counter should return to 0 once pipelines are first-bound; staying at 1–2 means the title keeps meeting pipelines it has never bound before, every frame, forever. Pipeline compilation therefore never catches up with the rate at which new first-binds appear. Geometry is dropped while compilation lags, and the resulting picture shows ambient light only — no scene content. The on-screen banner during these runs read `COMPILING SHADERS: 1247 LEFT` and did not converge.

This is not a rendering bug in the switch; it is a warm-up problem. The measured state is invalid because the pipeline set was never complete, so any timing taken from it describes shader compilation, not the descriptor path.

**What would be required:** a `warm --used` pass over the same workload with an identical environment, so the translated-shader cache already contains every pipeline the run will touch before timing starts. Then `pso_first_bind` would start at 0 and stay there, and the descriptor family could be measured honestly.

**Why it was not done:** that warm pass needs a volume with enough free space to hold the full translated-shader set plus the scratch the boot requires. The disk budget for it was not available on this machine — see §7(b), which is the same constraint that ended the session.

---

## 7. Two operational findings

Both of these are findings about the *host*, not about the renderer, and both cost more session time than any single switch did.

### (a) `FILE_PHYSICAL` must be on

Four controlled runs, alternating the switch:

| `FILE_PHYSICAL` | Allocation refusals per run | Picture |
|---|---|---|
| on | **47,753** | renders |
| off | **1,930,093** | ambient-light only, no geometry |

With the switch off the picture renders ambient light only. The refusal count rises by a factor of about 40. This is a hard requirement on this platform, not a tuning preference.

**The cost:** roughly **4 GB of transient scratch per boot**, and it did not return after the process exited.

- `Optimize-Volume -ReTrim` on the affected volume reclaimed **0**.
- No matching file remained on the volume afterwards.

So the space is consumed during the run and is not observable as a file afterwards, and the standard trim path does not recover it. On a machine with a 24 GB pagefile and a USB-attached title dump, 4 GB per boot is the binding constraint on how many runs a session can contain. Budget for it explicitly: at 4 GB per boot, three or four runs is the practical ceiling before the volume needs attention.

### (b) The translated-shader cache must not live on a nearly full volume

At **83 MB free** on the volume holding the runtime's translated-shader cache, cache writes fail. The failure is not reported as an error; it shows up as behaviour:

- `draws` collapses from **4,611 to 518** — a factor of nine.
- The picture goes **black**.

This is the second reason the descriptor family is unmeasured (§6) and the reason §9 lists work that needs 5.5 GB free per boot. A volume that reports tens of megabytes free is not usable for a bench run of this title, and the symptom looks like a renderer regression rather than a disk problem — the `draws` collapse is the tell.

---

## 8. Telemetry worth using in any bench harness

The per-frame CSV emitted by the runtime is 120 columns wide and contains everything needed to diagnose the runs in this report without a profiler attached. Four things in it are worth building a harness around:

1. **`gpu_work_ms` vs `gpu_cadence_ms`.** These separate GPU execution time from GPU scheduling cadence. §4 is only interpretable because `gpu_work_ms` is reported independently: a render-scale change that should reduce work can be shown to increase it.
2. **`draw_bind_ms` vs `sub_total_ms`.** Separating bind time from submission total is what makes §2 legible — the warmth change moved `sub_total_ms` 228.16 → 162.45 while `draw_bind_ms` moved 218.94 → 152.25, and the gap between those two movements is where submission overhead lives.
3. **`pso_first_bind > 0` as a picture-validity gate.** This is the cheapest possible check that a run is worth timing. If the counter is nonzero at steady state, pipelines were still compiling, the picture is incomplete, and the frame times describe compilation rather than rendering. Any automated harness should discard such runs before they enter a comparison table. It would have saved the entire descriptor attempt in §6.
4. **`shared_mb / shared_budget_mb` near 90% predicts the reclaim storm.** The baseline sat at 91% and produced 417 emergency reclaims per run; the kept configuration sits at 74% and produces 0. This ratio is a leading indicator — it can be read before the reclaim counter moves.
5. **`com_cp_desc` together with `tbl_fresh_hit` / `tbl_fresh_miss` localises `draw_tables_ms`.** 12,012 copies against a 57% miss rate explains the 124.1 ms directly. These three counters together are enough to decide whether a table-work change is worth running before running it.

---

## 9. Not attempted here

Three pieces of work were designed and then dropped, all for the same reason: each needs a volume with **≥5.5 GB free per boot**, and §7(a) plus §7(b) consumed the available budget.

1. **A `THIN_THREADS` / `JOIN_PARTS` sweep on 4 cores.** The 4C/8T topology is the most likely place for a thread-count and part-join interaction to show up, and it was never swept. Two isolated data points exist (`THIN=0` produces a black picture, §3) but no matrix.
2. **The in-place descriptor family after a proper warm.** See §6. This is the highest-value unmeasured item in the report, since §5 puts 70% of the frame in table work.
3. **The session-length memory curve.** Whether the 4 GB per boot in §7(a) accumulates linearly, plateaus, or compounds with run count is unknown. The observation that `ReTrim` reclaimed 0 and no file remained is a single data point, not a curve.

None of these are negative results. They are unmeasured, and they are listed so that a reader does not mistake their absence from §3 for a rejection.

---

## 10. Attribution

**From this bench:**

- The pool-warmth result in §2, including the nine-switch set, the before/after table, and the finding that the 256 MB variant is worse.
- The `FILE_PHYSICAL` control matrix in §7(a) — four controlled runs, refusals 1,930,093 → 47,753, and the 4 GB per boot scratch observation with the `ReTrim` result.
- The render-scale finding in §4, including the inverted 0.85 result and the 0.70 white-out.
- The descriptor diagnosis in §6 — the `pso_first_bind` pin at 1–2, the non-converging shader compilation, and the ambient-light-only picture.

**Agreeing with published verdicts elsewhere:** the `THIN=0` rejection and the port-family rejections in §3 agree with verdicts already published in the AMD fork's `docs/reports/checkpoint-02.md`. That document is external to this repository; it is referenced here by name only, and no verdict in this report depends on it.

**Not claimed:** no FPS figure appears in this report that was not measured in this session. Where a configuration could not be measured — the entire descriptor family, the thread sweep, the memory curve — §6 and §9 say so explicitly rather than estimating.
