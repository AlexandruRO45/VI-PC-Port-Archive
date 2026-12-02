# RTX 5060 8 GB, i5-12400F: where a 20-22 fps frame goes, and what did not help (2026-12-02)

One PC, one title build (1.0.2.1), Series S profile, 1080p output, DLSS Performance. AI-assisted (Claude): the
measurements were made by scripted runs and read by a model; every number below is from a log or a trace named in
the text. The scene is the same scripted walk each time (about 160 s of play from the start of the world), but
draws a frame still vary between runs (3.2k to 4.9k), and **two identical runs differ by up to 1.2 fps in the
median**, so read anything under about 1.5 fps as nothing.

| | |
|---|---|
| GPU | GeForce RTX 5060 8 GB (driver 617.42) |
| CPU / RAM | Core i5-12400F (6 cores, 12 threads, no slow cores), 32 GB, page file on (commit limit about 100 GB) |
| OS | Windows 11 26100 |
| Layer | this repository at v0.8.2 plus later commits cherry-picked by hand (the fork's `global-rework`), release build; diagnostics builds for the profiles |
| Frame generation | x2 **on** during these runs, so every fps below is *rendered* frames (the frame line's number) |

## Result

| | median | slowest sample | draws a frame |
|---|---|---|---|
| start of the session (v0.8.2 + the fork's changes) | 18.9 | 12.4 | 4015 |
| after cherry-picking about ten later upstream commits | 20 to 22 | 14.5 to 16.3 | 3200 to 4900 |
| first 5 to 10 s after entering the world | 9 to 14 | | 4500 to 4800 |
| dense street, 6k+ draws | 14 to 16 | | 6000+ |

This is where the README's table puts an 8 GB desktop card ("borderline, the low to mid 20s in busy scenes"), so
the question below is not "why is it slower than documented" but "is there anything left to find".

## Where the frame goes

**The card is not the wall.**

- `VICTORY_MESH_TEST=skip` (no mesh draw at all, so no world): the frame is still 37 ms (26 to 27 fps), with
  preparing 24 ms and landing 12 ms unchanged. `=scissor` (every mesh shader runs, one pixel rasterised): 19.2 fps,
  no change.
- `VICTORY_BARRIER_TEST=both` (no wait for earlier shader writes, neither the title's nor the clamp passes'):
  20.0 -> 20.9 fps.
- `nvidia-smi` during play: SM 2737 of 3090 MHz, P0, 78 to 85 % utilisation, **60 W of 145 W**: busy with many small
  commands, not with shader work.
- Command-level card time (diagnostics build, `VICTORY_GPU_TIMING=1 VICTORY_D3D12_DRED=1`, serial so it is
  overstated): 35 ms a frame; `ExecuteIndirect` 19.7 ms in 3951 commands, dispatches 9.4 ms in 1370, mesh draws
  3.8 ms in 626. The heaviest single pipeline is 2.0 ms, then 1.26, 1.25, 1.22: a long tail, no pass to leave out.
- `indirect::merge`: **0 of about 3950 executions a frame could join the one before** (about 2570 follow a change of
  the title's binding, about 1000 are of another kind or pipeline, 300 follow a recording call).

**The processor is saturated, not one thread.**

- Stack sampler (`VICTORY_PROFILE`, diagnostics build, 70 s of play, symbolised with the PDB: `scripts/perf/symprof.py`):
  the 16 busiest threads add up to about 6 cores of 6. The four list threads 40 to 46 s each of 70 (27 % of that in
  one wait), the submitting thread 39 s (about half of it waiting: 18 % in `shadow::wide` for its helpers, 4 % in the
  relay wait), one of the title's own threads 43 s.
- List threads: `State::bind` 59 % inclusive (`prepare_for` 45 %, `HostHeap::make_listed_into` 22 %, `draw::readable`
  13 %, `make_twinned` 13 %). 31.5k list calls and 134 ms of work a frame (all threads).
- `VICTORY_TIMELINE` (three frames of 34.6 ms): **about 27 ms of the chain is two of the title's own threads**
  (14.8 + 12.5 ms "outside our spans"); our part of the chain is about 7 ms. In a 58.6 ms frame the same two
  threads are 20 + 12 ms. In a 45 ms frame the chain is ours: copy refresh 9.7 ms, asking the write watch 4.2 + 2.5.

**The first seconds in the world** (9 to 10 fps for 5 to 10 s, every run): preparing 40 to 53 ms, copies 20 ms,
textures 37 MB a frame, the heap pass 9 ms. It is the load of the world, not pipelines: `victory warm --used`
(3851 pipelines, 296 s) did not remove it. Making a pipeline at its first draw is dear all the same: median 124 ms,
p90 1.7 s, p99 5.2 s, longest 11.9 s, and the cache's fingerprint changes with every build, so each new `victory.exe`
starts cold.

**Memory**: the working set goes from 7.9 GB to 19.9 to 20.5 GB on entering the world; 2.6 to 3 GB of physical RAM
is left free of 32.

## What did not move the median (same build, A/B of 200 s each)

| change | median / slowest |
|---|---|
| base, twice | 20.3 / 14.8 and 20.0 / 14.5 |
| `VICTORY_INDIRECT_BATCH=0` | 12.8 / 8.9 (worse: the clamp passes are needed) |
| `VICTORY_INDIRECT_WINDOW=0` | 17.6 / 6.0 |
| `VICTORY_UAV_FOLD=0` | 18.6 / 13.9 |
| `VICTORY_LATE_FENCE=1` (port of VIctory-xmem 9d72949, by hand) | 22.0 / 13.8 against 21.8 / 16.3 |
| `VICTORY_PRESENT_ASIDE=1` (a46a66e, by hand) | 19.4 / 9.8 against 17.3 / 13.6 (other routes, so no more than noise) |
| high priority class for the process | 23.4 / 15.3 against 22.9 / 11.4 |
| `VICTORY_PRIORITY_TIERS` 1,1,0 / 2,2,0 + high class / 1,1,-1 / 0,0,-2 | 21.6, 23.5, 19.6, 21.6 |
| `VICTORY_THIN_THREADS=3` | 22.2 / 14.3 |
| `VICTORY_SMALL_CULL=12` / `VICTORY_LOD_SCALE=0.08` / both | 20.1, 21.9, 21.9 (draws 4395, 4054, 4046 against 4130) |

Cherry-picked from this repository's `main` and kept (measured together, about +0.5 to +1.5 fps, inside the noise):
618da3c, 16f8d72, a53a646, d24e009, 00f40f9, 9c20cc1, 175568a, 2b18a0b, a46a66e (by hand, with c725ef3 and 5be6567),
and the lock-free refresh of 1902202 (by hand: it conflicted in one hunk of `host.rs`, where the fork's refresh filter differs).

## Questions

1. Has anyone a **steady 30 rendered fps without frame generation** in busy scenes on any card, and with which
   settings? The public clips of "60 fps" that I found were frame generation over about 30 rendered frames.
2. What are the title's two long threads (14.8 + 12.5 ms of the chain) doing, and is any of it ours, for example the
   write guards, the faults or the `VirtualProtect` calls inside their own work?
3. 31.5k list calls a frame, 134 ms: has anyone tried to keep a translated descriptor view across list recordings
   (`ListViews::made` is cleared by each recording, so every list makes the same views again) or to cut calls
   before they are translated?
4. On a 6-core/12-thread processor, is there a reason to expect fewer helper threads (list, wide, landing) to do better?
   `THIN_THREADS=3` and the priority tiers gave nothing here.

## In this change

- `scripts/perf/exp.py`: one benchmark run from a `.cmd` (set lines and the `victory.exe run` line) with
  `KEY=VAL` overrides, hidden, killed after N seconds, the frame lines with more than 1500 draws summarised
  (median, slowest, draws, preparing, copies, GPU wait, copying back). `FOXHOUND_GAME_DIR`,
  `FOXHOUND_BENCH_CMD`, `FOXHOUND_RUNS`.
- `scripts/perf/ab.py`: a series of such runs.
- `scripts/perf/symprof.py`: names the frames of a `VICTORY_PROFILE` file from the diagnostics build's PDB (dbghelp).
- `launcher/Launcher.cs`: a line of the launcher's "extra" field copied from a `.cmd` file (`set NAME=VALUE`) was read
  as the name `VICTORY_SET NAME` and did nothing, silently; it is now `NAME=VALUE`, and `rem` and `::` lines are
  comments. (Found because a launcher's `extra` field full of `set` lines had never applied.)

The fork's own changes that are not here (they sit on v0.8.2 and would need a rebase on `main`): the dirty-join of
micro ranges (33k -> 9k sends a frame), piece-level compare backoff, read-only memory cut out of the compare, placed
copies waiting only for their own flights (waits 20 to 49 ms -> 1.9 ms), the join of neighbouring copies between lists,
the mouse integrator, and a re-entrance guard in `merge_under_writes`. They are in `neversuptou/foxhound`, branch
`global-rework`; I can rebase any of them if the maintainers want it.
