# Bounded frame profiling

On Windows, use a diagnostics build (`cargo build --profile diag -p victory
--features diagnostics`). Set `VICTORY_FRAME_TRACE` to an absolute output
directory outside the source tree. The trace observes the host swap chain's
base Present calls, including captures with frame generation enabled. Generated
frames aren't counted. A successful Present means DXGI accepted the call; it
doesn't establish when a frame reached the display.

| Environment variable | Effect |
| --- | --- |
| `VICTORY_FRAME_TRACE_FRAMES` | Capture this many intervals between base Presents (default 12, clamped to 1–20). |
| `VICTORY_FRAME_TRACE_WARM_S` | Minimum time since the first host Present before eligibility (default 30 seconds). |
| `VICTORY_FRAME_TRACE_MIN_DRAWS` | Minimum recorded draw-count delta for each of two consecutive eligible Presents (default 0). The delta is a workload proxy; recording workers can straddle frame boundaries. |
| `VICTORY_FRAME_TRACE_ARM=1` | Wait for an `arm.flag` file in the output directory. The request remains eligible after an arbitrarily long wait. Remove the flag before launching if it is left over from an earlier run. |
| `VICTORY_FRAME_TRACE_AUTO_S` | In manual mode, also arm automatically this many seconds after the first base Present. If unset, only `arm.flag` arms the trace. |
| `VICTORY_FRAME_TRACE_FALLBACK_S` | After a manual request, start at the next eligible Present even without the draw threshold (default 60 seconds). |
| `VICTORY_FRAME_TRACE_GPU_SAMPLES=1` | Also bracket selected operations inside direct lists. Normally about one in 128 draw, dispatch, indirect, transition and readback operations are sampled. Compare/hash and prelude upload brackets are sampled up to the same overall limit. This mode is disabled when `VICTORY_GPU_TIMING` is enabled. |

After triggering, the capture stops at the frame limit or after three seconds,
even if Presents stall. The trace keeps up to 262,144 ordinary events and
reserves space separately for all frame and Present status markers. Submission
timestamps have 768 slots; in-list samples have 2,048. Capture export does not
wait for the GPU. A query result may be absent if its completion fence has not
retired before export. When the legacy `VICTORY_TIMELINE` is also set, the
bounded capture takes precedence.

Each run gets its own directory containing `timeline.json` (Chrome trace or
Perfetto), `timeline.txt`, and `status.txt`. The status records the reason for
stopping, the number of captured intervals, dropped events, and submission
timestamp coverage. If available, `gpu-samples.tsv` contains the category,
associated submission fence, and start and end ticks on the same calibrated
Windows performance counter used by `timeline.json`. The files contain timing
and diagnostic metadata and may include process addresses and symbols. The
bounded recorder does not request frame images, shader dumps, or replay data.

Run `python scripts/profile-frame-trace.py <run directory>` for frame interval
counts and per-category sample distributions. A sample is assigned to an
interval only if the entire bracket falls inside it. The status and draw-count
delta at the ending boundary determine whether an interval is classified as
shown and above the threshold. In-list brackets can include overlap or queue
bubbles and perturb scheduling; their durations do not isolate shader stages
or establish aggregate GPU cost.
