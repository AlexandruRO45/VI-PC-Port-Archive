# Representative heavy-frame graphics trace

## Verified 720p title-side resolution

For the identified Series 1.0.2.1 executable, selecting 720p now changes the
title's early in-memory `uiResolution` width and height before the saved XML is
read. The same exact-build patch reduces both choices of its UI work-area
reserve from 82/64 MiB to 16 MiB. An unchanged reserve triggered the title's
own unused-work-area assertion. The original executable and title archives are
not edited; the loader validates the original instructions and applies the
patch to its derived image. Other builds and resolutions use the existing path.

The guarded RX 5700 XT run `rx5700-offline-20261129-023716Z` reached its
first world frame at frame 6,950 with 1280x720 PresentX planes and viewport,
no reported GPU removal, and zero observed TCP/UDP endpoints. The 30-second
world sample was still dark and tiled at a median 1.4 fps. It translated all
1,786 bound shader paths and made 231,461 texture views without a missing
format path, but recorded 7,675 shader-used Budget null buffer events and
draws missing root views. Its logs and captures are under `target/test-runs`.
This verifies true 720p rendering and a stable launch, not playable graphics
or 30 fps. A second one-minute run without a diagnostic environment flag,
`rx5700-offline-20261129-024821Z`, confirmed the automatic path and the
same network and GPU checks through the intro.

An A/B run with `-RootReuseOnly -RootPressureTrimMB 768 -RootSystemMB 4750`
(`rx5700-offline-20261129-025019Z`) reached the world at frame 6,043 without
GPU removal or observed network endpoints. It reduced Budget null buffer
events to 96 and unexpected draw-drop categories to zero. The captures were
still dark and tiled; median world speed was 0.9 fps with more draws per frame,
so these options remain experimental. Frame-time numbers between these runs
are not a matched-scene benchmark.

Run this from the repository root to capture the first sky writer after a
high-draw scene appears:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/test-rx5700-offline.ps1 `
  -Title 'C:\path\to\title.exe' -FidelityFX 'C:\path\to\FidelityFX\signedbin' `
  -Minutes 9 -Resolution 720p -PresentMax 1280x720 `
  -StreamMaxEdge 512 -BoundPriorityMips -RootSystemMB 4750 `
  -RootReuseOnly -RootPressureTrimMB 768 -FfxExposure 16 `
  -Ambient 1 -AmbientSky off -AmbientShade '0,0.6,0.1,0.45' `
  -WorldSeconds 60 -WorldMinDraws 5000 `
  -WorldCaptureOffsets '0,1,2,3,4,5,30,60' `
  -Capture348EOutput -Capture348EInputs -Capture348EOffset 1 -Coverage
```

The harness builds offline, verifies inbound and outbound blocks for the exact
loader executable, and sends Enter during startup. It monitors for one minute
after the first presented frame with at least 5,000 host draws. The output directory
under `target/test-runs` contains `frames/frame-*.png`, the immediate `348e-pre`
and `348e-post` format-10 scene-color readbacks, the three small bound sky and
depth input images, `stderr.log`, `monitor.csv`, `coverage.json`, and
`result.txt`.

For a file-path trace, add
`-LogFilter 'victory_hle::modules::files=debug,info'`. The default is
`info`; the filter is passed to `VICTORY_LOG` only for that guarded run.

`-Capture348EOffset 1` starts looking for shader 348e on the first frame **after** the
draw-count marker. The marker is recognized when its frame is presented, so
that frame's earlier dispatch cannot be captured by a marker-relative probe.
Offsets 2 through 120 start looking on a later frame. The first matching 348e
dispatch at or after the requested offset is captured once; the log records
its actual frame and offset. If none runs before the harness stops, no pre/post
snapshot is written and `result.txt` reports
`lighting_snapshot_captured=False`. Without `-Capture348EOffset`, the existing
first-348e-dispatch behavior is retained.

Compare `348e-pre` and `348e-post` from the same frame to bracket the first
green or black region. The pre image is the prior scene-color stage immediately
before this sky pass. A defect already present in `pre` comes from an earlier
writer or input; a defect first appearing in `post` implicates this sky pass
or its inputs. If the pre image is already corrupt, record the target resource
and its preceding writer sequence for a narrower follow-up capture. The saved
HDR preview PNGs are scaled separately to their own
99th-percentile brightness, so compare geometry and seams in the images and
use the logged raw `target values` for brightness. The high draw threshold
reduces intro false positives but does not prove gameplay has started. At a
slow frame rate later requested presented frames may be absent; capture
readbacks add overhead, so this run is not a performance benchmark.
