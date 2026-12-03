# AMD draw and compute path pairing

This note defines a short A/B run for #870 on an AMD adapter. The pair answers which
submitted calls reach recorded desktop work, which stop as a placeholder signature, and
which stop before a compute or draw pipeline. It does not change D3D command behavior.

## Why this pair

The runtime already reports three useful groups:

- `x2w-render indirect:` separates forwarded signatures from the
  `graphics-pipeline`, `compute-pipeline`, `placeholder-signature`, and `other` refusal
  buckets, by signature kind;
- `x2w-render compute dispatches:` gives the cumulative direct-compute outcomes; and
- `x2w-d3d12 direct-draw refusals:` gives the fixed reason for each direct draw that did
  not reach the desktop, keyed by pipeline.

`tools/startup/triage_run.py` previously rendered the indirect groups but left the direct
draw census in the raw log. The paired report now includes both. The two settings below
isolate the extra per-pipeline detail used by short runs. They do not change acceptance.

## Settings

Use the same package revision, console/OS choices, input script, storage seed, build, and
**pre-translated shader-cache seed** for both runs. Give each run its own copy of that seed
so neither run sees cache files written by the other.

| Run | Setting | Purpose |
|---|---|---|
| A | `X2W_INDIRECT_PIPELINE_KEYS` unset | Default behavior and a comparable baseline. |
| B | `X2W_INDIRECT_PIPELINE_KEYS=1` | Keeps every indirect pipeline key in the bounded census instead of the first eight per code and kind. |

Keep the run to 300 seconds and disable live translation. A run that translates pipelines
while it executes does not share a cache state with the next one. The diagnostic switch only
adds keyed logging and census work, so compare path totals and dominant causes. Do not use
the pair for frame-rate, pixel, or timing claims.

```powershell
$repo = (Get-Location).Path
$package = '<local package root>'
$input = '<fixed local input script>'
$storageSeed = '<optional local storage seed>'
$cacheSeed = '<pre-translated local shader cache>'
$runRoot = Join-Path $repo 'out/startup/amd-pair'

New-Item -ItemType Directory -Force (Join-Path $runRoot 'a'), (Join-Path $runRoot 'b') | Out-Null
Copy-Item -Recurse -LiteralPath $cacheSeed -Destination (Join-Path $runRoot 'a/cache')
Copy-Item -Recurse -LiteralPath $cacheSeed -Destination (Join-Path $runRoot 'b/cache')

$common = @(
    '--package', $package, '--console', 'x', '--gpu', 'amd', '--os', 'win11',
    '--seed-storage', $storageSeed,
    '--set', 'seconds=300', '--set', 'translate=false',
    '--set', "input_script=$input"
)

$env:X2W_INDIRECT_PIPELINE_KEYS = $null
& .\out\pe-env\Scripts\python.exe -B tools\startup\run_preset.py @common `
    --set "shader_cache=$runRoot/a/cache" --run-dir (Join-Path $runRoot 'a-run')

$env:X2W_INDIRECT_PIPELINE_KEYS = '1'
& .\out\pe-env\Scripts\python.exe -B tools\startup\run_preset.py @common `
    --set "shader_cache=$runRoot/b/cache" --run-dir (Join-Path $runRoot 'b-run')
Remove-Item Env:X2W_INDIRECT_PIPELINE_KEYS
```

Omit `--seed-storage` only when the run should start with empty storage. Omit
`input_script` only when a manual sequence is reproduced exactly on both sides. The package,
input, storage, and cache stay local; publish only the sanitized triage output.

```powershell
.\out\pe-env\Scripts\python.exe -B tools\startup\triage_run.py `
    (Join-Path $runRoot 'a-run/log') `
    --compare (Join-Path $runRoot 'b-run/log') `
    --shareable
```

## Reading the result

`ExecuteIndirect` rows show the submitted signature category. `forwarded` rows are calls
that reached desktop `Draw`, `DrawIndexed`, `Dispatch`, or `DispatchMesh`. `placeholder` and
`compute-pipeline` rows are refusals before that work. `Direct Draw Refusals` lists a named
reason for every direct draw that drew nothing, and `Compute Dispatch Refusals` names the
first logged direct-compute causes. The aggregate `translated draws` counter includes both
direct and indirect calls, so it is not a substitute for the per-path rows.

The paired report does not infer what an unrecorded call would have drawn. A refusal still
means the target was not changed by that call.

## Source-built verification

The existing indirect bucket fixture distinguishes
`placeholder/placeholder_signature`, `compute/no_compute_pipeline`, and a forwarded
`ExecuteIndirect` draw. The direct-draw census fixture records
`reason=no_pipeline_bound`, and both are covered by the startup runtime tests:

```powershell
ctest --preset dev --no-tests=error -j 1 -R '^(startup_draw_path_report_warp|startup_indirect_bucket_(placeholder|compute-pipeline)_warp|startup_indirect_draw_indexed_warp|startup_draw_clear_census_warp)$' -V
```

The fixture that cannot create its debug-layer callback returns 77. Report that separately.

## Source-built AMD result

Measured the four fixture modes above at implementation commit `fdad9f853`, on Windows
with an AMD Radeon RX 9060 XT (driver `32.0.32029.2010`). Run A left
`X2W_INDIRECT_PIPELINE_KEYS` unset. Run B set it to `1`. Both used the same executable and
the same empty shader-cache directory, and both were triaged with `--shareable`.

| Reported path | Run A | Run B |
|---|---:|---:|
| Forwarded indexed draws | 3 | 3 |
| Placeholder signatures | 1 | 1 |
| Compute-pipeline refusals | 1 | 1 |
| Direct draws refused as `no_pipeline_bound` | 1 | 1 |
| Graphics-pipeline refusals | 1 | 1 |
| Other indexed-draw refusals | 3 | 3 |

The fixture emitted no later 300-frame totals heartbeat, so the aggregate translated-draw
row was unavailable to this short measurement. The forwarded indexed count and the three
named refusal groups are the evidence here. The default fixture also performed and checked
its true indexed draws, so the forwarded row is recorded desktop work and not a marker.

These are source-built results, not a title-run measurement. They do not establish AMD
frame rate, pixels from a title, or that changing the diagnostic key sampling exposes more
work. No game files or raw logs are included.
