# Reproduce the Mesh86 and pixel first-refusal census

This procedure counts first refusals from one immutable request capture with the repository's existing
`mesh86_translate.py` and `refusal_census.py` tools. It invokes `compile_dxil` separately for mesh and pixel
stages, then runs the combined request through `mesh86_translate.py`. Reports contain normalized categories and
opaque request keys only. Never add the capture, compiled shaders, stand-in logs or generated `out/` reports to
the repository.

## Inputs

Set paths to local directories:

```powershell
$beforeSrc = '<clean worktree at the before commit>'
$afterSrc = '<clean worktree at the after commit>'
$capture = '<read-only single-run X2W_SHADER_CACHE copy>'
$keyFile = '<one 16-digit request key per line; comments start with #>'
$dxcDir = '<DXC directory containing dxc.exe and dxcompiler.dll>'
$python = '<Python 3.11+ interpreter with requirements-dev.txt>'
$outRoot = '<absolute path under out/>'
```

The key file is required for the small scene subset. Without it, `-Limit N` gives a deterministic
lexicographic sample for a smoke test only. Do not describe that sample as the issue's corpus.

## Build both revisions

Run this once in each worktree (substitute the directory):

```powershell
Push-Location $beforeSrc
try {
    . .\tools\dev.ps1
    cmake --preset dev
    cmake --build --preset dev --target compile_dxil -- -j 6
} finally {
    Pop-Location
}
```

Repeat with `$afterSrc`. The two compiler paths should be
`$beforeSrc\out\build\dev\compile_dxil.exe` and `$afterSrc\out\build\dev\compile_dxil.exe`.

## Run the census

Pass the stand-in log used for the weights. Repeat `-Log` for additional logs. The script rejects a non-empty
output directory so that results from two revisions cannot be mixed accidentally.

```powershell
$beforeCompiler = Join-Path $beforeSrc 'out\build\dev\compile_dxil.exe'
$afterCompiler = Join-Path $afterSrc 'out\build\dev\compile_dxil.exe'

& $afterSrc\tools\startup\mesh86_pixel_census.ps1 `
    -Capture $capture `
    -Compiler $beforeCompiler `
    -Dxc $dxcDir `
    -Output (Join-Path $outRoot 'before') `
    -KeyFile $keyFile `
    -Revision '<before commit>' `
    -Log '<stand-in stderr>' `
    -Python $python

& $afterSrc\tools\startup\mesh86_pixel_census.ps1 `
    -Capture $capture `
    -Compiler $afterCompiler `
    -Dxc $dxcDir `
    -Output (Join-Path $outRoot 'after') `
    -KeyFile $keyFile `
    -Revision '<after commit>' `
    -Log '<stand-in stderr>' `
    -Python $python
```

The output contains `mesh-census.md`, `pixel-census.md`, `pair-census.md`, `summary.tsv`, their TSV key rows, the combined
`mesh86_translate.py` output and `inventory.json`. Use the first-refusal tables from the mesh and pixel reports
for the before/after comparison. The combined report describes end-to-end request progress and is not a
substitute for either stage-specific report.

Compare the two paired caches directly. `--cache` is the after capture and `--compare-cache` is the before
capture. The comparison counts only request keys present in both directories, lists keys found on one side only,
and reports transitions between the normalized first-refusal classes and `(translated)`:

```powershell
foreach ($stage in 'mesh', 'pixel', 'pair') {
    & $python -B $afterSrc\tools\startup\refusal_census.py `
        --cache (Join-Path $outRoot "after\$stage") `
        --compare-cache (Join-Path $outRoot "before\$stage") `
        --log (Join-Path $outRoot 'before\no-log.txt') `
        --shareable `
        --out-md (Join-Path $outRoot "compare-$stage.md")
}
```

The stage rows in each census keep zero-weight keys visible and show request, refused, translated and unknown
totals. A standalone mesh or pixel stage cache can prove `(translated)` with its non-empty `<key>.cso`. A paired
cache follows `mesh86_translate.pending_keys`: it requires the ready `<key>.mesh86.txt` and every expected stage,
including `<key>.ps.cso` when `req_<key>.ps86` is non-empty. A request with no `.fail` but incomplete output is
`(unknown / no result evidence)`. Use the paired key sets from one capture. A comparison between unrelated
caches is rejected as evidence by the `before-only` and `after-only` counts, even when their stage totals happen
to match.

## Smoke test without a key manifest

This proves the command path on one lexicographically first complete request. It is a plumbing check, not a
census:

```powershell
& $afterSrc\tools\startup\mesh86_pixel_census.ps1 `
    -Capture $capture `
    -Compiler $afterCompiler `
    -Dxc $dxcDir `
    -Output (Join-Path $outRoot 'smoke') `
    -Limit 1 `
    -Revision '<after commit>' `
    -Python $python
```

## Acceptance checks

1. Both `inventory.json` files name the intended compiler hash and revision.
2. Both runs select the same ordered keys from the same capture hash.
3. Mesh and pixel reports each contain the requested number of refused or translated keys.
4. A reported next refusal appears in both a normalized sample and a source-built regression before it is
   proposed as a new task.
5. Review the open issues and pull requests again before filing or claiming the next refusal.
