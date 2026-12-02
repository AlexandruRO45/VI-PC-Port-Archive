#Requires -Version 7.0
# An ABBA comparison of the D3D12 runtime in game (docs/measuring_fps.md, section 3): gate runs
# (scripts\game-gate.ps1) in a balanced order, then tools\d3d12_ab_compare.py over the measured ones.
#
#   One exe, two settings (this checkout's exe, one data folder):
#     pwsh -NoProfile -File scripts\game-abba.ps1 -Game <dir> -DataTemplate <dir> -Out <dir> -Data <dir> -MoreA 'LEONIDA_X=0' -MoreB 'LEONIDA_X=1'
#   Two builds (each arm runs its own checkout's gate and exe, with a data folder of its own: their caches differ):
#     pwsh -NoProfile -File scripts\game-abba.ps1 -Game <dir> -DataTemplate <dir> -Out <dir> -CheckoutA <dir> -DataA <dir> -CheckoutB <dir> -DataB <dir>
#
# The order comes from `d3d12_ab_compare.py plan`: warm-up runs of each arm, discarded runs, then -Pairs pairs in
# ABBA order. A warm-up or discarded run whose gate fails stops everything at once: the measured runs would fail the
# same way. Each measured run is checked with `d3d12_ab_compare.py check`: its gate passed, its summary.json reads,
# the pipeline cache was warm before the measured window, its exe is the one its arm started with, and its arm's own
# -MoreA/-MoreB settings show in the runtime's settings line when the runtime writes one. A run that fails a check gets
# an ab-excluded.txt (the comparison leaves it out) and its slot runs again, -Retry times (1). Runs go to <Out>\runs;
# <Out> gets abba.json (the arms' inputs, what ran, what was left out and why), comparison.txt and comparison.json. A
# run into an -Out used before first deletes what the earlier one wrote there (runs, abba.json, comparison.*).
# Exit code: 0 with a comparison ("no clear difference" is one); 1 without one, either because the runs left do not
# give one (comparison.txt says why) or on an error (nothing compared).
# Options: -Pairs (4; 3 at least: the comparison needs 3 runs a side, or 4 pairs for a verdict from the pairs
# themselves), -WorldSeconds (300), -MaxMinutes (45), -More (both arms), -PlayArgs, -Python, -DryRun (prints the plan
# and every gate command, starts nothing). Two arms at 4 pairs and 300 s are 11 or 12 runs: about an hour.
param(
    [string]$Game = '',
    [string]$DataTemplate = '',
    [string]$Out = '',
    [string]$Data = '',
    [string]$DataA = '',
    [string]$DataB = '',
    [string]$CheckoutA = '',
    [string]$CheckoutB = '',
    [string]$MoreA = '',
    [string]$MoreB = '',
    [string]$More = '',
    [int]$Pairs = 4,
    [int]$WorldSeconds = 300,
    [int]$MaxMinutes = 45,
    [string]$PlayArgs = '',
    [int]$Retry = 1,
    [string]$Python = '',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$compare = Join-Path $repo 'tools\d3d12_ab_compare.py'
if (-not $Python) { $Python = (Get-Command python -ErrorAction Stop).Source }
$pwsh = (Get-Process -Id $PID).Path
# One spelling per folder: its full path without an ending separator, compared without case on Windows.
function Get-FolderPath([string]$Path) { [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath($Path)) }
$pathCase = if ($IsWindows) { [StringComparison]::OrdinalIgnoreCase } else { [StringComparison]::Ordinal }
$sep = [IO.Path]::DirectorySeparatorChar

foreach ($need in 'Game', 'DataTemplate', 'Out') {
    if (-not (Get-Variable $need -ValueOnly)) { throw "-$need is needed" }
}
if (-not $CheckoutA) { $CheckoutA = $repo }
if (-not $CheckoutB) { $CheckoutB = $repo }
$CheckoutA = Get-FolderPath (Resolve-Path $CheckoutA).Path
$CheckoutB = Get-FolderPath (Resolve-Path $CheckoutB).Path
$builds = -not [string]::Equals($CheckoutA, $CheckoutB, $pathCase)
if ($builds) {
    if (-not $DataA -or -not $DataB) { throw 'two builds need -DataA and -DataB: their caches differ' }
    if ([string]::Equals((Get-FolderPath $DataA), (Get-FolderPath $DataB), $pathCase)) {
        throw '-DataA and -DataB are one folder: two builds would share their caches'
    }
} else {
    if (-not $Data) { throw 'one exe with two settings needs -Data' }
    if (-not $MoreA -and -not $MoreB) { throw 'one exe and neither -MoreA nor -MoreB: the arms would be the same' }
    $DataA = $Data
    $DataB = $Data
}
# Refused before any run: 2 pairs are 2 runs a side, which never give a comparison, and only after an hour of runs.
if ($Pairs -lt 3) { throw '-Pairs is 3 or more: the comparison needs 3 runs a side (with fewer than 4 pairs it fits each side and a linear trend), and 4 pairs give a verdict from the pairs themselves' }
$Out = Get-FolderPath $Out
# This runner's own checkout too: in two-build mode it is neither arm's.
foreach ($checkout in $CheckoutA, $CheckoutB, (Get-FolderPath $repo)) {
    if (($Out + $sep).StartsWith($checkout + $sep, $pathCase)) { throw "-Out is inside a checkout: $Out" }
}
$root = Join-Path $Out 'runs'

$planArgs = @('-I', $compare, 'plan', '--pairs', $Pairs, '--json')
if (-not $builds) { $planArgs += '--switch' }
$planText = & $Python @planArgs | Out-String
if ($LASTEXITCODE) { throw "d3d12_ab_compare.py plan failed (exit $LASTEXITCODE)" }
$order = $planText | ConvertFrom-Json
$slots = @($order.warm_up_and_discarded | ForEach-Object { [pscustomobject]@{ Kind = ($_ -split ' ')[0]; Arm = ($_ -split ' ')[-1] } }) +
    @($order.measured | ForEach-Object { [pscustomobject]@{ Kind = 'measured'; Arm = $_ } })
"mode: $(if ($builds) { 'two builds' } else { 'one exe, two settings' }); $($slots.Count) runs, $Pairs pairs"

if (-not $DryRun) {
    # The run folders' names repeat from one run to the next: a folder kept from an earlier run into this -Out would
    # keep its ab-excluded.txt (a good run left out) and its data copy, and its comparison would pass for this one's.
    foreach ($old in $root, (Join-Path $Out 'abba.json'), (Join-Path $Out 'comparison.txt'), (Join-Path $Out 'comparison.json')) {
        if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Recurse -Force }
    }
}

# The arms' inputs, so that the record alone says how to run them again (each run's folder has its run.json too).
$record = [ordered]@{ schema = 'leonida-abba-run/1'; builds = $builds; pairs = $Pairs; world_seconds = $WorldSeconds;
    max_minutes = $MaxMinutes; retry = $Retry; more = $More; more_a = $MoreA; more_b = $MoreB; play_args = $PlayArgs; runs = @() }
$exes = @{}
$measured = @()
$index = 0
foreach ($slot in $slots) {
    $index++
    $own = if ($slot.Arm -eq 'A') { $MoreA } else { $MoreB }
    $settings = (@($More, $own) | Where-Object { $_ }) -join ';'
    $gate = Join-Path $(if ($slot.Arm -eq 'A') { $CheckoutA } else { $CheckoutB }) 'scripts\game-gate.ps1'
    $armData = if ($slot.Arm -eq 'A') { $DataA } else { $DataB }
    for ($attempt = 0; $attempt -le $Retry; $attempt++) {
        $label = '{0:00}-{1}-{2}' -f $index, $slot.Kind, $slot.Arm
        if ($attempt) { $label += "-retry$attempt" }
        $dir = Join-Path $root $label
        $gateArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $gate, 'run', '-Game', $Game, '-Data', $armData,
            '-DataTemplate', $DataTemplate, '-Name', $label, '-RunRoot', $root, '-RunDir', $dir, '-WorldSeconds', $WorldSeconds,
            '-MaxMinutes', $MaxMinutes, '-More', $settings, '-PlayArgs', $PlayArgs, '-Python', $Python)
        if ($DryRun) {
            "$index $($slot.Kind) $($slot.Arm): $gate run -Name $label -Data $armData -More '$settings'"
            if ($slot.Kind -eq 'measured') { $measured += "$($slot.Arm):$dir" }
            break
        }
        "run $index/$($slots.Count) $($slot.Kind) $($slot.Arm)$(if ($attempt) { ", again" })..."
        & $pwsh @gateArgs | Out-Host
        $gateExit = $LASTEXITCODE
        $runFile = Join-Path $dir 'run.json'
        if (-not (Test-Path $runFile)) { throw "the gate did not start $label (exit $gateExit)" }
        $meta = Get-Content $runFile -Raw | ConvertFrom-Json
        $exe = $meta.exe_sha16
        if (-not $exes.ContainsKey($slot.Arm)) { $exes[$slot.Arm] = $exe }
        $entry = [ordered]@{ position = $index; kind = $slot.Kind; arm = $slot.Arm; folder = $label; exe = $exe; commit = $meta.commit; left_out = $null }
        if ($slot.Kind -ne 'measured') {
            $record.runs += $entry
            # A warm-up or discarded run is not compared, but a gate that fails here (0 PASS, 1 FAIL, 2 ERROR) would
            # fail the measured runs after it too: stop now rather than an hour later with too few runs.
            if ($gateExit) { throw "$label failed its gate (exit $gateExit, its summary.json says why): stopped before the measured runs" }
            break
        }
        $checkArgs = @('-I', $compare, 'check', $dir, '--exe', $exes[$slot.Arm])
        foreach ($item in ($own -split ';' | ForEach-Object { $_.Trim() } | Where-Object { $_ })) { $checkArgs += @('--setting', $item) }
        $checkText = & $Python @checkArgs | Out-String
        if ($LASTEXITCODE) { throw "d3d12_ab_compare.py check failed on $label (exit $LASTEXITCODE)" }
        $why = ($checkText | ConvertFrom-Json).excluded
        $entry.left_out = $why
        $record.runs += $entry
        if ($why) {
            Set-Content (Join-Path $dir 'ab-excluded.txt') $why -Encoding utf8
            "  left out: $why"
            if ($attempt -lt $Retry) { continue }
        }
        $measured += "$($slot.Arm):$dir"
        break
    }
}

if ($DryRun) {
    "then: $Python -I $compare abba $($measured -join ' ')"
    exit 0
}
New-Item -ItemType Directory -Force $Out | Out-Null
$record | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $Out 'abba.json') -Encoding utf8
# Each output is used only once its command has succeeded: no empty comparison passes for one.
$json = & $Python -I $compare abba @measured --json | Out-String
if ($LASTEXITCODE) { throw "d3d12_ab_compare.py abba failed (exit $LASTEXITCODE): no comparison" }
$text = & $Python -I $compare abba @measured | Out-String
if ($LASTEXITCODE) { throw "d3d12_ab_compare.py abba failed (exit $LASTEXITCODE): no comparison" }
Set-Content (Join-Path $Out 'comparison.json') $json -Encoding utf8
Set-Content (Join-Path $Out 'comparison.txt') $text -Encoding utf8
$text
# Too few runs left, or unbalanced pairs: the files say why, and the exit code says there is no comparison.
if ($null -eq ($json | ConvertFrom-Json).result) { exit 1 }
exit 0
