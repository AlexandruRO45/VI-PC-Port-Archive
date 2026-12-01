# Aggregate the VICTORY_BENCHMARK=1 trace for the same frame range in each run.
param(
    [Parameter(Mandatory)][string[]]$Log,
    [ValidateRange(0, [long]::MaxValue)][long]$FirstFrame = 0,
    [ValidateRange(0, [long]::MaxValue)][long]$LastFrame = [long]::MaxValue
)

if ($LastFrame -lt $FirstFrame) { throw 'LastFrame must be at least FirstFrame.' }
$culture = [Globalization.CultureInfo]::InvariantCulture

foreach ($file in $Log) {
    $path = (Resolve-Path -LiteralPath $file -ErrorAction Stop).Path
    $times = [Collections.Generic.List[double]]::new()
    $vramPeak = $commitFloor = $sharedPeak = $privateCommitPeak = $renderTexturesPeak = $null
    $budgetCrossings = $videoSamples = $over50 = $below15Fps = $over100 = 0
    $totalUs = 0.0
    $submissionFrames = $submissionCpu = $submissionCopies = 0
    $draws = $drawFrames = 0.0

    $stream = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
    $reader = [IO.StreamReader]::new($stream)
    try {
        while ($null -ne ($raw = $reader.ReadLine())) {
            if (!$raw.Contains('victory_gpu::benchmark')) { continue }
            $line = $raw -replace '\x1b\[[0-?]*[ -/]*[@-~]', ''
            if ($line -notmatch '\bframe=(\d+)') { continue }
            $frame = [long]$Matches[1]
            if ($frame -lt $FirstFrame -or $frame -gt $LastFrame) { continue }
            if ($line -match '\bintervals_us=([\d,]+)') {
                foreach ($value in $Matches[1].Split(',')) {
                    $us = [double]::Parse($value, $culture)
                    $times.Add($us)
                    $totalUs += $us
                    if ($us -gt 50000) { $over50++ }
                    if ($us -gt (1e6 / 15)) { $below15Fps++ }
                    if ($us -gt 100000) { $over100++ }
                }
            } elseif ($line -match '\blocal_budget_mib=(\d+) local_use_mib=(\d+) shared_budget_mib=\d+ shared_use_mib=(\d+)') {
                $budget = [long]$Matches[1]
                $local = [long]$Matches[2]
                $shared = [long]$Matches[3]
                $vramPeak = [Math]::Max($vramPeak, $local)
                $sharedPeak = [Math]::Max($sharedPeak, $shared)
                $videoSamples++
                if ($local -gt $budget) { $budgetCrossings++ }
                if ($line -match '\brender_textures_mib=(\d+)') {
                    $renderTexturesPeak = [Math]::Max($renderTexturesPeak, [long]$Matches[1])
                }
            } elseif ($line -match '\bavailable_commit_mib=(\d+)') {
                $commit = [long]$Matches[1]
                $commitFloor = if ($null -eq $commitFloor) { $commit } else { [Math]::Min($commitFloor, $commit) }
                if ($line -match '\bprocess_private_commit_mib=(\d+)') {
                    $privateCommitPeak = [Math]::Max($privateCommitPeak, [long]$Matches[1])
                }
            } elseif ($line -match '\bframes=([\d.]+).*\bsubmit_cpu_ms_per_frame=([\d.]+).*\bcopy_ms_per_frame=([\d.]+)') {
                $frames = [double]::Parse($Matches[1], $culture)
                $submissionFrames += $frames
                $submissionCpu += $frames * [double]::Parse($Matches[2], $culture)
                $submissionCopies += $frames * [double]::Parse($Matches[3], $culture)
                if ($line -match '\bdraws_per_frame=([\d.]+)') {
                    $draws += $frames * [double]::Parse($Matches[1], $culture)
                    $drawFrames += $frames
                }
            }
        }
    } finally { $reader.Dispose() }

    if ($times.Count -eq 0) { throw "No timed frames in the selected range of $path. Enable VICTORY_BENCHMARK=1 and info logs for victory_gpu::benchmark." }
    $times.Sort()
    $index = $times.Count - 1
    [pscustomobject]@{
        Log = $path
        FrameIntervals = $times.Count
        AverageFps = if ($totalUs -gt 0) { [Math]::Round($times.Count * 1e6 / $totalUs, 2) }
        DrawsPerFrame = if ($drawFrames -gt 0) { [Math]::Round($draws / $drawFrames, 1) }
        MedianMs = $times[[Math]::Round($index * 0.50)] / 1000
        P95Ms = $times[[Math]::Round($index * 0.95)] / 1000
        P99Ms = $times[[Math]::Round($index * 0.99)] / 1000
        Over50Ms = $over50
        Below15FpsFrames = $below15Fps
        Over100Ms = $over100
        PeakLocalMiB = $vramPeak
        PeakSharedMiB = $sharedPeak
        LowestCommitMiB = $commitFloor
        PeakPrivateCommitMiB = $privateCommitPeak
        PeakRenderTexturesMiB = $renderTexturesPeak
        OverBudgetSamples = $budgetCrossings
        VideoMemorySamples = $videoSamples
        SubmitCpuMsPerFrame = if ($submissionFrames) { [Math]::Round($submissionCpu / $submissionFrames, 3) }
        CopyMsPerFrame = if ($submissionFrames) { [Math]::Round($submissionCopies / $submissionFrames, 3) }
    }
}
