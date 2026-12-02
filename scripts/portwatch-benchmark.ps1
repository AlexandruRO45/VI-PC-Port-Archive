[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Exe,
    [ValidateRange(1, 60)][int]$Minutes = 5,
    [switch]$RayTracing
)

$ErrorActionPreference = 'Stop'
if (Get-Process victory -ErrorAction SilentlyContinue) {
    throw 'Close the existing ReVIctory session before starting a benchmark.'
}
$game = (Resolve-Path -LiteralPath $Exe).Path
$play = Join-Path $PSScriptRoot 'play.ps1'
$dir = Join-Path $env:LOCALAPPDATA 'revictory\benchmarks'
New-Item -ItemType Directory -Force $dir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$log = Join-Path $dir "portwatch-$stamp.log"
$report = Join-Path $dir "portwatch-$stamp.txt"

$job = Start-Job -ArgumentList $play, $game, $log, ([bool]$RayTracing) -ScriptBlock {
    param($PlayScript, $Game, $LogFile, $RT)
    & $PlayScript -Build diag -Console series-x -Fsr4K quality -FsrVersion 4 -RayTracing:$RT -Exe $Game -More @{
        VICTORY_OUTPUT = '3840x2160'
        VICTORY_PORT_CONSTANTS = '0'
        VICTORY_FSR_FRAMEGEN = '0'
        VICTORY_FILE_PHYSICAL = '0'
        VICTORY_FRAME_INTERVAL_MS = '0'
        VICTORY_PANEL = '1'
        VICTORY_BENCHMARK = '1'
        VICTORY_LOG = 'warn,victory_gpu::perf=info,victory_hle::modules::fidelityfx=info'
        VICTORY_LOG_FILE = $LogFile
    } *> $null
    if ($LASTEXITCODE) { throw "ReVIctory exited with code $LASTEXITCODE" }
}

try {
    Write-Host "Log: $log"
    [void](Read-Host 'Enter normal gameplay, then press Enter here to start timing')
    if ($job.State -ne 'Running') {
        Receive-Job $job
        throw 'ReVIctory stopped before the benchmark started.'
    }
    $start = [DateTimeOffset]::UtcNow
    $until = $start.AddMinutes($Minutes)
    $peakWorkingSet = 0L
    while ($job.State -eq 'Running' -and [DateTimeOffset]::UtcNow -lt $until) {
        $process = Get-Process victory -ErrorAction SilentlyContinue
        if ($process) { $peakWorkingSet = [Math]::Max($peakWorkingSet, $process.WorkingSet64) }
        Start-Sleep -Seconds 1
    }
    $finished = $job.State -eq 'Running'
    $end = [DateTimeOffset]::UtcNow
    if (-not (Test-Path -LiteralPath $log)) { throw 'No performance log was written.' }
    $lines = Get-Content -LiteralPath $log
    $samples = @($lines | ForEach-Object {
        if ($_ -match '^(\S+).* BENCH_SAMPLE fps=([\d.]+) res=3840x2160 vram_gib=([\d.]+)') {
            $time = [DateTimeOffset]::Parse($Matches[1], [cultureinfo]::InvariantCulture)
            if ($time -ge $start -and $time -le $end) {
                [pscustomobject]@{
                    Fps = [double]::Parse($Matches[2], [cultureinfo]::InvariantCulture)
                    Vram = [double]::Parse($Matches[3], [cultureinfo]::InvariantCulture)
                }
            }
        }
    })
    if (-not $samples) { throw 'No 4K performance samples were recorded in the timed interval.' }
    $fps = $samples.Fps | Measure-Object -Average -Minimum -Maximum
    $vram = $samples.Vram | Measure-Object -Maximum
    $dispatch = $lines |
        Select-String 'FidelityFX recorded the title.s temporal dispatch' |
        Select-Object -Last 1 -ExpandProperty Line
    @(
        'ReVIctory PortWatch benchmark'
        "Completed: $finished"
        "Requested profile: Series X, FSR 4 Quality, 3840x2160 output, frame generation off, RT $RayTracing"
        ('Timed duration: {0:F1} s' -f ($end - $start).TotalSeconds)
        "Samples: $($samples.Count) two-second FPS samples"
        ('Sample FPS average / low / high: {0:F1} / {1:F1} / {2:F1}' -f $fps.Average, $fps.Minimum, $fps.Maximum)
        ('Peak sampled VRAM: {0:F2} GiB' -f $vram.Maximum)
        ('Peak sampled process working set: {0:F2} GiB' -f ($peakWorkingSet / 1GB))
        "Observed FSR dispatch: $dispatch"
        'Use these figures only if the required settings were active throughout the run.'
    ) | Tee-Object -FilePath $report
    Write-Host "Report: $report"
    if ($finished) { [void](Read-Host 'Close the game normally, then press Enter here to exit') }
} finally {
    if ($job.State -eq 'Running') { Stop-Job $job }
    Remove-Job $job
}
