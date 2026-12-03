[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $Capture,
    [Parameter(Mandatory)] [string] $Compiler,
    [Parameter(Mandatory)] [string] $Dxc,
    [Parameter(Mandatory)] [string] $Output,
    [string] $KeyFile,
    [int] $Limit = 0,
    [string] $Revision = "unknown",
    [string[]] $Log = @(),
    [string] $Python = "python.exe"
)

$ErrorActionPreference = "Stop"
$toolDir = $PSScriptRoot
$translateTool = Join-Path $toolDir "mesh86_translate.py"
$censusTool = Join-Path $toolDir "refusal_census.py"

function Require-File([string] $Path, [string] $Name) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "$Name is not a file: $Path"
    }
    return (Resolve-Path -LiteralPath $Path).Path
}

$Capture = (Resolve-Path -LiteralPath $Capture).Path
$Compiler = Require-File $Compiler "Compiler"
$translateTool = Require-File $translateTool "mesh86_translate.py"
$censusTool = Require-File $censusTool "refusal_census.py"
if (-not (Test-Path -LiteralPath $Dxc)) {
    throw "DXC path does not exist: $Dxc"
}
$pythonCommand = Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1
$pythonPath = $pythonCommand.Source
foreach ($logPath in $Log) {
    if (-not (Test-Path -LiteralPath $logPath -PathType Leaf)) {
        throw "Log is not a file: $logPath"
    }
}

$Output = [IO.Path]::GetFullPath($Output)
if (Test-Path -LiteralPath $Output) {
    if (Get-ChildItem -LiteralPath $Output -Force | Select-Object -First 1) {
        throw "Output directory must be absent or empty: $Output"
    }
} else {
    New-Item -ItemType Directory -Path $Output | Out-Null
}

$requests = @{}
foreach ($file in Get-ChildItem -LiteralPath $Capture -File -Filter "req_*.m86") {
    if ($file.Name -match "^req_([0-9a-f]{16})\.m86$") {
        $requests[$matches[1]] = $true
    }
}
if ($requests.Count -eq 0) {
    throw "No req_<16 hex>.m86 requests found in $Capture"
}

if ($KeyFile) {
    $KeyFile = Require-File $KeyFile "KeyFile"
    $keys = @(Get-Content -LiteralPath $KeyFile |
        ForEach-Object { $_.Trim() } |
        Where-Object { $_ -and -not $_.StartsWith("#") })
    $invalid = @($keys | Where-Object { $_ -notmatch "^[0-9a-fA-F]{16}$" })
    if ($invalid.Count) {
        throw "KeyFile contains a value that is not a 16-digit hexadecimal key: $($invalid[0])"
    }
    $missing = @($keys | Where-Object { -not $requests.ContainsKey($_.ToLowerInvariant()) })
    if ($missing.Count) {
        throw "KeyFile names a request absent from the capture: $($missing[0])"
    }
    $keys = @($keys | ForEach-Object { $_.ToLowerInvariant() })
} else {
    if ($Limit -le 0) {
        throw "Pass -KeyFile for a fixed corpus or a positive -Limit for a labelled deterministic sample"
    }
    $keys = @($requests.Keys | Sort-Object | Select-Object -First $Limit)
}

$meshCache = Join-Path $Output "mesh"
$pixelCache = Join-Path $Output "pixel"
$pairCache = Join-Path $Output "pair"
foreach ($directory in $meshCache, $pixelCache, $pairCache) {
    New-Item -ItemType Directory -Path $directory | Out-Null
}

foreach ($key in $keys) {
    $base = Join-Path $Capture "req_$key"
    foreach ($suffix in ".m86", ".ps86", ".root", ".stream86") {
        $source = $base + $suffix
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
            throw "Request $key is incomplete; missing $(Split-Path -Leaf $source)"
        }
        Copy-Item -LiteralPath $source -Destination (Join-Path $pairCache (Split-Path -Leaf $source))
    }
    Copy-Item -LiteralPath ($base + ".m86") -Destination $meshCache
    Copy-Item -LiteralPath ($base + ".root") -Destination $meshCache
    Copy-Item -LiteralPath ($base + ".ps86") -Destination $pixelCache
    Copy-Item -LiteralPath ($base + ".root") -Destination $pixelCache
}

function Invoke-StageCompile([string] $Cache, [string] $Key, [string] $Profile, [string] $SourceSuffix) {
    $source = Join-Path $Cache ("req_$Key" + $SourceSuffix)
    $destination = Join-Path $Cache ("$Key.cso")
    $failure = Join-Path $Cache ("$Key.fail")
    $diagnostic = @(& $Compiler $Dxc $Cache $Profile $source $destination 2>&1 |
        ForEach-Object { $_.ToString() })
    $exitCode = $LASTEXITCODE
    if ($exitCode -eq 0 -and (Test-Path -LiteralPath $destination) -and
            (Get-Item -LiteralPath $destination).Length -gt 0) {
        Remove-Item -LiteralPath $failure -Force -ErrorAction SilentlyContinue
        return
    }
    $first = $diagnostic | Where-Object { $_.Trim() } | Select-Object -First 1
    if (-not $first) {
        $first = "compile_dxil exited $exitCode without a diagnostic"
    }
    Set-Content -LiteralPath $failure -Value $first -Encoding utf8
}

foreach ($key in $keys) {
    $rootPath = Join-Path $meshCache ("req_$key.root")
    $shaderProfile = & $pythonPath -B -c "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import mesh86_cache; flags, _ = mesh86_cache.root_constant_layout(Path(sys.argv[2]).read_bytes()); print('gfx1013-container-ms-texture-heap' if flags & 0x400 else 'gfx1013-container-ms')" $toolDir $rootPath
    if ($LASTEXITCODE -ne 0) {
        throw "Could not inspect root signature for $key"
    }
    Invoke-StageCompile $meshCache $key $shaderProfile.Trim() ".m86"
    Invoke-StageCompile $pixelCache $key "gfx1013-mesh86-ps" ".ps86"
}

$oldCompiler = $env:X2W_MESH86_COMPILER
$oldDxc = $env:X2W_MESH86_DXC
try {
    $env:X2W_MESH86_COMPILER = $Compiler
    $env:X2W_MESH86_DXC = $Dxc
    & $pythonPath -B $translateTool $pairCache --once --skip-failed |
        Set-Content -LiteralPath (Join-Path $Output "translate.log") -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        throw "mesh86_translate.py exited $LASTEXITCODE"
    }
} finally {
    $env:X2W_MESH86_COMPILER = $oldCompiler
    $env:X2W_MESH86_DXC = $oldDxc
}

$emptyLog = Join-Path $Output "no-log.txt"
Set-Content -LiteralPath $emptyLog -Value "" -Encoding utf8
$censusLogs = if ($Log.Count) { $Log } else { @($emptyLog) }

function Write-Census([string] $Cache, [string] $Stem) {
    $arguments = @(
        "--cache", $Cache,
        "--shareable",
        "--out-md", (Join-Path $Output "$Stem-census.md"),
        "--out-tsv", (Join-Path $Output "$Stem-census.tsv"),
        "--top", "40"
    )
    foreach ($logPath in $censusLogs) {
        $arguments += @("--log", $logPath)
    }
    & $pythonPath -B $censusTool @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "refusal_census.py failed for $Stem"
    }
}

Write-Census $meshCache "mesh"
Write-Census $pixelCache "pixel"
Write-Census $pairCache "pair"

function Test-OutputEvidence([string] $Cache, [string] $Key, [string] $Stage) {
    if ($Stage -eq "pair") {
        $ready = Join-Path $Cache ($Key + ".mesh86.txt")
        $mesh = Join-Path $Cache ($Key + ".ms.cso")
        $pixelSource = Join-Path $Cache ("req_" + $Key + ".ps86")
        $pixel = Join-Path $Cache ($Key + ".ps.cso")
        $meshReady = (Test-Path -LiteralPath $ready -PathType Leaf) -and
            (Test-Path -LiteralPath $mesh -PathType Leaf) -and (Get-Item -LiteralPath $mesh).Length -gt 0
        $pixelReady = (Get-Item -LiteralPath $pixelSource -ErrorAction SilentlyContinue).Length -eq 0 -or
            ((Test-Path -LiteralPath $pixel -PathType Leaf) -and (Get-Item -LiteralPath $pixel).Length -gt 0)
        return $meshReady -and $pixelReady
    }
    $output = Join-Path $Cache ($Key + ".cso")
    return (Test-Path -LiteralPath $output -PathType Leaf) -and (Get-Item -LiteralPath $output).Length -gt 0
}

$summary = @("stage`ttotal`ttranslated`trefused`tunknown")
foreach ($entry in @(@("mesh", $meshCache), @("pixel", $pixelCache), @("pair", $pairCache))) {
    $refused = @(Get-ChildItem -LiteralPath $entry[1] -File -Filter "*.fail").Count
    $translated = @($keys | Where-Object { Test-OutputEvidence $entry[1] $_ $entry[0] }).Count
    $unknown = $keys.Count - $translated - $refused
    $summary += "$($entry[0])`t$($keys.Count)`t$translated`t$refused`t$unknown"
}
$summary | Set-Content -LiteralPath (Join-Path $Output "summary.tsv") -Encoding utf8

$inventory = [ordered]@{
    revision = $Revision
    requests = $keys.Count
    selection = if ($KeyFile) { "key-file" } else { "sorted-limit" }
    compiler_sha256 = (Get-FileHash -LiteralPath $Compiler -Algorithm SHA256).Hash.ToLowerInvariant()
    dxc = (Get-Item -LiteralPath $Dxc).VersionInfo.FileVersion
}
$inventory | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Output "inventory.json") -Encoding utf8
Write-Output "wrote $($keys.Count) request records to $Output"
