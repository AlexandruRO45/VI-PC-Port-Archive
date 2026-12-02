# Personal build script for RTX 5050 Laptop (8 GB) + Intel i5-13450HX (Raptor Lake / AVX2).
# Builds Foxhound.exe (C# launcher) and victory.exe optimized for this CPU (-C target-cpu=native),
# copies them into target\foxhound-rtx5050\ and updates Foxhound.exe / victory.exe in the repo root.
param(
    [switch]$Fast,
    [switch]$Diag
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$cargoBin = Join-Path $env:USERPROFILE '.cargo\bin'
if (Test-Path $cargoBin) { $env:PATH = "$cargoBin;$env:PATH" }

# 1. Build Foxhound.exe launcher
& (Join-Path $PSScriptRoot 'build-launcher.ps1')
$launcherExe = Join-Path $repo 'target\launcher\Foxhound.exe'
if (-not (Test-Path $launcherExe)) { throw "Missing built launcher: $launcherExe" }

# 2. Build victory.exe for this machine's CPU
$sep = [char]0x1f
$env:CARGO_ENCODED_RUSTFLAGS = "-C${sep}target-cpu=native"

Push-Location $repo
$ErrorActionPreference = 'Continue'
try {
    if ($Diag) {
        & cargo build --profile diag --locked -p victory --features diagnostics
        $builtExe = Join-Path $repo 'target\diag\victory.exe'
    } elseif ($Fast) {
        & cargo build --release --locked -p victory
        $builtExe = Join-Path $repo 'target\release\victory.exe'
    } else {
        & cargo build --profile dist --locked -p victory
        $builtExe = Join-Path $repo 'target\dist\victory.exe'
    }
    $code = $LASTEXITCODE
} finally {
    Pop-Location
    Remove-Item Env:CARGO_ENCODED_RUSTFLAGS -ErrorAction SilentlyContinue
    $ErrorActionPreference = 'Stop'
}

if ($code -ne 0) { throw "cargo build failed with exit code $code" }
if (-not (Test-Path $builtExe)) { throw "Missing built binary: $builtExe" }

# 3. Stage outputs into target\foxhound-rtx5050 and update repo root binaries
$stageDir = Join-Path $repo 'target\foxhound-rtx5050'
New-Item -ItemType Directory -Force $stageDir | Out-Null
Copy-Item -Force $launcherExe, $builtExe $stageDir
Copy-Item -Force $launcherExe (Join-Path $repo 'Foxhound.exe')
Copy-Item -Force $builtExe (Join-Path $repo 'victory.exe')

Get-Item (Join-Path $repo 'Foxhound.exe'), (Join-Path $repo 'victory.exe') |
    ForEach-Object { '{0,12:N0}  {1}  {2}' -f $_.Length, (Get-FileHash $_.FullName -Algorithm SHA256).Hash, $_.Name }
