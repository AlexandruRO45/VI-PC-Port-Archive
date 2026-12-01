# Fetches MFG Unlocker, someone else's MIT-licensed mod (github.com/dashdogy/MFG-Unlocker), into a folder:
# by default %LOCALAPPDATA%\victory\mfg-unlocker. Run by `victory mfg install` after the user agreed; it is not
# meant to be run by hand (that command checks the file again and says what was done).
#
# It downloads, checks and puts the file in place. It does NOT load or enable the mod (see
# docs/MFG-INTEGRATION-PLAN.md). Release v1.7.2 is pinned: the zip and the DLL in it are checked against the
# SHA-256 values the mod's author published with that release; anything else is not kept. Only
# MFGUnlocker.dll and its licence and notice files are taken from the zip.
#
#   -To <folder>        where MFGUnlocker.dll goes (required)
#   -Package <zip>      use a zip already on this PC instead of downloading (it must be the v1.7.2 zip)
#   -Url <url>          download from another address (the zip must still be the v1.7.2 zip)
#
# Adapted from trustno1-coder/VIctory-NVIDIA, scripts/get-mfg-unlocker.ps1 (GPL-3.0-or-later).
param(
    [Parameter(Mandatory = $true)][string]$To,
    [string]$Package = '',
    [string]$Url = ''
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$version = '1.7.2'
# From the release's SHA256SUMS.txt (also GitHub's own digest of the zip). Must match PINNED in apps\victory\src\mfg.rs.
$zipHash = 'E002D624E3E7BA5CEDAB7211043C096FE8F555C30FF43500235A0686C7893F22'
$dllHash = 'A9B1C01727FA72763BEF8F604E44EC165CE1C98272DE00719572B766A11CF28F'
if (-not $Url) { $Url = "https://github.com/dashdogy/MFG-Unlocker/releases/download/v$version/MFGUnlocker-v$version.zip" }

$target = Join-Path $To 'MFGUnlocker.dll'
$zipPart = Join-Path $To "MFGUnlocker-v$version.zip.part"
$dllPart = "$target.part"

New-Item -ItemType Directory -Force $To | Out-Null
try {
    if ($Package) {
        if (-not (Test-Path -LiteralPath $Package -PathType Leaf)) { throw "the package $Package does not exist" }
        Write-Output "Using the package $Package (no download)."
        Copy-Item -LiteralPath $Package $zipPart -Force
    } else {
        Write-Output "Downloading MFG Unlocker v$version from $Url (about 5 MB)."
        if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
            & curl.exe --location --fail --silent --show-error --connect-timeout 20 --output $zipPart $Url
            if ($LASTEXITCODE -ne 0) { throw "the download failed (curl exit code $LASTEXITCODE)" }
        } else {
            Invoke-WebRequest -Uri $Url -OutFile $zipPart -UseBasicParsing -TimeoutSec 120
        }
    }
    $hash = (Get-FileHash -LiteralPath $zipPart -Algorithm SHA256).Hash
    if ($hash -ne $zipHash) { throw "the zip is not the v$version release (SHA-256 $hash); nothing kept" }

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($zipPart)
    $docs = @()
    try {
        $entry = $zip.Entries | Where-Object Name -eq 'MFGUnlocker.dll' | Select-Object -First 1
        if (-not $entry) { throw 'the zip has no MFGUnlocker.dll; nothing kept' }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dllPart, $true)
        $hash = (Get-FileHash -LiteralPath $dllPart -Algorithm SHA256).Hash
        if ($hash -ne $dllHash) { throw "MFGUnlocker.dll is not the v$version file (SHA-256 $hash); nothing kept" }
        # Its licence and notices, each under its own base name (Intel's XeSS data in it is under Intel's licence).
        foreach ($name in 'LICENSE', 'LICENSE.txt', 'LICENSE.md', 'NOTICE.md', 'NOTICE.txt', 'README.md', 'README.txt') {
            $doc = $zip.Entries | Where-Object Name -eq $name | Select-Object -First 1
            if ($doc) { [IO.Compression.ZipFileExtensions]::ExtractToFile($doc, (Join-Path $To $name), $true); $docs += $name }
        }
    } finally { $zip.Dispose() }
    Move-Item -LiteralPath $dllPart $target -Force
    Write-Output ('MFGUnlocker.dll v{0}, {1:N1} MB, checked against the published SHA-256, in {2}' -f $version, ((Get-Item -LiteralPath $target).Length / 1MB), $To)
    if ($docs.Count) { Write-Output "Kept beside it: $($docs -join ', ')" }
    else { Write-Output 'The zip carries no licence file: MIT, github.com/dashdogy/MFG-Unlocker/blob/main/LICENSE' }
} finally {
    Remove-Item -LiteralPath $zipPart -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $dllPart -Force -ErrorAction SilentlyContinue
}
