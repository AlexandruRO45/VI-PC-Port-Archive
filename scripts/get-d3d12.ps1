# Fetches Microsoft's D3D12 Agility SDK runtime (D3D12Core.dll) for Windows 10.
#
# Windows 10's built-in Direct3D 12 stops at Shader Model 6.5 and refuses the root signatures with directly
# indexed descriptor heaps that every translated shader uses ("Unsupported bit-flag set (root signature flags
# c00)"). victory.exe exports D3D12SDKVersion and D3D12SDKPath (apps\victory\src\agility.rs), so Direct3D 12
# loads a newer runtime from a D3D12 folder beside it when there is one. Windows 11 needs none of this.
#
#   .\scripts\get-d3d12.ps1                 into agility\D3D12 (git-ignored; build-launcher.ps1 -Package copies it)
#   .\scripts\get-d3d12.ps1 -Dir <folder>   into <folder>\D3D12, e.g. the folder of your victory.exe
#
# The package comes from nuget.org (Microsoft.Direct3D.D3D12, about 20 MB); the DLL is kept only when it is
# validly signed by Microsoft. The version must match D3D12SDKVersion in agility.rs (1.620.x = 620).
param(
    [string]$Dir,
    [string]$Version = '1.620.2',
    [string]$Language
)
# `victory get-d3d12` runs an embedded copy of this script without a checkout.
if ($env:VICTORY_D3D12_MESSAGES) {
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    $d3d12Messages = $env:VICTORY_D3D12_MESSAGES | ConvertFrom-Json
    function Get-FoxhoundText([string]$Id) { $d3d12Messages.$Id -f $args }
} else {
    . (Join-Path $PSScriptRoot 'locale.ps1') -Language $Language
}
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
if (-not $Dir) { $Dir = Join-Path $repo 'agility' }
$target = Join-Path $Dir 'D3D12'
New-Item -ItemType Directory -Force $target | Out-Null

$url = "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/$Version/microsoft.direct3d.d3d12.$Version.nupkg"
$package = Join-Path ([IO.Path]::GetTempPath()) "microsoft.direct3d.d3d12.$Version.nupkg"
Write-Host (Get-FoxhoundText 'script.d3d12_fetch' $Version)
Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $package
try {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($package)
    try {
        foreach ($name in 'D3D12Core.dll', 'LICENSE.txt') {
            $path = if ($name -like '*.dll') { "build/native/bin/x64/$name" } else { $name }
            $entry = $zip.Entries | Where-Object FullName -eq $path
            if (-not $entry) { throw (Get-FoxhoundText 'script.d3d12_entry_missing' $path) }
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $target $name), $true)
        }
    } finally { $zip.Dispose() }
} finally { Remove-Item $package -ErrorAction SilentlyContinue }

$dll = Join-Path $target 'D3D12Core.dll'
$signature = Get-AuthenticodeSignature $dll
if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'O=Microsoft Corporation') {
    Remove-Item $dll -Force
    throw (Get-FoxhoundText 'script.d3d12_bad_signature' $signature.Status)
}
Write-Host (Get-FoxhoundText 'script.d3d12_signed' $dll ('{0:N1}' -f ((Get-Item $dll).Length / 1MB)) (Get-Item $dll).VersionInfo.FileVersion)
