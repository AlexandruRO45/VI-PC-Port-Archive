# Builds and runs the launcher's tests (launcher\LauncherTests.cs with launcher\Launcher.cs, as a console
# program) with the .NET Framework's C# compiler. Not part of the release.
#   .\scripts\test-launcher.ps1
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path $csc)) { throw "No $csc (the .NET Framework 4 compiler)." }
$out = Join-Path $repo 'target\launcher-tests'
New-Item -ItemType Directory -Force $out | Out-Null
$exe = Join-Path $out 'LauncherTests.exe'
& $csc -nologo -target:exe -platform:x64 -main:Foxhound.LauncherTests "-out:$exe" -r:System.dll -r:System.Drawing.dll -r:System.Windows.Forms.dll `
    (Join-Path $repo 'launcher\Launcher.cs') (Join-Path $repo 'launcher\LauncherTests.cs')
if ($LASTEXITCODE -ne 0) { throw 'the launcher tests did not compile' }
& $exe
if ($LASTEXITCODE -ne 0) { throw 'launcher tests failed' }
