# Experimental Foxhound BC7 build

The package contains a Windows x64 release build, the GCC O2 native BC7 DLL with LTO disabled, and the Microsoft-signed Direct3D 12 Agility runtime. It uses Windows' installed x64 Visual C++ runtime and UCRT. The optional Fortran endpoint kernel and x86-64 worker statistics routine remain available separately.

Use the package's launcher from PowerShell and point it at the title executable or its directory.

    .\Launch-Foxhound-Experimental.ps1 -Game 'D:\Games\MyCopy' -Backend TILL
    .\Launch-Foxhound-Experimental.ps1 -Game 'D:\Games\MyCopy' -Backend FRAN

Backend values are case-insensitive. FRAN is the default and selects the original Rust reference. TILL requests the C++ backend for BCPack BC7 requests. A native decode error falls back to Rust. Other formats use their existing paths. The executable links the bundled DLL, so keep it next to victory.exe when using either setting. Successful native decodes bypass the Rust reference counters. The DirectStorage BCPack log reports the selected backend and cumulative native success and fallback counts.

The launcher defaults to Series X, 1440p and DLSS off. It also accepts -SeriesS, -Resolution, -Dlss, -StreamlineDir, -FrameGen, and -NoPrepare. The first launch normally prepares shaders and pipelines. Use -CaptureBc7 to save samples from the existing BCPack capture hook for future comparison. This option creates a fresh capture subdirectory and may write up to 256 MiB of BCPack data locally. Leave it off during performance comparisons.

The launcher uses %LOCALAPPDATA%\FoxhoundExperimental for saves, caches, logs and capture files by default. To use a separate cache drive, pass -CacheDir with a dedicated directory outside the Foxhound checkout and outside the title folder. Experimental saves start separately from the regular Foxhound saves. The -Check switch verifies that launch files are present and prints the backend and runtime location without running the application.

To rebuild from the isolated checkout with the installed Rust and MSYS2 x64 UCRT64 compilers:

    .\scripts\build-foxhound-experimental.ps1 -AgilityDir .\target\diag\D3D12

The build script accepts -GccBin to locate GCC. It writes into target\experimental-build and target\foxhound-experimental. The standalone decoder checks are in crates\experimental-memory\tests\compare-reference.ps1.
