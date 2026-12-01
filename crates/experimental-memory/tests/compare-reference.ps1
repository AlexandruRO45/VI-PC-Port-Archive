$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $out = 'target/native-check'
    New-Item -ItemType Directory -Force $out | Out-Null
    gcc -std=c17 -O2 -fno-lto -Wall -Wextra -Werror -c native/memory.c -o "$out/decode.o"
    if ($LASTEXITCODE) { throw 'C bridge build failed' }
    g++ -std=c++17 -O2 -fno-lto -Wall -Wextra -Werror -shared -static-libgcc -static-libstdc++ native/bc7_entropy.cpp native/bc7_blocks.cpp "$out/decode.o" -o "$out/fox_bc7_entropy.dll"
    if ($LASTEXITCODE) { throw 'Native DLL build failed' }
    rustc +1.98.1 --edition 2024 --crate-name experimental_memory --crate-type rlib --cfg 'feature="native-entropy"' src/lib.rs -o "$out/libexperimental_memory.rlib"
    if ($LASTEXITCODE) { throw 'Native dispatch build failed' }

    $file = '../victory-formats/src/bcpack.rs'
    $reference = Get-Content -Raw -LiteralPath $file
    $tables = (Resolve-Path -LiteralPath '../victory-formats/src/bcpack-tables.bin').Path
    $include = 'include_bytes!(r"' + $tables + '")'
    $reference = $reference.Replace('include_bytes!("bcpack-tables.bin")', $include)
    $fixtures = (Get-Content -Raw -LiteralPath tests/reference_fixtures.inc).Replace('BUILTIN_BYTES', $include)
    $reference.Insert($reference.LastIndexOf('}'), $fixtures + [Environment]::NewLine) |
        Set-Content -Encoding utf8 -LiteralPath "$out/reference_test.rs"
    rustc +1.98.1 --edition 2024 --test -O "$out/reference_test.rs" --extern "experimental_memory=$out/libexperimental_memory.rlib" -o "$out/reference_test.exe"
    if ($LASTEXITCODE) { throw 'Reference fixture build failed' }
    if ($env:FOX_BC7_BENCH) {
        & "./$out/reference_test.exe" native_dispatch_matches_full_decode_and_falls_back --nocapture
    } elseif (Test-Path Env:VICTORY_BC7_NATIVE) {
        & "./$out/reference_test.exe" --nocapture
    } else {
        & "./$out/reference_test.exe"
    }
    if ($LASTEXITCODE) { throw 'Reference comparison failed' }
} finally {
    Pop-Location
}
