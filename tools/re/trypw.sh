#!/bin/sh
# usage: sh tools/re/trypw.sh TAG [seconds]: as try.sh, started from PowerShell so the exit code is
# Windows' own (an NTSTATUS such as 0xC0000409 for a fail-fast), printed as exit=0x........
cd "$(dirname "$0")/../.." && . tools/re/env.sh
export VICTORY_GPU_ADAPTER=hardware
powershell -NoProfile -Command "\$p = Start-Process -FilePath '${EXE:-$EXE_WIN}' -ArgumentList 'run','$GAME_WIN','--execute','--console','${CONSOLE:-series-x}','--unimplemented','zero' -RedirectStandardOutput 'D:\victory_artifacts\logs\victory_$1_run.log' -RedirectStandardError 'D:\victory_artifacts\logs\victory_$1_err.log' -NoNewWindow -PassThru; \$null = \$p.Handle; if (-not \$p.WaitForExit(${2:-100}000)) { \$p.Kill(); 'exit=timeout' } else { 'exit=0x{0:X8}' -f \$p.ExitCode }"
# A run ended by the timeout was killed: the pipelines it was making were not what ended it
# (`crates/victory-gpu/src/pipeline/library.rs` would leave them out from the next run on).
grep -qE "exit=(timeout|0x00000003)" /d/victory_artifacts/logs/victory_$1_try.txt 2>/dev/null && rm -f /d/victory_cache/pipelines/compiling.txt
