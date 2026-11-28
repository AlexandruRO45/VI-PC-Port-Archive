#!/bin/sh
# usage: sh tools/re/try.sh TAG [seconds]  (env VICTORY_* passes through)
cd "$(dirname "$0")/../.." && . tools/re/env.sh
export VICTORY_GPU_ADAPTER=hardware
timeout ${2:-100} target/release/victory.exe run "$VICTORY_GAME_EXE" --execute --console ${CONSOLE:-series-x} --unimplemented zero > /d/victory_artifacts/logs/victory_$1_run.log 2> /d/victory_artifacts/logs/victory_$1_err.log
echo exit=$?
sed 's/\x1b\[[0-9;]*m//g' /d/victory_artifacts/logs/victory_$1_err.log > /d/victory_artifacts/logs/victory_$1_clean.log
grep -a "frame presented" /d/victory_artifacts/logs/victory_$1_clean.log | tail -1 | cut -c28-
