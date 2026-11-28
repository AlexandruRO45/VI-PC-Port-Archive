#!/bin/sh
# usage: sh tools/re/trydbg.sh TAG [seconds] CMDS: as try.sh, under cdb (first-chance exceptions passed on;
# at the first stop the commands in the file CMDS run: stacks to logs/victory_TAG_cdb.log)
cd "$(dirname "$0")/../.." && . tools/re/env.sh
export VICTORY_GPU_ADAPTER=hardware
CDB="/c/Program Files (x86)/Windows Kits/10/Debuggers/x64/cdb.exe"
timeout ${2:-100} "$CDB" -G -lines -y 'D:\victory_target\release' \
  -c "sxd *; sxd av; sxd eh; sxd ch; sxd gp; sxi ld; sxi ud; sxi ct; sxi et; sxi cpr; sxi epr; sxd ibp; sxi out; sxd bpe; sxe -c \"\" c0000409; sxe -c \"\" c0000374; g" \
  -logo "D:\victory_artifacts\logs\victory_$1_cdb.log" \
  "$EXE_WIN" run "$VICTORY_GAME_EXE" --execute --console ${CONSOLE:-series-x} --unimplemented zero < "$3" > /d/victory_artifacts/logs/victory_$1_run.log 2> /d/victory_artifacts/logs/victory_$1_err.log
echo exit=$?
