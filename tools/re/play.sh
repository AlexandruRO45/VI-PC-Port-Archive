#!/bin/sh
# usage: sh tools/re/play.sh TAG [seconds] [shots]: starts try.sh, presses Enter at the title,
# saves one screenshot a minute into logs/TAG_shot_N.jpg (env VICTORY_* passes through)
cd "$(dirname "$0")/../.." && . tools/re/env.sh
rm -f "$LIVE"/*
export VICTORY_LIVE="$LIVE_WIN"
(sh tools/re/${TRY:-try.sh} $1 ${2:-900} $TRY_ARG > /d/victory_artifacts/logs/victory_$1_try.txt 2>&1 &)
sleep 75
py -3 tools/re/live.py Enter wait=3 > /dev/null 2>&1
py -3 tools/re/live.py Enter wait=3 > /dev/null 2>&1
n=0
while [ $n -lt ${3:-12} ]; do
  n=$((n+1))
  py -3 tools/re/live.py wait=60 shot > /dev/null 2>&1 || break
  cp "$LIVE"/live_small.jpg /d/victory_artifacts/logs/$1_shot_$n.jpg 2>/dev/null
  tasklist | grep -qi victory.exe || break
done
while tasklist | grep -qi victory.exe; do sleep 5; done
cat /d/victory_artifacts/logs/victory_$1_try.txt
