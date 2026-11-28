#!/bin/sh
# usage: sh tools/re/burst.sh TAG [seconds] [bursts] [every]: starts ${TRY:-try.sh}, presses Enter at the
# title, and every EVERY seconds saves a burst of 24 frames in a row into logs/TAG_burst/b<k>_<i>.png
# (for flicker); env VICTORY_* passes through
cd "$(dirname "$0")/../.." && . tools/re/env.sh
L=$LIVE
rm -f $L/*
export VICTORY_LIVE="$LIVE_WIN"
OUT=/d/victory_artifacts/logs/$1_burst
rm -rf $OUT; mkdir -p $OUT
(sh tools/re/${TRY:-try.sh} $1 ${2:-300} $TRY_ARG > /d/victory_artifacts/logs/victory_$1_try.txt 2>&1 &)
sleep 30
k=0
while [ $k -lt ${3:-10} ]; do
  k=$((k+1))
  [ $k -eq 3 ] && py -3 tools/re/live.py Enter wait=1 > /dev/null 2>&1
  echo 24 > $L/shot
  sleep ${4:-20}
  for f in $L/live-*.png; do [ -f "$f" ] && mv "$f" $OUT/b${k}_$(basename $f); done
  tasklist | grep -qi victory.exe || break
done
while tasklist | grep -qi victory.exe; do sleep 5; done
