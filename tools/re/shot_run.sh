#!/bin/sh
# usage: [SHOT_DELAY=s] sh tools/re/shot_run.sh TAG CAPDIR [VAR=value ...]: runs the game with the best known
# settings plus the given VICTORY_* settings, waits for the cell scene, saves three pictures SHOT_DELAY seconds
# apart into D:/victory_artifacts/CAPDIR/live1..3.png (a title card may still cover the first), then ends the
# game (and forgets what it was compiling: a deliberate end).
cd "$(dirname "$0")/../.." && . tools/re/env.sh
tag=$1; cap=$2; shift 2
mkdir -p /d/victory_artifacts/$cap
rm -f /d/victory_artifacts/$cap/live*.png
export VICTORY_IGC_ALLOW=77a7af30c430cd16 VICTORY_CAPTURE="D:/victory_artifacts/$cap"
env TRY=trypw.sh CONSOLE=series-s VICTORY_MEMORY_GUARD=1024 VICTORY_MEMORY_GUARD_RAM=0 VICTORY_D3D12_BACKGROUND=0 \
  VICTORY_CARD_FETCH_INFLIGHT=1 VICTORY_INDIRECT_WINDOW=1 VICTORY_AMBIENT=constant:0.25 VICTORY_EXPOSURE_METER=3 \
  VICTORY_PAGE_WRITES=all "$@" sh tools/re/play.sh $tag 2400 40 > /dev/null 2>&1 &
sleep 120
L=/d/victory_artifacts/logs/victory_${tag}_err.log
# The 3D world: 4,000+ draws a frame at under 3 frames a second in the last three rate lines (the
# title cards and menus run at 30 with as many draws now and then).
for i in $(seq 1 400); do
  slow=$(sed 's/\x1b\[[0-9;]*m//g' $L 2>/dev/null | grep -a " fps, " | tail -3 \
    | awk '{for(k=1;k<=NF;k++){if($(k+1)=="fps,") f=$k; if($(k+1)=="draws/frame,") d=$k} if (f+0<3 && d+0>4000) c++} END{print c+0}')
  [ "$slow" -ge 3 ] && break
  tasklist | grep -qi victory.exe || { echo "$tag: game ended before the scene"; exit 1; }
  sleep 15
done
for k in 1 2 3; do
  # The first picture SHOT_DELAY seconds into the scene (60), the others SHOT_GAP apart (30).
  if [ $k -eq 1 ]; then sleep ${SHOT_DELAY:-60}; else sleep ${SHOT_GAP:-30}; fi
  tasklist | grep -qi victory.exe || break
  rm -f /d/victory_artifacts/$cap/live.png
  # (with VICTORY_DUMP_TARGETS=1 among the settings: the first picture's frame is listed and dumped too)
  [ $k -eq 1 ] && touch "$LIVE/targets"
  echo 1 > "$LIVE/shot"
  for i in $(seq 1 20); do [ -f /d/victory_artifacts/$cap/live.png ] && break; sleep 5; done
  cp /d/victory_artifacts/$cap/live.png /d/victory_artifacts/$cap/live$k.png 2>/dev/null
done
sed 's/\x1b\[[0-9;]*m//g' $L | grep -a " fps, " | tail -1 | cut -c28-120
taskkill //F //IM victory.exe > /dev/null 2>&1; sleep 3
rm -f /d/victory_cache/pipelines/compiling.txt
ls /d/victory_artifacts/$cap/live*.png
