#!/bin/sh
# usage: sh tools/re/prebuild_all.sh [batch]: makes the host compute pipeline of every saved compute
# shader (victory_shaders2..5) into the run's pipeline library, `batch` per process; a batch whose
# process dies (the Iris Xe driver's compiler) is redone one shader per process.
B=${1:-25}
E=/d/victory_target/release/victory.exe
C='D:\victory_cache\shaders'
L=/d/victory_artifacts/logs/prebuild_all.txt
cd /d/victory_artifacts
ls victory_shaders5/*compute.cdxil victory_shaders4/*compute.cdxil victory_shaders3/*compute.cdxil victory_shaders2/*compute.cdxil 2>/dev/null \
  | awk -F/ '{h=substr($2,1,16); if (!(h in s)) {s[h]=1; print}}' > /d/victory_artifacts/prebuild_list.txt
: > $L
split -l $B /d/victory_artifacts/prebuild_list.txt /d/victory_artifacts/pb_chunk_
for chunk in /d/victory_artifacts/pb_chunk_*; do
  VICTORY_GPU_ADAPTER=hardware timeout 1200 $E prebuild "$C" $(cat $chunk) > $chunk.out 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "chunk $(basename $chunk) rc=$rc: one by one" >> $L
    for f in $(cat $chunk); do
      VICTORY_GPU_ADAPTER=hardware timeout 300 $E prebuild "$C" $f > /dev/null 2>&1
      echo "$f rc=$?" >> $L
    done
  else
    echo "chunk $(basename $chunk) ok $(grep -c '^made' $chunk.out)/$(wc -l < $chunk)" >> $L
  fi
  rm -f $chunk $chunk.out
done
echo done >> $L
