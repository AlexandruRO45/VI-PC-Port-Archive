#!/bin/sh
# usage: sh tools/re/igcprobe.sh OUT.txt FILE...: makes each shader's host pipeline in a process of its
# own on the hardware adapter; one line per file: ok | removed | refused | timeout
for f in "$@"; do
  r=$(VICTORY_GPU_ADAPTER=hardware VICTORY_HOST_MAX_WAVE=16 timeout 150 "$(dirname "$0")/../../target/release/victory.exe" translate --pipelines "$f" 2>&1)
  code=$?
  h=$(basename "$f" | cut -c1-16)
  if echo "$r" | grep -q "DEVICE REMOVED"; then s=removed
  elif [ $code -eq 124 ]; then s=timeout
  elif echo "$r" | grep -q " 1 pipelines"; then s=ok
  else s=refused; fi
  echo "$h $s" >> "$1"
done
