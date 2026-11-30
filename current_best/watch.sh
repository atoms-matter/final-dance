#!/bin/bash
# One event per NEW line of /work/STATUS.txt on volume nadir-newdev (aayantejani1312), plus orchestrator / sender death.
export MODAL_PROFILE=aayantejani1312
T=$(mktemp -d); seen=0; fails=0
while true; do
  if timeout 120 modal volume get --force nadir-newdev /STATUS.txt $T/s.txt >/dev/null 2>&1; then
    fails=0; n=$(wc -l < $T/s.txt)
    awk -v s="${SINCE:-0}" "\$1\" \"\$2 >= s" $T/s.txt > $T/f.txt; n=$(wc -l < $T/f.txt); [ $n -gt $seen ] && tail -n +$((seen+1)) $T/f.txt | cut -c1-400; seen=$n
    grep -q "DONE\|STOPPED" $T/f.txt && { echo "FINISHED"; exit 0; }
  else fails=$((fails+1)); [ $fails = 5 ] && echo "$(date +%T) cannot read STATUS.txt (5 tries)"; fi
  cs=$(timeout 90 /home/obliviontrek/.local/share/uv/tools/modal/bin/python /home/obliviontrek/Desktop/newdev_2026-11-18/callstate.py 2>&1 | tail -1)
  case "$cs" in RUNNING*|"") ;; *) echo "$(date +%T) orchestrator: $cs"; [ -n "$cs" ] && exit 0;; esac
  sleep 180
done
