#!/bin/bash
# events: my ideaforge_s* queue changes + newly ended jobs, swap training checkpoints, NEW OOM logs in running results, ssh outage. Poll 90 s.
O=$(dirname "$0"); S=$O/s.sh
prev=""; fails=0; ended=""; oom0=""; tr0=""
REMOTE=$(cat <<'R'
squeue -u yashm.iitp -h -o "%i:%j:%T" | grep ":ideaforge_s" | sort | tr "\n" " "; echo
sacct -u yashm.iitp -S now-3hours -n -X -o JobID,JobName%30,State | awk '$2 ~ /^ideaforge_s/ && $3 !~ /RUNNING|PENDING/ {print $1":"$2":"$3}' | sort | tr "\n" " "; echo
find /scratch/yashm.iitp/full_v/eval/results/ -maxdepth 3 -name "*.log" -mmin -10 -path "*parts*" -exec grep -l -i "out of memory" {} + 2>/dev/null | wc -l
L=/scratch/yashm.iitp/hif_fine_v1/logs; for f in swap_resnet_b swap_dino; do echo -n "$f $(grep -E "VAL step|TRAIN|Traceback" $L/$f.out | tail -n 1 | cut -c1-40) | "; done; echo
R
)
while true; do
  out=$($S "$REMOTE" </dev/null 2>/dev/null)
  if [ -z "$out" ]; then fails=$((fails+1)); [ $fails = 3 ] && echo "$(date +%T) CLUSTER UNREACHABLE (3 polls)"; sleep 90; continue; fi
  [ $fails -ge 3 ] && echo "$(date +%T) cluster reachable again"; fails=0
  q=$(sed -n 1p <<<"$out"); d=$(sed -n 2p <<<"$out"); oom=$(sed -n 3p <<<"$out"); tr=$(sed -n 4p <<<"$out")
  newend=$(for j in $d; do grep -qF " $j " <<<" $ended " || echo -n "$j "; done)
  if [ -n "$prev" ] && { [ "$q" != "$prev" ] || [ -n "$newend" ]; }; then echo "$(date +%T) JOBS queue: $q | newly ended: $newend"; fi
  prev=$q; ended="$ended $d"
  [ "${oom:-0}" -gt 0 ] && [ "$oom" != "$oom0" ] && echo "$(date +%T) OOM in $oom recently written pipeline logs"; oom0=$oom
  [ "$tr" != "$tr0" ] && [ -n "$tr0" ] && echo "$(date +%T) SWAP $tr"; tr0=$tr
  sleep 90
done
