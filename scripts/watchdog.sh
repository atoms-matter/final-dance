#!/usr/bin/env bash
# Logs GPU temperature / memory and free RAM every 5 s to runs/watchdog.log; kills the processes matching $1 (pgrep -f pattern) if the GPU
# reaches 85 C or the available RAM drops below 2 GB (a 9 GB python was OOM-killed on this laptop, taking the session and then the machine down).
#   bash scripts/watchdog.sh "match_minima|match_edm" &
PAT=${1:-match_}
while true; do
  t=$(nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')
  avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  echo "$(date +%T) gpu_temp,mem_mib=$t ram_avail_mib=$avail" >> runs/watchdog.log
  if [ "${t%%,*}" -ge 85 ] || [ "$avail" -lt 2000 ]; then
    echo "$(date +%T) LIMIT HIT, killing $PAT" >> runs/watchdog.log
    pgrep -f "$PAT" | grep -vx "$$" | xargs -r kill  # not pkill -f: the pattern is in this script's own command line
  fi
  sleep 5
done
