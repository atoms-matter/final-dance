#!/usr/bin/env bash
# Kills a matcher that has hung (100% CPU, GPU idle, no output for $1 seconds, default 600) so the --resume loops of the run scripts restart it.
# A pair has hung twice on this machine (EDM at query 149, MINIMA at query 107 of the held-out run for 52 min); the same pair runs fine after a restart.
#   bash scripts/stall_guard.sh [seconds] &
LIM=${1:-600}
while true; do
  for pid in $(pgrep -f "scripts/match_minima.py|scripts/match_edm.py" | grep -vx "$$"); do
    log=$(ls -t runs/logs/pipe_*.log runs/logs/def_*.log runs/logs/minima_*.log runs/logs/edm_*.log 2>/dev/null | head -1)
    [ -z "$log" ] && continue
    age=$(( $(date +%s) - $(stat -c %Y "$log") ))
    if [ "$age" -gt "$LIM" ] && tr -d '\0' < /proc/$pid/cmdline 2>/dev/null | grep -q "match_"; then
      echo "$(date +%T) stall: $log silent for ${age}s, killing $pid" >> runs/logs/stall_guard.log
      kill "$pid"
    fi
  done
  sleep 60
done
