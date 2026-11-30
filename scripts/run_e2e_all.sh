#!/usr/bin/env bash
# The full end-to-end evaluation through the entry point: ./run on the 4 dev sets (small / held-out x 5 km prior / no prior, 200 queries each), one run at a time, resuming a run
# that stopped (nadir.deadline_runner keeps <output>.partial + .partial.log) and cooling the GPU between runs. Outputs runs/e2e_full/<set>_<mode>.csv (+ .timing.json); a finished
# CSV is skipped on a rerun, so the script can simply be started again after any interruption.
#   bash scripts/run_e2e_all.sh            (make the manifests with scripts/make_e2e_manifest.py --stride 1 first: data/ir_e2e_small, data/ir_e2e_heldout)
set -u
cd "$(dirname "$0")/.."
OUT=runs/e2e_full
mkdir -p "$OUT"
COOL_C=${COOL_C:-68}
temp() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1; }
for set in small heldout; do
  for mode in prior noprior; do
    csv="$OUT/${set}_${mode}.csv"
    [ -f "$csv" ] && { echo "$(date +%T) $set $mode done already"; continue; }
    flag=""; [ "$mode" = noprior ] && flag="--no-prior"
    for attempt in 1 2 3 4 5 6; do
      while [ "$(temp)" -ge "$COOL_C" ]; do sleep 20; done
      echo "$(date +%T) $set $mode attempt $attempt (gpu $(temp) C)"
      ./run --reference data/ir_reference --input "data/ir_e2e_$set" --output "$csv" $flag >> "$OUT/${set}_${mode}.log" 2>&1 &
      pid=$!
      peak=0
      while kill -0 "$pid" 2>/dev/null; do
        t=$(temp); [ "$t" -gt "$peak" ] && peak=$t
        echo "$(date +%T) $set $mode gpu_c=$t" >> "$OUT/temps.log"
        sleep 15
      done
      wait "$pid"; rc=$?
      echo "$(date +%T) $set $mode exit $rc peak ${peak} C"
      [ -f "$csv" ] && break
      sleep 60
    done
  done
done
echo "$(date +%T) all done"
