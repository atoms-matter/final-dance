#!/bin/sh
# Board test of the 5 Dec fine-stage speed-ups: bench (per-part times + match fidelity), then the_chosen_one_final vs the_chosen_one_final_k on
# the same frames, paired chunk by chunk (A c1, B c1, A c2, B c2, ...: an early stop still leaves complete pairs). Mounts as run_set.sh.
#   sh tools/orin/ab_kernels.sh [frames per chunk, default 50] [chunks, default 2] [budget s, default 26 = the final arm's answer_s]
set -u
E=/code/current_best/engine
PER=${1:-50}; NCH=${2:-2}; BUDGET=${3:-26}
mkdir -p /out
M=/tmp/models; mkdir -p "$M"
for f in /opt/nadir/models/* /data/models_extra/* /data/models_desc/*; do [ -e "$f" ] || continue; ln -sfn "$f" "$M/$(basename "$f")"; done
cd "$E"
export PYTHONPATH="$E:$E/fine_bs:$E/fine_bs/scripts" PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/pyc HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
CK=""; [ -e "$M/cs250_d2ns_s1500.ckpt" ] && CK="--ckpt $M/cs250_d2ns_s1500.ckpt --swap-base $M/minima_loftr_ft_s250.ckpt"
echo "== bench $(date -u)"
timeout 900 python3 bench/fine_kernels.py --repo "$M/MINIMA" --images /data/set/images --out /out/bench $CK > /out/bench.log 2>&1
tail -n 20 /out/bench.log
c=1
while [ "$c" -le "$NCH" ]; do
  a=$(( (c - 1) * PER + 2 )); b=$(( c * PER + 1 ))
  awk -v a="$a" -v b="$b" 'NR==1 || (NR>=a && NR<=b)' /data/set/metadata.csv > /tmp/meta.csv
  sed 's#/data/set/metadata.csv#/tmp/meta.csv#' "$E/tools/orin/run_set.sh" > /tmp/run.sh
  for arm in the_chosen_one_final the_chosen_one_final_k; do
    echo "== $arm chunk $c (rows $((a - 1))-$((b - 1))) $(date -u)"
    OUTDIR="/out/${arm}_c$c" sh /tmp/run.sh "$arm" 1000000 "$BUDGET" || echo "run failed: $arm chunk $c"
  done
  c=$((c + 1))
done
echo "== done $(date -u)"
