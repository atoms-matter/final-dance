#!/bin/bash
# 2 Dec abstention timing: every arm x every mode on the same N frames, one after another on this machine's GPU.
# Usage: bash tools/timing/run_timing.sh CONFIG METADATA IMAGES OUTDIR [N]
#   env PRIOR_SC=1  use the rows' own lat_sc/lon_sc as the search centre (d1); MASK_M=1000 truth-mask radius (dev2: 3000)
#   env ARMS="tim_ctl tim_e21_lite tim_preset tim_allon"   MODES="exact masked wrong"
# Modes: exact = as given; masked = coarse spots within MASK_M of the truth dropped (gates decline, rescues get tried);
#        wrong = heading 10 deg / scale 10 % off (look-alike answers, so vetoes and the swap get tried).
# Then: python tools/timing/read_timing.py OUTDIR
set -u
CFG=$1; META=$2; IMG=$3; OUT=$4; N=${5:-40}
cd "$(dirname "$0")/../.." || exit 1
mkdir -p "$OUT"
for arm in ${ARMS:-tim_ctl tim_e21_lite tim_e21_ivw1k tim_preset tim_preset_fix tim_allon}; do
  for mode in ${MODES:-exact masked wrong}; do
    case $mode in exact) X="";; masked) X="--mask-truth-m ${MASK_M:-1000}";; wrong) X="--wrong";; esac
    f="$OUT/${arm}__${mode}.jsonl"
    [ -s "$f" ] && { echo "skip $arm $mode (exists)"; continue; }
    echo "$(date +%T) $arm $mode"
    python tools/run_local.py --config "$CFG" --metadata "$META" --images "$IMG" --out "$f" --n "$N" --budget 27 \
      --arm "tools/param/arms/$arm.json" ${PRIOR_SC:+--prior-sc} $X > "$OUT/${arm}__${mode}.log" 2>&1 || echo "  FAILED: see $OUT/${arm}__${mode}.log"
  done
done
echo "$(date +%T) done: python tools/timing/read_timing.py $OUT"
