#!/bin/sh
# Orin NX run of `serve` (the organisers' protocol) on one test set, inside nadir-endterm:jetson: same mounts, config and environment as
# run_set.sh, but the frames go through nadirx.serve one row at a time (tools/orin/serve_drive.py), so the supervisor's timing is measured.
#   sh serve_set.sh [arm] [n frames] [kill worker after row K, 0 = never] [first-keys file]
set -eu
E=/code/current_best/engine
ARM=${1:-the_chosen_one}; N=${2:-1000000}; KILL=${3:-0}; FIRST=${4:-}; MAP_NAME=${MAP_NAME:-d1}
META=${META:-/data/set/metadata.csv}
OUTDIR=${OUTDIR:-/out}
mkdir -p "$OUTDIR"
M=/tmp/models; mkdir -p "$M"
for f in /opt/nadir/models/* /data/models_extra/* /data/models_desc/*; do [ -e "$f" ] || continue; ln -sfn "$f" "$M/$(basename "$f")"; done
MAPJ=""; [ -n "${MAP:-}" ] && MAPJ="\"map\": \"$MAP\", "
BANKJ=""; [ -d /data/bank ] && BANKJ="\"bank_dir\": \"/data/bank\", "
cat > /tmp/cfg.json <<J
{"models": "$M", "preprocess": "/data/pre", $MAPJ$BANKJ"fine_over": {"map_name": "$MAP_NAME", "fine_map_optional": false, "dem_dir": "/data/dem"}}
J
cd "$E"
export PYTHONPATH="$E:$E/fine_bs:$E/fine_bs/scripts" PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/pyc HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TORCH_HOME="$M/torch" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GDAL_CACHEMAX=512
export GTIFF_MAX_CUMULATED_MEM_USAGE="${GTIFF_MAX_CUMULATED_MEM_USAGE:-200000000}"
echo "serve check: arm $ARM, n $N, kill after $KILL, first ${FIRST:-none}, map $MAP_NAME, $(date -u)" | tee "$OUTDIR/info.txt"
python3 tools/orin/check_desc.py /tmp/cfg.json "tools/param/arms/$ARM.json" "$META" | tee -a "$OUTDIR/info.txt"
[ "$(tail -n 1 "$OUTDIR/info.txt" | cut -c1-8)" = "desc off" ] || tail -n 1 "$OUTDIR/info.txt" | grep -q "^desc on: " || exit 3
FA=""; [ -n "$FIRST" ] && FA="--first $FIRST"
python3 tools/orin/serve_drive.py --config /tmp/cfg.json --arm "tools/param/arms/$ARM.json" --metadata "$META" --images /data/set/images \
  --out "$OUTDIR" --n "$N" --kill-worker-after "$KILL" $FA > "$OUTDIR/progress.txt" 2>&1
tail -n 1 "$OUTDIR/progress.txt"
