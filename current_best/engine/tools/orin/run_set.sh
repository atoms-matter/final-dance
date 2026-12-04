#!/bin/sh
# Orin NX / Nano run of the final-dance pipeline on one test set, inside the frozen end-term image (nadir-endterm:jetson, Python 3.10).
#   sh run_set.sh [arm] [n frames] [budget s, default 27]        arm: a file name in tools/param/arms (default endterm_ours_no_abstention)
# Mounts (read-only): /code = this repo, /data/pre = preprocessed store, /data/rawmap = raw map the store's map.vrt points at,
# /data/dem = Copernicus GLO-30 tiles, /data/models_extra = cs250_d2ns_s1500.ckpt + maplora_ckpt.pt, /data/set = images/ + metadata.csv.
# Optional mounts: /data/tokens_stock = the plain token store (arms with maplora none); for arms with BoQ / MegaLoc on (no_desc false):
# /data/bank = the map's bank (<side>/ + <side>.done, as <preprocess>/bank), used instead of /data/pre/bank, and /data/models_desc =
# boq_main.pt, megaloc_main.pt, boq_head.pt, megaloc_head.pt if the image lacks them.
# The image's /opt/nadir/models supplies MINIMA, minima_loftr_ft_s250.ckpt and the DINOv2 torch hub. Output: /out.
set -eu
E=/code/current_best/engine
ARM=${1:-endterm_ours_no_abstention}; N=${2:-1000000}; BUDGET=${3:-27}; MAP_NAME=${MAP_NAME:-d1}
OUTDIR=${OUTDIR:-/out}
mkdir -p "$OUTDIR"
M=/tmp/models; mkdir -p "$M"
for f in /opt/nadir/models/* /data/models_extra/* /data/models_desc/*; do [ -e "$f" ] || continue; ln -sfn "$f" "$M/$(basename "$f")"; done
MAPJ=""; [ -n "${MAP:-}" ] && MAPJ="\"map\": \"$MAP\", "   # older preprocess manifests carry no source_rel: name the map explicitly
TOKJ=""; [ -d /data/tokens_stock ] && grep -q '"maplora": *"none"' "$E/tools/param/arms/$ARM.json" && TOKJ="\"tokens_dir\": \"/data/tokens_stock\", "   # plain token store, for arms with maplora none (coarse adapter W)
BANKJ=""; [ -d /data/bank ] && BANKJ="\"bank_dir\": \"/data/bank\", "
cat > /tmp/cfg.json <<J
{"models": "$M", "preprocess": "/data/pre", $MAPJ$TOKJ$BANKJ"fine_over": {"map_name": "$MAP_NAME", "fine_map_optional": false, "dem_dir": "/data/dem"}}
J
cd "$E"
export PYTHONPATH="$E:$E/fine_bs:$E/fine_bs/scripts" PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/pyc HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TORCH_HOME="$M/torch" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GDAL_CACHEMAX=512
export GTIFF_MAX_CUMULATED_MEM_USAGE="${GTIFF_MAX_CUMULATED_MEM_USAGE:-200000000}"
echo "arm $ARM, n $N, budget $BUDGET s, map $MAP_NAME, $(date -u)" | tee "$OUTDIR/info.txt"
# arms with BoQ / MegaLoc on (no_desc false) need the weights and the map bank: stop here, with the reason, when they are missing
python3 tools/orin/check_desc.py /tmp/cfg.json "tools/param/arms/$ARM.json" /data/set/metadata.csv | tee -a "$OUTDIR/info.txt"
[ "$(tail -n 1 "$OUTDIR/info.txt" | cut -c1-8)" = "desc off" ] || tail -n 1 "$OUTDIR/info.txt" | grep -q "^desc on: " || exit 3
python3 tools/run_local.py --config /tmp/cfg.json --arm "tools/param/arms/$ARM.json" --metadata /data/set/metadata.csv \
  --images /data/set/images --out "$OUTDIR/run.jsonl" --prior-sc --n "$N" --budget "$BUDGET" > "$OUTDIR/summary.txt" 2> "$OUTDIR/stderr.log"
tail -n 1 "$OUTDIR/summary.txt"
