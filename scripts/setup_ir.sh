#!/usr/bin/env bash
# Regenerate the IR (Thermal-UAV) query PNGs and check the raw data they need. Does NOT build tiles.
#   bash scripts/setup_ir.sh
# Writes benchmark_data/queries_ir/*.png, queries_ir.json, queries_ir_small.json (seed 0, gsd 1 m/px; PNGs are gitignored).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=data/raw/thermal_uav
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python

missing=0
for f in "$ROOT/metadata/test_Thermal.json" "$ROOT/reference_map/changsha/ref.tif"; do
  if [ ! -e "$f" ]; then echo "MISSING: $f" >&2; missing=1; fi  # -e follows symlinks, so a dangling link counts as missing
done
[ -d "$ROOT/images" ] || { echo "MISSING: $ROOT/images/" >&2; missing=1; }
if [ "$missing" = 1 ]; then
  cat >&2 <<'MSG'

Get the Thermal-UAV dataset (SCC-Loc) from Hugging Face: https://huggingface.co/datasets/FloralHercules/Thermal-UAV
It provides the test thermal images + metadata and the satellite reference map (Reference_map/changsha/ref.tif, ~3.4 GB, UTM 49N, 0.3 m/px).
Lay it out (symlinks are fine) as:
  data/raw/thermal_uav/images/<place>_300_ortho_<day|night>/Thermal/*.JPG
  data/raw/thermal_uav/metadata/test_Thermal.json
  data/raw/thermal_uav/reference_map/changsha/ref.tif
MSG
  exit 1
fi
echo "found $ROOT/reference_map/changsha/ref.tif ($(du -shL "$ROOT/reference_map/changsha/ref.tif" | cut -f1))"
"$PY" scripts/build_queries_thermal.py --root "$ROOT"
echo "done. Next: python scripts/check_queries_ir.py (audit); IR tiles are not built here."
