#!/bin/bash
# 256 m and 512 m IR retrieval tiles (50% overlap, 1 m/px) cut from ref.tif, one directory each; the 1024 m tiles in data/tiles_ir are untouched.
cd "$(dirname "$0")/.."
for s in 512 256; do
  .venv/bin/python scripts/build_tiles.py --queries benchmark_data/queries_ir.json --size-m $s --out-dir data/tiles_ir_$s > runs/logs/build_tiles_$s.log 2>&1
done
echo done > runs/logs/build_small_tiles.done
