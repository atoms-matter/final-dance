#!/bin/bash
# ./run on the frozen Thermal-Oblique test set, conditions a then b (prior), then a 10-frame real (c) check; resumes from partial output.
set -u
cd "$(dirname "$0")/.."
for c in a b; do
  [ -f runs/oblique/run_$c.csv ] && continue
  .venv/bin/python -m nadir.run --reference data/ir_reference --input data/oblique_e2e --output runs/oblique/run_$c.csv --config runs/oblique/cfg_$c.json
done
.venv/bin/python scripts/oblique_manifest.py --out data/oblique_e2e_c10 --limit 10
.venv/bin/python -m nadir.run --reference data/ir_reference --input data/oblique_e2e_c10 --output runs/oblique/run_c10.csv --config runs/oblique/cfg_c.json
