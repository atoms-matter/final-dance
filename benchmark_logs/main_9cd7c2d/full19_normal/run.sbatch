#!/bin/bash
set -euo pipefail
export PYTHON=/scratch/yashm.iitp/envs/nadir/bin/python
export PYTHONPATH="$PWD/engine:/scratch/yashm.iitp/audit_1121/pydeps"
export TORCH_HOME=/scratch/yashm.iitp/full_v/weights/torch OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GDAL_CACHEMAX=128
export PYTHONUNBUFFERED=1 TRANSFORMERS_OFFLINE=1
IFS=, read -r ga gb extra <<< "${CUDA_VISIBLE_DEVICES:?}"
(export CUDA_VISIBLE_DEVICES=$ga; xargs -P 4 -n 3 "$PYTHON" bench.py < "lane-$1-a.tsv") & pa=$!
(export CUDA_VISIBLE_DEVICES=$gb; xargs -P 4 -n 3 "$PYTHON" bench.py < "lane-$1-b.tsv") & pb=$!
wait "$pa"
wait "$pb"
echo "MAIN 9CD7C2D NODE $1 DONE"
