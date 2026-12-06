#!/bin/bash
#SBATCH --account=nsmext
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=40
#SBATCH --mem=1M
#SBATCH --time=02:30:00
set -euo pipefail
cd /scratch/yashm.iitp/audit_1121/pose_ablation_1206
export PYTHON=/scratch/yashm.iitp/envs/nadir/bin/python
export PYTHONPATH="$PWD/engine:/scratch/yashm.iitp/audit_1121/pydeps"
export TORCH_HOME=/scratch/yashm.iitp/full_v/weights/torch OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GDAL_CACHEMAX=128
export PYTHONUNBUFFERED=1 TRANSFORMERS_OFFLINE=1
IFS=, read -r ga gb extra <<< "${CUDA_VISIBLE_DEVICES:?}"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 20 > gpu-$SLURM_JOB_ID.csv & mon=$!
(export CUDA_VISIBLE_DEVICES=$ga; xargs -P 4 -n 3 "$PYTHON" bench.py < "lane-$1-a.tsv") & pa=$!
(export CUDA_VISIBLE_DEVICES=$gb; xargs -P 4 -n 3 "$PYTHON" bench.py < "lane-$1-b.tsv") & pb=$!
wait "$pa" || true; wait "$pb" || true; kill $mon || true
echo "POSE ABLATION NODE $1 DONE $(find results -name '*.done' | wc -l)"
