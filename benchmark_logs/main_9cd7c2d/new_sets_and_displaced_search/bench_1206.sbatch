#!/bin/bash
#SBATCH --account=nsmext
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=40
#SBATCH --mem=1M
#SBATCH --time=02:00:00
# $1 = ready | late. late first builds the FerraraIT / VintageDairy stores (one per GPU), then runs their lanes; both finish by helping with the ready lane (shard claims).
set -uo pipefail
R=/scratch/yashm.iitp/audit_1121/bench_main_1206; cd $R
export PYTHON=/scratch/yashm.iitp/envs/nadir/bin/python
export PYTHONPATH="$R/engine:/scratch/yashm.iitp/audit_1121/pydeps"
export TORCH_HOME=/scratch/yashm.iitp/full_v/weights/torch OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GDAL_CACHEMAX=128
export PYTHONUNBUFFERED=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 GTIFF_MAX_CUMULATED_MEM_USAGE=200000000
IFS=, read -r ga gb extra <<< "${CUDA_VISIBLE_DEVICES:?}"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 20 > gpu-$SLURM_JOB_ID.csv & mon=$!
work() { local g=$1 f=$2 p=$3; (export CUDA_VISIBLE_DEVICES=$g; xargs -P $p -n 3 "$PYTHON" bench.py < $f) ; }
if [ "$1" = late ]; then
  build() { local g=$1 name=$2 map=$3; mkdir -p stores/build_$name
    (cd engine && CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=8 $PYTHON -m nadirx.preprocess --config $R/cases/pos__main__$name/config.json --map $map --out $R/stores/build_$name > $R/stores/build_$name.log 2>&1) && echo "BUILT $name"; }
  build $ga FerraraIT /scratch/yashm.iitp/model_train/maps_pan/old_20230622114838.tif & b1=$!
  build $gb VintageDairy /scratch/yashm.iitp/model_train/maps_pan/2015_05_02_183415_VintageDairy_Line1_Run1_Segment01.tif & b2=$!
  # meanwhile both GPUs also take ready shards
  work $ga lane-ready.tsv 3 & w1=$!; work $gb lane-ready.tsv 3 & w2=$!
  wait $b1 $b2
  [ -e stores/build_FerraraIT/dem ] || cp -r /scratch/yashm.iitp/hif_fine_v1/regime_1124/mt_train_old_20230622114838_s0/dem stores/build_FerraraIT/dem
  work $ga lane-late.tsv 4 & w3=$!; work $gb lane-late.tsv 4 & w4=$!
  wait $w1 $w2 $w3 $w4
else
  work $ga lane-ready.tsv 8 & w1=$!; work $gb lane-ready.tsv 8 & w2=$!; wait $w1 $w2
fi
kill $mon 2>/dev/null; echo "BENCH 1206 $1 DONE $(find results -name '*.done' | wc -l)"
