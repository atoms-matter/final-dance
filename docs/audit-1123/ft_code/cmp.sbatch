#!/bin/bash
# hif_fine_v1 round 10: fair pair-level matcher comparison (hif_cmp.py). STEP=build (CPU) or STEP=run SPECS="name=spec ..." (one GPU)
#SBATCH -J ideaforge_hif_cmp
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=24
#SBATCH -t 03:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
W=/scratch/yashm.iitp/hif_fine_v1; CODE=$W/ft_code; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4; NP=/scratch/yashm.iitp/nadir-param
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export HIF_FT=${HIF_FT:-$W/ft_run2/} HIF_VAL_SITES=${HIF_VAL_SITES-TheewatersBox23ZA,OorlogskloofBox15ZA}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 GDAL_CACHEMAX=256 GTIFF_MAX_CUMULATED_MEM_USAGE=8589934592
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export LABELS=/scratch/yashm.iitp/thermal_uav/ftlow/labels_fused.csv PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=$NP/models/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NADIR_THIRD_PARTY=$NP/models/third_party NADIR_DINOV2_LOCAL=$NP/models/torch_hub_parent/hub/facebookresearch_dinov2_main
echo "start $(date) host $(hostname) STEP $STEP"
if [ "$STEP" = build ]; then $PY $CODE/hif_cmp.py build 2>&1 | grep -v Warning
elif [ "${PAR:-0}" = 1 ]; then   # one process per spec, all on this GPU at once: the CPU-side RANSAC of one overlaps the GPU work of the others (one process alone keeps the GPU ~40 % busy)
  NS=${NSHARD:-1}   # NSHARD > 1: each spec split into NS processes as well (more processes = GPU busier), parts merged afterwards
  for sp in $SPECS; do for k in $(seq 0 $((NS - 1))); do
    if [ $NS -gt 1 ]; then CMP_SHARD=$k/$NS $PY $CODE/hif_cmp.py run $sp > ${CMP_OUT}${sp%%=*}.$k.log 2>&1 & else $PY $CODE/hif_cmp.py run $sp > ${CMP_OUT}${sp%%=*}.log 2>&1 & fi
  done; done; wait
  for sp in $SPECS; do [ $NS -gt 1 ] && $PY $CODE/cmp_merge.py $CMP_OUT ${sp%%=*} $NS; grep -hv Warning ${CMP_OUT}${sp%%=*}*.log | grep -E "done|Error|Traceback" | tail -3; done
else $PY $CODE/hif_cmp.py run $SPECS 2>&1 | grep -v Warning; fi
echo "done $(date)"
