#!/bin/bash
# run one pair-queue file on one GPU slot of an already-running pair job (srun --overlap): same body as pair2.sbatch side()
slot=$1; f=$2; job=$3
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$job/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_$job/log MPS_OUTER=1
read -ra GPUS <<< "$(echo ${CUDA_VISIBLE_DEVICES:-0,1} | tr , " ")"
echo "side_run start $(date +%T) host $(hostname) CVD=$CUDA_VISIBLE_DEVICES slot $slot gpu ${GPUS[$slot]}"
nvidia-smi -L
while IFS='|' read -r tag arm ex sets only k; do
  [ -z "$tag" ] && continue
  echo "== slot $slot $tag $(date +%T)"
  env GPU_BASE=$slot NG=1 K=$k SETS="$sets" $([ "$only" != "-" ] && echo ONLY=$only) ARM=$arm TAG=hif_p_$tag $(echo $ex | tr "," " ") \
    bash /scratch/yashm.iitp/hif_fine_v1/ft_code/bench2.sbatch 2>&1 | grep -E "FAILED|STOP|Traceback" | cut -c1-200
  echo "-- slot $slot $tag done $(date +%T)"
done < $f
echo "side_run all done $(date +%T)"
