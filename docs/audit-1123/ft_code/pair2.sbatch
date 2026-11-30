#!/bin/bash
# Two GPUs of one node, two independent run queues side by side (one per GPU): SIDE_A / SIDE_B = files of lines
#   tag|arm|envs(comma)|sets(space)|only file or -|K
# run one after another on GPU slot 0 / 1 (bench2.sbatch with GPU_BASE, NG=1). MPS is started once here for both (MPS_OUTER=1).
#SBATCH -J ideaforge_pair
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 06:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
echo "start $(date +%T) host $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_$SLURM_JOB_ID/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
if nvidia-cuda-mps-control -d; then echo "MPS on (outer)"; else echo "MPS off"; unset CUDA_MPS_PIPE_DIRECTORY; fi
trap 'echo quit | nvidia-cuda-mps-control 2>/dev/null || true' EXIT
export MPS_OUTER=1
read -ra GPUS <<< "$(echo ${CUDA_VISIBLE_DEVICES:-0,1} | tr , " ")"     # the two physical GPU ids Slurm gave this job
side() {   # $1 slot, $2 file
  while IFS='|' read -r tag arm ex sets only k; do
    [ -z "$tag" ] && continue
    echo "== slot $1 $tag $(date +%T)"
    if [ "$tag" = CMD ]; then     # tag CMD: field 2 is a shell command (e.g. a training run: bash ft_code/ft5.sbatch) run on this slot's GPU
      ( cd /scratch/yashm.iitp/hif_fine_v1 && CUDA_VISIBLE_DEVICES=${GPUS[$1]} bash -c "$arm" ) 2>&1 | tail -5
      echo "-- slot $1 CMD done $(date +%T)"; continue
    fi
    env GPU_BASE=$1 NG=1 K=$k SETS="$sets" $([ "$only" != "-" ] && echo ONLY=$only) ARM=$arm TAG=hif_p_$tag $(echo $ex | tr "," " ") \
      bash /scratch/yashm.iitp/hif_fine_v1/ft_code/bench2.sbatch 2>&1 | grep -E "FAILED|STOP|Traceback" | cut -c1-200
    echo "-- slot $1 $tag done $(date +%T)"
  done < $2
}
side 0 $SIDE_A & side 1 $SIDE_B & wait
echo "all done $(date +%T)"
