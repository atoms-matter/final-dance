#!/bin/bash
#SBATCH -J ideaforge_abst_log
#SBATCH -p gpu
#SBATCH --gres=gpu:2
#SBATCH -c 46
#SBATCH -t 04:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
# Abstention logging on both GPUs (12 workers each, one MPS daemon for the node), then the fit on this node's cores once the queue is empty.
# ROOT (logging folder, holds tasks.tsv from make_tasks.py) and REPO (code) are required, so a new run cannot write into an earlier one's folder.
# Submit from stanishq on an idle node: ROOT=$B/abst_merged REPO=$B/repo_v4 sbatch -w <node> tools/param/abst_logging/job.sbatch
B=/scratch/yashm.iitp/full_v; A=${ROOT:?set ROOT}; R=${REPO:?set REPO}; T=$R/tools/param/abst_logging
cd $A; export ROOT=$A REPO=$R BUDGET=90 FIT=0 MPS_OUTER=1
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_abst_$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_abst_$SLURM_JOB_ID/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d && echo "MPS on (one daemon, both GPUs)" || { echo "MPS off"; unset CUDA_MPS_PIPE_DIRECTORY; }
trap 'echo quit | nvidia-cuda-mps-control 2>/dev/null || true' EXIT
bash $T/launch.sh 0 12 &
bash $T/launch.sh 1 12 &
wait
n=$(wc -l < $ROOT/tasks.tsv); d=$(ls $ROOT/done | wc -l); f=$(ls $ROOT/failed | wc -l)
echo "$(date +%T) queue: $n tasks, $d done, $f failed"
if [ $((d + f)) -ge $n ] && [ $d -gt 0 ]; then
  /scratch/yashm.iitp/envs/nadir/bin/python $T/fit.py $ROOT 42 > $ROOT/fit.log 2>&1 && echo "fit done" || echo "fit FAILED, see $ROOT/fit.log"
fi
