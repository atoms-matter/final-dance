#!/bin/bash
# Two GPUs of one node, two run queues side by side (one per GPU): SIDE_A / SIDE_B = files of lines "tag|arm|envs|sets|only|K" or "CMD|<shell>".
# 17 Nov rewrite of pair2.sbatch after two of our nodes drained with "Kill task failed" one minute after our jobs ended:
#  - NO MPS (no daemon to outlive the job; bench2 is told MPS_OUTER=1 with no pipe, so it starts none either);
#  - Slurm sends TERM 5 min before the time limit; the trap stops the whole process group cleanly so nothing is left for a hard kill;
#  - everything runs inside the queues (no srun --overlap from outside), so the batch script outlives all its work.
#SBATCH -J ideaforge_pair
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 06:00:00
#SBATCH --signal=B:TERM@900
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
echo "start $(date +%T) host $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (no MPS)"
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; export MPS_OUTER=1
PG=$(ps -o pgid= $$ | tr -d " ")
stop() { echo "TERM received $(date +%T): stopping the queues cleanly"; trap - TERM; pkill -TERM -g $PG -f "python" ; sleep 60; pkill -KILL -g $PG -f "python"; exit 0; }
trap stop TERM
read -ra GPUS <<< "$(echo ${CUDA_VISIBLE_DEVICES:-0,1} | tr , " ")"
side() {   # $1 slot, $2 file
  while IFS='|' read -r tag arm ex sets only k; do
    [ -z "$tag" ] && continue
    echo "== slot $1 $tag $(date +%T)"
    if [ "$tag" = CMD ]; then
      ( cd /scratch/yashm.iitp/hif_fine_v1 && CUDA_VISIBLE_DEVICES=${GPUS[$1]} bash -c "$arm" ) 2>&1 | tail -8
      echo "-- slot $1 CMD done $(date +%T)"; continue
    fi
    env GPU_BASE=$1 NG=1 K=$k SETS="$sets" $([ "$only" != "-" ] && echo ONLY=$only) ARM=$arm TAG=hif_p_$tag $(echo $ex | tr "," " ") \
      bash /scratch/yashm.iitp/hif_fine_v1/ft_code/bench2.sbatch 2>&1 | grep -E "FAILED|STOP|Traceback" | cut -c1-200
    echo "-- slot $1 $tag done $(date +%T)"
  done < $2
}
side 0 $SIDE_A & side 1 $SIDE_B &
wait
echo "all done $(date +%T)"
