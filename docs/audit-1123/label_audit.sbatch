#!/bin/bash
# Label audit of hif_fine_v1 (see label_audit.py): 80 frames per flight line, stock MINIMA-LoFTR, K worker processes on one GPU. Reads only; writes under hif_fine_v1/audit.
#SBATCH -J ideaforge_hif_label_audit
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH -t 03:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/audit/%x_%j.out
set -eo pipefail
W=/scratch/yashm.iitp/hif_fine_v1; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4; A=$W/audit; K=${K:-4}
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export TORCH_HOME=$B/weights/torch PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 GDAL_CACHEMAX=512 GTIFF_MAX_CUMULATED_MEM_USAGE=8589934592
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps MINIMA_REPO=$B/weights/MINIMA
echo "start $(date) host $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $A
for j in $(seq 0 $((K - 1))); do
  ( mkdir -p /tmp/hifaud_${SLURM_JOB_ID}_$j; TMPDIR=/tmp/hifaud_${SLURM_JOB_ID}_$j $PY $W/label_audit.py frames $j $K $A/frames.$j.jsonl > $A/frames.$j.log 2>&1 || echo "[shard $j] FAILED" ) &
done
wait
grep -h "Traceback\|Error" $A/frames.*.log | sort | uniq -c | sort -rn | head
$PY $W/label_audit.py summary $A | tee $A/summary.txt
rm -rf /tmp/hifaud_${SLURM_JOB_ID}_*
echo "done $(date)"
