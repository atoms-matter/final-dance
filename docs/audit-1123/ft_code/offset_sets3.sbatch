#!/bin/bash
#SBATCH -J ideaforge_s0_sets3
#SBATCH -p cpu
#SBATCH -A nsmext
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH -t 03:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
W=/scratch/yashm.iitp/hif_fine_v1; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 GDAL_CACHEMAX=256 GTIFF_MAX_CUMULATED_MEM_USAGE=4000000000 OFF_PROCS=46 HIF_FT=$W/stage0/ PYTHONUNBUFFERED=1
cd $W; PY=/scratch/yashm.iitp/envs/nadir/bin/python
SETS=$(ls -d /scratch/yashm.iitp/full_v/eval/sets/mt_*old_* | xargs -n1 basename | $PY -c "
import sys,pandas as pd
R=pd.read_csv('stage0/pipeline_sets_split.csv').set_index('set'); print(' '.join(s for s in sys.stdin.read().split() if R.split.get(s) in ('dev','test')))")
echo $SETS
$PY ft_code/hif_offset_sets.py stage0/offset_pipeline_sets3.jsonl $SETS 2>&1 | grep -v Warn
echo done
