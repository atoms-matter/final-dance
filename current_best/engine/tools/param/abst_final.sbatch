#!/bin/bash
# Abstention on the merged pipeline, in one job (docs/handoff/abstention-port.md):
#   1. logging: the merged chain with the abstention hook on the team's eval sets (make_tasks.py: exact, wrong metadata, off-target, HN120 masked)
#      into ROOT (new folder; the first fit's $B/abst is never touched);
#   2. fit + judge: fit.py's folds (fold1 / fold2 held out, final on everything but HN120 and P4), judge.py against the fixed pass rules;
#   3. final run: merged_score.sbatch with the layer on (arm abstain_on = ROOT/fit/ev_final.json, rescue off), tags merged_abst(_masked),
#      reported frame by frame against the merged run (BASE=merged).
# ev_final is fitted on d1 and every HyTES set, so step 3's d1raw / HyTES rows are in-sample; P4 and HN120 are the only sets it never saw.
# The honest held-out numbers are step 2's fold reports. Submit from stanishq on an idle node: sbatch -w <node> tools/param/abst_final.sbatch
#SBATCH -J ideaforge_abst_final
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 10:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
set -o pipefail
B=/scratch/yashm.iitp/full_v
export REPO=${REPO:-$B/repo_v4} ROOT=${ROOT:-$B/abst_merged}
PY=/scratch/yashm.iitp/envs/nadir/bin/python
T=$REPO/tools/param/abst_logging
cd $REPO || exit 2
[ -f tools/param/arms/abstain_on.json ] || { echo "STOP: tools/param/arms/abstain_on.json missing"; exit 2; }
grep -q "$ROOT/fit/ev_final.json" tools/param/arms/abstain_on.json || { echo "STOP: abstain_on.json does not point at $ROOT/fit/ev_final.json"; exit 2; }
cat COMMIT.txt 2>/dev/null

# 1. logging (resumable: a rerun with the same ROOT continues the queue)
if [ ! -f $ROOT/tasks.tsv ]; then
  mkdir -p $ROOT && $PY $T/make_tasks.py $ROOT || { echo "STOP: make_tasks failed"; exit 3; }
fi
echo "== logging $(date +%T)"
(
  export BUDGET=90 FIT=0 MPS_OUTER=1
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_abst_$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_abst_$SLURM_JOB_ID/log
  mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
  nvidia-cuda-mps-control -d && echo "MPS on (logging)" || { echo "MPS off"; unset CUDA_MPS_PIPE_DIRECTORY; }
  bash $T/launch.sh 0 12 &
  bash $T/launch.sh 1 12 &
  wait
  echo quit | nvidia-cuda-mps-control 2>/dev/null || true
)
n=$(wc -l < $ROOT/tasks.tsv); d=$(ls $ROOT/done | wc -l); f=$(ls $ROOT/failed | wc -l)
echo "$(date +%T) logging queue: $n tasks, $d done, $f failed"
[ $((d + f)) -ge $n ] && [ $d -gt 0 ] || { echo "STOP: logging incomplete"; exit 4; }

# 2. fit + judge
echo "== fit $(date +%T)"
$PY $T/fit.py $ROOT 42 > $ROOT/fit.log 2>&1 || { echo "STOP: fit failed, see $ROOT/fit.log"; exit 5; }
$PY results/abst_fullv_2026-11-09/judge.py $ROOT/fit/abstain_fold1.md $ROOT/fit/abstain_fold2.md $ROOT/fit/abstain_final.md | tee $ROOT/fit/JUDGE.txt
[ -f $ROOT/fit/ev_final.json ] || { echo "STOP: no ev_final.json"; exit 5; }

# 3. final run with the layer on
echo "== final run, abstention on $(date +%T)"
ARM=abstain_on TAG=merged_abst BASE=merged bash tools/param/merged_score.sbatch
