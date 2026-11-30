#!/bin/bash
# Score run of the merged pipeline (full_v + orin_speed_ups + abstention layer off), at its default settings: exact on the looks test's decision
# sets, then truth-masked on d1raw / HN120raw. Writes results/<TAG> and results/<TAG>_masked, never the baseline folders. Then tools/merged_report.py
# compares it frame by frame with the looks test's looks_top arm (job 802041), and tools/gate_sweep.py reads z 5..9 from the new logs.
# Submit from stanishq with the user's OK. Pick an idle node: sbatch -w <node> tools/param/merged_score.sbatch
# Smoke: N=3 TAG=merged_smoke SETS="d1raw P4_test300" MASKED="d1raw" sbatch -t 00:45:00 -w <node> tools/param/merged_score.sbatch (N set: no report)
#SBATCH -J ideaforge_fullv_merged
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 06:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
set -eo pipefail
B=/scratch/yashm.iitp/full_v
export REPO=${REPO:-$B/repo_v4}
PY=/scratch/yashm.iitp/envs/nadir/bin/python
BASE=${BASE:-looks_looks_top}
TAG=${TAG:-merged}
SETS=${SETS:-"d1raw HN120raw P4_test300 20150204t194631_ControlledRelease 20150427t171046_MeteorCrater 20150428t191950_ControlledRelease 20231012t161514_BrazoriaTX 20231109t121336_AgulhasBox5ZA 20231109t121532_AgulhasBox5ZA 20190501t210017_YoloCA"}
MASKED=${MASKED:-"d1raw HN120raw"}
case "$TAG" in looks_*) echo "STOP: TAG $TAG would overwrite the looks test's results"; exit 2;; esac
for d in $BASE ${BASE}_masked; do [ -d $B/eval/results/$d ] || { echo "STOP: baseline $B/eval/results/$d is missing"; exit 2; }; done
cd $REPO
git -C $REPO log --oneline -1 2>/dev/null || echo "code: $REPO (no git)"
PYTHONPATH=$REPO $PY -c "from nadirx import config as C; d = C.DEFAULTS; print({k: d[k] for k in ('looks', 'looks_m', 'last_answer_z', 'abstain_model', 'fused_kernels', 'drop_blank', 'fine_fused_match', 'fine_cuda_graph')})"
source tools/param/mps_once.sh
echo "== exact $(date +%T)"
TAG=$TAG MODES=exact SETS="$SETS" K=${K:-8} bash tools/param/full_v_eval.sbatch || echo "exact FAILED"
echo "== masked $(date +%T)"
TAG=${TAG}_masked MASK=1000 MODES=exact SETS="$MASKED" K=${K:-8} bash tools/param/full_v_eval.sbatch || echo "masked FAILED"
if [ -z "${N:-}" ]; then
  R=$B/eval/results
  $PY tools/merged_report.py $B/eval --tag $TAG --base $BASE | tee $R/$TAG/MERGED_REPORT.md
  $PY tools/gate_sweep.py $R/$TAG --metadata-root $B/eval/sets | tee $R/$TAG/GATE_SWEEP.md
  # masked logs: every frame answered is a false accept, so read the "answered" number of each z column
  $PY tools/gate_sweep.py $R/${TAG}_masked --metadata-root $B/eval/sets | tee $R/${TAG}_masked/GATE_SWEEP.md
fi
