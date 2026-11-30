#!/bin/bash
# Job B (docs/handoff/full_v-two-jobs-plan.md): wrong metadata (heading 10 deg, scale 10 %) on every set at the shipped settings, with shadow
# arms finer_off and mega_twin logged per frame (tools/param/arms/tune.json; set mega_twin_ckpt there). Then the gate sweep over this run and the
# full run's exact logs. Submit from stanishq after the full run ends, with the user's OK.
#SBATCH -J ideaforge_fullv_tune
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 16:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
set -eo pipefail
B=/scratch/yashm.iitp/full_v
export REPO=${REPO:-$B/repo}     # code folder (repo_v2 for jobs A and B)
PY=/scratch/yashm.iitp/envs/nadir/bin/python
cd $REPO
source tools/param/mps_once.sh
[ -f "$($PY -c "import json;print(json.load(open('tools/param/arms/tune.json'))['mega_twin_ckpt'])")" ] || { echo "megaloc_twin.pt missing: see tools/param/arms/tune.json"; exit 2; }
TAG=tune ARM=tune MODES=wrong bash tools/param/full_v_eval.sbatch
$PY tools/gate_sweep.py $B/eval/results/${FULL:-run} $B/eval/results/tune --metadata-root $B/eval/sets | tee $B/eval/results/tune/GATE_SWEEP.md
