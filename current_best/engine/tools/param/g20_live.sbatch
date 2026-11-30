#!/bin/bash
# The final pipeline as one live GPU run (layer deciding at run time, not replayed): g20_best arms (DEM on, swap removed 29 Nov) on dev2 / d1raw,
# exact + truth hidden. Pass: per-frame points equal the 29 Nov replay of g20_dev2 / g20 with arm ag_v5_ivw4 (dev2 0.8766, d1 0.9348), within
# RANSAC run-to-run noise (about +-0.007 per 500 frames). Also a second sample of g20 for the 0.8714 vs 0.8798 gap.
#   cd /scratch/yashm.iitp/full_v/repo_g20_abst && sbatch --reservation=iitp --gres=gpu:2 --cpus-per-task=48 tools/param/g20_live.sbatch
#SBATCH -J ideaforge_abst_g20_live
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 03:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
set -o pipefail
B=/scratch/yashm.iitp/full_v
export REPO=$B/repo_g20_abst
export GTIFF_MAX_CUMULATED_MEM_USAGE=200000000
cd $REPO || exit 2
for t in g20live_dev2 g20live_dev2_masked3k g20live g20live_masked; do [ -e $B/eval/results/$t ] && { echo "STOP: $t exists"; exit 2; }; done
grep -q swap_vote_max tools/param/arms/g20_best_dev2.json && { echo "STOP: g20_best arms still carry the swap rule"; exit 2; }
source tools/param/mps_once.sh
X="NGPU=2 K=6 OMP=4 MODES=exact"
echo "== dev2 $(date +%T)";        env $X ARM=g20_best_dev2 TAG=g20live_dev2 SETS=dev2 bash tools/param/full_v_eval.sbatch || echo "g20live_dev2 FAILED"
echo "== d1raw $(date +%T)";       env $X ARM=g20_best_d1 TAG=g20live SETS=d1raw bash tools/param/full_v_eval.sbatch || echo "g20live FAILED"
echo "== dev2 masked $(date +%T)"; env $X ARM=g20_best_dev2 TAG=g20live_dev2_masked3k MASK=3000 SETS=dev2 bash tools/param/full_v_eval.sbatch || echo "g20live_dev2_masked3k FAILED"
echo "== d1 masked $(date +%T)";   env $X ARM=g20_best_d1 TAG=g20live_masked MASK=1000 SETS=d1raw bash tools/param/full_v_eval.sbatch || echo "g20live_masked FAILED"
echo "== done $(date +%T)"
