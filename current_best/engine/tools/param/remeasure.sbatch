#!/bin/bash
# Job 2 of the run-1 follow-up (9 Nov). (1) Job A's stock arms and job B's wrong-metadata run again on the raw-image d1 sets (d1raw, HN120raw):
# the d1 rows of 801677 / 801679 used double-undistorted images. The control (shipped full_v, gate 6) is looks.sbatch's looks_off run.
# (2) C3: coarse only (arm coarse_only: no fine, no fallback) with every ranker's list logged, on BrazoriaTX, both Agulhas flights and
# P4_test300's frames at 1000 m or higher. Submit from stanishq with the user's OK. REPO must hold this code (repo_v3).
#SBATCH -J ideaforge_fullv_remeasure
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 08:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
set -eo pipefail
B=/scratch/yashm.iitp/full_v
export REPO=${REPO:-$B/repo_v3}
PY=/scratch/yashm.iitp/envs/nadir/bin/python
D1=${D1:-"d1raw HN120raw"}
ARMS=${ARMS:-"stock_all stock_tokens stock_desc stock_fine"}
cd $REPO
source tools/param/mps_once.sh
for a in $ARMS; do
  echo "== raw_base_$a $(date +%T)"
  TAG=raw_base_$a ARM=$a MODES=exact SETS="$D1" K=${K:-8} bash tools/param/full_v_eval.sbatch || echo "arm $a FAILED"
done
echo "== raw_tune (wrong metadata) $(date +%T)"
TAG=raw_tune ARM=tune MODES=wrong SETS="$D1" K=${K:-8} bash tools/param/full_v_eval.sbatch || echo "raw_tune FAILED"
echo "== c3_coarse $(date +%T)"
ONLY=$B/eval/c3_frames.txt
$PY - $B/eval/sets $ONLY <<'EOF'
import csv, sys
sets, out = sys.argv[1], open(sys.argv[2], "w")
for s, min_alt in [("20231012t161514_BrazoriaTX", 0), ("20231109t121336_AgulhasBox5ZA", 0), ("20231109t121532_AgulhasBox5ZA", 0), ("P4_test300", 1000)]:
    for r in csv.DictReader(open(f"{sets}/{s}/metadata.csv")):
        if float(r["alt"]) >= min_alt:
            out.write(f"{s} {r['filename']}\n")
EOF
wc -l $ONLY
TAG=c3_coarse ARM=coarse_only MODES=exact ONLY=$ONLY K=${K:-8} bash tools/param/full_v_eval.sbatch || echo "c3_coarse FAILED"
echo "done $(date +%T)"
