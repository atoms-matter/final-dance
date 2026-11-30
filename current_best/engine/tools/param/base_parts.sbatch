#!/bin/bash
# Job A (docs/handoff/full_v-two-jobs-plan.md): base parts for the report. Phase 1: a stock-DINOv2 token store per map (tokens_stock/, own
# fitted PCA; resumable). Phase 2: the 4 arms back to back through full_v_eval.sbatch, exact mode, one result folder each (results/base_<arm>).
# The full run (results/run) is the "all trained" row. Submit from stanishq after the full run ends, with the user's OK.
#SBATCH -J ideaforge_fullv_base
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 24:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
set -eo pipefail
B=/scratch/yashm.iitp/full_v
export REPO=${REPO:-$B/repo}     # code folder (repo_v2 for jobs A and B)
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export TORCH_HOME=$B/weights/torch PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 GDAL_CACHEMAX=512
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps
SETS=${SETS:-$(ls $B/eval/sets)}
ARMS=${ARMS:-stock_all stock_tokens stock_desc stock_fine}
cd $REPO
source tools/param/mps_once.sh
MAPS=$(for s in $SETS; do $PY -c "import json;print(json.load(open('$B/eval/sets/$s/set.json'))['map'])"; done | sort -u)
i=0
for m in $MAPS; do    # phase 1: stock tokens, PRE_PAR maps per GPU at a time
  cfg=$B/eval/maps/$m/config.json
  ( CUDA_VISIBLE_DEVICES=$((i % 2)) $PY -m nadirx.preprocess --map "$($PY -c "import json;print(json.load(open('$cfg'))['map'])")" --out $B/eval/maps/$m/pre \
      --config $cfg --tokens-variants stock > $B/logs/pre_stock_$m.log 2>&1 && echo "stock tokens $m done $(date +%T)" || echo "FAILED stock tokens $m" ) &
  i=$((i + 1)); while [ $(jobs -rp | wc -l) -ge $((2 * ${PRE_PAR:-3})) ]; do sleep 5; done     # PRE_PAR builds per GPU (each used ~2.5 GB in the full run)
done
wait
du -sh $B/eval/maps/*/pre/tokens_stock 2>/dev/null || true
for a in $ARMS; do    # phase 2
  echo "== arm $a $(date +%T)"
  TAG=base_$a ARM=$a MODES=exact SETS="$SETS" SLURM_JOB_ID=${SLURM_JOB_ID}_$a bash tools/param/full_v_eval.sbatch || echo "arm $a FAILED"
done
echo "done $(date +%T)"
