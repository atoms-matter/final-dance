#!/bin/bash
# final-dance main 0454a99 (engine = frozen 9cd7c2d) with coarse adapter W vs without W, all 500 d1 + 500 dev2, serve, answer_s 120; out=<run_dir>/out
#SBATCH -J abl_w_vs_no_w
#SBATCH -p gpu
#SBATCH -A nsmext
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH --mem=1M
#SBATCH --exclude=rpgpu014,rpgpu015
#SBATCH -t 02:00:00
#SBATCH -o %x_%j.out
set -uo pipefail
# Pass these four in the environment: sbatch --export=ALL,T=...,PRE=...,M=...,PY=... run.sbatch
T=${T:?run folder holding code/W, code/noW (= W + no_w.patch), cfg/, out/}
PRE=${PRE:?folder holding pre_d1/ and pre_dev2/ (preprocessing for d1 and dev2)}
M=${M:?the submission model folder}
PY=${PY:?python of the serve env}
S=/scratch/yashm.iitp; O=$T/out; SETS=$S/full_v/eval/sets
mkdir -p $O/shards
export T PRE M
log() { echo "[$(date +%T)] $*"; }
export PYTHON=$PY HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TORCH_HOME=$M/torch
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GDAL_CACHEMAX=512 GTIFF_MAX_CUMULATED_MEM_USAGE=8000000000
hostname; nvidia-smi --query-gpu=index,name,memory.total,compute_mode --format=csv,noheader
NG=$(nvidia-smi -L | wc -l)
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
MODE=$(nvidia-smi --query-gpu=compute_mode --format=csv,noheader | head -1)
PER=1; if [ "$MODE" = "Default" ] && [ "$MEM" -ge 40000 ]; then PER=2; fi
SLOTS=$((NG * PER)); log "gpus $NG mem $MEM mode $MODE -> $SLOTS slots"
$PY - <<'P'
import csv, json
import os
T, PRE, M = os.environ["T"], os.environ["PRE"], os.environ["M"]; S = "/scratch/yashm.iitp/full_v/eval/sets"
for s, d in (("d1", "d1raw"), ("dev2", "dev2")):
    rows = list(csv.DictReader(open(f"{S}/{d}/metadata.csv")))
    for w in range(2):
        with open(f"{T}/out/shards/rows_{s}_{w}.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows[w::2])
    for arm in ("W", "noW"):
        c = json.load(open(f"{T}/code/{arm}/configs/the_chosen_one_final.json"))
        c.update(models=M, preprocess=f"{PRE}/pre_{s}", images=f"{S}/{d}/images", answer_s=120.0, startup_s=1800.0)
        if arm == "noW":
            c["coarse_photo_lora"] = None
        json.dump(c, open(f"{T}/cfg/{arm}_{s}.json", "w"), indent=1)
    print(s, len(rows), "rows in 2 halves")
P
task() {
  arm=$1; s=$2; w=$3; E=$T/code/$arm; R=$O/shards/rows_${s}_$w.csv; C=$T/cfg/${arm}_$s.json; B=$O/shards/serve_${arm}_${s}_$w
  log "START $arm $s half $w gpu $CUDA_VISIBLE_DEVICES"
  ( cd $E && PYTHONPATH=$E:$E/fine_bs:$E/fine_bs/scripts:$S/audit_1121/pydeps TMPDIR=$(mktemp -d) ./run serve $C < $R > $B.stdout 2> $B.stderr )
  log "END $arm $s half $w rc=$? results $(grep -c ^RESULT $B.stdout) tracebacks $(grep -c Traceback $B.stderr)"
}
ALL=()
for s in d1 dev2; do for h in 0 1; do for a in W noW; do ALL+=("$a $s $h"); done; done; done
slot() { k=$1; export CUDA_VISIBLE_DEVICES=$((k % NG)); for ((j = k; j < ${#ALL[@]}; j += SLOTS)); do task ${ALL[$j]}; done; }
for k in $(seq 0 $((SLOTS - 1))); do slot $k > $O/worker_$k.log 2>&1 & done
wait
cat $O/worker_*.log
for a in W noW; do for s in d1 dev2; do cat $O/shards/serve_${a}_${s}_0.stdout $O/shards/serve_${a}_${s}_1.stdout > $O/serve_${a}_${s}.stdout; done; done
log "DONE"
