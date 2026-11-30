#!/bin/bash
# regime_retry.sh SET ARM LEVEL IMG DEMV TAG: runs regime_run.sh on the set's frames; if the run dies on a frame (e.g. a map level not preprocessed),
# the frame that killed it is logged to skipped.txt and the rest is resumed in a new part (up to 4 times). Merges parts into <TAG>/rows.jsonl.
S=$1; ARM=$2; LV=$3; IMG=$4; DV=$5; TAG=$6; RG=/scratch/yashm.iitp/hif_fine_v1/regime_1124; RR=/scratch/yashm.iitp/audit_1121/runs_regime; P=/scratch/yashm.iitp/envs/nadir/bin/python
R=$RR/$TAG; mkdir -p $R; tail -n +2 $RG/$S/metadata_$LV.csv | cut -d, -f1 > $R/keys_all.txt; : >> $R/skipped.txt
for k in 0 1 2 3 4; do
  $P - <<PY > $R/keys_$k.txt
import json, glob
done = set()
for f in glob.glob("$RR/${TAG}_p*/rows.jsonl"):
    for l in open(f):
        try: done.add(json.loads(l)["filename"])
        except Exception: pass
skip = {l.strip() for l in open("$R/skipped.txt") if l.strip()}
print("\n".join(x.strip() for x in open("$R/keys_all.txt") if x.strip() and x.strip() not in done and x.strip() not in skip))
PY
  [ -s $R/keys_$k.txt ] || break
  bash /scratch/yashm.iitp/hif_fine_v1/ft_code/audit_data/regime_run.sh $S $ARM $LV $IMG $DV ${TAG}_p$k $R/keys_$k.txt > /dev/null 2>&1
  if grep -q Traceback $RR/${TAG}_p$k/run.log; then
    $P - <<PY >> $R/skipped.txt
import json
done = set()
try:
    for l in open("$RR/${TAG}_p$k/rows.jsonl"): done.add(json.loads(l)["filename"])
except FileNotFoundError: pass
ks = [x.strip() for x in open("$R/keys_$k.txt") if x.strip()]
nxt = [x for x in ks if x not in done]
print(nxt[0] if nxt else "")
PY
  fi
done
cat $RR/${TAG}_p*/rows.jsonl 2>/dev/null > $R/rows.jsonl; echo "$TAG rows $(wc -l < $R/rows.jsonl) skipped $(grep -c . $R/skipped.txt)" | tee $R/DONE
