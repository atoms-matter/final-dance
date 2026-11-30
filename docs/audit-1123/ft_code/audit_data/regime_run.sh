#!/bin/bash
# regime_run.sh SET ARM LEVEL IMG DEMV TAG [KEYS] (24 Nov, step 2): ARM = gate20 | g20_tiltsel (d1 arms with dem_dir -> the set's DEM, no WMM declination),
# LEVEL = L0 | LA | LB, IMG = deg | clean, DEMV = dem | dem_mm. Output: audit_1121/runs_regime/<TAG>/rows.jsonl. GPU = caller.
A=/scratch/yashm.iitp/audit_1121; E=$A/engine_tiltpf2; PY=/scratch/yashm.iitp/envs/nadir/bin/python; RG=/scratch/yashm.iitp/hif_fine_v1/regime_1124
SET=$1; ARM=$2; LV=$3; IMG=$4; DV=$5; TAG=$6; KEYS=$7; D=$RG/$SET; R=$A/runs_regime/$TAG; mkdir -p $R
grep -q "^end" $R/RUN_INFO.txt 2>/dev/null && { echo "skip $TAG"; exit 0; }
MAP=$($PY -c "import json; print(json.load(open('$D/info.json'))['map'])"); CFG=/scratch/yashm.iitp/full_v/eval/maps/$MAP/config.json
$PY - <<PY
import json
a = json.load(open("$A/arms_d1/$ARM.json")); fo = a.setdefault("fine_over", {})
fo["dem_dir"] = "$D/$DV"; fo.pop("image_tilt_dem_dir", None); a["mag_declination"] = False
a["_comment"] = a.get("_comment", "") + " | 24 Nov regime test: DEM $DV of $SET, no WMM declination"
json.dump(a, open("$R/arm.json", "w"))
PY
export PYTHONPATH=$E:$E/fine_bs:$E/fine_bs/scripts:$A/pydeps TORCH_HOME=/scratch/yashm.iitp/full_v/weights/torch PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 GTIFF_MAX_CUMULATED_MEM_USAGE=200000000
export TMPDIR=/tmp/nadir_rg_${TAG}_$$; mkdir -p $TMPDIR
IM=$D/images_deg; [ "$IMG" = clean ] && IM=$D/images
{ echo "tag $TAG set $SET arm $ARM level $LV img $IMG dem $DV map $MAP start $(date -Is)"; } > $R/RUN_INFO.txt
cd $E; $PY tools/run_local.py --config $CFG --metadata $D/metadata_$LV.csv --images $IM --out $R/rows.jsonl --prior-sc --budget 27 --arm $R/arm.json ${KEYS:+--keys $KEYS} > $R/run.log 2>&1
echo "end $(date -Is) tracebacks $(grep -c Traceback $R/run.log)" >> $R/RUN_INFO.txt; tail -1 $R/run.log
