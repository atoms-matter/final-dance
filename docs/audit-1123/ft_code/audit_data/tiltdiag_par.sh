#!/bin/bash
# run tiltdiag.py over the 482 dumps in 46 parallel shards (CPU), then merge
cd /scratch/yashm.iitp/hif_fine_v1/audit_data_1123; export GTIFF_MAX_CUMULATED_MEM_USAGE=2000000000 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
P=/scratch/yashm.iitp/envs/nadir/bin/python; S=/scratch/yashm.iitp/hif_fine_v1/ft_code/audit_data/tiltdiag.py
$P - <<PY
import json; n=sorted(json.load(open("/scratch/yashm.iitp/audit_1121/dev2/fuse.json")), key=lambda x: x["name"]); print(len(n))
PY
for k in $(seq 0 45); do SHARD=$k NSH=46 $P $S tilt_part_$k.json > tilt_part_$k.log 2>&1 & done; wait
$P -c "
import json,glob; R=[]
for f in sorted(glob.glob('tilt_part_*.json')): R+=json.load(open(f))
json.dump(R,open('tilt_all.json','w')); print('merged',len(R))"
