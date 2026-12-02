#!/bin/bash
# Whole-frame speed test ON THE ORIN: the real pipeline (tools/run_local.py, 27 s clock) on the first N d1raw frames, today's code vs the
# speed_v2 versions, in ABBA order (base, ar7, ar7, base by default) so heating up and clock drift hit both sides equally.
#   bash tools/jetson/frames.sh                         # ~1 h at 15 W (4 runs x 60 frames)
#   ARMS="base ar7 ar3" ORDER=once bash tools/jetson/frames.sh
#   N=20 ORDER=once bash tools/jetson/frames.sh         # quick look, ~10 min
#   SET_DIR=<dir> bash tools/jetson/frames.sh           # another set, e.g. the 60 slowest board frames (orin_data/d1slow60)
# Arms: base = shipped defaults; ar7 = best on PARAM emulation (planar3m->bf16 corr, fused rerank, lean CFOG, fine schedule, GPU verify_z);
# ar3 = ar7 without bf16; v2_exact = only the exact versions. Files: tools/param/arms/<arm>.json.
# Records per run: power mode, clocks, tegrastats (power, temperature, GPU load), the per-frame results and a summary; at the end a
# paired per-frame comparison of every arm against base on the same frames. Does not change the power mode or run jetson_clocks:
# set them before (and say which in the notes) - the competition runs at 15 W, so that is the number that counts.
set -o pipefail
PY=${PY:-python3}; DATA=${DATA:-$HOME/geoloc_data}; N=${N:-60}; ARMS=${ARMS:-"base ar7"}; ORDER=${ORDER:-abba}
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd $REPO
OUT=${OUT:-$HOME/speed_v2_out/frames_$(date +%Y%m%d_%H%M%S)}; mkdir -p $OUT
export PYTHONPATH=$REPO TORCH_HOME=$DATA
cfg=$DATA/board_config.json; sd=${SET_DIR:-$DATA/sets/d1raw}      # SET_DIR: any organiser-layout set (images/, metadata.csv, keys.txt), e.g. the slow-60 set
[ -f $cfg ] || { echo "STOP: $cfg missing: run tools/jetson/preflight.sh first"; exit 2; }
[ -f $sd/keys.txt ] && head -$N $sd/keys.txt > $OUT/keys.txt || tail -n +2 $sd/metadata.csv | cut -d, -f1 | head -$N > $OUT/keys.txt
{ date; cat COMMIT.txt 2>/dev/null; cat /etc/nv_tegra_release 2>/dev/null | head -1; nvpmodel -q 2>/dev/null
  sudo -n jetson_clocks --show 2>/dev/null || echo "jetson_clocks --show needs sudo"; free -m; echo "arms: $ARMS order: $ORDER N: $N"; } > $OUT/board.txt 2>&1
cat $OUT/board.txt
seq=$ARMS; [ $ORDER = abba ] && seq="$ARMS $(echo $ARMS | tr ' ' '\n' | tac | tr '\n' ' ')"
i=0
for a in $seq; do
  i=$((i + 1)); tag=${i}_$a
  arm=""; [ $a = base ] || arm="--arm $REPO/tools/param/arms/$a.json"
  echo "== run $i: $a $(date +%T)"
  sync; sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true      # same cold-ish start for every run when sudo is allowed
  tegrastats --interval 1000 --logfile $OUT/$tag.tegrastats 2>/dev/null & TS=$!
  $PY tools/run_local.py --config $cfg --metadata $sd/metadata.csv --images $sd/images --keys $OUT/keys.txt --out $OUT/$tag.jsonl \
      --prior-sc --budget 27 $arm > $OUT/$tag.log 2>&1 || echo "   run $tag FAILED: see $OUT/$tag.log"
  kill $TS 2>/dev/null; wait $TS 2>/dev/null
  grep -E "speed_v2" $OUT/$tag.log | head -4
done
$PY - $OUT <<'EOF'
import json, statistics as st, sys, glob, os, re, collections
out = sys.argv[1]
runs = collections.defaultdict(list)
for f in sorted(glob.glob(f"{out}/*.jsonl")):
    arm = os.path.basename(f).split("_", 1)[1][:-6]
    d = {json.loads(l)["filename"]: json.loads(l) for l in open(f) if l.strip()}
    if d: runs[arm].append(d)
    else: print(f"{os.path.basename(f)}: no frames (run failed: see its .log)")
def summ(rs):
    r = [x for d in rs for x in d.values()]
    sec = [x["seconds"] for x in r]
    ct = lambda k: [x["debug"]["coarse"]["t"].get(k, 0.0) for x in r if x.get("debug", {}).get("coarse", {}).get("t")]
    tf = [x["debug"].get("t_fine", 0.0) for x in r if x.get("debug")]
    md = lambda v: round(st.median(v), 2) if v else None
    return dict(runs=len(rs), frames=len(r), points_per_run=round(sum(x.get("points", 0) for x in r) / len(rs), 1),
                wrong=sum(x.get("points", 0) < 0 for x in r), median_s=md(sec), mean_s=round(st.mean(sec), 2), over27=sum(s > 27 for s in sec),
                over30=sum(s > 30 for s in sec), tokens=md(ct("tokens")), cfog=md(ct("cfog")), coarse=md(ct("total")), fine=md(tf))
def power(arm):
    mw = []
    for f in glob.glob(f"{out}/*_{arm}.tegrastats"):
        for l in open(f):
            m = re.search(r"VDD_IN (\d+)mW", l)
            if m: mw.append(int(m.group(1)))
    return round(st.mean(mw) / 1000, 2) if mw else None
res = {a: dict(summ(rs), board_W=power(a)) for a, rs in runs.items()}
for a, s in res.items():
    print(a, json.dumps(s))
if "base" in runs:
    b = {k: st.mean(d[k]["seconds"] for d in runs["base"] if k in d) for k in runs["base"][0]}
    bp = {k: st.mean(d[k].get("points", 0) for d in runs["base"] if k in d) for k in runs["base"][0]}
    for a in runs:
        if a == "base": continue
        x = {k: st.mean(d[k]["seconds"] for d in runs[a] if k in d) for k in runs[a][0]}
        xp = {k: st.mean(d[k].get("points", 0) for d in runs[a] if k in d) for k in runs[a][0]}
        ks = [k for k in x if k in b]
        r = sorted(x[k] / b[k] for k in ks if b[k] > 0)
        changed = [k for k in ks if abs(xp[k] - bp[k]) > 0.01]
        print(f"{a} vs base on {len(ks)} frames: median per-frame time ratio {st.median(r):.3f} (IQR {r[len(r)//4]:.3f}-{r[3*len(r)//4]:.3f}), "
              f"points {sum(xp[k] for k in ks):.1f} vs {sum(bp[k] for k in ks):.1f}, frames with different points: {len(changed)}")
json.dump(res, open(f"{out}/summary.json", "w"), indent=1)
print("summary:", f"{out}/summary.json")
EOF
echo "done $(date +%T): $OUT"
