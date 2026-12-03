#!/bin/sh
# Board A/B of the decision-identical speed settings (clean-1203): reference arm (a0b11cc speed settings) vs the fast end-term arm, the same
# frames, one after the other, with tegrastats logging unified memory. Run inside the end-term image with the mounts of run_set.sh.
#   sh ab_fast.sh [n frames]        then: python3 tools/orin/ab_read.py /out/ab
# Rule (fixed 3 Dec, before any board run): adopt the fast arm on the board if
#   (1) it finishes every frame with no out-of-memory, no engine error and no frame over 30 s;
#   (2) peak unified memory (tegrastats RAM) stays <= 14,000 MB of the 16 GB (2 GB margin for the harness and the OS);
#   (3) its median and p90 frame time are not higher than the reference's;
#   (4) answers are identical except frames the reference loses or answers near the 27 s deadline.
set -eu
N=${1:-60}
OUT=/out/ab; mkdir -p "$OUT"
for ARM in endterm_ref_a0b11cc endterm_ours_no_abstention; do
  D="$OUT/$ARM"; mkdir -p "$D"
  ( tegrastats --interval 500 > "$D/tegrastats.log" 2>&1 & echo $! > "$D/tegra.pid" ) || true
  OUTDIR="$D" sh "$(dirname "$0")/run_set.sh" "$ARM" "$N" || echo "arm $ARM exited $?" | tee -a "$D/error.txt"
  [ -f "$D/tegra.pid" ] && kill "$(cat "$D/tegra.pid")" 2>/dev/null || true
  for f in run.jsonl summary.txt stderr.log info.txt; do [ -f "/out/$f" ] && mv "/out/$f" "$D/$f"; done
done
echo "done: python3 tools/orin/ab_read.py $OUT"
