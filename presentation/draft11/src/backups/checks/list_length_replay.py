"""Replay: what a shorter list for fine matching would cost. No new compute.

python3 -I list_length_replay.py <dir with per_frame_d1.csv and per_frame_dev2.csv>

Source: atoms-matter/ablations exp_desc_pca_bank/results/per_frame_{d1,dev2}.csv, arm "full" (= the submitted code, equal frame by
frame to the 6 Dec A100 benchmark). q1_rank = place of the true location in the list handed to fine matching (empty = not in it).
A cut at K places can only lose a photo that was answered right (points > 0) with its true place past K: those points become 0
(no match). Upper bound on the loss: it assumes no other place would have answered. Photos with a wrong answer do not exist here.
"""
import csv, sys
D = sys.argv[1].rstrip("/") + "/"
for s in ("d1", "dev2"):
    R = [r for r in csv.DictReader(open(D + f"per_frame_{s}.csv")) if r["arm"] == "full"]
    rk = [(int(r["q1_rank"]) if r["q1_rank"] else 99, float(r["points"])) for r in R]
    print(f"== {s}: {len(R)} photos, total points {sum(p for _, p in rk):.0f}; wrong answers {sum(p < 0 for _, p in rk)}")
    for K in (5, 9, 10, 15, 20, 25, 30):
        lost = [(q, p) for q, p in rk if K < q <= 30 and p > 0]
        print(f"cut at {K:2d}: photos lost {len(lost):2d}, points lost {sum(p for _, p in lost):5.0f}")
