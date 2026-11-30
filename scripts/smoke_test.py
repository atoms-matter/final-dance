"""Pipeline check with NO teammate code and no torch: synthetic map/queries, built-in baselines (tile cutting, random
retrieval, fake homographies derived from ground truth), then validate_outputs.py and evaluate.py.
Writes everything under smoke/ (gitignored). The baselines live only in this file."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np

from nadir import io as nio
from nadir.geo import latlon_to_px, meters_per_deg, px_to_latlon, random_point_within


def synth_map(n, rng):
    """Textured fake aerial image: multi-scale noise + 'fields', 'roads', 'buildings'."""
    img = np.zeros((n, n, 3), np.float32)
    for s in (8, 16, 32, 64, 128, 256):
        img += cv2.resize(rng.random((n // s, n // s, 3), dtype=np.float32), (n, n), interpolation=cv2.INTER_CUBIC) * (s ** 0.5)
    img = 255 * (img - img.min()) / (img.max() - img.min())
    img = img.astype(np.uint8)
    for _ in range(600):
        x, y = rng.integers(0, n - 60, 2)
        w, h = rng.integers(8, 60, 2)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    for _ in range(80):
        p = rng.integers(0, n, 4)
        cv2.line(img, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), tuple(int(c) for c in rng.integers(0, 255, 3)), int(rng.integers(2, 6)))
    return img


def cut_tiles(mp, b, T, tiles, W):
    """Baseline tile cutter (50% overlap) - stands in for build_tiles.py."""
    n = mp.shape[0]
    os.makedirs(f"{W}/tiles", exist_ok=True)
    for y in range(0, n - T + 1, T // 2):
        for x in range(0, n - T + 1, T // 2):
            tid = f"t_{len(tiles) + 1:05d}"
            cv2.imwrite(f"{W}/tiles/{tid}.png", mp[y:y + T, x:x + T])
            la1, lo0 = px_to_latlon(x, y, b, n, n)
            la0, lo1 = px_to_latlon(x + T, y + T, b, n, n)
            tiles[tid] = dict(image=f"{W}/tiles/{tid}.png", region="syn", lat_min=la0, lat_max=la1, lon_min=lo0, lon_max=lo1)


def contains(t, q):
    return t["lat_min"] <= q["gt_lat"] <= t["lat_max"] and t["lon_min"] <= q["gt_lon"] <= t["lon_max"]


def fake_match(q, t, rng, Qsz, T):
    """Baseline matcher: tile containing GT -> true translation H + noise, many inliers; others -> null/low-inlier junk."""
    if contains(t, q):
        x, y = latlon_to_px(q["gt_lat"], q["gt_lon"], t, T, T)
        x += rng.normal(0, 20 if rng.random() < 0.3 else 2); y += rng.normal(0, 2)
        n = int(rng.integers(30, 200))
        return n, n / 300, [[1, 0, x - Qsz / 2], [0, 1, y - Qsz / 2], [0, 0, 1]]
    if rng.random() < 0.5:
        return 0, 0.0, None
    return int(rng.integers(4, 40)), 0.05, [[1, 0, float(rng.uniform(-200, 400))], [0, 1, float(rng.uniform(-200, 400))], [0, 0, 1]]


def run(cmd):
    print("\n$", " ".join(cmd))
    r = subprocess.run([sys.executable] + cmd, cwd=ROOT)
    if r.returncode:
        sys.exit(f"smoke test FAILED at: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", default="smoke")
    ap.add_argument("--n-queries", type=int, default=24)
    a = ap.parse_args()
    W = a.workdir
    rng = np.random.default_rng(0)
    N, GSD, Q, T = 2400, 1.0, 400, 512
    os.makedirs(f"{W}/queries", exist_ok=True)
    mp = synth_map(N, rng)
    cv2.imwrite(f"{W}/map.png", mp)
    m_lat, m_lon = meters_per_deg(30.0)
    b = dict(lat_max=30.0, lat_min=30.0 - N * GSD / m_lat, lon_min=114.0, lon_max=114.0 + N * GSD / m_lon)

    queries = {}
    for i in range(a.n_queries):
        x, y = rng.integers(300, N - 300 - Q, 2)
        crop = mp[y:y + Q, x:x + Q].copy()
        ir = i % 4 == 3
        if ir:
            crop = cv2.cvtColor(cv2.cvtColor(cv2.GaussianBlur(255 - crop, (5, 5), 0), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        qid = f"q_{i + 1:04d}"
        cv2.imwrite(f"{W}/queries/{qid}.png", crop)
        glat, glon = px_to_latlon(x + Q / 2, y + Q / 2, b, N, N)
        plat, plon = random_point_within(glat, glon, 5000, rng)
        queries[qid] = dict(image=f"{W}/queries/{qid}.png", modality="IR" if ir else "EO", gt_lat=float(glat), gt_lon=float(glon),
                            prior_lat=float(plat), prior_lon=float(plon), altitude_m=300.0 + 100 * (i % 4), heading_deg=None,
                            gsd_m=GSD, region="syn")
    tiles = {}
    cut_tiles(mp, b, T, tiles, W)
    nio.save_json(queries, f"{W}/queries.json")
    nio.save_json(tiles, f"{W}/tiles/tiles.json")

    # baseline retrieval: random scores (top-10 of all tiles), plus the GT tile forced in for half the queries
    tid = list(tiles)
    ret = {}
    for q, v in queries.items():
        pick = list(rng.permutation(tid)[:10])
        gt = next(t for t in tid if contains(tiles[t], v))
        if rng.random() < 0.5 and gt not in pick:
            pick[-1] = gt
        sc = sorted(rng.random(10), reverse=True)
        ret[q] = [dict(tile=str(t), score=float(s)) for t, s in zip(pick, sc)]
    nio.save_json(ret, f"{W}/runs/retrieval_random.json")

    def write_match(name, todo):
        out = {}
        for q, ts in todo.items():
            out[q] = []
            for t in ts:
                n, r, H = fake_match(queries[q], tiles[t], rng, Q, T)
                out[q].append(dict(tile=t, inliers=n, inlier_ratio=r, H=H, time_s=0.01))
        nio.save_json(out, f"{W}/runs/{name}.json")

    write_match("match_fake__random", {q: [e["tile"] for e in l] for q, l in ret.items()})
    write_match("match_fake__oracle", {q: [next(t for t in tid if contains(tiles[t], v))] for q, v in queries.items()})

    qa, ta = ["--queries", f"{W}/queries.json"], ["--tiles", f"{W}/tiles/tiles.json"]
    run(["scripts/validate_outputs.py", f"{W}/tiles/tiles.json"])
    run(["scripts/validate_outputs.py", f"{W}/queries.json"])
    run(["scripts/validate_outputs.py", f"{W}/runs/retrieval_random.json", *qa, *ta])
    run(["scripts/validate_outputs.py", f"{W}/runs/match_fake__random.json", *qa, *ta, "--retrieval", f"{W}/runs/retrieval_random.json"])
    run(["scripts/validate_outputs.py", f"{W}/runs/match_fake__oracle.json", *qa, *ta])
    run(["scripts/evaluate.py", *qa, *ta, "--runs", f"{W}/runs", "--out", f"{W}/results/final_table.csv", "--legacy"])

    import pandas as pd
    df = pd.read_csv(f"{W}/results/final_table.csv")
    orc = df[(df.retriever == "oracle") & (df.modality == "EO")]
    assert len(df) == 4 and len(orc), f"unexpected table: {len(df)} rows"
    assert float(orc.availability.iloc[0]) == 1.0 and float(orc.median_error_m.iloc[0]) < 10, "oracle with GT-derived H should be near-perfect"
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
