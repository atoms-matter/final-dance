"""Diagnostic images of the oracle conditions on the frozen test set (runs/oblique/fig_*.jpg): original frame | the query of the condition (a: nadir-assumption query, b / c: rectified window) | the
GPS-centred 1200 m oracle crop with the true drone position (green) and the condition's output (red). One success and one failure per condition where they exist (a has no success: it never lands within 8 sigma).

  python scripts/oblique_figures.py [--out runs/oblique]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np

import oblique_oracle as OO
from nadir import oblique as OB
from nadir import thermal
from nadir.geo import meters_per_deg


def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def fit(img, h):
    s = h / img.shape[0]
    return cv2.cvtColor(cv2.resize(img, (round(img.shape[1] * s), h), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testset", default="runs/oblique/testset.json")
    ap.add_argument("--oracle", default="runs/oblique/oracle.json")
    ap.add_argument("--map-root", default="data/raw/thermal_uav")
    ap.add_argument("--out", default="runs/oblique")
    a = ap.parse_args()
    fr = {f["name"]: f for f in json.loads(Path(a.testset).read_text())}
    o = json.loads(Path(a.oracle).read_text())
    ok = lambda n, c: o[n][c]["ok"] and "err_m" in o[n][c]
    med = lambda L: sorted(L, key=lambda t: t[1])[len(L) // 2][0] if L else None
    picks = {
        "a_failure": ("a", med([(n, o[n]["a"]["err_m"]) for n in o if ok(n, "a")])),
        "b_success": ("b", med([(n, o[n]["b"]["err_m"]) for n in o if ok(n, "b") and o[n]["b"]["err_m"] < 25])),
        "b_failure": ("b", med([(n, o[n]["b"]["inliers"]) for n in o if not o[n]["b"]["ok"] and fr[n]["place"] == "Urban"])),
        "c_success": ("c", min(((n, o[n]["c"]["err_m"]) for n in o if ok(n, "c")), key=lambda t: t[1])[0]),
        "c_failure": ("c", max(((n, o[n]["c"]["err_m"]) for n in o if ok(n, "c")), key=lambda t: t[1])[0]),
    }
    tmap = thermal.ThermalMap(a.map_root, "changsha")
    conv = OB.Convention()
    for key, (c, n) in picks.items():
        f = fr[n]
        row = f["row"]
        lat, lon = float(row["lat"]), float(row["lon"])
        native = OO.read_gray(f["path"])
        rec = OB.record(row, n)
        q = OO.nadir_query(native, rec, conv) if c == "a" else OB.Rectified(native, rec, conv, OO.GSD, OO.WINDOW).image
        gray, _ = OO.oracle_crop(tmap, lat, lon)
        crop = fit(gray, 640)
        mlat, mlon = meters_per_deg(lat)
        r = o[n][c]
        cx = cy = 320
        cv2.drawMarker(crop, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
        if "lat" in r:
            px = int(cx + (r["lon"] - lon) * mlon / (OO.CROP_M / 640))
            py = int(cy - (r["lat"] - lat) * mlat / (OO.CROP_M / 640))
            cv2.drawMarker(crop, (px, py), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 24, 2)
        res = f"{r['inliers']} inliers, " + (f"err {r['err_m']:.0f} m" if "err_m" in r else "no answer")
        panels = [label(fit(native, 640), f"{f['place']} {f['tod']} H{f['H']} P{f['P']} {f['track']}"), label(fit(q, 640), "nadir-assumption query" if c == "a" else "rectified window (c: same)" if c == "c" else "rectified window"),
                  label(crop, f"oracle crop 1200 m; green truth, red output ({c}: {res})")]
        cv2.imwrite(str(Path(a.out) / f"fig_{key}.jpg"), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(key, n, res)


if __name__ == "__main__":
    main()
