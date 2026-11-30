"""Audit of the Thermal-UAV (IR) query set: benchmark_data/queries_ir.json and queries_ir_small.json. Read-only: changes no query file.

Sections (each prints a block; everything is also written to --out-dir/report.json):
  1. counts + spatial calib/test split (the evaluate.py --split spatial one) + footprint overlap between calib and test queries
  2. metadata sanity: where camera / resolution / FOV / altitude / heading come from (dataset field, JPEG XMP, or assumed)
  3. scale: m/px implied by the stored PNG vs altitude x FOV recomputed from independent inputs
  4. satellite coverage + whether IR tiles exist
  5. visual check PNGs for --n-viz queries: IR query (as stored) | satellite crop | 50/50 blend | query edges on satellite
  6. GT plausibility: consecutive frames in a flight, GT displacement vs speed x dt (XMP FlightX/YSpeed, UTCAtExposure)

  python scripts/check_queries_ir.py            # needs data/raw/thermal_uav (images + reference map)
"""
import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
from PIL import Image

from evaluate import spatial_split
from nadir import io as nio
from nadir import thermal
from nadir.geo import haversine_m, meters_per_deg

W, H = 1280, 1024  # image size of every metadata row (checked in section 2)
SENSOR_W_MM, SENSOR_H_MM, FOCAL_MM = 640 * 0.012, 512 * 0.012, 12.0  # M4T thermal: 640x512 @ 12 um, 12 mm lens (see section 2)
XMP_KEYS = ["GimbalYawDegree", "GimbalPitchDegree", "GimbalRollDegree", "FlightYawDegree", "FlightXSpeed", "FlightYSpeed", "FlightZSpeed",
            "RelativeAltitude", "AbsoluteAltitude", "LRFTargetDistance", "LRFStatus", "LRFTargetAbsAlt", "UTCAtExposure", "DroneModel", "RtkFlag"]


def xmp(path):
    """DJI XMP attributes of a JPEG (first 200 kB), numbers as float."""
    with open(path, "rb") as f:
        head = f.read(200_000).decode("latin-1")
    out = {k: v for k, v in re.findall(r'drone-dji:(\w+)="([^"]*)"', head) if k in XMP_KEYS}
    for k, v in out.items():
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out


def wrap180(a):
    return (np.asarray(a, float) + 180) % 360 - 180


def stat(x):
    x = np.asarray(x, float)
    return dict(min=float(x.min()), median=float(np.median(x)), max=float(x.max()))


def fmt(d, f="{:.3f}"):
    return " / ".join(f.format(d[k]) for k in ("min", "median", "max"))


def footprint(lat, lon, lat0, lon0, yaw, half_w, half_h):
    """Corners (4x2, metres east/north of lat0,lon0) of the ground rectangle seen by the image; image 'up' points along bearing `yaw`
    (the convention of build_queries_thermal.py). A 180 deg error in yaw leaves the rectangle unchanged."""
    m_lat, m_lon = meters_per_deg(lat0)
    c = np.array([(lon - lon0) * m_lon, (lat - lat0) * m_lat])
    t = np.radians(yaw)
    u, v = np.array([np.cos(t), -np.sin(t)]), np.array([np.sin(t), np.cos(t)])  # image right / up in (east, north)
    return np.array([c + sx * half_w * u + sy * half_h * v for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def convex_overlap(a, b):
    """Separating-axis test for two rectangles (4x2): True if they overlap by more than a touch."""
    for p in (a, b):
        for i in range(2):
            ax = p[i + 1] - p[i]
            ax = np.array([-ax[1], ax[0]]) / np.hypot(*ax)
            pa, pb = a @ ax, b @ ax
            if pa.max() <= pb.min() or pb.max() <= pa.min():
                return False
    return True


def load_rows(root, queries):
    """{query id: metadata row + xmp} (queries are matched to metadata rows by their ground-truth lat/lon)."""
    rows = {(round(r["lat"], 9), round(r["lon"], 9)): r for r in thermal.load_test(root)}
    out = {}
    for q, v in queries.items():
        r = dict(rows[(round(v["gt_lat"], 9), round(v["gt_lon"], 9))])
        r.update(xmp(r["path"]))
        out[q] = r
    return out


def section_split(name, queries, rows, report):
    split = spatial_split(queries)
    print(f"\n=== 1. counts + split: {name} ===")
    n = Counter(split.values())
    print(f"{len(queries)} queries  calib {n['calib']} / test {n['test']}  ({n['calib'] / len(queries):.1%} calib)")
    lat0 = {}
    for v in queries.values():
        lat0.setdefault(v["region"], []).append(v["gt_lat"])
    lat0 = {r: float(np.mean(x)) for r, x in lat0.items()}
    cells = {}
    for q, v in queries.items():
        m_lat, m_lon = meters_per_deg(lat0[v["region"]])
        cells.setdefault((v["region"], int(np.floor(v["gt_lon"] * m_lon / 500)), int(np.floor(v["gt_lat"] * m_lat / 500))), []).append(q)
    print("spatial blocks = 500 m x 500 m cells by GT position, per region (evaluate.py spatial_split, seed 0):")
    for r in sorted(lat0):
        ks = [k for k in cells if k[0] == r]
        per = lambda part: [len(cells[k]) for k in ks if split[cells[k][0]] == part]
        print(f"  {r}: {len(ks)} cells  calib {len(per('calib'))} cells / {sum(per('calib'))} q   test {len(per('test'))} cells / {sum(per('test'))} q"
              f"   queries per cell min/median/max {min(map(len, (cells[k] for k in ks)))}/{int(np.median([len(cells[k]) for k in ks]))}/{max(map(len, (cells[k] for k in ks)))}")
    # footprint overlap: calib vs test, same region
    fp, ctr = {}, {}
    for q, v in queries.items():
        r = rows[q]
        g = 2 * v["altitude_m"] * np.tan(np.radians(r["fov"]) / 2) / W  # native m/px as built
        la0 = lat0[v["region"]]
        fp[q] = footprint(v["gt_lat"], v["gt_lon"], la0, 112.99, v["heading_deg"], W * g / 2, H * g / 2)
        ctr[q] = fp[q].mean(0)
    cal = [q for q in queries if split[q] == "calib"]
    tst = [q for q in queries if split[q] == "test"]
    pairs, tests_hit, dmin = 0, set(), 1e9
    cc = np.array([ctr[q] for q in cal])
    for q in tst:
        d = np.hypot(*(cc - ctr[q]).T)
        dmin = min(dmin, d.min())
        for j in np.flatnonzero(d < 700):  # footprint half-diagonals are < 350 m
            if queries[cal[j]]["region"] == queries[q]["region"] and convex_overlap(fp[q], fp[cal[j]]):
                pairs += 1
                tests_hit.add(q)
    print(f"footprint overlap calib/test (rectangle of the image on the ground): {pairs} overlapping calib-test pairs, "
          f"{len(tests_hit)} of {len(tst)} test queries overlap >=1 calib query; nearest calib-test GT distance {dmin:.0f} m")
    report[f"split_{name}"] = dict(n=len(queries), calib=n["calib"], test=n["test"], cells=len(cells), overlap_pairs=pairs,
                                   test_with_overlap=len(tests_hit), min_gt_dist_m=float(dmin))
    return split


def section_meta(queries, rows, report):
    print("\n=== 2. metadata sanity (queries_ir.json) ===")
    R = list(rows.values())
    cam = Counter((r["width"], r["height"], r["focal_len"], r["cam_size"], r["fov"], r["pitch"], r["roll"]) for r in R)
    print(f"metadata fields, all {len(R)} rows: (width, height, focal_len, cam_size, fov, pitch, roll) = {dict(cam)}")
    print("camera model       : DJI M4T, ImageSource=InfraredCamera  [JPEG EXIF/XMP, not in the metadata json]", Counter(r["DroneModel"] for r in R))
    print(f"resolution         : {W}x{H}  [dataset field width/height]; M4T thermal sensor is 640x512, so images are 2x upsampled  [assumed from model; "
          f"fov/cam_size below agree]")
    hf, vf = (2 * np.degrees(np.arctan(s / 2 / FOCAL_MM)) for s in (SENSOR_W_MM, SENSOR_H_MM))
    print(f"FOV                : 35.4 deg  [dataset field `fov`]; 12 mm lens on 640 px x 12 um = {SENSOR_W_MM:.2f} mm gives HFOV {hf:.2f} deg, VFOV {vf:.2f} deg, "
          f"diagonal {np.hypot(SENSOR_W_MM, SENSOR_H_MM):.2f} mm = cam_size 9.83.  `fov` = horizontal: confirmed by consistency, "
          f"NOT documented. (cam_size/focal_len alone would give {2 * np.degrees(np.arctan(9.83 / 2 / 12)):.1f} deg: cam_size is the diagonal, not the width)")
    rel, lrf = np.array([r["rel_height"] for r in R]), np.array([r["LRFTargetDistance"] for r in R])
    rel_alt = np.array([r["RelativeAltitude"] for r in R])
    print(f"altitude           : json altitude_m = metadata rel_height. max|rel_height - XMP LRFTargetDistance| = {np.abs(rel - lrf).max():.3f} m  -> it IS the "
          f"laser-rangefinder distance to the ground [XMP, verified]; LRFStatus {dict(Counter(r['LRFStatus'] for r in R))}. Pitch -90 so slant = height above ground. "
          f"XMP RelativeAltitude (above take-off) differs: median ratio to rel_height {np.median(rel_alt / rel):.3f} (range {(rel_alt / rel).min():.3f}-{(rel_alt / rel).max():.3f}) - not used")
    yaw = np.array([r["yaw"] for r in R])
    fy, gy = np.array([r["FlightYawDegree"] for r in R]), np.array([r["GimbalYawDegree"] for r in R])
    d = wrap180(gy - fy)
    print(f"heading            : json heading_deg = metadata yaw = XMP FlightYawDegree (max diff {np.abs(wrap180(yaw - fy)).max():.2f} deg)  [dataset field]. "
          f"GimbalYawDegree (camera) minus FlightYawDegree: median {np.median(np.abs(d)):.1f} deg abs, |d|>90 for {(np.abs(d) > 90).sum()}/{len(d)}, "
          f"GimbalRoll {dict(Counter(r['GimbalRollDegree'] for r in R))}")
    print("                     rotation sign (image up = bearing yaw) and the 180 deg / gimbal-vs-body question are ASSUMED: see section 5 images")
    print(f"gsd_m              : {Counter(v['gsd_m'] for v in queries.values())}  [builder arg --gsd; must equal tile gsd]")
    print(f"prior              : random point within 5 km of GT (seed 0)  [synthetic]; actual max {max(haversine_m(v['gt_lat'], v['gt_lon'], v['prior_lat'], v['prior_lon']) for v in queries.values()):.0f} m")
    report["meta"] = dict(camera={str(k): n for k, n in cam.items()}, gimbal_minus_flight_yaw_abs_gt90=int((np.abs(d) > 90).sum()), lrf_vs_relheight_max_diff=float(np.abs(rel - lrf).max()),
                          hfov_sensor_deg=hf)


def section_scale(queries, rows, report):
    print("\n=== 3. scale (queries_ir.json) ===")
    hf = 2 * np.arctan(SENSOR_W_MM / 2 / FOCAL_MM)
    ids, a, b = list(queries), [], []
    for q in ids:
        v, r = queries[q], rows[q]
        w, h = Image.open(v["image"]).size
        t = np.radians(v["heading_deg"])
        s = (w + h) / ((W + H) * (abs(np.sin(t)) + abs(np.cos(t))))  # PNG size = rotated bbox of the resized image
        claimed = s * v["gsd_m"]  # native m/px the PNG was resized by
        a.append(claimed / (2 * v["altitude_m"] * np.tan(np.radians(r["fov"]) / 2) / W))  # vs the builder formula
        b.append(claimed / (2 * r["LRFTargetDistance"] * np.tan(hf / 2) / W))  # vs LRF distance + sensor-derived HFOV
    a, b = np.array(a), np.array(b)
    nat = np.array([2 * queries[q]["altitude_m"] * np.tan(np.radians(rows[q]["fov"]) / 2) / W for q in ids])
    print(f"native m/px from altitude x FOV: {fmt(stat(nat), '{:.3f}')} (min/median/max); resize factor to 1 m/px {fmt(stat(nat / 1.0), '{:.3f}')}")
    print(f"PNG-implied / (altitude_m x metadata fov):        {fmt(stat(a), '{:.4f}')} (min/median/max)   [checks the stored PNGs were built as documented; +-0.5% is pixel rounding]")
    print(f"PNG-implied / (XMP LRF distance x sensor HFOV {np.degrees(hf):.2f}): {fmt(stat(b), '{:.4f}')}   [independent inputs]")
    bad = [(q, float(x)) for q, x in zip(ids, a) if abs(x - 1) > .1] + [(q, float(x)) for q, x in zip(ids, b) if abs(x - 1) > .1]
    print(f"queries off by >10%: {len(bad)}" + (f"  {bad[:20]}" if bad else ""))
    report["scale"] = dict(png_vs_builder=stat(a), png_vs_independent=stat(b), off_gt10pct=bad)


def section_sat(queries, root, report):
    print("\n=== 4. satellite coverage ===")
    m = thermal.ThermalMap(root)
    E1, N1 = m.x0 + m.w * m.res_x, m.y0 - m.h * m.res_y
    print(f"reference map: {root}/reference_map/changsha/ref.tif  (one map for the whole dataset, shared by thermal_city1 and thermal_village1)")
    print(f"  source: dataset-supplied RGB satellite GeoTIFF (HF FloralHercules/Thermal-UAV, SCC-Loc); imagery provider/date not in the tif tags")
    print(f"  CRS EPSG:32649 (WGS84 / UTM 49N), {m.res_x:.4f} x {m.res_y:.4f} m/px, {m.w} x {m.h} px = {m.w * m.res_x / 1000:.1f} x {m.h * m.res_y / 1000:.1f} km, "
          f"E {m.x0:.0f}..{E1:.0f}, N {N1:.0f}..{m.y0:.0f}; rows ~0.9 deg off true north (ThermalMap.crop corrects)")
    E, N = thermal.latlon_to_utm(np.array([v["gt_lat"] for v in queries.values()]), np.array([v["gt_lon"] for v in queries.values()]))
    pe, pn = thermal.latlon_to_utm(np.array([v["prior_lat"] for v in queries.values()]), np.array([v["prior_lon"] for v in queries.values()]))
    inside = lambda e, n: ((e >= m.x0) & (e < E1) & (n > N1) & (n <= m.y0))
    for r in sorted({v["region"] for v in queries.values()}):
        k = np.array([v["region"] == r for v in queries.values()])
        print(f"  {r}: {k.sum()} GT points in UTM box E {E[k].min():.0f}..{E[k].max():.0f} N {N[k].min():.0f}..{N[k].max():.0f} "
              f"({(E[k].max() - E[k].min()) / 1000:.1f} x {(N[k].max() - N[k].min()) / 1000:.1f} km); min margin to map edge "
              f"{min(E[k].min() - m.x0, E1 - E[k].max(), N[k].min() - N1, m.y0 - N[k].max()):.0f} m")
    print(f"  GT inside map: {inside(E, N).mean():.1%};  5 km priors inside map: {inside(pe, pn).mean():.1%}")
    tiles = json.load(open("data/tiles/tiles.json")) if os.path.exists("data/tiles/tiles.json") else {}
    reg = Counter(t["region"] for t in tiles.values())
    sz = Image.open(next(iter(tiles.values()))["image"]).size if tiles else None
    ir = [r for r in reg if r.startswith("thermal")]
    # tile grid the EO recipe would give over the whole map: 1024 m tiles, stride 512 m
    nx, ny = int(np.ceil((m.w * m.res_x - 1024) / 512)) + 1, int(np.ceil((m.h * m.res_y - 1024) / 512)) + 1
    print(f"  tiles: data/tiles/tiles.json has {len(tiles)} tiles, regions {dict(reg)}, PNG size {sz}; thermal tiles present: {bool(ir)}")
    print(f"  -> IR tiles at 1 m/px / 1024 px / 50% overlap DO NOT EXIST yet. Full-map grid would be {nx} x {ny} = {nx * ny} tiles "
          f"(build_tiles.cut() needs lat_min/lat_max/lon_min/lon_max on the map object, which ThermalMap lacks). Not built.")
    report["sat"] = dict(crs="EPSG:32649", res=[m.res_x, m.res_y], size_px=[m.w, m.h], gt_inside=float(inside(E, N).mean()),
                         prior_inside=float(inside(pe, pn).mean()), tiles_thermal=bool(ir), full_grid=nx * ny)
    return m


def section_viz(queries, rows, split, m, out_dir, n, seed, report):
    print(f"\n=== 5. visual check -> {out_dir} ===")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    lat0 = np.mean([v["gt_lat"] for v in queries.values()])
    m_lat, m_lon = meters_per_deg(lat0)
    cell = lambda v: (v["region"], int(v["gt_lon"] * m_lon // 500), int(v["gt_lat"] * m_lat // 500))
    pick = []
    for r in sorted({v["region"] for v in queries.values()}):
        cs = sorted({cell(v) for v in queries.values() if v["region"] == r})
        for c in [cs[i] for i in np.linspace(0, len(cs) - 1, n // 2).astype(int)]:
            pick.append(str(rng.choice([q for q, v in queries.items() if cell(v) == c])))
    out = []
    for q in pick:
        v, r = queries[q], rows[q]
        img = cv2.imread(v["image"], cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        sat = cv2.cvtColor(cv2.resize(m.crop(v["gt_lat"], v["gt_lon"], w * v["gsd_m"], h * v["gsd_m"], v["gsd_m"]), (w, h)), cv2.COLOR_RGB2GRAY)
        valid = img > 0
        lo, hi = np.percentile(img[valid], [2, 98]) if valid.any() else (0, 255)
        qs = np.clip((img.astype(float) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
        blend = np.where(valid, (0.5 * qs + 0.5 * sat), sat).astype(np.uint8)
        edge = cv2.cvtColor(sat, cv2.COLOR_GRAY2BGR)
        edge[cv2.Canny(cv2.GaussianBlur(qs, (0, 0), 1.2), 40, 100) > 0] = (0, 0, 255)
        # weak indicator: gradient-magnitude correlation with the satellite for the stored orientation and a 180 deg flip
        g = lambda x: np.hypot(cv2.Sobel(cv2.GaussianBlur(x, (0, 0), 1.5).astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(cv2.GaussianBlur(x, (0, 0), 1.5).astype(np.float32), cv2.CV_32F, 0, 1))
        ncc = lambda a, b, mk: float(np.corrcoef(a[mk], b[mk])[0, 1])
        gq, gs = g(qs), g(sat)
        c0, c180 = ncc(gq, gs, valid), ncc(gq[::-1, ::-1], gs, valid[::-1, ::-1])
        panels = [cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), cv2.cvtColor(sat, cv2.COLOR_GRAY2BGR), cv2.cvtColor(blend, cv2.COLOR_GRAY2BGR), edge]
        z = max(1, int(np.ceil(480 / h)))
        panels = [cv2.resize(p, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC) for p in panels]
        for p, t in zip(panels, ("IR as stored", "satellite", "50/50 blend", "IR edges on sat")):
            cv2.putText(p, t, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        sep = np.full((panels[0].shape[0], 4, 3), 255, np.uint8)
        both = np.hstack([x for p in panels for x in (p, sep)][:-1])
        cv2.putText(both, f"{q} {v['region']} {r['scene'].split('_')[-1]} {split[q]} alt={v['altitude_m']:.0f}m yaw={v['heading_deg']} "
                    f"gimbal={r['GimbalYawDegree']:.0f} gradNCC 0deg={c0:.2f} 180deg={c180:.2f}", (6, both.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.imwrite(os.path.join(out_dir, f"{q}.png"), both)
        out.append(dict(id=q, ncc0=c0, ncc180=c180))
        print(f"  saved {q}.png  {v['region']} {r['scene']} {split[q]}  gradNCC stored {c0:+.2f} / rotated180 {c180:+.2f}")
    report["viz"] = out


def section_gt(queries, rows, report, jump_pct=30, jump_abs=15.0):
    print("\n=== 6. GT plausibility: consecutive frames per flight ===")
    fl = {}
    for q, r in rows.items():
        f = re.search(r"/(DJI_\d{12}_\d+)_test", r["name"]).group(1)
        fl.setdefault((r["scene"], f), []).append(q)
    res, flagged, gaps = [], [], 0
    print(f"{'flight':45s} {'n':>4s} {'dt med s':>8s} {'GT v med':>8s} {'XMP v med':>9s} {'|d-v*dt| p50/max m':>19s} {'bearing err med/max':>20s} {'flags':>5s}")
    for key, ids in sorted(fl.items()):
        ids = sorted(ids, key=lambda q: rows[q]["UTCAtExposure"] if isinstance(rows[q]["UTCAtExposure"], str) else q)
        t = np.array([datetime.fromisoformat(rows[q]["UTCAtExposure"]).timestamp() for q in ids])
        la, lo = np.array([queries[q]["gt_lat"] for q in ids]), np.array([queries[q]["gt_lon"] for q in ids])
        d = haversine_m(la[:-1], lo[:-1], la[1:], lo[1:])
        dt = np.diff(t)
        vx = np.array([[rows[q]["FlightXSpeed"], rows[q]["FlightYSpeed"]] for q in ids])  # NED: x north, y east
        vm = 0.5 * (vx[:-1] + vx[1:])
        exp = np.hypot(*vm.T) * dt
        m_lat, m_lon = meters_per_deg(la.mean())
        disp = np.c_[(lo[1:] - lo[:-1]) * m_lon, (la[1:] - la[:-1]) * m_lat]  # east, north
        brg_gt, brg_v = np.degrees(np.arctan2(disp[:, 0], disp[:, 1])), np.degrees(np.arctan2(vm[:, 1], vm[:, 0]))
        brg_err = np.abs(wrap180(brg_gt - brg_v))
        moving = np.hypot(*vm.T) > 2
        resid = np.abs(d - exp)
        regular = dt < 10  # larger gaps = missing frames / turns / pauses: counted, not judged
        gaps += int((~regular).sum())
        bad = regular & ((resid > jump_abs) | ((exp > 2) & (np.abs(d / np.maximum(exp, 1e-6) - 1) * 100 > jump_pct)) | (moving & (brg_err > 45)))
        for i in np.flatnonzero(bad):
            flagged.append(dict(flight=f"{key[0]}/{key[1]}", a=ids[i], b=ids[i + 1], dt=float(dt[i]), gt_m=float(d[i]), exp_m=float(exp[i]), bearing_err=float(brg_err[i])))
        print(f"{key[0].replace('_300_ortho', '') + '/' + key[1][4:16] + key[1][-4:]:45s} {len(ids):4d} {np.median(dt):8.2f} {np.median(d / dt):8.2f} {np.median(np.hypot(*vm.T)):9.2f} "
              f"{np.median(resid[regular]):9.1f}/{resid[regular].max():<9.1f} {np.median(brg_err[moving & regular]):9.1f}/{brg_err[moving & regular].max():<9.1f} {int(bad.sum()):5d}")
        res.append(dict(flight=f"{key[0]}/{key[1]}", n=len(ids), flags=int(bad.sum())))
    print(f"gaps >=10 s between kept frames (not judged): {gaps}.  flagged pairs (|d - |v|dt| > {jump_abs:.0f} m, or ±{jump_pct}% when v*dt>2 m, or bearing off the velocity by >45 deg when moving): {len(flagged)}")
    for f in flagged[:25]:
        print(f"   {f['flight'][-32:]} {f['a']}->{f['b']} dt {f['dt']:.1f}s GT {f['gt_m']:.1f} m expected {f['exp_m']:.1f} m bearing err {f['bearing_err']:.0f}")
    report["gt"] = dict(flights=res, gaps=gaps, flagged=flagged)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", default="benchmark_data/queries_ir.json")
    ap.add_argument("--small", default="benchmark_data/queries_ir_small.json")
    ap.add_argument("--root", default="data/raw/thermal_uav")
    ap.add_argument("--out-dir", default="runs/ir_check")
    ap.add_argument("--n-viz", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    queries, small = nio.load_queries(args.queries), nio.load_queries(args.small)
    rows = load_rows(args.root, queries)
    report = {}
    print(f"queries_ir.json: {len(queries)}, queries_ir_small.json: {len(small)} ({len(set(small) - set(queries))} ids not in the full file); "
          f"PNGs present: {sum(os.path.exists(v['image']) for v in queries.values())}")
    split = section_split("full", queries, rows, report)
    section_split("small", small, {q: rows[q] for q in small}, report)
    section_meta(queries, rows, report)
    section_scale(queries, rows, report)
    m = section_sat(queries, args.root, report)
    os.makedirs(args.out_dir, exist_ok=True)
    section_viz(queries, rows, split, m, args.out_dir, args.n_viz, args.seed, report)
    section_gt(queries, rows, report)
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
