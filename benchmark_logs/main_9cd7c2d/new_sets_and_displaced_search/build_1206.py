import json, os, shutil, hashlib, csv
from pathlib import Path
A = Path("/scratch/yashm.iitp/audit_1121"); F19 = A / "main_9cd7c2d_full19"; R = A / "bench_main_1206"; S = Path("/scratch/yashm.iitp")
(R / "cases").mkdir(parents=True, exist_ok=True); (R / "stores").mkdir(exist_ok=True)
if not (R / "engine").exists(): os.symlink(F19 / "engine", R / "engine")
b = (A / "pose_ablation_1206/bench.py").read_text()
old = "lon,lat,_=g.fwd(float(row['lon_gtruth']),float(row['lat_gtruth']),360*u(salts[1]),5000*math.sqrt(u(salts[0])))"
assert b.count(old) == 1
b = b.replace(old, "lon,lat,_=g.fwd(float(row['lon_gtruth']),float(row['lat_gtruth']),360*u(salts[1]),(5500+2000*u(salts[0])) if spec.get('negative') else 5000*math.sqrt(u(salts[0])))")
(R / "bench.py").write_text(b)
tmpl = json.loads((F19 / "cases/cederberg/config.json").read_text())
def shadow(name, src, dem):
    d = R / "stores" / name; d.mkdir(exist_ok=True)
    for e in Path(src).iterdir():
        if e.name != "dem" and not (d / e.name).exists(): os.symlink(e, d / e.name)
    if dem and not (d / "dem").exists(): os.symlink(dem, d / "dem")
    return str(d)
new = {}   # name -> (metadata, images, store, synthetic)
for s in ("AlisoCanyonNHigh", "GrandBlanco", "LaPlata", "NSanJacinto", "TargetArea4"):
    pre = A / f"dem_ablation_main_1205/fix/hifdem_{s}/pre" if s in ("GrandBlanco", "NSanJacinto") else S / f"full_v/eval/maps/hifdem_{s}/pre"
    new[f"hifdem_{s}"] = (S / f"full_v/eval/sets/hifdem_{s}/metadata.csv", S / f"full_v/eval/sets/hifdem_{s}/images", shadow(f"hifdem_{s}", pre, S / "full_v/eval/dem_glo30"), True)
new["FerraraIT"] = (S / "hif_fine_v1/regime_1124/mt_train_old_20230622114838_s0/metadata_LA.csv", S / "hif_fine_v1/regime_1124/mt_train_old_20230622114838_s0/images_deg", str(R / "stores/build_FerraraIT"), True)
new["VintageDairy"] = (A / "untouched_lowalt_1205/metadata.csv", A / "untouched_lowalt_1205/images", str(R / "stores/build_VintageDairy"), True)
def mkcase(name, cfg, meta, keys, neg):
    d = R / "cases" / name; d.mkdir(exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg, indent=1)); (d / "keys").write_text("\n".join(keys) + "\n")
    (d / "case.json").write_text(json.dumps(dict(metadata=str(meta), synthetic=True, negative=neg)))
def hpick(keys, n): return sorted(keys, key=lambda k: hashlib.sha256(("neg1206|" + k).encode()).digest())[:n]
units = {"ready": [], "late": []}
def add(name, nkeys, late):
    n = max(1, round(nkeys / 25)); units["late" if late else "ready"] += [(name, i, n) for i in range(n)]
# positives for the new sets (main only)
for nm, (meta, img, store, syn) in new.items():
    cfg = dict(tmpl, images=str(img), preprocess=store)
    keys = [r["filename"] for r in csv.DictReader(open(meta))]
    if nm == "VintageDairy": keys = (A / "untouched_lowalt_1205/positive.keys").read_text().split()
    mkcase(f"pos__main__{nm}", cfg, meta, keys, False); add(f"pos__main__{nm}", len(keys), nm in ("FerraraIT", "VintageDairy"))
# displaced-search safety: existing 15 HyTES cases + P4 + new sets, main and s250 control
neg = {c: (json.loads((F19 / "cases" / c / "case.json").read_text())["metadata"], json.loads((F19 / "cases" / c / "config.json").read_text())) for c in os.listdir(F19 / "cases") if c not in ("d1", "dev2", "tuav_test")}
for nm, (meta, img, store, syn) in new.items(): neg[nm] = (str(meta), dict(tmpl, images=str(img), preprocess=store))
summary = []
for nm, (meta, cfg) in sorted(neg.items()):
    rows = {r["filename"]: r for r in csv.DictReader(open(meta))}
    keys = list((F19 / "cases" / nm / "keys").read_text().split()) if (F19 / "cases" / nm).exists() else list(rows)
    if nm == "VintageDairy": keys = (A / "untouched_lowalt_1205/positive.keys").read_text().split()
    keys = hpick(keys, 100 if nm == "P4" else 40)
    hi = sum(float(rows[k]["alt"]) >= 1000 for k in keys)
    late = nm in ("FerraraIT", "VintageDairy")
    mkcase(f"neg__main__{nm}", cfg, meta, keys, True); add(f"neg__main__{nm}", len(keys), late)
    if hi:
        c2 = dict(cfg); c2.pop("s250_high", None)
        mkcase(f"neg__s250__{nm}", c2, meta, keys, True); add(f"neg__s250__{nm}", len(keys), late)
    summary.append((nm, len(keys), hi))
for k, v in units.items():
    v.sort(key=lambda u: (u[1], u[0])); (R / f"lane-{k}.tsv").write_text("".join(f"{a}\t{i}\t{n}\n" for a, i, n in v))
print(units["ready"][:2], len(units["ready"]), len(units["late"]))
for s in summary: print("neg", s)
