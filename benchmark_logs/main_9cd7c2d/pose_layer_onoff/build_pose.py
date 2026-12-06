import json, shutil, os, random
from pathlib import Path
S = Path("/scratch/yashm.iitp/audit_1121/main_9cd7c2d_full19"); R = Path("/scratch/yashm.iitp/audit_1121/pose_ablation_1206")
(R / "cases").mkdir(parents=True, exist_ok=True)
for f in ("bench.py",):
    shutil.copy(S / f, R / f)
if not (R / "engine").exists(): os.symlink(S / "engine", R / "engine")
OLD = {"bands": [350, 1000, 1500], "s_imu": [1.7, 0.77, 0.75, 0.89], "cal": [94.7, 15.36, 5.406, 5.736]}
def arm(name, c):
    fo = c["fine_over"]
    if name == "nodem":
        src = Path(c["preprocess"]); dst = R / "stores_nodem" / src.name; dst.mkdir(parents=True, exist_ok=True)
        for e in src.iterdir():
            if e.name != "dem" and not (dst / e.name).exists(): os.symlink(e, dst / e.name)
        assert not (dst / "dem").exists()
        c["preprocess"] = str(dst)
    if name == "imu": fo["image_tilt_max_deg"] = -1.0
    if name == "band4": fo["image_tilt_weight_frame"] = OLD
    return c
cases = [c for c in sorted(os.listdir(S / "cases")) if c not in ("d1", "dev2")]
units = []
for case in cases:
    keys = (S / "cases" / case / "keys").read_text().split()
    if case == "tuav_test": keys = keys[::4]
    hasdem = case not in ("P4", "tuav_test")
    for a in ["full", "imu", "band4"] + (["nodem"] if hasdem else []):
        d = R / "cases" / f"{a}__{case}"; d.mkdir(exist_ok=True)
        shutil.copy(S / "cases" / case / "case.json", d / "case.json")
        c = json.loads((S / "cases" / case / "config.json").read_text())
        (d / "config.json").write_text(json.dumps(arm(a, c), indent=1))
        (d / "keys").write_text("\n".join(keys) + "\n")
        n = max(1, round(len(keys) / 30))
        units += [(f"{a}__{case}", i, n, len(keys) / n) for i in range(n)]
# 2 nodes x 2 GPUs = 4 lanes; balance frames; same shard of each arm on different lanes but interleaved in order
units.sort(key=lambda u: (u[0].split("__", 1)[1], u[1], u[0]))
lanes = [[] for _ in range(4)]; load = [0.0] * 4
for u in units:
    j = load.index(min(load)); lanes[j].append(u); load[j] += u[3]
for node in range(2):
    for g, ab in enumerate("ab"):
        (R / f"lane-{node}-{ab}.tsv").write_text("".join(f"{u[0]}\t{u[1]}\t{u[2]}\n" for u in lanes[node * 2 + g]))
print("units", len(units), "frames", round(sum(u[3] for u in units)), "per lane", [round(x) for x in load])
for a in ("full", "imu", "band4", "nodem"):
    c = json.loads((R / "cases" / f"{a}__cederberg" / "config.json").read_text())["fine_over"]
    cc = json.loads((R / "cases" / f"{a}__cederberg" / "config.json").read_text())
    print(a, cc["preprocess"], (Path(cc["preprocess"]) / "dem").exists(), c["image_tilt_max_deg"], c["image_tilt_weight_frame"])
