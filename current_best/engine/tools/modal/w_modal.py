"""W on / off (and our current best without the abstention preset) on Modal (1 Dec 2026). Needs metadata.csv (dev2), metadata_d1.csv,
smoke5.txt and requirements_pinned.txt next to this file (not in git) and the volume below. The merged_best_dem engine, paired arms that differ only in coarse adapter W's 3 keys.
Recreated on the devbox from the laptop copy (same image, volume, arms, settings).

Volume `nadir-w` (/v): engine/ (merged_best_dem), weights/, torch/, pydeps/, dev2/{sets,pre}, d1/{sets,demsrc,pre}, cfg/, runs/<tag>/.
Cost controls: L4 only, max 2 containers, no retries, hard timeouts, 60 s scale-down. Rows are written as they go; a rerun skips done frames.
  modal run w_modal.py::smoke        dev2, 5 frames per arm
  modal run w_modal.py::prep         rebuild the d1 store from the raw mosaic (upload it first: modal volume put nadir-w <mosaic> d1/map/)
  modal run w_modal.py::smoke_d1     d1, 3 frames per arm
  modal run w_modal.py::full         dev2, 500 frames per arm
  modal run w_modal.py::full_d1      d1, 500 frames per arm
"""
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal

app = modal.App("nadir-w-test")
vol = modal.Volume.from_name("nadir-w", create_if_missing=True)
REQ = Path(__file__).with_name("requirements_pinned.txt")
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("libgl1", "libglib2.0-0")
         .pip_install_from_requirements(str(REQ), extra_index_url="https://download.pytorch.org/whl/cu130")
         .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2", "GDAL_CACHEMAX": "512", "GTIFF_MAX_CUMULATED_MEM_USAGE": "200000000"}))

V = "/v"
E = f"{V}/engine"
HERE = Path(__file__).parent
ARMS = HERE.parent / "param" / "arms"     # in the repo: current_best/engine/tools/param/arms
ARM_FILE = {"mg_woff": "endterm_best_w_off", "mg_won": "endterm_best", "mg_ours": "endterm_ours_no_abstention"}
SETS = {   # per set: preprocess, map (the 0.5 m fine copy, as every audit run), metadata/images, prior flag, preprocess ranges
    "dev2": dict(pre=f"{V}/dev2/pre", map=f"{V}/dev2/pre/fine/reference_map/dev2/ref.tif", sets=f"{V}/dev2/sets", prior_sc=False,
                 pc={"alt_range": [95.56999809999999, 2117.4299748], "fx_range": [202.4054565, 202.4054565], "map_name": "dev2", "workers": 8}),
    "d1": dict(pre=f"{V}/d1/pre", map=f"{V}/d1/pre/fine/reference_map/d1/ref.tif", sets=f"{V}/d1/sets", prior_sc=True,
               pc={"alt_range": [90.0, 385.77001320000005], "fx_range": [200.23963924999998, 200.23963924999998], "map_name": "d1", "workers": 8,
                   "tokens_variants": ["maplora", "stock"], "dem_src": f"{V}/d1/demsrc"}),
}
CFG = f"{V}/cfg/config_%s.json"
ENV = lambda: dict(os.environ, PYTHONPATH=f"{E}:{E}/fine_bs:{E}/fine_bs/scripts:{V}/pydeps", TORCH_HOME=f"{V}/torch")


def _config(s="dev2", pre=None):
    S = SETS[s]
    pre = pre or S["pre"]
    cfg = {"models": f"{V}/weights", "preprocess": pre, "map": S["map"].replace(S["pre"], pre),
           "maplora": f"{V}/weights/maplora_ckpt.pt", "heads_dir": f"{V}/weights/heads", "boq_ckpt": f"{V}/weights/boq_main.pt",
           "mega_ckpt": f"{V}/weights/megaloc_main.pt", "s250": f"{V}/weights/minima_loftr_ft_s250.ckpt",
           "minima_repo": f"{V}/weights/MINIMA", "torch_home": f"{V}/torch",
           "fine_over": {"fine_map_optional": True, "map_name": S["pc"]["map_name"]}, "preprocess_cfg": S["pc"]}
    Path(CFG % s).parent.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(CFG % s, "w"), indent=1)
    return cfg


def _done(tag):
    d = set()
    for p in Path(f"{V}/runs/{tag}").glob("rows.*.jsonl"):
        for line in open(p):
            try:
                d.add(json.loads(line)["filename"])
            except Exception:
                pass
    return d


def _committer():
    stop = threading.Event()

    def loop():
        while not stop.wait(60):
            try:
                vol.commit()
            except Exception as e:
                print("commit:", e, flush=True)
    threading.Thread(target=loop, daemon=True).start()
    return stop


@app.function(image=image, volumes={V: vol}, gpu="L4", cpu=8, memory=32768, timeout=3 * 3600, retries=0, max_containers=2,
              scaledown_window=60)
def run_arm(arm_name: str, arm: dict, tag: str, keys: list, procs: int = 3, s: str = "dev2"):
    import csv
    vol.reload()
    S = SETS[s]
    names = {r["filename"] for r in csv.DictReader(open(f"{S['sets']}/metadata.csv"))}
    todo = [k for k in keys if k in names and k not in _done(tag)]
    print(f"{tag}: {len(keys)} asked, {len(todo)} to run, {procs} processes", flush=True)
    if not todo:
        return tag, 0, len(_done(tag))
    # The coarse token search reads the store in small random chunks; from the network volume it was 5-30x slower than a local disk
    # (smoke: coarse.t.tokens 3-17 s vs 0.2-2 s on the laptop). Copy what this arm reads to the container's own disk first.
    loc = "/tmp/pre"; t0 = time.time()
    Path(loc).mkdir(parents=True, exist_ok=True)
    tok = "tokens_stock" if arm.get("maplora") is not None and str(arm["maplora"]).lower() == "none" else "tokens"
    for n in ["coarse_lohi.json", "manifest.json", "cfog", "fine", "dem", tok]:
        src, dst = Path(S["pre"]) / n, Path(loc) / n
        if src.exists() and not dst.exists():
            (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)
    (Path(loc) / "bank").mkdir(exist_ok=True)
    print(f"local copy ({tok}) in {time.time() - t0:.0f} s", flush=True)
    _config(s, loc)
    ap = Path(f"{V}/cfg/arms/{arm_name}.json"); ap.parent.mkdir(parents=True, exist_ok=True); json.dump(arm, open(ap, "w"), indent=1)
    R = Path(f"{V}/runs/{tag}"); R.mkdir(parents=True, exist_ok=True)
    stop = _committer()
    att = time.strftime("%H%M%S")
    ps = []
    for i in range(procs):
        mine = todo[i::procs]
        if not mine:
            continue
        kf = R / f"keys.{att}.{i}.txt"; kf.write_text("\n".join(mine) + "\n")
        tmp = f"/tmp/nadir_{i}"; os.makedirs(tmp, exist_ok=True)
        log = open(R / f"run.{att}.{i}.log", "w")
        ps.append(subprocess.Popen(["python", "tools/run_local.py", "--config", CFG % s, "--metadata", f"{S['sets']}/metadata.csv",
                                    "--images", f"{S['sets']}/images", "--keys", str(kf), "--out", str(R / f"rows.{att}.{i}.jsonl"),
                                    "--budget", "27", "--arm", str(ap)] + (["--prior-sc"] if S["prior_sc"] else []),
                                   cwd=E, stdout=log, stderr=subprocess.STDOUT, env=dict(ENV(), TMPDIR=tmp)))
        time.sleep(20)      # stagger the model loads
    rcs = [p.wait() for p in ps]
    stop.set(); vol.commit()
    return tag, rcs, len(_done(tag))


@app.function(image=image, volumes={V: vol}, gpu="L4", cpu=8, memory=32768, timeout=3 * 3600, retries=0, max_containers=1,
              scaledown_window=60)
def prep_d1():
    """Rebuild the d1 store from the RAW d1 map: the Cartosat-3 PAN mosaic, 0.28 m uint16 (7,357,306,823 bytes, sha256 41ac08d5...), uploaded
    once to the volume at d1/map/ (modal volume put nadir-w cartosat3_mosaic_utm43n.tif d1/map/). The preprocess stretches it once and builds
    the 0.5 m fine copy from it, as the contest run will. (Until 1 Dec this read the old 0.5 m 8-bit copy, sha256 41e3375c, which was already
    stretched and cropped and got stretched a second time: Nadir docs/PREPROCESSING_PLAN.md.) maplora + stock tokens, CFOG, DEM stage; bank off
    (every arm runs no_desc). Built on the container's disk (map copied there first), then copied to the volume."""
    import sys
    vol.reload()
    cfg = _config("d1")
    vpre = Path(SETS["d1"]["pre"]); loc = Path("/tmp/d1/pre")      # /tmp/d1/{pre,map} = the volume's d1/{pre,map}: relative paths survive the copy
    raw_v = Path(f"{V}/d1/map/cartosat3_mosaic_utm43n.tif")
    assert raw_v.exists() and raw_v.stat().st_size == 7357306823, f"raw d1 mosaic missing or incomplete at {raw_v}"
    raw = Path("/tmp/d1/map") / raw_v.name; raw.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); shutil.copy2(raw_v, raw); print(f"map copied in {time.time() - t0:.0f} s", flush=True)
    loc.mkdir(parents=True, exist_ok=True)
    local_cfg = dict(cfg, preprocess=str(loc))
    local_cfg.pop("map", None)        # the manifest names the map source
    lc = "/tmp/config_d1_local.json"; json.dump(local_cfg, open(lc, "w"), indent=1)
    sys.path[:0] = [E, f"{E}/fine_bs", f"{E}/fine_bs/scripts", f"{V}/pydeps"]
    os.chdir(E)
    rc = subprocess.run(["python", "-m", "nadirx.preprocess", "--map", str(raw), "--out", str(loc), "--config", lc, "--bank", "off"],
                        cwd=E, env=ENV()).returncode
    logtxt = (loc / "preprocess.log").read_text() if (loc / "preprocess.log").exists() else ""
    if rc == 0:
        t0 = time.time()
        for p in loc.iterdir():
            dst = vpre / p.name
            if dst.exists():
                shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
            (shutil.copytree if p.is_dir() else shutil.copy2)(p, dst)
        vol.commit()
        print(f"copied to volume in {time.time() - t0:.0f} s", flush=True)
    return rc, logtxt[-4000:]


def _arms():
    return {n: json.load(open(ARMS / f"{ARM_FILE[n]}.json")) for n in ("mg_woff", "mg_won")}


def _names(f):
    import csv
    return [r["filename"] for r in csv.DictReader(open(HERE / f))]


def _go(jobs):
    for r in run_arm.starmap(jobs):
        print(r)


@app.local_entrypoint()
def smoke():
    k = (HERE / "smoke5.txt").read_text().split(); a = _arms()
    _go([("mg_woff", a["mg_woff"], "smoke_woff", k, 1), ("mg_won", a["mg_won"], "smoke_won", k, 1)])


@app.local_entrypoint()
def prep():
    rc, log = prep_d1.remote()
    print("rc", rc); print(log)


@app.local_entrypoint()
def smoke_d1():
    k = _names("metadata_d1.csv")[:3]; a = _arms()
    _go([("mg_woff", a["mg_woff"], "smoke_d1_woff", k, 1, "d1"), ("mg_won", a["mg_won"], "smoke_d1_won", k, 1, "d1")])


@app.local_entrypoint()
def full(procs: int = 3):
    k = _names("metadata.csv"); a = _arms()
    _go([("mg_woff", a["mg_woff"], "dev2_woff", k, procs), ("mg_won", a["mg_won"], "dev2_won", k, procs)])


@app.local_entrypoint()
def full_d1(procs: int = 3):
    k = _names("metadata_d1.csv"); a = _arms()
    _go([("mg_woff", a["mg_woff"], "d1_woff", k, procs, "d1"), ("mg_won", a["mg_won"], "d1_won", k, procs, "d1")])


@app.local_entrypoint()
def ours(procs: int = 3):
    """Our current best (no abstention preset) on dev2 and d1, paired against mg_woff (= the merged config)."""
    a = json.load(open(ARMS / f"{ARM_FILE['mg_ours']}.json"))
    _go([("mg_ours", a, "dev2_ours", _names("metadata.csv"), procs), ("mg_ours", a, "d1_ours", _names("metadata_d1.csv"), procs, "d1")])
