"""W on / off (and our current best without the abstention preset) on Modal (1 Dec 2026). Needs metadata.csv (dev2), metadata_d1.csv,
smoke5.txt and requirements_pinned.txt next to this file (not in git) and the volume below. The merged_best_dem engine.
NOTE: since PR 6 and PR 8, mg_won (endterm_best) differs from mg_woff by more than coarse adapter W: it also has fusion-first rank 1,
diagonal looks and BoQ / MegaLoc. The pair no longer measures W alone. Upload the current engine to the volume before a run.
Recreated on the devbox from the laptop copy (same image, volume, arms, settings).

Volume `nadir-w` (/v): engine/ (merged_best_dem), weights/, torch/, pydeps/, dev2/{sets,pre}, d1/{sets,demsrc,pre}, cfg/, runs/<tag>/.
Cost controls: L4 only, max 2 containers, no retries, hard timeouts, 60 s scale-down. Rows are written as they go; a rerun skips done frames.
  modal run w_modal.py::smoke        dev2, 5 frames per arm
  modal run w_modal.py::prep         rebuild the d1 store (the PARAM copy was emptied on 1 Dec)
  modal run w_modal.py::bank         build the BoQ / MegaLoc bank missing from the stores on the volume (needed by mg_won)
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


def _uses_bank(arm):
    return not arm.get("no_desc", False)


def _bank_sides(s):
    import sys
    sys.path[:0] = [E, f"{E}/fine_bs", f"{E}/fine_bs/scripts", f"{V}/pydeps"]
    from nadirx.preprocess import needed
    return needed(SETS[s]["pc"])[1]


def _missing_bank(pre, sides):
    """Bank sides not fully built under pre. A .done file that says "skipped" (older d1 stores) does not count."""
    out = []
    for side in sides:
        d = Path(pre) / "bank" / str(side); m = Path(str(d) + ".done")
        if not (m.exists() and not m.read_text().startswith("skipped") and (d / "meta.json").exists()):
            out.append(side)
    return out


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
    bank = _uses_bank(arm)
    if bank:
        miss = _missing_bank(S["pre"], _bank_sides(s))
        if miss:
            raise RuntimeError(f"{arm_name} needs the BoQ / MegaLoc bank; sides {miss} are not built in {S['pre']}: modal run w_modal.py::bank")
    loc = "/tmp/pre"; t0 = time.time()
    Path(loc).mkdir(parents=True, exist_ok=True)
    tok = "tokens_stock" if arm.get("maplora") is not None and str(arm["maplora"]).lower() == "none" else "tokens"
    for n in ["coarse_lohi.json", "manifest.json", "cfog", "fine", "dem", tok] + (["bank"] if bank else []):
        src, dst = Path(S["pre"]) / n, Path(loc) / n
        if src.exists() and not dst.exists():
            (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)
    (Path(loc) / "bank").mkdir(exist_ok=True)
    print(f"local copy ({tok}{', bank' if bank else ''}) in {time.time() - t0:.0f} s", flush=True)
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


@app.function(image=image, volumes={V: vol}, gpu="L4", cpu=8, memory=32768, timeout=6 * 3600, retries=0, max_containers=1,
              scaledown_window=60)
def prep_d1():
    """Rebuild the d1 store with our engine's preprocess on the original d1 0.5 m map (sha256 41e3375c, = PARAM's): maplora + stock tokens,
    CFOG, DEM stage, BoQ / MegaLoc bank. Built on the container's disk (map copied there first), then copied to the volume. The fine copy is the uploaded map
    itself (marked done, as fine_ref did on PARAM)."""
    vol.reload()
    cfg = _config("d1")
    vpre = Path(SETS["d1"]["pre"]); loc = Path("/tmp/pre_d1")
    fref_v = vpre / "fine/reference_map/d1/ref.tif"
    assert fref_v.stat().st_size == 6159711898, "d1 map incomplete"
    fref = loc / "fine/reference_map/d1/ref.tif"; fref.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); shutil.copy2(fref_v, fref); print(f"map copied in {time.time() - t0:.0f} s", flush=True)
    Path(str(fref) + ".done").write_text("uploaded original d1 0.5 m copy")
    local_cfg = dict(cfg, preprocess=str(loc), map=str(fref))
    lc = "/tmp/config_d1_local.json"; json.dump(local_cfg, open(lc, "w"), indent=1)
    rc = subprocess.run(["python", "-m", "nadirx.preprocess", "--map", str(fref), "--out", str(loc), "--config", lc, "--bank", "on"], cwd=E, env=ENV()).returncode
    logtxt = (loc / "preprocess.log").read_text() if (loc / "preprocess.log").exists() else ""
    if rc == 0:
        t0 = time.time()
        for p in loc.iterdir():
            if p.name == "fine":
                continue
            dst = vpre / p.name
            if dst.exists():
                shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
            (shutil.copytree if p.is_dir() else shutil.copy2)(p, dst)
        vol.commit()
        print(f"copied to volume in {time.time() - t0:.0f} s", flush=True)
    return rc, logtxt[-4000:]


BANK_PY = """
import json, sys, torch
from pathlib import Path
import numpy as np
from coarse.rankers import descriptors as DS, dino_tokens as PL
from nadirx import config as C
from nadirx.coarse import MapPan, quantize_bank
from nadirx.preprocess import _mark
cfg, out, sides = C.load(sys.argv[1]), Path(sys.argv[2]), [int(x) for x in sys.argv[3:]]
torch.manual_seed(42); np.random.seed(42)
models = C.models(cfg)
lh = json.load(open(Path(cfg["preprocess"]) / "coarse_lohi.json"))
sc = MapPan(cfg["map"], lh["lo"], lh["hi"], lh.get("local"))
ext = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], "cuda", lora=models["maplora"])      # as nadirx/preprocess.py build()
desc = DS.Descriptors(ext, DS.Heads(ext, models["heads_dir"], "cuda"), "cuda")
for side in sides:
    d = out / "bank" / str(side)
    desc.write(d, sc, side, int(cfg["preprocess_cfg"].get("workers", 4)), print)
    quantize_bank(d)
    _mark(d)
"""


@app.function(image=image, volumes={V: vol}, gpu="L4", cpu=8, memory=32768, timeout=6 * 3600, retries=0, max_containers=1,
              scaledown_window=60)
def prep_bank(s: str):
    """Build the bank sides missing from set s's store, one at a time. Each finished side is saved to the volume, so a rerun continues."""
    vol.reload()
    S = SETS[s]; cfg = _config(s)
    todo = _missing_bank(S["pre"], _bank_sides(s))
    print(f"{s}: bank sides to build {todo}", flush=True)
    if not todo:
        return s, "nothing to build"
    fref = Path("/tmp/bank_map.tif"); shutil.copy2(cfg["map"], fref)
    lc = "/tmp/config_bank.json"; json.dump(dict(cfg, map=str(fref)), open(lc, "w"))
    py = Path("/tmp/build_bank.py"); py.write_text(BANK_PY)
    for side in todo:
        loc = Path("/tmp/bank_out"); t0 = time.time()
        subprocess.run(["python", str(py), lc, str(loc), str(side)], cwd=E, env=ENV(), check=True)
        dst = Path(S["pre"]) / "bank" / str(side); mark = Path(str(dst) + ".done")
        mark.unlink(missing_ok=True)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(loc / "bank" / str(side), dst)
        shutil.copy2(loc / "bank" / f"{side}.done", mark)
        shutil.rmtree(loc)
        vol.commit()
        print(f"bank {side} m done in {time.time() - t0:.0f} s", flush=True)
    return s, todo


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
def bank(sets: str = "dev2,d1"):
    for s in sets.split(","):
        print(prep_bank.remote(s))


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
