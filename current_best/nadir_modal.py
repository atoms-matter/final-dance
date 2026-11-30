"""CURRENT BEST pipeline (arm hif_s250_bf_fit_x105; ABST=1 -> _abst) on the new 500-frame dev set, on Modal.
Data (volume drive-data, mounted /data): d1/images/*.png + metadata.csv (500 frames), sat_imagery/<id>/BAND.tif (4 Cartosat-3 PAN tiles).
Code + weights (volume nadir-best, /w): repo/ (repo_v4 + engine_snapshot patches), weights/, pydeps/ (kornia 0.6.11).
Work (volume nadir-newdev, /work): eval/maps/newdev/{config.json, pre/}, eval/sets/newdev/set.json, eval/results/<tag>/.
The 5 km prior: run_local.py WITHOUT --prior-sc draws the search centre uniformly over the 5 km disk around the truth, hashed from the
file name (the organisers' harness, as every full_v dev run). metadata lat_sc/lon_sc (= truth here) are not used.
  modal run --detach nadir_modal.py::prep                 # map preprocessing (resumable)
  modal run nadir_modal.py::run --tag smoke --n 3 --shards 2
  modal run --detach nadir_modal.py::run --tag best_newdev --shards 10
  modal run nadir_modal.py::summary --tag best_newdev"""
import json
import os
import subprocess
from pathlib import Path

import modal

app = modal.App("nadir-newdev")
data = modal.Volume.from_name(os.environ.get("DATA_VOL", "newdev-data"))   # aayantejani1312: newdev-data (copied, sha256-checked)
best = modal.Volume.from_name("nadir-best")
work = modal.Volume.from_name("nadir-newdev", create_if_missing=True)
VOLS = {"/data": data, "/w": best, "/work": work}
REQ = Path(__file__).with_name("requirements_pinned.txt")

image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("gdal-bin", "libgl1", "libglib2.0-0")
         .pip_install_from_requirements(str(REQ), extra_index_url="https://download.pytorch.org/whl/cu130")
         .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2", "GDAL_CACHEMAX": "512", "HIF_ALLOW_CKPT": "1",
               "NADIR_COARSE_ONLY": "1", "NADIR_RANSAC_PX": "8",        # the current best: layer-8 brute force, RANSAC 8 px
               "PYTHONPATH": "/w/repo:/w/repo/fine_bs:/w/repo/fine_bs/scripts:/w/pydeps", "TORCH_HOME": "/work/torch"}))

E = "/work/eval"
CFG = f"{E}/maps/newdev/config.json"
META = "/data/d1/images/metadata.csv"


def _config():
    import csv
    rows = list(csv.DictReader(open(META)))
    alts = [float(r["alt"]) for r in rows]
    fx = [(float(r["cam_fx"]) + float(r["cam_fy"])) / 2 for r in rows]
    W = "/w/weights"
    cfg = {"models": W, "preprocess": f"{E}/maps/newdev/pre", "map": f"{E}/maps/newdev/pre/map.vrt", "maplora": f"{W}/maplora_ckpt.pt",
           "heads_dir": f"{W}/heads", "boq_ckpt": f"{W}/boq_main.pt", "mega_ckpt": f"{W}/megaloc_main.pt",
           "s250": f"{W}/minima_loftr_ft_s250.ckpt", "minima_repo": f"{W}/MINIMA", "torch_home": "/work/torch",
           "fine_over": {"fine_map_optional": True, "map_name": "newdev"},
           "preprocess_cfg": {"alt_range": [min(alts) * 0.9, max(alts) * 1.1], "fx_range": [min(fx), max(fx)], "map_name": "newdev",
                              "workers": 16}}
    Path(CFG).parent.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(CFG, "w"), indent=1)
    sd = Path(f"{E}/sets/newdev")
    sd.mkdir(parents=True, exist_ok=True)
    json.dump({"map": "newdev", "group": "newdev (18 Nov)", "frames": len(rows), "source": META}, open(sd / "set.json", "w"), indent=1)
    return cfg, [r["filename"] for r in rows]


@app.function(image=image, volumes=VOLS, gpu=os.environ.get("PREP_GPU", "L40S"), cpu=16, memory=98304, timeout=24 * 3600, retries=modal.Retries(max_retries=3, initial_delay=30.0))
def prep():
    cfg, _ = _config()
    work.commit()
    pre = Path(cfg["preprocess"])
    if (pre / "manifest.json").exists():
        print("preprocess already done:", (pre / "manifest.json").read_text()[:400]); return
    subprocess.run(["python", "-m", "nadirx.preprocess", "--map", "/data/sat_imagery", "--out", str(pre), "--config", CFG], cwd="/w/repo", check=True)
    work.commit()


@app.function(image=image, volumes=VOLS, gpu=os.environ.get("RUN_GPU", "L40S"), cpu=8, memory=65536, timeout=6 * 3600, retries=modal.Retries(max_retries=2, initial_delay=30.0))
def shard(tag: str, j: int, W: int, n: int, arm: str, budget: float, only: str = "", repo: str = "/w/repo", xenv: str = "", xargs: str = ""):
    work.reload()
    _, names = _config()
    assert Path(f"{E}/maps/newdev/pre/manifest.json").exists(), "map not preprocessed: run prep first"
    R = Path(f"{E}/results/{tag}/parts"); R.mkdir(parents=True, exist_ok=True)
    keys = R / f"keys.{j}"
    mine = only.split(",") if only else names[j::W]
    keys.write_text("\n".join(mine) + "\n")
    sfx = f"r{j}" if only else str(j)
    out = R / f"newdev_exact.{sfx}.jsonl"
    log = open(R / f"newdev_exact.{sfx}.log", "w")
    env = dict(os.environ, PYTHONPATH=f"{repo}:{repo}/fine_bs:{repo}/fine_bs/scripts:/w/pydeps")
    if repo.startswith("/w/repo_audit"):        # audit 19 Nov: no image-level switches, so the arm's own "env" must reproduce the run
        for k in ("NADIR_COARSE_ONLY", "NADIR_RANSAC_PX", "HIF_ALLOW_CKPT"):
            env.pop(k, None)
    if repo == "/w/repo_fm":        # the FoggyMIND branch's own code base only: none of the hif benchmark switches (our engine copies keep them)
        for k in ("NADIR_COARSE_ONLY", "NADIR_RANSAC_PX", "HIF_ALLOW_CKPT"):
            env.pop(k, None)
    for kv in filter(None, xenv.split(",")):    # extra switches for one run, "K=V,K=V" (e.g. NADIR_FIT_DIRECT=1)
        k, v = kv.split("=", 1); env[k] = v
    rc = subprocess.run(["python", "tools/run_local.py", "--config", CFG, "--metadata", META, "--images", "/data/d1/images", "--keys", str(keys),
                         "--out", str(out), "--budget", str(budget), "--n", str(n), "--arm", f"{repo}/tools/param/arms/{arm}.json"] + xargs.split(),
                        cwd=repo, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    work.commit()
    return j, rc, sum(1 for _ in open(out)) if out.exists() else 0


@app.function(image=image, volumes=VOLS, timeout=600)
def summarize(tag: str):
    work.reload()
    R = Path(f"{E}/results/{tag}")
    with open(R / "newdev_exact.jsonl", "w") as f:
        for p in sorted((R / "parts").glob("newdev_exact.*.jsonl")):
            f.write(p.read_text())
    s = subprocess.run(["python", "tools/eval_summary.py", E, tag], cwd="/w/repo", capture_output=True, text=True)
    (R / "SUMMARY.md").write_text(s.stdout)
    work.commit()
    return s.stdout + s.stderr[-2000:]


@app.local_entrypoint()
def run(tag: str = "best_newdev", shards: int = 10, n: int = 1000000, abst: int = 0, budget: float = 27.0):
    arm = "hif_s250_bf_fit_x105" + ("_abst" if abst else "")
    print(f"{tag}: arm {arm}, {shards} shards, budget {budget} s")
    for j, rc, k in shard.starmap([(tag, j, shards, n, arm, budget) for j in range(shards)]):
        print(f"shard {j}: rc {rc}, {k} frames")
    print(summarize.remote(tag))


@app.local_entrypoint()
def summary(tag: str = "best_newdev"):
    print(summarize.remote(tag))


@app.function(image=image, volumes=VOLS, gpu="L40S", timeout=1800)
def check():
    """Engine sanity on the GPU before the long jobs: imports, s250 matcher on two random canvases, DINO / heads load."""
    import sys, time, numpy as np, torch
    os.chdir("/w/repo"); sys.path[:0] = ["/w/repo", "/w/repo/fine_bs", "/w/repo/fine_bs/scripts"]
    os.environ["NADIR_MINIMA_CKPT"] = "/w/weights/minima_loftr_ft_s250.ckpt"
    print("torch", torch.__version__, torch.cuda.get_device_name(0))
    import match_minima as mm
    t = time.time(); m = mm.load_matcher("/w/weights/MINIMA", "loftr", 0.2); print("s250 loaded", round(time.time() - t, 1), "s")
    a = (np.random.rand(480, 640) * 255).astype(np.uint8)
    d = m.from_cv_imgs(np.repeat(a[..., None], 3, -1), np.repeat(a[..., None], 3, -1)) if hasattr(m, "from_cv_imgs") else m(a, a)
    print("matcher ran:", type(d).__name__, {k: getattr(v, "shape", None) for k, v in (d.items() if isinstance(d, dict) else [])})
    from coarse.rankers import dino_tokens as PL, descriptors as DS
    ext = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], "cuda", lora="/w/weights/maplora_ckpt.pt")
    DS.Heads(ext, "/w/weights/heads", "cuda"); print("DINO + maplora + heads OK")
    import nadirx.pipeline, nadirx.preprocess, nadirx.final_rules  # noqa
    work.commit()     # keeps the torch hub cache (/work/torch) for the later jobs
    return "CHECK_OK"


@app.function(image=image, volumes=VOLS, gpu="L40S", cpu=8, memory=65536, timeout=4 * 3600)
def rematch(src: str = "/work/dump_pnp2", dst: str = "/work/dump_fine", ransac_px: float = 3.0, coarse_only: int = 0, thr: float = 0.2):
    """PnP diagnostic (18 Nov): match each saved answer's (query canvas, map crop) again with the s250 matcher, by default WITH LoFTR's sub-pixel
    fine stage (coarse_only=0) and a tight RANSAC; saves the inlier pairs in the same pixel frames as the engine's. Answers are not touched."""
    import glob, sys, time, numpy as np
    work.reload()
    os.chdir("/w/repo"); sys.path[:0] = ["/w/repo", "/w/repo/fine_bs", "/w/repo/fine_bs/scripts", "/w/pydeps"]
    os.environ.pop("NADIR_COARSE_ONLY", None)
    if coarse_only:
        os.environ["NADIR_COARSE_ONLY"] = "1"
    os.environ["NADIR_RANSAC_PX"] = str(ransac_px)
    os.environ["NADIR_MINIMA_CKPT"] = "/w/weights/minima_loftr_ft_s250.ckpt"
    import match_minima as mm, match_edm as me
    from nadir.ir_engine import fit_canvas
    m = mm.load_matcher("/w/weights/MINIMA", "loftr", thr)
    os.makedirs(dst, exist_ok=True)
    n = done = 0; t0 = time.time()
    for p in sorted(glob.glob(f"{src}/*.npz")):
        z = np.load(p); q, crop = z["q"], z["crop"]
        n += 1
        if q.size == 0 or crop.size == 0:
            continue
        me.EDM_W, me.EDM_H = fit_canvas(q.shape[0], q.shape[1])
        res, nwin = mm.match_candidate(m, "loftr", q, crop, 0, "grid")
        me.EDM_W, me.EDM_H = 640, 480
        pts = np.asarray(res.get("inlier_pts", []), float).reshape(-1, 4)
        np.savez_compressed(f"{dst}/{os.path.basename(p)}", inlier_pts=pts, H=np.asarray(res["H"] if res["H"] is not None else np.eye(3), float), inl=float(res["inliers"]), nwin=nwin)
        done += 1
    work.commit()
    return f"rematched {done}/{n} in {time.time() - t0:.0f} s"


@app.function(image=image, volumes=VOLS, gpu="L40S", timeout=1800)
def fetch_splg():
    """SP+LG for the 19 Nov ensemble test (user-approved downloads): the cvg/LightGlue package (no deps) into /w/pydeps_lg, MINIMA's cross-modal LightGlue
    weights into /w/weights/minima_lightglue.pth (stock SuperPoint / LightGlue weights come through torch.hub into /work/torch); then a load + match check."""
    import hashlib, sys, urllib.request, numpy as np, torch
    subprocess.run(["python", "-m", "pip", "install", "--no-deps", "--target", "/w/pydeps_lg", "https://github.com/cvg/LightGlue/archive/refs/heads/main.zip"], check=True)
    dst = "/w/weights/minima_lightglue.pth"
    if not os.path.exists(dst) or os.path.getsize(dst) != 47484144:
        urllib.request.urlretrieve("https://github.com/LSXI7/storage/releases/download/MINIMA/minima_lightglue.pth", dst)
    out = [f"minima_lightglue.pth {os.path.getsize(dst)} B sha256 {hashlib.sha256(open(dst, 'rb').read()).hexdigest()[:16]}"]
    sys.path[:0] = ["/w/pydeps_lg", "/w/pydeps"]
    from lightglue import LightGlue, SuperPoint
    sp = SuperPoint(max_num_keypoints=2048, detection_threshold=0.0005, nms_radius=4, remove_borders=4).eval().cuda()
    lg = LightGlue(features="superpoint", depth_confidence=0.95, width_confidence=0.99, filter_threshold=0.1).eval().cuda()
    sd = torch.load(dst, map_location="cuda")
    for i in range(9):
        sd = {k.replace(f"self_attn.{i}", f"transformers.{i}.self_attn").replace(f"cross_attn.{i}", f"transformers.{i}.cross_attn"): v for k, v in sd.items()}
    r = lg.load_state_dict(sd, strict=False)
    out.append(f"MINIMA LG keys: missing {len(r.missing_keys)} {r.missing_keys[:5]} unexpected {len(r.unexpected_keys)} {r.unexpected_keys[:5]}")
    a = torch.from_numpy((np.random.rand(480, 640) * 255).astype(np.float32) / 255)[None, None].cuda()
    with torch.no_grad():
        f0 = sp.extract(a, resize=None); f1 = sp.extract(torch.roll(a, 7, -1), resize=None)
        m = lg({"image0": f0, "image1": f1})
    out.append(f"match check: keypoints {f0['keypoints'].shape[1]}, matches {m['matches'][0].shape[0]}")
    best.commit(); work.commit()
    return "\n".join(out)


SIZES = {"sat_imagery/2684532111/BAND_META.xml": 3991, "sat_imagery/2684532111/BAND_META.txt": 2205, "sat_imagery/2684532111/BAND.tif": 11018078037, "sat_imagery/2684532111/BAND.shx": 108, "sat_imagery/2684532111/BAND.shp": 236, "sat_imagery/2684532111/BAND.prj": 396, "sat_imagery/2684532111/BAND.jpg": 112863, "sat_imagery/2684532111/BAND.dbf": 178, "sat_imagery/2684532121/BAND_META.xml": 3991, "sat_imagery/2684532121/BAND_META.txt": 2205, "sat_imagery/2684532121/BAND.tif": 11018078037, "sat_imagery/2684532121/BAND.shx": 108, "sat_imagery/2684532121/BAND.shp": 236, "sat_imagery/2684532121/BAND.prj": 396, "sat_imagery/2684532121/BAND.jpg": 118080, "sat_imagery/2684532121/BAND.dbf": 178, "sat_imagery/2684532171/BAND_META.xml": 3991, "sat_imagery/2684532171/BAND_META.txt": 2205, "sat_imagery/2684532171/BAND.tif": 11018078037, "sat_imagery/2684532171/BAND.shx": 108, "sat_imagery/2684532171/BAND.shp": 236, "sat_imagery/2684532171/BAND.prj": 396, "sat_imagery/2684532171/BAND.jpg": 120685, "sat_imagery/2684532171/BAND.dbf": 178, "sat_imagery/268453231/BAND_META.xml": 3990, "sat_imagery/268453231/BAND_META.txt": 2204, "sat_imagery/268453231/BAND.tif": 11596569381, "sat_imagery/268453231/BAND.shx": 108, "sat_imagery/268453231/BAND.shp": 236, "sat_imagery/268453231/BAND.prj": 396, "sat_imagery/268453231/BAND.jpg": 109706, "sat_imagery/268453231/BAND.dbf": 178}   # drive-data on mauryaayush8114 (the source), per file


def _status(msg):
    import time
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
    print(line, flush=True)
    with open("/work/STATUS.txt", "a") as f:
        f.write(line + "\n")
    work.commit()


def _scan(tag):
    """Frames done per filename + error lines in every shard log of a run."""
    R = Path(f"{E}/results/{tag}/parts")
    done, errs = {}, []
    for p in sorted(R.glob("newdev_exact.*.jsonl")):
        for l in open(p):
            if l.strip():
                x = json.loads(l); done[x["filename"]] = x
    for p in sorted(R.glob("newdev_exact.*.log")):
        L = open(p, errors="replace").read().splitlines()
        end = max([i for i, l in enumerate(L) if l.startswith('{"frames"')], default=len(L))   # after the final line: interpreter shutdown noise
        if end == len(L):
            errs.append(f"{p.name}: no final summary line (process did not finish)")
        for l in L[:end]:
            if any(w in l for w in ("Traceback", "Error", "FAILED", "out of memory", "Killed")) and "warn" not in l.lower():
                errs.append(f"{p.name}: {l.strip()[:300]}")
    return done, errs


@app.function(image=image, volumes=VOLS, timeout=24 * 3600, nonpreemptible=True, retries=modal.Retries(max_retries=2, initial_delay=60.0))
def orchestrate(tag: str = "best_newdev", shards: int = 10, budget: float = 27.0, arm: str = "hif_s250_bf_fit_x105", repo: str = "/w/repo", xenv: str = "", xargs: str = ""):
    """Server-side chain (survives the laptop): wait for the copied tiles -> preprocess -> 3-frame smoke (stop on any error) -> 500 frames
    -> rerun missing frames -> summary. Progress in /work/STATUS.txt."""
    import time
    _st = lambda m: _status(f"[{tag}] {m}")
    # 1. data complete (every source file present with its source size)
    while True:
        data.reload()
        miss = [f for f, n in SIZES.items() if not os.path.exists("/data/" + f) or os.path.getsize("/data/" + f) != n]
        if not miss:
            break
        _st(f"waiting for copy: {len(miss)} of {len(SIZES)} files not complete ({miss[:3]})")
        time.sleep(300)
    n_img = len([f for f in os.listdir("/data/d1/images") if f.endswith(".png")])
    _st(f"data complete: {len(SIZES)} map files, {n_img} images")
    # 2. preprocess (resumable)
    if not Path(f"{E}/maps/newdev/pre/manifest.json").exists():
        # restart-safe: reattach to a prep call that is still running instead of starting a second writer on the same folder
        cf, call = Path("/work/prep_call.txt"), None
        if cf.exists():
            try:
                call = modal.FunctionCall.from_id(cf.read_text().strip())
                call.get(timeout=0)
            except TimeoutError:
                _st(f"preprocess: reattaching to running call {cf.read_text().strip()}")
            except Exception as e:
                _st(f"preprocess: previous call ended ({type(e).__name__}); starting a new one"); call = None
        if call is None or not cf.exists():
            call = prep.spawn(); cf.write_text(call.object_id); work.commit()
            _st(f"preprocess: start (call {call.object_id})")
        call.get()
    work.reload()
    man = json.load(open(f"{E}/maps/newdev/pre/manifest.json"))
    _st(f"preprocess: done, {man['bytes'] / 1e9:.1f} GB in {man['seconds'] / 3600:.2f} h, levels {man['levels']}, sides {man['sides']}")
    # 3. smoke: 3 frames per shard on 2 shards; any error line stops the night
    st = f"{tag}_smoke"
    res = list(shard.starmap([(st, j, 2, 3, arm, budget, "", repo, xenv, xargs) for j in range(2)]))
    work.reload()
    done, errs = _scan(st)
    _st(f"smoke: shards {res}, frames {len(done)}, error lines {len(errs)}")
    if errs or len(done) < 6 or any(rc for _, rc, _ in res):
        _st("STOPPED after smoke: " + " | ".join(errs[:10]))
        return "SMOKE_FAILED"
    _st("smoke frames: " + "; ".join(f"{k[:8]} alt {x['alt']:.0f} {x['status']} err {x['err_m']} pts {x['points']} {x['seconds']:.1f}s" for k, x in done.items()))
    # 4. full run
    _st(f"full run: {n_img} frames on {shards} shards, arm {arm}, budget {budget} s, xenv {xenv!r}, xargs {xargs!r}")
    res = list(shard.starmap([(tag, j, shards, 1000000, arm, budget, "", repo, xenv, xargs) for j in range(shards)]))
    work.reload()
    _, names = _config()
    done, errs = _scan(tag)
    miss = [k for k in names if k not in done]
    _st(f"full run: shards {res}, frames {len(done)}/{len(names)}, missing {len(miss)}, error lines {len(errs)}")
    # 5. rerun missing frames once (split over shards)
    if miss:
        k = min(shards, len(miss))
        res = list(shard.starmap([(tag, j, k, 1000000, arm, budget, ",".join(miss[j::k]), repo, xenv, xargs) for j in range(k)]))
        work.reload()
        done, errs = _scan(tag)
        miss = [k for k in names if k not in done]
        _st(f"rerun: shards {res}, frames {len(done)}/{len(names)}, still missing {len(miss)}, error lines {len(errs)}")
    # 6. summary (one line per frame, de-duplicated)
    R = Path(f"{E}/results/{tag}")
    with open(R / "newdev_exact.jsonl", "w") as f:
        for k in names:
            if k in done:
                f.write(json.dumps(done[k], default=float) + "\n")
    s = subprocess.run(["python", "tools/eval_summary.py", E, tag], cwd="/w/repo", capture_output=True, text=True)
    (R / "SUMMARY.md").write_text(s.stdout + ("\n\nerror lines:\n" + "\n".join(errs[:50]) if errs else ""))
    work.commit()
    _st("DONE\n" + s.stdout)
    return "DONE"
