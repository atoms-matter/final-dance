"""Board check of `serve` (4 Dec): drives `python3 -m nadirx.serve serve <cfg>` the way the team kit's harness/evaluate.py does, so the
supervisor's timing (answer_s, answer_grace_s, kill margin, restarts) is measured on the Orin rather than run_local's in-process clock.

  python3 tools/orin/serve_drive.py --config cfg.json --arm tools/param/arms/the_chosen_one.json --metadata meta.csv --images DIR --out OUT
         [--first keys.txt] [--n N] [--kill-worker-after K] [--extra '{"pipeline": "fake_pipeline:Pipeline"}']

Rows: the metadata rows in run_local's order (sorted by the file-name hash "pick"), so frame i matches run_local's frame i on the same
metadata; --first FILE puts those file names first, in the file's order. The `_gtruth` columns are not sent (as evaluate.py).
Per row: send it, wait for `RESULT,<file>,` (60 s limit; later than 30 s counts as late = no_match, as the harness). --kill-worker-after K
SIGKILLs serve's worker process after K rows, so the next rows show the restart on this machine (`worker ready again` in serve.stderr.log).
Writes OUT/serve_run.jsonl (one line per row), OUT/serve.stderr.log, OUT/summary.txt."""
import argparse, collections, csv, hashlib, io, json, math, os, queue, signal, subprocess, sys, threading, time
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2]
SIGMA_FLOOR_M, GSD_FACTOR, MIN_ALT_M, BANDS, FAR = 8.0, 3.0, 100.0, [(1, 10), (2, 6), (4, 3), (8, 0)], -20     # as tools/run_local.py


def points(err, alt, fx):
    s = math.hypot(SIGMA_FLOOR_M, GSD_FACTOR * max(alt, MIN_ALT_M) / fx)
    return next((p for k, p in BANDS if err <= k * s), FAR)


def haversine(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(d - b) / 2) ** 2
    return 2 * 6371008.8 * math.asin(math.sqrt(h))


def u01(key, salt=""):                       # nadirx.frame.u01 (not imported: it pulls in numpy / GDAL)
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12], 16) / 16 ** 12


def children(pid):
    out = []
    for t in Path(f"/proc/{pid}/task").glob("*"):
        try:
            out += [int(x) for x in (t / "children").read_text().split()]
        except OSError:
            pass
    return out


def csv_line(vals):
    b = io.StringIO()
    csv.writer(b, lineterminator="").writerow(vals)
    return b.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--arm"); ap.add_argument("--metadata", required=True)
    ap.add_argument("--images", required=True); ap.add_argument("--out", required=True); ap.add_argument("--first")
    ap.add_argument("--n", type=int, default=1000000); ap.add_argument("--kill-worker-after", type=int, default=0)
    ap.add_argument("--extra", default="{}", help="JSON merged over the config last (tests)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # the config exactly as run_local builds it (tools/run_local.py main), written to a file for serve
    sys.path.insert(0, str(ENGINE))
    from nadirx import config as C
    cfg = C.load(a.config); cfg["images"] = a.images
    env = dict(os.environ)
    if a.arm:
        arm = json.load(open(a.arm)); arm.pop("_comment", None)
        env.update({str(k): str(v) for k, v in (arm.pop("env", None) or {}).items()})
        if "fine_over" in arm:
            cfg["fine_over"] = {**cfg.get("fine_over", {}), **arm.pop("fine_over")}
        cfg.update(arm)
    cfg.update(json.loads(a.extra))
    cfg_path = out / "serve_cfg.json"
    json.dump(cfg, open(cfg_path, "w"), indent=1, default=str)

    rows = list(csv.DictReader(open(a.metadata)))
    cols = list(rows[0].keys())
    rows = sorted(rows, key=lambda r: u01(r["filename"], "pick"))
    if a.first:
        first = [l.strip() for l in open(a.first) if l.strip()]
        by = {r["filename"]: r for r in rows}
        rows = [by[f] for f in first if f in by] + [r for r in rows if r["filename"] not in set(first)]
    rows = rows[:a.n]
    send_cols = [c for c in cols if not c.endswith("_gtruth")]

    err_log = open(out / "serve.stderr.log", "ab")
    t_start = time.monotonic()
    p = subprocess.Popen([sys.executable, "-m", "nadirx.serve", "serve", str(cfg_path)], cwd=str(ENGINE), env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_log)
    lines = queue.Queue()

    def reader():
        for l in p.stdout:
            lines.put(l.decode("utf-8", "replace").rstrip("\r\n"))
        lines.put(None)
    threading.Thread(target=reader, daemon=True).start()

    def wait_for(accept, timeout):
        end = time.monotonic() + timeout
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return None, "timeout"
            try:
                l = lines.get(timeout=left)
            except queue.Empty:
                return None, "timeout"
            if l is None:
                return None, "exited"
            if accept(l):
                return l, None

    l, why = wait_for(lambda s: s == "READY", 600)
    startup = time.monotonic() - t_start
    res = open(out / "serve_run.jsonl", "w")
    summ = dict(startup_s=round(startup, 1), ready=l == "READY")
    recs = []
    if l == "READY":
        p.stdin.write((csv_line(send_cols) + "\n").encode()); p.stdin.flush()
        for i, r in enumerate(rows):
            if a.kill_worker_after and i == a.kill_worker_after:
                kids = [k for k in children(p.pid) if b"spawn_main" in Path(f"/proc/{k}/cmdline").read_bytes()]     # the worker, not the resource tracker
                for k in kids:
                    os.kill(k, signal.SIGKILL)
                print(f"killed worker {kids} before row {i + 1}", file=sys.stderr, flush=True)
            name = r["filename"]
            t0 = time.monotonic()
            p.stdin.write((csv_line([r[c] for c in send_cols]) + "\n").encode()); p.stdin.flush()
            l, why = wait_for(lambda s: s.startswith(f"RESULT,{name},"), 60)
            dt = time.monotonic() - t0
            f = (l or "").split(",")
            st = f[2] if len(f) > 2 else "none"
            late = l is None or dt > 30
            lat = float(f[3]) if len(f) > 4 and f[3] else None
            lon = float(f[4]) if len(f) > 4 and f[4] else None
            ok = st == "match" and not late and lat is not None
            e = haversine(lat, lon, float(r["lat_gtruth"]), float(r["lon_gtruth"])) if lat is not None and r.get("lat_gtruth") else None
            pts = points(e, float(r["alt"]), float(r["cam_fx"])) if ok and e is not None else 0
            rec = dict(i=i + 1, filename=name, seconds=round(dt, 3), status=st, late=late, lat=lat, lon=lon, err_m=e, points=pts,
                       killed_before=bool(a.kill_worker_after and i == a.kill_worker_after), no_result=why)
            recs.append(rec)
            res.write(json.dumps(rec) + "\n"); res.flush()
            print(f"{i + 1}/{len(rows)} {name[:12]} {st} {dt:.2f} s pts {pts}" + (" LATE" if late else ""), flush=True)
            if l is None and why == "exited":
                break
    try:
        p.stdin.close()
    except OSError:
        pass
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()
    err_log.close()

    # reasons and restart lines from serve's own log
    reasons, restarts, ready_again = collections.Counter(), [], []
    for l in open(out / "serve.stderr.log", errors="replace"):
        s = l.rstrip()
        parts = s.split(" ", 1)          # "<HH:MM:SS> <file>: <reason> in <s> s -> <decision>"
        if len(parts) == 2 and ": " in parts[1] and " in " in parts[1] and " s -> " in parts[1]:
            reasons[parts[1].split(": ", 1)[1].split(" in ", 1)[0]] += 1
        if "worker restarting in the background" in s:
            restarts.append(parts[0])
        if "worker ready again" in s:
            ready_again.append(parts[0])
    secs = sorted(r["seconds"] for r in recs)
    n = len(recs)
    summ.update(n=n, points=sum(r["points"] for r in recs), accuracy=round(sum(r["points"] for r in recs) / (10.0 * n), 4) if n else None,
                answered=sum(r["status"] == "match" and not r["late"] for r in recs), wrong=sum(r["points"] < 0 for r in recs),
                late=sum(r["late"] for r in recs), over_27=sum(s > 27 for s in secs), over_28_5=sum(s > 28.5 for s in secs),
                latency_total_s=round(sum(min(s, 30.0) for s in secs), 1), median_s=secs[n // 2] if n else None, max_s=secs[-1] if n else None,
                reasons=dict(reasons), restart_logged_at=restarts, ready_again_at=ready_again, serve_exit=p.returncode)
    open(out / "summary.txt", "w").write(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
