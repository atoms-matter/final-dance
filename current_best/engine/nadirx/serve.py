import csv
import io
import json
import multiprocessing as mp
import os
import sys
import time
import traceback


def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", file=sys.stderr, flush=True)


def _worker(conn, cfg):
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        import torch
        from nadirx.pipeline import Pipeline
        torch.manual_seed(int(cfg.get("seed", 42)))
        pl = Pipeline(cfg, "cuda" if torch.cuda.is_available() else "cpu", log)
        pl.warm()
        conn.send(dict(kind="ready"))
    except Exception:
        traceback.print_exc(file=sys.stderr)
        conn.send(dict(kind="startup_error"))
        return
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        ident, deadline = msg["id"], msg["deadline"]
        remaining = lambda: max(0.0, deadline - time.monotonic())
        send = lambda d: conn.send(dict(kind="decision", id=ident, value=d))
        try:
            final, dbg = pl.run(msg["row"], remaining, send)
            conn.send(dict(kind="done", id=ident, value=final, debug=dbg))
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            conn.send(dict(kind="error", id=ident, type=type(exc).__name__))


def fmt(name, d):
    import math
    st = "match" if d and d.get("status") == "match" else "no_match"
    lat, lon, conf = (d or {}).get("lat"), (d or {}).get("lon"), (d or {}).get("conf")
    ok = lat is not None and lon is not None and math.isfinite(lat) and math.isfinite(lon) and abs(lat) <= 90 and abs(lon) <= 180
    if st == "match" and not ok:
        st = "no_match"
    c = "" if conf is None or not math.isfinite(float(conf)) else f"{min(max(float(conf), 0.0), 1.0):.4f}"
    return f"RESULT,{name},{st}," + (f"{lat:.8f},{lon:.8f}," if ok else ",,") + c


class Supervisor:
    def __init__(self, cfg):
        self.cfg, self.p, self.conn = cfg, None, None
        self.busy_until, self._last = None, None

    def start(self):
        self.stop()
        ctx = mp.get_context("spawn")
        a, b = ctx.Pipe()
        self.p = ctx.Process(target=_worker, args=(b, self.cfg), daemon=True)
        self.p.start()
        b.close()
        self.conn = a
        t = float(self.cfg.get("startup_s", 600.0))
        if not a.poll(t):
            raise TimeoutError("worker start-up over the limit")
        m = a.recv()
        if m.get("kind") != "ready":
            raise RuntimeError("worker start-up failed")
        self.ready = True

    def start_async(self):
        self.stop()
        ctx = mp.get_context("spawn")
        a, b = ctx.Pipe()
        self.p = ctx.Process(target=_worker, args=(b, self.cfg), daemon=True)
        self.p.start()
        b.close()
        self.conn, self.ready = a, False
        self.busy_until = None
        log("worker restarting in the background")

    def _check_ready(self, until):
        if getattr(self, "ready", True):
            return True
        left = until - time.monotonic()
        if left > 0 and self.conn.poll(left):
            m = self.conn.recv()
            if m.get("kind") == "ready":
                self.ready = True
                log("worker ready again")
                return True
            log(f"worker restart failed ({m.get('kind')}); trying again")
            self.start_async()
        return False

    def stop(self):
        conn = self.conn
        if self.p is not None:
            if conn is not None:
                try:
                    conn.send(None)
                except OSError:
                    pass
            self.p.join(0.5)
            if self.p.is_alive():
                self.p.kill()
                self.p.join(1)
        if conn is not None:
            conn.close()
        self.p = self.conn = None

    def infer(self, row):
        t0 = time.monotonic()
        deadline = t0 + float(self.cfg.get("answer_s", 28.5))
        hard = deadline + max(0.0, float(self.cfg.get("answer_grace_s", 1.5)))
        latest = None
        try:
            if self.conn is None or self.p is None or not self.p.is_alive():
                self.start_async()
            if not self._finish_previous(deadline):
                return None, "previous_frame_busy", time.monotonic() - t0
            if not self._check_ready(min(deadline - 1.0, t0 + float(self.cfg.get("ready_wait_s", 20.0)))):
                return None, "worker_restarting", time.monotonic() - t0
            ident = f"{time.monotonic_ns()}"
            self.conn.send(dict(id=ident, row=row, deadline=deadline))
            reason = "timeout"
            while True:
                left = hard - time.monotonic()
                if left <= 0 or not self.conn.poll(left):
                    self.busy_until, self._last = hard + float(self.cfg.get("kill_after_s", 10.0)), ident
                    break
                m = self.conn.recv()
                if m.get("id") != ident:
                    continue
                if m["kind"] == "decision":
                    latest = m["value"]
                elif m["kind"] == "done":
                    latest, reason = m["value"], "completed" if time.monotonic() <= deadline else "completed_in_grace"
                    self.last_debug = m.get("debug")
                    log(f"{row.get('filename')}: {json.dumps(m.get('debug'), default=str)[:2000]}")
                    break
                elif m["kind"] == "error":
                    reason = "engine_error"
                    break
        except (EOFError, OSError):
            if self.conn is not None:
                self.conn.close()
                self.conn = None
            reason = "worker_crash"
        return latest, reason, time.monotonic() - t0

    def _finish_previous(self, deadline):
        while self.busy_until is not None:
            now = time.monotonic()
            if now >= deadline:
                return False
            left = min(self.busy_until, deadline - 1.0) - now
            if not self.conn.poll(max(0.0, left)):
                if self.busy_until <= deadline - 1.0 or time.monotonic() >= self.busy_until:
                    log("worker still busy after the kill margin: restarting it in the background")
                    self.start_async()
                else:
                    return False
                break
            m = self.conn.recv()
            if m.get("id") == self._last and m["kind"] in ("done", "error"):
                self.busy_until = None
        return True


def serve(cfg, stdin=sys.stdin, stdout=sys.stdout):
    sup = Supervisor(cfg)
    dj = open(cfg["debug_jsonl"], "a") if cfg.get("debug_jsonl") else None     # audit 5 Dec: full per-frame debug for evaluation
    t = time.time()
    sup.start()
    log(f"start-up {time.time() - t:.1f} s")
    print("READY", file=stdout, flush=True)
    header = None
    for line in stdin:
        if not line.strip():
            continue
        vals = next(csv.reader(io.StringIO(line)))
        if header is None:
            header = vals
            continue
        row = dict(zip(header, vals))
        name = row.get("filename", vals[0])
        sup.last_debug = None
        try:
            d, reason, s = sup.infer(row)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            d, reason, s = None, "supervisor_error", 0.0
        print(fmt(name, d), file=stdout, flush=True)
        log(f"{name}: {reason} in {s:.2f} s -> {d}")
        if dj is not None:
            dj.write(json.dumps(dict(filename=name, result=fmt(name, d), decision=d, reason=reason, seconds=s, debug=sup.last_debug), default=str) + "\n")
            dj.flush()
    sup.stop()


if __name__ == "__main__":
    from nadirx import config as C
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        serve(C.load(sys.argv[2] if len(sys.argv) > 2 else None))
    else:
        sys.exit("usage: run serve [config.json]")
