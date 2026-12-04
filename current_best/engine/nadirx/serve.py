"""`code/run serve`: the organisers' protocol (docs/PS_SPEC.md) with decision 7's deadline.

Two processes. The worker loads the models once and runs frames; after every step it sends its current full decision. The supervisor reads
stdin (CSV header, then one row per image), hands each row to the worker with a deadline, and prints exactly one
`RESULT,<file>,<match|no_match>,<lat>,<lon>,<conf>` line: when the worker finishes, or with the latest decision once it is still busy `answer_grace_s` past `answer_s`.
The worker's clock reads 0 from `answer_s` (about 27 s) on, so it stops at its next check; the supervisor keeps waiting for it until
`answer_s + answer_grace_s` (about 28.5 s), so a short overrun is paid by its own frame and the next frame finds the worker free. Only a
worker still busy `kill_after_s` after the answer (or dead) is killed and restarted. Logs go to stderr; stdout carries only READY and RESULT lines.
"""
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
    # 1 Dec: the worker's stdout goes to stderr. Loaders print to stdout (match_minima.py: MATCHER_CKPT, SWAP_LOADED), and the serve test saw
    # MATCHER_CKPT as the first stdout line instead of READY. Only the supervisor writes the protocol (READY / RESULT) to the real stdout.
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        import torch
        import importlib
        mod, cls = cfg.get("pipeline", "nadirx.pipeline:Pipeline").split(":")     # tests swap in a fake pipeline
        Pipeline = getattr(importlib.import_module(mod), cls)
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
    """One RESULT line. Anything but a finite position gives empty fields; conf is clipped to [0, 1]."""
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
        self.busy_until, self._last = None, None     # monotonic time after which a still-busy worker is killed; its frame id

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
        """audit 19 Nov: (re)start the worker WITHOUT waiting for it: frames that arrive before it is ready are answered no_match at once,
        so a restart never pushes a frame past the 60 s failure limit (3 failures in a row zero the rest of the run)."""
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
        """Wait at most until `until` (monotonic) for the restarting worker's ready message. -> True when ready."""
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
        """-> (decision or None, reason, seconds). audit 19 Nov: the frame's clock starts when its row arrives (a restart counts against it),
        and a dead or stuck worker is restarted in the background while this frame is answered no_match at once."""
        t0 = time.monotonic()
        deadline = t0 + float(self.cfg.get("answer_s", 27.0))     # the worker's clock
        hard = deadline + max(0.0, float(self.cfg.get("answer_grace_s", 1.5)))     # the RESULT line's: wait this long for a late finish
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
                    log(f"{row.get('filename')}: {json.dumps(m.get('debug'), default=str)[:2000]}")
                    break
                elif m["kind"] == "error":
                    reason = "engine_error"
                    break
        except (EOFError, OSError):
            # Retain the process handle so the next request can reap a failed worker before starting another.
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
            # A finished worker can have its terminal message queued when requests arrive slowly.
            if not self.conn.poll(max(0.0, left)):
                # 4 Dec: decided by which limit the wait was aimed at, not only by the clock: poll() can return a little before
                # busy_until, which used to drop this frame as previous_frame_busy and leave the stuck worker for the next one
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
        try:
            d, reason, s = sup.infer(row)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            d, reason, s = None, "supervisor_error", 0.0
        print(fmt(name, d), file=stdout, flush=True)
        log(f"{name}: {reason} in {s:.2f} s -> {d}")
    sup.stop()


if __name__ == "__main__":
    from nadirx import config as C
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        serve(C.load(sys.argv[2] if len(sys.argv) > 2 else None))
    else:
        sys.exit("usage: run serve [config.json]")
