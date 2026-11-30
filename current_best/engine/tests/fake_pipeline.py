"""audit 19 Nov: a fake pipeline for serve.py tests. Behaviour by file name: 'hang*' ignores the deadline for 100 s, 'crash*' kills the
worker, anything else answers at once. Start-up sleeps cfg['fake_startup_s']."""
import os, time


class Pipeline:
    def __init__(self, cfg, dev, log):
        time.sleep(float(cfg.get("fake_startup_s", 0.0)))

    def warm(self):
        pass

    def run(self, row, remaining, send):
        name = row.get("filename", "")
        if name.startswith("hang"):
            time.sleep(100)
        if name.startswith("crash"):
            os._exit(1)
        d = dict(status="match", lat=27.0, lon=71.4, conf=0.5)
        send(d)
        return d, {}
