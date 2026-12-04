"""audit 19 Nov: a fake pipeline for serve.py tests. Behaviour by file name: 'hang*' ignores the deadline for 100 s, 'late*' overruns the
deadline by cfg['fake_late_s'], 'crash*' kills the worker, anything else answers at once. Start-up sleeps cfg['fake_startup_s']."""
import os, time


class Pipeline:
    def __init__(self, cfg, dev, log):
        self.cfg = cfg
        time.sleep(float(cfg.get("fake_startup_s", 0.0)))

    def warm(self):
        pass

    def run(self, row, remaining, send):
        name = row.get("filename", "")
        if name.startswith("hang"):
            time.sleep(100)
        if name.startswith("late"):          # overruns its clock by cfg['fake_late_s'] (a stage that checks the clock too seldom)
            time.sleep(remaining() + float(self.cfg.get("fake_late_s", 0.5)))
        if name.startswith("crash"):
            os._exit(1)
        d = dict(status="match", lat=27.0, lon=71.4, conf=0.5)
        send(d)
        return d, {}
