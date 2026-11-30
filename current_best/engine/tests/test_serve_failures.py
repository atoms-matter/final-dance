"""audit 19 Nov: the 3-failures rule. Every frame must be answered well inside the failure limit even when the worker hangs, crashes or
restarts slowly. Times are scaled: answer at 2 s (real 27 s), failure limit 2 x 2.22 = 4.4 s (real 60 s), start-up 3 s (real ~25-40 s on the Orin)."""
import io, os, sys, threading, time, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from nadirx import serve as S

LIMIT = 4.4


class T(unittest.TestCase):
    def test_hang_crash_slow_restart(self):
        cfg = dict(pipeline="fake_pipeline:Pipeline", answer_s=2.0, kill_after_s=1.0, ready_wait_s=1.0, fake_startup_s=3.0, startup_s=30)
        names = ["ok1", "hang1"] + [f"ok{i}" for i in range(2, 8)] + ["crash1"] + [f"ok{i}" for i in range(8, 14)]
        r, w = os.pipe()
        lines, times = [], {}
        out = io.StringIO()

        class Out(io.StringIO):
            def write(self, s):
                for l in s.splitlines():
                    if l.startswith("RESULT,"):
                        times[l.split(",")[1]] = time.monotonic()
                        lines.append(l)
                return len(s)

        o = Out()
        inp = io.StringIO()
        sent = {}

        def feeder():
            pass
        # feed rows one at a time: the harness sends the next row only after the previous RESULT
        class In:
            def __init__(self):
                self.i = -1
            def __iter__(self):
                return self
            def __next__(self):
                self.i += 1
                if self.i == 0:
                    return "filename,lat_sc,lon_sc\n"
                if self.i > len(names):
                    raise StopIteration
                n = names[self.i - 1]
                sent[n] = time.monotonic()
                return f"{n},27.0,71.4\n"
        S.serve(cfg, stdin=In(), stdout=o)
        worst = max(times[n] - sent[n] for n in names)
        print("\\n".join(f"{n}: {times[n] - sent[n]:.2f} s  {l.split(',')[2]}" for n, l in zip(names, lines)))
        self.assertEqual(len(lines), len(names))
        self.assertLess(worst, LIMIT, f"a frame took {worst:.2f} s (limit {LIMIT})")
        consecutive_fail = 0


if __name__ == "__main__":
    unittest.main()
