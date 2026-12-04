"""audit 19 Nov: the 3-failures rule. Every frame must be answered well inside the failure limit even when the worker hangs, crashes or
restarts slowly. Times are scaled: answer at 2 s (real 27 s), failure limit 2 x 2.22 = 4.4 s (real 60 s), start-up 3 s (real ~25-40 s on the Orin)."""
import io, os, sys, threading, time, unittest
from unittest.mock import Mock, patch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from nadirx import serve as S

LIMIT = 4.4


class T(unittest.TestCase):
    def test_pipe_failure_preserves_decision_and_reaps_worker(self):
        sup = S.Supervisor(dict(answer_s=2.0))
        worker = sup.p = Mock()
        worker.is_alive.side_effect = [True, False]
        conn = sup.conn = Mock()
        conn.poll.return_value = True
        expected = {"status": "match", "lat": 27.0, "lon": 71.4}
        conn.recv.side_effect = [{"id": "123", "kind": "decision", "value": expected}, EOFError]
        with patch.object(S.time, "monotonic_ns", return_value=123):
            result, reason, _ = sup.infer({"filename": "crashing"})
        self.assertEqual((result, reason), (expected, "worker_crash"))
        conn.close.assert_called_once()
        self.assertIs(sup.p, worker)
        self.assertIsNone(sup.conn)
        sup.stop()
        worker.join.assert_called_once()

    def test_closed_pipe_during_dispatch_or_recovery(self):
        for operation in ("send", "recv"):
            with self.subTest(operation=operation):
                sup = S.Supervisor(dict(answer_s=2.0))
                sup.p = Mock()
                conn = sup.conn = Mock()
                conn.poll.return_value = True
                sup.ready = operation == "send"
                getattr(conn, operation).side_effect = OSError("closed")
                result, reason, _ = sup.infer({"filename": "disconnect"})
                self.assertEqual((result, reason), (None, "worker_crash"))
                conn.close.assert_called_once()
                self.assertIsNone(sup.conn)

    def test_finished_worker_is_reused_after_kill_margin(self):
        sup = S.Supervisor(dict(answer_s=2.0))
        sup.p = Mock()
        sup.p.is_alive.return_value = True
        sup.busy_until, sup._last = 99.0, "old"
        sup.conn = Mock()
        sup.conn.poll.return_value = True
        expected = {"status": "match", "lat": 27.0, "lon": 71.4}
        sup.conn.recv.side_effect = [
            {"id": "old", "kind": "decision", "value": {"status": "no_match"}},
            {"id": "old", "kind": "done"},
            {"id": "123", "kind": "done", "value": expected, "debug": {}},
        ]
        with patch.object(S.time, "monotonic", return_value=100.0), \
             patch.object(S.time, "monotonic_ns", return_value=123), \
             patch.object(sup, "start_async") as restart:
            result, reason, _ = sup.infer({"filename": "next"})
        restart.assert_not_called()
        self.assertIsNone(sup.busy_until)
        self.assertEqual(reason, "completed")
        self.assertEqual(result, expected)

    def test_early_poll_wake_at_kill_margin_restarts(self):
        """poll() gives up 5 ms before busy_until: the grace is over all the same, so the worker is restarted for this frame."""
        sup = S.Supervisor(dict(answer_s=27.0))
        sup.busy_until, sup._last = 110.0, "old"
        sup.conn = Mock()
        sup.conn.poll.return_value = False
        with patch.object(S.time, "monotonic", side_effect=[100.0, 109.995]), \
             patch.object(sup, "start_async", side_effect=lambda: setattr(sup, "busy_until", None)) as restart:
            self.assertTrue(sup._finish_previous(127.0))
        restart.assert_called_once()

    def test_own_deadline_before_kill_margin_keeps_worker(self):
        """This frame runs out of time while the previous one still has grace: give up on this frame, no restart."""
        sup = S.Supervisor(dict(answer_s=27.0))
        sup.busy_until, sup._last = 130.0, "old"
        sup.conn = Mock()
        sup.conn.poll.return_value = False
        with patch.object(S.time, "monotonic", side_effect=[100.0, 126.0]), \
             patch.object(sup, "start_async") as restart:
            self.assertFalse(sup._finish_previous(127.0))
        restart.assert_not_called()
        self.assertEqual(sup.busy_until, 130.0)

    def _run(self, cfg, names):
        """serve() fed one row at a time, as the harness does. -> {name: (seconds from row to RESULT, status)}"""
        res, sent = {}, {}

        class Out(io.StringIO):
            def write(self, s):
                for l in s.splitlines():
                    if l.startswith("RESULT,"):
                        f = l.split(",")
                        res[f[1]] = (time.monotonic() - sent[f[1]], f[2])
                return len(s)

        def rows():
            yield "filename,lat_sc,lon_sc\n"
            for n in names:
                sent[n] = time.monotonic()
                yield f"{n},27.0,71.4\n"
        S.serve(cfg, stdin=rows(), stdout=Out())
        return res

    def test_short_overrun_stays_in_its_own_frame(self):
        """A frame 0.5 s over its clock is answered when it finishes (inside the grace), and the next frame finds the worker free."""
        cfg = dict(pipeline="fake_pipeline:Pipeline", answer_s=2.0, answer_grace_s=1.0, fake_late_s=0.5, kill_after_s=1.0,
                   ready_wait_s=1.0, startup_s=30)
        r = self._run(cfg, ["late1", "ok1", "late2", "ok2"])
        for n in ("late1", "late2"):
            self.assertEqual(r[n][1], "match")
            self.assertGreater(r[n][0], 2.3)
            self.assertLess(r[n][0], 3.0)
        for n in ("ok1", "ok2"):
            self.assertEqual(r[n][1], "match")
            self.assertLess(r[n][0], 0.5, f"{n} waited for the previous frame")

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
