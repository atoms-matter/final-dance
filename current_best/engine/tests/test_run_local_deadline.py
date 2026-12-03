import unittest

from tools.run_local import choose_result


class ReplayDeadlineTest(unittest.TestCase):
    def test_late_rescue_preserves_timely_reject(self):
        rejected = {"status": "no_match"}
        rescued = {"status": "match"}
        staged = [(25.0, rejected), (29.0, rescued)]
        self.assertIs(choose_result(rescued, 29.1, 27.0, staged), rejected)

    def test_late_revoke_preserves_timely_proposal(self):
        proposed = {"status": "match"}
        revoked = {"status": "no_match"}
        staged = [(20.0, proposed), (27.1, revoked)]
        self.assertIs(choose_result(revoked, 27.2, 27.0, staged), proposed)

    def test_timely_final_supersedes_staged_proposal(self):
        proposed = {"status": "match"}
        revoked = {"status": "no_match"}
        self.assertIs(choose_result(revoked, 26.0, 27.0, [(20.0, proposed)]), revoked)

    def test_no_timely_result_rejects_frame(self):
        late = {"status": "match"}
        result = choose_result(late, 29.0, 27.0, [(28.0, late)])
        self.assertEqual(result["status"], "no_match")
        self.assertIsNone(result["lat"])
