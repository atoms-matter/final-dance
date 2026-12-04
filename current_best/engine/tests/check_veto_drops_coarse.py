"""cfg veto_drops_coarse: a fine ambiguity refusal withdraws the coarse last-answer match; nothing else changes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nadirx.pipeline import after_fine_refusal, decision

coarse = decision("match", (27.0, 72.0), 0.1, "last_answer")
on, off = {"veto_drops_coarse": True}, {}
vetoed, quiet = {"ambiguous_far": 120}, {}

d = after_fine_refusal(coarse, vetoed, on, (27.0, 72.0))
assert d["status"] == "no_match" and d["why"] == "veto_coarse" and d["lat"] == 27.0
assert after_fine_refusal(coarse, vetoed, off, (27.0, 72.0)) is coarse          # switch off: unchanged
assert after_fine_refusal(coarse, quiet, on, (27.0, 72.0)) is coarse            # no veto fired: the coarse match stands
guess = decision("no_match", (27.0, 72.0), None, "coarse_guess")
assert after_fine_refusal(guess, vetoed, on, (27.0, 72.0)) is guess             # nothing to withdraw
print("veto_drops_coarse checks passed")
