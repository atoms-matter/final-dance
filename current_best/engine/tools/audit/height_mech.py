"""Which height mechanism acted in a run (audit 19 Nov): counts of the scale-fallback scan (retried / rescued / skipped and why), image-scale height used, take-off verdicts,
and false accepts or wrong answers that came from a fallback retry. Usage: python height_mech.py RUN.jsonl [--neg]"""
import json, sys, collections as C
neg = "--neg" in sys.argv
c = C.Counter(); bad_retry = []
for l in open(sys.argv[1]):
    x = json.loads(l); f = (x.get("debug") or {}).get("fine") or {}; a = f.get("answer") or {}
    hn = a.get("height_notes") or {}
    fb = f.get("fallback") if isinstance(f.get("fallback"), dict) else None
    c["frames"] += 1; c[f"status_{x['status']}"] += 1
    if hn.get("image_height_used"): c["image_height_used"] += 1
    if hn.get("takeoff_elev"): c[f"takeoff_{hn['takeoff_elev']}"] += 1
    if hn.get("hmult", 1.0) != 1.0: c["answer_from_retry"] += 1
    if fb:
        c["fallback_entered"] += 1
        if fb.get("retried"): c["fallback_retried"] += 1
        if fb.get("skipped"): c[f"fallback_skipped:{fb['skipped']}"] += 1
        if fb.get("result") == "matched" and fb.get("retried"): c["fallback_rescued"] += 1
    if x["status"] == "match" and hn.get("hmult", 1.0) != 1.0 and (neg or x.get("points") == -20):
        bad_retry.append(x["filename"])
print(dict(c), "| false/wrong answers from a retry:", bad_retry)
