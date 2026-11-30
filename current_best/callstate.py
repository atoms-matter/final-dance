import modal, sys
c = modal.FunctionCall.from_id(open("/home/obliviontrek/Desktop/newdev_2026-11-18/orchestrate_call.txt").read().strip())
try:
    print("RESULT", c.get(timeout=0))
except TimeoutError:
    print("RUNNING")
except Exception as e:
    print("FAILED", type(e).__name__, str(e)[:300])
