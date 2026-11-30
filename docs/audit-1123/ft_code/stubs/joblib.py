"""Stub: EfficientLoFTR src/utils/misc.py imports joblib for dataset tooling only; inference never calls it (the env has no joblib)."""
def delayed(f):
    return f
class Parallel:
    def __init__(self, *a, **k):
        pass
    def __call__(self, it):
        return [f for f in it]
