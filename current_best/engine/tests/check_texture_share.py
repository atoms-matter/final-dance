"""texture_share: flat and pure-noise frames score near 0, textured frames near 1, whatever the stretch (5 Dec)."""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coarse.photo import texture_share


def share(img):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "f.png"
        cv2.imwrite(str(p), np.clip(img, 1, 65535).astype(np.uint16))
        return texture_share(p)[0]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    noise = lambda: rng.normal(0, 8, (256, 320))
    yy, xx = np.mgrid[:256, :320]
    flat = 20000 + noise()
    gradient = 20000 + xx * 0.5 + noise()
    hot = flat.copy()
    hot[100:110, 150:160] += 3000                          # a field with one hot roof: the old guard called this flat, rightly, by luck
    fields = cv2.resize(rng.integers(19000, 21000, (16, 20)).astype(np.float32), (320, 256), interpolation=cv2.INTER_NEAREST)
    textured = cv2.GaussianBlur(fields, (0, 0), 1.5) + noise()          # field patchwork with soft edges
    for name, img, lo, hi in (("flat", flat, 0, 0.1), ("gradient", gradient, 0, 0.1), ("hot spot", hot, 0, 0.1), ("textured", textured, 0.6, 1)):
        for gain in (1, 20):                                 # stretch: same share for the same scene at another gain
            s = share(20000 + (img - 20000) * gain)
            assert lo <= s <= hi, (name, gain, s)
    print("texture_share checks passed")
