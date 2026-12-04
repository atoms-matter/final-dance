"""The speed_v2 switches TOGETHER, through nadirx/speed_v2.install, on the CPU (tests/check_speed_v2.py checks each key alone on stubs):
1. coarse: v2_corr=planar + v2_rerank=fused + v2_search=exact on the fake map (v2_dino=trim must decline on its fake ViT) of tests/check_search_v2.py: the per-level search through
   the patched nadirx.coarse._at_level gives the same lists, z and hypothesis as the unpatched code;
2. fine: v2_fine=exact + v2_loftr=all on the fake chain of tests/check_fine_v2.py (vendored LoFTR, random weights): both install, the LoFTR patch
   finds the model through the FineV2 matcher, and a candidate gives the same windows and inliers as the unpatched chain.
  python tests/check_speed_v2_combo.py   -> "speed_v2_combo ok"
"""
import sys
import tempfile
import types
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    sys.path.insert(0, str(p))
from coarse.rankers import dino_tokens as PL  # noqa: E402
from nadirx import coarse as NC  # noqa: E402
from nadirx import config as C  # noqa: E402
from nadirx import speed_v2 as SV  # noqa: E402

CFG = C.load()
logs = []


def coarse_combo():
    import check_search_v2 as CS
    saved = PL.MapFFT, NC._at_level, NC._search_stoppable
    try:
        with tempfile.TemporaryDirectory() as t:
            fk = CS.Fake(t, n_photos=2)
            for f, px, py in fk.frames:
                r0 = NC._at_level(fk.locator(**CS.SWEEP), f, fk.scene, fk.st, px, py, fk.err_cfg, 0)
                loc = fk.locator(**CS.SWEEP)
                pipe = types.SimpleNamespace(coarse=types.SimpleNamespace(loc_sweep=loc, loc_rep=None, ext=fk.ext, cf=None), fine=None, dev="cpu")
                done = SV.install(pipe, {**CFG, "drop_blank": None, "v2_corr": "planar", "v2_rerank": "fused", "v2_search": "exact", "v2_dino": "trim"}, logs.append)
                # the fake ViT has no DINOv2 block layout, so v2_dino must decline (logged) and leave the network alone
                assert set(done) == {"v2_corr=planar", "v2_rerank=fused", "v2_search=exact"}, (done, logs[-3:])
                assert loc.ext is fk.ext and any("v2_dino" in x or "dino:" in x for x in logs[-4:]), logs[-4:]
                r1 = NC._at_level(loc, f, fk.scene, fk.st, px, py, fk.err_cfg, 0)
                CS._same_level(r0, r1)
                PL.MapFFT, NC._at_level, NC._search_stoppable = saved
                print(f"  {f['key']}: corr planar + rerank fused + search exact = defaults (dino trim declined on the fake net) (lists, z, hyp)")
    finally:
        PL.MapFFT, NC._at_level, NC._search_stoppable = saved


def fine_combo():
    import check_fine_v2 as CF2
    from nadirx import fine_speed as FS
    m = CF2.model()
    q, t = CF2.img(60, 80, 1), CF2.img(150, 200, 2)
    base = FS.QueryCacheMinima(CF2.FakeWrapper(m).match, fp16=False)
    cv2.setRNGSeed(3)
    a, na = CF2.mm.match_candidate(base, "loftr", q, t, 0, "grid")
    m2 = CF2.model()
    ch = CF2.FakeChain(FS.QueryCacheMinima(CF2.FakeWrapper(m2).match, fp16=False), m2)
    pipe = types.SimpleNamespace(fine=ch, coarse=None, dev="cpu")
    done = SV.install(pipe, {**CFG, "v2_fine": "exact", "v2_loftr": "all"}, logs.append)
    assert any(d.startswith("fine_v2:") for d in done) and "v2_loftr=all" in done, (done, logs[-3:])
    assert SV._loftr_model(ch) is m2 and getattr(pipe, "_loftr_v2", None) is not None
    cv2.setRNGSeed(3)
    b, nb = ch.mm.match_candidate(ch.match, "loftr", q, t, 0, "grid")
    assert na == nb and a["inliers"] == b["inliers"], (na, nb, a["inliers"], b["inliers"])
    pipe._loftr_v2.restore()
    print(f"  fine exact + loftr all: both installed, same candidate result ({na} windows, {a['inliers']} inliers)")


if __name__ == "__main__":
    torch.manual_seed(0)
    print("coarse switches together:")
    coarse_combo()
    print("fine switches together:")
    fine_combo()
    print("speed_v2_combo ok")
