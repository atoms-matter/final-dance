"""Checks nadirx/speed_v2.py, the wiring of the speed_v2 versions, on the CPU with small inputs:
defaults switch nothing on; v2_corr swaps MapFFT and gives the same correlation; v2_rerank's _robust gives the same order and z as Locator._robust;
v2_cfog keeps the original locate reachable; v2_verify replaces ir_engine.verify_z by name; a failing version only logs.
  python tests/check_speed_v2.py   -> "speed_v2 ok"
"""
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coarse.rankers import dino_tokens as PL  # noqa: E402
from nadirx import config as C  # noqa: E402
from nadirx import speed_v2 as SV  # noqa: E402

torch.manual_seed(0)
logs = []
log = logs.append


def fake_pipe():
    loc = types.SimpleNamespace(cfg=dict(top_robust=20, robust_q=0.5))
    loc._robust = types.MethodType(PL.Locator._robust, loc)
    cf = types.SimpleNamespace(dev="cpu", fused=False, locate=lambda *a, **k: "orig-locate")
    return types.SimpleNamespace(coarse=types.SimpleNamespace(loc_sweep=loc, loc_rep=None, cf=cf), fine=None, dev="cpu")


# 1. defaults: nothing switched on, every key present in the config
cfg = C.load()
for k, v in SV.KEYS.items():
    assert cfg[k] == v, (k, cfg[k], v)
p = fake_pipe()
orig_mapfft = PL.MapFFT
assert SV.install(p, cfg, log) == [] and PL.MapFFT is orig_mapfft

# 2. v2_corr: same correlation through the factory
M = torch.randn(16, 40, 40)
K = torch.randn(16, 7, 7)
ref = orig_mapfft(M, True, 8).many([K])[0]
assert SV.install(fake_pipe(), {**cfg, "v2_corr": "planar"}, log) == ["v2_corr=planar"]
got = PL.MapFFT(M, True, 8).many([K])[0]
assert (got - ref).abs().max() < 1e-4 * ref.abs().max(), float((got - ref).abs().max())
PL.MapFFT = orig_mapfft

# 3. v2_rerank: _robust_v2("torch") equals Locator._robust (order and z)
n, C_ = 9, 16
Pc, mk = torch.randn(C_, n, n), (torch.rand(1, n, n) > 0.3).float()
Mc = torch.randn(C_, 60, 60)
S = torch.randn(60 + n - 1, 60 + n - 1)
allow = torch.ones_like(S, dtype=torch.bool)
p = fake_pipe()
a = p.coarse.loc_sweep._robust(Pc, mk, S, Mc, allow, n, 3)
assert SV.install(p, {**cfg, "v2_rerank": "torch"}, log) == []                       # torch is the default: no patch
p.coarse.loc_sweep._robust = types.MethodType(SV._robust_v2("torch"), p.coarse.loc_sweep)
b = p.coarse.loc_sweep._robust(Pc, mk, S, Mc, allow, n, 3)
assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and abs(a[2] - b[2]) < 1e-5, (a[2], b[2])
p = fake_pipe()
assert SV.install(p, {**cfg, "v2_rerank": "fused"}, log) == ["v2_rerank=fused"]
c = p.coarse.loc_sweep._robust(Pc, mk, S, Mc, allow, n, 3)          # no kernels on the CPU: rerank_robust_v2 falls back to torch
assert torch.equal(a[0], c[0]) and abs(a[2] - c[2]) < 1e-5

# 4. v2_cfog: the original locate stays reachable through the proxy
p = fake_pipe()
assert SV.install(p, {**cfg, "v2_cfog": "ssd_zm"}, log) == ["v2_cfog=ssd_zm"]
assert p.coarse.cf.locate is not None
from coarse.rankers import cfog_approx_v2 as CA  # noqa: E402
prox = SV._CfogProxy(types.SimpleNamespace(dev="cpu", fused=False), lambda *a, **k: "orig-locate")
assert CA.locate_v2(prox, None, None, None, 0, 0, impl="orig") == "orig-locate"

# 5. v2_verify: ir_engine.verify_z replaced by name
fake_ie = types.ModuleType("nadir.ir_engine")
fake_ie.verify_z = lambda q, g, H: "orig"
sys.modules["nadir.ir_engine"] = fake_ie
assert SV.install(fake_pipe(), {**cfg, "v2_verify": "torch"}, log) == ["v2_verify=torch"]
assert fake_ie.verify_z.orig(None, None, None) == "orig"
del sys.modules["nadir.ir_engine"]

# 5b. v2_search: the module-global names are swapped, the originals stay reachable (search_v2 falls back to them: no recursion)
from nadirx import coarse as NC  # noqa: E402
from nadirx import search_v2 as SR  # noqa: E402
a0, s0 = NC._at_level, NC._search_stoppable
assert SV.install(fake_pipe(), {**cfg, "v2_search": "exact"}, log) == ["v2_search=exact"]
assert NC._at_level is not a0 and NC._at_level.orig is a0 and NC._search_stoppable.orig is s0
assert SR._orig_funcs() == (a0, s0)
assert SV.install(fake_pipe(), {**cfg, "v2_search": "exact"}, log) == ["v2_search=exact"] and NC._at_level.orig is a0     # installing twice
NC._at_level, NC._search_stoppable = a0, s0

# 5c. v2_dino: dense calls through DinoV2, calls with a valid mask keep the original (sparse) path
calls = []
sw = SV._DinoSwitch(lambda x, v=None, r=0: calls.append(("orig", v is not None)) or "o", lambda x: calls.append(("v2",)) or "v")
assert sw("x") == "v" and sw("x", valid="m", ring=1) == "o" and calls == [("v2",), ("orig", True)]

# 6. a version that cannot be set up only logs
n_logs = len(logs)
assert SV.install(fake_pipe(), {**cfg, "v2_loftr": "all"}, log) == []
assert any("v2_loftr" in m or "loftr" in m for m in logs[n_logs:]), logs[n_logs:]
assert SV.install(fake_pipe(), {**cfg, "v2_corr": "nope"}, log) == [] and PL.MapFFT is orig_mapfft

print("speed_v2 ok")
