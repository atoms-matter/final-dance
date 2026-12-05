import torch

import cuda_ops
from cuda_ops import v2_cmatch


def install(cm):
    orig = cm.forward

    def forward(feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):
        K = cuda_ops.ops(feat_c0.device)
        if (K is None or cm.training or cm.match_type != "dual_softmax" or mask_c0 is not None or mask_c1 is not None
                or feat_c0.size(0) != 1 or "mask0" in data):
            return orig(feat_c0, feat_c1, data, mask_c0, mask_c1)
        feat_c0, feat_c1 = map(lambda feat: feat / feat.shape[-1] ** .5, [feat_c0, feat_c1])
        raw = torch.einsum("nlc,nsc->nls", feat_c0, feat_c1)
        K2 = v2_cmatch.ops(feat_c0.device)
        if K2 is not None:
            data.update(**match_v2(K2, raw[0].contiguous(), v2_cmatch.inv_temperature(cm.temperature), cm.thr, cm.border_rm, data))
            return
        sim = raw / cm.temperature
        data.update(**match(K, sim[0].contiguous(), cm.thr, cm.border_rm, data))

    cm.forward = forward
    return cm


def match_v2(K2, raw, inv_t, thr, border, data):
    (h0, w0), (h1, w1) = (int(v) for v in data["hw0_c"]), (int(v) for v in data["hw1_c"])
    valid, arg, best = K2.match(raw, inv_t, thr, border, h0, w0, h1, w1)
    i_ids = torch.nonzero(valid)[:, 0]
    return _outputs(i_ids, arg[i_ids].long(), best[i_ids], data)


def match(K, sim, thr, border, data):
    L, S = sim.shape
    dev = sim.device
    f32 = dict(device=dev, dtype=torch.float32)
    simT = sim.t().contiguous()
    rm, rs, cm, cs = torch.empty(L, **f32), torch.empty(L, **f32), torch.empty(S, **f32), torch.empty(S, **f32)
    K.row_stats(sim, rm, rs)
    K.row_stats(simT, cm, cs)
    rbest, cbest = torch.empty(L, **f32), torch.empty(S, **f32)
    rarg, carg = torch.empty(L, device=dev, dtype=torch.int32), torch.empty(S, device=dev, dtype=torch.int32)
    K.row_conf_max(sim, rm, rs, cm, cs, rbest, rarg)
    K.row_conf_max(simT, cm, cs, rm, rs, cbest, carg)
    (h0, w0), (h1, w1) = (int(v) for v in data["hw0_c"]), (int(v) for v in data["hw1_c"])
    valid = torch.empty(L, device=dev, dtype=torch.uint8)
    K.match_finalize(rbest, rarg, cbest, valid, float(thr), int(border), h0, w0, h1, w1)
    i_ids = torch.nonzero(valid)[:, 0]
    return _outputs(i_ids, rarg[i_ids].long(), rbest[i_ids], data)


def _outputs(i_ids, j_ids, mconf, data):
    b_ids = torch.zeros_like(i_ids)
    coarse_matches = {"b_ids": b_ids, "i_ids": i_ids, "j_ids": j_ids}
    scale = data["hw0_i"][0] / data["hw0_c"][0]
    scale0 = scale * data["scale0"][b_ids] if "scale0" in data else scale
    scale1 = scale * data["scale1"][b_ids] if "scale1" in data else scale
    mkpts0_c = torch.stack([i_ids % data["hw0_c"][1], i_ids // data["hw0_c"][1]], dim=1) * scale0
    mkpts1_c = torch.stack([j_ids % data["hw1_c"][1], j_ids // data["hw1_c"][1]], dim=1) * scale1
    coarse_matches.update({"gt_mask": mconf == 0, "m_bids": b_ids[mconf != 0], "mkpts0_c": mkpts0_c[mconf != 0],
                           "mkpts1_c": mkpts1_c[mconf != 0], "mconf": mconf[mconf != 0]})
    return coarse_matches
