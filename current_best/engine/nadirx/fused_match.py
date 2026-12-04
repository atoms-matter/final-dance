"""LoFTR coarse matching (dual softmax, mutual nearest neighbour, border cut) without writing the L x S confidence matrix.

Original: MINIMA third_party/LoFTR_minima/src/loftr/utils/coarse_matching.py, CoarseMatching.forward with match_type "dual_softmax" and
get_coarse_match at inference. For a 640 x 480 window both images have 60 x 80 = 4800 coarse cells, so the original builds a 4800 x 4800
fp32 confidence matrix (92 MB) from two full softmaxes and then reads it again for the threshold, the border mask, the row maximum, the
column maximum, two equality masks, their product and an arg-max: about 15-20 passes over the matrix and some 25 kernel launches.

Here (cuda_ops/geoloc_kernels.cu): sim is computed by the same torch ops as the original (einsum, / temperature, under the same autocast),
then four passes over sim (fp16 under autocast, 46 MB) and its transpose: row softmax statistics, column statistics, the row maximum of
conf and the column maximum of conf, each conf recomputed on the fly as exp(s - cm_j) / cs_j * exp(s - rm_i) / rs_i; and one thread per row
decides. Both conf passes evaluate the same expression on the same values, so "conf == row max == column max" compares identical floats.

Differences from the original, all in the last bits: the order of the softmax sums (so conf can move by about 1e-7 relative), and on an exact
tie for a row's maximum this takes the first column, where the original takes the first column that also passes the other tests.
"""
import torch

import cuda_ops


def install(cm, version="v1"):
    """Make a MINIMA CoarseMatching module use the fused path for single-pair inference without masks; anything else (training, sinkhorn,
    masks, batches, no kernels for the device) still goes through its original forward. version "v2" (cfg fine_cmatch_v2): cuda_ops/v2_cmatch.cu
    (log-domain arg-max, no transposed copy, temperature inside the kernels); it falls back to v1 where its kernels can't be built."""
    orig = cm.forward

    def forward(feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):
        K = cuda_ops.ops(feat_c0.device)
        if (K is None or cm.training or cm.match_type != "dual_softmax" or mask_c0 is not None or mask_c1 is not None
                or feat_c0.size(0) != 1 or "mask0" in data):
            return orig(feat_c0, feat_c1, data, mask_c0, mask_c1)
        # as the original, line for line, up to the similarity matrix
        feat_c0, feat_c1 = map(lambda feat: feat / feat.shape[-1] ** .5, [feat_c0, feat_c1])
        raw = torch.einsum("nlc,nsc->nls", feat_c0, feat_c1)
        if version == "v2":
            from cuda_ops import v2_cmatch
            K2 = v2_cmatch.ops(feat_c0.device)
            if K2 is not None:
                data.update(**match_v2(K2, raw[0].contiguous(), v2_cmatch.inv_temperature(cm.temperature), cm.thr, cm.border_rm, data))
                return
        sim = raw / cm.temperature
        data.update(**match(K, sim[0].contiguous(), cm.thr, cm.border_rm, data))

    cm.forward = forward
    cm.fused = version
    return cm


def match_v2(K2, raw, inv_t, thr, border, data):
    """raw (L, S) = einsum before / temperature -> the dict get_coarse_match returns at inference (batch of one, no masks)."""
    (h0, w0), (h1, w1) = (int(v) for v in data["hw0_c"]), (int(v) for v in data["hw1_c"])
    valid, arg, best = K2.match(raw, inv_t, thr, border, h0, w0, h1, w1)
    i_ids = torch.nonzero(valid)[:, 0]
    return _outputs(i_ids, arg[i_ids].long(), best[i_ids], data)


def match(K, sim, thr, border, data):
    """sim (L, S) float16 or float32 -> the dict get_coarse_match returns at inference (batch of one, no masks)."""
    L, S = sim.shape
    dev = sim.device
    f32 = dict(device=dev, dtype=torch.float32)
    simT = sim.t().contiguous()
    rm, rs, cm, cs = torch.empty(L, **f32), torch.empty(L, **f32), torch.empty(S, **f32), torch.empty(S, **f32)
    K.row_stats(sim, rm, rs)            # softmax over j (dim 2): per row
    K.row_stats(simT, cm, cs)           # softmax over i (dim 1): per column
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
    """From here as get_coarse_match."""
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
