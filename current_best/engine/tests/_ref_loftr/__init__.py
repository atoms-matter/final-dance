"""Reference LoFTR (MINIMA's LoFTR_minima, Apache-2.0, see LICENSE) vendored for tests/check_loftr_v2.py and bench/v2_loftr.py: the real
LoFTR / LocalFeatureTransformer / LinearAttention / FinePreprocess / FineMatching code, to compare the fused versions against.
v2 test copy: the yacs config of the original (utils/cvpr_ds_config.py) is the plain dict below, same values."""
from .loftr import LoFTR


def default_cfg():
    return dict(
        backbone_type="ResNetFPN", resolution=(8, 2), fine_window_size=5, fine_concat_coarse_feat=True,
        resnetfpn=dict(initial_dim=128, block_dims=[128, 196, 256]),
        coarse=dict(d_model=256, d_ffn=256, nhead=8, layer_names=["self", "cross"] * 4, attention="linear", temp_bug_fix=False),
        match_coarse=dict(thr=0.2, border_rm=2, match_type="dual_softmax", dsmax_temperature=0.1, skh_iters=3, skh_init_bin_score=1.0,
                          skh_prefilter=True, train_coarse_percent=0.4, train_pad_num_gt_min=200, sparse_spvs=False),
        fine=dict(d_model=128, d_ffn=128, nhead=8, layer_names=["self", "cross"] * 1, attention="linear"))
