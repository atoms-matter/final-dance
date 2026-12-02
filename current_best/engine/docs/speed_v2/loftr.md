# speed_v2: LoFTR transformer kernels

Files: `nadirx/loftr_v2.py` (patcher), `cuda_ops/v2_loftr.cu` / `.py` / `_shim.cpp` (kernels, launcher, CPU test build), `tests/check_loftr_v2.py`,
`bench/v2_loftr.py`, `tests/_ref_loftr/` (the real MINIMA LoFTR code, Apache-2.0, vendored for tests; kornia replaced by a 20-line shim).
Nothing existing is edited; the pipeline hook is for the lead to add (see "Switching on").

## Versions (`loftr_v2.VERSIONS`)

All are EXACT in fp32 (same matches, values up to float rounding). Under fp16 autocast they are not bit-equal to the original (below): needs the
real-data A/B before use.

| impl | what it replaces | kernels |
|---|---|---|
| `orig` | nothing | baseline |
| `fused_attn` | `LinearAttention.forward` | `la_kv` + `la_q` (2 launches), or `la_small` (1) when L, S <= 64 (the 25-token fine windows); f32 and f16 |
| `fused_layer` | `LoFTREncoderLayer.forward` (coarse and fine transformer), includes fused_attn | one q\|k\|v GEMM (self) or k\|v GEMM (cross) instead of 3 / 2, `ln_cat`, `ln_add`; merge and the 2 MLP Linears stay GEMMs |
| `fused_fine` | `FinePreprocess.forward` and `FineMatching.forward` | `unfold_gather`, `fine_match` (+ a split merge_feat Linear) |
| `all` | fused_layer + fused_fine | |

Attention (reference: `values / S`, `KV = K^T V`, `Z = 1/(Q . sum K + eps)`, `out = Q KV Z * S`, phi = elu + 1): kernel 1 per (batch, head, one of NS
token splits) builds `sum phi(K) (V/S)^T` (D x D) and `sum phi(K)`, partial sums go to a small buffer; kernel 2 per (batch, head, 64 queries) adds
the NS partials into shared memory and does `phi(Q).KV`, `phi(Q).Ksum`, the normaliser and the scaling in one pass. phi is applied while loading, so
no phi(Q)/phi(K)/V/S tensors exist. Q/K/V are read with their own token stride, so slices of the fused projection are used with no copy. fp16
variant: fp16 loads (asm cvt, as geoloc_kernels.cu), fp32 accumulation, fp16 store.

Layer: the original under autocast keeps x in fp32, LayerNorm outputs fp32, `cat` is fp32 and the MLP's Linear casts it to fp16 again. `ln_cat` writes
`[x, LN(msg)]` directly in the dtype the Linear reads (same rounding: one round-to-nearest-even of the fp32 value), `ln_add` does LN + residual.
Not fused: the ReLU after the first MLP Linear (needs a GEMM epilogue; a hand GEMM would lose tensor cores; `torch._addmm_activation` needs fp16
weights outside autocast, so it is not used) and the merge Linear (GEMM). So "fused_layer" removes passes around the GEMMs only.

Fine: `fine_match` = centre-token dot with the 25 window cells, softmax, spatial expectation, std in one block per match (8 threads per cell,
thread 0 for the 25-element rest). `unfold_gather` builds the `[n, 25, 128]` windows straight from the (128, 240, 320) fine map: the original's
`F.unfold` writes a 128*25 x 19200 map (245 MB fp32, 123 MB fp16) per image and then indexes a few hundred rows of it. merge_feat on the
concatenation `[f, repeat(c)]` is split into `f Wa^T + c Wb^T + b` (the coarse half is one bias per match instead of a repeated copy).

## Fallbacks
Every patched forward calls the original for: training or grad, masks, no kernels for the device (`cuda_ops.v2_loftr.ops` None), head dim not 16/32,
non-fp32 weights, activations not fp32/fp16, windows whose unfold grid differs from the coarse grid, M = 0 matches. `Handle.fallbacks` counts them.

## Switching on
```python
from nadirx import loftr_v2
h = loftr_v2.install(model, impl="fused_layer")     # model = MINIMA's LoFTR (match.__self__.model); h.restore() undoes it
```
It patches instance forwards, so `QueryCacheMinima` and its CUDA graphs (kernels launch on torch's current stream: capturable) use it unchanged;
install BEFORE the graphs are captured. Do not install before a TensorRT export of the coarse transformer (the patched forward is not traceable).
Wiring into `nadirx/config.py` (e.g. `fine_loftr_v2: "orig"`) is left to the lead.

## Passes and bytes per 640x480 window (estimates, not measured)
Token tensor T = 4800 x 256: 4.9 MB fp32 / 2.46 MB fp16. A window runs 16 layer applications (4 pairs x (self + cross) x 2 images); L2 is 4 MB, so many
of these small passes partly hit L2: bytes are an upper bound, launches are the firmer saving.

* Attention, original: elu, +1 (x2 for Q and K), V/S, permute copies for two einsums, K.sum, 3-operand einsum, x S, about 15 launches and ~20 T-sized
  passes (~50 MB fp16). Fused: 2 launches, Q, K, V read once, output written once = 4 T passes (~10 MB). Per window: 240 -> 32 launches, ~0.8 GB -> 0.16 GB.
* Layer extras: 3 (self) or 2 (cross, plus k|v) projection GEMMs -> 1, so x is read once and 2 launches go; LN + cat + fp16 cast (3 launches, ~6C moved)
  -> 1 (4C); LN + add (2 launches, 5C) -> 1 (3C). Another ~4 launches and ~7 T passes per layer application, ~100 launches and ~0.15 GB per window.
* Fine: unfold 2 x 123 MB written (fp16) -> gather of ~M x 25 x 128 values (1.6 MB at M = 128); FineMatching ~12 launches -> 1; fine transformer
  (2 layers x 2) gets the same attention / LN fusions on small tensors (launch-bound).
* Expected saving of the 117-150 ms per window: roughly GPU-side gaps and bytes of ~350 launches (3-5 us each at 612 MHz ~ 1.5 ms, more if the
  graph is not used or the CPU launches eagerly: the Orin's slow CPU makes eager launches ~10-20 us) plus ~1 GB at ~60 GB/s effective ~ up to 10 ms
  eager, ~3-6 ms with CUDA graphs, plus 3-8 ms from the unfold. Estimate: **5-15 ms (4-10 %)** per window; the GEMMs (~100 GFLOP per window at ~2
  effective TFLOPS = ~50 ms) and the backbone are untouched. fused_attn alone is about a third of it.

## Accuracy (CPU, `tests/check_loftr_v2.py`)
See the end of this file for the numbers from the last run. fp16: the original, under autocast, rounds elu, the K sum, KV and Z to fp16; the fused
kernels keep them in fp32, so results differ by fp16 rounding (kernel vs fp32 reference on the same rounded inputs: 3.4e-4 relative, below the fp16
output rounding of 4.9e-4). The reference run in half on this CPU is not a model of the GPU (CPU half accumulation overflows at 4800 tokens).

## Benchmark
`python -m bench.v2_loftr --json out.json` on a GPU (rows: attention fp32/fp16, 2 encoder layers fp32/fp16, FineMatching at M = 500, a whole random-weight
reference LoFTR at 640x480 with every impl; peak MB and max diff vs original). `--tiny` on the CPU only checks the code path.

## Unverified
NVRTC compilation of `v2_loftr.cu` and every timing (no GPU here); `asm cvt.rn.f16.f32` store; shared-memory/occupancy at 4 SMs (the attention kernel
launches only B*H*NS = 32 KV blocks and ~75*8 query blocks per call; NS and QPB are tunables in `cuda_ops/v2_loftr.py`); behaviour inside CUDA
graph capture (should work: plain launches on the current stream, allocations come from the graph pool); fp16 autocast accuracy on real data;
real MINIMA weights (all tests use random weights).

## Results of the last CPU run (tests/check_loftr_v2.py, printed loftr_v2 ok)
```
asan run clean
attention fp32 B1 L4800 S4800 H8 D32: max rel diff 1.0e-06
attention fp32 B2 L37 S53 H8 D16: max rel diff 3.2e-07
attention fp32 B3 L25 S25 H8 D16: max rel diff 2.8e-07
attention fp32 B1 L100 S70 H8 D32: max rel diff 3.7e-07
attention fp32 B1 L5 S3 H2 D32: max rel diff 0.0e+00
attention fp32 on slices of a fused q|k|v projection: max rel diff 3.8e-07
attention fp16 inputs B1 L4800 D32: max rel diff to the fp32 reference 3.4e-04 (fp16 output rounding is 4.9e-4); the reference run in half on this CPU (half accumulation, not what a GPU does) is 1.0e+00 off
attention fp16 inputs B4 L25 D16: max rel diff to the fp32 reference 3.4e-04 (fp16 output rounding is 4.9e-4); the reference run in half on this CPU (half accumulation, not what a GPU does) is 1.2e-03 off
encoder layer fused_attn self: max rel diff 4.7e-07
encoder layer fused_attn cross: max rel diff 5.3e-07
encoder layer fused_layer self: max rel diff 4.7e-07
encoder layer fused_layer cross: max rel diff 4.6e-07
fine matching kernel (W 5/3/7, M 1..37): max abs diff of (x, y, std) 4.5e-07
FinePreprocess (gather + split merge Linear): max rel diff 7.8e-07
reference LoFTR 128x96, random weights: 25 matches
model fused_attn: same 25 coarse matches (mkpts0 identical), mkpts1 max abs diff 5.6e-04 px  [43s]
model fused_layer: same 25 coarse matches (mkpts0 identical), mkpts1 max abs diff 1.0e-03 px  [88s]
model fused_fine: same 25 coarse matches (mkpts0 identical), mkpts1 max abs diff 9.7e-04 px  [0s]
model all: same 25 coarse matches (mkpts0 identical), mkpts1 max abs diff 1.1e-03 px  [50s]
model all under fp16 autocast on the CPU: orig 26 matches, fused 28, shared 20, mkpts1 max abs diff nan px (report only)
loftr_v2 ok
```
Model rows: random weights, 128x96 windows, position encoding x10 so there are matches; mkpts1 differences of ~1e-3 px come from sharpened random-weight features amplifying fp32 rounding. In the fp16 autocast row the match sets differ (26 vs 28, 20 shared): fp16 needs the real-data A/B. bench/v2_loftr.py has not been run.
