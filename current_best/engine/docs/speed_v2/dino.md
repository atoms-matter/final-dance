# speed_v2 dino: V0 exact trim, V1 explicit-attention export + start-up gate

Code: `coarse/rankers/dino_v2.py` (`DinoV2(dino, impl=..., **opts)`, same `__call__` contract as `Dino`), `tools/v2/check_trt_export.py`,
`tools/v2/dino_fidelity.py`, `tests/check_dino_v2.py`, `bench/v2_dino.py`. No existing file is edited; integration is the lead's.

## Versions
| impl | status | what |
|---|---|---|
| `orig` | exact | `Dino.__call__` (baseline) |
| `trim` | EXACT | block 9 computes only the requested q/k/v slice (`F.linear` on a weight slice: 1/3 of its qkv GEMM for v); block 8 computes queries, proj, residual and MLP only at the needed cells (keys / values still from all tokens, so attention is unchanged). `DinoV2(d,"trim")(x)` = all cells; `(x, valid, ring)` = only cells with a real pixel within `ring` (union over the batch, one host sync), zeros elsewhere. On the cells it computes it equals the DENSE `Dino.__call__`, not `drop_blank` (which removes tokens from attention and changes values). Facets q/k/v only, any block; other facets fall back to orig. |
| `trt_explicit` | CHANGES (fp16 rounding in the engine) | `ExplicitBlocks` = blocks 1..9 with attention written as `(q*scale) @ k^T -> softmax -> @ v` (no fused SDPA op), V-only last projection. `export_explicit(dino, path)` writes ONNX (opset 17, dynamic B and N, patch embedding stays in PyTorch like `nadirx/trt.py`). `DinoV2(d,"trt_explicit", engine_fn=fn)` runs `fn(tokens)->facet tokens`. `gate(dino, engine_fn, canvases, min_cos=0.999, p1_min=0.99)` returns the min over canvases of the mean per-cell cosine to Dino's dense output and raises `GateError` below the thresholds (digest R2.7). |

Not built (descoped): `sparse_fast` (V2a), `blank_merge` (V2b), `packed` (V2c), `int8_sq` (V3), warp (V4).

`tools/v2/check_trt_export.py FILE.onnx [--fail-on-fused]`: onnx.checker, fused attention ops (op types containing "attention", incl. com.microsoft
Attention / MultiHeadAttention), count of MatMul->Softmax chains, whether a Mul/Div sits before QK^T. Run it on `dino.onnx` from `tools/export_onnx.py`
(stock `F.scaled_dot_product_attention`; torch's legacy exporter normally decomposes it, so expect "none" - the real question, whether TensorRT fuses
it into `mha` and stays accurate in fp16, needs `trtexec --dumpLayerInfo` on the board and the gate).

## Cost at Orin size (FLOPs per image, 33 x 33 cells = 1090 tokens, DINOv2-B, blocks 1-8 full + block 9 qkv)
orig 157.5 GF. trim, all cells: 154.9 GF (x0.984). trim with a valid mask, 40 % of cells needed: 144.2 GF (x0.916, matches the digest's 0.915). Bytes: trim reads
one third of block 9's qkv weights (2 x 768 x 768 x 2 B = 2.4 MB less) and skips q/proj/MLP traffic for 60 % of rows in block 8. On the board the
gain is ~8 % of the dense DINO time (digest: ~55 ms per B=8 call at side 33) and only with the valid mask. The explicit graph is no FLOP saving; its point is
correctness under TensorRT fp16.

## Results (CPU, real DINOv2-B + maplora, facet v9, 20 real d1 photos; ONNX on the first 3)
Canvases: d1 photos rendered north-up with `coarse.photo.rectify` with a FIXED camera (fx = fy = 400 px, centre 160/128, yaw/pitch/roll 0, altitude 400 m, 1 m/px, 1-99 percentile stretch; no metadata at hand): 462 px canvases, 1090 tokens, 40 % of cells kept. Per valid cell, cosine of the centred PCA-128 tokens to orig.

| version | photos | cells | mean | p1 | p10 | min | GFLOP/img | vs orig |
|---|---|---|---|---|---|---|---|---|
| trim (all cells) | 20 | 8260 | 1.0000000 | 0.9999998 | 0.9999999 | 0.9999996 | 154.9 | 0.984 |
| trim (valid mask, ring 0) | 20 | 8260 | 1.0000000 | 0.9999998 | 0.9999999 | 0.9999996 | 144.2 | 0.916 |
| onnx_explicit (onnxruntime fp32) | 3 | 1239 | 1.0000000 | 0.9999998 | 0.9999999 | 0.9999998 | 157.5 | 1.000 |

Peak RSS 1.75 GB (single process; the ONNX file is ~340 MB in the scratch dir). Raw tokens: trim max abs diff 4e-7 on the tiny net (test).

## Tests
`python tests/check_dino_v2.py` (TORCH_HOME set so the hub repo is found) prints `dino_v2 ok`: trim vs orig (all cells, valid ring 0/1, q/k/v facets, block 0),
explicit blocks vs stock, ONNX checker, graph has MatMul->Softmax and no fused op, onnxruntime vs torch at another canvas size, gate accepts the ONNX engine and rejects a noise-corrupted one.

## Benchmark
`python bench/v2_dino.py --tiny` (CPU path check). On the board: `python bench/v2_dino.py --json dino.json` (B=8, 462 / 560 px, random weights, autocast fp16):
rows orig, trim, trim_valid, explicit_eager (the explicit graph in PyTorch, a proxy for the engine's math; the real TensorRT engine is not benchmarked here).

## Unverified
No GPU or TensorRT here: fp16 timings, the `mha` fusion check, and whether the engine passes the gate are untested. The 0.999 / 0.99 gate thresholds are the digest's. The
union-over-batch index set in `trim` costs one host sync per call. The fidelity photos use a fixed camera, so canvas content differs from the real token search's.
