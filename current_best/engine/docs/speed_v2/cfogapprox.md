# cfogapprox: result-changing CFOG / structural speedups

Code: `coarse/rankers/cfog_approx_v2.py`. Test: `tests/check_cfogapprox_v2.py`. Bench: `bench/v2_cfogapprox.py`. All versions CHANGE RESULTS (need an accuracy A/B on real
photos); `orig` is the unchanged baseline. Nothing is wired in; call `locate_v2(cfog_obj, f, scene, folder, px, py, err_cfg, dyaw, dscale, impl=..., **opts)`, same
output contract as `Cfog.locate`.

## Versions
| impl | what | FFTs per CFOG scale |
|---|---|---|
| orig | `Cfog.locate` | 31 (structural 28) |
| ssd | masked cosine similarity, no mean removal (published CFOG matching) | 22 |
| ssd_zm | query channel means removed, map mean term from the channel sum | 23 |
| cascade | coarse peaks -> exact fine NCC in +-r windows (own crop/canvas per ranker) | coarse 31 + small windows |
| cascade_shared | cascade with one crop read, canvas build and region extraction for cfog_fine and struct | same |

ssd and ssd_zm apply to the two CFOG rankers only; structural keeps the baseline scorer (zero-mean channels make a plain cosine meaningless).

### Math
ssd: S(i,j) = sum_c sum_p mask(p) m_c(i+p) q_c(p) / sqrt( sum_p mask(p) sum_c m_c(i+p)^2 * sum_c sum_p mask q_c^2 ). Needs C map + 1 sum-of-squares + 1 mask + C query
rffts, one numerator irfft, one irfft of S(sum_c m_c^2): 2C+4 = 22. CFOG's per-pixel L2 norm makes sum_c m_c^2 ~ 1 where there is gradient, so this ranks like the SSD.
Scores are near-constant offsets (non-negative features), so peak-vs-background contrast and z shrink (median fine z 3.2 vs 8.9).

ssd_zm: query qz_c = mask (q_c - mean_c): numerator identical to the baseline (sum_p qz_c = 0). The baseline variance S(sum m^2) - sum_c S(m_c)^2/n needs C irffts;
replaced by S(sum m^2) - S(sum_c m_c)^2/(C n), using sum_c a_c^2 >= (sum_c a_c)^2/C (equality when channel means agree). It overestimates the variance (scores biased low
where one edge direction dominates). sum_c m_c needs no FFT (spectrum is linear), one irfft: 2C+5 = 23.

cascade: (1) coarse CFOG map exactly as the baseline (its cfog_coarse answer is unchanged); (2) top-K (default 32) peaks with the same NMS; (3) each peak is converted to a
fine offset through world coordinates; (4) around it the baseline's exact masked NCC is evaluated at the (2r+1)^2 offsets (r default 6 = 2 coarse px + 2 slack): map regions
(h+2r+10 square; 5 px margin makes the features equal the full crop's) go through batched features (`cfog_batch`, `struct_batch`) and either batched small FFTs
(`method="fft"`, 2C+3 per region + C+1 shared) or conv2d (`"direct"`); (5) candidates of overlapping windows are de-duplicated, restricted to the prior circle and valid
offsets, greedy-NMS'd (Chebyshev radius as the baseline's), top 20. Struct runs on the same windows. Structural standardises each map channel by crop statistics:
`struct_mode` "tiles" (default, 16 random 192 px tiles, estimate), "exact" (whole crop in bands), "pool" (the windows' own regions).
z: only windows are scored, so z = (best - mean)/std over all allowed window candidates (`z_mode="pool"`, default), or for cfog_fine the coarse full-map mean/std
(`"coarse"`). Neither equals the baseline z (windows contain correlated neighbours: smaller, e.g. median 6.7 vs 8.9 cfog, 8.9 vs 17.9 struct; it also grows with K). Fusion uses ranks only.
Known edges: regions within 5 px of the crop border use zero fill instead of reflect; greedy vs local-max NMS differ when close peaks compete.

## Measured (CPU, synthetic, `tests/check_cfogapprox_v2.py --cases 40`)
Maps 800 px (fine), canvas 168, rotated footprint, half the queries intensity-inverted, 30 of 40 cases hard (repetitive, low contrast, heavy noise). Tolerance 16 px.
Exact checks: batched features vs cfog 6e-8; window NCC vs baseline 3.7e-7 (fft) / 2.6e-6 (direct); FFT counts 31 / 22 / 23; cascade_shared == cascade.

| version | fine cfog agree1 / rec5 | struct agree1 / rec5 | coarse cfog agree1 / rec5 | truth hit1 (fine cfog, baseline 0.95) |
|---|---|---|---|---|
| ssd | 0.62 / 0.43 | n/a | 0.95 / 0.61 | 0.62 |
| ssd_zm | 1.00 / 0.94 | n/a | 1.00 / 0.88 | 0.95 |
| cascade K=32 | 0.97 / 0.70 | 0.97 / 0.56 | 1.00 / 1.00 | 0.95 |
| cascade K=8 | 0.95 / 0.53 | 0.97 / 0.40 | 1.00 / 1.00 | 0.97 |
| cascade K=32 r=3 | 0.97 / 0.68 | 0.97 / 0.55 | 1.00 / 1.00 | 0.95 |

Reading: ssd (plain) is clearly worse; ssd_zm keeps the top-1 on all 40 cases for 8 fewer FFTs (a 26 % cut, i.e. only ~15 % of the whole locate). The cascade keeps the
top-1 (97 %; the misses are cases where the coarse stage lost the peak) but its top-5 lists differ (secondary peaks outside the K coarse windows are not seen): a fusion
A/B is needed, since fusion votes on the top 10.

## Estimated cost at real sizes (bandwidth model of the FFT work only, 102.4 GB/s x 0.65, ~16 N^2 bytes per full FFT; lower bounds, not measured)
| n at fine (canvas) | orig | ssd | ssd_zm | cascade |
|---|---|---|---|---|
| 5100 (400) | 417 ms | 347 | 355 | 107 |
| 2600 (300) | 109 ms | 90 | 92 | 45 |

Cascade: 31 coarse full FFTs (n/2) + 682 (cfog) + 617 (struct) region FFTs of ~430^2 (K=32). Not counted: window feature computation (torch, batched; K=32 regions
of 9 channels = 0.2-0.7 GB, `chunk` bounds it), region extraction (32 slice copies), struct_stats tiles (~16 x 192^2), and launch overhead (many small ops on the slow CPU: the batched
torch features are not the fused kernel). If canvases are large (>= ~600 px) the region FFTs approach the full-size cost; then use `method="direct"` or smaller K/r.

## Use / benchmark
`locate_v2(..., impl="cascade_shared", K=32, r=6, struct_mode="tiles", z_mode="pool")`. Lower level: `score_orig`, `score_ssd(zm=)`, `search_full`, `fine_windows`,
`cascade_core`. `python bench/v2_cfogapprox.py --json out.json` on a GPU (real shapes; `--tiny` on CPU); `python tests/check_cfogapprox_v2.py`.

## Unverified
No GPU run: no timings, no peak memory; the bandwidth model is untested. `locate_v2` on a real scene/map was not run (needs scene files); only the tensor-level cores were
tested, on synthetic maps. The synthetic cases are easier than real thermal/satellite pairs (no heading error, same-scale content). Real-data accuracy A/B needed for all versions.
