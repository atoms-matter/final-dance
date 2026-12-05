# Results: scores, speed and memory

The engine is in `current_best/engine`. Run it with `./run serve <config>`; the shipped config is
`configs/the_chosen_one_final.json`, which has a 28.5 s answer budget (the RESULT line goes out by 30 s with the 1.5 s grace). The board run in section 1 used 26 s.

Scoring uses the official rule. For each frame, sigma = sqrt(8² + (3 · max(height, 100 m) / fx)²) m. A matched answer scores
+10 within 1 sigma, +6 within 2 sigma, +3 within 4 sigma, 0 within 8 sigma and −20 beyond 8 sigma. A "no match" answer scores 0.
Score = points / (10 × frames).

## 1. Final run on the Jetson Orin NX

| | |
|---|---|
| Board | Jetson Orin NX 16 GB (15,656 MB visible), 15 W mode (requested and confirmed for every job) |
| Code | commit `06613fd`, config `the_chosen_one_final`, 26 s answer budget |
| Frames | d1: 250 frames, the first five chunks of 50 (heights 100–150 m) |
| Board jobs | J0107–J0111, run on 5 Dec 2026 |

### Score

| Chunk | Frames | Points | Score | Answered | Wrong (−20) |
|---|---|---|---|---|---|
| c01 | 50 | 492 | 0.9840 | 50 | 0 |
| c02 | 50 | 500 | 1.0000 | 50 | 0 |
| c03 | 50 | 500 | 1.0000 | 50 | 0 |
| c04 | 50 | 500 | 1.0000 | 50 | 0 |
| c05 | 50 | 500 | 1.0000 | 50 | 0 |
| **Total** | **250** | **2492 / 2500** | **0.9968** | **250** | **0** |

- **Points per frame:** 248 frames scored +10 and 2 scored +6. No frame scored +3, 0 or −20.
- **Error:** median 3.8 m, maximum 8.4 m.
- **Where answers came from:** 246 from the fine stage and 4 from the coarse stage's own answer.

### Speed (seconds per frame, from receiving the frame to the final answer)

| | Median | Mean | p90 | p95 | Max | Over 27 s | Over 30 s |
|---|---|---|---|---|---|---|---|
| Whole frame | 14.4 | 15.0 | 18.5 | 19.3 | 22.9 | 0 | 0 |

| Stage | Median | Mean | Max |
|---|---|---|---|
| Coarse total | 10.1 | 10.1 | 13.3 |
| ↳ token search | 4.1 | 4.3 | 6.2 |
| ↳ descriptor rerank (BoQ / MegaLoc) | 1.3 | 1.3 | 1.8 |
| ↳ CFOG | 3.9 | 4.1 | 5.8 |
| Fine | 4.4 | 5.0 | 14.1 |

Per chunk:

| Chunk | Median s | Mean s | Max s | Wall time per 50 frames, including start-up |
|---|---|---|---|---|
| c01 | 15.7 | 16.8 | 22.9 | 884 s |
| c02 | 15.1 | 15.5 | 20.1 | 813 s |
| c03 | 14.1 | 14.5 | 20.1 | 761 s |
| c04 | 13.9 | 14.3 | 18.6 | 759 s |
| c05 | 13.9 | 14.1 | 16.0 | 741 s |

### RAM, GPU and power (tegrastats, sampled throughout each job)

| Chunk | RAM peak MB | RAM mean MB | GPU util mean % | Power mean / peak W | Energy J | GPU temp peak °C |
|---|---|---|---|---|---|---|
| c01 | 11,099 | 8,422 | 81 | 10.8 / 12.7 | 9,386 | 56 |
| c02 | 11,092 | 8,320 | 78 | 10.8 / 12.9 | 8,662 | 56 |
| c03 | 10,868 | 8,330 | 80 | 10.8 / 13.0 | 8,110 | 56 |
| c04 | 11,053 | 8,257 | 77 | 10.7 / 12.7 | 8,034 | 56 |
| c05 | 10,919 | 8,424 | 78 | 10.7 / 12.7 | 7,840 | 55 |

- **RAM:** the peak board RAM was 11,099 MB, which leaves 2.9 GB of headroom under the 14,000 MB limit. Mean RAM was about 8.4 GB.
- **GPU memory:** PyTorch's peak allocated memory per frame had a median of 4.7 GB and a maximum of 6.0 GB.
- **Power and temperature:** the 15 W mode held, input power never went above 13.0 W, and the GPU stayed at or below 56 °C.

## 2. Full sets on a datacenter GPU (current `main`)

The current `main` was run on all 500 d1 frames and all 500 dev2 frames on an A100 GPU. The answer budget was 120 s, but no frame
took longer than 17 s, so the 26 s budget did not limit any frame either.

| Set | Frames | Points | Score | Answered | Wrong (−20) | +10 | +6 | +3 | Median error | Median / mean / max s | GPU peak per frame, median / max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d1 | 500 | 4816 | **0.9632** | 484 | 0 | 478 | 6 | 0 | 4.1 m | 1.9 / 2.1 / 13.8 | 4.9 / 6.0 GB |
| dev2 | 500 | 4437 | **0.8874** | 484 | 0 | 390 | 85 | 9 | 7.5 m | 2.0 / 2.6 / 16.8 | 2.5 / 5.7 GB |

The same run also compared the code before and after the cleanup, `4fea84d` and `06614a5`. Their serve output was byte-identical on all
1000 frames, and the same was true when `4fea84d` was run twice.

## Notes

- **Code version.** The Orin run used `06613fd`. The current `main` adds one late z-rescue pass, which runs only when no candidate has
  answered after ranks 6–30, and then cleans up the code. When `4fea84d` was compared with `06613fd` on all 1000 frames on the A100, every
  frame gave the same status, points and error: the late pass ran on 38 frames and accepted none. The Orin numbers therefore describe
  the current `main`'s answers, but the current `main` itself has not been run on the board.
- **Orin coverage.** The Orin run covers only the first 250 frames of d1, all taken from 100–150 m. The remaining d1 frames and dev2
  have not been timed on the board.
