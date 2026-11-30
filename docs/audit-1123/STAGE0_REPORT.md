# Stage 0: data, ground truth, splits, pairs (15 Nov 2026)

Everything here is reproducible from `ft_code/stage0_*.py`, `hif_offset.py`, `offset_report.py`; outputs in `/scratch/yashm.iitp/hif_fine_v1/stage0/`.

## 1. Source
`/scratch/yashm.iitp/ideaforge_hytes_finetune` (team build): **128,457 frames, 204 flight segments, 80 sites, one satellite map per segment** (NAIP 1-3 m in the US, Sentinel-2
10 m elsewhere). It is a strict superset of `hif_merged` (all 94,514 hif_merged frames are in it; +33,943 incl. every 100-300 m frame). Frames are rendered by ray-tracing HyTES
imagery through HyTES's OWN per-pixel geolocation, so pose and truth are exact relative to HyTES (renderer check < 1e-6 px); the renderer never registers to the map.

## 2. Inventory and flags (`stage0_inventory.py`)
| check | result |
|---|---|
| map sharp enough at the matching gsd (NAIP; Sentinel-2 only at >= 6.7 m/px) | 64.7 % of frames |
| water / wetland > 20 % of footprint | 12.5 % |
| low thermal contrast (scene std < 0.8 K) | 5.7 % |
| flight-to-map date gap | median 17 days, 0.3 % > 3 years |
| near-duplicates (> 70 % overlap with the previous frame) | 26 % |
| split leakage in the team's splits | PettenbergBox10ZA (train) / PlettenBergBox10ZA (val), 10 km, same box spelled twice (plus a third spelling PelettenbergBox10ZA); TheewatersBox23ZA (train) / TheewatersHytesCalZA (test), 8 km |

## 3. Ground truth
**Question:** can the HyTES truth simply be put on the satellite map? **Measured answer:** only after a per-segment correction.
- `hif_offset.py`: every one of the 128,457 frames rendered north-up from its truth at the matching gsd and registered to its map by CFOG (model-free, polarity-free), shift
  in metres; plus its four quarters registered separately (rotation / scale / residual).
- **Per-segment shift between HyTES georeference and the map: median 34 m, p90 84 m, max 116 m** (108 segments that pass). At the matching gsd: ~5-19 px, up to two 8 px cells.
  Raw truth on the map is therefore wrong by ~6 px at the median.
- Rotation 0.23 deg, scale error 0.6 % (median): a pure shift is a valid correction.
- Constant along the line: von Neumann ratio median 1.87 (2 = independent scatter), none < 1.0: no drift.
- Scatter around the line shift: two independent per-frame measurements (CFOG, old LoFTR labels, 408 frames) separate it into **~1.5 px real frame jitter**, CFOG noise ~0.1 px,
  old LoFTR-label noise ~1.6 px.
- Hence labels (`stage0_labels.py`, rules fixed before the full run): **verified** = the frame's own CFOG shift (segment passes; usable map; clear peak, best / second >= 1.2;
  within 5 px of the line shift). line = line shift for frames CFOG cannot measure; outlier = clear peak > 5 px from the line; none = segment fails.
- Segments: 108 of 204 pass; 90 fail for < 10 measurable frames (mostly Sentinel-2 too coarse for their matching gsd), 7 rotation > 0.5 deg, 1 drift.

### Verification of the labels
| check | result |
|---|---|
| split-half (line shift from odd vs even frames, 108 segments) | median 0.36 px, p90 1.19 px |
| vs old RoMa labels (independent deep matcher), 2,753 verified frames | **median 0.99 px, 91 % <= 2 px, 0 > 8 px** |
| vs old LoFTR good labels, 11,056 verified frames | median 1.56 px, 66 % <= 2 px, 0 > 8 px |
| raw truth vs new labels (what the correction changes) | ~6 px median |
| visual sheet (`stage0_label_sheet.png`, 21 frames, all bands / statuses) | frame edges sit on the map's roads and ridges with the label; beside them with the raw truth |
| **end-to-end pairs** (`stage0_pairs.py check`): 1,200 rendered training pairs, the pair's own geometry tested by CFOG | **verified: median 0.35 px, p90 1.2 px, 0 > 8 px**, with and without run-time metadata errors, every band |
| line labels, 1,600 pairs | **10.7 % > 8 px** (33 % where the frame's own CFOG peak was ambiguous; 2 segments ~80 % bad) -> **line labels are NOT used** |
| per-frame relief flag (quarter residual > 2 px) | dominated by CFOG noise (falls with peak quality); not used for selection; segment median kept as a terrain indicator |

## 4. Splits (`stage0_split.py`)
- Units = site clusters (sites < 15 km apart merged: 80 sites -> 66 clusters; fixes both leakages). Minimum distance between sites of different splits: 18.6 km.
- Bench sites (YoloCA, MeteorCrater, ControlledRelease, AgulhasBox5ZA, CanyonLands, FeedlotsSouth) fixed in dev (already used for choices before).
- Assignment by local search maximising mean coverage of (height band x map source) and terrain in dev and test (a worst-cell objective failed: one uncoverable cell zeroed it).
- Dev has two folds (cross-fitting: fit on one, score on the other, swap).

**Usable verified frames (the training and evaluation pool): 39,999**
| | train | dev | test |
|---|---|---|---|
| frames | **27,257** | **7,446** | **5,296** |
| sites / segments | 24 / 62 | 10 / 18 | 14 / 28 |
| NAIP / Sentinel-2 | 17,265 / 9,992 | 5,192 / 2,254 | 3,288 / 2,008 |
| 100-300 / 300-500 / 500-1000 m | 1,089 / 8,049 / 4,745 | 157 / 1,913 / 788 | 162 / 1,184 / 799 |
| 1000-1500 / 1500-2000 / 2000-2500 / 2500-3000 m | 3,326 / 0 / 6,399 / 3,649 | 2,334 / 0 / 1,630 / 624 | 980 / 163 / 1,762 / 246 |
Previous training pool: 7,100 LoFTR-selected good frames with ~1.6 px label noise. Now 3.8x more training frames, ~0.35 px, selected by a model-free check, not by LoFTR.
Every terrain class is in train, dev and test. 1500-2000 m exists only in test (one cluster): it measures generalisation to an unseen height.

## 5. Pairs
- Training pairs: rendered on the fly by `hiflib.make_pair` with the stage-0 labels (`hiflib.load_labels_v2`, verified only), run-time metadata errors, photometric / map jitter
  (pipeline-identical rendering), checked end to end above. Map brightness limits recomputed for all 204 maps (`stage0/pan_limits.json`).
- **Dev pair set** (`stage0/dev_pairs.pkl`): 3,000 pairs; 1,500 true pairs (verified, 8 dev clusters, every dev height band, half with run-time metadata errors), 1,500 impostors
  (471 same map far, 529 other site, 500 near-shift look-alikes).
- Real-thermal dev / report sets (pipeline format, unchanged): tuav_val 1,425 frames (Changsha city1 valid split; **no flight overlap with s250's training areas city2-7 /
  village2-5**: clean for every checkpoint); P4_val300 (P4 flies at ~1,000 m, f = 155 px); report-only: d1, d1 5 km, tuav_test, P4_test300.

## 6. HyTES pipeline sets: truth measured and corrected (`hif_offset_sets.py`, `stage0_truthfix.py`)
They are a different render (no frame or position overlap with the 128k set), matched against the pipeline's own map (`refs/<set>/reference_map/d1/ref.tif`, 1 m/px).
Same CFOG method on that map:
| set | height | clear frames | shift | px | vs sigma | truth |
|---|---|---|---|---|---|---|
| CanyonLands | 1311 m | 60 / 60 | 1.8 m | 0.4 | 0.09 | corrected |
| YoloCA | 300 m | 81 / 120 | 1.8 m | 1.8 | 0.2 | corrected |
| MeteorCrater | 789 m | 94 / 150 | 5.7 m | 2.2 | 0.4 | corrected |
| AgulhasBox5ZA 121336 | 1759 m | 82 / 150 | 5.0 m | 0.9 | 0.2 | corrected |
| AgulhasBox5ZA 121532 | 1734 m | 135 / 150 | 9.7 m | 1.7 | 0.4 | corrected |
| HytesTestBoxZA | 2008 m | 20 / 120 | 22 m | 3.3 | 0.7 | corrected (line shift; less certain) |
| ControlledRelease 0204 / 0428 | ~340 m | 5 / 90, 0 / 25 | - | - | - | raw kept (no texture to measure) |
| BrazoriaTX | 1436 m | 8 / 40 | ~52 m? | - | - | raw kept (too few clear frames) |
No drift in any measurable set (von Neumann 1.6-3.1). Corrected copies: `eval/sets/<set>_tc` (same images). Re-scoring of past runs (answer positions rebuilt from the logs,
reproducing the logged error to 0.01 m over 3,498 answers): MeteorCrater +4-5 points, Agulhas 121532 +2-6, Agulhas 121336 +2-4, YoloCA / CanyonLands 0, for every config about
equally, so earlier comparisons hold; absolute HyTES scores were understated by 3-6 points on the shifted flights.

## 7. Open items
1. (done, section 6)
2. Pipeline-format dev / test sets built from the new splits (needs the pipeline's reference map preparation per site).
3. Retrieval-mined impostors (what the coarse stage really proposes) for the pair sets.
4. Line-labelled frames (35,359): a local re-registration with independent matchers could recover the hard frames; until then they are excluded.
