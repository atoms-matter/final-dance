# Smaller fine crop: candidate tile `min(p, 128)` (4 Dec 2026)

One function in `current_best/engine/nadirx/fine.py`. **d1 +1.0 / 100 with a much shorter slow tail, dev2 unchanged, no far
answers.** Not enabled on `main` yet.

## The change

The fine stage turns each coarse candidate into a synthetic tile of half-width **128 m**; with `crop_rule: tile_footprint`
the crop side is `tile side + query footprint`. Make the half-width follow height, never larger than today:

```python
def tile_half_m(rec):
    """Half side (m) of each candidate's synthetic tile; the tile_footprint crop cap is 2 * this + footprint."""
    cam = rec.get("camera") or {}
    h, fpx = float(rec.get("height_agl_m") or 0.0), float(cam.get("f_px") or 0.0)
    if h <= 0 or fpx <= 0:
        return 128.0
    g = max(h, 100.0) / fpx                          # scorer's GSD, m/px
    return min(max(64.0, 48.0 + 12.0 * g), 128.0)

# FineChain.retrieve(self, q1, rec):
    pad = tile_half_m(rec)
    for la, lo in self.cands:
        dla = pad / 111320.0                         # was 128.0 / 111320.0
```

Below ~1.3 km the tile shrinks (d1: 256 → ~128 m, median crop side 480 → 362 m); above that it stays 256 m. Coarse search,
candidate spacing, shifted/diagonal looks, thresholds and gates are untouched.

## Result

Measured on `main` at `6f695db`, arm `endterm_ours_no_abstention`, A100, all 500 d1 + 500 dev2 frames, paired.

| fine tile half-width | d1 /100 | dev2 /100 | far | d1 frames > 27 s | d1 p95 |
|---|---:|---:|---:|---:|---:|
| 128 m (current) | 94.64 | 88.94 | 0 | 2 | 20.4 s |
| **`min(p, 128)`** | **95.64** (+1.00 [0.00, +2.04]) | **88.96** (+0.02 [−0.86, +0.88]) | 0 | **0** | **14.7 s** |
| `p` uncapped | 95.64 | 88.44 (−0.50) | 0 | 0 | 15.0 s |
| 64 m fixed | 95.64 | 88.30 (−0.64) | 0 | 0 | 14.8 s |

- d1: 13 frames better, 5 worse; frames ≥ 20 s 27 → 6.
- The cap matters on dev2 above ~1 km: a bigger tile (uncapped) or a smaller one (64 m) both lose points there.
- Runs are deterministic; repeats gave identical points on all 1,000 frames.
- This is the only useful part of the earlier "physical radii" proposal: changing candidate spacing and the shifted looks
  as well adds +0.12 [−0.32, +0.64], i.e. nothing.

## Not yet checked

- Re-run on current `main` (it has moved on since `6f695db`; the edited line is unchanged).
- Orin timing (above is shared-A100 in-process time), the masked wrong-place control, and d1 with the native fine-map path.
