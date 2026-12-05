# Weights

| file | what | size | sha256 |
|---|---|---|---|
| `coarse_photo_lora.pt` | photo-side LoRA on DINOv2 (rank 4, alpha 2.0, facet v9) | 1.4 MB | `3d2b9e4a8b5f76a21b0fd50fe5161df61c6bcbe197d6791774d5d7704933466d` |

The loader (`nadirx/coarse.py`, `photo_lora_path`) looks in the config's `models` folder first, then here, and refuses any file whose sha256 differs.

The other weights (DINOv2 hub, BoQ, MegaLoc, MINIMA matcher) come from the `models` folder.
