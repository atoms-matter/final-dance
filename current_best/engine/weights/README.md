# Weights shipped in the repo

| file | what | size | sha256 |
|---|---|---|---|
| `coarse_photo_lora.pt` | coarse adapter W: photo-side LoRA on DINOv2 (rank 4, alpha 2.0, facet v9, step 240, `photo_only`), from MVP_Orin `coarse_confidence_based_finetuning` | 1.4 MB | `3d2b9e4a8b5f76a21b0fd50fe5161df61c6bcbe197d6791774d5d7704933466d` |

Used by the arms `tools/param/arms/g20_best_w_*.json` (`coarse_photo_lora: coarse_photo_lora.pt`). The loader (`nadirx/coarse.py`,
`photo_lora_path`) looks in the config's `models` folder first, then here, and refuses any file whose sha256 differs.

The other weights (DINOv2 hub, BoQ, MegaLoc, map LoRA, MINIMA s250) are not in git; they come from the `models` folder.
Declare W in the end-term licence list (team-trained LoRA over stock DINOv2, Apache-2.0) with its training data; see the MVP_Orin coarse-confidence article.
