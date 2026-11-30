"""Check that BoQ and MegaLoc really share DINOv2's early blocks, then save only the parts that are not shared.

  python tools/pack_weights.py [--out weights]

Needs the network once. Run time then needs only the files this writes, plus DINOv2 itself. Stops without writing if a part
that is meant to be shared differs from stock DINOv2.
"""
import argparse
from pathlib import Path

import torch

SHARED_BLOCKS = 7        # blocks 1-7 are identical in stock DINOv2, BoQ and MegaLoc, so they run once and use one copy of the weights
BOQ_FIRST_TRAINED = 9    # counted from 0: BoQ reuses stock blocks up to here
BOQ_URL = "https://github.com/amaralibey/Bag-of-Queries/releases/download/v1.0/dinov2_12288.pth"
DINO_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth"


def worst(stock, other, prefix, keep):
    """Largest difference between stock weights and the same weights in another model, per block."""
    out = {}
    for k, v in stock.items():
        if keep(k):
            name = k.split(".")[1] if k.startswith("blocks.") else k.split(".")[0]
            d = (v.float() - other[prefix + k].float()).abs().max().item()
            out[name] = max(out.get(name, 0.0), d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "weights"))
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    stock = torch.hub.load_state_dict_from_url(DINO_URL, map_location="cpu")
    boq = torch.hub.load_state_dict_from_url(BOQ_URL, map_location="cpu")
    mega = load_file(hf_hub_download(repo_id="gberton/MegaLoc", filename="model.safetensors"))
    every = lambda k: k.startswith("blocks.") or k.split(".")[0] in ("patch_embed", "pos_embed", "cls_token")
    db, dm = worst(stock, boq, "backbone.dino.", every), worst(stock, mega, "backbone.", every)
    print("largest difference from stock DINOv2 (block numbers count from 0)")
    for k in db:
        print(f"  {k:12s} BoQ {db[k]:.3g}   MegaLoc {dm[k]:.3g}")
    shared = [k for k in db if not k.isdigit() or int(k) < SHARED_BLOCKS]
    bad = [k for k in shared if db[k] > 0 or dm[k] > 0] + [f"BoQ {b}" for b in range(SHARED_BLOCKS, BOQ_FIRST_TRAINED) if db[str(b)] > 0]
    if bad:
        raise SystemExit(f"not shared, nothing written: {bad}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v for k, v in boq.items() if k.startswith("aggregator.") or any(k.startswith(f"backbone.dino.blocks.{b}.") for b in range(BOQ_FIRST_TRAINED, 12))}, out / "boq_head.pt")
    torch.save({k: v for k, v in mega.items() if k.startswith("aggregator.") or k.startswith("backbone.norm.")
                or any(k.startswith(f"backbone.blocks.{b}.") for b in range(SHARED_BLOCKS, 12))}, out / "megaloc_head.pt")
    print("written to", out)


if __name__ == "__main__":
    main()
