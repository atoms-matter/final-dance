"""Read-only download of Thermal-Oblique files from gs://stars-data-team/datasets/thermal-oblique into data/raw/thermal_oblique (same layout as the bucket's data/ folder), through the Stars readers
(Ideaforge .../sources/stars/infra/kaggle/stars_readers.py, ADC credentials; nothing is ever written to the bucket). Needs gcsfs: not in the pinned environment, use a separate one:

  uv venv /path/gcs && uv pip install --python /path/gcs/bin/python gcsfs h5py numpy pillow
  /path/gcs/bin/python scripts/fetch_oblique.py --csv                          # manifest + the 216 Thermal_info.csv
  /path/gcs/bin/python scripts/fetch_oblique.py --frames frames.txt            # frame files, one "<sequence>/<filename>" per line (e.g. the frozen test set)
  /path/gcs/bin/python scripts/fetch_oblique.py --map                          # data/raw/thermal_oblique/maps/changsha/ref.tif (identical to Thermal-UAV's)
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STARS = Path.home() / "Documents/ChatGPT/Ideaforge/overnight-2026-10-27/sources/stars/infra/kaggle"
ADC = Path.home() / ".config/gcloud/application_default_credentials.json"
BUCKET = "stars-data-team/datasets/thermal-oblique"
SEQ_ROOT = "data/Thermal-Oblique/test/changsha"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw/thermal_oblique")
    ap.add_argument("--csv", action="store_true")
    ap.add_argument("--frames", help="text file of <sequence>/<filename> lines")
    ap.add_argument("--map", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    sys.path.insert(0, str(STARS))
    import stars_readers as sr
    fs = sr.gcs(token=str(ADC))  # google_default insists on a gcloud default project; the ADC file works with the reader's project
    out = Path(a.out)

    def get(remote, local):
        local = out / local
        if local.exists():
            return
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(fs.cat_file(f"{BUCKET}/{remote}"))

    if a.csv:
        get("asset_bundle/manifest.json", "manifest.json")
        get("asset_bundle/region_config_reference.yaml", "region_config_reference.yaml")
        seqs = sorted(p.rsplit("/", 1)[-1] for p in fs.ls(f"{BUCKET}/{SEQ_ROOT}"))
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(lambda s: get(f"{SEQ_ROOT}/{s}/Thermal_info.csv", f"{SEQ_ROOT}/{s}/Thermal_info.csv"), seqs))
        print(len(seqs), "sequences")
    if a.frames:
        names = [l.strip() for l in open(a.frames) if l.strip()]
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(lambda n: get(f"{SEQ_ROOT}/{n.split('/')[0]}/Thermal/{n.split('/')[1]}", f"{SEQ_ROOT}/{n.split('/')[0]}/Thermal/{n.split('/')[1]}"), names))
        print(len(names), "frames")
    if a.map:
        sr.fetch(fs, f"{BUCKET}/data/maps/changsha/ref.tif", str(out / "maps/changsha/ref.tif"))


if __name__ == "__main__":
    main()
