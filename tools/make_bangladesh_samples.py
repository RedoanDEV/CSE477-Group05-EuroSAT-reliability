"""Redraw the Bangladesh example-tile figure with balanced true colour.

The notebook's first version stretched red, green and blue together with one shared range, so the
blue band (brighter in top-of-atmosphere data because of haze) dominated and every tile looked blue.
Here each band gets its own 2-98 % range, computed over all tiles shown, so colours are balanced and
tiles stay comparable (a per-tile stretch would turn uniform water into noise). Display only: the
models never see these images.

Run:  python tools/make_bangladesh_samples.py --data bangladesh_s2 --out paper/generated/bangladesh_samples.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

# EuroSAT file order: B01..B12 then B8A, so B02 (blue) = 1, B03 (green) = 2, B04 (red) = 3
IDX_RED, IDX_GREEN, IDX_BLUE = 3, 2, 1
CLASSES = ["AnnualCrop", "Forest", "Industrial", "PermanentCrop", "Residential", "River", "SeaLake"]
N_PER_CLASS = 6


def read_tile(path):
    a = tifffile.imread(path)
    if a.ndim == 3 and a.shape[-1] == 13 and a.shape[0] != 13:
        a = np.moveaxis(a, -1, 0)
    if a.shape[1:] != (64, 64) and min(a.shape[1:]) >= 64:      # centre crop, as in the notebook
        t, l = (a.shape[1] - 64) // 2, (a.shape[2] - 64) // 2
        a = a[:, t:t + 64, l:l + 64]
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="bangladesh_s2")
    ap.add_argument("--out", default="paper/generated/bangladesh_samples.png")
    args = ap.parse_args()

    root = Path(args.data)
    tiles = {}
    for c in CLASSES:
        files = sorted(f for f in (root / c).iterdir() if f.suffix.lower() in (".tif", ".tiff"))[:N_PER_CLASS]
        tiles[c] = [read_tile(f)[[IDX_RED, IDX_GREEN, IDX_BLUE]].astype(np.float32).transpose(1, 2, 0) for f in files]

    allpx = np.concatenate([t.reshape(-1, 3) for ts in tiles.values() for t in ts])
    lo = np.percentile(allpx, 2, axis=0)
    hi = np.percentile(allpx, 98, axis=0)
    print("per-band display range (R, G, B):", lo.round(0), hi.round(0))

    fig, axes = plt.subplots(len(CLASSES), N_PER_CLASS, figsize=(12, 2.1 * len(CLASSES)), squeeze=False)
    for r, c in enumerate(CLASSES):
        for k in range(N_PER_CLASS):
            ax = axes[r, k]
            ax.axis("off")
            if k < len(tiles[c]):
                ax.imshow(np.clip((tiles[c][k] - lo) / (hi - lo + 1e-8), 0, 1))
            if k == 0:
                ax.set_title(c, fontsize=12, loc="left")
    plt.tight_layout()
    plt.savefig(args.out, dpi=200, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
