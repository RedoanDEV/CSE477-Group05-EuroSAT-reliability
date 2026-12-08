"""Fill the few cloud-masked (zero) pixels left in the Bangladesh tiles.

The export keeps a tile if at most 1 % of its pixels are masked. A masked value is 0, which after
normalisation becomes a strong outlier, so each zero value is replaced, band by band, by the median of the
non-zero values in its 5x5 neighbourhood (or of the whole band if the neighbourhood is empty).
Originals are copied to <data>_backup_zeros/ first. Writes zero_fill.csv (tile, pixels filled).

Run:  python bangladesh_fill_zeros.py --data bangladesh_s2
"""
import argparse
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

logging.disable(logging.CRITICAL)


def fill(a):
    a = a.copy()
    h, w, _ = a.shape
    for b in range(a.shape[2]):
        band = a[..., b]
        valid = band[band > 0]
        for y, x in zip(*np.nonzero(band == 0)):
            win = band[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
            win = win[win > 0]
            band[y, x] = np.median(win) if win.size else (np.median(valid) if valid.size else 0)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="bangladesh_s2")
    args = ap.parse_args()
    root = Path(args.data)
    backup = root.parent / (root.name + "_backup_zeros")
    rows = []
    for p in sorted(root.glob("*/*.tif")):
        a = tifffile.imread(p)
        n = int((a == 0).any(-1).sum())
        if n == 0:
            continue
        dst = backup / p.parent.name / p.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(p, dst)
        tifffile.imwrite(p, fill(a).astype(np.uint16))
        rows.append({"id": p.stem, "class": p.parent.name, "pixels_filled": n})
    df = pd.DataFrame(rows, columns=["id", "class", "pixels_filled"])
    df.to_csv(root / "zero_fill.csv", index=False)
    left = sum(int((tifffile.imread(p) == 0).any()) for p in root.glob("*/*.tif"))
    print(f"filled {len(df)} tiles, {df['pixels_filled'].sum()} pixels "
          f"(max {df['pixels_filled'].max() if len(df) else 0} in one tile); tiles still with zeros: {left}")


if __name__ == "__main__":
    main()
