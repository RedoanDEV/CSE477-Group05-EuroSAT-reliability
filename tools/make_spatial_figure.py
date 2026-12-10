"""Redraw the 'random split vs unseen locations' bar chart (paper Fig. 6) from spatial_generalisation.csv.

Horizontal model names, readable split names, legend above the plot (it no longer covers a bar),
and error bars = standard deviation over seeds. Display only: the numbers come straight from the CSV.

Run:  python tools/make_spatial_figure.py --csv kaggle_output2/spatial_generalisation.csv \
          --out paper/generated/spatial_generalisation.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SPLITS = [("random", "Random split", "#1f77b4"),
          ("spatial_block", "50 km blocks", "#ff7f0e"),
          ("east_holdout", "East hold-out", "#2ca02c")]
NAMES = {"SimpleCNN": "Simple\nCNN", "ResNet18": "ResNet\n-18", "MobileNetV2": "Mobile\nNetV2",
         "EfficientNetB0": "Efficient\nNet-B0", "CNN_GCN_Att_v1": "v1", "CNN_GCN_Att_v2": "v2",
         "CNN_GCN_Att_v2_SA": "v2-SA\n(ours)"}


def mean_std(cell):
    m, s = str(cell).split("±")
    return float(m), float(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="kaggle_output2/spatial_generalisation.csv")
    ap.add_argument("--out", default="paper/generated/spatial_generalisation.png")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    x = np.arange(len(df))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, (col, label, colour) in enumerate(SPLITS):
        ms = np.array([mean_std(v) for v in df[col]])
        ax.bar(x + (i - 1) * w, ms[:, 0], w, yerr=ms[:, 1], capsize=2, label=label, color=colour,
               error_kw={"elinewidth": 0.8, "ecolor": "#333333"})
    ax.set_xticks(x)
    ax.set_xticklabels([NAMES.get(m, m) for m in df["model"]], rotation=0, fontsize=9)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(88, 100)
    ax.grid(axis="y", linewidth=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(args.out, dpi=300, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
