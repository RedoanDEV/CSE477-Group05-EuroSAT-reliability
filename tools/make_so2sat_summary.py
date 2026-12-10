"""So2Sat LCZ42 summary figure for the paper: (a) random split vs unseen cities, (b) mean accuracy with
missing bands, with and without band dropout. All numbers come from the pipeline's So2Sat CSV files.

Run:  python tools/make_so2sat_summary.py --dir kaggle_output_so2sat --out paper/generated/so2sat_summary.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {"SimpleCNN": "Simple\nCNN", "ResNet18": "ResNet\n-18", "MobileNetV2": "Mobile\nNetV2",
         "EfficientNetB0": "Efficient\nNet-B0", "CNN_GCN_Att_v1": "v1", "CNN_GCN_Att_v2": "v2",
         "CNN_GCN_Att_v2_SA": "v2-SA\n(ours)"}
BLUE, ORANGE, GREEN, RED = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"


def ms(cell):
    m, s = str(cell).split("±")
    return float(m), float(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="kaggle_output_so2sat")
    ap.add_argument("--out", default="paper/generated/so2sat_summary.png")
    a = ap.parse_args()
    d = Path(a.dir)
    sp = pd.read_csv(d / "spatial_generalisation.csv")
    sr = pd.read_csv(d / "spectral_robustness.csv").set_index("model")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})

    # (a) random split vs unseen cities
    x = np.arange(len(sp))
    w = 0.38
    for i, (col, lab, c) in enumerate([("random", "Random split (training cities)", BLUE),
                                       ("city_holdout", "Unseen cities", ORANGE)]):
        v = np.array([ms(t) for t in sp[col]])
        ax1.bar(x + (i - 0.5) * w, v[:, 0], w, yerr=v[:, 1], capsize=2, color=c, label=lab,
                error_kw={"elinewidth": 0.8, "ecolor": "#333333"})
    ax1.set_xticks(x)
    ax1.set_xticklabels([NAMES.get(m, m) for m in sp["model"]], fontsize=9)
    ax1.set_ylabel("Test accuracy (%)")
    ax1.set_ylim(50, 95)
    ax1.set_title("(a) Training cities vs unseen cities", fontsize=11, loc="left")

    # (b) mean accuracy with missing bands
    groups = [("ResNet18", ["ResNet18", "ResNet18+SD", "ResNet18+SA"]),
              ("MobileNetV2", ["MobileNetV2", "MobileNetV2+SD", "MobileNetV2+SA"]),
              ("EfficientNetB0", ["EfficientNetB0", "EfficientNetB0+SD", "EfficientNetB0+SA"]),
              # v2-SA is v2 + band dropout + rescaling + FiLM, i.e. the "+ SA" version of v2
              ("CNN_GCN_Att_v2", ["CNN_GCN_Att_v2", "CNN_GCN_Att_v2+SD", "CNN_GCN_Att_v2_SA"])]
    variants = [("All bands only (no band dropout)", RED), ("+ band dropout", GREEN),
                ("+ band dropout + SA", "#6a51a3")]
    w2 = 0.27
    for gi, (base, members) in enumerate(groups):
        for vi, m in enumerate(members):
            if m is None or m not in sr.index:
                continue
            mean, sd = ms(sr.loc[m, "mean_missing"])
            ax2.bar(gi + (vi - 1) * w2, mean, w2, yerr=sd, capsize=2, color=variants[vi][1],
                    error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
                    label=variants[vi][0] if gi == 0 else None)
    ax2.set_xticks(np.arange(len(groups)))
    ax2.set_xticklabels([NAMES[b] if b != "CNN_GCN_Att_v2" else "v2\n(purple = v2-SA, ours)"
                         for b, _ in groups], fontsize=9)
    ax2.set_ylabel("Mean accuracy, bands missing (%)")
    ax2.set_ylim(0, 100)
    ax2.set_title("(b) Missing bands: effect of band dropout", fontsize=11, loc="left")

    for ax in (ax1, ax2):
        ax.grid(axis="y", linewidth=0.4, alpha=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    plt.tight_layout()
    plt.savefig(a.out, dpi=300, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
