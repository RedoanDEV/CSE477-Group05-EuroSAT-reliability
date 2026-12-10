"""Redraw the 'accuracy vs cost' figure (paper Fig. 5) from results_summary.csv without overlapping labels.

Each model has one colour (legend below the plots); circles are 64 px input, squares 224 px, and a thin
line joins a model's two sizes. Error bars: standard deviation over seeds. Panel letters are drawn here,
so this figure is not handled by add_panel_letters.py.

Run:  python tools/make_cost_figure.py --csv kaggle_output2/results_summary.csv \
          --out paper/generated/accuracy_vs_cost.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

ORDER = [("SimpleCNN", "SimpleCNN", "#7f7f7f"), ("ResNet18", "ResNet-18", "#1f77b4"),
         ("MobileNetV2", "MobileNetV2", "#2ca02c"), ("EfficientNetB0", "EfficientNet-B0", "#17becf"),
         ("ConvNeXtTiny", "ConvNeXt-Tiny", "#9467bd"), ("CNN_GCN_Att_v1", "v1", "#ff7f0e"),
         ("CNN_GCN_Att_v2", "v2", "#bcbd22"), ("CNN_GCN_Att_v2_SA", "v2-SA (ours)", "#d62728")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="kaggle_output2/results_summary.csv")
    ap.add_argument("--out", default="paper/generated/accuracy_vs_cost.png")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    sp = df["test_acc"].str.split("±", expand=True).astype(float)
    df["acc"], df["sd"] = sp[0], sp[1]

    # v2 and v2-SA have almost the same cost (and v2-SA sits on top of v2 at 64 px): nudge them apart
    # sideways on the log axis so both stay visible. The shift is cosmetic (about 8 %).
    dodge = {"CNN_GCN_Att_v2": 0.92, "CNN_GCN_Att_v2_SA": 1.08}
    for c in ("gflops", "params"):
        df[c] = df[c] * df["model"].map(dodge).fillna(1.0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    panels = [("gflops", "GFLOPs per image (log scale)", "(a) Accuracy vs compute"),
              ("params", "Trainable parameters (log scale)", "(b) Accuracy vs model size")]
    for ax, (col, xlabel, title) in zip(axes, panels):
        for key, name, colour in ORDER:
            m = df[df["model"] == key].sort_values("resolution")
            if m.empty:
                continue
            ax.plot(m[col], m["acc"], color=colour, linewidth=0.9, alpha=0.6, zorder=1)
            for _, r in m.iterrows():
                big = name == "v2-SA (ours)"
                ax.errorbar(r[col], r["acc"], yerr=r["sd"], fmt="o" if r["resolution"] == 64 else "s",
                            color=colour, markersize=9 if big else 7, capsize=3, elinewidth=1,
                            markeredgecolor="black" if big else colour, zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.grid(linewidth=0.4, alpha=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test accuracy (%), mean ± std over seeds")

    handles = [Line2D([], [], color=c, marker="o", linestyle="-", markersize=7, label=n) for _, n, c in ORDER]
    handles += [Line2D([], [], color="black", marker="o", linestyle="", markersize=7, label="64 px input"),
                Line2D([], [], color="black", marker="s", linestyle="", markersize=7, label="224 px input")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=(0, 0.13, 1, 1))
    plt.savefig(a.out, dpi=300, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
