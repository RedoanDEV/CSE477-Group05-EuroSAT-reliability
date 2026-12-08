"""Extra number macros for the paper, computed from the pipeline's CSV outputs.

The pipeline (section 23) writes paper/generated/numbers.tex. The reliability framing of the paper also needs
64 px results, the band-dropout baselines, held-out band scenarios, ablation rows and the int8 failures; this
script reads them from the downloaded CSVs and writes paper/generated/extra_numbers.tex with \\providecommand,
so a macro that numbers.tex already defines is never overridden. No number is typed by hand.

Run:  python tools/paper_extra_numbers.py --results kaggle_output --out paper/generated/extra_numbers.tex
"""
import argparse
from pathlib import Path

import pandas as pd

PROP = "CNN_GCN_Att_v2_SA"
SHORT = {"EfficientNetB0": "Eff", "MobileNetV2": "Mob", "ResNet18": "ResNet", "CNN_GCN_Att_v2": "Vtwo",
         "ConvNeXtTiny": "ConvNeXt", "SimpleCNN": "Simple", "CNN_GCN_Att_v1": "Vone", PROP: "Prop"}


def tex(s):
    return str(s).replace("±", r"$\pm$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="kaggle_output")
    ap.add_argument("--out", default="paper/generated/extra_numbers.tex")
    args = ap.parse_args()
    r = Path(args.results)
    M = {}

    # RQ0 at both input sizes
    s = pd.read_csv(r / "results_summary.csv")
    for _, row in s.iterrows():
        res = "Low" if row["resolution"] == 64 else "High"
        k = SHORT[row["model"]]
        M[f"{k}Acc{res}"] = tex(row["test_acc"])
        M[f"{k}GFLOPs{res}"] = f"{row['gflops']:.2f}"
        M[f"{k}CPUms{res}"] = f"{row['cpu1_latency_ms']:.1f}"
    lo = s[s["resolution"] == 64].sort_values("test_acc_mean", ascending=False)
    base = lo[~lo["model"].str.startswith("CNN_GCN")]
    M["BestBaselineNameLow"] = base["model"].iloc[0]
    M["BestBaselineAccLow"] = tex(base["test_acc"].iloc[0])
    hi = s[s["resolution"] == 224].sort_values("test_acc_mean", ascending=False)
    hb = hi[~hi["model"].str.startswith("CNN_GCN")]
    if len(hb):
        M["BestBaselineNameHigh"] = hb["model"].iloc[0]
        M["BestBaselineAccHigh"] = tex(hb["test_acc"].iloc[0])
    p = s[s["model"] == PROP].set_index("resolution")
    M["PropResGainPP"] = f"{100 * (p.loc[224, 'test_acc_mean'] - p.loc[64, 'test_acc_mean']):.2f}"
    M["PropResFlopRatio"] = f"{p.loc[224, 'gflops'] / p.loc[64, 'gflops']:.0f}"
    gains = {m: 100 * (g.set_index("resolution").loc[224, "test_acc_mean"] - g.set_index("resolution").loc[64, "test_acc_mean"])
             for m, g in s.groupby("model")}
    M["ResGainMinPP"] = f"{min(gains.values()):.2f}"
    M["ResGainMaxPP"] = f"{max(gains.values()):.2f}"

    # McNemar against v2-SA on the random split
    sig = pd.read_csv(r / "significance_summary.csv")
    for res in (64, 224):
        sub = sig[sig["B"] == f"{PROP}@{res}"]
        sub = sub[~sub["A"].str.startswith(PROP)]
        tag = "Low" if res == 64 else "High"
        M[f"NumSigBetterThanProp{tag}"] = str(int((sub["verdict"] == "B significantly worse").sum()))
        M[f"NumSigWorseThanProp{tag}"] = str(int((sub["verdict"] == "B significantly better").sum()))
        M[f"NumComparedProp{tag}"] = str(len(sub))
    row = sig[(sig["A"] == f"{PROP}@64") & (sig["B"] == f"{PROP}@224")]
    if len(row):
        M["PropResSigSeeds"] = row["seeds_p_below_005"].iloc[0]

    # RQ2: missing bands (64 px)
    sp = pd.read_csv(r / "spectral_robustness.csv").set_index("model")
    for m, k in [("EfficientNetB0+SD", "EffSD"), ("MobileNetV2+SD", "MobSD"), ("ResNet18+SD", "ResNetSD"),
                 ("CNN_GCN_Att_v2+SD", "VtwoSD"), (PROP, "Prop"), ("EfficientNetB0", "Eff"),
                 ("MobileNetV2", "Mob"), ("ConvNeXtTiny", "ConvNeXt"),
                 ("EfficientNetB0+SA", "EffSA"), ("MobileNetV2+SA", "MobSA"), ("ResNet18+SA", "ResNetSA")]:
        if m in sp.index:
            for col, name in [("mean_missing", "RobustAcc"), ("rgb", "RGBAcc"), ("no_red_edge", "NoRedEdgeAcc"),
                              ("no_swir", "NoSwirAcc"), ("rand_drop6", "DropSixAcc")]:
                M[f"{k}{name}"] = tex(sp.loc[m, col])
    plain = [m for m in sp.index if "+" not in m and m != PROP and not m.startswith("CNN_GCN")]
    allm = sp["mean_missing"].str.split(" ").str[0].astype(float).sort_values(ascending=False)
    M["BestRobustName"] = allm.index[0].replace("+SA", " + band dropout + SA").replace("+SD", " + band dropout")
    M["BestRobustAcc"] = tex(sp.loc[allm.index[0], "mean_missing"])
    means = sp.loc[plain, "mean_missing"].str.split(" ").str[0].astype(float)
    M["PlainRobustMin"], M["PlainRobustMax"] = f"{means.min():.1f}", f"{means.max():.1f}"
    sd = [m for m in sp.index if "+SD" in m] + [PROP]
    sdm = sp.loc[sd, "mean_missing"].str.split(" ").str[0].astype(float)
    M["SDRobustMin"], M["SDRobustMax"] = f"{sdm.min():.1f}", f"{sdm.max():.1f}"
    ss = pd.read_csv(r / "spectral_significance.csv")
    eff = ss[ss["A"] == "EfficientNetB0+SD@64"]
    M["NumScenEffSDSigBetter"] = str(int((eff["verdict"] == "B significantly worse").sum()))
    M["NumScenEffSDSigWorse"] = str(int((eff["verdict"] == "B significantly better").sum()))
    M["NumScenarios"] = str(len(eff))

    # Recipe test: "+SA" (band dropout + rescaling + FiLM) vs "+SD" (band dropout only)
    if (r / "recipe_significance.csv").exists():
        rc = pd.read_csv(r / "recipe_significance.csv")
        held = rc[rc["scenario"].isin(["no_red_edge", "no_swir"])]
        wins = held[held["verdict"] == "B significantly better"].groupby("A")["scenario"].nunique()
        M["RecipeNetsWin"] = str(int((wins == 2).sum()))
        M["RecipeNets"] = str(rc["A"].nunique())
        M["RecipeScenSigBetter"] = str(int((rc["verdict"] == "B significantly better").sum()))
        M["RecipeScenSigWorse"] = str(int((rc["verdict"] == "B significantly worse").sum()))
        M["RecipeScenTotal"] = str(len(rc))
        M["RecipeMeanDiffPP"] = f"{rc['mean_diff_pp'].mean():+.2f}"

    # RQ4: Bangladesh zero-shot, every model and input size
    if (r / "bangladesh_runs.csv").exists():
        bd = pd.read_csv(r / "bangladesh_runs.csv")
        g = bd.groupby(["model", "resolution"])[["bd_accuracy", "bd_restricted_accuracy", "bd_ece"]].mean() * 100
        M["BDAccMin"], M["BDAccMax"] = f"{g['bd_accuracy'].min():.1f}", f"{g['bd_accuracy'].max():.1f}"
        M["BDRestrictedMin"], M["BDRestrictedMax"] = (f"{g['bd_restricted_accuracy'].min():.1f}",
                                                      f"{g['bd_restricted_accuracy'].max():.1f}")
        M["BDECEMin"], M["BDECEMax"] = f"{g['bd_ece'].min():.1f}", f"{g['bd_ece'].max():.1f}"
        M["BDNumModels"] = str(len(g))
        eu = pd.read_csv(r / "results_summary.csv")
        M["EuroAccMin"] = f"{eu['test_acc_mean'].min() * (100 if eu['test_acc_mean'].max() <= 1 else 1):.1f}"

    # RQ1: unseen locations (64 px)
    sg = pd.read_csv(r / "spatial_generalisation.csv").set_index("model")
    for m, k in [("EfficientNetB0", "Eff"), ("MobileNetV2", "Mob"), ("ResNet18", "ResNet")]:
        M[f"{k}AccBlock"], M[f"{k}AccEast"] = tex(sg.loc[m, "spatial_block"]), tex(sg.loc[m, "east_holdout"])
        M[f"{k}ECEBlock"], M[f"{k}ECEEast"] = f"{sg.loc[m, 'ece_spatial_block']:.2f}", f"{sg.loc[m, 'ece_east_holdout']:.2f}"
    M["PropECERandomLow"] = f"{sg.loc[PROP, 'ece_random']:.2f}"
    M["ECERandomMin"], M["ECERandomMax"] = f"{sg['ece_random'].min():.2f}", f"{sg['ece_random'].max():.2f}"
    shifted = pd.concat([sg["ece_spatial_block"], sg["ece_east_holdout"]])
    M["ECEShiftMin"], M["ECEShiftMax"] = f"{shifted.min():.2f}", f"{shifted.max():.2f}"
    rank_r = sg["random"].str.split(" ").str[0].astype(float).sort_values(ascending=False)
    rank_e = sg["east_holdout"].str.split(" ").str[0].astype(float).sort_values(ascending=False)
    rank_b = sg["spatial_block"].str.split(" ").str[0].astype(float).sort_values(ascending=False)
    M["BestRandomLow"], M["BestEast"], M["BestBlock"] = rank_r.index[0], rank_e.index[0], rank_b.index[0]
    spsig = pd.read_csv(r / "spatial_significance.csv")
    east = spsig[spsig["split"] == "east_holdout"]
    M["NumSigBetterThanPropEast"] = str(int((east["verdict"] == "B significantly worse").sum()))
    blk = spsig[spsig["split"] == "spatial_block"]
    M["NumSigBetterThanPropBlock"] = str(int((blk["verdict"] == "B significantly worse").sum()))

    # RQ3: calibration
    cal = pd.read_csv(r / "calibration.csv").set_index(["split", "model"])
    for sp_, tag in [("spatial_block", "Block"), ("east_holdout", "East")]:
        M[f"PropECETS{tag}"] = f"{cal.loc[(sp_, PROP), 'test_ece_ts']:.2f}"
        M[f"PropAURC{tag}"] = f"{cal.loc[(sp_, PROP), 'test_aurc']:.2f}"
    M["PropAURCRandom"] = f"{cal.loc[('random', PROP), 'test_aurc']:.3f}"

    # Ablation (64 px)
    ab = pd.read_csv(r / "ablation_summary.csv").set_index("variant")
    for v, k in [("full", "Full"), ("no_gcn", "NoGCN"), ("no_mhsa", "NoMHSA"), ("cnn_only", "CNNOnly"),
                 ("no_band_dropout", "NoSD"), ("scratch_stem", "Scratch"), ("no_film", "NoFiLM"),
                 ("no_rescale", "NoRescale"), ("mean_pooling", "MeanPool"), ("no_residual_fusion", "NoFusion")]:
        if v in ab.index:
            M[f"Abl{k}Test"], M[f"Abl{k}Robust"] = tex(ab.loc[v, "test_acc"]), tex(ab.loc[v, "robust_acc"])
            M[f"Abl{k}RobustDelta"] = f"{ab.loc[v, 'robust_delta_pp']:+.2f}"

    # INT8
    q = pd.read_csv(r / "int8_deployment.csv").set_index("model")
    for m, k in [("EfficientNetB0", "Eff"), ("MobileNetV2", "Mob"), ("ResNet18", "ResNet")]:
        if m in q.index:
            M[f"{k}IntEightAcc"] = f"{100 * q.loc[m, 'int8_acc']:.2f}"
            M[f"{k}IntEightDrop"] = f"{q.loc[m, 'acc_drop_pp']:.2f}"
            M[f"{k}IntEightSpeedup"] = f"{q.loc[m, 'speedup']:.2f}"
            M[f"{k}IntEightMB"] = f"{q.loc[m, 'int8_mb']:.1f}"

    # Band-group importance of the final model (accuracy drop on validation when a group is removed)
    bg = pd.read_csv(r / "band_group_importance.csv")
    for key, word in [("Visible", "Vis"), ("Red edge", "RedEdge"), ("NIR", "NIR"), ("SWIR", "SWIR"), ("Atmospheric", "Atm")]:
        row = bg[bg["group"].str.startswith(key)]
        if len(row):
            M[f"BandDrop{word}"] = f"{row['accuracy_drop_pp'].iloc[0]:.2f}"

    out = Path(args.out)
    lines = ["% Extra numbers computed from the pipeline CSVs by tools/paper_extra_numbers.py. Do not edit by hand.",
             "% \\providecommand: a macro already defined in numbers.tex keeps that value."]
    lines += [f"\\providecommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(M)} macros to {out}")


if __name__ == "__main__":
    main()
