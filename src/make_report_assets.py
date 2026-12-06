"""Figures for the Sprint 1-4 report: methodology flowchart, validation and held-out result plots."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import config as C, plot_style as PS

FIG = C.FIGURES / "report"
VAL = C.RESULTS / "validation"
TEST = C.RESULTS / "test"
S4 = C.RESULTS / "sprint4"
FAMILY_ORDER = ["SARIMA/SARIMAX", "Linear Regression", "Polynomial LR", "Random Forest", "XGBoost"]
SET_ORDER = ["A", "B", "C", "D"]
XGB = C.xgb_label()
DISPLAY = {"XGBoost": XGB}


def flowchart():
    PS.apply_thesis()
    fig, ax = PS.plt.subplots(figsize=(11.5, 4.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")
    columns = [
        (2, 16, "1  Sources", ["ENTSO-E NL load (UTC)", "HARMONIE reforecast", "KNMI De Bilt obs", "OPSD (time-base check)"], PS.GREY),
        (21, 16, "2  Corrected table", ["UTC \u2192 local clock", "Audits: time base,\ntarget break, HARMONIE", "1,070 full days", "Sets A/B/C/D, lags, origin"], PS.BLUE),
        (40, 19, "3  Development\n(pre-test folds only)", ["Naive, LR, Polynomial LR", f"RF, {XGB} (tuned on D)", "SARIMA/SARIMAX (CSS)", "5 seeds for RF and XGBoost"], PS.AQUA),
        (62, 16, "4  Freeze", ["Selection by mean-fold\nMAE (ties: RMSE)", "Hyperparameters, orders", "Hash manifest of data\nand protocol"], PS.YELLOW),
        (81, 17, "5  Held-out year", ["Refit on 713 days", "357 days, once", "Full year +\npre/post 1 Apr 2023", "Paired effects, CIs"], PS.ORANGE),
    ]
    for x, w, title, lines, color in columns:
        ax.add_patch(FancyBboxPatch((x, 9), w, 25, boxstyle="round,pad=0.25,rounding_size=1.2", fc=color + "1f", ec=color, lw=1.3))
        ax.text(x + w / 2, 31.2, title, ha="center", va="top", fontsize=8.5, fontweight="bold", color=PS.INK)
        ax.text(x + w / 2, 25.0, "\n\n".join(lines), ha="center", va="top", fontsize=7.4, color=PS.INK, linespacing=1.15)
    for x_end, x_start in ((18.8, 20.8), (37.8, 39.8), (59.8, 61.8), (78.8, 80.8)):
        ax.add_patch(FancyArrowPatch((x_end, 21.5), (x_start, 21.5), arrowstyle="-|>", mutation_scale=13, lw=1.3, color=PS.MUTED))
    ax.text(50, 4.6, "RQ1 model comparison and RQ2 weather value are answered at steps 3 and 5; RQ3 (feature attribution) and RQ4 (error analysis) use the frozen models from step 5.", ha="center", fontsize=8, color=PS.MUTED)
    ax.text(50, 1.3, "Held-out data are not used to fit or choose anything before step 5; preprocessing is refit inside every training window.", ha="center", fontsize=8, color=PS.MUTED)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "methodology_flowchart.png")
    PS.plt.close(fig)


def _model_label(row):
    return DISPLAY.get(row["family"], row["family"])


def validation_figures():
    PS.apply_thesis()
    FIG.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(VAL / "model_summary.csv")
    s = s[~s["info_set"].astype(str).str.contains("mean")]
    fam = s[s["family"].isin(FAMILY_ORDER)]
    # Figure: mean-fold validation MAE by family and set
    fig, ax = PS.plt.subplots(figsize=(PS.W, 3.0))
    width = 0.2
    x = np.arange(len(FAMILY_ORDER))
    naive = s[s["family"] == "Weekly naive"]["mean_fold_mae_mw"].iloc[0]
    for k, info in enumerate(SET_ORDER):
        vals = []
        errs = []
        for family in FAMILY_ORDER:
            g = fam[(fam["family"] == family) & (fam["info_set"] == info)]
            vals.append(g["mean_fold_mae_mw"].iloc[0] if len(g) else np.nan)
            errs.append(g["sd_fold_mae_mw"].iloc[0] if len(g) else np.nan)
        ax.bar(x + (k - 1.5) * width, vals, width, yerr=errs, color=PS.SET_COLOR[info], label=f"Set {info}", capsize=2, error_kw=dict(lw=0.7, ecolor=PS.MUTED))
    ax.axhline(naive, color=PS.GREY, lw=1.1, ls="--")
    ax.text(len(FAMILY_ORDER) - 0.42, naive + 10, "Weekly naive", fontsize=8, color=PS.MUTED, ha="right")
    ax.set_xticks(x, [DISPLAY.get(f, f) for f in FAMILY_ORDER])
    ax.set_ylabel("Mean-fold validation MAE (MW)")
    ax.set_ylim(0, max(naive, fam["mean_fold_mae_mw"].max()) * 1.32)
    ax.legend(ncol=4, loc="upper center")
    fig.tight_layout()
    fig.savefig(FIG / "validation_mae_by_family.png")
    PS.plt.close(fig)

    # Figure: fold-level curves of the best per family at set D + naive
    wide = s.set_index("model")
    picks = [("Weekly naive", PS.GREY, "Weekly naive"), ("SARIMAX D", PS.VIOLET, "SARIMAX D"), ("Linear Regression D", PS.BLUE, "LR D"), ("Polynomial LR D", PS.AQUA, "Polynomial LR D"), ("Random Forest D", PS.GREEN, "RF D"), ("XGBoost D", PS.ORANGE, f"{XGB} D")]
    fig, ax = PS.plt.subplots(figsize=(7.5, 3.5))
    for name, color, label in picks:
        ax.plot(range(1, 5), wide.loc[name, [f"mae_Fold {i}" for i in range(1, 5)]].astype(float).values, marker="o", color=color, label=label)
    ax.set_xticks([1, 2, 3, 4], ["Fold 1\nOct-Dec 2021", "Fold 2\nJan-Mar 2022", "Fold 3\nApr-Jun 2022", "Fold 4\nJul-Sep 2022"])
    ax.set_ylabel("Validation MAE (MW)")
    ax.set_title("Stability across chronological folds, set D")
    ax.legend(ncol=2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "validation_by_fold.png")
    PS.plt.close(fig)

    # Figure: RQ2 contrasts forest
    c = pd.read_csv(VAL / "pairwise_contrasts.csv")
    _forest([("Validation folds", c[c["kind"] == "RQ2 info set"])], FIG / "rq2_validation_forest.png")

    # Figure: tuning
    t = pd.read_csv(S4 / "tuning_summary.csv")
    fig, axes = PS.plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, family, color in zip(axes, ["XGBoost", "Random Forest"], [PS.ORANGE, PS.GREEN]):
        g = t[t["family"] == family].sort_values("mean_fold_mae_mw")
        ax.barh(g["config"], g["mean_fold_mae_mw"], xerr=g["sd_fold_mae_mw"], color=[color if v else color + "66" for v in g["selected"]], error_kw=dict(lw=0.7, ecolor=PS.MUTED), height=0.65)
        ax.invert_yaxis()
        ax.set_title(f"{DISPLAY.get(family, family)} candidates, set D" if family == "XGBoost" else f"{family} candidates, set D")
        ax.set_xlabel("Mean-fold validation MAE (MW), whisker: fold SD")
        ax.tick_params(axis="y", labelsize=7)
        ax.set_xlim(0, g["mean_fold_mae_mw"].max() + g["sd_fold_mae_mw"].max() + 30)
    fig.tight_layout()
    fig.savefig(FIG / "tuning.png")
    PS.plt.close(fig)


def _forest(rows, path, height=4.3):
    """Paired daily MAE gain of each step in weather information, one panel per step and family positions fixed across panels.
    `rows` is a list of (label, table); with two tables the first is drawn open and blue, the second filled and orange."""
    pair_order = ["A \u2192 B", "A \u2192 C", "B \u2192 C", "C \u2192 D"]
    pair_title = {"A \u2192 B": "A \u2192 B: + observed temperature", "A \u2192 C": "A \u2192 C: + temperature forecast",
                  "B \u2192 C": "B \u2192 C: observation \u2192 forecast", "C \u2192 D": "C \u2192 D: + humidity and radiation"}
    fam_pos = {f: len(FAMILY_ORDER) - 1 - i for i, f in enumerate(FAMILY_ORDER)}
    fig, axes = PS.plt.subplots(2, 2, figsize=(PS.W, height), sharey=True, sharex=True)
    styles = [dict(offset=0.0, color=PS.BLUE, mfc=PS.BLUE)] if len(rows) == 1 else [dict(offset=0.16, color=PS.BLUE, mfc="white"), dict(offset=-0.16, color=PS.ORANGE, mfc=PS.ORANGE)]
    for (row_label, table), st in zip(rows, styles):
        t = table.copy()
        t["pair"] = t["reference"].str.split().str[-1] + " \u2192 " + t["candidate"].str.split().str[-1]
        for ax, pair in zip(axes.flat, pair_order):
            g = t[t["pair"] == pair]
            y = g["contrast_family"].map(fam_pos).to_numpy() + st["offset"]
            ax.errorbar(g["mean_diff_mw"], y, xerr=[g["mean_diff_mw"] - g["ci95_low_mw"], g["ci95_high_mw"] - g["mean_diff_mw"]], fmt="o", color=st["color"],
                        mfc=st["mfc"], mec=st["color"], ms=4, lw=1.1, capsize=2, label=row_label if pair == pair_order[0] else None)
    for ax, pair in zip(axes.flat, pair_order):
        ax.axvline(0, color=PS.MUTED, lw=0.9)
        ax.set_title(pair_title[pair], loc="left")
        ax.set_yticks(list(fam_pos.values()), [DISPLAY.get(f, f) for f in fam_pos])
        ax.set_ylim(-0.6, len(FAMILY_ORDER) - 0.4)
    fig.supxlabel("Gain of the richer information set (MW); positive: the richer set is better", fontsize=8.5)
    if len(rows) > 1:
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(rows))
    fig.tight_layout()
    fig.savefig(path)
    PS.plt.close(fig)


def test_figures():
    PS.apply_thesis()
    FIG.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(TEST / "test_scores.csv")
    primary = s[~s["model"].str.contains("B-mean")]
    # Dot chart: full year, pre and post break by model
    full = primary[primary["period"] == "full held-out year"].sort_values("mae_mw")
    periods = {"Full held-out year": "full held-out year", "Before 1 April 2023": "pre-break (Oct 2022-Mar 2023)", "From 1 April 2023": "post-break (Apr-Sep 2023)"}
    colors = {"Full held-out year": PS.INK, "Before 1 April 2023": PS.BLUE, "From 1 April 2023": PS.ORANGE}
    fig, ax = PS.plt.subplots(figsize=(PS.W, 4.9))
    models = full["model"].tolist()
    y = np.arange(len(models))[::-1]
    for name, period in periods.items():
        g = primary[primary["period"] == period].set_index("model").reindex(models)
        ax.plot(g["mae_mw"], y, "o", color=colors[name], label=name, ms=4 if name.startswith("Full") else 4.5, mfc="white" if name.startswith("Full") else colors[name])
    ax.set_yticks(y, [m.replace("XGBoost", XGB) for m in models], fontsize=7.5)
    ax.set_xlabel("MAE on the held-out year (MW)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "test_mae_by_period.png")
    PS.plt.close(fig)
    # Quarterly MAE for selected models
    picks = [("Weekly naive", PS.GREY), ("SARIMA A", PS.VIOLET), ("Linear Regression D", PS.BLUE), ("Polynomial LR D", PS.AQUA), ("Random Forest D", PS.GREEN), ("XGBoost C", PS.ORANGE), ("XGBoost D", PS.RED)]
    fig, ax = PS.plt.subplots(figsize=(8.2, 3.5))
    quarters = sorted(s[s["period"].str.startswith("quarter")]["period"].unique())
    for name, color in picks:
        g = s[(s["model"] == name) & (s["period"].str.startswith("quarter"))].set_index("period").reindex(quarters)
        ax.plot([q.replace("quarter ", "") for q in quarters], g["mae_mw"], marker="o", color=color, label=name.replace("XGBoost", XGB))
    ax.set_ylabel("MAE (MW)")
    ax.set_title("Held-out year by quarter (the target break falls at the start of 2023Q2)")
    ax.legend(ncol=2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "test_by_quarter.png")
    PS.plt.close(fig)
    # RQ2 forest on full held-out year + post/pre periods
    c = pd.read_csv(TEST / "test_pairwise_contrasts.csv")
    rq2 = c[c["kind"] == "RQ2 info set"]
    _forest([("All 357 days", rq2[rq2["period"] == "full held-out year"])], FIG / "rq2_test_forest_full.png")
    _forest([("Before 1 April 2023", rq2[rq2["period"].str.startswith("pre-break")]), ("From 1 April 2023", rq2[rq2["period"].str.startswith("post-break")])], FIG / "rq2_test_forest_pre_post.png", height=4.5)


def main(which="all"):
    if which in ("all", "flow"):
        flowchart()
    if which in ("all", "validation"):
        validation_figures()
    if which in ("all", "test"):
        test_figures()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
