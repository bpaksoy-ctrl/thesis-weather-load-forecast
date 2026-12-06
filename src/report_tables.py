"""Print report-ready markdown tables from the stored results (so that no number is typed by hand)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import config as C

VAL = C.RESULTS / "validation"
TEST = C.RESULTS / "test"
S4 = C.RESULTS / "sprint4"
EXP = C.RESULTS / "sprint3_exploratory"
FOLDS = ["Fold 1", "Fold 2", "Fold 3", "Fold 4"]


def fmt(v, d=1, plus=False):
    if pd.isna(v):
        return ""
    s = f"{v:,.{d}f}"
    return ("+" + s) if plus and v > 0 else s


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def label(model):
    return model.replace("XGBoost", C.xgb_label())


def table_validation_overview():
    s = pd.read_csv(VAL / "model_summary.csv")
    p = s[~s["info_set"].astype(str).str.contains("mean")]
    rows = []
    for _, r in p.iterrows():
        rows.append([int(r["rank_overall"]), label(r["model"]), fmt(r["mean_fold_mae_mw"]), fmt(r["sd_fold_mae_mw"]), fmt(r["mean_fold_rmse_mw"]), fmt(r["mean_fold_mape_pct"], 2), fmt(r["mean_within_fold_seed_sd_mw"], 2), fmt(r["mean_fold_train_mae_mw"]), fmt(r["gap_val_minus_train_mw"], 1, True)] + [fmt(r[f"mae_{f}"]) for f in FOLDS])
    print(md_table(["Rank", "Model", "Mean-fold MAE", "Fold SD", "Mean-fold RMSE", "MAPE %", "Seed SD", "Train MAE", "Val minus train", "Fold 1", "Fold 2", "Fold 3", "Fold 4"], rows))


def table_bmean():
    s = pd.read_csv(VAL / "model_summary.csv")
    rows = []
    for fam, a, b in [("Linear Regression", "Linear Regression B", "Linear Regression B-mean"), ("Polynomial LR", "Polynomial LR B", "Polynomial LR B-mean"), ("Random Forest", "Random Forest B", "Random Forest B-mean"), (C.xgb_label(), "XGBoost B", "XGBoost B-mean"), ("SARIMAX", "SARIMAX B", "SARIMAX B-mean")]:
        ra = s[s["model"] == a]["mean_fold_mae_mw"].iloc[0]
        rb = s[s["model"] == b]["mean_fold_mae_mw"].iloc[0]
        rows.append([fam, fmt(ra), fmt(rb), fmt(rb - ra, 1, True)])
    print(md_table(["Family", "B (mean/min/max)", "B-mean only", "Change (MW)"], rows))


def contrast_rows(c, kinds):
    rows = []
    for _, r in c.iterrows():
        rows.append([r["contrast_family"], f"{label(r['reference']).split(' ')[-1] if r['kind']=='RQ2 info set' else label(r['reference'])} → {label(r['candidate']).split(' ')[-1] if r['kind']=='RQ2 info set' else label(r['candidate'])}", fmt(r["ref_mean_mae_mw"]), fmt(r["cand_mean_mae_mw"]), fmt(r["mean_diff_mw"], 1, True), fmt(r["relative_improvement_pct"], 1, True), f"[{fmt(r['ci95_low_mw'],1,True)}, {fmt(r['ci95_high_mw'],1,True)}]", fmt(r["win_rate_candidate_pct"], 0), fmt(r["cohens_dz"], 2), fmt(r["dm_p_holm"], 3)])
    return rows


def table_contrasts(path, kinds, period=None, title=""):
    c = pd.read_csv(path)
    if period is not None:
        c = c[c["period"] == period]
    c = c[c["kind"].isin(kinds)]
    print(md_table(["Family", "Contrast", "Reference MAE", "Candidate MAE", "Gain (MW)", "Gain %", "95% CI (7-day block)", "Days candidate better %", "Cohen's dz", "DM p (Holm)"], contrast_rows(c, kinds)))


def table_test():
    gap = pd.read_csv(TEST / "validation_vs_test.csv")
    rows = []
    for _, r in gap.iterrows():
        if "mean" in str(r["model"]):
            continue
        rows.append([label(r["model"]), fmt(r["mean_fold_mae_mw"]), fmt(r["test_mae_mw"]), fmt(r["test_rmse_mw"]), fmt(r["test_mape_pct"], 2), fmt(r["test_bias_mw"], 0, True), fmt(r["test_pre_break_mae_mw"]), fmt(r["test_post_break_mae_mw"]), fmt(r["train_mae_mw"]), fmt(r["seed_sd_mae_mw"], 1)])
    print(md_table(["Model", "Validation mean-fold MAE", "Held-out MAE", "Held-out RMSE", "MAPE %", "Bias", "Pre-break MAE", "Post-break MAE", "Train MAE (713 days)", "Seed SD"], rows))


def table_tuning():
    t = pd.read_csv(S4 / "tuning_summary.csv")
    rows = []
    for _, r in t.iterrows():
        rows.append([label(r["family"]), r["config"], fmt(r["mean_fold_mae_mw"]), fmt(r["sd_fold_mae_mw"]), fmt(r["mean_fold_rmse_mw"]), fmt(r["mean_fold_train_mae_mw"]), fmt(r["gap_mw"], 1, True), "Selected" if r["selected"] else ""])
    print(md_table(["Family", "Configuration", "Mean-fold MAE", "Fold SD", "Mean-fold RMSE", "Train MAE", "Val minus train", ""], rows))
    s = pd.read_csv(S4 / "sarima_candidates_summary.csv")
    rows = [[r["candidate"], r["order"], fmt(r["mean_fold_mae_mw"]), fmt(r["sd_fold_mae_mw"]), fmt(r["mean_fold_rmse_mw"]), fmt(r["mean_aic"], 0), "Selected" if i == 0 else ""] for i, (_, r) in enumerate(s.iterrows())]
    print(); print(md_table(["Candidate", "Order", "Mean-fold MAE", "Fold SD", "Mean-fold RMSE", "Mean AIC", ""], rows))


def table_exploratory():
    e = pd.read_csv(EXP / "exploratory_fold_metrics.csv")
    a = e[e["kind"] == "ablation"].groupby(["family", "variant"], as_index=False)["mae_mw"].mean().pivot(index="family", columns="variant", values="mae_mw")[["C", "C+RH", "C+Solar", "D"]]
    rows = [[label(i)] + [fmt(v) for v in a.loc[i]] for i in a.index]
    print(md_table(["Family", "C (temperature)", "C + humidity", "C + solar", "D (all)"], rows))
    h = e[e["kind"] == "holiday_mean"].groupby(["family", "variant"], as_index=False)["mae_mw"].mean().pivot(index="family", columns="variant", values="mae_mw")
    rows = [[label(i), fmt(h.loc[i, "D"]), fmt(h.loc[i, "D + holiday"]), fmt(h.loc[i, "D"] - h.loc[i, "D + holiday"], 1, True)] for i in h.index]
    print(); print(md_table(["Family", "D", "D + holiday indicator", "Gain (MW)"], rows))
    sub = e[e["kind"] == "holiday_subgroup"]
    if len(sub):
        s2 = sub.groupby(["family", "variant"], as_index=False).apply(lambda g: pd.Series({"mae": np.average(g["mae_mw"], weights=g["n_hours"]), "days": g["n_days"].sum()}), include_groups=False)
        rows = [[label(r["family"]), r["variant"], fmt(r["mae"]), int(r["days"])] for _, r in s2.iterrows()]
        print(); print(md_table(["Family", "Variant and day group", "Weighted MAE", "Validation days"], rows))


OLD = C.ROOT / "data" / "reference"


def table_old_vs_new():
    """Earlier (misaligned data) numbers against the corrected re-analysis."""
    old_val = pd.read_csv(OLD / "old_validation_summary.csv").set_index("model")["mean_fold_mae_mw"]
    old_test = pd.read_csv(OLD / "old_test_scores.csv").set_index("model")["mae_mw"]
    new_val = pd.read_csv(VAL / "model_summary.csv").set_index("model")["mean_fold_mae_mw"]
    s = pd.read_csv(TEST / "test_scores.csv")
    new_test = s[s["period"] == "full held-out year"].set_index("model")["mae_mw"]
    new_pre = s[s["period"].str.startswith("pre-break")].set_index("model")["mae_mw"]
    rows = []
    mapping = {"Weekly naive": ("Weekly seasonal naive", "Weekly seasonal naive"), "Linear Regression A": ("Linear Regression A", "Linear Regression A"), "Linear Regression D": ("Linear Regression D", "Linear Regression D"), "Polynomial LR D": ("Polynomial LR D", "Polynomial LR D"), "XGBoost A": ("XGBoost A", "XGBoost A [refined]"), "XGBoost C": ("XGBoost C", "XGBoost C [refined]"), "XGBoost D": ("XGBoost D", "XGBoost D [refined]")}
    for new_name, (old_v, old_t) in mapping.items():
        rows.append([label(new_name), fmt(old_val.get(old_v, np.nan)), fmt(new_val.get(new_name, np.nan)), fmt(old_test.get(old_t, np.nan)), fmt(new_test.get(new_name, np.nan)), fmt(new_pre.get(new_name, np.nan))])
    print(md_table(["Model", "Old validation", "Corrected validation", "Old held-out", "Corrected held-out", "Corrected pre-break"], rows))


def main() -> None:
    """Usage: python -m src.report_tables validation|bmean|rq2val|rq1val|rq2test PERIOD|rq1test PERIOD|test|tuning|exploratory|oldnew"""
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    tables = {
        "validation": table_validation_overview,
        "bmean": table_bmean,
        "rq2val": lambda: table_contrasts(VAL / "pairwise_contrasts.csv", ["RQ2 info set"]),
        "rq1val": lambda: table_contrasts(VAL / "pairwise_contrasts.csv", ["RQ1 model family", "RQ1 benchmark"]),
        "rq2test": lambda: table_contrasts(TEST / "test_pairwise_contrasts.csv", ["RQ2 info set"], period=sys.argv[2]),
        "rq1test": lambda: table_contrasts(TEST / "test_pairwise_contrasts.csv", ["RQ1 model family"], period=sys.argv[2]),
        "test": table_test,
        "tuning": table_tuning,
        "exploratory": table_exploratory,
        "oldnew": table_old_vs_new,
    }
    if which not in tables:
        raise SystemExit(main.__doc__)
    tables[which]()


if __name__ == "__main__":
    main()
