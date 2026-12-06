"""Consolidated evaluation tables: validation summary, RQ1/RQ2 paired contrasts, selection."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from .inference import paired_summary, holm_adjust

VAL = C.RESULTS / "validation"
S4 = C.RESULTS / "sprint4"
FOLD_NAMES = [f["fold"] for f in C.FOLDS]
FOLD_SIZES = [(f["n_train_days"] * 24, f["n_valid_days"] * 24) for f in C.FOLDS]
RQ2_CONTRASTS = [("A", "B"), ("A", "C"), ("B", "C"), ("C", "D")]
FAMILIES = ["Linear Regression", "Polynomial LR", "Random Forest", "XGBoost", "SARIMA/SARIMAX"]


def _model_name(family: str, info: str) -> str:
    if family == "SARIMA/SARIMAX":
        return "SARIMA A" if info == "A" else f"SARIMAX {info}"
    return f"{family} {info}"


def daily_loss_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Daily MAE per model, with stochastic models averaged over seeds. Index (fold, local_date)."""
    y = pred[C.TARGET].to_numpy()
    index = pred[["fold", "local_date"]].copy()
    series = {}
    meta = {"fold", "local_date", "hour", "target_time_utc", C.TARGET}
    for col in pred.columns:
        if col in meta:
            continue
        model, _, _seed = col.partition("|")
        ae = np.abs(pred[col].to_numpy() - y)
        daily = pd.Series(ae, index=pd.MultiIndex.from_frame(index)).groupby(level=[0, 1]).mean()
        series.setdefault(model, []).append(daily)
    return pd.DataFrame({m: pd.concat(s, axis=1).mean(axis=1) for m, s in series.items()}).sort_index()


def contrasts_table(daily: pd.DataFrame, by_fold: bool) -> pd.DataFrame:
    rows = []
    names = daily.columns
    for family in FAMILIES:
        for ref_i, cand_i in RQ2_CONTRASTS:
            ref, cand = _model_name(family, ref_i), _model_name(family, cand_i)
            if ref not in names or cand not in names:
                continue
            diff = daily[ref] - daily[cand]
            if by_fold:
                groups = {f: diff.xs(f, level=0).to_numpy() for f in FOLD_NAMES}
                fold_means = {f: float(v.mean()) for f, v in groups.items()}
                row = paired_summary(groups, fold_means=fold_means, fold_sizes=FOLD_SIZES)
            else:
                row = paired_summary({"test": diff.to_numpy()})
            ref_mae = float(daily[ref].groupby(level=0).mean().mean())
            rows.append(dict(contrast_family=family, kind="RQ2 info set", reference=ref, candidate=cand, ref_mean_mae_mw=ref_mae, cand_mean_mae_mw=float(daily[cand].groupby(level=0).mean().mean()), relative_improvement_pct=100 * row["mean_diff_mw"] / ref_mae, **row))
    # RQ1: families within a common information set, each against Linear Regression; and everything vs the naive benchmark.
    for info in ("A", "B", "C", "D"):
        ref = _model_name("Linear Regression", info)
        for family in ("Polynomial LR", "Random Forest", "XGBoost", "SARIMA/SARIMAX"):
            cand = _model_name(family, info)
            if ref in names and cand in names:
                diff = daily[ref] - daily[cand]
                groups = {f: diff.xs(f, level=0).to_numpy() for f in FOLD_NAMES} if by_fold else {"test": diff.to_numpy()}
                fold_means = {f: float(v.mean()) for f, v in groups.items()} if by_fold else None
                row = paired_summary(groups, fold_means=fold_means, fold_sizes=FOLD_SIZES if by_fold else None)
                rows.append(dict(contrast_family=f"family comparison, set {info}", kind="RQ1 model family", reference=ref, candidate=cand, ref_mean_mae_mw=float(daily[ref].groupby(level=0).mean().mean()), cand_mean_mae_mw=float(daily[cand].groupby(level=0).mean().mean()), relative_improvement_pct=100 * row["mean_diff_mw"] / float(daily[ref].groupby(level=0).mean().mean()), **row))
        for family in FAMILIES:
            cand = _model_name(family, info)
            if cand in names and "Weekly naive" in names:
                diff = daily["Weekly naive"] - daily[cand]
                groups = {f: diff.xs(f, level=0).to_numpy() for f in FOLD_NAMES} if by_fold else {"test": diff.to_numpy()}
                fold_means = {f: float(v.mean()) for f, v in groups.items()} if by_fold else None
                row = paired_summary(groups, fold_means=fold_means, fold_sizes=FOLD_SIZES if by_fold else None)
                rows.append(dict(contrast_family="vs weekly naive", kind="RQ1 benchmark", reference="Weekly naive", candidate=cand, ref_mean_mae_mw=float(daily["Weekly naive"].groupby(level=0).mean().mean()), cand_mean_mae_mw=float(daily[cand].groupby(level=0).mean().mean()), relative_improvement_pct=100 * row["mean_diff_mw"] / float(daily["Weekly naive"].groupby(level=0).mean().mean()), **row))
    out = pd.DataFrame(rows)
    out["dm_p_holm"] = np.nan
    for kind, group in out.groupby("kind").groups.items():
        out.loc[group, "dm_p_holm"] = holm_adjust(out.loc[group, "dm_p"].to_numpy())
    if "fold_corrected_t_p" in out.columns:
        out["fold_corrected_t_p_holm"] = np.nan
        for kind, group in out.groupby("kind").groups.items():
            out.loc[group, "fold_corrected_t_p_holm"] = holm_adjust(out.loc[group, "fold_corrected_t_p"].to_numpy())
    return out


def validation_summary(metrics: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    val = metrics[metrics["split"] == "validation"].copy()
    # Stochastic models: average per seed within fold first, then across folds; report within-fold seed SD.
    agg_cols = ["family", "info_set", "model", "fold"]
    fold_level = val.groupby(agg_cols, dropna=False, as_index=False).agg(mae_mw=("mae_mw", "mean"), rmse_mw=("rmse_mw", "mean"), mape_pct=("mape_pct", "mean"), bias_mw=("bias_mw", "mean"), seed_sd_mae_mw=("mae_mw", "std"))
    train = metrics[metrics["split"] == "training"].groupby(agg_cols, dropna=False, as_index=False).agg(train_mae_mw=("mae_mw", "mean"))
    fold_level = fold_level.merge(train, on=agg_cols, how="left", validate="one_to_one")
    summary = fold_level.groupby(["family", "info_set", "model"], dropna=False, as_index=False).agg(
        mean_fold_mae_mw=("mae_mw", "mean"), sd_fold_mae_mw=("mae_mw", "std"), mean_fold_rmse_mw=("rmse_mw", "mean"), mean_fold_mape_pct=("mape_pct", "mean"), mean_fold_bias_mw=("bias_mw", "mean"),
        mean_within_fold_seed_sd_mw=("seed_sd_mae_mw", "mean"), mean_fold_train_mae_mw=("train_mae_mw", "mean"))
    summary["gap_val_minus_train_mw"] = summary["mean_fold_mae_mw"] - summary["mean_fold_train_mae_mw"]
    wide = fold_level.pivot_table(index="model", columns="fold", values="mae_mw")[FOLD_NAMES].add_prefix("mae_").reset_index()
    summary = summary.merge(wide, on="model", validate="one_to_one").sort_values("mean_fold_mae_mw").reset_index(drop=True)
    summary["rank_overall"] = np.arange(1, len(summary) + 1)
    return summary


def select_and_freeze(summary: pd.DataFrame) -> dict:
    primary = summary[~summary["info_set"].astype(str).str.contains("mean")]
    primary = primary[primary["family"] != "Weekly naive"]
    best = primary.iloc[0]
    by_family = primary.groupby("family")["model"].first().to_dict()
    selection = {
        "rule": "Lowest unweighted mean of the four expanding-window validation-fold MAEs (MW) across the frozen portfolio; sensitivity variants (B-mean) excluded.",
        "validation_winner_model": best["model"],
        "validation_winner_family": best["family"],
        "validation_winner_info_set": str(best["info_set"]),
        "validation_winner_mean_fold_mae_mw": float(best["mean_fold_mae_mw"]),
        "best_within_family": by_family,
        "held_out_year_used_for_selection": False,
    }
    (VAL / "selection.json").write_text(json.dumps(selection, indent=2))
    return selection


def main():
    ml = pd.read_csv(VAL / "ml_fold_metrics.csv")
    sar = pd.read_csv(VAL / "sarima_fold_metrics.csv")
    metrics = pd.concat([ml, sar], ignore_index=True)
    pred = pd.read_csv(VAL / "ml_predictions.csv")
    sar_pred = pd.read_csv(VAL / "sarima_predictions.csv")
    pred = pred.merge(sar_pred.drop(columns=[C.TARGET, "target_time_utc"]), on=["fold", "local_date", "hour"], validate="one_to_one")
    assert len(pred) == 357 * 24
    metrics.to_csv(VAL / "fold_metrics_all.csv", index=False, float_format="%.4f")
    summary = validation_summary(metrics[metrics["split"].isin(["training", "validation"])], pred)
    summary.to_csv(VAL / "model_summary.csv", index=False, float_format="%.3f")
    daily = daily_loss_table(pred)
    daily.to_csv(VAL / "daily_losses.csv", float_format="%.3f")
    contrasts = contrasts_table(daily, by_fold=True)
    contrasts.to_csv(VAL / "pairwise_contrasts.csv", index=False, float_format="%.4f")
    selection = select_and_freeze(summary)
    print(summary[["rank_overall", "model", "mean_fold_mae_mw", "sd_fold_mae_mw", "mean_fold_rmse_mw", "gap_val_minus_train_mw", "mean_within_fold_seed_sd_mw"]].round(2).to_string(index=False))
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
