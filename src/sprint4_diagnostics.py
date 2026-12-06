"""Descriptive diagnostics after the one-time held-out scoring. Nothing here is used to choose or change a model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import data_utils as D

TEST = C.RESULTS / "test"
VAL = C.RESULTS / "validation"
BREAK = pd.Timestamp("2023-04-01")


def main():
    df = D.load_model_ready()
    pre = df[df["date"] < C.TEST_START]
    test = df[df["date"] >= C.TEST_START]
    sub = {"pre-test (713 days)": pre, "held-out year": test, "held-out, pre-break": test[test["date"] < BREAK], "held-out, post-break": test[test["date"] >= BREAK]}
    variables = ["demand_mw", "demand_lag_7d", "temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2"]
    rows = []
    for name, frame in sub.items():
        for v in variables:
            rows.append(dict(period=name, variable=v, mean=float(frame[v].mean()), sd=float(frame[v].std())))
        for v in variables[2:]:
            rows.append(dict(period=name, variable=f"corr({v}, demand)", mean=float(frame[v].corr(frame["demand_mw"])), sd=np.nan))
            rows.append(dict(period=name, variable=f"corr({v}, demand - lag 7d)", mean=float(frame[v].corr(frame["demand_mw"] - frame["demand_lag_7d"])), sd=np.nan))
    pd.DataFrame(rows).to_csv(TEST / "feature_shift_and_correlations.csv", index=False, float_format="%.4f")

    # Hourly and daypart errors for the reference comparison (XGBoost C vs D, RF C vs D, LR C vs D)
    pred = pd.read_csv(TEST / "test_predictions.csv")
    y = pred[C.TARGET].to_numpy()
    groups: dict[str, list[str]] = {}
    for col in pred.columns:
        if col not in {"fold", "local_date", "hour", "target_time_utc", C.TARGET}:
            groups.setdefault(col.partition("|")[0], []).append(col)
    wanted = ["Weekly naive", "Linear Regression C", "Linear Regression D", "Polynomial LR D", "Random Forest C", "Random Forest D", "XGBoost A", "XGBoost C", "XGBoost D", "SARIMA A", "SARIMAX C", "SARIMAX D"]
    wanted = [m for m in wanted if m in groups]
    records = []
    pred_dates = pd.to_datetime(pred["local_date"])
    masks = {"all": np.ones(len(pred), dtype=bool), "pre-break": (pred_dates < BREAK).to_numpy(), "post-break": (pred_dates >= BREAK).to_numpy()}
    for model in wanted:
        ae = np.mean([np.abs(pred[c].to_numpy() - y) for c in groups[model]], axis=0)
        err = np.mean([pred[c].to_numpy() - y for c in groups[model]], axis=0)
        for period, mask in masks.items():
            for hour in range(24):
                m = mask & (pred["hour"].to_numpy() == hour)
                records.append(dict(model=model, period=period, hour=hour, mae_mw=float(ae[m].mean()), bias_mw=float(err[m].mean())))
    pd.DataFrame(records).to_csv(TEST / "hourly_error_profile.csv", index=False, float_format="%.2f")

    # Generalization gaps: validation mean-fold MAE and training MAE for each model
    summary = pd.read_csv(VAL / "model_summary.csv")[["model", "family", "info_set", "mean_fold_mae_mw", "mean_fold_rmse_mw", "mean_fold_train_mae_mw"]]
    scores = pd.read_csv(TEST / "test_scores.csv")
    full = scores[scores["period"] == "full held-out year"].rename(columns={"mae_mw": "test_mae_mw", "rmse_mw": "test_rmse_mw", "mape_pct": "test_mape_pct", "bias_mw": "test_bias_mw"})
    gap = summary.merge(full[["model", "test_mae_mw", "test_rmse_mw", "test_mape_pct", "test_bias_mw", "seed_sd_mae_mw", "train_mae_mw"]], on="model", how="right")
    for period, name in (("pre-break (Oct 2022-Mar 2023)", "test_pre_break_mae_mw"), ("post-break (Apr-Sep 2023)", "test_post_break_mae_mw")):
        gap = gap.merge(scores[scores["period"] == period][["model", "mae_mw"]].rename(columns={"mae_mw": name}), on="model", how="left")
    gap["validation_to_test_change_mw"] = gap["test_mae_mw"] - gap["mean_fold_mae_mw"]
    gap["pre_break_minus_validation_mw"] = gap["test_pre_break_mae_mw"] - gap["mean_fold_mae_mw"]
    gap = gap.sort_values("test_mae_mw")
    gap.to_csv(TEST / "validation_vs_test.csv", index=False, float_format="%.3f")
    print(gap[["model", "mean_fold_mae_mw", "test_mae_mw", "test_pre_break_mae_mw", "test_post_break_mae_mw"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
