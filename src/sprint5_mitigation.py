"""Sprint 5: mitigation and re-evaluation (Lecture 4: identify, evaluate, mitigate, re-evaluate).

Two simple mitigations for the systematic errors found in Sprint 5. Neither changes the frozen selection or the frozen held-out scores.
M1  In-processing: add a pre-known Dutch public-holiday indicator to the frozen XGBoost D and Polynomial LR D configurations.
M2  Post-processing: subtract a rolling same-hour mean error. Only errors of days up to D-2 are used, which are known at the D-1 06:00 UTC origin.
    The window length and shrinkage are chosen on validation folds 2 to 4 only, then applied unchanged to the held-out year.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from . import data_utils as D
from . import models as M
from . import sprint5_common as S
from .run_validation import _frozen_params

OUT = C.RESULTS / "sprint5"
WINDOWS = (7, 14, 28, 56)
SHRINK = (0.5, 1.0)
MODELS = ("XGBoost D", "Random Forest D", "Polynomial LR D", "Linear Regression D", "XGBoost C", "SARIMAX D")
GROUPS_FOR_DISPARITY = ("daypart", "day_type", "demand_band")


def rolling_same_hour_correction(errors: pd.DataFrame, window: int, shrink: float) -> pd.Series:
    """Correction for each (local_date, hour): minus shrink times the mean signed error of the same hour over the `window` calendar days ending at D-2.

    `errors` needs local_date, hour and signed_error, sorted by date. A correction is applied only when at least half of the window is available.
    """
    wide = errors.pivot_table(index="local_date", columns="hour", values="signed_error")
    wide.index = pd.to_datetime(wide.index)
    full = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))
    mean = full.shift(2).rolling(window, min_periods=max(1, window // 2)).mean()
    correction = (-shrink * mean).reindex(wide.index).fillna(0.0)
    long = correction.stack().rename("correction")
    long.index = long.index.set_names(["local_date", "hour"])
    out = long.reset_index()
    out["local_date"] = out["local_date"].dt.strftime("%Y-%m-%d")
    return out.set_index(["local_date", "hour"])["correction"]


def apply_correction(frame: pd.DataFrame, correction: pd.Series) -> pd.DataFrame:
    out = frame.copy()
    keys = pd.MultiIndex.from_frame(out[["local_date", "hour"]])
    add = correction.reindex(keys).fillna(0.0).to_numpy()
    out["forecast"] = out["forecast"] + add
    out["signed_error"] = out["forecast"] - out[C.TARGET]
    out["abs_error"] = out["signed_error"].abs()
    out["squared_error"] = out["signed_error"] ** 2
    out["under"] = (out["signed_error"] < 0).astype(float)
    return out


def corrected_long(wide: pd.DataFrame, model: str, window: int, shrink: float) -> pd.DataFrame:
    """Apply the correction to each seed's own forecast, then average the errors over seeds exactly as S.long_errors does, so that corrected and frozen scores are comparable."""
    columns = S.model_columns(wide, model)
    y = wide[C.TARGET].to_numpy()
    base = wide[["period", "local_date", "hour", "target_time_utc", C.TARGET]]
    keys = pd.MultiIndex.from_frame(base[["local_date", "hour"]])
    predictions = []
    for column in columns:
        forecast = wide[column].to_numpy(dtype=float)
        seed_errors = base[["local_date", "hour"]].copy()
        seed_errors["signed_error"] = forecast - y
        correction = rolling_same_hour_correction(seed_errors, window, shrink)
        predictions.append(forecast + correction.reindex(keys).fillna(0.0).to_numpy())
    pred = np.column_stack(predictions)
    part = base.copy()
    part["model"] = model
    part["forecast"] = pred.mean(axis=1)
    part["signed_error"] = (pred - y[:, None]).mean(axis=1)
    part["abs_error"] = np.abs(pred - y[:, None]).mean(axis=1)
    part["squared_error"] = ((pred - y[:, None]) ** 2).mean(axis=1)
    part["under"] = (pred < y[:, None]).mean(axis=1)
    return part


def mitigation_summary(frame: pd.DataFrame, label: str, model: str) -> list[dict]:
    rows = []
    for period in S.PERIODS:
        part = frame[frame["period"] == period]
        if part.empty:
            continue
        row = dict(model=model, mitigation=label, period=period, n_days=part["local_date"].nunique(), mae_mw=part["abs_error"].mean(), rmse_mw=np.sqrt(part["squared_error"].mean()), bias_mw=part["signed_error"].mean())
        for group in GROUPS_FOR_DISPARITY:
            g = part.groupby(group).agg(mae=("abs_error", "mean"), bias=("signed_error", "mean"), days=("local_date", "nunique"))
            g = g[g["days"] >= 2]
            row[f"worst_mae_{group}"] = g["mae"].max()
            row[f"gap_{group}"] = g["mae"].max() - g["mae"].min()
            row[f"max_abs_bias_{group}"] = g["bias"].abs().max()
        rows.append(row)
    return rows


def holiday_pipeline(family: str, seed: int, params):
    polynomial = family == "Polynomial LR"
    columns, numeric, categorical = C.predictors("D", polynomial=polynomial)
    categorical = categorical + ["is_public_holiday"]
    columns = columns + ["is_public_holiday"]
    scale = StandardScaler() if family == "Polynomial LR" else "passthrough"
    pre = ColumnTransformer([("numeric", scale, numeric), ("calendar", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), categorical)])
    return columns, Pipeline([("preprocess", pre), ("model", M.build_estimator(family, seed, params, "auto"))])


def holiday_predictions() -> pd.DataFrame:
    df = D.load_model_ready().copy()
    holidays = set(S.holiday_table()["date"])
    df["is_public_holiday"] = df["local_date"].isin(holidays).astype(int)
    parts = []
    splits = [(fold["fold"], *D.fold_frames(df, fold)) for fold in C.FOLDS] + [("held-out", *D.holdout_frames(df))]
    for name, tr, te in splits:
        block = te[["local_date", "hour", "target_time_utc", C.TARGET]].copy()
        for family in ("XGBoost", "Polynomial LR"):
            seeds = C.SEEDS if family == "XGBoost" else (42,)
            params = _frozen_params("XGBoost") if family == "XGBoost" else None
            for seed in seeds:
                columns, model = holiday_pipeline(family, seed, params)
                model.fit(tr[columns], tr[C.TARGET])
                block[f"{family} D|seed{seed}"] = np.asarray(model.predict(te[columns]), dtype=float)
        parts.append(block)
    wide = pd.concat(parts, ignore_index=True)
    wide["period"] = np.where(wide["local_date"] < "2022-10-01", "validation", np.where(wide["local_date"] < S.BREAK, "held-out before change", "held-out after change"))
    return wide


def main():
    limits = S.thresholds()
    wide = S.load_oos_predictions()
    errors = S.add_groups(S.long_errors(wide, list(MODELS)), limits)

    # Choose window and shrinkage on validation folds 2-4 only; fold 1 is burn-in.
    rows = []
    validation_wide = wide[wide["period"] == "validation"].sort_values(["local_date", "hour"]).reset_index(drop=True)
    for window in WINDOWS:
        for shrink in SHRINK:
            for model in MODELS:
                base = S.long_errors(validation_wide, [model])
                corrected = corrected_long(validation_wide, model, window, shrink)
                mask = base["local_date"] >= "2022-01-01"
                rows.append(dict(window_days=window, shrink=shrink, model=model, mae_uncorrected=base.loc[mask, "abs_error"].mean(), mae_corrected=corrected.loc[mask, "abs_error"].mean()))
    grid = pd.DataFrame(rows)
    grid["gain"] = grid["mae_uncorrected"] - grid["mae_corrected"]
    grid.to_csv(OUT / "mitigation_bias_correction_grid.csv", index=False, float_format="%.3f")
    tabular = grid[grid["model"].isin(["XGBoost D", "Random Forest D", "Polynomial LR D", "Linear Regression D"])]
    summary = tabular.groupby(["window_days", "shrink"], as_index=False)["mae_corrected"].mean().sort_values("mae_corrected")
    best = summary.iloc[0]
    choice = {"window_days": int(best["window_days"]), "shrink": float(best["shrink"]), "rule": "Lowest mean validation MAE (folds 2 to 4) over the four tabular D models; fold 1 is burn-in.", "used_held_out_year": False}
    (OUT / "mitigation_bias_correction_choice.json").write_text(json.dumps(choice, indent=2))

    # M2: applied once to validation and held-out, on the concatenated out-of-sample series so that the first held-out days use errors from the last validation fold.
    rows, groups = [], []
    for model in MODELS:
        e = errors[errors["model"] == model].sort_values(["local_date", "hour"])
        rows += mitigation_summary(e, "none", model)
        corrected = S.add_groups(corrected_long(wide.sort_values(["local_date", "hour"]).reset_index(drop=True), model, choice["window_days"], choice["shrink"]), limits).sort_values(["local_date", "hour"])
        rows += mitigation_summary(corrected, "rolling same-hour bias correction", model)
        for label, frame in (("none", e), ("rolling same-hour bias correction", corrected)):
            for group in GROUPS_FOR_DISPARITY:
                t = frame.groupby(["period", group], as_index=False, observed=True).agg(n_days=("local_date", "nunique"), mae_mw=("abs_error", "mean"), bias_mw=("signed_error", "mean")).rename(columns={group: "level"})
                t.insert(0, "group", group)
                t.insert(0, "mitigation", label)
                t.insert(0, "model", model)
                groups.append(t)

    # M1: holiday indicator
    h = holiday_predictions()
    for model in ("XGBoost D", "Polynomial LR D"):
        long = S.add_groups(S.long_errors(h, [model]), limits)
        rows += mitigation_summary(long, "holiday indicator", model)
        for group in GROUPS_FOR_DISPARITY:
            t = long.groupby(["period", group], as_index=False, observed=True).agg(n_days=("local_date", "nunique"), mae_mw=("abs_error", "mean"), bias_mw=("signed_error", "mean")).rename(columns={group: "level"})
            t.insert(0, "group", group)
            t.insert(0, "mitigation", "holiday indicator")
            t.insert(0, "model", model)
            groups.append(t)
    pd.DataFrame(rows).to_csv(OUT / "mitigation_scores.csv", index=False, float_format="%.3f")
    pd.concat(groups, ignore_index=True).to_csv(OUT / "mitigation_groups.csv", index=False, float_format="%.3f")
    print(choice)
    print(pd.DataFrame(rows)[["model", "mitigation", "period", "mae_mw", "bias_mw", "worst_mae_daypart", "gap_daypart", "worst_mae_day_type", "gap_day_type"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
