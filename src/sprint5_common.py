"""Shared helpers for Sprint 5: out-of-sample errors, group definitions and day-level uncertainty.

Sign convention: signed error = forecast minus actual, as in Sprints 3 and 4. A negative value means under-forecasting. Lecture 4 uses the opposite sign for residuals.
No model is refitted or selected here. Group labels based on observed weather or observed demand are retrospective labels and are never model inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

BREAK = "2023-04-01"
PERIODS = ("validation", "held-out before change", "held-out after change")
KEY_MODELS = ["XGBoost D", "SARIMAX D", "Polynomial LR D", "Random Forest D", "XGBoost C", "XGBoost A", "SARIMA A", "Weekly naive"]
DAYPARTS = {"night 00-05": range(0, 6), "morning 06-10": range(6, 11), "midday 11-15": range(11, 16), "evening 16-20": range(16, 21), "late 21-23": range(21, 24)}
DAY_ORDER = ["working day", "day next to a holiday", "Saturday", "Sunday", "public holiday"]
SEED = 2026


def model_columns(frame: pd.DataFrame, model: str) -> list[str]:
    return [c for c in frame.columns if c == model or c.startswith(model + "|")]


def load_oos_predictions() -> pd.DataFrame:
    """Validation-fold and held-out predictions in one wide table. Validation predictions come from the expanding folds, so every row is out-of-sample."""
    val_ml = pd.read_csv(C.RESULTS / "validation" / "ml_predictions.csv")
    val_sar = pd.read_csv(C.RESULTS / "validation" / "sarima_predictions.csv")
    sar_cols = [c for c in val_sar.columns if c not in ("fold", "local_date", "hour", "target_time_utc", C.TARGET)]
    val = val_ml.merge(val_sar[["local_date", "hour"] + sar_cols], on=["local_date", "hour"], validate="one_to_one")
    val["period"] = "validation"
    test = pd.read_csv(C.RESULTS / "test" / "test_predictions.csv")
    test["period"] = np.where(test["local_date"] < BREAK, "held-out before change", "held-out after change")
    common = [c for c in val.columns if c in test.columns]
    return pd.concat([val[common], test[common]], ignore_index=True)


def long_errors(wide: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """One row per model and hour. For seeded models the absolute and signed errors are averaged over seeds, which reproduces the seed-averaged scores in the frozen tables."""
    y = wide[C.TARGET].to_numpy()
    base = wide[["period", "local_date", "hour", "target_time_utc", C.TARGET]]
    parts = []
    for model in models:
        cols = model_columns(wide, model)
        if not cols:
            raise KeyError(model)
        pred = wide[cols].to_numpy(dtype=float)
        part = base.copy()
        part["model"] = model
        part["forecast"] = pred.mean(axis=1)
        part["signed_error"] = (pred - y[:, None]).mean(axis=1)
        part["abs_error"] = np.abs(pred - y[:, None]).mean(axis=1)
        part["squared_error"] = ((pred - y[:, None]) ** 2).mean(axis=1)
        part["under"] = ((pred < y[:, None]).mean(axis=1))
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def thresholds() -> dict:
    """Group boundaries fixed on the 713 pre-test days only."""
    table = pd.read_csv(C.MODEL_READY, low_memory=False)
    pre = table[pd.to_datetime(table["local_date"]) < pd.Timestamp(C.TEST_START)]
    return {
        "demand_q33": float(pre[C.TARGET].quantile(1 / 3)), "demand_q67": float(pre[C.TARGET].quantile(2 / 3)), "demand_q90": float(pre[C.TARGET].quantile(0.90)),
        "temperature_q33": float(pre["temperature_obs_target_c"].quantile(1 / 3)), "temperature_q67": float(pre["temperature_obs_target_c"].quantile(2 / 3)),
        "cloudy_below_mj": 8.0, "sunny_from_mj": 16.0, "hot_tmax_c": 30.0, "cold_tmin_c": -5.1, "n_pretest_days": int(pre["local_date"].nunique()),
    }


def holiday_table() -> pd.DataFrame:
    return pd.read_csv(C.HOLIDAYS)


def calendar_groups(dates: pd.Series) -> pd.DataFrame:
    """Day type per local date. A working day directly before or after a public holiday is its own group."""
    holidays = pd.to_datetime(holiday_table()["date"]).dt.normalize()
    hset = set(holidays)
    unique = pd.to_datetime(pd.Series(sorted(dates.unique())))
    out = []
    for day in unique:
        adjacent = (day - pd.Timedelta(days=1) in hset) or (day + pd.Timedelta(days=1) in hset)
        if day in hset:
            label = "public holiday"
        elif day.dayofweek == 5:
            label = "Saturday"
        elif day.dayofweek == 6:
            label = "Sunday"
        elif adjacent:
            label = "day next to a holiday"
        else:
            label = "working day"
        out.append((day.strftime("%Y-%m-%d"), label))
    return pd.DataFrame(out, columns=["local_date", "day_type"])


def add_groups(errors: pd.DataFrame, limits: dict) -> pd.DataFrame:
    table = pd.read_csv(C.MODEL_READY, low_memory=False)
    keep = ["local_date", "hour", "day_of_week", "month", "season", "temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2", "temperature_obs_target_c", "relative_humidity_obs_target_pct", "solar_radiation_obs_target_j_m2", "daily_obs_tmax_c", "daily_obs_tmin_c"]
    out = errors.merge(table[keep], on=["local_date", "hour"], validate="many_to_one", how="left")
    if out["temperature_fcst_c"].isna().any():
        raise ValueError("Unmatched prediction rows.")
    out = out.merge(calendar_groups(out["local_date"]), on="local_date", validate="many_to_one")
    out["daypart"] = out["hour"].map({h: name for name, hours in DAYPARTS.items() for h in hours})
    y = out[C.TARGET]
    out["demand_band"] = np.select([y < limits["demand_q33"], y < limits["demand_q67"]], ["low demand", "middle demand"], "high demand")
    out["peak_hour"] = np.where(y >= limits["demand_q90"], "top 10% demand", "other hours")
    f = out["forecast"]
    out["forecast_band"] = np.select([f < limits["demand_q33"], f < limits["demand_q67"]], ["low forecast", "middle forecast"], "high forecast")
    t = out["temperature_obs_target_c"]
    out["temperature_band"] = np.select([t < limits["temperature_q33"], t < limits["temperature_q67"]], ["cold third", "middle third"], "warm third")
    out["extreme_day"] = np.select([out["daily_obs_tmax_c"] >= limits["hot_tmax_c"], out["daily_obs_tmin_c"] <= limits["cold_tmin_c"]], ["hot day", "cold day"], "normal day")
    daily_q = out.groupby(["model", "local_date"])["solar_radiation_obs_target_j_m2"].transform("sum") / 1e6
    out["daily_solar_mj"] = daily_q
    out["sky"] = np.select([daily_q < limits["cloudy_below_mj"], daily_q < limits["sunny_from_mj"]], ["cloudy day", "partly sunny day"], "sunny day")
    out["t_fcst_error_c"] = out["temperature_fcst_c"] - out["temperature_obs_target_c"]
    out["q_fcst_error_mj"] = (out["solar_radiation_fcst_j_m2"] - out["solar_radiation_obs_target_j_m2"]) / 1e6
    return out


# ---------------------------------------------------------------------------------------------------------------------
def block_indices(n_days: int, block: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Circular moving-block bootstrap: reps x n_days matrix of day positions."""
    n_blocks = int(np.ceil(n_days / block))
    starts = rng.integers(0, n_days, size=(reps, n_blocks))
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets) % n_days
    return idx.reshape(reps, -1)[:, :n_days]


def day_matrix(frame: pd.DataFrame, group: str, value: str, levels: list[str], days: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Sum of `value` and number of hours per day and group, with days in calendar order."""
    pivot_sum = frame.pivot_table(index="local_date", columns=group, values=value, aggfunc="sum", observed=True).reindex(index=days, columns=levels).fillna(0.0).to_numpy()
    pivot_n = frame.pivot_table(index="local_date", columns=group, values=value, aggfunc="count", observed=True).reindex(index=days, columns=levels).fillna(0.0).to_numpy()
    return pivot_sum, pivot_n


def group_table(frame: pd.DataFrame, group: str, levels: list[str] | None = None, reps: int = 2000, block: int = 7, reference: str | None = None) -> pd.DataFrame:
    """Group MAE and bias for one model and one period, with 7-day moving-block intervals on calendar days."""
    if levels is None:
        levels = sorted(frame[group].dropna().unique())
    days = sorted(frame["local_date"].unique())
    rng = np.random.default_rng(SEED)
    idx = block_indices(len(days), block, reps, rng)
    ae, n = day_matrix(frame, group, "abs_error", levels, days)
    err, _ = day_matrix(frame, group, "signed_error", levels, days)
    under, _ = day_matrix(frame, group, "under", levels, days)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot_n = n[idx].sum(axis=1)
        boot_mae = ae[idx].sum(axis=1) / boot_n
        boot_bias = err[idx].sum(axis=1) / boot_n
    rows = []
    for j, level in enumerate(levels):
        part = frame[frame[group] == level]
        rows.append(dict(group=group, level=level, n_hours=len(part), n_days=part["local_date"].nunique(), mae_mw=part["abs_error"].mean(), rmse_mw=np.sqrt(part["squared_error"].mean()), bias_mw=part["signed_error"].mean(), under_share=part["under"].mean(), mean_actual_mw=part[C.TARGET].mean(), mean_forecast_mw=part["forecast"].mean(),
                         mae_lo=np.nanpercentile(boot_mae[:, j], 2.5), mae_hi=np.nanpercentile(boot_mae[:, j], 97.5), bias_lo=np.nanpercentile(boot_bias[:, j], 2.5), bias_hi=np.nanpercentile(boot_bias[:, j], 97.5)))
    out = pd.DataFrame(rows)
    if reference is not None:
        r = levels.index(reference)
        gaps = boot_mae - boot_mae[:, [r]]
        out["gap_to_reference_mw"] = out["mae_mw"] - float(out.loc[out["level"] == reference, "mae_mw"].iloc[0])
        out["gap_lo"] = np.nanpercentile(gaps, 2.5, axis=0)
        out["gap_hi"] = np.nanpercentile(gaps, 97.5, axis=0)
    return out


def effect_size(frame: pd.DataFrame, group: str, level: str, reference: str) -> float:
    """Standardised difference in absolute error. Hour-level groups: paired dz over days where both occur. Day-level groups: Cohen's d on daily mean absolute error."""
    a = frame[frame[group] == level].groupby("local_date")["abs_error"].mean()
    b = frame[frame[group] == reference].groupby("local_date")["abs_error"].mean()
    both = a.index.intersection(b.index)
    if len(both) >= 3:
        d = a.loc[both] - b.loc[both]
        return float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else float("nan")
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else float("nan")
