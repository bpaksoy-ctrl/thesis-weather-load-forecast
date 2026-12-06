"""Gap-free hourly grid for the seasonal time-series models.

SARIMA/SARIMAX need an uninterrupted hourly series. Load is taken from the ENTSO-E series directly (it has no gaps in UTC).
Exogenous weather values exist for every retained day; the very few hours without a HARMONIE run (Dutch DST-transition days) are
filled from the same UTC hour one day earlier (persistence, no future information). The filter only ever uses observations up to the
forecast origin; DST days are excluded from every error calculation exactly as for the other models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .build_dataset import read_entsoe_nl, read_harmonie, read_knmi


def _weather_on_grid(grid_index) -> dict[str, np.ndarray]:
    harm = read_harmonie().set_index("target_utc").sort_index()
    harm = harm.reindex(grid_index)
    cols = ["temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2"]
    frame = harm[cols].copy()
    # Fill hours without a HARMONIE run from 24h earlier (never from later times).
    for _ in range(3):
        frame = frame.where(frame.notna(), frame.shift(24))
    frame = frame.ffill(limit=None).bfill()
    return {c: frame[c].to_numpy() for c in cols}


def _b_features(grid_local_dates: pd.Series) -> dict[str, np.ndarray]:
    knmi = read_knmi()["T_c"]
    days = pd.DatetimeIndex(sorted(grid_local_dates.unique()))
    origin = days - pd.Timedelta(days=1) + pd.Timedelta(hours=C.ORIGIN_HOUR_UTC)
    origin = origin.tz_localize("UTC")
    rows = []
    for d, o in zip(days, origin):
        window = knmi.loc[o - pd.Timedelta(hours=24): o - pd.Timedelta(hours=1)]
        rows.append((d.strftime("%Y-%m-%d"), window.mean(), window.min(), window.max()))
    table = pd.DataFrame(rows, columns=["local_date", "m", "mn", "mx"]).set_index("local_date").reindex(grid_local_dates)
    return {"temperature_obs_prev24h_mean_c": table["m"].to_numpy(), "temperature_obs_prev24h_min_c": table["mn"].to_numpy(), "temperature_obs_prev24h_max_c": table["mx"].to_numpy()}


def build_grid():
    """Return (grid DataFrame, y array, dict of standardised exogenous matrices per information set)."""
    load = read_entsoe_nl()
    start = pd.Timestamp("2020-10-01 22:00", tz="UTC")   # local midnight of the first target day
    end = pd.Timestamp("2023-09-30 21:00", tz="UTC")     # 23:00 local on the last target day
    index = pd.date_range(start, end, freq="h")
    y = load.reindex(index)
    if y.isna().any():
        raise ValueError("Unexpected gap in the ENTSO-E load series.")
    local = index.tz_convert(C.TZ)
    grid = pd.DataFrame({"utc": index, "local_date": local.strftime("%Y-%m-%d"), "local_hour": local.hour})
    weather = _weather_on_grid(index)
    b = _b_features(grid["local_date"])
    series = {**weather, **b}
    train_end = grid["local_date"] <= "2021-09-30"   # first-fold window: scaling constants for numerical conditioning only
    sets = {}
    for info, cols in {"B": C.WEATHER["B"], "B-mean": C.WEATHER["B-mean"], "C": C.WEATHER["C"], "D": C.WEATHER["D"]}.items():
        mat = np.column_stack([series[c] for c in cols]).astype(float)
        mu, sd = mat[train_end].mean(axis=0), mat[train_end].std(axis=0)
        sets[info] = (mat - mu) / sd
    return grid, y.to_numpy(dtype=float), sets


def day_targets(grid: pd.DataFrame, days: list[str]):
    """For each target day: index of the last load observation usable at D-1 06:00 UTC and the 24 target indices."""
    index_of = {t: i for i, t in enumerate(grid["utc"])}
    origins, targets = [], []
    by_day = grid.groupby("local_date").indices
    for day in days:
        hours = grid.iloc[by_day[day]]
        if len(hours) != 24 or sorted(hours["local_hour"]) != list(range(24)):
            raise AssertionError(f"Target day {day} is not a complete 24-hour local day")
        # Load for the interval starting 04:00 UTC ends at 05:00 UTC and is published by 06:00 UTC at the latest;
        # the 05:00-06:00 UTC interval may not yet be published at the 06:00 UTC origin (Reg. 543/2013: within 1 hour).
        last_usable = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=1) + pd.Timedelta(hours=4)
        origins.append(index_of[last_usable])
        targets.append(np.sort(by_day[day]))
    return np.array(origins), targets
