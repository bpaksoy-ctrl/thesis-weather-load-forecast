"""Post-hoc sensitivity: score the frozen models on a post-break target that is brought back to the pre-break definition.

Why: from 1 April 2023 the published Dutch load covers almost all national supply, while the models were trained on a series that left out about
12 percent (see src/break_investigation.py). This script asks how the frozen models would have scored if the definition had not changed.

How (no model tuning, no selection, no use of model errors):
  * The size of the change comes from a monthly regression of CBS net supply minus ENTSO-E load on CBS solar generation, with a shift at April 2023.
  * a(t) = c_shift + b_shift * P_solar(t). P_solar(t) spreads CBS monthly solar generation over the hours of the month in proportion to KNMI De Bilt global radiation.
  * For local dates from 2023-04-01: target* = target - a(t). Demand lags and the SARIMA conditioning series that fall on or after that date are corrected the same way.
  * Models are refitted on the same 713 pre-test days with the same frozen configurations, then predict the held-out year on both versions.

Three variants span the uncertainty of the regression: base, and both coefficients 2 standard errors smaller or larger.
Outputs: results/break_investigation/harmonised_*.csv.
The scores turn out to be very sensitive to the size of the correction, so this route is reported as a check and is not recommended as a fix (see the report).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from . import data_utils as D
from . import models as M
from .break_investigation import OUT, cbs_monthly
from .build_dataset import read_knmi
from .evaluate_tables import FAMILIES, _model_name
from .inference import moving_block_ci
from .run_validation import _frozen_params, S4, _sarima_fit_fold
from .sarima_setup import build_grid, day_targets
from .sarimax_css import SarimaOrder

BREAK = "2023-04-01"
INFO = ("A", "B", "C", "D")
VARIANTS = ("base", "small", "large")
MIDDAY = (11, 15)


def adjustment_by_variant(index_utc: pd.DatetimeIndex) -> dict[str, pd.Series]:
    """a(t) in MW on a UTC start-of-hour index, zero before local 2023-04-01."""
    model = json.loads((OUT / "gap_regression.json").read_text())
    # Radiation of the interval [t, t+1h) is reported by KNMI at t_end = t+1h.
    radiation = read_knmi()["Q_j_m2"]
    radiation.index = radiation.index - pd.Timedelta(hours=1)
    cbs_solar = cbs_monthly()["Zonnestroom_15"]
    months = pd.Index(pd.date_range("2023-04-01", "2023-09-30 23:00", freq="h", tz=C.TZ).tz_convert("UTC"))
    frame = pd.DataFrame({"q": radiation.reindex(months)})
    frame["month"] = frame.index.tz_convert(C.TZ).tz_localize(None).to_period("M")
    if frame["q"].isna().any():
        raise ValueError("Missing KNMI radiation in the post-break window.")
    frame["p_solar_mw"] = frame.groupby("month")["q"].transform(lambda q: q / q.sum()) * frame["month"].map(lambda p: float(cbs_solar.loc[p])) * 1000.0
    factors = {"base": 0.0, "small": -2.0, "large": 2.0}
    out = {}
    for name, sigma in factors.items():
        # c_shift and b_shift are negative in the regression (the gap shrinks); the size of the add-back is minus them.
        c = -(model["c_shift_mw"] + sigma * -model["c_shift_se"])
        b = -(model["b_shift"] + sigma * -model["b_shift_se"])
        series = (c + b * frame["p_solar_mw"]).reindex(index_utc).fillna(0.0)
        out[name] = series
    return out


def _lookup(grid: pd.DataFrame, values: np.ndarray) -> dict:
    return {(d, h): v for d, h, v in zip(grid["local_date"], grid["local_hour"], values)}


def harmonised_frame(te: pd.DataFrame, lookup: dict) -> pd.DataFrame:
    frame = te.copy()
    frame["adjustment_mw"] = [lookup.get((d, h), 0.0) for d, h in zip(frame["local_date"], frame["hour"])]
    frame[C.TARGET] = frame[C.TARGET] - frame["adjustment_mw"]
    dates = pd.to_datetime(frame["local_date"])
    for days, column in ((2, "demand_lag_2d"), (7, "demand_lag_7d"), (14, "demand_lag_14d")):
        reference = (dates - pd.Timedelta(days=days)).dt.strftime("%Y-%m-%d")
        frame[column] = frame[column] - np.array([lookup.get((d, h), 0.0) for d, h in zip(reference, frame["hour"])])
    return frame


def scores(y: np.ndarray, pred_by_seed: list[np.ndarray], hour: np.ndarray) -> dict:
    mae = [float(np.mean(np.abs(p - y))) for p in pred_by_seed]
    rmse = [float(np.sqrt(np.mean((p - y) ** 2))) for p in pred_by_seed]
    bias = [float(np.mean(p - y)) for p in pred_by_seed]
    mid = (hour >= MIDDAY[0]) & (hour <= MIDDAY[1])
    midday = [float(np.mean((p - y)[mid])) for p in pred_by_seed]
    return {"mae_mw": float(np.mean(mae)), "rmse_mw": float(np.mean(rmse)), "bias_mw": float(np.mean(bias)), "midday_bias_mw": float(np.mean(midday))}


def daily_loss(y: np.ndarray, pred_by_seed: list[np.ndarray], dates: np.ndarray) -> pd.Series:
    frame = pd.DataFrame({"date": dates})
    for i, p in enumerate(pred_by_seed):
        frame[i] = np.abs(p - y)
    return frame.groupby("date").mean().mean(axis=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = D.load_model_ready()
    tr, te = D.holdout_frames(df)
    grid, y, sets = build_grid()
    adjustments = adjustment_by_variant(pd.DatetimeIndex(grid["utc"]))
    lookups = {v: _lookup(grid, adjustments[v].to_numpy()) for v in VARIANTS}
    frames = {"published": te.copy(), **{v: harmonised_frame(te, lookups[v]) for v in VARIANTS}}
    dates = te["local_date"].to_numpy()
    hours = te["hour"].to_numpy()
    post = pd.to_datetime(dates) >= pd.Timestamp(BREAK)

    predictions: dict[str, dict[str, list[np.ndarray]]] = {}
    for family in ("Linear Regression", "Polynomial LR"):
        for info in INFO:
            if family == "Polynomial LR" and info == "A":
                continue
            res = M.fit_predict(family, info, tr, frames, engine="auto")
            predictions[f"{family} {info}"] = {k: [v] for k, v in res.items()}
    for family in ("Random Forest", "XGBoost"):
        params = _frozen_params(family)
        for info in INFO:
            name = f"{family} {info}"
            store = {k: [] for k in frames}
            for seed in C.SEEDS:
                res = M.fit_predict(family, info, tr, frames, seed=seed, params=params, engine="auto")
                for k in frames:
                    store[k].append(res[k])
            predictions[name] = store
            print(name, "done", flush=True)

    # Seasonal time-series models: same parameters as the frozen fit; the filter runs on the corrected series after the break.
    order = SarimaOrder(**json.loads((S4 / "frozen_sarima_order.json").read_text())["spec"])
    df_days = set(df["local_date"])
    fold = {"train_end": "2022-09-30", "valid_start": "2022-10-01", "valid_end": "2023-09-30"}
    days = sorted(set(te["local_date"]))
    origins, targets = day_targets(grid, days)
    for info in INFO:
        X = None if info == "A" else sets[info]
        model, day_list, _, pred = _sarima_fit_fold(order, y, X, grid, fold, df_days)
        name = _model_name("SARIMA/SARIMAX", info)
        store = {"published": [np.concatenate(pred)]}
        for v in VARIANTS:
            series = y - adjustments[v].to_numpy()
            store[v] = [np.concatenate(model.forecast_rolling(series, X, origins, targets))]
        predictions[name] = store
        print(name, "done", flush=True)

    naive_lag = {k: frames[k]["demand_lag_7d"].to_numpy() for k in frames}
    predictions["Weekly naive"] = {k: [naive_lag[k]] for k in frames}

    rows, daily = [], {}
    for name, store in predictions.items():
        for version, series in store.items():
            # predictions always refer to the matching target version; the pre-break part is common to all versions
            y_version = frames[version][C.TARGET].to_numpy()
            rows.append(dict(model=name, version=version, period="post-break", n_days=int(pd.Series(dates[post]).nunique()), **scores(y_version[post], [p[post] for p in series], hours[post])))
            rows.append(dict(model=name, version=version, period="full held-out year", n_days=357, **scores(y_version, series, hours)))
            rows.append(dict(model=name, version=version, period="pre-break", n_days=int(pd.Series(dates[~post]).nunique()), **scores(y_version[~post], [p[~post] for p in series], hours[~post])))
            daily[(name, version)] = daily_loss(y_version, series, dates)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "harmonised_scores.csv", index=False, float_format="%.3f")

    # RQ2 contrasts on the harmonised target (base variant), with the 7-day moving-block bootstrap.
    rows = []
    frame = pd.DataFrame({k: v for k, v in daily.items()})
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    all_days = pd.to_datetime(frame.index)
    for version in ("published", "base"):
        for period, mask in (("post-break", all_days >= pd.Timestamp(BREAK)), ("full held-out year", np.ones(len(all_days), bool))):
            for family in FAMILIES:
                for a, b in (("A", "C"), ("B", "C"), ("C", "D")):
                    ref, cand = _model_name(family, a), _model_name(family, b)
                    if (ref, version) not in frame.columns or (cand, version) not in frame.columns:
                        continue
                    diff = (frame[(ref, version)] - frame[(cand, version)]).to_numpy()[mask]
                    point, lo, hi = moving_block_ci({"period": diff}, block=7, reps=2000)
                    rows.append(dict(version=version, period=period, family=family, reference=ref, candidate=cand, gain_mw=point, ci95_low_mw=lo, ci95_high_mw=hi))
    pd.DataFrame(rows).to_csv(OUT / "harmonised_rq2_contrasts.csv", index=False, float_format="%.3f")

    # Does the correction restore the pre-break relation with solar radiation? (independent of any model)
    obs = df.copy()
    obs["Q_MJ"] = obs["solar_radiation_obs_target_j_m2"] / 1e6
    base_lookup = lookups["base"]
    obs["load_harmonised"] = obs[C.TARGET] - np.array([base_lookup.get((d, h), 0.0) for d, h in zip(obs["local_date"], obs["hour"])])
    def slope(a, b, column):
        w = obs[(obs["local_date"] >= a) & (obs["local_date"] <= b)]
        g = w.groupby("local_date")
        mn = g.apply(lambda x: x.loc[x["hour"].between(11, 15), column].mean() - x.loc[x["hour"].between(0, 4), column].mean(), include_groups=False)
        return float(np.polyfit(g["Q_MJ"].sum(), mn, 1)[0])
    diagnostics = {"slope_2021_apr_sep_published": slope("2021-04-01", "2021-09-30", C.TARGET), "slope_2022_apr_sep_published": slope("2022-04-01", "2022-09-30", C.TARGET), "slope_2023_apr_sep_published": slope("2023-04-01", "2023-09-30", C.TARGET), "slope_2023_apr_sep_harmonised": slope("2023-04-01", "2023-09-30", "load_harmonised"),
                   "unit": "MW of midday-minus-night load per MJ/m2/day of observed daily radiation"}
    (OUT / "harmonised_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))

    # Sunny-day weekday profile
    day = obs.groupby("local_date").agg(q=("Q_MJ", "sum"), dow=("day_of_week", "first"))
    sunny = set(day[(day["q"] >= 16) & (day["dow"] < 5)].index)
    def profile(a, b, column):
        w = obs[(obs["local_date"] >= a) & (obs["local_date"] <= b) & obs["local_date"].isin(sunny)]
        return w.groupby("hour")[column].mean()
    profiles = pd.DataFrame({"2022 published": profile("2022-04-15", "2022-09-15", C.TARGET), "2023 published": profile("2023-04-15", "2023-09-15", C.TARGET), "2023 harmonised": profile("2023-04-15", "2023-09-15", "load_harmonised")})
    profiles.to_csv(OUT / "harmonised_sunny_day_profile.csv", float_format="%.1f")

    print(json.dumps(diagnostics, indent=2))
    print(table[table["period"] == "post-break"].pivot(index="model", columns="version", values="mae_mw").round(1).to_string())


if __name__ == "__main__":
    main()
