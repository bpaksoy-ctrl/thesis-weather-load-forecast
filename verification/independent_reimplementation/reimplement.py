"""P13: independent re-implementation of the tabular design (sets A, C, D) and the weekly naive.

Written from the method description in Chapter 3 of the thesis. It reads the raw ENTSO-E
files and the stored HARMONIE extractions directly and imports nothing from src/.
XGBoost uses the frozen settings with seeds 0-4 (the pipeline uses 42, 1, 2, 3, 4).

usage: python -I verification/independent_reimplementation/reimplement.py data/raw results/independent_reimplementation
writes reimplementation.json and two hourly forecast files (not shipped: they contain ENTSO-E values)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LinearRegression

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
TZ = "Europe/Amsterdam"
SEEDS = [0, 1, 2, 3, 4]
XGB_PARAMS = dict(n_estimators=500, max_depth=4, learning_rate=0.05, min_child_weight=10,
                  subsample=0.8, colsample_bytree=0.9, reg_lambda=10.0, tree_method="hist", n_jobs=2)
log = {}


# ---------------------------------------------------------------- load (target)
def read_entsoe(files):
    parts = []
    for f in files:
        sep = ";" if ";" in open(f).readline() else "\t"
        d = pd.read_csv(f, sep=sep, usecols=["DateUTC", "CountryCode", "Value"])
        d = d[d.CountryCode == "NL"].copy()
        # all files are day-first; 2021/2022 use slashes
        d["t"] = pd.to_datetime(d.DateUTC.str.replace("/", "-"), format="%d-%m-%Y %H:%M").dt.tz_localize("UTC")
        log.setdefault("entsoe_rows_per_file", {})[f.name] = [int(len(d)), str(d.t.min()), str(d.t.max()),
                                                              int(d.t.duplicated().sum())]
        parts.append(d[["t", "Value"]])
    d = pd.concat(parts)
    dup = d[d.duplicated("t", keep=False)]
    if len(dup):
        g = dup.groupby("t").Value.agg(["min", "max"])
        log["entsoe_duplicate_stamps"] = int(len(g))
        log["entsoe_duplicate_max_disagreement_mw"] = float((g["max"] - g["min"]).max())
    return d.drop_duplicates("t", keep="last").set_index("t").Value.sort_index()


files = sorted((RAW / "01_ENTSOE_Origineel").glob("monthly_hourly_load_values_20[12]?.csv"))
files = [f for f in files if f.name[-8:-4] in {"2019", "2020", "2021", "2022", "2023"}]
files += sorted((RAW / "07_ENTSOE_2025_2026" / "01_ENTSOE_Origineel").glob("*.csv"))
load_utc = read_entsoe(files)
loc = load_utc.index.tz_convert(TZ)
L = pd.DataFrame({"v": load_utc.values, "date": loc.tz_localize(None).normalize(), "hour": loc.hour})
per_day = L.groupby("date").size()
full_days = per_day[per_day == 24].index
log["days_not_24h"] = {str(k.date()): int(v) for k, v in per_day[per_day != 24].items()
                       if k.year >= 2020}
M = L[L.date.isin(full_days)].pivot(index="date", columns="hour", values="v")


# ---------------------------------------------------------------- weather (HARMONIE)
def read_harmonie(path):
    w = pd.read_csv(path)
    w["origin"] = pd.to_datetime(w.forecast_origin_utc, utc=True)
    w["tt"] = pd.to_datetime(w.target_time_utc, utc=True)
    lt = w.tt.dt.tz_convert(TZ)
    w["date"] = lt.dt.tz_localize(None).dt.normalize()
    w["hour"] = lt.dt.hour
    # forecast must come from the run of D-1 06:00 UTC
    expected = (w.date - pd.Timedelta(days=1)).dt.tz_localize("UTC") + pd.Timedelta(hours=6)
    w = w[w.origin == expected]
    w["temp"] = w.temperature_fcst_c
    w["rh"] = w.relative_humidity_fcst_pct
    w["rad"] = w.solar_radiation_fcst_j_m2_raw.clip(lower=0) / 3600.0  # J/m2 per hour -> W/m2
    if "solar_radiation_fcst_j_m2" in w:
        log.setdefault("rad_clean_vs_raw_clip_maxdiff_" + Path(path).stem, float(
            (w.solar_radiation_fcst_j_m2 - w.solar_radiation_fcst_j_m2_raw.clip(lower=0)).abs().max()))
    n = w.groupby("date").size()
    w = w[w.date.isin(n[n == 24].index)]
    return w.set_index(["date", "hour"])[["temp", "rh", "rad"]].sort_index()


W_re = read_harmonie(RAW / "04_HARMONIE_Uit_GRIB_Geextraheerd" / "harmonie_day_ahead_weather_clean.csv")
W_op = read_harmonie(RAW / "06_HARMONIE_operationeel_2026" / "harmonie_operational_2026.csv")


# ---------------------------------------------------------------- modelling table
def table(start, end, W):
    rows = []
    for D in pd.date_range(start, end, freq="D"):
        need = [D, D - pd.Timedelta(days=2), D - pd.Timedelta(days=7), D - pd.Timedelta(days=14)]
        if any(x not in M.index for x in need):
            continue
        if not all((D, h) in W.index for h in (0, 23)):
            continue
        for h in range(24):
            rows.append((D, h, M.at[D, h], M.at[need[1], h], M.at[need[2], h], M.at[need[3], h]))
    T = pd.DataFrame(rows, columns=["date", "hour", "y", "lag2", "lag7", "lag14"])
    T = T.join(W, on=["date", "hour"])
    assert T[["temp", "rh", "rad"]].notna().all().all(), "missing weather"
    T["weekday"] = T.date.dt.weekday
    T["month"] = T.date.dt.month
    return T


def design(T, wcols):
    X = T[["lag2", "lag7", "lag14"] + wcols].copy()
    for name, levels in (("hour", range(24)), ("weekday", range(7)), ("month", range(1, 13))):
        for lv in list(levels)[1:]:  # first level dropped
            X[f"{name}_{lv}"] = (T[name] == lv).astype(float)
    return X


SETS = {"A": [], "C": ["temp"], "D": ["temp", "rh", "rad"]}
dev = table("2020-10-02", "2023-09-30", W_re)
t26 = table("2026-02-01", "2026-06-30", W_op)
log["n_days_total"] = int(dev.date.nunique())
log["n_days_pretest"] = int(dev[dev.date < "2022-10-01"].date.nunique())
log["n_days_heldout"] = int(dev[dev.date >= "2022-10-01"].date.nunique())
log["n_days_heldout_before"] = int(dev[(dev.date >= "2022-10-01") & (dev.date < "2023-04-01")].date.nunique())
log["n_days_heldout_after"] = int(dev[dev.date >= "2023-04-01"].date.nunique())
log["n_days_2026"] = int(t26.date.nunique())


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(p) - np.asarray(y))))


def bias(y, p):
    return float(np.mean(np.asarray(p) - np.asarray(y)))


def fit_predict(train, tests, s, model="xgb"):
    Xtr = design(train, SETS[s])
    preds = []
    if model == "lr":
        m = LinearRegression().fit(Xtr, train.y)
        return [m.predict(design(te, SETS[s])) for te in tests]
    for seed in SEEDS:
        m = xgb.XGBRegressor(random_state=seed, **XGB_PARAMS).fit(Xtr, train.y)
        preds.append([m.predict(design(te, SETS[s])) for te in tests])
    return preds  # [seed][test]


res = {}
t0 = time.time()
# ---- validation folds: four quarters, expanding window from 2 Oct 2020
folds = [("2021-10-01", "2021-12-31"), ("2022-01-01", "2022-03-31"),
         ("2022-04-01", "2022-06-30"), ("2022-07-01", "2022-09-30")]
for s in SETS:
    per_fold = []
    for a, b in folds:
        tr = dev[dev.date < a]
        va = dev[(dev.date >= a) & (dev.date <= b)]
        P = fit_predict(tr, [va], s)
        per_fold.append(np.mean([mae(va.y, P[k][0]) for k in range(len(SEEDS))]))
    res[f"val_XGB_{s}"] = {"folds": per_fold, "mean": float(np.mean(per_fold))}
naive_folds = []
for a, b in folds:
    va = dev[(dev.date >= a) & (dev.date <= b)]
    naive_folds.append(mae(va.y, va.lag7))
res["val_naive"] = {"folds": naive_folds, "mean": float(np.mean(naive_folds))}
lr_folds = []
for a, b in folds:
    tr = dev[dev.date < a]
    va = dev[(dev.date >= a) & (dev.date <= b)]
    lr_folds.append(mae(va.y, fit_predict(tr, [va], "D", "lr")[0]))
res["val_LR_D"] = {"folds": lr_folds, "mean": float(np.mean(lr_folds))}
log["seconds_validation"] = round(time.time() - t0, 1)

# ---- held-out year and 2026, models refitted on the 713 pre-test days
pre = dev[dev.date < "2022-10-01"]
ho = dev[dev.date >= "2022-10-01"].reset_index(drop=True)
before = (ho.date < "2023-04-01").values
after = ~before
keep = {}
for s in SETS:
    P = fit_predict(pre, [ho, t26], s)
    ho_seed = [mae(ho.y, P[k][0]) for k in range(len(SEEDS))]
    res[f"heldout_XGB_{s}"] = {
        "full": float(np.mean(ho_seed)),
        "before": float(np.mean([mae(ho.y[before], P[k][0][before]) for k in range(len(SEEDS))])),
        "after": float(np.mean([mae(ho.y[after], P[k][0][after]) for k in range(len(SEEDS))])),
        "bias_after": float(np.mean([bias(ho.y[after], P[k][0][after]) for k in range(len(SEEDS))])),
        "y2026": float(np.mean([mae(t26.y, P[k][1]) for k in range(len(SEEDS))])),
        "bias2026": float(np.mean([bias(t26.y, P[k][1]) for k in range(len(SEEDS))])),
        "seed_range_full": [float(min(ho_seed)), float(max(ho_seed))],
    }
    keep[f"XGB_{s}_ho"] = np.mean([P[k][0] for k in range(len(SEEDS))], axis=0)
    keep[f"XGB_{s}_26"] = np.mean([P[k][1] for k in range(len(SEEDS))], axis=0)
lrP = fit_predict(pre, [ho, t26], "D", "lr")
res["heldout_LR_D"] = {"full": mae(ho.y, lrP[0]), "before": mae(ho.y[before], lrP[0][before]),
                       "after": mae(ho.y[after], lrP[0][after]), "y2026": mae(t26.y, lrP[1])}
res["heldout_naive"] = {"full": mae(ho.y, ho.lag7), "before": mae(ho.y[before], ho.lag7[before]),
                        "after": mae(ho.y[after], ho.lag7[after]), "bias_after": bias(ho.y[after], ho.lag7[after]),
                        "y2026": mae(t26.y, t26.lag7), "bias2026": bias(t26.y, t26.lag7)}

# save hourly forecasts for the diagnostics
ho_out = ho[["date", "hour", "y", "lag7", "temp", "rh", "rad"]].copy()
for s in SETS:
    ho_out[f"XGB_{s}"] = keep[f"XGB_{s}_ho"]
ho_out.to_csv(OUT / "heldout_forecasts.csv", index=False)
t26_out = t26[["date", "hour", "y", "lag7", "temp", "rh", "rad"]].copy()
for s in SETS:
    t26_out[f"XGB_{s}"] = keep[f"XGB_{s}_26"]
t26_out.to_csv(OUT / "y2026_forecasts.csv", index=False)

json.dump({"log": log, "results": res}, open(OUT / "reimplementation.json", "w"), indent=1)
print(json.dumps(log, indent=1))
for k, v in res.items():
    print(k, {a: (round(b, 1) if isinstance(b, float) else b) for a, b in v.items() if a != "folds"},
          "folds" in v and [round(x, 1) for x in v["folds"]] or "")
