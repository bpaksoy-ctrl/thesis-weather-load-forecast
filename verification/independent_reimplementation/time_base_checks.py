"""P13: time-base and mechanism checks that do not use the pipeline.

1. Weather: HARMONIE forecast labelled t against KNMI De Bilt observations of the hour ending at t+s.
2. Load: hour (UTC label) of the steepest weekday morning rise, by month; with true UTC labels it
   moves one hour earlier under summer time, because demand follows the local clock.
3. Data only: slope of weekday midday (11-15 h) minus night (0-4 h) load on daily observed
   radiation, the definition of the break audit in Section 3.2.
4. Errors by local hour after the change and in 2026, from the forecasts of reimplement.py.

usage (after reimplement.py):
python -I verification/independent_reimplementation/time_base_checks.py data/raw results/independent_reimplementation
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2])
TZ = "Europe/Amsterdam"
R = {}


def read_entsoe(files):
    parts = []
    for f in files:
        sep = ";" if ";" in open(f).readline() else "\t"
        d = pd.read_csv(f, sep=sep, usecols=["DateUTC", "CountryCode", "Value"])
        d = d[d.CountryCode == "NL"].copy()
        d["t"] = pd.to_datetime(d.DateUTC.str.replace("/", "-"), format="%d-%m-%Y %H:%M").dt.tz_localize("UTC")
        parts.append(d[["t", "Value"]])
    d = pd.concat(parts).drop_duplicates("t", keep="last")
    return d.set_index("t").Value.sort_index()


files = [RAW / "01_ENTSOE_Origineel" / f"monthly_hourly_load_values_{y}.csv" for y in (2020, 2021, 2022, 2023)]
files += sorted((RAW / "07_ENTSOE_2025_2026" / "01_ENTSOE_Origineel").glob("*.csv"))
load = read_entsoe(files)  # label = start of the UTC hour (TimeFrom)


def read_knmi(paths):
    parts = []
    for p in paths:
        rows = [ln for ln in open(p, encoding="latin-1") if ln.strip().startswith("260,")]
        d = pd.DataFrame([[c.strip() for c in ln.split(",")] for ln in rows]).iloc[:, [1, 2, 7, 11]]
        d.columns = ["ymd", "hh", "T", "Q"]
        d = d[(d.Q != "") & (d["T"] != "")]
        end = pd.to_datetime(d.ymd, format="%Y%m%d").dt.tz_localize("UTC") + pd.to_timedelta(d.hh.astype(int), unit="h")
        parts.append(pd.DataFrame({"t_end": end, "Q": d.Q.astype(float) * 1e4 / 3600.0,  # J/cm2 per hour -> W/m2
                                   "T": d["T"].astype(float) / 10.0}))
    return pd.concat(parts).drop_duplicates("t_end").set_index("t_end").sort_index()


knmi = read_knmi(sorted((RAW / "02_KNMI_Uurmetingen_De_Bilt").glob("uurgeg_260_*.txt")))


def read_harm(path):
    w = pd.read_csv(path)
    w["origin"] = pd.to_datetime(w.forecast_origin_utc, utc=True)
    w["tt"] = pd.to_datetime(w.target_time_utc, utc=True)
    date = w.tt.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    w = w[w.origin == (date - pd.Timedelta(days=1)).dt.tz_localize("UTC") + pd.Timedelta(hours=6)]
    return pd.DataFrame({"rad": w.solar_radiation_fcst_j_m2_raw.clip(lower=0).values / 3600.0,
                         "temp": w.temperature_fcst_c.values}, index=pd.DatetimeIndex(w.tt))


harm = pd.concat([read_harm(RAW / "04_HARMONIE_Uit_GRIB_Geextraheerd" / "harmonie_day_ahead_weather_clean.csv"),
                  read_harm(RAW / "06_HARMONIE_operationeel_2026" / "harmonie_operational_2026.csv")]).sort_index()
harm = harm[~harm.index.duplicated()]

PERIODS = {"pre-test 2020-22": ("2020-10-02", "2022-09-30"), "held-out before": ("2022-10-01", "2023-03-31"),
           "held-out after": ("2023-04-01", "2023-09-30"), "2026 Feb-Jun": ("2026-02-01", "2026-06-30")}

# 1. weather: shift s compares the forecast labelled t with the observed hour ending at t+s
R["weather_shift"] = {}
for name, (a, b) in PERIODS.items():
    h = harm[(harm.index >= pd.Timestamp(a, tz="UTC")) & (harm.index < pd.Timestamp(b, tz="UTC") + pd.Timedelta(days=1))]
    out = {}
    for s in range(-2, 3):
        k = knmi.reindex(h.index + pd.Timedelta(hours=s))
        ok = k.Q.notna().values
        out[str(s)] = {"mae_rad_wm2": round(float(np.mean(np.abs(h.rad.values[ok] - k.Q.values[ok]))), 1),
                       "corr_rad": round(float(np.corrcoef(h.rad.values[ok], k.Q.values[ok])[0, 1]), 3),
                       "corr_temp": round(float(np.corrcoef(h.temp.values[ok], k["T"].values[ok])[0, 1]), 3)}
    out["best_shift_rad"] = min((v["mae_rad_wm2"], s) for s, v in out.items())[1]
    R["weather_shift"][name] = out

# 2. load: UTC hour that starts the steepest weekday morning rise
ramp = {}
for y in (2021, 2022, 2023, 2026):
    for m in range(1, 13):
        s = load[(load.index.year == y) & (load.index.month == m)]
        if s.empty:
            continue
        s = s[s.index.tz_convert(TZ).weekday < 5]
        prof = s.groupby(s.index.hour).mean()
        ramp[f"{y}-{m:02d}"] = int(prof.diff().loc[3:9].idxmax()) - 1
R["morning_rise_start_utc"] = ramp

# 3. data only: weekday midday minus night load against daily observed radiation
loc = load.index.tz_convert(TZ)
L = pd.DataFrame({"v": load.values, "date": loc.tz_localize(None).normalize(), "h": loc.hour, "dow": loc.weekday})
start_local = (knmi.index - pd.Timedelta(hours=1)).tz_convert(TZ).tz_localize(None).normalize()
q = pd.Series(knmi.Q.values * 3600 / 1e6, index=start_local).groupby(level=0).sum()  # MJ/m2 per local day
day = pd.DataFrame({"mid": L[L.h.between(11, 15)].groupby("date").v.mean(), "night": L[L.h < 5].groupby("date").v.mean(),
                    "dow": L.groupby("date").dow.first(), "Q_MJ": q}).dropna()
day["gap"] = day.mid - day.night
wd = day[day.dow < 5]
R["weekday_slope_mw_per_mj"] = {}
for lab, (a, b) in {"Apr-Sep 2021": ("2021-04-01", "2021-09-30"), "Apr-Sep 2022": ("2022-04-01", "2022-09-30"),
                    "Apr-Sep 2023": ("2023-04-01", "2023-09-30"), "Feb-Jun 2021": ("2021-02-01", "2021-06-30"),
                    "Feb-Jun 2022": ("2022-02-01", "2022-06-30"), "Feb-Jun 2023": ("2023-02-01", "2023-06-30"),
                    "Feb-Jun 2026": ("2026-02-01", "2026-06-30")}.items():
    w = wd.loc[a:b]
    R["weekday_slope_mw_per_mj"][lab] = {"slope": round(float(np.polyfit(w.Q_MJ, w.gap, 1)[0]), 1), "n_days": int(len(w))}

# 4. errors by local hour, from the forecasts of reimplement.py
ho = pd.read_csv(OUT / "heldout_forecasts.csv", parse_dates=["date"])
t26 = pd.read_csv(OUT / "y2026_forecasts.csv", parse_dates=["date"])
models = {"XGBoost D": "XGB_D", "XGBoost C": "XGB_C", "XGBoost A": "XGB_A", "Weekly naive": "lag7"}
for tag, df in (("held-out after", ho[ho.date >= "2023-04-01"]), ("2026", t26)):
    byh = {m: {int(h): round(float((g[c] - g.y).abs().mean()), 1) for h, g in df.groupby("hour")} for m, c in models.items()}
    R[f"mae_by_hour {tag}"] = byh
    R[f"hours XGBoost D worse than naive {tag}"] = [h for h in range(24) if byh["XGBoost D"][h] > byh["Weekly naive"][h]]
    R[f"night (0-5) and midday (11-15) {tag}"] = {
        m: {"night_mae": round(float((df[df.hour <= 5][c] - df[df.hour <= 5].y).abs().mean()), 1),
            "midday_mae": round(float((df[df.hour.between(11, 15)][c] - df[df.hour.between(11, 15)].y).abs().mean()), 1),
            "midday_bias": round(float((df[df.hour.between(11, 15)][c] - df[df.hour.between(11, 15)].y).mean()), 1)}
        for m, c in models.items()}

json.dump(R, open(OUT / "time_base_checks.json", "w"), indent=1)
for k, v in R.items():
    if not k.startswith("mae_by_hour"):
        print(k, json.dumps(v))
