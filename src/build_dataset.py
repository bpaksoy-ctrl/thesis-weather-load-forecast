"""Rebuild the modelling table from the raw sources with a correct time base.

Key correction versus the earlier pipeline
------------------------------------------
ENTSO-E's annual "Monthly Hourly Load Values" files give each observation as `DateShort` + `TimeFrom`
(and `DateUTC`). These are UTC. The earlier pipeline read them as Dutch local clock time, which put
demand 1 hour (CET) to 2 hours (CEST) away from its true local hour and from the weather features.

Here load is indexed by true UTC interval start, converted to Europe/Amsterdam, and only then joined to the
HARMONIE target hours and to the local-clock lag lookups. The sample design (1,070 complete 24-hour days)
is unchanged.

Usage: python -m src.build_dataset
"""
from __future__ import annotations

import io
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def read_entsoe_nl(raw: Path = C.RAW) -> pd.Series:
    """Return NL hourly load in MW indexed by true UTC start-of-interval timestamps."""
    parts = []
    for file in sorted((raw / "01_ENTSOE_Origineel").glob("monthly_hourly_load_values_*.csv")):
        with open(file, encoding="utf-8-sig", errors="replace") as handle:
            header = handle.readline()
        sep = "\t" if header.count("\t") > header.count(";") else ";"
        frame = pd.read_csv(file, sep=sep, encoding="utf-8-sig", dtype=str, low_memory=False)
        frame = frame.loc[frame["CountryCode"].str.strip() == "NL", ["DateShort", "TimeFrom", "Value", "Cov_ratio"]].copy()
        parts.append(frame)
    raw_nl = pd.concat(parts, ignore_index=True)
    date_text = raw_nl["DateShort"].str.strip().str.replace("/", "-", regex=False)
    hour = raw_nl["TimeFrom"].str.strip().str.slice(0, 2).astype(int)
    stamp = pd.to_datetime(date_text, format="%d-%m-%Y", utc=True) + pd.to_timedelta(hour, unit="h")
    load = pd.Series(raw_nl["Value"].astype(float).to_numpy(), index=pd.DatetimeIndex(stamp), name="load_mw").sort_index()
    if load.index.has_duplicates:
        raise ValueError("Duplicate UTC stamps in ENTSO-E after using DateShort+TimeFrom.")
    gaps = load.index.to_series().diff().dropna()
    if not (gaps == pd.Timedelta(hours=1)).all():
        raise ValueError("ENTSO-E series is not hourly-continuous in UTC.")
    if (raw_nl["Cov_ratio"].astype(float) != 100).any() or load.isna().any() or (load <= 0).any():
        raise ValueError("Unexpected coverage, missing or non-positive load value.")
    return load


def read_knmi(raw: Path = C.RAW) -> pd.DataFrame:
    """KNMI De Bilt hourly data. HH=1..24 UT is the hourly interval [HH-1, HH]; T is observed at HH UT.

    Returns columns indexed by the observation time `t_end` (UTC).
    """
    frames = []
    for file in sorted((raw / "02_KNMI_Uurmetingen_De_Bilt").glob("uurgeg_260_*.txt")):
        with open(file, encoding="latin-1") as handle:
            lines = handle.read().splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith("# STN,YYYYMMDD"))
        names = [x.strip() for x in lines[start].lstrip("#").split(",")]
        frames.append(pd.read_csv(io.StringIO("\n".join(lines[start + 1:])), header=None, names=names, skipinitialspace=True, low_memory=False))
    knmi = pd.concat(frames, ignore_index=True)
    knmi["t_end"] = pd.to_datetime(knmi["YYYYMMDD"].astype(int).astype(str), format="%Y%m%d", utc=True) + pd.to_timedelta(knmi["HH"], unit="h")
    knmi = knmi.sort_values("t_end").set_index("t_end")
    if knmi.index.has_duplicates or not (knmi.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("KNMI hourly series is not continuous.")
    out = pd.DataFrame({"T_c": knmi["T"] / 10.0, "U_pct": knmi["U"], "Q_j_m2": knmi["Q"] * 1e4})
    return out


def read_harmonie(raw: Path = C.RAW) -> pd.DataFrame:
    h = pd.read_csv(raw / "04_HARMONIE_Uit_GRIB_Geextraheerd" / "harmonie_day_ahead_weather_clean.csv")
    h["target_utc"] = pd.to_datetime(h["target_time_utc"], utc=True)
    h["origin_utc"] = pd.to_datetime(h["forecast_origin_utc"], utc=True)
    if h["target_utc"].duplicated().any():
        raise ValueError("Duplicate HARMONIE target hours.")
    if not ((h["target_utc"] - h["origin_utc"]) / pd.Timedelta(hours=1) == h["lead_hour"]).all():
        raise ValueError("HARMONIE lead_hour does not match origin/target stamps.")
    if not (h["origin_utc"].dt.hour == C.ORIGIN_HOUR_UTC).all():
        raise ValueError("HARMONIE origin is not 06:00 UTC.")
    return h


def local_clock_lookup(load: pd.Series) -> pd.Series:
    """Map (local_date, local_hour) to the load, only for days with exactly 24 unambiguous local hours."""
    local = load.index.tz_convert(C.TZ)
    table = pd.DataFrame({"date": local.strftime("%Y-%m-%d"), "hour": local.hour, "load": load.to_numpy()})
    counts = table.groupby("date")["hour"].agg(["size", "nunique"])
    good = counts.index[(counts["size"] == 24) & (counts["nunique"] == 24)]
    table = table.loc[table["date"].isin(good)]
    return table.set_index(["date", "hour"])["load"]


def build() -> tuple[pd.DataFrame, dict]:
    load = read_entsoe_nl()
    knmi = read_knmi()
    harmonie = read_harmonie()
    lookup = local_clock_lookup(load)
    print(f"ENTSO-E NL: {len(load):,} continuous UTC hours {load.index.min()} to {load.index.max()}")

    t = harmonie[["origin_utc", "target_utc", "lead_hour", "temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2"]].copy()
    local = t["target_utc"].dt.tz_convert(C.TZ)
    t["local_date"] = local.dt.strftime("%Y-%m-%d")
    t["hour"] = local.dt.hour
    t["day_of_week"] = local.dt.dayofweek
    t["month"] = local.dt.month
    t["is_weekend"] = (t["day_of_week"] >= 5).astype(int)
    t["season"] = t["month"].map({12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"})
    t[C.TARGET] = load.reindex(t["target_utc"]).to_numpy()

    # Same LOCAL clock hour k calendar days earlier: at most target-48h, always known at the D-1 06:00 UTC origin.
    dates = pd.to_datetime(t["local_date"])
    for days in C.LAG_DAYS:
        keys = list(zip((dates - pd.Timedelta(days=days)).dt.strftime("%Y-%m-%d"), t["hour"]))
        t[f"demand_lag_{days}d"] = lookup.reindex(keys).to_numpy()

    # Observed KNMI summaries for set B: the observation times D-2 06:00 ... D-1 05:00 UTC, strictly before the origin.
    origins = t.drop_duplicates("origin_utc")["origin_utc"].to_numpy()
    rows = []
    t_values = knmi["T_c"]
    for origin in pd.DatetimeIndex(origins):
        window = t_values.loc[origin - pd.Timedelta(hours=24): origin - pd.Timedelta(hours=1)]
        if len(window) != 24:
            raise ValueError(f"Incomplete KNMI window for origin {origin}")
        rows.append((origin, window.mean(), window.min(), window.max()))
    b = pd.DataFrame(rows, columns=["origin_utc", "temperature_obs_prev24h_mean_c", "temperature_obs_prev24h_min_c", "temperature_obs_prev24h_max_c"])
    t = t.merge(b, on="origin_utc", validate="many_to_one")

    # Post-hoc only (RQ4): observed conditions during the target hour and day. Never predictors.
    obs = knmi.reindex(t["target_utc"] + pd.Timedelta(hours=1))
    t["temperature_obs_target_c"] = obs["T_c"].to_numpy()
    t["relative_humidity_obs_target_pct"] = obs["U_pct"].to_numpy()
    t["solar_radiation_obs_target_j_m2"] = obs["Q_j_m2"].to_numpy()
    daily = t.groupby("local_date")["temperature_obs_target_c"].agg(daily_obs_tmax_c="max", daily_obs_tmin_c="min").reset_index()
    t = t.merge(daily, on="local_date", validate="many_to_one")
    t["candidate_hot_day_ge30C"] = (t["daily_obs_tmax_c"] >= 30.0).astype(int)
    t["candidate_hot_day_ge35C"] = (t["daily_obs_tmax_c"] >= 35.0).astype(int)
    t["candidate_cold_day_le_minus5C"] = (t["daily_obs_tmin_c"] <= -5.1).astype(int)

    # Sample design: complete 24-hour local days with all three lags available.
    needed = C.NUMERIC_LAGS + [C.TARGET]
    complete = t.groupby("local_date")[needed].apply(lambda g: g.notna().all().all())
    n_all = t["local_date"].nunique()
    keep = complete.index[complete]
    t = t.loc[t["local_date"].isin(keep)].copy()
    t = t.sort_values(["local_date", "hour"]).reset_index(drop=True)
    t["target_time_utc"] = t["target_utc"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    t["forecast_origin_utc"] = t["origin_utc"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    t["target_time_local"] = t["target_utc"].dt.tz_convert(C.TZ).astype(str)
    dates = pd.to_datetime(t["local_date"])
    t["working_split"] = np.where(dates >= C.TEST_START, "test", "pretest")

    audit = {
        "rows": int(len(t)), "days": int(t["local_date"].nunique()),
        "first_day": str(t["local_date"].min()), "last_day": str(t["local_date"].max()),
        "harmonie_days_available": int(n_all),
        "days_dropped_for_incomplete_lags": int(n_all - t["local_date"].nunique()),
        "duplicate_target_utc": int(t["target_time_utc"].duplicated().sum()),
        "missing_in_predictors_or_target": int(t[needed + sum(C.WEATHER.values(), [])].isna().sum().sum()),
        "days_with_24_hours": bool((t.groupby("local_date").size() == 24).all()),
        "lead_hour_min": int(t["lead_hour"].min()), "lead_hour_max": int(t["lead_hour"].max()),
        "dropped_days": sorted(set(pd.date_range(C.SAMPLE_START, C.SAMPLE_END).strftime("%Y-%m-%d")) - set(t["local_date"])),
    }
    return t, audit


def main():
    table, audit = build()
    columns = ["forecast_origin_utc", "target_time_utc", "target_time_local", "local_date", "lead_hour", C.TARGET] + C.NUMERIC_LAGS + \
        ["hour", "day_of_week", "month", "is_weekend", "season", "temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2",
         "temperature_obs_prev24h_mean_c", "temperature_obs_prev24h_min_c", "temperature_obs_prev24h_max_c",
         "temperature_obs_target_c", "relative_humidity_obs_target_pct", "solar_radiation_obs_target_j_m2",
         "daily_obs_tmax_c", "daily_obs_tmin_c", "candidate_hot_day_ge30C", "candidate_hot_day_ge35C", "candidate_cold_day_le_minus5C", "working_split"]
    C.MODEL_READY.parent.mkdir(parents=True, exist_ok=True)
    table[columns].to_csv(C.MODEL_READY, index=False, float_format="%.6f")
    audit["sha256"] = hashlib.sha256(C.MODEL_READY.read_bytes()).hexdigest()
    (C.MODEL_READY.parent / "model_ready_v2_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps({k: v for k, v in audit.items() if k != "dropped_days"}, indent=2))
    print("dropped days:", audit["dropped_days"])


if __name__ == "__main__":
    main()
