"""Independent check of the Sprint 5 report numbers.

This script does not import any Sprint 5 module. It reads the stored predictions and the data file directly, rebuilds the groups with plain pandas and compares the results with the numbers printed in the report.
Run from the project root: python verification/check_sprint5.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("THESIS_OUTPUT", str(ROOT)))   # set by run_pipeline.py when the outputs live elsewhere
TARGET = "demand_mw"
FAILS: list[str] = []
N_CHECKS = 0


def check(label: str, value: float, expected: float, tol: float = 0.51) -> None:
    global N_CHECKS
    N_CHECKS += 1
    if not np.isfinite(value) or abs(value - expected) > tol:
        FAILS.append(f"{label}: computed {value:.2f}, report {expected}")


def load() -> pd.DataFrame:
    ml = pd.read_csv(OUT / "results" / "validation" / "ml_predictions.csv")
    sar = pd.read_csv(OUT / "results" / "validation" / "sarima_predictions.csv")
    extra = [c for c in sar.columns if "|" in c or c.startswith("SARIM")]
    val = ml.merge(sar[["local_date", "hour"] + extra], on=["local_date", "hour"], validate="one_to_one")
    test = pd.read_csv(OUT / "results" / "test" / "test_predictions.csv")
    frame = pd.concat([val[[c for c in val.columns if c in test.columns]], test[[c for c in val.columns if c in test.columns]]], ignore_index=True)
    frame["date"] = pd.to_datetime(frame["local_date"])
    frame["period"] = np.select([frame["date"] < "2022-10-01", frame["date"] < "2023-04-01"], ["val", "before"], "after")
    return frame


def errors(frame: pd.DataFrame, model: str) -> pd.DataFrame:
    cols = [c for c in frame.columns if c == model or c.startswith(model + "|")]
    assert cols, model
    pred = frame[cols].to_numpy(float)
    y = frame[TARGET].to_numpy()
    out = frame[["local_date", "date", "hour", "period", TARGET]].copy()
    out["fc"] = pred.mean(axis=1)
    out["e"] = (pred - y[:, None]).mean(axis=1)
    out["ae"] = np.abs(pred - y[:, None]).mean(axis=1)
    return out


def main() -> None:
    frame = load()
    data = pd.read_csv(OUT / "data" / "model_ready_v2.csv", low_memory=False)
    data["date"] = pd.to_datetime(data["local_date"])
    pre = data[data["date"] < "2022-10-01"]
    q33, q67, q90 = pre[TARGET].quantile([1 / 3, 2 / 3, 0.9])
    check("pre-test days", pre["local_date"].nunique(), 713, 0)
    check("demand q33", q33, 10894)
    check("demand q67", q67, 12639)
    check("demand q90", q90, 14795)
    t33, t67 = pre["temperature_obs_target_c"].quantile([1 / 3, 2 / 3])
    check("temperature q33", t33, 7.7, 0.051)
    check("temperature q67", t67, 14.0, 0.051)

    holidays = pd.to_datetime(pd.read_csv(ROOT / "data" / "dutch_public_holidays.csv")["date"])
    hol = set(holidays)
    xgb = errors(frame, "XGBoost D")
    sar = errors(frame, "SARIMAX D")

    # Overall
    for name, e, expected in (("XGB", xgb, {"val": (470.2, 151), "before": (508.2, 181), "after": (732.9, -546)}), ("SARIMAX", sar, {"val": (488.9, 4), "before": (508.8, 34), "after": (382.9, -25)})):
        for period, (mae, bias) in expected.items():
            p = e[e["period"] == period]
            check(f"{name} {period} MAE", p["ae"].mean(), mae, 0.06)
            check(f"{name} {period} bias", p["e"].mean(), bias)
    check("days validation", xgb.loc[xgb["period"] == "val", "local_date"].nunique(), 357, 0)
    check("days before", xgb.loc[xgb["period"] == "before", "local_date"].nunique(), 176, 0)
    check("days after", xgb.loc[xgb["period"] == "after", "local_date"].nunique(), 181, 0)

    # Part of day
    for period, night, midday, bias in (("val", 220, 879, 416), ("before", 278, 960, 424), ("after", 234, 1578, -1508)):
        p = xgb[xgb["period"] == period]
        check(f"night {period}", p.loc[p["hour"].between(0, 5), "ae"].mean(), night)
        check(f"midday {period}", p.loc[p["hour"].between(11, 15), "ae"].mean(), midday)
        check(f"midday bias {period}", p.loc[p["hour"].between(11, 15), "e"].mean(), bias)
    for period, mae, bias in (("val", 996, 6), ("before", 1195, 57), ("after", 491, -46)):
        p = sar[sar["period"] == period]
        check(f"SARIMAX midday {period}", p.loc[p["hour"].between(11, 15), "ae"].mean(), mae)
        check(f"SARIMAX midday bias {period}", p.loc[p["hour"].between(11, 15), "e"].mean(), bias)

    # Day type
    def day_type(d):
        if d in hol:
            return "holiday"
        if d.dayofweek == 5:
            return "sat"
        if d.dayofweek == 6:
            return "sun"
        if (d - pd.Timedelta(days=1)) in hol or (d + pd.Timedelta(days=1)) in hol:
            return "next"
        return "work"
    types = {d: day_type(d) for d in xgb["date"].unique()}
    for e in (xgb, sar):
        e["dtype"] = e["date"].map(types)
    p = xgb[xgb["period"] == "val"]
    check("holiday MAE val", p.loc[p["dtype"] == "holiday", "ae"].mean(), 976)
    check("holiday bias val", p.loc[p["dtype"] == "holiday", "e"].mean(), 866)
    check("holiday days val", p.loc[p["dtype"] == "holiday", "local_date"].nunique(), 11, 0)
    check("working MAE val", p.loc[p["dtype"] == "work", "ae"].mean(), 460)
    check("next-to-holiday MAE val", p.loc[p["dtype"] == "next", "ae"].mean(), 604)
    p = xgb[xgb["period"] == "before"]
    check("holiday MAE before", p.loc[p["dtype"] == "holiday", "ae"].mean(), 1460)
    check("holiday days before", p.loc[p["dtype"] == "holiday", "local_date"].nunique(), 3, 0)
    p = xgb[xgb["period"] == "after"]
    check("holiday MAE after", p.loc[p["dtype"] == "holiday", "ae"].mean(), 780)
    check("working MAE after", p.loc[p["dtype"] == "work", "ae"].mean(), 776)
    check("working bias after", p.loc[p["dtype"] == "work", "e"].mean(), -632)
    p = sar[sar["period"] == "after"]
    check("SARIMAX holiday MAE after", p.loc[p["dtype"] == "holiday", "ae"].mean(), 967)

    # Demand bands
    p = xgb[xgb["period"] == "val"]
    low = p[p[TARGET] < q33]
    check("low demand MAE val", low["ae"].mean(), 575)
    check("low demand bias val", low["e"].mean(), 470)
    p = xgb[xgb["period"] == "after"]
    high = p[p[TARGET] >= q67]
    check("high demand MAE after", high["ae"].mean(), 1132)
    check("high demand bias after", high["e"].mean(), -1038)

    # Top 10% hours
    p = xgb[xgb["period"] == "val"]
    top = p[p[TARGET] >= q90]
    check("top observed n", len(top), 759, 0)
    check("top observed bias", top["e"].mean(), -216)
    check("top observed under share %", 100 * (top["e"] < 0).mean(), 67)
    check("top forecast bias", p.loc[p["fc"] >= q90, "e"].mean(), 66)
    p = xgb[xgb["period"] == "after"]
    top = p[p[TARGET] >= q90]
    check("top observed n after", len(top), 36, 0)
    check("top observed days after", top["local_date"].nunique(), 13, 0)
    check("top observed bias after", top["e"].mean(), -881)

    # Temperature bins, validation and before the change only
    temp = data[["local_date", "hour", "temperature_obs_target_c", "daily_obs_tmax_c", "daily_obs_tmin_c", "solar_radiation_obs_target_j_m2"]]
    merged = xgb.merge(temp, on=["local_date", "hour"], validate="one_to_one")
    one = merged[merged["period"].isin(["val", "before"])]
    check("MAE at or below 0 C", one.loc[one["temperature_obs_target_c"] <= 0, "ae"].mean(), 345)
    check("MAE above 25 C", one.loc[one["temperature_obs_target_c"] > 25, "ae"].mean(), 758)
    daily = merged.groupby("local_date").agg(tmax=("daily_obs_tmax_c", "first"), tmin=("daily_obs_tmin_c", "first"))
    hot = pd.to_datetime(daily.index[daily["tmax"] >= 30]).sort_values()
    cold = pd.to_datetime(daily.index[(daily["tmin"] <= -5.1) & (daily["tmax"] < 30)]).sort_values()
    check("hot days", len(hot), 10, 0)
    check("cold days", len(cold), 10, 0)
    check("hot spells", (pd.Series(hot).diff().dt.days > 3).sum() + 1, 6, 0)
    check("cold spells", (pd.Series(cold).diff().dt.days > 3).sum() + 1, 5, 0)

    # Sunny days
    q = merged.groupby("local_date")["solar_radiation_obs_target_j_m2"].sum() / 1e6
    sunny = set(q.index[q >= 16])
    p = merged[(merged["period"] == "after") & merged["local_date"].isin(sunny)]
    check("sunny MAE after", p["ae"].mean(), 854)
    check("sunny bias after", p["e"].mean(), -724)
    check("sunny days before the change", len(sunny & set(merged.loc[merged["period"] == "before", "local_date"])), 0, 0)

    # Peak timing, like for like
    idx = xgb.groupby("local_date")[TARGET].idxmax()
    peak = xgb.loc[idx, ["date", "hour"]]
    a = peak[(peak["date"] >= "2022-04-01") & (peak["date"] <= "2022-09-30")]
    b = peak[(peak["date"] >= "2023-04-01") & (peak["date"] <= "2023-09-30")]
    check("late peak 2022 %", 100 * (a["hour"] >= 21).mean(), 55)
    check("late peak 2023 %", 100 * (b["hour"] >= 21).mean(), 23)
    check("median peak 2022", a["hour"].median(), 21, 0)
    check("median peak 2023", b["hour"].median(), 17, 0)
    check("daytime peak 2022 %", 100 * a["hour"].between(6, 15).mean(), 5)
    check("daytime peak 2023 %", 100 * b["hour"].between(6, 15).mean(), 28)

    # Rolling correction, written out as an explicit loop per seed
    def corrected_mae(model: str) -> dict:
        cols = [c for c in frame.columns if c == model or c.startswith(model + "|")]
        y = frame.set_index(["date", "hour"])[TARGET]
        seeds = []
        for col in cols:
            s = frame.set_index(["date", "hour"])[col]
            err = s - y
            by_hour = err.unstack("hour")
            calendar = pd.date_range(by_hour.index.min(), by_hour.index.max(), freq="D")
            by_hour = by_hour.reindex(calendar)
            out = {}
            for i, day in enumerate(calendar):
                window = by_hour.iloc[max(0, i - 8):max(0, i - 1)]  # days D-8 to D-2
                valid = window.notna().sum()
                mean = window.mean()
                out[day] = (-0.5 * mean).where(valid >= 3, 0.0)
            correction = pd.DataFrame(out).T.stack()
            correction.index.names = ["date", "hour"]
            corrected = (s + correction.reindex(s.index).fillna(0.0))
            seeds.append((corrected - y).abs())
        ae = pd.concat(seeds, axis=1).mean(axis=1)
        d = ae.index.get_level_values("date")
        return {"val": ae[d < "2022-10-01"].mean(), "before": ae[(d >= "2022-10-01") & (d < "2023-04-01")].mean(), "after": ae[d >= "2023-04-01"].mean()}

    c = corrected_mae("XGBoost D")
    check("corrected XGB val", c["val"], 436)
    check("corrected XGB before", c["before"], 473)
    check("corrected XGB after", c["after"], 555)
    c = corrected_mae("SARIMAX D")
    check("corrected SARIMAX val", c["val"], 513)
    check("corrected SARIMAX before", c["before"], 527)
    check("corrected SARIMAX after", c["after"], 391)

    print(f"{N_CHECKS} checks, {len(FAILS)} differences")
    for line in FAILS:
        print("  DIFFERENCE:", line)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
