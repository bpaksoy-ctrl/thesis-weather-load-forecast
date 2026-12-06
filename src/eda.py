"""Sprint 1 exploratory analysis on the corrected data.

Anything that can inform a modelling decision is computed on the pre-test sample (713 days). The full 1,070-day sample is described only for
data-quality reporting; rows are flagged with their sample.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C, data_utils as D, plot_style as PS
from .build_dataset import read_entsoe_nl

OUT = C.RESULTS / "sprint1"
FIG = C.FIGURES / "sprint1"
OLD_DATA = C.ROOT / "data" / "reference" / "model_ready_v1_misaligned_key_columns.csv.gz"
CONT = ["demand_mw", "demand_lag_2d", "demand_lag_7d", "demand_lag_14d", "temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2"]


def describe(frame, sample):
    rows = []
    for col in CONT:
        s = frame[col]
        rows.append(dict(sample=sample, variable=col, n=int(s.size), mean=s.mean(), sd=s.std(), min=s.min(), q25=s.quantile(.25), median=s.median(), q75=s.quantile(.75), max=s.max(), skew=s.skew()))
    return rows


def acf(values, max_lag):
    x = values - values.mean()
    denom = np.dot(x, x)
    return np.array([np.dot(x[:-k], x[k:]) / denom if k else 1.0 for k in range(max_lag + 1)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    PS.apply_thesis()
    df = D.load_model_ready()
    pre = df[df["date"] < C.TEST_START]
    old = pd.read_csv(OLD_DATA, low_memory=False)
    summary = {}

    # Descriptive statistics and data quality
    rows = describe(df, "full (1,070 days)") + describe(pre, "pre-test (713 days)")
    pd.DataFrame(rows).to_csv(OUT / "descriptive_stats.csv", index=False, float_format="%.3f")
    q1, q3 = df["demand_mw"].quantile([.25, .75])
    iqr = q3 - q1
    outliers = df[(df["demand_mw"] < q1 - 1.5 * iqr) | (df["demand_mw"] > q3 + 1.5 * iqr)]
    summary["iqr_outlier_hours_full"] = int(len(outliers))
    summary["iqr_outlier_share_full_pct"] = float(100 * len(outliers) / len(df))
    load = read_entsoe_nl()
    window = load.loc["2020-10-01":"2023-09-30"]
    delta = window.diff().dropna()
    summary["largest_hour_to_hour_change_mw"] = float(delta.abs().max())
    summary["hour_to_hour_change_p999_mw"] = float(delta.abs().quantile(0.999))
    runs = (window.diff().abs() < 1e-6)
    summary["repeated_identical_consecutive_values"] = int(runs.sum())
    summary["days_in_sample"] = int(df["local_date"].nunique())
    summary["hot_days_full"] = int(df.drop_duplicates("local_date")["candidate_hot_day_ge30C"].sum())
    summary["cold_days_full"] = int(df.drop_duplicates("local_date")["candidate_cold_day_le_minus5C"].sum())
    t = df[df["date"] >= C.TEST_START].drop_duplicates("local_date")
    summary["hot_days_test"] = int(t["candidate_hot_day_ge30C"].sum())
    summary["cold_days_test"] = int(t["candidate_cold_day_le_minus5C"].sum())
    summary["forecast_hours_ge_30C"] = int((df["temperature_fcst_c"] >= 30).sum())
    summary["forecast_hours_ge_35C"] = int((df["temperature_fcst_c"] >= 35).sum())
    summary["forecast_hours_le_minus5C"] = int((df["temperature_fcst_c"] <= -5).sum())

    # Hour-of-day profile: corrected vs old labelling, pre-test weekdays
    new_h = pre[pre["day_of_week"] < 5].groupby("hour")["demand_mw"].mean()
    o = old[pd.to_datetime(old["local_date"]) < C.TEST_START]
    old_h = o[o["day_of_week"] < 5].groupby("hour")["demand_mw"].mean()
    prof = pd.DataFrame({"hour": range(24), "mean_load_mw_corrected_local_clock": new_h.values, "mean_load_mw_old_label": old_h.values})
    prof.to_csv(OUT / "hourly_profile_old_vs_new.csv", index=False, float_format="%.2f")
    summary["peak_hour_corrected_morning"] = int(new_h.loc[5:11].idxmax())
    summary["peak_hour_corrected_evening"] = int(new_h.loc[14:21].idxmax())
    summary["trough_hour_corrected"] = int(new_h.idxmin())
    summary["peak_hour_old_morning"] = int(old_h.loc[5:11].idxmax())
    summary["peak_hour_old_evening"] = int(old_h.loc[14:21].idxmax())
    summary["trough_hour_old"] = int(old_h.idxmin())

    # Autocorrelation on the gap-free UTC hourly series (pre-test only)
    pre_load = load.loc["2020-10-02":"2022-09-30"].to_numpy()
    a = acf(pre_load, 336)
    pd.DataFrame({"lag_h": range(337), "acf": a}).to_csv(OUT / "acf_pretest.csv", index=False, float_format="%.4f")
    summary["acf"] = {str(k): float(a[k]) for k in (1, 24, 48, 168, 336)}

    # Temperature response (pre-test, weekday daytime and all hours)
    pre2 = pre.copy()
    pre2["temp_bin"] = pd.cut(pre2["temperature_fcst_c"], np.arange(-10, 36, 2))
    pre2["temp_mid"] = pre2["temp_bin"].apply(lambda iv: iv.mid if hasattr(iv, "mid") else np.nan).astype(float)
    bins = pre2.groupby("temp_mid", observed=True)["demand_mw"].agg(["mean", "size"]).reset_index()
    bins = bins[bins["size"] >= 30]
    bins.to_csv(OUT / "temperature_binned_demand_pretest.csv", index=False, float_format="%.2f")

    # Correlations (pre-test)
    corr_cols = ["demand_mw", "temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2"]
    corr = pre[corr_cols].corr(method="pearson")
    corr.to_csv(OUT / "correlation_pretest.csv", float_format="%.3f")
    summary["pretest_corr_demand_temperature"] = float(corr.loc["demand_mw", "temperature_fcst_c"])
    summary["pretest_corr_demand_solar"] = float(corr.loc["demand_mw", "solar_radiation_fcst_j_m2"])
    summary["pretest_corr_temp_solar"] = float(corr.loc["temperature_fcst_c", "solar_radiation_fcst_j_m2"])

    # Structural change in the daily profile by year (descriptive, sample flagged)
    d2 = df.copy()
    d2["year_q"] = d2["date"].dt.to_period("Q").astype(str)
    d2["month_i"] = d2["date"].dt.month
    d2["sample"] = np.where(d2["date"] < C.TEST_START, "pre-test", "held-out year")
    mid = d2[(d2["month_i"].isin([5, 6, 7, 8])) & (d2["hour"].between(11, 15)) & (d2["day_of_week"] < 5)]
    summer_mid = mid.groupby(mid["date"].dt.year).agg(mean_load_mw=("demand_mw", "mean"), mean_solar_MJ=("solar_radiation_fcst_j_m2", lambda s: s.mean() / 1e6), days=("local_date", "nunique")).reset_index().rename(columns={"date": "year"})
    summer_mid.to_csv(OUT / "summer_midday_load_by_year.csv", index=False, float_format="%.2f")

    (OUT / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # Figures
    fig = PS.plt.figure(figsize=(PS.W, 4.6))
    gs = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(range(24), new_h.values / 1000, color=PS.BLUE, marker="o", label="Corrected local clock")
    ax.plot(range(24), old_h.values / 1000, color=PS.ORANGE, marker="o", label="Earlier labelling (UTC read as local time)")
    ax.set_title("A  Mean weekday load by hour", loc="left")
    ax.set(xlabel="Local hour (pre-test days)", ylabel="Load (GW)")
    ax.set_xticks(range(0, 24, 3))
    ax.set_ylim(top=ax.get_ylim()[1] + 0.9)
    ax.legend(loc="upper center", ncol=2)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(bins["temp_mid"], bins["mean"] / 1000, color=PS.BLUE, marker="o")
    ax.set_title("B  Mean load by forecast temperature", loc="left")
    ax.set(xlabel="Forecast temperature, 2 \u00b0C bins (\u00b0C)", ylabel="Load (GW)")
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(range(337), a, color=PS.BLUE, lw=1.2)
    for k, lab in ((24, "24 h"), (168, "1 week"), (336, "2 weeks")):
        ax.axvline(k, color=PS.GREY, lw=0.7, ls="--")
        ax.text(k - 4, 0.03, lab, fontsize=7.5, color=PS.MUTED, ha="right")
    ax.set_title("C  Autocorrelation of hourly load", loc="left")
    ax.set(xlabel="Lag (hours)", ylabel="Autocorrelation")
    ax.set_ylim(-0.05, 1.02)
    fig.tight_layout()
    fig.savefig(FIG / "eda_core.png")

    fig, axes = PS.plt.subplots(1, 2, figsize=(9.0, 3.2))
    ax = axes[0]
    for season, color in (("winter", PS.BLUE), ("spring", PS.AQUA), ("summer", PS.ORANGE), ("autumn", PS.YELLOW)):
        g = pre[pre["season"] == season].groupby("hour")["demand_mw"].mean() / 1000
        ax.plot(g.index, g.values, color=color, label=season.capitalize())
    ax.set(title="A. Load by hour and season (pre-test)", xlabel="Local hour", ylabel="GW")
    ax.set_xticks(range(0, 24, 3))
    ax.legend(ncol=2, fontsize=7)
    ax = axes[1]
    g = pre.groupby("day_of_week")["demand_mw"].mean() / 1000
    ax.bar(range(7), g.values, color=PS.BLUE, width=0.7)
    ax.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set(title="B. Mean load by day of week (pre-test)", ylabel="GW")
    ax.set_ylim(0, g.max() * 1.15)
    fig.tight_layout()
    fig.savefig(FIG / "eda_calendar.png")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
