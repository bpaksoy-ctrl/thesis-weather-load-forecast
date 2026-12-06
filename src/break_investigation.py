"""What changed in the published Dutch load on 1 April 2023?

Post-hoc data audit. It never touches model selection. It compares the ENTSO-E file with three other views:
  * CBS StatLine 84575NED: national monthly net production, imports, exports and solar generation (the only independent source);
  * the ENTSO-E Transparency Platform series as served by the Energy-Charts API (a re-publication of ENTSO-E data, so it can only
    rule out an error in our own processing);
  * the other countries in the same ENTSO-E files.
The mechanism of the change is inferred, not confirmed by the data provider. scripts/cbs_revision_check.py repeats the CBS
comparison with the CBS revision of 13 November 2026.

Network: the two external sources are cached in data/external/. If the cache is absent, they are downloaded once.
Outputs: results/break_investigation/*.csv|json and figures/report/fig15, fig16.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from . import config as C
from . import plot_style as PS
from .build_dataset import read_entsoe_nl

import matplotlib.pyplot as plt  # noqa: E402

EXT = C.EXTERNAL
OUT = C.RESULTS / "break_investigation"
FIG = C.FIGURES / "report"
BREAK_MONTH = pd.Period("2023-04", "M")
YEARS = range(2021, 2025)
COUNTRIES = ["NL", "BE", "DE", "AT", "FR", "DK", "LU", "CH"]


# ---------------------------------------------------------------------------------------------------------------------
def _get(url: str, path):
    if path.exists():
        return json.loads(path.read_text())
    EXT.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=180) as response:
        text = response.read().decode("utf-8")
    path.write_text(text)
    return json.loads(text)


def cbs_monthly() -> pd.DataFrame:
    query = urllib.parse.urlencode({"$filter": "substring(Perioden,0,4) ge '2019'", "$select": "Perioden,NettoProductieTotaal_3,Zonnestroom_15,WindenergieOpLand_13,InvoerTotaal_17,UitvoerTotaal_23,Distributieverliezen_29,NettoVerbruikBerekend_30"})
    data = _get("https://opendata.cbs.nl/ODataApi/odata/84575NED/TypedDataSet?" + query, EXT / "cbs_84575NED_monthly.json")
    frame = pd.DataFrame(data["value"])
    frame = frame[frame["Perioden"].str.contains("MM")].copy()
    frame["month"] = pd.PeriodIndex(frame["Perioden"].str[:4] + "-" + frame["Perioden"].str[-2:], freq="M")
    return frame.set_index("month").sort_index()


def platform_hourly() -> pd.DataFrame:
    """Transparency Platform total load and solar for NL, via Energy-Charts, resampled to hours."""
    parts = []
    for year in YEARS:
        url = f"https://api.energy-charts.info/public_power?country=nl&start={year}-01-01T00:00Z&end={year + 1}-01-01T00:00Z"
        data = _get(url, EXT / f"energy_charts_nl_{year}.json")
        index = pd.to_datetime(data["unix_seconds"], unit="s", utc=True)
        parts.append(pd.DataFrame({p["name"]: p["data"] for p in data["production_types"]}, index=index))
    frame = pd.concat(parts).sort_index()
    frame = frame[~frame.index.duplicated()].apply(pd.to_numeric, errors="coerce")
    return frame.resample("h").mean()


def _ols(X: np.ndarray, y: np.ndarray):
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    residual = y - X @ beta
    s2 = (residual ** 2).sum() / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    r2 = 1 - (residual ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return beta, se, float(r2)


def reconcile_with_cbs(load: pd.Series) -> tuple[pd.DataFrame, dict]:
    months = load.index.tz_convert(C.TZ).tz_localize(None).to_period("M")
    entsoe = load.groupby(months).sum() / 1000.0
    cbs = cbs_monthly()
    t = pd.DataFrame({"entsoe_gwh": entsoe}).join(cbs, how="inner").loc["2021-01":"2024-12"].copy()
    t["cbs_supply_gwh"] = t["NettoProductieTotaal_3"] + t["InvoerTotaal_17"] - t["UitvoerTotaal_23"]
    t["coverage_ratio"] = t["entsoe_gwh"] / t["cbs_supply_gwh"]
    t["gap_gwh"] = t["cbs_supply_gwh"] - t["entsoe_gwh"]
    hours = np.array([p.days_in_month * 24 for p in t.index], dtype=float)
    t["gap_mw"] = t["gap_gwh"] * 1000 / hours
    t["solar_mw"] = t["Zonnestroom_15"] * 1000 / hours
    t["post_break"] = (t.index >= BREAK_MONTH).astype(int)
    x = t[["solar_mw", "post_break"]].to_numpy(float)
    X = np.column_stack([np.ones(len(t)), x[:, 0], x[:, 1], x[:, 0] * x[:, 1]])
    beta, se, r2 = _ols(X, t["gap_mw"].to_numpy(float))
    model = {
        "description": "Monthly regression gap_mw = c + b*solar_mw + d*post + e*post*solar_mw, January 2021 to December 2024. gap = CBS net supply minus ENTSO-E load.",
        "c_pre_mw": float(beta[0]), "c_pre_se": float(se[0]), "b_pre": float(beta[1]), "b_pre_se": float(se[1]),
        "c_shift_mw": float(beta[2]), "c_shift_se": float(se[2]), "b_shift": float(beta[3]), "b_shift_se": float(se[3]), "r2": r2, "n_months": int(len(t)),
        "c_post_mw": float(beta[0] + beta[2]), "b_post": float(beta[1] + beta[3]),
        "coverage_ratio_mar_2023": float(t.loc["2023-03", "coverage_ratio"]), "coverage_ratio_apr_2023": float(t.loc["2023-04", "coverage_ratio"]),
        "gap_mw_mar_2023": float(t.loc["2023-03", "gap_mw"]), "gap_mw_apr_2023": float(t.loc["2023-04", "gap_mw"]),
        "mean_coverage_pre": float(t.loc[t["post_break"] == 0, "coverage_ratio"].mean()), "mean_coverage_post": float(t.loc[t["post_break"] == 1, "coverage_ratio"].mean()),
        "min_coverage_pre": float(t.loc[t["post_break"] == 0, "coverage_ratio"].min()), "max_coverage_pre": float(t.loc[t["post_break"] == 0, "coverage_ratio"].max()),
        "min_coverage_post": float(t.loc[t["post_break"] == 1, "coverage_ratio"].min()), "max_coverage_post": float(t.loc[t["post_break"] == 1, "coverage_ratio"].max()),
    }
    columns = ["entsoe_gwh", "cbs_supply_gwh", "NettoVerbruikBerekend_30", "Distributieverliezen_29", "Zonnestroom_15", "coverage_ratio", "gap_gwh", "gap_mw", "solar_mw", "post_break"]
    return t[columns].rename(columns={"NettoVerbruikBerekend_30": "cbs_net_consumption_gwh", "Distributieverliezen_29": "cbs_distribution_losses_gwh", "Zonnestroom_15": "cbs_solar_gwh"}), model


def compare_with_platform(load: pd.Series) -> tuple[pd.DataFrame, dict]:
    frame = pd.DataFrame({"entsoe_file": load}).join(platform_hourly()[["Load"]], how="inner").loc["2021":"2024"]
    frame["difference"] = frame["Load"] - frame["entsoe_file"]
    months = frame.index.tz_localize(None).to_period("M")
    table = frame.groupby(months).agg(entsoe_file_mean_mw=("entsoe_file", "mean"), platform_mean_mw=("Load", "mean"), mean_difference_mw=("difference", "mean"), mean_abs_difference_mw=("difference", lambda s: s.abs().mean()))
    apart = frame.loc[frame["difference"].abs() > 1.0]
    summary = {"hours_compared": int(len(frame)), "hours_with_abs_difference_over_1_mw": int(len(apart)), "first_hour_apart_utc": str(apart.index.min()), "last_hour_apart_utc_within_2023": str(apart.loc[:"2023"].index.max()),
               "identical_through_utc": str(frame.loc[:apart.index.min()].index[-2]), "mean_abs_difference_sep22_dec31_2023_mw": float(frame.loc["2023-09-22":"2023-12-31", "difference"].abs().mean())}
    return table, summary


def country_control() -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = []
    for year in YEARS:
        path = C.RAW / "01_ENTSOE_Origineel" / f"monthly_hourly_load_values_{year}.csv"
        with open(path, encoding="utf-8-sig", errors="replace") as handle:
            sep = "\t" if handle.readline().count("\t") > 0 else ";"
        frame = pd.read_csv(path, sep=sep, encoding="utf-8-sig", encoding_errors="replace", low_memory=False, usecols=["DateShort", "TimeFrom", "CountryCode", "Value"])
        frame["cc"] = frame["CountryCode"].astype(str).str.strip()
        parts.append(frame[frame["cc"].isin(COUNTRIES)])
    data = pd.concat(parts)
    date_text = data["DateShort"].astype(str).str.strip().str.replace("/", "-", regex=False)
    data["utc"] = pd.to_datetime(date_text + " " + data["TimeFrom"].astype(str).str.strip().str[:5], format="%d-%m-%Y %H:%M", utc=True)
    wide = data.pivot_table(index="utc", columns="cc", values="Value", aggfunc="first").sort_index()
    local = wide.index.tz_convert(C.TZ)
    weekday = local.dayofweek < 5
    rows = []
    for year in (2022, 2023):
        for month in range(4, 10):
            chosen = (local.year == year) & (local.month == month) & weekday
            midday = wide[chosen & (local.hour >= 11) & (local.hour <= 15)].mean()
            night = wide[chosen & (local.hour <= 4)].mean()
            for cc in COUNTRIES:
                rows.append(dict(year=year, month=month, country=cc, midday_mw=midday[cc], night_mw=night[cc]))
    long = pd.DataFrame(rows)
    long["midday_minus_night_mw"] = long["midday_mw"] - long["night_mw"]
    mean = long.groupby(["country", "year"])[["midday_mw", "night_mw", "midday_minus_night_mw"]].mean().unstack("year")
    change = pd.DataFrame({m: mean[m][2023] - mean[m][2022] for m in ("midday_mw", "night_mw", "midday_minus_night_mw")})
    change["midday_minus_night_2022_mw"] = mean["midday_minus_night_mw"][2022]
    change["midday_minus_night_2023_mw"] = mean["midday_minus_night_mw"][2023]
    change["change_pct_of_midday"] = 100 * change["midday_mw"] / mean["midday_mw"][2022]
    change = change.loc[COUNTRIES].rename(columns={"midday_mw": "change_midday_mw", "night_mw": "change_night_mw", "midday_minus_night_mw": "change_midday_minus_night_mw"})
    return change, long


def hour_of_change(load: pd.Series) -> pd.DataFrame:
    local = load.tz_convert(C.TZ)
    frame = pd.DataFrame({"load_mw": local.to_numpy()}, index=local.index)
    frame["load_week_earlier_mw"] = frame["load_mw"].shift(24 * 7)
    frame["difference_mw"] = frame["load_mw"] - frame["load_week_earlier_mw"]
    return frame.loc["2023-03-29":"2023-04-04"]


def daily_midday_summary() -> pd.DataFrame:
    table = pd.read_csv(C.MODEL_READY, low_memory=False)
    table["Q_MJ"] = table["solar_radiation_obs_target_j_m2"] / 1e6
    groups = table.groupby("local_date")
    out = pd.DataFrame({"midday_mw": groups.apply(lambda g: g.loc[g["hour"].between(11, 15), "demand_mw"].mean(), include_groups=False), "night_mw": groups.apply(lambda g: g.loc[g["hour"].between(0, 4), "demand_mw"].mean(), include_groups=False), "solar_MJ_per_m2": groups["Q_MJ"].sum()})
    out["midday_minus_night_mw"] = out["midday_mw"] - out["night_mw"]
    return out.loc["2023-03-13":"2023-04-23"]


# ---------------------------------------------------------------------------------------------------------------------
def figure_cbs(t: pd.DataFrame, model: dict):
    PS.apply_thesis()
    fig, axes = plt.subplots(2, 1, figsize=(PS.W, 5.4))
    ax = axes[0]
    x = t.index.to_timestamp()
    ax.axvspan(pd.Timestamp("2023-04-01"), x.max() + pd.Timedelta(days=31), color="#f0efec", zorder=0)
    ax.axvline(pd.Timestamp("2023-04-01"), color=PS.MUTED, linewidth=1)
    ax.axhline(1, color=PS.GREY, linewidth=1, linestyle=":")
    ax.plot(x, t["coverage_ratio"], color=PS.BLUE, marker="o", markersize=3.5)
    ax.set_ylabel("ENTSO-E load / CBS net supply")
    ax.set_title("A  ENTSO-E load relative to CBS net supply", loc="left")
    ax.annotate("1 April 2023", (pd.Timestamp("2023-04-01"), 0.815), xytext=(6, 0), textcoords="offset points", fontsize=7.5, color=PS.MUTED)
    ax.set_ylim(0.80, 1.04)
    ticks = pd.to_datetime(["2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01"])
    ax.set_xticks(ticks, [d.strftime("%Y") for d in ticks])
    ax = axes[1]
    pre = t[t["post_break"] == 0]
    post = t[t["post_break"] == 1]
    ax.scatter(pre["solar_mw"] / 1000, pre["gap_mw"] / 1000, s=22, color=PS.BLUE, label="Before 1 April 2023", zorder=3, edgecolor="white", linewidth=0.6)
    ax.scatter(post["solar_mw"] / 1000, post["gap_mw"] / 1000, s=22, color=PS.ORANGE, label="From 1 April 2023", zorder=3, edgecolor="white", linewidth=0.6)
    grid = np.array([t["solar_mw"].min(), t["solar_mw"].max()])
    ax.plot(grid / 1000, (model["c_pre_mw"] + model["b_pre"] * grid) / 1000, color=PS.BLUE, linewidth=1.4)
    ax.plot(grid / 1000, (model["c_post_mw"] + model["b_post"] * grid) / 1000, color=PS.ORANGE, linewidth=1.4)
    ax.axhline(0, color=PS.GREY, linewidth=1)
    ax.set_xlabel("CBS solar generation, monthly mean (GW)")
    ax.set_ylabel("CBS supply minus ENTSO-E load (GW)")
    ax.set_title("B  Gap between CBS net supply and ENTSO-E load", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig15_break_cbs.png")
    plt.close(fig)


def march_april_days() -> pd.DataFrame:
    """Weekdays of March and April 2023: midday-minus-night load against observed daily radiation."""
    table = pd.read_csv(C.MODEL_READY, low_memory=False)
    table = table[(table["local_date"] >= "2023-03-01") & (table["local_date"] <= "2023-04-30") & (table["day_of_week"] < 5)].copy()
    table["Q_MJ"] = table["solar_radiation_obs_target_j_m2"] / 1e6
    groups = table.groupby("local_date")
    out = pd.DataFrame({"solar_MJ_per_m2": groups["Q_MJ"].sum(), "midday_mw": groups.apply(lambda g: g.loc[g["hour"].between(11, 15), "demand_mw"].mean(), include_groups=False), "night_mw": groups.apply(lambda g: g.loc[g["hour"].between(0, 4), "demand_mw"].mean(), include_groups=False)})
    out["midday_minus_night_mw"] = out["midday_mw"] - out["night_mw"]
    return out


def figure_controls(change: pd.DataFrame, hours: pd.DataFrame):
    PS.apply_thesis()
    fig, axes = plt.subplots(2, 1, figsize=(PS.W, 5.4))
    ax = axes[0]
    order = change.index.tolist()
    colors = [PS.ORANGE if c == "NL" else PS.GREY for c in order]
    bars = ax.bar(order, change["change_midday_minus_night_mw"], color=colors, width=0.62)
    ax.axhline(0, color=PS.MUTED, linewidth=1)
    for bar, value in zip(bars, change["change_midday_minus_night_mw"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + (70 if value >= 0 else -70), f"{value:+,.0f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=7.5)
    ax.set_ylabel("Change, 2023 minus 2022 (MW)")
    ax.set_ylim(-2400, 3800)
    ax.set_title("A  Midday minus night load, April to September: change 2023 against 2022", loc="left")
    ax = axes[1]
    days = march_april_days()
    days.to_csv(OUT / "march_april_weekdays.csv", float_format="%.1f")
    before = days[days.index < "2023-04-01"]
    after = days[days.index >= "2023-04-01"]
    for part, color, name in ((before, PS.BLUE, "March 2023"), (after, PS.ORANGE, "April 2023")):
        ax.scatter(part["solar_MJ_per_m2"], part["midday_minus_night_mw"] / 1000, s=24, color=color, label=name, zorder=3, edgecolor="white", linewidth=0.6)
        slope, intercept = np.polyfit(part["solar_MJ_per_m2"], part["midday_minus_night_mw"] / 1000, 1)
        grid = np.array([part["solar_MJ_per_m2"].min(), part["solar_MJ_per_m2"].max()])
        ax.plot(grid, intercept + slope * grid, color=color, linewidth=1.4)
    ax.axhline(0, color=PS.GREY, linewidth=1)
    ax.set_xlabel("Observed solar radiation (MJ/m2 per day)")
    ax.set_ylabel("Midday minus night load (GW)")
    ax.set_title("B  Weekdays just before and after the change", loc="left")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig16_break_controls.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    load = read_entsoe_nl()
    t, model = reconcile_with_cbs(load)
    t.to_csv(OUT / "cbs_vs_entsoe_monthly.csv", float_format="%.4f")
    (OUT / "gap_regression.json").write_text(json.dumps(model, indent=2))
    try:
        platform, summary = compare_with_platform(load)
    except OSError as error:   # urllib errors are OSErrors: no cached Energy-Charts files and no network
        summary = {"skipped": "needs data/external/energy_charts_nl_YYYY.json or network access", "error": str(error)}
        print("Transparency Platform comparison skipped:", summary["skipped"])
    else:
        platform.to_csv(OUT / "entsoe_vs_platform_monthly.csv", float_format="%.3f")
        (OUT / "entsoe_vs_platform_summary.json").write_text(json.dumps(summary, indent=2))
    change, long = country_control()
    change.to_csv(OUT / "country_control_apr_sep.csv", float_format="%.1f")
    hours = hour_of_change(load)
    hours.to_csv(OUT / "hourly_around_break.csv", float_format="%.1f")
    daily_midday_summary().to_csv(OUT / "daily_around_break.csv", float_format="%.1f")
    figure_cbs(t, model)
    figure_controls(change, hours)
    print(json.dumps(model, indent=2))
    print(json.dumps(summary, indent=2))
    print(change.round(0).to_string())


if __name__ == "__main__":
    main()
