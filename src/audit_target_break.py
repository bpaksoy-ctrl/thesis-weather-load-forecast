"""Sprint 1 data audit: is the ENTSO-E Dutch load series homogeneous over time?

Descriptive check of the target only (no forecast errors involved). It searches for an abrupt change in the relation between midday net load and
solar radiation, and tabulates the midday-minus-night load by month and by cloudy/sunny days per year.
Writes results/sprint1/target_break_* and figures/sprint1/target_break.png.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C, plot_style as PS
from .build_dataset import read_entsoe_nl, read_knmi

OUT = C.RESULTS / "sprint1"
FIG = C.FIGURES / "sprint1"
SEARCH_START, SEARCH_END = "2022-10-01", "2023-09-30"


def daily_table() -> pd.DataFrame:
    s = read_entsoe_nl()
    local = s.copy()
    local.index = local.index.tz_convert(C.TZ)
    df = pd.DataFrame({"load": local.to_numpy(), "hour": local.index.hour, "dow": local.index.dayofweek, "date": pd.to_datetime(local.index.date)})
    k = read_knmi()["Q_j_m2"]
    k.index = (k.index - pd.Timedelta(hours=1)).tz_convert(C.TZ)
    q = k.groupby(pd.to_datetime(k.index.date)).sum() / 1e6
    out = pd.DataFrame({
        "midday": df[df["hour"].between(11, 15)].groupby("date")["load"].mean(),
        "night": df[df["hour"] < 5].groupby("date")["load"].mean(),
        "dow": df.groupby("date")["dow"].first(),
        "Q_MJ": q,
    }).dropna()
    out["midday_minus_night"] = out["midday"] - out["night"]
    return out


def single_break_scan(t: pd.DataFrame) -> pd.DataFrame:
    x = t[t["dow"] < 5].loc[SEARCH_START:SEARCH_END]

    def sse(a):
        X = np.c_[np.ones(len(a)), a["Q_MJ"].to_numpy()]
        beta, *_ = np.linalg.lstsq(X, a["midday_minus_night"].to_numpy(), rcond=None)
        return float(np.sum((a["midday_minus_night"].to_numpy() - X @ beta) ** 2))

    rows = [dict(break_date=d, sse=sse(x[x.index < d]) + sse(x[x.index >= d])) for d in x.index[15:-15]]
    scan = pd.DataFrame(rows)
    scan["no_break_sse"] = sse(x)
    return scan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    PS.apply_thesis()
    t = daily_table()
    weekdays = t[t["dow"] < 5].copy()
    weekdays["ym"] = weekdays.index.strftime("%Y-%m")
    monthly = weekdays.groupby("ym").agg(midday_minus_night_mw=("midday_minus_night", "mean"), midday_load_mw=("midday", "mean"), night_load_mw=("night", "mean")).reset_index()
    monthly.to_csv(OUT / "target_break_monthly.csv", index=False, float_format="%.1f")
    scan = single_break_scan(t)
    scan.to_csv(OUT / "target_break_scan.csv", index=False, float_format="%.1f")
    best = scan.loc[scan["sse"].idxmin()]

    rows = []
    for year in (2021, 2022, 2023, 2024):
        w = weekdays.loc[f"{year}-04-15":f"{year}-09-15"]
        for name, lo, hi in (("cloudy (<8 MJ/m2/day)", 0, 8), ("intermediate (8-16)", 8, 16), ("sunny (>=16)", 16, 1e9)):
            g = w[(w["Q_MJ"] >= lo) & (w["Q_MJ"] < hi)]
            rows.append(dict(year=year, day_type=name, n_days=int(len(g)), midday_minus_night_mw=g["midday_minus_night"].mean(), midday_load_mw=g["midday"].mean(), night_load_mw=g["night"].mean()))
    by_day_type = pd.DataFrame(rows)
    by_day_type.to_csv(OUT / "target_break_sunny_cloudy.csv", index=False, float_format="%.1f")

    def slope(a, b):
        w = weekdays.loc[a:b]
        return float(np.polyfit(w["Q_MJ"], w["midday_minus_night"], 1)[0])

    def mean_gap(a, b):
        return float(weekdays.loc[a:b, "midday_minus_night"].mean())

    summary = {
        "best_single_break_date_in_held_out_year": str(pd.Timestamp(best["break_date"]).date()),
        "sse_reduction_pct_with_one_break": float(100 * (1 - best["sse"] / best["no_break_sse"])),
        "midday_minus_night_mean_mw_2022_05_to_2022_08": mean_gap("2022-05-01", "2022-08-31"),
        "midday_minus_night_mean_mw_2023_05_to_2023_08": mean_gap("2023-05-01", "2023-08-31"),
        "slope_mw_per_MJ_summer_2022_(Apr-Sep)": slope("2022-04-01", "2022-09-30"),
        "slope_mw_per_MJ_summer_2023_(Apr-Sep)": slope("2023-04-01", "2023-09-30"),
        "search_window": [SEARCH_START, SEARCH_END],
        "note": "Descriptive audit of the published target series. The cause cannot be established from the data; a reporting/definition change by the source is a candidate explanation.",
    }
    (OUT / "target_break_summary.json").write_text(json.dumps(summary, indent=2))

    fig, axes = PS.plt.subplots(2, 1, figsize=(PS.W, 4.9))
    ax = axes[0]
    x = pd.to_datetime(monthly["ym"] + "-01")
    ax.plot(x, monthly["midday_minus_night_mw"], color=PS.BLUE, marker="o", ms=2.5, lw=1.2)
    ax.axhline(0, color=PS.MUTED, lw=0.8)
    ax.axvspan(pd.Timestamp("2022-10-01"), pd.Timestamp("2023-09-30"), color=PS.YELLOW, alpha=0.15, lw=0)
    ax.axvline(pd.Timestamp("2023-04-01"), color=PS.RED, lw=1.2, ls="--")
    ax.set_title("A  Weekday midday minus night load, by month", loc="left")
    ax.set_ylabel("MW")
    ax.text(pd.Timestamp("2022-09-20"), ax.get_ylim()[1] * 0.93, "held-out year", fontsize=7.5, color=PS.MUTED, ha="right")
    ax.text(pd.Timestamp("2023-04-12"), -900, "change\n~1 Apr 2023", fontsize=7.5, color=PS.RED)
    ax = axes[1]
    width = 0.38
    types = list(by_day_type["day_type"].unique())
    yrs = by_day_type["year"].unique()
    for i, dtype, color in ((0, types[0], PS.BLUE), (1, types[2], PS.ORANGE)):
        g = by_day_type[by_day_type["day_type"] == dtype]
        ax.bar(np.arange(len(yrs)) + (i - 0.5) * width, g["midday_minus_night_mw"], width, color=color, label=dtype)
    ax.axhline(0, color=PS.MUTED, lw=0.8)
    ax.set_xticks(np.arange(len(yrs)), yrs)
    ax.set_title("B  Mid-April to mid-September: cloudy and sunny days", loc="left")
    ax.set_ylabel("Midday minus night (MW)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.3)
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "target_break.png")
    print(json.dumps(summary, indent=2))
    print(by_day_type.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
