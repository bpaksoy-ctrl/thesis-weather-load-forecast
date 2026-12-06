"""Sprint 1 audit: how are the ENTSO-E timestamps to be read? Three independent lines of evidence.

1. Comparison with OPSD's UTC-stamped copy of the Dutch load (2019-2020).
2. Physical clock test: the weekday morning ramp should sit at a fixed LOCAL hour across the DST switches.
3. Solar cross-lag: the fall in net demand during sunny hours should coincide with radiation (lag 0) on a correct time base.

Writes results/sprint1/time_audit_*.csv and figures/sprint1/time_audit.png.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C, plot_style as PS
from .build_dataset import read_entsoe_nl

OUT = C.RESULTS / "sprint1"
FIG = C.FIGURES / "sprint1"
OLD_DATA = C.ROOT / "data" / "reference" / "model_ready_v1_misaligned_key_columns.csv.gz"


def opsd_evidence(load: pd.Series) -> pd.DataFrame:
    o = pd.read_csv(C.RAW / "03_OPSD_Raw" / "time_series_60min_singleindex.csv", usecols=["utc_timestamp", "NL_load_actual_entsoe_transparency"], low_memory=False)
    o["t"] = pd.to_datetime(o["utc_timestamp"], utc=True)
    s = o.set_index("t")["NL_load_actual_entsoe_transparency"].dropna()
    common = load.index.intersection(s.index)
    rows = []
    for per, idx in pd.Series(common, index=common).groupby(common.to_period("M")):
        t = idx.index
        rec = {"month": str(per)}
        for lag in (-2, -1, 0, 1, 2):
            shifted = load.reindex(t + pd.Timedelta(hours=lag)).to_numpy()
            rec[f"mae_mw_shift_{lag:+d}h"] = float(np.nanmean(np.abs(shifted - s.reindex(t).to_numpy())))
        rows.append(rec)
    return pd.DataFrame(rows)


def ramp_evidence(load: pd.Series) -> pd.DataFrame:
    local = load.copy()
    local.index = local.index.tz_convert(C.TZ)

    def ramp(hours, values):
        prof = pd.Series(values).groupby(np.asarray(hours)).mean().sort_index()
        lo, hi = prof.loc[[2, 3, 4]].min(), prof.loc[[8, 9, 10]].max()
        mid = (lo + hi) / 2
        for h in range(1, 12):
            if prof.loc[h] < mid <= prof.loc[h + 1]:
                return h + (mid - prof.loc[h]) / (prof.loc[h + 1] - prof.loc[h])
        return np.nan

    rows = []
    for yr in range(2019, 2025):
        for month, name in ((3, "spring"), (10, "autumn")):
            days = pd.date_range(f"{yr}-{month:02d}-01", periods=31)
            sunday = days[days.dayofweek == 6][-1]
            for label, a, b in (("before", sunday - pd.Timedelta(days=28), sunday - pd.Timedelta(days=1)), ("after", sunday + pd.Timedelta(days=1), sunday + pd.Timedelta(days=28))):
                utc = load[(load.index.tz_localize(None) >= a) & (load.index.tz_localize(None) <= b + pd.Timedelta(hours=23))]
                utc = utc[utc.index.dayofweek < 5]
                loc = local[(local.index.tz_localize(None) >= a) & (local.index.tz_localize(None) <= b + pd.Timedelta(hours=23))]
                loc = loc[loc.index.dayofweek < 5]
                rows.append(dict(year=yr, switch=name, window=label, ramp_label_clock=ramp(utc.index.hour, utc.values), ramp_local_clock=ramp(loc.index.hour, loc.values)))
    t = pd.DataFrame(rows)
    wide = t.pivot_table(index=["year", "switch"], columns="window", values=["ramp_label_clock", "ramp_local_clock"])
    out = pd.DataFrame({
        "jump_label_clock_h": wide[("ramp_label_clock", "after")] - wide[("ramp_label_clock", "before")],
        "jump_local_clock_h": wide[("ramp_local_clock", "after")] - wide[("ramp_local_clock", "before")],
    }).reset_index()
    return out


def solar_evidence(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    def corr(df):
        d = df.copy()
        d["date"] = pd.to_datetime(d["local_date"])
        d = d[(d["date"] >= "2021-05-01") & (d["date"] <= "2022-09-30") & d["month"].isin([5, 6, 7, 8])].sort_values(["local_date", "hour"]).copy()
        d["res"] = d["demand_mw"] - d.groupby(["hour", "day_of_week"])["demand_mw"].transform("mean")
        d["res"] = d["res"] - d.groupby("local_date")["res"].transform("mean")
        return [float(d["res"].corr(d.groupby("local_date")["solar_radiation_fcst_j_m2"].shift(h))) for h in range(-4, 5)]
    return pd.DataFrame({"solar_lead_hours": list(range(-4, 5)), "corr_old_misaligned": corr(old), "corr_new_corrected": corr(new)})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    PS.apply()
    load = read_entsoe_nl()
    new = pd.read_csv(C.MODEL_READY, low_memory=False)
    old = pd.read_csv(OLD_DATA, low_memory=False)

    op = opsd_evidence(load)
    op.to_csv(OUT / "time_audit_opsd_by_month.csv", index=False, float_format="%.2f")
    good = op[op["month"] < "2020-09"]          # In Sep-2020 OPSD itself deviates from the current ENTSO-E file at any shift.
    op_summary = {f"mean_mae_mw_shift_{k:+d}h": float(good[f"mae_mw_shift_{k:+d}h"].mean()) for k in (-2, -1, 0, 1, 2)}

    ramp = ramp_evidence(load)
    ramp.to_csv(OUT / "time_audit_dst_ramp.csv", index=False, float_format="%.3f")
    sol = solar_evidence(old, new)
    sol.to_csv(OUT / "time_audit_solar_cross_lag.csv", index=False, float_format="%.4f")

    summary = {
        "opsd_mean_mae_by_shift_2019_01_to_2020_08": op_summary,
        "mean_abs_ramp_jump_label_clock_h": float(ramp["jump_label_clock_h"].abs().mean()),
        "mean_abs_ramp_jump_local_clock_h": float(ramp["jump_local_clock_h"].abs().mean()),
        "best_solar_lead_old_h": int(sol.loc[sol["corr_old_misaligned"].idxmin(), "solar_lead_hours"]),
        "best_solar_lead_new_h": int(sol.loc[sol["corr_new_corrected"].idxmin(), "solar_lead_hours"]),
    }
    (OUT / "time_audit_summary.json").write_text(json.dumps(summary, indent=2))

    # Share of hours where the old demand value differs from the corrected one
    merged = old.merge(new, on="target_time_utc", suffixes=("_old", "_new"), validate="one_to_one")
    summary["share_of_rows_changed"] = float((np.abs(merged["demand_mw_old"] - merged["demand_mw_new"]) > 0.01).mean())
    summary["mean_abs_change_mw"] = float((merged["demand_mw_old"] - merged["demand_mw_new"]).abs().mean())
    (OUT / "time_audit_summary.json").write_text(json.dumps(summary, indent=2))

    fig, axes = PS.plt.subplots(1, 3, figsize=(11.2, 3.3))
    ax = axes[0]
    shifts = [-2, -1, 0, 1, 2]
    ax.plot(shifts, [op_summary[f"mean_mae_mw_shift_{k:+d}h"] for k in shifts], marker="o", color=PS.BLUE)
    ax.set_xticks(shifts)
    ax.set(title="A. ENTSO-E file vs OPSD (UTC)", xlabel="Hours added to the ENTSO-E label", ylabel="Mean |difference| (MW)")
    ax.annotate("exact match at 0 h", xy=(0, 0.3), xytext=(-1.7, 260), arrowprops=dict(arrowstyle="-", color=PS.MUTED, lw=0.8), color=PS.MUTED, fontsize=8)
    ax = axes[1]
    x = np.arange(len(ramp))
    w = 0.38
    ax.bar(x - w / 2, ramp["jump_label_clock_h"], w, color=PS.ORANGE, label="Old labels (UTC read as local)")
    ax.bar(x + w / 2, ramp["jump_local_clock_h"], w, color=PS.BLUE, label="True local clock")
    ax.axhline(0, color=PS.MUTED, lw=0.8)
    ax.set_xticks(x, [f"{str(r.year)[2:]}{r.switch[0]}" for r in ramp.itertuples()], fontsize=7)
    ax.set(title="B. Morning ramp jump at DST switch", ylabel="Change in ramp time (hours)", xlabel="Year and switch (a = autumn, s = spring)")
    ax.set_ylim(-1.85, 2.1)
    ax.legend(loc="upper center", ncol=2, fontsize=7)
    ax = axes[2]
    ax.plot(sol["solar_lead_hours"], sol["corr_old_misaligned"], color=PS.ORANGE, marker="o", label="Old data")
    ax.plot(sol["solar_lead_hours"], sol["corr_new_corrected"], color=PS.BLUE, marker="o", label="Corrected data")
    ax.axvline(0, color=PS.MUTED, lw=0.8, ls="--")
    ax.set_xticks(range(-4, 5))
    ax.set(title="C. Net demand vs forecast solar, summer", xlabel="Solar leads demand label by (hours)", ylabel="Correlation")
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "time_audit.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
