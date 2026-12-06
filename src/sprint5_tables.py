"""Markdown tables for the Sprint 5 report, built directly from the stored result files so that no number is typed by hand.

Run with: python -m src.sprint5_tables
Writes results/sprint5/report_tables.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import sprint5_common as S

R = C.RESULTS / "sprint5"
PERIOD = {"validation": "Validation", "held-out before change": "Before change", "held-out after change": "After change"}
PERIODS = list(PERIOD)


def md(frame: pd.DataFrame) -> str:
    head = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join(" --- " for _ in frame.columns) + "|"
    rows = ["| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + " |" for row in frame.to_numpy()]
    return "\n".join([head, rule] + rows)


def mw(v, sign=False):
    if pd.isna(v):
        return "n/a"
    r = int(round(float(v)))
    text = f"{abs(r):,}"
    if sign and r > 0:
        return f"+{text}"
    if r < 0:
        return f"−{text}"
    return text


def pct(v, digits=0):
    return "n/a" if pd.isna(v) else f"{100 * float(v):.{digits}f}%"


def cell(row):
    return f"{mw(row['mae_mw'])} ({mw(row['bias_mw'], True)})"


def group_grid(g, models, group, levels, with_days=False):
    t = g[(g["group"] == group) & g["model"].isin(models) & g["period"].isin(PERIODS)]
    rows = []
    for level in levels:
        row = {"Group": level}
        for model in models:
            for period in PERIODS:
                x = t[(t["model"] == model) & (t["period"] == period) & (t["level"] == level)]
                key = f"{model}, {PERIOD[period].lower()}"
                row[key] = "n/a" if x.empty else cell(x.iloc[0]) + (f" [{int(x.iloc[0]['n_days'])}]" if with_days else "")
        rows.append(row)
    return pd.DataFrame(rows)


def residuals():
    d = pd.read_csv(R / "residual_diagnostics.csv")
    rows = []
    for model in ("XGBoost D", "SARIMAX D", "Polynomial LR D", "XGBoost C", "Weekly naive"):
        for period in PERIODS:
            x = d[(d["model"] == model) & (d["period"] == period)]
            if x.empty:
                continue
            x = x.iloc[0]
            rows.append({"Model": model, "Period": PERIOD[period], "Mean": mw(x["mean_mw"], True), "SD": mw(x["sd_mw"]), "Skew": f"{x['skewness']:.2f}".replace("-", "−"), "Excess kurtosis": f"{x['excess_kurtosis']:.2f}".replace("-", "−"), "Share of errors above 1 GW": pct(x["share_abs_over_1000"]), "Slope [95% CI]": f"{x['mz_slope']:.2f} [{x['mz_slope_lo']:.2f}, {x['mz_slope_hi']:.2f}]", "Joint p": ("<.001" if x["mz_joint_p"] < 0.001 else f"{x['mz_joint_p']:.3f}"), "ACF lag 24": f"{x['acf_24']:.2f}".replace("-", "−"), "ACF lag 168": f"{x['acf_168']:.2f}".replace("-", "−")})
    return md(pd.DataFrame(rows))


def gaps(g):
    rows = []
    for model in ("XGBoost D", "SARIMAX D"):
        for period in PERIODS:
            for level in ("public holiday", "day next to a holiday"):
                x = g[(g["model"] == model) & (g["period"] == period) & (g["group"] == "day_type") & (g["level"] == level)]
                if x.empty:
                    continue
                x = x.iloc[0]
                es = x["effect_size"]
                rows.append({"Model": model, "Period": PERIOD[period], "Day type": level, "Days": int(x["n_days"]), "MAE": mw(x["mae_mw"]), "Bias": mw(x["bias_mw"], True), "Gap to working days [95% CI]": f"{mw(x['gap_to_reference_mw'], True)} [{mw(x['gap_lo'])}, {mw(x['gap_hi'])}]", "Effect size d": ("n/a" if pd.isna(es) else f"{es:.2f}".replace("-", "−"))})
    return md(pd.DataFrame(rows))


def peak():
    p = pd.read_csv(R / "peak_underforecast_risk.csv")
    rows = []
    for model in ("XGBoost D", "SARIMAX D", "XGBoost C"):
        for period in PERIODS:
            for cond in ("observed demand in top 10%", "forecast in top 10%"):
                x = p[(p["model"] == model) & (p["period"] == period) & (p["condition"] == cond)]
                if x.empty:
                    continue
                x = x.iloc[0]
                rows.append({"Model": model, "Period": PERIOD[period], "Hours selected by": "observed demand" if cond.startswith("observed") else "forecast", "Hours": int(x["n_hours"]), "MAE": mw(x["mae_mw"]), "Bias": mw(x["bias_mw"], True), "Share under-forecast": pct(x["under_share"]), "Mean size when under": mw(x["mean_under_given_under_mw"]), "Share under by >1 GW": pct(x["share_under_1000"])})
    return md(pd.DataFrame(rows))


def daily_peak():
    d = pd.read_csv(R / "daily_peak.csv")
    rows = []
    for model in ("XGBoost D", "SARIMAX D", "XGBoost C", "Weekly naive"):
        for period in PERIODS:
            x = d[(d["model"] == model) & (d["period"] == period)]
            if x.empty:
                continue
            x = x.iloc[0]
            rows.append({"Model": model, "Period": PERIOD[period], "Days": int(x["n_days"]), "Peak MAE": mw(x["peak_mae_mw"]), "Peak bias": mw(x["peak_bias_mw"], True), "Share of peaks under-forecast": pct(x["under_share"]), "Timing MAE (h)": f"{x['timing_mae_h']:.2f}", "Exact peak hour": pct(x["timing_exact_share"])})
    return md(pd.DataFrame(rows))


def extreme(g):
    rows = []
    for period in PERIODS:
        for level in ("normal day", "cold day", "hot day"):
            row = {"Period": PERIOD[period], "Condition": level}
            days = None
            for model in ("XGBoost D", "SARIMAX D", "XGBoost C", "XGBoost A"):
                x = g[(g["model"] == model) & (g["period"] == period) & (g["group"] == "extreme_day") & (g["level"] == level)]
                if x.empty:
                    row[model] = "n/a"
                    continue
                x = x.iloc[0]
                days = int(x["n_days"])
                row[model] = f"{mw(x['mae_mw'])} / {mw(x['rmse_mw'])} ({mw(x['bias_mw'], True)})"
            if days is None:
                continue
            row["Days"] = days
            rows.append(row)
    t = pd.DataFrame(rows)
    return md(t[["Period", "Condition", "Days", "XGBoost D", "SARIMAX D", "XGBoost C", "XGBoost A"]])


def weather_gain():
    e = pd.read_csv(R / "extreme_day_weather_gain.csv")
    rows = []
    for period in ("all out-of-sample days",):
        for ref, cand in (("XGBoost A", "XGBoost C"), ("XGBoost C", "XGBoost D"), ("Random Forest A", "Random Forest C"), ("Random Forest C", "Random Forest D"), ("Linear Regression A", "Linear Regression C"), ("Linear Regression C", "Linear Regression D"), ("SARIMA A", "SARIMAX C"), ("SARIMAX C", "SARIMAX D")):
            row = {"Contrast": f"{ref} to {cand.split(' ')[-1]}" if ref.split(' ')[0] == cand.split(' ')[0] else f"{ref} to {cand}"}
            for cond in ("normal day", "cold day", "hot day"):
                x = e[(e["period"] == period) & (e["reference"] == ref) & (e["candidate"] == cand) & (e["condition"] == cond)].iloc[0]
                row[cond] = f"{mw(x['gain_mw'], True)} [{mw(x['gain_lo'])}, {mw(x['gain_hi'])}]"
                if cond != "normal day":
                    row[f"Differential, {cond}"] = f"{mw(x['differential_gain_mw'], True)} [{mw(x['differential_lo'])}, {mw(x['differential_hi'])}]"
                    p = x["p_holm"]
                    row[f"Holm p, {cond}"] = "<.001" if p < 0.001 else f"{p:.2f}"
            rows.append(row)
    t = pd.DataFrame(rows)
    return md(t[["Contrast", "normal day", "cold day", "Differential, cold day", "Holm p, cold day", "hot day", "Differential, hot day", "Holm p, hot day"]].rename(columns={"normal day": "Gain, 694 normal days", "cold day": "Gain, 10 cold days", "hot day": "Gain, 10 hot days", "Differential, cold day": "Differential, cold", "Differential, hot day": "Differential, hot", "Holm p, cold day": "Holm p", "Holm p, hot day": "Holm p "}))


def sensitivity():
    w = pd.read_csv(R / "weather_condition_sensitivity.csv")
    order = [c for c in w["condition"].unique() if "primary" not in c.lower() or "Any" in c]
    rows = []
    for condition in order:
        for period in PERIODS:
            x = w[(w["condition"] == condition) & (w["period"] == period)]
            if x.empty:
                continue
            row = {"Condition": condition, "Period": PERIOD[period], "Days": int(x["n_days"].iloc[0])}
            for model in ("XGBoost D", "SARIMAX D", "XGBoost C", "XGBoost A"):
                y = x[x["model"] == model].iloc[0]
                row[model] = cell(y)
            rows.append(row)
    return md(pd.DataFrame(rows))


def worst():
    w = pd.read_csv(R / "worst_days.csv")
    rows = []
    for model, scope in (("XGBoost D", "held-out year"), ("SARIMAX D", "held-out year"), ("XGBoost D", "validation")):
        t = w[(w["model"] == model) & (w["scope"] == scope)].sort_values("mae_mw", ascending=False).head(6)
        for _, x in t.iterrows():
            rows.append({"Model": model, "Scope": scope, "Date": x["local_date"], "Weekday": x["weekday"], "MAE": mw(x["mae_mw"]), "Bias": mw(x["bias_mw"], True), "Tmax": f"{x['tmax']:.1f}".replace("-", "−"), "Solar (MJ/m²)": f"{x['solar_mj']:.1f}", "Note": x["holiday"] if isinstance(x["holiday"], str) and x["holiday"] else x["day_type"]})
    return md(pd.DataFrame(rows))


def generalization():
    g = pd.read_csv(R / "generalization_by_group.csv")
    rows = []
    for model in ("XGBoost D",):
        for group, levels in (("daypart", list(S.DAYPARTS)), ("day_type", S.DAY_ORDER), ("demand_band", ["low demand", "middle demand", "high demand"])):
            for level in levels:
                row = {"Group": level}
                vals = {}
                for period, name in (("training", "Training"), ("validation", "Validation"), ("held-out before change", "Before change"), ("held-out after change", "After change")):
                    x = g[(g["model"] == model) & (g["group"] == group) & (g["level"] == level) & (g["period"] == period)]
                    vals[period] = np.nan if x.empty else x["mae_mw"].iloc[0]
                    row[name] = mw(vals[period])
                row["Validation / training"] = f"{vals['validation'] / vals['training']:.2f}"
                row["Before / training"] = f"{vals['held-out before change'] / vals['training']:.2f}"
                row["After / training"] = f"{vals['held-out after change'] / vals['training']:.2f}"
                rows.append(row)
    return md(pd.DataFrame(rows))


def generalization_overall():
    g = pd.read_csv(R / "generalization_by_group.csv")
    weights = {k: len(v) for k, v in S.DAYPARTS.items()}
    rows = []
    for model in ("XGBoost D", "XGBoost C", "Random Forest D", "Polynomial LR D"):
        row = {"Model": model}
        v = {}
        for period, name in (("training", "Training"), ("validation", "Validation"), ("held-out before change", "Before change"), ("held-out after change", "After change")):
            t = g[(g["model"] == model) & (g["group"] == "daypart") & (g["period"] == period)]
            v[period] = sum(t.set_index("level").loc[k, "mae_mw"] * w for k, w in weights.items()) / 24
            row[name] = mw(v[period])
        row["Validation / training"] = f"{v['validation'] / v['training']:.2f}"
        row["After / training"] = f"{v['held-out after change'] / v['training']:.2f}"
        rows.append(row)
    return md(pd.DataFrame(rows))


def disparity():
    d = pd.read_csv(R / "disparity_summary.csv")
    labels = {"daypart": "Part of day", "day_type": "Day type", "demand_band": "Demand band", "season": "Season", "sky": "Sky", "temperature_band": "Temperature third"}
    rows = []
    for model in ("XGBoost D", "SARIMAX D", "XGBoost C"):
        for group, name in labels.items():
            for period in PERIODS:
                x = d[(d["model"] == model) & (d["group"] == group) & (d["period"] == period)]
                if x.empty:
                    continue
                x = x.iloc[0]
                rows.append({"Model": model, "Grouping": name, "Period": PERIOD[period], "Worst group": x["worst_level"], "Worst MAE": mw(x["worst_mae_mw"]), "Best group": x["best_level"], "Gap": mw(x["gap_mw"]), "Best/worst": f"{x['ratio_best_to_worst']:.2f}", "Largest absolute bias": mw(x["max_abs_bias_mw"])})
    return md(pd.DataFrame(rows))


def parity():
    d = pd.read_csv(R / "disparity_summary.csv")
    rows = []
    for model in ("XGBoost D", "SARIMAX D"):
        for period in PERIODS:
            for group in ("daypart", "day_type"):
                x = d[(d["model"] == model) & (d["group"] == group) & (d["period"] == period)].iloc[0]
                rows.append({"Model": model, "Period": PERIOD[period], "Grouping": group.replace("_", " "), "Range of mean forecasts": mw(x["prediction_mean_gap_mw"]), "Range of mean actual demand": mw(x["actual_mean_gap_mw"]), "Range of mean errors": mw(x["bias_range_mw"])})
    return md(pd.DataFrame(rows))


def contrasts():
    c = pd.read_csv(R / "paired_contrasts_by_group.csv")
    rows = []
    for ref, cand, name in (("XGBoost C", "XGBoost D", "Adding humidity and radiation: XGBoost C to D"), ("SARIMAX D", "XGBoost D", "XGBoost D instead of SARIMAX D")):
        for level in list(S.DAYPARTS):
            row = {"Contrast": name, "Part of day": level}
            for period in PERIODS:
                x = c[(c["reference"] == ref) & (c["candidate"] == cand) & (c["group"] == "daypart") & (c["level"] == level) & (c["period"] == period)].iloc[0]
                row[PERIOD[period]] = f"{mw(x['gain_mw'], True)} [{mw(x['gain_lo'])}, {mw(x['gain_hi'])}]"
            rows.append(row)
    return md(pd.DataFrame(rows))


def mitigation():
    m = pd.read_csv(R / "mitigation_scores.csv")
    rows = []
    label = {"none": "Frozen forecast", "rolling same-hour bias correction": "Rolling bias correction", "holiday indicator": "Holiday indicator"}
    for model in ("XGBoost D", "Random Forest D", "Polynomial LR D", "XGBoost C", "SARIMAX D"):
        for mitigation_name in ("none", "rolling same-hour bias correction", "holiday indicator"):
            for period in PERIODS:
                x = m[(m["model"] == model) & (m["mitigation"] == mitigation_name) & (m["period"] == period)]
                if x.empty:
                    continue
                x = x.iloc[0]
                rows.append({"Model": model, "Mitigation": label[mitigation_name], "Period": PERIOD[period], "MAE": mw(x["mae_mw"]), "RMSE": mw(x["rmse_mw"]), "Bias": mw(x["bias_mw"], True), "Worst part of day": mw(x["worst_mae_daypart"]), "Worst day type": mw(x["worst_mae_day_type"]), "Worst demand band": mw(x["worst_mae_demand_band"]), "Largest bias by part of day": mw(x["max_abs_bias_daypart"])})
    return md(pd.DataFrame(rows))


def holiday_groups():
    g = pd.read_csv(R / "mitigation_groups.csv")
    rows = []
    for level in S.DAY_ORDER:
        row = {"Day type": level}
        for period in PERIODS:
            for m, name in (("none", "frozen"), ("rolling same-hour bias correction", "rolling"), ("holiday indicator", "indicator")):
                x = g[(g["model"] == "XGBoost D") & (g["group"] == "day_type") & (g["period"] == period) & (g["level"] == level) & (g["mitigation"] == m)]
                row[f"{PERIOD[period]}, {name}"] = "n/a" if x.empty else mw(x["mae_mw"].iloc[0])
        rows.append(row)
    return md(pd.DataFrame(rows))


def grid():
    g = pd.read_csv(R / "mitigation_bias_correction_grid.csv")
    t = g.groupby(["window_days", "shrink"], as_index=False)[["mae_uncorrected", "mae_corrected", "gain"]].mean()
    return md(pd.DataFrame({"Window (days)": t["window_days"], "Shrinkage": t["shrink"], "Mean validation MAE before": t["mae_uncorrected"].map(mw), "After": t["mae_corrected"].map(mw), "Gain": t["gain"].map(lambda v: mw(v, True))}))


def regional():
    e = pd.read_csv(R / "regional_effects.csv")
    names = {"t_spread_c": "Temperature spread across stations", "q_spread_mj": "Radiation spread across stations", "t_debilt_gap_c": "De Bilt temperature minus national mean", "q_debilt_gap_mj": "De Bilt radiation minus national mean"}
    rows = []
    for scope, label in (("one definition: validation and held-out before change", "Before the change (533 days)"), ("held-out after change", "After the change (181 days)")):
        for predictor, pname in names.items():
            row = {"Period": label, "Daily measure": pname}
            for model in ("XGBoost D", "SARIMAX D", "XGBoost C"):
                x = e[(e["scope"] == scope) & (e["model"] == model) & (e["predictor"] == predictor)].iloc[0]
                row[model] = f"{mw(x['effect_mw_per_sd'], True)} [{mw(x['lo'])}, {mw(x['hi'])}]"
            rows.append(row)
    return md(pd.DataFrame(rows))


def out_of_range():
    o = pd.read_csv(R / "out_of_range_held_out.csv")
    rows = []
    x = o[o["model"] == "XGBoost D"]
    sar = o[o["model"] == "SARIMAX D"]
    for feature in x["feature"].unique():
        a = x[x["feature"] == feature]
        b = sar[sar["feature"] == feature]
        n = int(a["n_hours_outside"].sum())
        days = int(a["n_days_outside"].sum())
        def weighted(t):
            t = t[t["n_hours_outside"] > 0]
            return np.nan if t.empty else float((t["mae_outside_mw"] * t["n_hours_outside"]).sum() / t["n_hours_outside"].sum())
        scale = 1e-6 if "radiation" in feature else 1
        rows.append({"Variable": feature, "Pre-test range": f"{a['pre_test_min'].iloc[0] * scale:.1f} to {a['pre_test_max'].iloc[0] * scale:.1f}", "Held-out hours outside": n, "Days": days, "XGBoost D MAE outside": mw(weighted(a)), "SARIMAX D MAE outside": mw(weighted(b))})
    return md(pd.DataFrame(rows))


def effects(g):
    rows_spec = [("daypart", "night 00-05", "Night against midday"), ("day_type", "public holiday", "Public holiday against working day"), ("day_type", "day next to a holiday", "Day next to a holiday against working day"), ("demand_band", "low demand", "Low against middle demand"), ("demand_band", "high demand", "High against middle demand"), ("peak_hour", "top 10% demand", "Top 10% demand hours against other hours"), ("temperature_band", "warm third", "Warm third against middle third"), ("temperature_band", "cold third", "Cold third against middle third"), ("sky", "sunny day", "Sunny against partly sunny day"), ("sky", "cloudy day", "Cloudy against partly sunny day"), ("extreme_day", "hot day", "Hot against normal day"), ("extreme_day", "cold day", "Cold against normal day")]
    rows = []
    for group, level, label in rows_spec:
        row = {"Contrast": label}
        for model in ("XGBoost D", "SARIMAX D"):
            for period in PERIODS:
                x = g[(g["model"] == model) & (g["period"] == period) & (g["group"] == group) & (g["level"] == level)]
                key = f"{model}, {PERIOD[period].lower()}"
                if x.empty:
                    row[key] = "n/a"
                    continue
                x = x.iloc[0]
                d = "n/a" if pd.isna(x["effect_size"]) else f"{x['effect_size']:.2f}".replace("-", "−")
                row[key] = f"{mw(x['gap_to_reference_mw'], True)} [{mw(x['gap_lo'])}, {mw(x['gap_hi'])}]; d = {d}"
        rows.append(row)
    return md(pd.DataFrame(rows))


def late_september():
    path = R / "late_september_data_check.csv"
    d = pd.read_csv(path)
    rows = []
    for model in ("XGBoost D", "XGBoost C", "SARIMAX D", "Polynomial LR D", "Random Forest D", "Weekly naive"):
        x = d[d["model"] == model].iloc[0]
        rows.append({"Model": model, "MAE, last nine days, against file": mw(x["mae_last_vs_file_mw"]), "MAE, last nine days, against platform": mw(x["mae_last_vs_platform_mw"]), "After-change MAE, all 181 days": mw(x["mae_after_all_mw"]), "After-change MAE, without the last nine days": mw(x["mae_after_without_last_mw"])})
    return md(pd.DataFrame(rows))


def disparity_compact():
    d = pd.read_csv(R / "disparity_summary.csv")
    labels = {"daypart": "Part of day", "day_type": "Day type", "demand_band": "Demand band", "season": "Season", "sky": "Sky", "temperature_band": "Temperature third"}
    out = []
    for model in ("XGBoost D", "SARIMAX D", "XGBoost C"):
        rows = []
        for group, name in labels.items():
            row = {"Grouping": name}
            for period in PERIODS:
                x = d[(d["model"] == model) & (d["group"] == group) & (d["period"] == period)]
                row[PERIOD[period]] = "n/a" if x.empty else f"{x.iloc[0]['worst_level']}: {mw(x.iloc[0]['worst_mae_mw'])}; gap {mw(x.iloc[0]['gap_mw'])}; ratio {x.iloc[0]['ratio_best_to_worst']:.2f}"
            rows.append(row)
        out.append(f"**{model}**\n\n" + md(pd.DataFrame(rows)))
    return "\n\n".join(out)


def mitigation_compact():
    m = pd.read_csv(R / "mitigation_scores.csv")
    roll = "rolling same-hour bias correction"
    rows = []
    for model in ("XGBoost D", "Random Forest D", "Polynomial LR D", "Linear Regression D", "XGBoost C", "SARIMAX D"):
        row = {"Model": model}
        for period in PERIODS:
            a = m[(m["model"] == model) & (m["mitigation"] == "none") & (m["period"] == period)].iloc[0]
            b = m[(m["model"] == model) & (m["mitigation"] == roll) & (m["period"] == period)].iloc[0]
            row[f"MAE, {PERIOD[period].lower()}"] = f"{mw(a['mae_mw'])} → {mw(b['mae_mw'])}"
            row[f"Largest bias by part of day, {PERIOD[period].lower()}"] = f"{mw(a['max_abs_bias_daypart'])} → {mw(b['max_abs_bias_daypart'])}"
        rows.append(row)
    return md(pd.DataFrame(rows))


def fairness_after_mitigation():
    m = pd.read_csv(R / "mitigation_scores.csv")
    rows = []
    label = {"none": "Frozen", "rolling same-hour bias correction": "Rolling correction", "holiday indicator": "Holiday indicator"}
    for mit in label:
        for period in PERIODS:
            x = m[(m["model"] == "XGBoost D") & (m["mitigation"] == mit) & (m["period"] == period)].iloc[0]
            rows.append({"Forecast": label[mit], "Period": PERIOD[period], "MAE": mw(x["mae_mw"]), "Worst part of day": mw(x["worst_mae_daypart"]), "Gap, part of day": mw(x["gap_daypart"]), "Worst day type": mw(x["worst_mae_day_type"]), "Gap, day type": mw(x["gap_day_type"]), "Worst demand band": mw(x["worst_mae_demand_band"]), "Gap, demand band": mw(x["gap_demand_band"])})
    return md(pd.DataFrame(rows))


def main():
    g = pd.read_csv(R / "group_errors.csv")
    two = ["XGBoost D", "SARIMAX D"]
    sections = {
        "Residual diagnostics": residuals(),
        "Part of day": md(group_grid(g, two, "daypart", list(S.DAYPARTS))),
        "Day type": md(group_grid(g, two, "day_type", S.DAY_ORDER, with_days=True)),
        "Holiday gaps": gaps(g),
        "Season": md(group_grid(g, two, "season", ["winter", "spring", "summer", "autumn"], with_days=True)),
        "Demand band": md(group_grid(g, two, "demand_band", ["low demand", "middle demand", "high demand"])),
        "Forecast band": md(group_grid(g, two, "forecast_band", ["low forecast", "middle forecast", "high forecast"])),
        "Peak risk": peak(),
        "Daily peak": daily_peak(),
        "Temperature third": md(group_grid(g, two, "temperature_band", ["cold third", "middle third", "warm third"])),
        "Sky": md(group_grid(g, two, "sky", ["cloudy day", "partly sunny day", "sunny day"], with_days=True)),
        "Extreme days": extreme(g),
        "Weather gain": weather_gain(),
        "Sensitivity": sensitivity(),
        "Worst days": worst(),
        "Effect sizes": effects(g),
        "Late September": late_september(),
        "Generalization by group": generalization(),
        "Generalization overall": generalization_overall(),
        "Out of range": out_of_range(),
        "Disparity": disparity(),
        "Disparity compact": disparity_compact(),
        "Parity": parity(),
        "Contrasts": contrasts(),
        "Mitigation": mitigation(),
        "Mitigation compact": mitigation_compact(),
        "Fairness after mitigation": fairness_after_mitigation(),
        "Holiday groups": holiday_groups(),
        "Correction grid": grid(),
        "Regional": regional(),
    }
    text = "\n\n".join(f"## {k}\n\n{v}" for k, v in sections.items()) + "\n"
    (R / "report_tables.md").write_text(text, encoding="utf-8")
    print(f"Wrote {len(sections)} tables to {R / 'report_tables.md'}")


if __name__ == "__main__":
    main()
