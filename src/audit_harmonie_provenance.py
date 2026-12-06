"""HARMONIE provenance and leakage audit: structure of the extracted files, agreement with the modelling table, time arithmetic and behaviour of the forecasts.

Run with: python -m src.audit_harmonie_provenance
Writes results/harmonie_audit/. Nothing here refits a model or changes a score.
The extraction notebook is not read here because it contains a credential; data/harmonie_notebook_facts.json holds the non-secret facts copied from it.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from . import build_dataset as B
from . import config as C
from .sprint5_common import block_indices

OUT = C.RESULTS / "harmonie_audit"
FOLDER = C.RAW / "04_HARMONIE_Uit_GRIB_Geextraheerd"
NOTEBOOK_FACTS = C.DATA / "harmonie_notebook_facts.json"


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(FOLDER / "harmonie_day_ahead_weather.csv")
    clean = pd.read_csv(FOLDER / "harmonie_day_ahead_weather_clean.csv")
    for frame in (raw, clean):
        frame["origin"] = pd.to_datetime(frame["forecast_origin_utc"], utc=True)
        frame["target"] = pd.to_datetime(frame["target_time_utc"], utc=True)
    return raw, clean


def structure(raw: pd.DataFrame, clean: pd.DataFrame) -> dict:
    h = clean.copy()
    local = h["target"].dt.tz_convert(C.TZ)
    h["date"] = local.dt.strftime("%Y-%m-%d")
    h["hour"] = local.dt.hour
    all_days = pd.date_range(h["date"].min(), h["date"].max(), freq="D").strftime("%Y-%m-%d")
    missing = sorted(set(all_days) - set(h["date"]))
    expected_local = pd.to_datetime(h["target_time_local"], utc=True)
    lead = ((h["target"] - h["origin"]) / pd.Timedelta(hours=1)).round().astype(int)
    origin_date = h["origin"].dt.strftime("%Y-%m-%d")
    previous = (pd.to_datetime(h["date"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    by_origin = h.assign(lead=lead).groupby("origin")["lead"].agg(["min", "max", "size"])
    row_order_dates = h["date"].to_numpy()
    out_of_order = [row_order_dates[i] for i in range(1, len(row_order_dates)) if row_order_dates[i] < row_order_dates[i - 1]]
    last_appended = list(dict.fromkeys(h["date"].tail(72).tolist()))
    tzinfo = local.dt.strftime("%z").map({"+0200": "CEST", "+0100": "CET"})
    return {
        "rows": int(len(h)),
        "origins": int(h["origin"].nunique()),
        "rows_per_origin": sorted(int(v) for v in by_origin["size"].unique()),
        "origin_hours_utc": sorted(int(v) for v in h["origin"].dt.hour.unique()),
        "first_target_local_date": h["date"].min(),
        "last_target_local_date": h["date"].max(),
        "calendar_days_in_range": int(len(all_days)),
        "days_without_rows": missing,
        "duplicate_target_hours": int(h["target"].duplicated().sum()),
        "missing_values": int(h[["temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2"]].isna().sum().sum()),
        "lead_equals_target_minus_origin_all_rows": bool((lead == h["lead_hour"]).all()),
        "lead_min": int(lead.min()), "lead_max": int(lead.max()),
        "origin_date_is_local_target_date_minus_1_all_rows": bool((origin_date == previous).all()),
        "local_time_column_matches_utc_all_rows": bool((expected_local == h["target"]).all()),
        "local_hours_per_day": sorted(int(v) for v in h.groupby("date")["hour"].nunique().unique()),
        "lead_ranges": {f"{a}-{b}": int(n) for (a, b), n in by_origin.groupby(["min", "max"]).size().items()},
        "offset_of_target_hours": {k: int(v) for k, v in tzinfo.value_counts().items()},
        "days_appended_out_of_order": sorted(set(out_of_order)),
        "last_three_days_in_file_order": last_appended,
    }


def raw_versus_clean(raw: pd.DataFrame, clean: pd.DataFrame) -> dict:
    a = raw.set_index("target").sort_index()
    b = clean.set_index("target").sort_index()
    original, cleaned, kept = a["solar_radiation_fcst_j_m2"].to_numpy(), b["solar_radiation_fcst_j_m2"].to_numpy(), b["solar_radiation_fcst_j_m2_raw"].to_numpy()
    negative = original < 0
    return {
        "same_row_set": bool(a.index.equals(b.index)),
        "temperature_max_abs_difference": float((a["temperature_fcst_c"] - b["temperature_fcst_c"]).abs().max()),
        "humidity_max_abs_difference": float((a["relative_humidity_fcst_pct"] - b["relative_humidity_fcst_pct"]).abs().max()),
        "radiation_clean_equals_clip_at_zero": bool(np.array_equal(cleaned, np.clip(original, 0, None))),
        "raw_radiation_copy_kept_in_clean_file": bool(np.array_equal(kept, original)),
        "negative_radiation_rows": int(negative.sum()),
        "share_negative_pct": float(100 * negative.mean()),
        "largest_negative_j_m2": float(original.min()),
        "rows_below_minus_1000_j_m2": int((original < -1000).sum()),
        "median_negative_j_m2": float(np.median(original[negative])),
    }


def project_match(clean: pd.DataFrame) -> dict:
    table = pd.read_csv(C.MODEL_READY, low_memory=False)
    table["target"] = pd.to_datetime(table["target_time_utc"], utc=True)
    m = table.merge(clean, on="target", suffixes=("", "_h"), validate="one_to_one", how="left")
    out = {"rows_in_modelling_table": int(len(table)), "days_in_modelling_table": int(table["local_date"].nunique()), "unmatched_rows": int(m["origin"].isna().sum())}
    for col in ("temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2"):
        diff = (m[col] - m[col + "_h"]).abs()
        out[f"max_abs_difference_{col}"] = float(diff.max())
    out["origin_identical_all_rows"] = bool((pd.to_datetime(m["forecast_origin_utc"], utc=True) == m["origin"]).all())
    out["lead_identical_all_rows"] = bool((m["lead_hour"] == m["lead_hour_h"]).all())
    forbidden = sorted(C.FORBIDDEN_PREDICTORS)
    sets = {info: C.predictors(info)[0] for info in C.WEATHER}
    out["predictors_per_set"] = sets
    out["observed_target_columns_in_any_predictor_set"] = sorted({c for cols in sets.values() for c in cols if c in forbidden or "obs_target" in c or c.startswith("daily_obs")})
    harmonie_days = set(pd.to_datetime(clean["target"]).dt.tz_convert(C.TZ).dt.strftime("%Y-%m-%d"))
    out["harmonie_days_not_in_modelling_table"] = sorted(harmonie_days - set(table["local_date"]))
    return out


def observed_instants() -> pd.DataFrame:
    """KNMI De Bilt observations by valid instant. Temperature and humidity are valid at the end of KNMI hour HH, which is the stored stamp."""
    knmi = B.read_knmi()
    return knmi[["T_c", "U_pct", "Q_j_m2"]]


def junction_test(clean: pd.DataFrame, reps: int = 4000, block: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare forecast error at the end of one run with the start of the next run. Local hour 23 of day D (lead 39 or 40) and local hour 0 of day D+1 (lead 16 or 17) are one hour apart but 23 to 24 lead hours apart."""
    obs = observed_instants()
    h = clean.copy()
    local = h["target"].dt.tz_convert(C.TZ)
    h["date"] = pd.to_datetime(local.dt.strftime("%Y-%m-%d"))
    h["hour"] = local.dt.hour
    specs = {"temperature": ("temperature_fcst_c", "T_c", 1.0), "humidity": ("relative_humidity_fcst_pct", "U_pct", 1.0)}
    rng = np.random.default_rng(2026)
    results, jumps = [], []
    for name, (fcol, ocol, _) in specs.items():
        h["f"] = h[fcol]
        h["o"] = obs[ocol].reindex(h["target"]).to_numpy()
        wide_f = h.pivot(index="date", columns="hour", values="f")
        wide_o = h.pivot(index="date", columns="hour", values="o")
        lead_wide = h.pivot(index="date", columns="hour", values="lead_hour")
        next_day = wide_f.index + pd.Timedelta(days=1)
        valid = wide_f.index[np.isin(next_day, wide_f.index)]
        err = wide_f - wide_o
        pairs = pd.DataFrame({
            "late_error": err.loc[valid, 23].to_numpy(),
            "early_error": err.loc[valid + pd.Timedelta(days=1), 0].to_numpy(),
            "late_lead": lead_wide.loc[valid, 23].to_numpy(),
            "early_lead": lead_wide.loc[valid + pd.Timedelta(days=1), 0].to_numpy(),
            "junction_step_error": ((wide_f.loc[valid + pd.Timedelta(days=1), 0].to_numpy() - wide_f.loc[valid, 23].to_numpy()) - (wide_o.loc[valid + pd.Timedelta(days=1), 0].to_numpy() - wide_o.loc[valid, 23].to_numpy())),
            "within_step_before": ((wide_f.loc[valid, 23].to_numpy() - wide_f.loc[valid, 22].to_numpy()) - (wide_o.loc[valid, 23].to_numpy() - wide_o.loc[valid, 22].to_numpy())),
            "within_step_after": ((wide_f.loc[valid + pd.Timedelta(days=1), 1].to_numpy() - wide_f.loc[valid + pd.Timedelta(days=1), 0].to_numpy()) - (wide_o.loc[valid + pd.Timedelta(days=1), 1].to_numpy() - wide_o.loc[valid + pd.Timedelta(days=1), 0].to_numpy())),
        }, index=valid).dropna()
        n = len(pairs)
        idx = block_indices(n, block, reps, rng)
        d = (pairs["late_error"].abs() - pairs["early_error"].abs()).to_numpy()
        boot = d[idx].mean(axis=1)
        squared = (pairs["late_error"] ** 2 - pairs["early_error"] ** 2).to_numpy()
        results.append(dict(variable=name, n_pairs=n, leads_late=f"{int(pairs['late_lead'].min())}-{int(pairs['late_lead'].max())}", leads_early=f"{int(pairs['early_lead'].min())}-{int(pairs['early_lead'].max())}", mae_late=pairs["late_error"].abs().mean(), mae_early=pairs["early_error"].abs().mean(), rmse_late=np.sqrt((pairs["late_error"] ** 2).mean()), rmse_early=np.sqrt((pairs["early_error"] ** 2).mean()), mae_difference=d.mean(), mae_difference_lo=np.percentile(boot, 2.5), mae_difference_hi=np.percentile(boot, 97.5), effect_dz=d.mean() / d.std(ddof=1), squared_error_difference=squared.mean(), share_late_worse=float((d > 0).mean())))
        within = np.concatenate([pairs["within_step_before"].to_numpy(), pairs["within_step_after"].to_numpy()])
        step_rows = pd.DataFrame({"a": np.abs(pairs["junction_step_error"].to_numpy()), "b": (np.abs(pairs["within_step_before"].to_numpy()) + np.abs(pairs["within_step_after"].to_numpy())) / 2})
        diff = (step_rows["a"] - step_rows["b"]).to_numpy()
        boot_diff = diff[idx].mean(axis=1)
        jumps.append(dict(variable=name, n_pairs=n, mean_abs_step_error_across_runs=step_rows["a"].mean(), mean_abs_step_error_within_run=step_rows["b"].mean(), sd_step_error_across_runs=pairs["junction_step_error"].std(ddof=1), sd_step_error_within_run=within.std(ddof=1), ratio_mean_abs=step_rows["a"].mean() / step_rows["b"].mean(), difference=diff.mean(), difference_lo=np.percentile(boot_diff, 2.5), difference_hi=np.percentile(boot_diff, 97.5)))
    return pd.DataFrame(results), pd.DataFrame(jumps)


def skill_summary(clean: pd.DataFrame) -> dict:
    """Skill of the extracted forecasts against KNMI De Bilt, and two naive baselines that use only data available at the origin."""
    obs = observed_instants()
    h = clean.copy()
    h["t_obs"] = obs["T_c"].reindex(h["target"]).to_numpy()
    h["u_obs"] = obs["U_pct"].reindex(h["target"]).to_numpy()
    # Radiation of the interval [t, t+1) against KNMI's sum over the hour ending at t+1.
    h["q_obs"] = obs["Q_j_m2"].reindex(h["target"] + pd.Timedelta(hours=1)).to_numpy()
    # Persistence: the most recent same-clock observation that is certainly known at the origin, 48 hours before the target.
    h["t_persist"] = obs["T_c"].reindex(h["target"] - pd.Timedelta(hours=48)).to_numpy()
    h["u_persist"] = obs["U_pct"].reindex(h["target"] - pd.Timedelta(hours=48)).to_numpy()
    h["q_persist"] = obs["Q_j_m2"].reindex(h["target"] - pd.Timedelta(hours=47)).to_numpy()
    day = h["q_obs"].gt(0) | h["solar_radiation_fcst_j_m2"].gt(0)
    return {
        "temperature": {"mae": float((h["temperature_fcst_c"] - h["t_obs"]).abs().mean()), "bias": float((h["temperature_fcst_c"] - h["t_obs"]).mean()), "mae_48h_persistence": float((h["t_persist"] - h["t_obs"]).abs().mean()), "correlation": float(h["temperature_fcst_c"].corr(h["t_obs"]))},
        "humidity": {"mae": float((h["relative_humidity_fcst_pct"] - h["u_obs"]).abs().mean()), "bias": float((h["relative_humidity_fcst_pct"] - h["u_obs"]).mean()), "mae_48h_persistence": float((h["u_persist"] - h["u_obs"]).abs().mean()), "correlation": float(h["relative_humidity_fcst_pct"].corr(h["u_obs"]))},
        "radiation_daylight_mj_m2": {"mae": float((h.loc[day, "solar_radiation_fcst_j_m2"] - h.loc[day, "q_obs"]).abs().mean() / 1e6), "bias": float((h.loc[day, "solar_radiation_fcst_j_m2"] - h.loc[day, "q_obs"]).mean() / 1e6), "mae_48h_persistence": float((h.loc[day, "q_persist"] - h.loc[day, "q_obs"]).abs().mean() / 1e6), "correlation": float(h.loc[day, "solar_radiation_fcst_j_m2"].corr(h.loc[day, "q_obs"]))},
    }


def twelve_utc_comparison(clean: pd.DataFrame, facts: dict) -> pd.DataFrame:
    """The 12 UTC test run printed in the notebook has different values from the CSV for the same valid times, so the CSV was not built from that test archive."""
    rows = []
    h = clean.set_index("target")
    for item in facts["12utc_test_values"]:
        when = pd.Timestamp(item["valid_time_utc"])
        if when in h.index:
            rows.append(dict(valid_time_utc=item["valid_time_utc"], lead_in_12utc_run=item["lead"], lead_in_csv=int(h.loc[when, "lead_hour"]), temperature_12utc_run_c=item["temperature_k"] - 273.15, temperature_csv_c=float(h.loc[when, "temperature_fcst_c"]), humidity_12utc_run_pct=item["relative_humidity_fraction"] * 100, humidity_csv_pct=float(h.loc[when, "relative_humidity_fcst_pct"])))
    return pd.DataFrame(rows)


def deadline_arithmetic(clean: pd.DataFrame) -> pd.DataFrame:
    """Hours between the 06:00 UTC run time and the day-ahead deadlines on the issue day D-1."""
    days = pd.to_datetime(clean["origin"].dt.strftime("%Y-%m-%d").drop_duplicates().sort_values())
    noon = days.dt.tz_localize(C.TZ) + pd.Timedelta(hours=12)
    utc_hour = noon.dt.tz_convert("UTC").dt.hour
    t = pd.DataFrame({"issue_day": days.dt.strftime("%Y-%m-%d"), "gate_closure_utc_hour": utc_hour})
    return t.groupby("gate_closure_utc_hour", as_index=False).agg(issue_days=("issue_day", "size")).assign(hours_from_run_to_gate_closure=lambda x: x["gate_closure_utc_hour"] - C.ORIGIN_HOUR_UTC, hours_from_run_to_tso_publication_deadline=lambda x: x["gate_closure_utc_hour"] - 2 - C.ORIGIN_HOUR_UTC)


def fig_issue_day(deadlines: pd.DataFrame) -> None:
    """Timeline of the issue day D-1: run time, indicative delivery and the two day-ahead deadlines."""
    import matplotlib.pyplot as plt

    from . import plot_style as PS

    PS.apply()
    folder = C.FIGURES / "harmonie_audit"
    folder.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.8, 2.9))
    ax.axvspan(6, 8, color=PS.BLUE, alpha=0.13, linewidth=0, label="Model run; delivery after about 2 h is indicative")
    ax.axvline(6, color=PS.BLUE, linewidth=1.8, label="Run time 06:00 UTC (nominal origin)")
    ax.axvline(5, color=PS.GREY, linewidth=1.2, linestyle=(0, (4, 3)), label="Last observation in set B (05:00 UTC)")
    rows = deadlines.sort_values("gate_closure_utc_hour")
    labels = []
    for y, row in zip((1, 0), rows.itertuples()):
        name = "Summer time" if row.gate_closure_utc_hour == 10 else "Winter time"
        labels.append(f"{name}\n{row.issue_days} issue days")
        ax.hlines(y, 4, 12, color="#d9d8d2", linewidth=1.0, zorder=1)
        tso = row.gate_closure_utc_hour - 2
        ax.plot(tso, y, marker="D", markersize=8, color=PS.AQUA, linestyle="none", zorder=3, label="TSO load forecast deadline" if y == 1 else None)
        ax.plot(row.gate_closure_utc_hour, y, marker="o", markersize=9, color=PS.ORANGE, linestyle="none", zorder=3, label="Day-ahead gate closure" if y == 1 else None)
        ax.annotate(f"{tso:02d}:00", (tso, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
        ax.annotate(f"{row.gate_closure_utc_hour:02d}:00", (row.gate_closure_utc_hour, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
    ax.set_yticks([1, 0], labels)
    ax.set_ylim(-0.55, 1.6)
    ax.set_xlim(4, 12)
    ax.set_xticks(range(4, 13), [f"{h:02d}:00" for h in range(4, 13)])
    ax.set_xlabel("Time on the issue day D\u22121 (UTC)")
    ax.grid(False, axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.30), ncol=3, fontsize=7.5)
    fig.savefig(folder / "fig_issue_day_timeline.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw, clean = load()
    facts = json.loads(NOTEBOOK_FACTS.read_text())
    summary = {
        "files_sha256": {"harmonie_day_ahead_weather.csv": sha256(FOLDER / "harmonie_day_ahead_weather.csv"), "harmonie_day_ahead_weather_clean.csv": sha256(FOLDER / "harmonie_day_ahead_weather_clean.csv")},
        "structure": structure(raw, clean),
        "raw_versus_clean": raw_versus_clean(raw, clean),
        "project_match": project_match(clean),
        "skill": skill_summary(clean),
    }
    # The test day printed in the notebook against the delivered file.
    h = clean.set_index("target_time_local")
    printed = facts["06utc_test_day_temperature"]
    matches = [abs(float(h.loc[row["target_time_local"], "temperature_fcst_c"]) - row["temperature_c"]) < 5e-7 for row in printed]
    summary["printed_06utc_test_day"] = {"hours_compared": len(matches), "hours_equal_to_six_decimals": int(sum(matches))}
    junction, steps = junction_test(clean)
    junction.to_csv(OUT / "lead_error_junction_test.csv", index=False, float_format="%.5f")
    steps.to_csv(OUT / "run_splice_step_test.csv", index=False, float_format="%.5f")
    twelve = twelve_utc_comparison(clean, facts)
    twelve.to_csv(OUT / "twelve_utc_test_vs_csv.csv", index=False, float_format="%.4f")
    summary["twelve_utc_test_values_compared"] = int(len(twelve))
    summary["twelve_utc_test_values_equal_to_csv"] = int((np.abs(twelve["temperature_12utc_run_c"] - twelve["temperature_csv_c"]) < 1e-3).sum()) if len(twelve) else 0
    deadline_arithmetic(clean).to_csv(OUT / "day_ahead_deadline_arithmetic.csv", index=False)
    fig_issue_day(deadline_arithmetic(clean))
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str)[:6000])
    print(junction.round(3).T.to_string())
    print(steps.round(3).T.to_string())
    print(twelve.round(2).to_string(index=False))
    print(deadline_arithmetic(clean).to_string(index=False))


if __name__ == "__main__":
    main()
