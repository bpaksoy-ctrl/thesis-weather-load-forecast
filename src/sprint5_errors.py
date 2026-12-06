"""Sprint 5, RQ4: where are forecast errors largest, and where are they systematic?

Uses the stored out-of-sample predictions of the frozen models only: the four validation folds and the held-out year, split at the change in the target on 1 April 2023.
Nothing here refits a model for scoring, tunes a model or changes a selection. Training errors for the generalization table come from refitting the frozen configurations on the same 713 pre-test days.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as st
from statsmodels.stats.diagnostic import het_breuschpagan

from . import config as C
from . import data_utils as D
from . import models as M
from . import sprint5_common as S
from .inference import holm_adjust
from .run_validation import _frozen_params

OUT = C.RESULTS / "sprint5"
GROUPS = {
    "daypart": (list(S.DAYPARTS), "midday 11-15"),
    "day_type": (S.DAY_ORDER, "working day"),
    "season": (["winter", "spring", "summer", "autumn"], None),
    "demand_band": (["low demand", "middle demand", "high demand"], "middle demand"),
    "peak_hour": (["other hours", "top 10% demand"], "other hours"),
    "forecast_band": (["low forecast", "middle forecast", "high forecast"], "middle forecast"),
    "temperature_band": (["cold third", "middle third", "warm third"], "middle third"),
    "extreme_day": (["normal day", "cold day", "hot day"], "normal day"),
    "sky": (["cloudy day", "partly sunny day", "sunny day"], "partly sunny day"),
}


def residual_summary(frame: pd.DataFrame) -> dict:
    e = frame["signed_error"].to_numpy()
    return dict(n_hours=len(e), mean_mw=e.mean(), sd_mw=e.std(ddof=1), skewness=st.skew(e), excess_kurtosis=st.kurtosis(e), p01=np.percentile(e, 1), p05=np.percentile(e, 5), median=np.median(e), p95=np.percentile(e, 95), p99=np.percentile(e, 99), share_abs_over_1000=np.mean(np.abs(e) > 1000), share_abs_over_2000=np.mean(np.abs(e) > 2000))


def lag_autocorrelation(frame: pd.DataFrame, lags=(1, 24, 48, 168)) -> dict:
    series = frame.assign(t=pd.to_datetime(frame["target_time_utc"], utc=True)).set_index("t")["signed_error"].sort_index()
    return {f"acf_{lag}": float(series.corr(series.shift(lag, freq="h"))) for lag in lags}


def mincer_zarnowitz(frame: pd.DataFrame) -> dict:
    y, x = frame[C.TARGET].to_numpy(), sm.add_constant(frame["forecast"].to_numpy())
    fit = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 168})
    test = fit.f_test("const = 0, x1 = 1")
    return dict(mz_intercept=float(fit.params[0]), mz_slope=float(fit.params[1]), mz_slope_lo=float(fit.conf_int()[1, 0]), mz_slope_hi=float(fit.conf_int()[1, 1]), mz_joint_p=float(test.pvalue), mz_r2=float(fit.rsquared))


def heteroskedasticity(frame: pd.DataFrame) -> dict:
    x = sm.add_constant(frame["forecast"].to_numpy() / 1000.0)
    lm, lm_p, _, _ = het_breuschpagan(frame["signed_error"].to_numpy(), x)
    slope = sm.OLS(frame["abs_error"].to_numpy(), x).fit().params[1]
    return dict(bp_lm=float(lm), bp_p=float(lm_p), abs_error_mw_per_gw_forecast=float(slope))


def binned(frame: pd.DataFrame, column: str, q: int = 10) -> pd.DataFrame:
    part = frame.dropna(subset=[column]).copy()
    part["bin"] = pd.qcut(part[column], q=q, duplicates="drop")
    table = part.groupby("bin", observed=True).agg(n_hours=(column, "size"), x_mean=(column, "mean"), bias_mw=("signed_error", "mean"), mae_mw=("abs_error", "mean"), sd_error=("signed_error", "std")).reset_index(drop=True)
    table.insert(0, "feature", column)
    return table


def daily_peak(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for day, g in frame.groupby("local_date"):
        i_true, i_pred = g[C.TARGET].idxmax(), g["forecast"].idxmax()
        rows.append(dict(local_date=day, actual_peak=g.loc[i_true, C.TARGET], forecast_peak=g.loc[i_pred, "forecast"], actual_hour=g.loc[i_true, "hour"], forecast_hour=g.loc[i_pred, "hour"]))
    t = pd.DataFrame(rows)
    t["peak_error"] = t["forecast_peak"] - t["actual_peak"]
    t["timing_error_h"] = t["forecast_hour"] - t["actual_hour"]
    return t


def worst_days(frame: pd.DataFrame, holidays: dict, top: int = 12) -> pd.DataFrame:
    day = frame.groupby("local_date").agg(mae_mw=("abs_error", "mean"), bias_mw=("signed_error", "mean"), tmax=("daily_obs_tmax_c", "first"), tmin=("daily_obs_tmin_c", "first"), solar_mj=("daily_solar_mj", "first"), day_type=("day_type", "first"), period=("period", "first")).reset_index()
    day["weekday"] = pd.to_datetime(day["local_date"]).dt.day_name().str[:3]
    day["holiday"] = day["local_date"].map(holidays).fillna("")
    return day.sort_values("mae_mw", ascending=False).head(top)


def extreme_gains(errors: pd.DataFrame) -> pd.DataFrame:
    """Sprint 2 protocol: WeatherGain = MAE(reference) - MAE(candidate) by extreme group and DifferentialGain against normal days. Day-level paired bootstrap."""
    rows = []
    rng = np.random.default_rng(S.SEED)
    pairs = [("XGBoost A", "XGBoost C"), ("XGBoost C", "XGBoost D"), ("Linear Regression A", "Linear Regression C"), ("Linear Regression C", "Linear Regression D"), ("Random Forest A", "Random Forest C"), ("Random Forest C", "Random Forest D"), ("SARIMA A", "SARIMAX C"), ("SARIMAX C", "SARIMAX D")]
    daily = errors.groupby(["model", "period", "local_date", "extreme_day"], as_index=False)["abs_error"].mean()
    for period_name, periods in (("validation", ["validation"]), ("held-out before change", ["held-out before change"]), ("held-out after change", ["held-out after change"]), ("all out-of-sample days", list(S.PERIODS))):
        d = daily[daily["period"].isin(periods)]
        for ref, cand in pairs:
            w = d[d["model"].isin([ref, cand])].pivot_table(index=["local_date", "extreme_day"], columns="model", values="abs_error").reset_index()
            w["gain"] = w[ref] - w[cand]
            normal = w.loc[w["extreme_day"] == "normal day", "gain"].to_numpy()
            for label in ("cold day", "hot day", "normal day"):
                g = w.loc[w["extreme_day"] == label, "gain"].to_numpy()
                if len(g) == 0:
                    continue
                draws_g = rng.choice(g, size=(5000, len(g)), replace=True).mean(axis=1)
                row = dict(period=period_name, reference=ref, candidate=cand, condition=label, n_days=len(g), gain_mw=g.mean(), gain_lo=np.percentile(draws_g, 2.5), gain_hi=np.percentile(draws_g, 97.5))
                if label != "normal day" and len(normal):
                    draws_n = rng.choice(normal, size=(5000, len(normal)), replace=True).mean(axis=1)
                    diff = draws_g - draws_n
                    row.update(differential_gain_mw=g.mean() - normal.mean(), differential_lo=np.percentile(diff, 2.5), differential_hi=np.percentile(diff, 97.5), p_two_sided=float(min(1.0, 2 * min((diff >= 0).mean(), (diff <= 0).mean()))))
                rows.append(row)
    out = pd.DataFrame(rows)
    mask = out["p_two_sided"].notna()
    out["p_holm"] = np.nan
    for period_name in out["period"].unique():
        m = mask & (out["period"] == period_name)
        out.loc[m, "p_holm"] = holm_adjust(out.loc[m, "p_two_sided"].to_numpy())
    return out


def paired_contrasts(errors: pd.DataFrame) -> pd.DataFrame:
    """Gain of candidate over reference per group: positive means the candidate is better. Same days for both models."""
    pairs = [("XGBoost C", "XGBoost D"), ("XGBoost A", "XGBoost C"), ("SARIMAX D", "XGBoost D"), ("Weekly naive", "XGBoost D"), ("SARIMA A", "SARIMAX D")]
    rows = []
    for period in S.PERIODS:
        e = errors[errors["period"] == period]
        for ref, cand in pairs:
            a, b = e[e["model"] == ref], e[e["model"] == cand]
            for group in ("daypart", "day_type", "season", "demand_band", "sky"):
                levels = GROUPS[group][0]
                days = sorted(e["local_date"].unique())
                rng = np.random.default_rng(S.SEED)
                idx = S.block_indices(len(days), 7, 2000, rng)
                ae_a, n = S.day_matrix(a, group, "abs_error", levels, days)
                ae_b, _ = S.day_matrix(b, group, "abs_error", levels, days)
                with np.errstate(invalid="ignore", divide="ignore"):
                    boot = (ae_a[idx].sum(axis=1) - ae_b[idx].sum(axis=1)) / n[idx].sum(axis=1)
                for j, level in enumerate(levels):
                    pa, pb = a[a[group] == level], b[b[group] == level]
                    if len(pa) == 0:
                        continue
                    rows.append(dict(period=period, reference=ref, candidate=cand, group=group, level=level, n_days=pa["local_date"].nunique(), n_hours=len(pa), gain_mw=pa["abs_error"].mean() - pb["abs_error"].mean(), gain_lo=np.nanpercentile(boot[:, j], 2.5), gain_hi=np.nanpercentile(boot[:, j], 97.5)))
    return pd.DataFrame(rows)


def peak_risk(errors: pd.DataFrame, limits: dict) -> pd.DataFrame:
    """Under-forecast risk in the highest-demand hours. Two definitions: by observed demand (retrospective) and by the model's own forecast (available in advance)."""
    rows = []
    for (model, period), frame in errors[errors["model"].isin(S.KEY_MODELS)].groupby(["model", "period"]):
        for label, mask in (("observed demand in top 10%", frame[C.TARGET] >= limits["demand_q90"]), ("forecast in top 10%", frame["forecast"] >= limits["demand_q90"])):
            part = frame[mask]
            if part.empty:
                continue
            e = part["signed_error"]
            rows.append(dict(model=model, period=period, condition=label, n_hours=len(part), n_days=part["local_date"].nunique(), mae_mw=part["abs_error"].mean(), bias_mw=e.mean(), under_share=(e < 0).mean(), mean_under_given_under_mw=(-e[e < 0]).mean() if (e < 0).any() else np.nan, mean_over_given_over_mw=e[e > 0].mean() if (e > 0).any() else np.nan, share_under_500=(e < -500).mean(), share_under_1000=(e < -1000).mean(), max_under_mw=(-e).max()))
    return pd.DataFrame(rows)


def out_of_range(errors: pd.DataFrame) -> pd.DataFrame:
    """Held-out hours where a day-ahead predictor or the target lies outside the range seen in the 713 pre-test days."""
    table = pd.read_csv(C.MODEL_READY, low_memory=False)
    pre = table[pd.to_datetime(table["local_date"]) < pd.Timestamp(C.TEST_START)]
    rows = []
    held = errors[errors["period"].str.startswith("held-out") & errors["model"].isin(["XGBoost D", "XGBoost C", "XGBoost A", "SARIMAX D", "Polynomial LR D", "Random Forest D"])]
    for feature, label in (("temperature_fcst_c", "forecast temperature"), ("relative_humidity_fcst_pct", "forecast humidity"), ("solar_radiation_fcst_j_m2", "forecast radiation"), (C.TARGET, "observed demand")):
        lo, hi = float(pre[feature].min()), float(pre[feature].max())
        for (model, period), part in held.groupby(["model", "period"]):
            outside = (part[feature] < lo) | (part[feature] > hi)
            rows.append(dict(model=model, period=period, feature=label, pre_test_min=lo, pre_test_max=hi, n_hours=int(len(part)), n_hours_outside=int(outside.sum()), n_days_outside=int(part.loc[outside, "local_date"].nunique()), mae_outside_mw=part.loc[outside, "abs_error"].mean() if outside.any() else np.nan, bias_outside_mw=part.loc[outside, "signed_error"].mean() if outside.any() else np.nan, mae_inside_mw=part.loc[~outside, "abs_error"].mean()))
    return pd.DataFrame(rows)


def late_september_check(errors: pd.DataFrame) -> pd.DataFrame:
    """The ENTSO-E file differs from the current Transparency Platform series from 22 September 2023 (local time). Scores the same forecasts against both versions for those nine days, and reports the after-change MAE without them. The frozen scores are not changed."""
    from .break_investigation import platform_hourly

    platform = platform_hourly()[["Load"]]
    frame = errors[errors["period"] == "held-out after change"].copy()
    frame["utc"] = pd.to_datetime(frame["target_time_utc"], utc=True)
    frame = frame.merge(platform, left_on="utc", right_index=True, how="left", validate="many_to_one")
    rows = []
    for model, part in frame.groupby("model"):
        tail = part[part["local_date"] >= "2023-09-22"]
        rows.append(dict(model=model, n_days_last=tail["local_date"].nunique(), mae_last_vs_file_mw=(tail["forecast"] - tail[C.TARGET]).abs().mean(), mae_last_vs_platform_mw=(tail["forecast"] - tail["Load"]).abs().mean(), mean_abs_file_minus_platform_mw=(tail[C.TARGET] - tail["Load"]).abs().mean(), mae_after_all_mw=part["abs_error"].mean(), mae_after_without_last_mw=part[part["local_date"] < "2023-09-22"]["abs_error"].mean(), n_days_without_last=part[part["local_date"] < "2023-09-22"]["local_date"].nunique()))
    return pd.DataFrame(rows)


def training_errors(limits: dict) -> pd.DataFrame:
    """In-sample errors of the frozen configurations on the 713 pre-test days, for the generalization comparison by group."""
    df = D.load_model_ready()
    tr, _ = D.holdout_frames(df)
    rows = []
    specs = [("XGBoost", "D"), ("XGBoost", "C"), ("Random Forest", "D"), ("Polynomial LR", "D")]
    for family, info in specs:
        name = f"{family} {info}"
        seeds = C.SEEDS if family in ("XGBoost", "Random Forest") else (42,)
        params = _frozen_params(family) if family in ("XGBoost", "Random Forest") else None
        preds = [M.fit_predict(family, info, tr, {"train": tr}, seed=s, params=params, engine="auto")["train"] for s in seeds]
        wide = tr[["local_date", "hour", "target_time_utc", C.TARGET]].copy()
        wide["period"] = "training"
        for s, p in zip(seeds, preds):
            wide[f"{name}|seed{s}"] = p
        rows.append(S.long_errors(wide, [name]))
        print(name, "training fit done", flush=True)
    return S.add_groups(pd.concat(rows, ignore_index=True), limits)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    limits = S.thresholds()
    (OUT / "group_thresholds.json").write_text(json.dumps(limits, indent=2))
    wide = S.load_oos_predictions()
    extra = ["Linear Regression A", "Linear Regression C", "Linear Regression D", "Random Forest A", "Random Forest C", "SARIMAX C"]
    errors = S.add_groups(S.long_errors(wide, S.KEY_MODELS + extra), limits)

    # Residual diagnostics
    rows = []
    bins = []
    for (model, period), frame in errors.groupby(["model", "period"]):
        rows.append(dict(model=model, period=period, **residual_summary(frame), **lag_autocorrelation(frame), **mincer_zarnowitz(frame), **heteroskedasticity(frame)))
        if model in S.KEY_MODELS:
            for column in ("forecast", C.TARGET, "temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2", "t_fcst_error_c", "q_fcst_error_mj"):
                table = binned(frame[(frame["solar_radiation_fcst_j_m2"] > 0)] if column in ("solar_radiation_fcst_j_m2", "q_fcst_error_mj") else frame, column)
                table.insert(0, "period", period)
                table.insert(0, "model", model)
                bins.append(table)
    pd.DataFrame(rows).to_csv(OUT / "residual_diagnostics.csv", index=False, float_format="%.4f")
    pd.concat(bins, ignore_index=True).to_csv(OUT / "residual_bins.csv", index=False, float_format="%.3f")

    # Hour-of-day and month profiles
    hourly = errors.groupby(["model", "period", "hour"], as_index=False).agg(mae_mw=("abs_error", "mean"), bias_mw=("signed_error", "mean"), under_share=("under", "mean"))
    hourly.to_csv(OUT / "errors_by_hour.csv", index=False, float_format="%.3f")
    monthly = errors.groupby(["model", "period", "month"], as_index=False).agg(n_days=("local_date", "nunique"), mae_mw=("abs_error", "mean"), bias_mw=("signed_error", "mean"))
    monthly.to_csv(OUT / "errors_by_month.csv", index=False, float_format="%.3f")

    # Group tables with block-bootstrap intervals and effect sizes
    tables = []
    for period in S.PERIODS + ("held-out year",):
        for model in S.KEY_MODELS:
            frame = errors[(errors["model"] == model) & ((errors["period"] == period) | ((period == "held-out year") & errors["period"].str.startswith("held-out")))]
            for group, (levels, reference) in GROUPS.items():
                present = [v for v in levels if (frame[group] == v).any()]
                ref = reference if reference in present else None
                table = S.group_table(frame, group, present, reference=ref)
                if ref is not None:
                    table["effect_size"] = [S.effect_size(frame, group, v, ref) if v != ref else np.nan for v in table["level"]]
                table.insert(0, "period", period)
                table.insert(0, "model", model)
                tables.append(table)
    group_tables = pd.concat(tables, ignore_index=True)
    group_tables.to_csv(OUT / "group_errors.csv", index=False, float_format="%.3f")

    # Daily peak load
    rows = []
    for (model, period), frame in errors[errors["model"].isin(S.KEY_MODELS)].groupby(["model", "period"]):
        t = daily_peak(frame)
        rows.append(dict(model=model, period=period, n_days=len(t), peak_mae_mw=t["peak_error"].abs().mean(), peak_bias_mw=t["peak_error"].mean(), under_share=(t["peak_error"] < 0).mean(), timing_mae_h=t["timing_error_h"].abs().mean(), timing_exact_share=(t["timing_error_h"] == 0).mean()))
    pd.DataFrame(rows).to_csv(OUT / "daily_peak.csv", index=False, float_format="%.6f")

    # Worst days
    holidays = dict(zip(S.holiday_table()["date"], S.holiday_table()["name"]))
    rows = []
    for model in ("XGBoost D", "SARIMAX D"):
        for scope, frame in (("held-out year", errors[errors["period"].str.startswith("held-out")]), ("validation", errors[errors["period"] == "validation"])):
            t = worst_days(frame[frame["model"] == model], holidays)
            t.insert(0, "scope", scope)
            t.insert(0, "model", model)
            rows.append(t)
    pd.concat(rows, ignore_index=True).to_csv(OUT / "worst_days.csv", index=False, float_format="%.2f")

    # Daily MAE for the calendar view
    daily = errors[errors["model"].isin(["XGBoost D", "SARIMAX D"])].groupby(["model", "local_date", "period"], as_index=False).agg(mae_mw=("abs_error", "mean"), bias_mw=("signed_error", "mean"))
    daily.to_csv(OUT / "daily_errors_key_models.csv", index=False, float_format="%.2f")

    # Under-forecast risk in the highest-demand hours and held-out hours beyond the pre-test range
    peak_risk(errors, limits).to_csv(OUT / "peak_underforecast_risk.csv", index=False, float_format="%.6f")
    out_of_range(errors).to_csv(OUT / "out_of_range_held_out.csv", index=False, float_format="%.3f")
    if (C.EXTERNAL / "energy_charts_nl_2023.json").exists():
        late_september_check(errors).to_csv(OUT / "late_september_data_check.csv", index=False, float_format="%.3f")

    # Sprint 2 extreme-day protocol and paired contrasts by group
    extreme_gains(errors).to_csv(OUT / "extreme_day_weather_gain.csv", index=False, float_format="%.3f")
    paired_contrasts(errors).to_csv(OUT / "paired_contrasts_by_group.csv", index=False, float_format="%.3f")

    # Sensitivity thresholds for weather conditions (Sprint 2 protocol, section 8)
    rows = []
    e = errors[errors["model"].isin(["XGBoost D", "SARIMAX D", "XGBoost A", "XGBoost C", "Linear Regression C", "Linear Regression D", "Polynomial LR D", "Random Forest D"])]
    pre = pd.read_csv(C.MODEL_READY, low_memory=False)
    pre = pre[pd.to_datetime(pre["local_date"]) < pd.Timestamp(C.TEST_START)].groupby("local_date")[["daily_obs_tmax_c", "daily_obs_tmin_c"]].first()
    p95, p05 = float(pre["daily_obs_tmax_c"].quantile(0.95)), float(pre["daily_obs_tmin_c"].quantile(0.05))
    conditions = {"Tmax at least 25 C": e["daily_obs_tmax_c"] >= 25, "Tmin below 0 C": e["daily_obs_tmin_c"] < 0, "Tmax below 0 C": e["daily_obs_tmax_c"] < 0, f"Tmax at least {p95:.2f} C (pre-test 95th percentile)": e["daily_obs_tmax_c"] >= p95, f"Tmin at most {p05:.2f} C (pre-test 5th percentile)": e["daily_obs_tmin_c"] <= p05, "Tmax at least 30 C (primary)": e["daily_obs_tmax_c"] >= 30, "Tmin at most -5.1 C (primary)": e["daily_obs_tmin_c"] <= -5.1, "Any primary extreme": (e["daily_obs_tmax_c"] >= 30) | (e["daily_obs_tmin_c"] <= -5.1)}
    for label, mask in conditions.items():
        part = e[mask]
        for (model, period), g in part.groupby(["model", "period"]):
            rows.append(dict(condition=label, model=model, period=period, n_days=g["local_date"].nunique(), mae_mw=g["abs_error"].mean(), rmse_mw=np.sqrt(g["squared_error"].mean()), bias_mw=g["signed_error"].mean()))
    pd.DataFrame(rows).to_csv(OUT / "weather_condition_sensitivity.csv", index=False, float_format="%.3f")

    # Generalization by group: training, validation, held-out
    train = training_errors(limits)
    rows = []
    allerrs = pd.concat([train, errors[errors["model"].isin(train["model"].unique())]], ignore_index=True)
    for group in ("daypart", "day_type", "demand_band", "peak_hour", "extreme_day", "season"):
        t = allerrs.groupby(["model", "period", group], as_index=False, observed=True).agg(n_days=("local_date", "nunique"), mae_mw=("abs_error", "mean"), bias_mw=("signed_error", "mean")).rename(columns={group: "level"})
        t.insert(2, "group", group)
        rows.append(t)
    pd.concat(rows, ignore_index=True).to_csv(OUT / "generalization_by_group.csv", index=False, float_format="%.3f")

    # Disparity summaries: bounded group loss in Lecture 4
    rows = []
    for (model, period), part in group_tables.groupby(["model", "period"]):
        for group, g in part.groupby("group"):
            usable = g[g["n_days"] >= 5]
            if len(usable) < 2:
                continue
            hi, lo = usable.loc[usable["mae_mw"].idxmax()], usable.loc[usable["mae_mw"].idxmin()]
            rows.append(dict(model=model, period=period, group=group, n_levels=len(usable), worst_level=hi["level"], worst_mae_mw=hi["mae_mw"], best_level=lo["level"], best_mae_mw=lo["mae_mw"], gap_mw=hi["mae_mw"] - lo["mae_mw"], ratio_best_to_worst=lo["mae_mw"] / hi["mae_mw"], max_abs_bias_mw=usable["bias_mw"].abs().max(), bias_range_mw=usable["bias_mw"].max() - usable["bias_mw"].min(), prediction_mean_gap_mw=usable["mean_forecast_mw"].max() - usable["mean_forecast_mw"].min(), actual_mean_gap_mw=usable["mean_actual_mw"].max() - usable["mean_actual_mw"].min()))
    pd.DataFrame(rows).to_csv(OUT / "disparity_summary.csv", index=False, float_format="%.3f")
    print("done")


if __name__ == "__main__":
    main()
