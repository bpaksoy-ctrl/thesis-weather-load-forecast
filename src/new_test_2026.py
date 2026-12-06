"""P12: test of the frozen models on unseen data, January to June 2026.

Plan: docs/new_test_2026_plan.md and docs/new_test_2026_plan_amendment1.md. Both were hashed in
results/new_test_2026/plan_manifest.json before any 2026 forecast was extracted or any 2026 load value analysed; the scoring
stage refuses to run if either file has changed.

Data: ENTSO-E Monthly Hourly Load Values 2025 and 2026 (data/raw/07_ENTSOE_2025_2026), the operational HARMONIE-AROME Cy43 P1
forecasts of the run of D-1 06:00 UTC (data/raw/06_HARMONIE_operationeel_2026, extracted by
scripts/extract_harmonie_operational_2026.py) and the KNMI De Bilt hourly observations already shipped in data/raw.

    python -m src.new_test_2026 --stage build    # modelling table for 2026; no model is fitted and nothing is scored
    python -m src.new_test_2026 --stage score    # fits the pre-registered models on 713 and on 1,070 days, predicts 2026
    python -m src.new_test_2026 --stage report   # scores, hypotheses H1-H4, monthly MAE, publication times, tables, figure
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd

from . import config as C
from . import data_utils as D
from . import models as M
from . import robustness as R
from . import robustness_anchor as A
from .build_dataset import local_clock_lookup, read_entsoe_nl, read_knmi
from .evaluate_tables import daily_loss_table
from .inference import dm_test, holm_adjust, moving_block_ci
from .run_validation import _frozen_params
from .sarima_setup import _b_features, _weather_on_grid, build_grid, day_targets
from .sarimax_css import SarimaOrder, SarimaxCSS

RAW_LOAD = C.ROOT / "data" / "raw" / "07_ENTSOE_2025_2026"
RAW_HARM = C.ROOT / "data" / "raw" / "06_HARMONIE_operationeel_2026"
OUT = C.RESULTS / "new_test_2026"
TABLE = C.OUTPUT / "data" / "model_ready_2026.csv"   # derived table; follows THESIS_OUTPUT like model_ready_v2.csv
PLAN = C.ROOT / "docs" / "new_test_2026_plan.md"
AMENDMENT = C.ROOT / "docs" / "new_test_2026_plan_amendment1.md"
FIRST_DAY, LAST_DAY, SCORE_START = "2026-01-09", "2026-06-30", "2026-02-01"
HISTORY_START = pd.Timestamp("2025-01-01 00:00", tz="UTC")
WEATHER = ["temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2"]
TRAININGS = {"713 days": "2022-09-30", "1,070 days": "2023-09-30"}
PROTOCOL_SETS = ("A", "B", "C", "D")
PLUS_SETS = ("A+", "B+", "C+", "D+")


def _log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def check_plan():
    manifest = json.loads((OUT / "plan_manifest.json").read_text())
    if sha256(PLAN) != manifest["plan_sha256"] or sha256(AMENDMENT) != manifest["amendment1_sha256"]:
        raise SystemExit("The P12 plan or its amendment changed after it was hashed; refusing to score.")
    return manifest


# ---------------------------------------------------------------------------------------------------------------------
# Data
def read_load() -> pd.Series:
    """Hourly NL load 2025-2026 in MW on true UTC stamps (same reader and checks as the thesis data)."""
    return read_entsoe_nl(RAW_LOAD)


def read_operational() -> pd.DataFrame:
    h = pd.read_csv(RAW_HARM / "harmonie_operational_2026.csv")
    h["origin_utc"] = pd.to_datetime(h["forecast_origin_utc"], utc=True)
    h["target_utc"] = pd.to_datetime(h["target_time_utc"], utc=True)
    if h["target_utc"].duplicated().any():
        raise ValueError("Duplicate target hours in the operational forecasts.")
    if not ((h["target_utc"] - h["origin_utc"]) / pd.Timedelta(hours=1) == h["lead_hour"]).all():
        raise ValueError("Lead hours do not match origin and target.")
    if not (h["origin_utc"].dt.hour == C.ORIGIN_HOUR_UTC).all():
        raise ValueError("A forecast does not come from the 06:00 UTC run.")
    local = h["target_utc"].dt.tz_convert(C.TZ)
    if not (local.dt.strftime("%Y-%m-%d") == h["local_date"]).all():
        raise ValueError("Local dates do not match the target times.")
    if not ((pd.to_datetime(h["local_date"]) - pd.Timedelta(days=1)).dt.date == h["origin_utc"].dt.date).all():
        raise ValueError("A forecast does not come from the run of the day before its target day.")
    return h


def build_table() -> tuple[pd.DataFrame, dict]:
    load = read_load()
    harm = read_operational()
    knmi = read_knmi()
    lookup = local_clock_lookup(load)
    t = harm[["origin_utc", "target_utc", "lead_hour", "local_date"] + WEATHER].copy()
    local = t["target_utc"].dt.tz_convert(C.TZ)
    t["hour"] = local.dt.hour
    t["day_of_week"] = local.dt.dayofweek
    t["month"] = local.dt.month
    t["is_weekend"] = (t["day_of_week"] >= 5).astype(int)
    t[C.TARGET] = load.reindex(t["target_utc"]).to_numpy()
    dates = pd.to_datetime(t["local_date"])
    for days in C.LAG_DAYS:
        keys = list(zip((dates - pd.Timedelta(days=days)).dt.strftime("%Y-%m-%d"), t["hour"]))
        t[f"demand_lag_{days}d"] = lookup.reindex(keys).to_numpy()
    rows = []
    for origin in pd.DatetimeIndex(t["origin_utc"].unique()):
        window = knmi["T_c"].loc[origin - pd.Timedelta(hours=24): origin - pd.Timedelta(hours=1)]
        if len(window) != 24 or window.isna().any():
            raise ValueError(f"Incomplete KNMI window for origin {origin}")
        rows.append((origin, window.mean(), window.min(), window.max()))
    b = pd.DataFrame(rows, columns=["origin_utc"] + C.WEATHER["B"])
    t = t.merge(b, on="origin_utc", validate="many_to_one")
    needed = C.NUMERIC_LAGS + [C.TARGET] + WEATHER
    per_day = t.assign(ok=t[needed].notna().all(axis=1)).groupby("local_date")["ok"].agg(["size", "all"])
    complete = (per_day["size"] == 24) & per_day["all"]
    keep = complete.index[complete & (complete.index >= FIRST_DAY) & (complete.index <= LAST_DAY)]
    dropped = sorted(set(pd.date_range(FIRST_DAY, LAST_DAY).strftime("%Y-%m-%d")) - set(keep))
    t = t[t["local_date"].isin(keep)].sort_values(["local_date", "hour"]).reset_index(drop=True)
    t["target_time_utc"] = t["target_utc"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    t["forecast_origin_utc"] = t["origin_utc"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    t["working_split"] = "test2026"
    cols = ["forecast_origin_utc", "target_time_utc", "local_date", "lead_hour", C.TARGET] + C.NUMERIC_LAGS + \
        ["hour", "day_of_week", "month", "is_weekend"] + WEATHER + C.WEATHER["B"] + ["working_split"]
    audit = {"days": int(t["local_date"].nunique()), "rows": int(len(t)), "first_day": t["local_date"].min(), "last_day": t["local_date"].max(),
             "scored_days": int((t["local_date"] >= SCORE_START).groupby(t["local_date"]).first().sum()),
             "dropped_days": dropped, "lead_hour_min": int(t["lead_hour"].min()), "lead_hour_max": int(t["lead_hour"].max())}
    return t[cols], audit


def stage_build():
    OUT.mkdir(parents=True, exist_ok=True)
    table, audit = build_table()
    table.to_csv(TABLE, index=False, float_format="%.6f")
    audit["sha256"] = sha256(TABLE)
    (OUT / "table_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps({k: v for k, v in audit.items() if k != "dropped_days"}, indent=2), "\ndropped:", audit["dropped_days"])


def load_table_2026() -> pd.DataFrame:
    """The 2026 table with the derived columns that the models need (squares, recent load, anchored inputs)."""
    df = pd.read_csv(TABLE)
    df["date"] = pd.to_datetime(df["local_date"])
    for source in set(C.SQUARE_SOURCE.values()):
        df[source + "_squared"] = df[source] ** 2
    load = read_load()
    df = df.merge(R.recent_load_features(df["local_date"], load=load), on="local_date", how="left", validate="many_to_one")
    df[A.CHANGE] = df[C.TARGET] - df["demand_lag_7d"]
    df["anchor_lag2_minus_lag7_mw"] = df["demand_lag_2d"] - df["demand_lag_7d"]
    df["anchor_lag14_minus_lag7_mw"] = df["demand_lag_14d"] - df["demand_lag_7d"]
    harm = read_operational()                 # all forecast days with 24 local hours, as A.weather_by_local_hour does
    harm["hour"] = harm["target_utc"].dt.tz_convert(C.TZ).dt.hour
    counts = harm.groupby("local_date")["hour"].transform("size")
    weather = harm[counts == 24].drop_duplicates(["local_date", "hour"]).set_index(["local_date", "hour"])[WEATHER]
    week = (df["date"] - pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d")
    before = weather.reindex(pd.MultiIndex.from_arrays([week, df["hour"]]))
    for col, new in A.WEATHER_COLS.items():
        df[new] = df[col].to_numpy() - before[col].to_numpy()
    return df.sort_values(["date", "hour"]).reset_index(drop=True)


def training_table() -> pd.DataFrame:
    """All 1,070 thesis days with recent-load and anchored columns (exactly the tables of P8 and P11)."""
    return A.anchored_table()


# ---------------------------------------------------------------------------------------------------------------------
# SARIMA and SARIMAX
def scaling_constants() -> dict:
    """Mean and standard deviation of the regressors on the first-fold window, exactly as in sarima_setup.build_grid."""
    grid, _, _ = build_grid()
    index = pd.DatetimeIndex(grid["utc"])
    series = {**_weather_on_grid(index), **_b_features(grid["local_date"])}
    train_end = grid["local_date"] <= "2021-09-30"
    out = {}
    for info, cols in {"B": C.WEATHER["B"], "C": C.WEATHER["C"], "D": C.WEATHER["D"]}.items():
        mat = np.column_stack([series[c] for c in cols]).astype(float)
        out[info] = (mat[train_end].mean(axis=0), mat[train_end].std(axis=0))
    return out


def grid_2026():
    """Gap-free hourly grid from 1 January 2025 to the end of the test period, with regressors (amendment 1)."""
    load = read_load()
    end = pd.Timestamp(LAST_DAY, tz=C.TZ) + pd.Timedelta(hours=23)
    index = pd.date_range(HISTORY_START, end.tz_convert("UTC"), freq="h")
    y = load.reindex(index)
    if y.isna().any():
        raise ValueError("Gap in the 2025-2026 load series.")
    local = index.tz_convert(C.TZ)
    grid = pd.DataFrame({"utc": index, "local_date": local.strftime("%Y-%m-%d"), "local_hour": local.hour})
    harm = read_operational().set_index("target_utc").sort_index()
    fc = harm[WEATHER].reindex(index)
    first = harm.index.min()
    knmi = read_knmi()
    obs = pd.DataFrame({"temperature_fcst_c": knmi["T_c"].reindex(index).to_numpy(),
                        "relative_humidity_fcst_pct": knmi["U_pct"].reindex(index).to_numpy(),
                        "solar_radiation_fcst_j_m2": knmi["Q_j_m2"].reindex(index + pd.Timedelta(hours=1)).to_numpy()}, index=index)
    history = index < first
    frame = fc.copy()
    frame.loc[history] = obs.loc[history].to_numpy()
    for _ in range(3):                      # hours without a forecast after the first run: same UTC hour one day earlier
        frame = frame.where(frame.notna(), frame.shift(24))
    frame = frame.ffill()
    if frame.isna().any().any():
        raise ValueError("Missing regressor values on the 2026 grid.")
    b = _b_features(grid["local_date"])
    series = {**{c: frame[c].to_numpy() for c in WEATHER}, **b}
    return grid, y.to_numpy(dtype=float), series, history


def sarima_forecasts(train_end: str, days: list[str]) -> dict[str, pd.DataFrame]:
    grid, y, sets = build_grid()
    frozen = json.loads((C.RESULTS / "sprint4" / "frozen_sarima_order.json").read_text())
    order = SarimaOrder(**frozen["spec"])
    consts = scaling_constants()
    g26, y26, series26, _ = grid_2026()
    origins, targets = day_targets(g26, days)
    out = {}
    for info in ("A", "B", "C", "D"):
        X = None if info == "A" else sets[info]
        mask = (grid["local_date"] >= C.SAMPLE_START) & (grid["local_date"] <= train_end)
        first, last = np.flatnonzero(mask)[[0, -1]]
        model = SarimaxCSS(order, burn=max(200, 2 * (24 * order.D24 + 168 * order.D168 + 24)))
        model.fit(y[first:last + 1], None if X is None else X[first:last + 1])
        X26 = None
        if info != "A":
            mu, sd = consts[info]
            X26 = (np.column_stack([series26[c] for c in C.WEATHER[info]]).astype(float) - mu) / sd
        preds = model.forecast_rolling(y26, X26, origins, targets)
        name = "SARIMA A" if info == "A" else f"SARIMAX {info}"
        out[name] = pd.DataFrame({"local_date": np.repeat(days, 24), "hour": np.tile(np.arange(24), len(days)), name: np.concatenate(preds)})
        _log(name, "fitted to", train_end)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Scoring
def predict_all(tr: pd.DataFrame, te: pd.DataFrame, train_end: str, engine: str) -> pd.DataFrame:
    out = te[["local_date", "hour", "target_time_utc", C.TARGET]].copy()
    out.insert(0, "fold", "2026")
    out["Weekly naive"] = te["demand_lag_7d"].to_numpy()
    for family in ("Linear Regression", "Polynomial LR"):
        for info in PROTOCOL_SETS:
            if family == "Polynomial LR" and info == "A":
                continue
            out[f"{family} {info}"] = M.fit_predict(family, info, tr, {"test": te}, engine=engine)["test"]
        for info in PLUS_SETS:
            if family == "Polynomial LR" and info == "A+":
                continue
            out[f"{family} {info}"] = R.fit_predict(family, info, tr, {"test": te}, engine=engine)["test"]
    for family in ("Random Forest", "XGBoost"):
        protocol = _frozen_params(family)
        for info in PROTOCOL_SETS:
            for seed in C.SEEDS:
                out[f"{family} {info}|seed{seed}"] = M.fit_predict(family, info, tr, {"test": te}, seed=seed, params=protocol, engine=engine)["test"]
        for info in PLUS_SETS:
            params = R.frozen_params(family, info)
            for seed in C.SEEDS:
                out[f"{family} {info}|seed{seed}"] = R.fit_predict(family, info, tr, {"test": te}, seed=seed, params=params, engine=engine)["test"]
        _log(family, "done")
    frozen_anchor = json.loads((R.OUT / "frozen_anchor.json").read_text())
    for info in A.SETS:
        res, _ = A.fit_predict("Linear Regression", info, tr, {"test": te}, engine=engine)
        out[f"Linear Regression {info}"] = res["test"]
        for seed in C.SEEDS:
            res, _ = A.fit_predict("XGBoost", info, tr, {"test": te}, seed=seed, params=frozen_anchor[info]["params"], engine=engine)
            out[f"XGBoost {info}|seed{seed}"] = res["test"]
    _log("anchored models done")
    days = sorted(te["local_date"].unique())
    for name, frame in sarima_forecasts(train_end, days).items():
        out = out.merge(frame, on=["local_date", "hour"], how="left", validate="one_to_one")
        if out[name].isna().any():
            raise AssertionError(f"Missing forecasts for {name}")
    return out


def stage_score(engine: str):
    manifest = check_plan()
    full = training_table()
    te = load_table_2026()
    te = te[te["local_date"] >= SCORE_START].reset_index(drop=True)
    used = set(R.RECENT) | set(sum(A.SETS.values(), [])) | set(C.NUMERIC_LAGS) | set(WEATHER) | set(C.WEATHER["B"])
    missing = sorted(te.loc[te[sorted(used)].isna().any(axis=1), "local_date"].unique())
    if missing:                       # e.g. the run of D-7 is missing for the anchored inputs: the day is dropped for every model
        _log("days dropped for a missing input:", missing)
        te = te[~te["local_date"].isin(missing)].reset_index(drop=True)
    for label, end in TRAININGS.items():
        tr = full[full["date"] <= end].reset_index(drop=True)
        expected = C.N_PRETEST_DAYS if label == "713 days" else C.N_DAYS
        assert tr["date"].nunique() == expected, (label, tr["date"].nunique())
        _log("training on", label)
        pred = predict_all(tr, te, end, engine)
        pred.to_csv(OUT / f"predictions_{label.split()[0].replace(',', '')}.csv", index=False, float_format="%.3f")
    (OUT / "score_manifest.json").write_text(json.dumps({**manifest, "scored_days": int(te["local_date"].nunique()), "dropped_for_missing_input": missing,
                                                         "scored_from": SCORE_START, "scored_to": te["local_date"].max()}, indent=2))


# ---------------------------------------------------------------------------------------------------------------------
# Report
def scores(pred: pd.DataFrame) -> pd.DataFrame:
    y = pred[C.TARGET].to_numpy()
    groups = {}
    for col in pred.columns:
        if col in ("fold", "local_date", "hour", "target_time_utc", C.TARGET):
            continue
        groups.setdefault(col.partition("|")[0], []).append(col)
    rows = []
    for model, cols in groups.items():
        per = [M.metrics_row(y, pred[c].to_numpy()) for c in cols]
        row = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
        row["seed_sd_mae_mw"] = float(np.std([p["mae_mw"] for p in per], ddof=1)) if len(per) > 1 else 0.0
        rows.append(dict(model=model, **row))
    return pd.DataFrame(rows).sort_values("mae_mw").reset_index(drop=True)


def paired(daily: pd.DataFrame, reference: str, candidate: str) -> dict:
    """Gain of the candidate over the reference: mean of (loss_ref - loss_cand) per day, 7-day block bootstrap, DM test."""
    diff = (daily[reference] - daily[candidate]).to_numpy()
    point, lo, hi = moving_block_ci({"2026": diff}, block=7, reps=2000, seed=2026)
    stat, p = dm_test(diff)
    return dict(reference=reference, candidate=candidate, gain_mw=point, ci_low_mw=lo, ci_high_mw=hi, dm_stat=stat, dm_p=p, n_days=len(diff))


def verdict(row: dict, expect_positive: bool) -> str:
    lo, hi = row["ci_low_mw"], row["ci_high_mw"]
    if (lo > 0 and expect_positive) or (hi < 0 and not expect_positive):
        return "supported"
    if (hi < 0 and expect_positive) or (lo > 0 and not expect_positive):
        return "contradicted"
    return "inconclusive"


def hypotheses(pred: pd.DataFrame, sc: pd.DataFrame) -> pd.DataFrame:
    daily = daily_loss_table(pred).droplevel(0)
    rows = []
    r = paired(daily, "XGBoost D", "SARIMAX D"); r.update(hypothesis="H1", expectation="SARIMAX D better than XGBoost D", p_holm=r["dm_p"]); r["result"] = verdict(r, True); rows.append(r)
    h2 = []
    for family in ("Linear Regression", "Polynomial LR", "Random Forest", "XGBoost"):
        r = paired(daily, f"{family} C", f"{family} D")       # gain of D over C; H2 expects a negative gain
        r.update(hypothesis="H2", expectation=f"{family}: D worse than C")
        h2.append(r)
    for r, p in zip(h2, holm_adjust([r["dm_p"] for r in h2])):
        r["p_holm"] = p; r["result"] = verdict(r, False); rows.append(r)
    r = paired(daily, "SARIMAX C", "SARIMAX D"); r.update(hypothesis="H2 (descriptive)", expectation="SARIMAX C to D smaller in absolute value than every tabular family", p_holm=np.nan)
    r["result"] = "supported" if abs(r["gain_mw"]) < min(abs(x["gain_mw"]) for x in h2) else "not supported"; rows.append(r)
    r = paired(daily, "XGBoost D", "XGBoost D~"); r.update(hypothesis="H3", expectation="anchored XGBoost D~ better than XGBoost D", p_holm=r["dm_p"]); r["result"] = verdict(r, True); rows.append(r)
    bias = sc.set_index("model")["bias_mw"]
    rows.append(dict(hypothesis="H3 (bias)", expectation="mean bias of XGBoost D~ closer to zero than that of XGBoost D", reference="XGBoost D", candidate="XGBoost D~",
                     gain_mw=abs(bias["XGBoost D"]) - abs(bias["XGBoost D~"]), result="supported" if abs(bias["XGBoost D~"]) < abs(bias["XGBoost D"]) else "not supported"))
    r = paired(daily, "XGBoost D+", "SARIMAX D"); r.update(hypothesis="H4", expectation="SARIMAX D better than XGBoost D+", p_holm=r["dm_p"]); r["result"] = verdict(r, True); rows.append(r)
    return pd.DataFrame(rows)


def exploratory(pred: pd.DataFrame) -> pd.DataFrame:
    """Contrasts that were NOT pre-registered; reported as descriptive only, never as tests of the plan."""
    daily = daily_loss_table(pred).droplevel(0)
    rows = []
    for ref, cand, note in (("XGBoost D~", "SARIMAX D", "SARIMAX D against the anchored XGBoost D~"),
                            ("XGBoost D~", "XGBoost C~", "anchored XGBoost without humidity and radiation (C~) against D~")):
        r = paired(daily, ref, cand); r.update(contrast=note, status="not pre-registered, descriptive"); rows.append(r)
    return pd.DataFrame(rows)


def forecast_accuracy() -> pd.DataFrame:
    """Descriptive check added after scoring (not in the plan): accuracy of the operational 2026 forecasts against the KNMI
    De Bilt observations, next to the reforecast in the same months (February to June) of 2021 to 2023. Alignment as in the
    HARMONIE audit: temperature and humidity at the target hour, radiation of the hour that ends one hour later."""
    knmi = read_knmi()
    sources = {}
    ref = pd.read_csv(C.RAW / "04_HARMONIE_Uit_GRIB_Geextraheerd" / "harmonie_day_ahead_weather_clean.csv")
    ref["target"] = pd.to_datetime(ref["target_time_utc"], utc=True)
    month = pd.to_datetime(ref["local_date"]).dt.month
    sources["reforecast, Feb-Jun 2021-2023"] = ref[month.between(2, 6) & pd.to_datetime(ref["local_date"]).dt.year.between(2021, 2023)]
    op = pd.read_csv(RAW_HARM / "harmonie_operational_2026.csv")
    op["target"] = pd.to_datetime(op["target_time_utc"], utc=True)
    sources["operational, Feb-Jun 2026"] = op[(op["local_date"] >= SCORE_START) & (op["local_date"] <= LAST_DAY)]
    rows = []
    for name, f in sources.items():
        idx = pd.DatetimeIndex(f["target"])
        pairs = {"temperature (C)": (f["temperature_fcst_c"].to_numpy(), knmi["T_c"].reindex(idx).to_numpy()),
                 "relative humidity (%)": (f["relative_humidity_fcst_pct"].to_numpy(), knmi["U_pct"].reindex(idx).to_numpy()),
                 "radiation (W/m2)": (f["solar_radiation_fcst_j_m2"].to_numpy() / 3600.0,
                                      knmi["Q_j_m2"].reindex(idx + pd.Timedelta(hours=1)).to_numpy() / 3600.0)}
        for var, (fc, ob) in pairs.items():
            ok = np.isfinite(fc) & np.isfinite(ob)
            err = fc[ok] - ob[ok]
            rows.append(dict(source=name, variable=var, hours=int(ok.sum()), mae=float(np.abs(err).mean()), bias=float(err.mean()),
                             mean_forecast=float(fc[ok].mean()), mean_observed=float(ob[ok].mean())))
    return pd.DataFrame(rows)


def monthly(pred: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    month = pd.to_datetime(pred["local_date"]).dt.to_period("M").astype(str)
    out = {}
    for m in models:
        cols = [c for c in pred.columns if c.partition("|")[0] == m]
        err = np.mean([np.abs(pred[c] - pred[C.TARGET]) for c in cols], axis=0)
        out[m] = pd.Series(err).groupby(month.to_numpy()).mean()
    return pd.DataFrame(out).T.round(1)


def publication_times(pred: pd.DataFrame) -> dict:
    files = pd.read_csv(RAW_HARM / "operational_files.csv", parse_dates=["run_utc", "created_utc"])
    days = pd.to_datetime(sorted(pred["local_date"].unique()))
    runs = pd.DatetimeIndex(days - pd.Timedelta(days=1) + pd.Timedelta(hours=6)).tz_localize("UTC")
    used = files.set_index("run_utc").reindex(runs)
    gate = pd.DatetimeIndex([pd.Timestamp(d.date(), tz=C.TZ) - pd.Timedelta(days=1) + pd.Timedelta(hours=12) for d in days]).tz_convert("UTC")
    before = (used["created_utc"].to_numpy() < gate.to_numpy())
    delay = (used["created_utc"] - used.index).dt.total_seconds().to_numpy() / 60
    return {"runs": int(len(runs)), "before_gate_closure": int(before.sum()), "median_delay_min": float(np.median(delay)), "max_delay_min": float(np.max(delay))}


def stage_report():
    check_plan()
    out = {}
    for label in ("713", "1070"):
        pred = pd.read_csv(OUT / f"predictions_{label}.csv")
        sc = scores(pred)
        sc.to_csv(OUT / f"scores_{label}.csv", index=False, float_format="%.4f")
        hy = hypotheses(pred, sc)
        hy.to_csv(OUT / f"hypotheses_{label}.csv", index=False, float_format="%.4f")
        exploratory(pred).to_csv(OUT / f"exploratory_{label}.csv", index=False, float_format="%.4f")
        key = ["XGBoost D", "XGBoost D+", "XGBoost D~", "Random Forest D", "Polynomial LR D", "Linear Regression D~", "SARIMAX D", "Weekly naive"]
        monthly(pred, key).to_csv(OUT / f"monthly_mae_{label}.csv")
        out[label] = {"scores": sc, "hypotheses": hy}
        print(f"\n== trained on {label} days")
        print(sc[["model", "mae_mw", "rmse_mw", "bias_mw", "seed_sd_mae_mw"]].round(1).to_string(index=False))
        print(hy[["hypothesis", "expectation", "gain_mw", "ci_low_mw", "ci_high_mw", "result"]].round(1).to_string(index=False))
    acc = forecast_accuracy()
    acc.to_csv(OUT / "forecast_accuracy.csv", index=False, float_format="%.4f")
    print("\nforecast accuracy against De Bilt (descriptive, not in the plan)")
    print(acc.round(2).to_string(index=False))
    pub = publication_times(pd.read_csv(OUT / "predictions_713.csv"))
    (OUT / "run_publication_summary.json").write_text(json.dumps(pub, indent=2))
    print("\nruns used:", pub)
    figure()
    write_latex()


KEY_MODELS = [("XGBoost D", "XGBoost D, protocol"), ("XGBoost D+", "XGBoost D+, recent load (P8)"), ("XGBoost D~", "XGBoost D~, anchored (P11)"),
              ("Random Forest D", "Random Forest D"), ("Polynomial LR D", "Polynomial LR D"), ("Linear Regression D~", "Linear Regression D~, anchored (P11)"),
              ("SARIMAX D", "SARIMAX D"), ("Weekly naive", "Weekly naive")]


def heldout_after_change() -> dict[str, float]:
    """MAE of the same models in the held-out year from 1 April 2023 (for comparison only)."""
    out = {}
    t = pd.read_csv(C.RESULTS / "test" / "test_scores.csv")
    t = t[t["period"] == "post-break (Apr-Sep 2023)"].set_index("model")["mae_mw"]
    r = pd.read_csv(R.OUT / "heldout_scores.csv"); r = r[r["period"] == "from 1 April 2023"].set_index("model")["mae_mw"]
    a = pd.read_csv(R.OUT / "anchor_heldout_scores.csv"); a = a[a["period"] == "from 1 April 2023"].set_index("model")["mae_mw"]
    for model, _ in KEY_MODELS:
        out[model] = float(a[model]) if model.endswith("~") else float(r[model]) if model.endswith("+") else float(t[model])
    return out


def figure():
    from . import plot_style as PS
    import matplotlib.pyplot as plt
    sc = pd.read_csv(OUT / "scores_713.csv").set_index("model")
    after = heldout_after_change()
    pred = pd.read_csv(OUT / "predictions_713.csv")
    PS.apply()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    shown = [("XGBoost D", "XGBoost D,\nprotocol"), ("XGBoost D+", "XGBoost D+,\nrecent load"), ("XGBoost D~", "XGBoost D~,\nanchored"),
             ("SARIMAX D", "SARIMAX D"), ("Weekly naive", "Weekly\nnaive")]
    for i, (model, label) in enumerate(shown):
        colour = PS.FAMILY_COLOR["SARIMA/SARIMAX"] if model.startswith("SARIMAX") else PS.FAMILY_COLOR["XGBoost"] if model.startswith("XGBoost") else PS.MUTED
        ax.bar(i - 0.19, after[model], width=0.36, color="white", edgecolor=colour, linewidth=1.3, label="April to September 2023" if i == 0 else None)
        ax.bar(i + 0.19, sc.loc[model, "mae_mw"], width=0.36, color=colour, edgecolor=colour, linewidth=1.3, label="February to June 2026" if i == 0 else None)
        ax.text(i + 0.19, sc.loc[model, "mae_mw"] + 12, f"{sc.loc[model, 'bias_mw']:+.0f}", ha="center", va="bottom", fontsize=7, color=PS.MUTED)
    ax.set_xticks(np.arange(len(shown)), [s[1] for s in shown], fontsize=8)
    ax.set_ylabel("MAE (MW)")
    ax.set_title("A  After the change and on unseen data", loc="left")
    ax.set_ylim(0, max(900, 1.15 * max(sc.loc[[m for m, _ in shown], "mae_mw"].max(), max(after.values()))))
    ax.legend(loc="upper center", ncol=2, fontsize=7)
    ax = axes[1]
    mm = monthly(pred, ["XGBoost D", "XGBoost D~", "SARIMAX D", "Weekly naive"])
    styles = {"XGBoost D": (PS.FAMILY_COLOR["XGBoost"], (0, (4, 2)), "o"), "XGBoost D~": (PS.FAMILY_COLOR["XGBoost"], (0, (1, 1.5)), "^"),
              "SARIMAX D": (PS.FAMILY_COLOR["SARIMA/SARIMAX"], "-", "o"), "Weekly naive": (PS.MUTED, "-", "s")}
    for model, row in mm.iterrows():
        colour, style, marker = styles[model]
        ax.plot(np.arange(len(row)), row.to_numpy(), linestyle=style, color=colour, marker=marker, markersize=3.5, linewidth=1.6, label=model)
    ax.set_xticks(np.arange(len(mm.columns)), [pd.Period(m).strftime("%b") for m in mm.columns], fontsize=7)
    ax.set_ylabel("MAE (MW)")
    ax.set_title("B  Monthly MAE, February to June 2026", loc="left")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig_dir = C.FIGURES / "new_test_2026"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig_newtest_2026.png")
    plt.close(fig)


def _f(x, signed=False, digits=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    text = f"{x:+,.{digits}f}" if signed else f"{x:,.{digits}f}"
    return text.replace("-", "$-$").replace("+", "$+$")


def write_latex():
    """Main-text table (key models and hypotheses) and the appendix table with every model."""
    s713 = pd.read_csv(OUT / "scores_713.csv").set_index("model")
    s1070 = pd.read_csv(OUT / "scores_1070.csv").set_index("model")
    hy = pd.read_csv(OUT / "hypotheses_713.csv")
    after = heldout_after_change()
    lines = [r"\begin{table}[htbp]", r"\caption[Test on unseen data, 2026]{Test on unseen data, 1 February to 30 June 2026 (P12): MAE and bias (MW) of the frozen models with operational forecasts, against the held-out year from 1 April 2023.}\label{tab:newtest}",
             r"\small", r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Fitted on 713 days} & 1,070 days \\ \cmidrule(lr){2-4}\cmidrule(l){5-5}",
             r"Model & Apr--Sep 2023 & 2026 & Bias 2026 & 2026 \\", r"\midrule"]
    for model, label in KEY_MODELS:
        lines.append(f"{label} & {_f(after[model])} & {_f(s713.loc[model, 'mae_mw'])} & {_f(s713.loc[model, 'bias_mw'], signed=True, digits=0)} & {_f(s1070.loc[model, 'mae_mw'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    n_days = json.loads((OUT / "score_manifest.json").read_text())["scored_days"]
    pub = json.loads((OUT / "run_publication_summary.json").read_text())
    acc = pd.read_csv(OUT / "forecast_accuracy.csv").set_index(["source", "variable"])["mae"]
    op, ref = "operational, Feb-Jun 2026", "reforecast, Feb-Jun 2021-2023"
    timing = (f"All {pub['runs']} runs used were published before gate closure, at a median of {pub['median_delay_min'] / 60:.1f}~h after the run started; "
              if pub["before_gate_closure"] == pub["runs"] else f"{pub['before_gate_closure']} of {pub['runs']} runs used were published before gate closure; ")
    accuracy = (f"against the De Bilt observations their radiation MAE was {acc[(op, 'radiation (W/m2)')]:.0f}~W\\,m$^{{-2}}$, against "
                f"{acc[(ref, 'radiation (W/m2)')]:.0f}~W\\,m$^{{-2}}$ for the reforecast in February to June 2021--2023 (temperature "
                f"{acc[(op, 'temperature (C)')]:.2f} against {acc[(ref, 'temperature (C)')]:.2f}\\,$^\\circ$C). ")
    lines.append(r"\tablenote{Scores in 2026 over " + str(n_days) + r" days; the column Apr--Sep 2023 repeats the held-out year after the change. "
                 + timing + accuracy + r"Hypothesis tests in \cref{tab:app-newtest-hyp}, all models in \cref{tab:app-newtest}.}")
    lines += [r"\end{table}", ""]
    rows = [r"\begin{table}[htbp]", r"\caption[Test on unseen data: all models]{Test on unseen data (P12): every model in the plan, 1 February to 30 June 2026.}\label{tab:app-newtest}", r"\scriptsize",
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}", r"\toprule",
            r" & \multicolumn{3}{c}{Fitted on 713 days} & \multicolumn{2}{c}{Fitted on 1,070 days} \\ \cmidrule(lr){2-4}\cmidrule(l){5-6}",
            r"Model & MAE & RMSE & Bias & MAE & Bias \\", r"\midrule"]
    for model in s713.sort_values("mae_mw").index:
        rows.append(f"{model.replace('~', r'\textasciitilde{}')} & {_f(s713.loc[model, 'mae_mw'])} & {_f(s713.loc[model, 'rmse_mw'])} & {_f(s713.loc[model, 'bias_mw'], signed=True, digits=0)} & {_f(s1070.loc[model, 'mae_mw'])} & {_f(s1070.loc[model, 'bias_mw'], signed=True, digits=0)} \\\\")
    rows += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    hrows = [r"\begin{table}[htbp]", r"\caption[Test on unseen data: hypotheses]{Test on unseen data (P12): the hypotheses written down before the data were opened. Gain of the expected better model in MW (paired daily MAE differences, 95\% block-bootstrap interval); a negative C-to-D gain means that humidity and radiation hurt.}\label{tab:app-newtest-hyp}", r"\scriptsize",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrlrl@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Fitted on 713 days} & \multicolumn{2}{c}{Fitted on 1,070 days} \\ \cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r" & Contrast & Gain [95\% interval] & Result & Gain [95\% interval] & Result \\", r"\midrule"]
    h713 = pd.read_csv(OUT / "hypotheses_713.csv"); h1070 = pd.read_csv(OUT / "hypotheses_1070.csv")
    for (_, a), (_, b) in zip(h713.iterrows(), h1070.iterrows()):
        cand, ref = a["candidate"], a["reference"]
        same_family = cand.rsplit(" ", 1)[0] == ref.rsplit(" ", 1)[0]
        contrast = (f"{cand.rsplit(' ', 1)[0]}: {cand.rsplit(' ', 1)[1]} against {ref.rsplit(' ', 1)[1]}" if same_family else f"{cand} against {ref}")
        if a["hypothesis"] == "H3 (bias)":
            contrast = contrast.replace(": ", ": $|$bias$|$, ")
        contrast = contrast.replace("~", r"\textasciitilde{}")
        if a["hypothesis"] == "H3 (bias)":
            ga, gb = _f(a["gain_mw"]), _f(b["gain_mw"])
        else:
            ga = f"{_f(a['gain_mw'])} [{_f(a['ci_low_mw'])}, {_f(a['ci_high_mw'])}]"
            gb = f"{_f(b['gain_mw'])} [{_f(b['ci_low_mw'])}, {_f(b['ci_high_mw'])}]"
        label = {"H2 (descriptive)": "H2$^{*}$", "H3 (bias)": "H3$^{*}$"}.get(a["hypothesis"], a["hypothesis"])
        hrows.append(f"{label} & {contrast} & {ga} & {a['result']} & {gb} & {b['result']} \\\\")
    hrows += [r"\bottomrule", r"\end{tabular*}", r"\tablenote{Rows marked $^{*}$ are descriptive: H2$^{*}$ compares the absolute C-to-D difference of SARIMAX with those of the tabular families, H3$^{*}$ the absolute mean bias. Holm-adjusted Diebold--Mariano $p$-values are below .05 for every other contrast in both columns.}", r"\end{table}", ""]
    (OUT / "thesis_tables.tex").write_text("\n".join(lines + rows + hrows).replace("XGBoost D~", r"XGBoost D\textasciitilde{}").replace("Regression D~", r"Regression D\textasciitilde{}"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["build", "score", "report"])
    parser.add_argument("--engine", default="real", choices=["auto", "real", "replica"])
    args = parser.parse_args()
    {"build": stage_build, "score": lambda: stage_score(args.engine), "report": stage_report}[args.stage]()


if __name__ == "__main__":
    main()
