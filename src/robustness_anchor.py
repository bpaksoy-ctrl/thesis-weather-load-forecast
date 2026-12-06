"""Exploratory follow-up P11: anchored tabular models (plan: docs/robustness_plan_addendum_P11.md, 14 November 2026).

The models predict the change of load against the same local hour one week earlier from changes of their inputs, and add the
prediction to the load of that hour (the weekly naive forecast). This mimics the structure of SARIMAX (seasonally differenced
errors) inside a tabular model. Designed after the held-out results of P8 were known; its held-out results are descriptive.

    python -m src.robustness_anchor --stage tune       # validation folds only
    python -m src.robustness_anchor --stage evaluate   # five seeds on the folds, one refit, held-out scores and contrasts
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import config as C
from . import data_utils as D
from . import models as M
from . import robustness as R
from .build_dataset import read_harmonie
from .evaluate_tables import daily_loss_table
from .inference import holm_adjust, paired_summary
from .run_validation import VAL, apply_selection_rule

ADDENDUM = C.ROOT / "docs" / "robustness_plan_addendum_P11.md"
OUT = R.OUT
TEST_DIR = C.RESULTS / "test"
WEATHER_COLS = {"temperature_fcst_c": "anchor_temperature_change_c", "relative_humidity_fcst_pct": "anchor_humidity_change_pct",
                "solar_radiation_fcst_j_m2": "anchor_radiation_change_j_m2"}
LOAD_CHANGES = ["anchor_lag2_minus_lag7_mw", "anchor_lag14_minus_lag7_mw", "recent_load_24h_change_mw"]
SETS = {"A~": LOAD_CHANGES, "C~": LOAD_CHANGES + ["anchor_temperature_change_c"],
        "D~": LOAD_CHANGES + ["anchor_temperature_change_c", "anchor_humidity_change_pct", "anchor_radiation_change_j_m2"]}
CHANGE = "anchor_target_change_mw"
FAMILIES = ("Linear Regression", "XGBoost")


def weather_by_local_hour() -> pd.DataFrame:
    """HARMONIE forecasts (run of D-1 06:00 UTC for target day D) keyed by local date and local hour; DST days are dropped."""
    harm = read_harmonie()
    local = pd.to_datetime(harm["target_utc"], utc=True).dt.tz_convert(C.TZ)
    frame = harm[list(WEATHER_COLS)].copy()
    frame["local_date"] = local.dt.strftime("%Y-%m-%d").to_numpy()
    frame["hour"] = local.dt.hour.to_numpy()
    counts = frame.groupby("local_date")["hour"].transform("size")
    return frame[counts == 24].drop_duplicates(["local_date", "hour"]).set_index(["local_date", "hour"])


def anchored_table() -> pd.DataFrame:
    df = R.load_table()
    df[CHANGE] = df[C.TARGET] - df["demand_lag_7d"]
    df["anchor_lag2_minus_lag7_mw"] = df["demand_lag_2d"] - df["demand_lag_7d"]
    df["anchor_lag14_minus_lag7_mw"] = df["demand_lag_14d"] - df["demand_lag_7d"]
    weather = weather_by_local_hour()
    same = weather.reindex(pd.MultiIndex.from_arrays([df["local_date"], df["hour"]]))
    week = (pd.to_datetime(df["local_date"]) - pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d")
    before = weather.reindex(pd.MultiIndex.from_arrays([week, df["hour"]]))
    for col, new in WEATHER_COLS.items():
        # Check: the lookup reproduces the weather columns of the modelling table for day D.
        if not np.allclose(same[col].to_numpy(), df[col].to_numpy(), atol=1e-6, equal_nan=False):
            raise AssertionError(f"HARMONIE lookup does not reproduce {col}")
        df[new] = df[col].to_numpy() - before[col].to_numpy()
    return df


def predictors(info: str):
    return SETS[info] + list(C.CALENDAR), SETS[info], list(C.CALENDAR)


def fit_predict(family, info, train, others, seed=42, params=None, engine="real"):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    columns, numeric, categorical = predictors(info)
    scale = StandardScaler() if family == "Linear Regression" else "passthrough"
    pre = ColumnTransformer([("numeric", scale, numeric),
                             ("calendar", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), categorical)])
    model = Pipeline([("preprocess", pre), ("model", M.build_estimator(family, seed, params, engine))])
    train = train.dropna(subset=columns)            # the first week of 2 October 2020 has no D-7 forecast
    model.fit(train[columns], train[CHANGE])
    out = {}
    for name, frame in others.items():
        if frame[columns].isna().any().any():
            raise AssertionError("Missing anchored input in an evaluated period.")
        out[name] = frame["demand_lag_7d"].to_numpy() + np.asarray(model.predict(frame[columns]), dtype=float)
    return out, len(train)


def stage_tune(engine: str):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "anchor_plan_manifest.json").write_text(json.dumps({"addendum": C.display_path(ADDENDUM), "addendum_sha256": R.sha256(ADDENDUM)}, indent=2))
    df = anchored_table()
    rows = []
    for info in SETS:
        for name, params in C.XGB_GRID.items():
            for fold in C.FOLDS:
                tr, va = D.fold_frames(df, fold)
                out, _ = fit_predict("XGBoost", info, tr, {"validation": va}, seed=42, params=params, engine=engine)
                rows.append(dict(family="XGBoost", info_set=info, config=name, fold=fold["fold"], **M.metrics_row(va[C.TARGET], out["validation"])))
        R._log("anchored tuning", info)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "anchor_tuning_fold_metrics.csv", index=False, float_format="%.4f")
    summary = metrics.groupby(["family", "info_set", "config"], as_index=False, sort=False).agg(
        mean_fold_mae_mw=("mae_mw", "mean"), sd_fold_mae_mw=("mae_mw", "std"), mean_fold_rmse_mw=("rmse_mw", "mean"))
    frozen, frames = {}, []
    for info, group in summary.groupby("info_set", sort=False):
        chosen = apply_selection_rule(group)
        frames.append(chosen)
        winner = chosen.query("selected")["config"].iloc[0]
        frozen[info] = {"config": winner, "params": {**C.XGB_BASE, **C.XGB_GRID[winner]}}
    pd.concat(frames).to_csv(OUT / "anchor_tuning_summary.csv", index=False, float_format="%.4f")
    frozen["held_out_year_used"] = False
    (OUT / "frozen_anchor.json").write_text(json.dumps(frozen, indent=2))
    R._log("anchored selections", {k: v["config"] for k, v in frozen.items() if isinstance(v, dict)})


def _predict(tr, frame, out, engine):
    frozen = json.loads((OUT / "frozen_anchor.json").read_text())
    for info in SETS:
        res, _ = fit_predict("Linear Regression", info, tr, {"target": frame}, engine=engine)
        out[f"Linear Regression {info}"] = res["target"]
        for seed in C.SEEDS:
            res, _ = fit_predict("XGBoost", info, tr, {"target": frame}, seed=seed, params=frozen[info]["params"], engine=engine)
            out[f"XGBoost {info}|seed{seed}"] = res["target"]


def contrast_rows(daily: pd.DataFrame, label: str, by_fold: bool) -> pd.DataFrame:
    pairs = []
    for family in FAMILIES:
        pairs += [("against SARIMAX D", "SARIMAX D", f"{family} D~"), ("anchored against level", f"{family} D", f"{family} D~"),
                  ("RQ2 anchored", f"{family} C~", f"{family} D~"), ("RQ2 anchored", f"{family} A~", f"{family} C~")]
    pairs.append(("anchored against level", "XGBoost D+", "XGBoost D~"))
    rows = []
    for group, ref, cand in pairs:
        if ref not in daily.columns or cand not in daily.columns:
            continue
        diff = daily[ref] - daily[cand]
        if by_fold:
            groups = {f: diff.xs(f, level=0).to_numpy() for f in R.FOLD_NAMES}
            row = paired_summary(groups, fold_means={f: float(v.mean()) for f, v in groups.items()}, fold_sizes=R.FOLD_SIZES)
        else:
            row = paired_summary({"period": diff.to_numpy()})
        rows.append(dict(period=label, group=group, reference=ref, candidate=cand, ref_mae_mw=float(daily[ref].groupby(level=0).mean().mean()),
                         cand_mae_mw=float(daily[cand].groupby(level=0).mean().mean()), **row))
    table = pd.DataFrame(rows)
    table["dm_p_holm"] = np.nan
    for _, idx in table.groupby("group").groups.items():
        table.loc[idx, "dm_p_holm"] = holm_adjust(table.loc[idx, "dm_p"].to_numpy())
    return table


def stage_evaluate(engine: str):
    manifest = json.loads((OUT / "anchor_plan_manifest.json").read_text())
    if manifest["addendum_sha256"] != R.sha256(ADDENDUM):
        raise SystemExit("The P11 addendum changed after tuning; refusing to score the held-out year.")
    df = anchored_table()
    # Validation folds
    frames = []
    for fold in C.FOLDS:
        tr, va = D.fold_frames(df, fold)
        out = va[["local_date", "hour", "target_time_utc", C.TARGET]].copy()
        out.insert(0, "fold", fold["fold"])
        _predict(tr, va, out, engine)
        frames.append(out)
    pred = pd.concat(frames, ignore_index=True)
    stored = pd.read_csv(VAL / "ml_predictions.csv")
    sarima = pd.read_csv(VAL / "sarima_predictions.csv")
    rob = pd.read_csv(OUT / "validation_predictions.csv")
    for source in (stored, sarima, rob):
        assert (source["local_date"].to_numpy() == pred["local_date"].to_numpy()).all() and (source["hour"].to_numpy() == pred["hour"].to_numpy()).all()
    pred["SARIMAX D"] = sarima["SARIMAX D"].to_numpy()
    pred["Linear Regression D"] = stored["Linear Regression D"].to_numpy()
    for seed in C.SEEDS:
        pred[f"XGBoost D|seed{seed}"] = stored[f"XGBoost D|seed{seed}"].to_numpy()
        pred[f"XGBoost D+|seed{seed}"] = rob[f"XGBoost D+|seed{seed}"].to_numpy()
    pred.to_csv(OUT / "anchor_validation_predictions.csv", index=False, float_format="%.3f")
    daily = daily_loss_table(pred)
    val_rows = [dict(model=m, mean_fold_mae_mw=float(daily[m].groupby(level=0).mean().mean())) for m in daily.columns]
    pd.DataFrame(val_rows).to_csv(OUT / "anchor_validation_summary.csv", index=False, float_format="%.4f")
    tables = [contrast_rows(daily, "validation folds", by_fold=True)]
    # Held-out year: one refit on the 713 pre-test days
    tr, te = D.holdout_frames(df)
    out = te[["local_date", "hour", "target_time_utc", C.TARGET]].copy()
    out.insert(0, "fold", "Held-out year")
    _predict(tr, te, out, engine)
    test = pd.read_csv(TEST_DIR / "test_predictions.csv")
    rob = pd.read_csv(OUT / "heldout_predictions.csv")
    out["SARIMAX D"] = test["SARIMAX D"].to_numpy()
    out["Linear Regression D"] = test["Linear Regression D"].to_numpy()
    for seed in C.SEEDS:
        out[f"XGBoost D|seed{seed}"] = test[f"XGBoost D|seed{seed}"].to_numpy()
        out[f"XGBoost D+|seed{seed}"] = rob[f"XGBoost D+|seed{seed}"].to_numpy()
    out.to_csv(OUT / "anchor_heldout_predictions.csv", index=False, float_format="%.3f")
    R.score(out).to_csv(OUT / "anchor_heldout_scores.csv", index=False, float_format="%.4f")
    daily = daily_loss_table(out)
    dates = pd.to_datetime(daily.index.get_level_values(1))
    for label, mask in {"full held-out year": np.ones(len(dates), dtype=bool), "before 1 April 2023": dates < R.BREAK,
                        "from 1 April 2023": dates >= R.BREAK}.items():
        tables.append(contrast_rows(daily.loc[np.asarray(mask)], label, by_fold=False))
    pd.concat(tables, ignore_index=True).to_csv(OUT / "anchor_contrasts.csv", index=False, float_format="%.4f")
    R._log("anchored evaluation written")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["tune", "evaluate"])
    parser.add_argument("--engine", default="real", choices=["real", "replica", "auto"])
    args = parser.parse_args()
    {"tune": stage_tune, "evaluate": stage_evaluate}[args.stage](args.engine)


if __name__ == "__main__":
    main()
