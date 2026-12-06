"""Validation-only experiments (four expanding folds, pre-test data only).

Stages (run in this order; each writes under results/validation or results/sprint4):
    tune          XGBoost and Random Forest hyperparameter search on feature set D, mean-fold MAE, then freeze.
    ml            LR / Polynomial LR on all sets (deterministic), RF and XGBoost with the frozen configuration and five seeds.
    sarima        Candidate-order comparison on set A, then SARIMA / SARIMAX-B/C/D with the selected order.
    exploratory   Sprint 3 follow-ups: humidity/solar ablations and the holiday indicator (never used for selection).

Usage: python -m src.run_validation --stage tune|ml|sarima|exploratory [--engine auto|replica|real]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import config as C
from . import data_utils as D
from . import models as M
from .sarimax_css import SarimaOrder, SarimaxCSS
from .sarima_setup import build_grid, day_targets

VAL = C.RESULTS / "validation"
S4 = C.RESULTS / "sprint4"
INFO_ALL = ("A", "B", "B-mean", "C", "D")


def _log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _engine_note(engine: str) -> str:
    return "xgboost library" if M.resolve_engine(engine) == "real" else "NumPy replica of xgboost hist (see validation note)"


# ---------------------------------------------------------------------------------------------------------------------
def apply_selection_rule(summary: pd.DataFrame, tie_mw: float = 1.0) -> pd.DataFrame:
    """Sprint 2 rule: lowest mean-fold MAE; if candidates are within `tie_mw` (negligible), prefer the lower RMSE, then the lower fold SD,
    then the configuration listed earlier in the fixed grid (the simpler one)."""
    frames = []
    for family, group in summary.groupby("family", sort=False):
        group = group.sort_values("mean_fold_mae_mw").copy()
        close = group[group["mean_fold_mae_mw"] <= group["mean_fold_mae_mw"].min() + tie_mw]
        winner = close.sort_values(["mean_fold_rmse_mw", "sd_fold_mae_mw"]).iloc[0]["config"]
        group["selected"] = group["config"].eq(winner)
        frames.append(group)
    return pd.concat(frames).reset_index(drop=True)


def stage_tune(engine: str, only_xgboost: bool = False):
    S4.mkdir(parents=True, exist_ok=True)
    df = D.load_model_ready()
    rows = []
    kept = []
    if only_xgboost:   # Random Forest does not depend on the XGBoost engine: keep its stored fold metrics
        stored = pd.read_csv(S4 / "tuning_fold_metrics.csv")
        kept = stored[stored["family"] != "XGBoost"].to_dict("records")
    for family, grid in ([("XGBoost", C.XGB_GRID)] if only_xgboost else [("XGBoost", C.XGB_GRID), ("Random Forest", C.RF_GRID)]):
        for name, params in grid.items():
            for fold in C.FOLDS:
                tr, va = D.fold_frames(df, fold)
                t0 = time.time()
                out = M.fit_predict(family, "D", tr, {"training": tr, "validation": va}, seed=42, params=params, engine=engine)
                for split, frame in (("training", tr), ("validation", va)):
                    rows.append(dict(family=family, config=name, fold=fold["fold"], split=split, **M.metrics_row(frame[C.TARGET], out[split])))
                _log(family, name, fold["fold"], "val MAE", round(rows[-1]["mae_mw"], 1), f"{time.time() - t0:.1f}s")
            pd.DataFrame(rows + kept).to_csv(S4 / "tuning_fold_metrics.csv", index=False, float_format="%.4f")
    metrics = pd.DataFrame(rows + kept)
    val = metrics.query("split == 'validation'")
    summary = val.groupby(["family", "config"], as_index=False).agg(
        mean_fold_mae_mw=("mae_mw", "mean"), sd_fold_mae_mw=("mae_mw", "std"), mean_fold_rmse_mw=("rmse_mw", "mean"), max_fold_mae_mw=("mae_mw", "max"))
    train = metrics.query("split == 'training'").groupby(["family", "config"], as_index=False).agg(mean_fold_train_mae_mw=("mae_mw", "mean"))
    summary = summary.merge(train, on=["family", "config"])
    summary["gap_mw"] = summary["mean_fold_mae_mw"] - summary["mean_fold_train_mae_mw"]
    summary = apply_selection_rule(summary)
    summary.to_csv(S4 / "tuning_summary.csv", index=False, float_format="%.4f")
    best = summary.query("selected").set_index("family")["config"].to_dict()
    frozen = {
        "xgboost_config": best["XGBoost"], "xgboost_params": {**C.XGB_BASE, **C.XGB_GRID[best["XGBoost"]]},
        "random_forest_config": best["Random Forest"], "random_forest_params": {**C.RF_GRID[best["Random Forest"]], "n_estimators": C.RF_N_TREES},
        "rule": "Lowest unweighted mean of the four validation-fold MAEs on feature set D; ties decided by RMSE, stability, then simplicity.",
        "xgboost_engine": _engine_note(engine),
        "held_out_year_used": False,
    }
    (S4 / "frozen_hyperparameters.json").write_text(json.dumps(frozen, indent=2))
    print(summary.round(2).to_string(index=False))


# ---------------------------------------------------------------------------------------------------------------------
def _frozen_params(family: str):
    frozen = json.loads((S4 / "frozen_hyperparameters.json").read_text())
    if family == "XGBoost":
        return {k: v for k, v in frozen["xgboost_params"].items()}
    params = dict(frozen["random_forest_params"])
    params.pop("n_estimators", None)
    return params


def stage_ml(engine: str, only_xgboost: bool = False):
    VAL.mkdir(parents=True, exist_ok=True)
    df = D.load_model_ready()
    metric_rows, frames = [], []
    stored_pred, stored_metrics = None, []
    if only_xgboost:   # naive, regressions and Random Forest do not depend on the XGBoost engine: keep their stored output
        stored_pred = pd.read_csv(VAL / "ml_predictions.csv")
        stored_metrics = pd.read_csv(VAL / "ml_fold_metrics.csv")
        stored_metrics = stored_metrics[stored_metrics["family"] != "XGBoost"].to_dict("records")
    for fold in C.FOLDS:
        tr, va = D.fold_frames(df, fold)
        out = va[["local_date", "hour", "target_time_utc", C.TARGET]].copy()
        out.insert(0, "fold", fold["fold"])
        # Benchmark
        y = va[C.TARGET].to_numpy()
        naive = va["demand_lag_7d"].to_numpy()
        out["Weekly naive"] = naive
        if only_xgboost:
            old = stored_pred[stored_pred["fold"] == fold["fold"]]
            assert (old["local_date"].to_numpy() == out["local_date"].to_numpy()).all() and (old["hour"].to_numpy() == out["hour"].to_numpy()).all()
            for column in old.columns:
                if column not in out.columns and not column.startswith("XGBoost"):
                    out[column] = old[column].to_numpy()
        else:
            metric_rows.append(dict(fold=fold["fold"], family="Weekly naive", info_set="-", model="Weekly naive", seed=np.nan, split="validation", **M.metrics_row(y, naive)))
        # Deterministic regressions
        for family in (() if only_xgboost else ("Linear Regression", "Polynomial LR")):
            for info in INFO_ALL:
                if family == "Polynomial LR" and info == "A":
                    continue
                res = M.fit_predict(family, info, tr, {"training": tr, "validation": va}, engine=engine)
                name = f"{family} {info}"
                out[name] = res["validation"]
                for split, frame in (("training", tr), ("validation", va)):
                    metric_rows.append(dict(fold=fold["fold"], family=family, info_set=info, model=name, seed=np.nan, split=split, **M.metrics_row(frame[C.TARGET], res[split])))
        # Stochastic models: five seeds
        for family in (("XGBoost",) if only_xgboost else ("Random Forest", "XGBoost")):
            params = _frozen_params(family)
            for info in INFO_ALL:
                for seed in C.SEEDS:
                    t0 = time.time()
                    res = M.fit_predict(family, info, tr, {"training": tr, "validation": va}, seed=seed, params=params, engine=engine)
                    name = f"{family} {info}"
                    out[f"{name}|seed{seed}"] = res["validation"]
                    for split, frame in (("training", tr), ("validation", va)):
                        metric_rows.append(dict(fold=fold["fold"], family=family, info_set=info, model=name, seed=seed, split=split, **M.metrics_row(frame[C.TARGET], res[split])))
                _log(fold["fold"], family, info, "5 seeds done", f"{time.time() - t0:.1f}s last fit")
        frames.append(out)
    pd.DataFrame(metric_rows + stored_metrics).to_csv(VAL / "ml_fold_metrics.csv", index=False, float_format="%.4f")
    pd.concat(frames, ignore_index=True).to_csv(VAL / "ml_predictions.csv", index=False, float_format="%.3f")
    _log("ml stage finished")


# ---------------------------------------------------------------------------------------------------------------------
def _sarima_fit_fold(order: SarimaOrder, y, X, grid, fold, df_days):
    """Fit CSS parameters on the fold's training window, forecast each validation day with fixed parameters."""
    train_mask = (grid["local_date"] >= C.SAMPLE_START) & (grid["local_date"] <= fold["train_end"])
    first, last = np.flatnonzero(train_mask)[[0, -1]]
    model = SarimaxCSS(order, burn=max(200, 2 * (24 * order.D24 + 168 * order.D168 + 24)))
    y_tr = y[first:last + 1]
    X_tr = X[first:last + 1] if X is not None else None
    model.fit(y_tr, X_tr)
    days = pd.date_range(fold["valid_start"], fold["valid_end"]).strftime("%Y-%m-%d")
    days = [d for d in days if d in df_days]
    origins, targets = day_targets(grid, days)
    preds = model.forecast_rolling(y, X, origins, targets)
    return model, days, targets, preds


def stage_sarima(engine: str):
    VAL.mkdir(parents=True, exist_ok=True)
    S4.mkdir(parents=True, exist_ok=True)
    df = D.load_model_ready()
    df_days = set(df["local_date"])
    grid, y, X_sets = build_grid()
    # 1) Order selection on set A (no weather), pre-test folds only.
    cand_rows = []
    for spec in C.SARIMA_CANDIDATES:
        spec = dict(spec)
        name = spec.pop("name")
        order = SarimaOrder(**spec)
        for fold in C.FOLDS:
            t0 = time.time()
            model, days, targets, preds = _sarima_fit_fold(order, y, None, grid, fold, df_days)
            actual = np.concatenate([y[t] for t in targets]); forecast = np.concatenate(preds)
            r = M.metrics_row(actual, forecast)
            cand_rows.append(dict(candidate=name, order=order.label(), fold=fold["fold"], aic=model.aic_, bic=model.bic_, sse=model.sse_, nobs=model.nobs_, converged=model.optim_ok_, **r))
            _log("SARIMA", name, order.label(), fold["fold"], "val MAE", round(r["mae_mw"], 1), f"{time.time() - t0:.1f}s", "params", np.round(model.params_, 3))
        pd.DataFrame(cand_rows).to_csv(S4 / "sarima_candidates.csv", index=False, float_format="%.4f")
    cand = pd.DataFrame(cand_rows)
    summary = cand.groupby(["candidate", "order"], as_index=False).agg(mean_fold_mae_mw=("mae_mw", "mean"), sd_fold_mae_mw=("mae_mw", "std"), mean_fold_rmse_mw=("rmse_mw", "mean"), mean_aic=("aic", "mean"), all_converged=("converged", "all")).sort_values("mean_fold_mae_mw")
    summary.to_csv(S4 / "sarima_candidates_summary.csv", index=False, float_format="%.4f")
    print(summary.round(3).to_string(index=False))
    best_name = summary.iloc[0]["candidate"]
    best = next(dict(c) for c in C.SARIMA_CANDIDATES if c["name"] == best_name)
    best.pop("name")
    best_order = SarimaOrder(**best)
    (S4 / "frozen_sarima_order.json").write_text(json.dumps({"candidate": best_name, "order": best_order.label(), "spec": asdict(best_order), "rule": "lowest mean-fold validation MAE on the no-weather model", "held_out_year_used": False}, indent=2))
    _log("selected SARIMA order", best_order.label())
    # 2) SARIMA + SARIMAX with the frozen order.
    metric_rows, frames = [], []
    for fold in C.FOLDS:
        tr, va = D.fold_frames(df, fold)
        out = va[["local_date", "hour", "target_time_utc", C.TARGET]].copy()
        out.insert(0, "fold", fold["fold"])
        for info in ("A", "B", "B-mean", "C", "D"):
            if info == "A":
                model, days, targets, preds = _sarima_fit_fold(best_order, y, None, grid, fold, df_days)
                name = "SARIMA A"
            else:
                model, days, targets, preds = _sarima_fit_fold(best_order, y, X_sets[info], grid, fold, df_days)
                name = f"SARIMAX {info}"
            forecast = pd.DataFrame({"local_date": np.repeat(days, 24), "hour": np.tile(np.arange(24), len(days)), "p": np.concatenate(preds)})
            merged = va[["local_date", "hour", C.TARGET]].merge(forecast, on=["local_date", "hour"], validate="one_to_one", how="left")
            assert merged["p"].notna().all()
            out = out.merge(merged[["local_date", "hour", "p"]].rename(columns={"p": name}), on=["local_date", "hour"], validate="one_to_one")
            metric_rows.append(dict(fold=fold["fold"], family="SARIMA/SARIMAX", info_set=info, model=name, seed=np.nan, split="validation", **M.metrics_row(merged[C.TARGET], merged["p"])))
            # In-sample one-step diagnostics (training MAE over the estimation window, on the fitted residual scale).
            metric_rows.append(dict(fold=fold["fold"], family="SARIMA/SARIMAX", info_set=info, model=name, seed=np.nan, split="training_css_onestep", mae_mw=float(np.mean(np.abs(model.resid_))), rmse_mw=float(np.sqrt(np.mean(model.resid_ ** 2))), mape_pct=np.nan, bias_mw=float(model.resid_.mean())))
            _log("SARIMAX", name, fold["fold"], "val MAE", round(metric_rows[-2]["mae_mw"], 1))
        frames.append(out)
    pd.DataFrame(metric_rows).to_csv(VAL / "sarima_fold_metrics.csv", index=False, float_format="%.4f")
    pd.concat(frames, ignore_index=True).to_csv(VAL / "sarima_predictions.csv", index=False, float_format="%.3f")
    _log("sarima stage finished")


# ---------------------------------------------------------------------------------------------------------------------
def stage_exploratory(engine: str):
    """Exploratory Sprint-3 style follow-ups on the corrected data: never used for model selection."""
    out_dir = C.RESULTS / "sprint3_exploratory"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = D.load_model_ready()
    holidays = set(pd.read_csv(C.HOLIDAYS)["date"])
    df = df.copy()
    df["is_public_holiday"] = df["local_date"].isin(holidays).astype(int)
    frozen_xgb = _frozen_params("XGBoost")
    rows = []
    ablations = {"C": ["temperature_fcst_c"], "C+RH": ["temperature_fcst_c", "relative_humidity_fcst_pct"], "C+Solar": ["temperature_fcst_c", "solar_radiation_fcst_j_m2"], "D": ["temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2"]}
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    def fit_pred(family, numeric_cols, tr, va, holiday=False):
        numeric = list(numeric_cols)
        cats = C.CALENDAR + (["is_public_holiday"] if holiday else [])
        if family == "Polynomial LR":
            numeric = numeric + ["temperature_fcst_c_squared"]
        pre = ColumnTransformer([("n", StandardScaler() if family != "XGBoost" else "passthrough", numeric), ("c", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), cats)])
        est = LinearRegression() if family != "XGBoost" else M.build_estimator("XGBoost", 42, frozen_xgb, engine)
        p = Pipeline([("p", pre), ("m", est)]).fit(tr[numeric + cats], tr[C.TARGET])
        return p.predict(va[numeric + cats])

    base_num = C.NUMERIC_LAGS
    for fold in C.FOLDS:
        tr, va = D.fold_frames(df, fold)
        y = va[C.TARGET].to_numpy()
        for family in ("Linear Regression", "Polynomial LR", "XGBoost"):
            for label, cols in ablations.items():
                p = fit_pred(family, base_num + cols, tr, va)
                rows.append(dict(kind="ablation", fold=fold["fold"], family=family, variant=label, **M.metrics_row(y, p)))
            for label, holiday in (("D", False), ("D + holiday", True)):
                p = fit_pred(family, base_num + ablations["D"], tr, va, holiday=holiday)
                rows.append(dict(kind="holiday_mean", fold=fold["fold"], family=family, variant=label, **M.metrics_row(y, p)))
                part = va.assign(_err=np.abs(p - y))
                for flag, name in ((1, "holiday days"), (0, "other days")):
                    sub = part.loc[part["is_public_holiday"] == flag]
                    if len(sub):
                        rows.append(dict(kind="holiday_subgroup", fold=fold["fold"], family=family, variant=f"{label} [{name}]", mae_mw=float(sub["_err"].mean()), n_hours=len(sub), n_days=int(sub["local_date"].nunique())))
        _log("exploratory", fold["fold"])
    pd.DataFrame(rows).to_csv(out_dir / "exploratory_fold_metrics.csv", index=False, float_format="%.4f")
    _log("exploratory stage finished")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["tune", "ml", "sarima", "exploratory"])
    parser.add_argument("--engine", default="auto", choices=["auto", "replica", "real"])
    parser.add_argument("--only-xgboost", action="store_true", help="tune and ml stages: refit XGBoost only and keep the stored results of the other models.")
    args = parser.parse_args()
    if args.stage in ("tune", "ml"):
        {"tune": stage_tune, "ml": stage_ml}[args.stage](args.engine, args.only_xgboost)
    else:
        {"sarima": stage_sarima, "exploratory": stage_exploratory}[args.stage](args.engine)


if __name__ == "__main__":
    main()
