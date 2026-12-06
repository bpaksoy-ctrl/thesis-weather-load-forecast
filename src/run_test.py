"""One-time scoring of the held-out year (2022-10-01 to 2023-09-30) on the corrected data.

Runs only after the validation stages froze every configuration. It writes a freeze manifest (hashes of the data, amendments and frozen choices),
refits each model on the 713 pre-test days and predicts the 357 test days. Nothing here feeds back into model selection.

Usage: python -m src.run_test [--engine auto|replica|real]
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from . import config as C
from . import data_utils as D
from . import models as M
from .evaluate_tables import contrasts_table, daily_loss_table, FAMILIES, _model_name
from .inference import moving_block_ci
from .run_validation import _frozen_params, INFO_ALL, S4, VAL, _sarima_fit_fold
from .sarima_setup import build_grid
from .sarimax_css import SarimaOrder

TEST_DIR = C.RESULTS / "test"
TEST = TEST_DIR
BREAK = pd.Timestamp("2023-04-01")


def sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def manifest() -> dict:
    files = {
        "model_ready_v2": C.MODEL_READY,
        "protocol_amendments": C.ROOT / "docs" / "protocol_amendments.md",
        "frozen_hyperparameters": S4 / "frozen_hyperparameters.json",
        "frozen_sarima_order": S4 / "frozen_sarima_order.json",
        "validation_selection": VAL / "selection.json",
    }
    return {name: dict(path=C.display_path(p), sha256=sha256(p)) for name, p in files.items()}


def score_table(pred: pd.DataFrame, train_mae: dict[str, float]) -> pd.DataFrame:
    y = pred[C.TARGET].to_numpy()
    meta = {"fold", "local_date", "hour", "target_time_utc", C.TARGET}
    groups: dict[str, list] = {}
    for col in pred.columns:
        if col not in meta:
            groups.setdefault(col.partition("|")[0], []).append(col)
    dates = pd.to_datetime(pred["local_date"])
    periods = {
        "full held-out year": np.ones(len(pred), dtype=bool),
        "pre-break (Oct 2022-Mar 2023)": (dates < BREAK).to_numpy(),
        "post-break (Apr-Sep 2023)": (dates >= BREAK).to_numpy(),
    }
    quarters = dates.dt.to_period("Q")
    for q in sorted(quarters.unique()):
        periods[f"quarter {q}"] = (quarters == q).to_numpy()
    rows = []
    for model, cols in groups.items():
        for period, mask in periods.items():
            per_seed = [M.metrics_row(y[mask], pred[c].to_numpy()[mask]) for c in cols]
            mean_metrics = {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}
            sd_mae = float(np.std([s["mae_mw"] for s in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0
            n_days = int(pred.loc[mask, "local_date"].nunique())
            rows.append(dict(model=model, period=period, n_days=n_days, n_hours=int(mask.sum()), seed_sd_mae_mw=sd_mae, train_mae_mw=train_mae.get(model, np.nan), **mean_metrics))
    return pd.DataFrame(rows)


def contrast_period(daily: pd.DataFrame, mask: pd.Series, label: str) -> pd.DataFrame:
    sub = daily.loc[mask.to_numpy()]
    table = contrasts_table(sub, by_fold=False)
    table.insert(0, "period", label)
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="auto", choices=["auto", "replica", "real"])
    parser.add_argument("--force", action="store_true", help="Overwrite existing held-out outputs (only for the same frozen configuration).")
    parser.add_argument("--only-xgboost", action="store_true", help="Refit XGBoost only and keep the stored held-out predictions of all other models, which do not depend on the XGBoost engine.")
    args = parser.parse_args()
    if (TEST_DIR / "test_scores.csv").exists() and not args.force:
        raise SystemExit("Held-out scores already exist; refusing to overwrite. Use --force only for a real-xgboost replay of the frozen configuration.")
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    stored_pred, stored_train = None, {}
    if args.only_xgboost:
        stored_pred = pd.read_csv(TEST_DIR / "test_predictions.csv")
        stored_scores = pd.read_csv(TEST_DIR / "test_scores.csv")
        stored_train = stored_scores[stored_scores["period"] == "full held-out year"].set_index("model")["train_mae_mw"].dropna().to_dict()
    (TEST_DIR / "freeze_manifest.json").write_text(json.dumps(manifest(), indent=2))
    df = D.load_model_ready()
    tr, te = D.holdout_frames(df)
    out = te[["local_date", "hour", "target_time_utc", C.TARGET]].copy()
    out.insert(0, "fold", "Held-out year")
    y_te = te[C.TARGET].to_numpy()
    out["Weekly naive"] = te["demand_lag_7d"].to_numpy()
    train_mae: dict[str, float] = {}
    if args.only_xgboost:
        assert (stored_pred["local_date"].to_numpy() == out["local_date"].to_numpy()).all() and (stored_pred["hour"].to_numpy() == out["hour"].to_numpy()).all()
        for column in stored_pred.columns:
            if column not in out.columns and not column.startswith("XGBoost"):
                out[column] = stored_pred[column].to_numpy()
        train_mae = {k: v for k, v in stored_train.items() if not k.startswith("XGBoost")}
    for family in (() if args.only_xgboost else ("Linear Regression", "Polynomial LR")):
        for info in INFO_ALL:
            if family == "Polynomial LR" and info == "A":
                continue
            res = M.fit_predict(family, info, tr, {"train": tr, "test": te}, engine=args.engine)
            name = f"{family} {info}"
            out[name] = res["test"]
            train_mae[name] = M.metrics_row(tr[C.TARGET], res["train"])["mae_mw"]
            print(name, "test MAE", round(M.metrics_row(y_te, res["test"])["mae_mw"], 2), flush=True)
    for family in (("XGBoost",) if args.only_xgboost else ("Random Forest", "XGBoost")):
        params = _frozen_params(family)
        for info in INFO_ALL:
            maes = []
            name = f"{family} {info}"
            train_values = []
            for seed in C.SEEDS:
                res = M.fit_predict(family, info, tr, {"train": tr, "test": te}, seed=seed, params=params, engine=args.engine)
                out[f"{name}|seed{seed}"] = res["test"]
                train_values.append(M.metrics_row(tr[C.TARGET], res["train"])["mae_mw"])
                maes.append(M.metrics_row(y_te, res["test"])["mae_mw"])
            train_mae[name] = float(np.mean(train_values))
            print(name, "test MAE seeds", np.round(maes, 1), flush=True)

    grid, y, sets = build_grid()
    frozen = json.loads((S4 / "frozen_sarima_order.json").read_text())
    order = SarimaOrder(**frozen["spec"])
    df_days = set(df["local_date"])
    for info in (() if args.only_xgboost else ("A", "B", "B-mean", "C", "D")):
        fold = {"train_end": "2022-09-30", "valid_start": "2022-10-01", "valid_end": "2023-09-30"}
        X = None if info == "A" else sets[info]
        model, day_list, targets, preds = _sarima_fit_fold(order, y, X, grid, fold, df_days)
        name = _model_name("SARIMA/SARIMAX", info)
        forecast = pd.DataFrame({"local_date": np.repeat(day_list, 24), "hour": np.tile(np.arange(24), len(day_list)), name: np.concatenate(preds)})
        out = out.merge(forecast, on=["local_date", "hour"], validate="one_to_one", how="left")
        assert out[name].notna().all()
        train_mae[name] = float(np.mean(np.abs(model.resid_)))   # one-step CSS residual scale (documented in the report)
        print(name, "test MAE", round(M.metrics_row(out[C.TARGET], out[name])["mae_mw"], 2), flush=True)
    assert len(out) == 357 * 24
    out.to_csv(TEST_DIR / "test_predictions.csv", index=False, float_format="%.3f")
    scores = score_table(out, train_mae)
    scores.to_csv(TEST_DIR / "test_scores.csv", index=False, float_format="%.4f")
    daily = daily_loss_table(out)
    daily.to_csv(TEST_DIR / "test_daily_losses.csv", float_format="%.3f")
    dates = pd.to_datetime(daily.index.get_level_values(1))
    table_full = contrasts_table(daily, by_fold=False)
    table_full.insert(0, "period", "full held-out year")
    pre = contrast_period(daily, pd.Series(dates < BREAK), "pre-break (Oct 2022-Mar 2023)")
    post = contrast_period(daily, pd.Series(dates >= BREAK), "post-break (Apr-Sep 2023)")
    pd.concat([table_full, pre, post], ignore_index=True).to_csv(TEST_DIR / "test_pairwise_contrasts.csv", index=False, float_format="%.4f")
    # Sensitivity: the 7-day block bootstrap of the full-year RQ2 contrasts stratified within calendar quarters (the Sprint 4 approach).
    rows = []
    for family in FAMILIES:
        for ref_i, cand_i in (("A", "B"), ("A", "C"), ("B", "C"), ("C", "D")):
            ref, cand = _model_name(family, ref_i), _model_name(family, cand_i)
            if ref in daily.columns and cand in daily.columns:
                diff = (daily[ref] - daily[cand]).to_numpy()
                quarters = dates.to_period("Q").astype(str).to_numpy()
                groups = {q: diff[quarters == q] for q in sorted(set(quarters))}
                point, lo, hi = moving_block_ci(groups, block=7, reps=2000)
                rows.append(dict(family=family, reference=ref, candidate=cand, mean_of_quarter_means_gain_mw=point, ci95_low_mw=lo, ci95_high_mw=hi))
    pd.DataFrame(rows).to_csv(TEST / "test_rq2_quarter_stratified.csv", index=False, float_format="%.3f")
    selection = json.loads((VAL / "selection.json").read_text())
    winner = selection["validation_winner_model"]
    summary = {"validation_winner": winner, "validation_winner_scores": scores[(scores["model"] == winner) & (scores["period"] == "full held-out year")].to_dict("records")[0]}
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
