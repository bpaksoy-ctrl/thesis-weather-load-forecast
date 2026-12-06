"""Validate the XGBoost replica against the stored outputs of the real library (Sprint 3 project, old misaligned data).

Usage: python -m legacy.validate_replica --old-project /path/to/Thesis_Sprint5_Ethics_Pipeline
Runs the replica with the original settings on the same data and folds, and compares fold MAEs and predictions with the stored real XGBoost results.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from src import config as C
from src.hist_booster import HistBooster

CFG = dict(n_estimators=300, max_depth=3, learning_rate=0.05, min_child_weight=10, subsample=.8, colsample_bytree=.9, reg_lambda=10.0)
OUT = C.RESULTS / "sprint3"


def matrix(tr, va, info):
    cols, num, cat = C.predictors(info)
    pre = ColumnTransformer([("n", "passthrough", num), ("c", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), cat)])
    return pre.fit_transform(tr[cols]).astype(float), pre.transform(va[cols]).astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-project", required=True, type=Path)
    args = ap.parse_args()
    old = pd.read_csv(args.old_project / "data" / "model_ready.csv", low_memory=False)
    old["date"] = pd.to_datetime(old.local_date)
    stored = pd.read_csv(args.old_project / "results/weather_extension/weather_fold_metrics.csv")
    stored = stored[(stored.family == "XGBoost") & (stored.split == "validation")]
    preds = pd.read_csv(args.old_project / "results/weather_extension/weather_validation_predictions.csv", usecols=["fold", "model", "local_date", "hour", "prediction_mw"])
    rows = []
    for info in ("A", "B", "C", "D"):
        for fold in C.FOLDS:
            tr = old[(old.date >= C.SAMPLE_START) & (old.date <= fold["train_end"])]
            va = old[(old.date >= fold["valid_start"]) & (old.date <= fold["valid_end"])]
            Xtr, Xva = matrix(tr, va, info)
            p_all, seeds = [], [42, 1, 2, 3, 4]
            for seed in seeds:
                t0 = time.time()
                p_all.append(HistBooster(random_state=seed, **CFG).fit(Xtr, tr.demand_mw.values).predict(Xva))
            maes = [float(np.mean(np.abs(p - va.demand_mw.values))) for p in p_all]
            real = stored[(stored.model == f"XGBoost {info}") & (stored.fold == fold["fold"])].mae_mw.iloc[0]
            rp = preds[(preds.model == f"XGBoost {info}") & (preds.fold == fold["fold"])].merge(va[["local_date", "hour"]], on=["local_date", "hour"], validate="one_to_one").sort_values(["local_date", "hour"])
            order = np.lexsort((va.hour.values, va.local_date.values))
            rows.append(dict(info_set=info, fold=fold["fold"], real_xgboost_mae_mw=real, replica_seed42_mae_mw=maes[0], replica_5seed_mean_mae_mw=float(np.mean(maes)), replica_5seed_sd_mw=float(np.std(maes, ddof=1)), corr_predictions=float(np.corrcoef(p_all[0][order], rp.prediction_mw.values)[0, 1])))
    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "xgb_replica_validation.csv", index=False, float_format="%.4f")
    print(r.groupby("info_set")[["real_xgboost_mae_mw", "replica_seed42_mae_mw", "replica_5seed_mean_mae_mw"]].mean().round(2))
    print("mean abs difference (seed 42):", (r.replica_seed42_mae_mw - r.real_xgboost_mae_mw).abs().mean(), "; min corr:", r.corr_predictions.min())


if __name__ == "__main__":
    main()
