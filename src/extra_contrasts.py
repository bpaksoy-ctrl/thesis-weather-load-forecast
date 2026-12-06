"""Pairwise contrasts among the leading models (paired daily losses, block bootstrap, DM), for validation and held-out year."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import config as C
from .inference import paired_summary

VAL = C.RESULTS / "validation"
TEST = C.RESULTS / "test"
PAIRS = [("Polynomial LR D", "XGBoost D"), ("SARIMAX D", "XGBoost D"), ("Random Forest D", "XGBoost D"), ("Linear Regression D", "XGBoost D"), ("SARIMAX D", "Polynomial LR D"), ("Random Forest D", "Polynomial LR D")]


def run(path, by_fold, periods=None, out_name=None):
    daily = pd.read_csv(path, index_col=[0, 1])
    rows = []
    for period, mask in (periods.items() if periods is not None else [("validation", None)]):
        sub = daily if mask is None else daily[mask(daily)]
        for ref, cand in PAIRS:
            if ref not in sub.columns or cand not in sub.columns:
                continue
            diff = sub[ref] - sub[cand]
            if by_fold:
                groups = {f: diff.xs(f, level=0).to_numpy() for f in diff.index.get_level_values(0).unique()}
                fold_means = {f: float(np.mean(v)) for f, v in groups.items()}
                sizes = [(f["n_train_days"] * 24, f["n_valid_days"] * 24) for f in C.FOLDS]
                row = paired_summary(groups, fold_means=fold_means, fold_sizes=sizes)
            else:
                row = paired_summary({"held-out": diff.to_numpy()})
            rows.append(dict(period=period, reference=ref, candidate=cand, ref_mae_mw=float(sub[ref].groupby(level=0).mean().mean()), cand_mae_mw=float(sub[cand].groupby(level=0).mean().mean()), **row))
    pd.DataFrame(rows).to_csv(out_name, index=False, float_format="%.3f")
    return pd.DataFrame(rows)


def main(which="all"):
    if which in ("all", "val"):
        v = run(VAL / "daily_losses.csv", by_fold=True, out_name=VAL / "leading_model_contrasts.csv")
        print(v[["reference", "candidate", "mean_diff_mw", "ci95_low_mw", "ci95_high_mw", "win_rate_candidate_pct", "dm_p", "fold_corrected_t_p"]].round(2).to_string(index=False))
    if which in ("all", "test"):
        brk = pd.Timestamp("2023-04-01")
        periods = {"full held-out year": None, "pre-break (Oct 2022-Mar 2023)": lambda d: pd.to_datetime(d.index.get_level_values(1)) < brk, "post-break (Apr-Sep 2023)": lambda d: pd.to_datetime(d.index.get_level_values(1)) >= brk}
        t = run(TEST / "test_daily_losses.csv", by_fold=False, periods=periods, out_name=TEST / "leading_model_contrasts.csv")
        print(t[["period", "reference", "candidate", "mean_diff_mw", "ci95_low_mw", "ci95_high_mw", "win_rate_candidate_pct", "dm_p"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
