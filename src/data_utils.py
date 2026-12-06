"""Shared data access: load the model-ready table and enforce the day/fold structure."""
from __future__ import annotations

import pandas as pd

from . import config as C


def load_model_ready() -> pd.DataFrame:
    df = pd.read_csv(C.MODEL_READY, low_memory=False)
    df["date"] = pd.to_datetime(df["local_date"])
    for source, _ in {(v, 0) for v in C.SQUARE_SOURCE.values()}:
        df[source + "_squared"] = df[source] ** 2
    if len(df) != C.N_DAYS * 24 or df["date"].nunique() != C.N_DAYS:
        raise AssertionError("Unexpected dataset shape.")
    if not (df.groupby("date").size() == 24).all():
        raise AssertionError("Each retained day must have 24 rows.")
    if df["target_time_utc"].duplicated().any():
        raise AssertionError("Duplicate target stamps.")
    return df.sort_values(["date", "hour"]).reset_index(drop=True)


def fold_frames(df: pd.DataFrame, fold: dict):
    tr = df.loc[(df["date"] >= C.SAMPLE_START) & (df["date"] <= fold["train_end"])]
    va = df.loc[(df["date"] >= fold["valid_start"]) & (df["date"] <= fold["valid_end"])]
    assert tr["date"].nunique() == fold["n_train_days"], "train days"
    assert va["date"].nunique() == fold["n_valid_days"], "valid days"
    assert tr["date"].max() < va["date"].min(), "chronology"
    assert va["date"].max() < C.TEST_START, "validation must stay before the held-out year"
    return tr, va


def holdout_frames(df: pd.DataFrame):
    tr = df.loc[(df["date"] >= C.SAMPLE_START) & (df["date"] < C.TEST_START)]
    te = df.loc[(df["date"] >= C.TEST_START) & (df["date"] <= C.TEST_END)]
    assert tr["date"].nunique() == C.N_PRETEST_DAYS and te["date"].nunique() == C.N_TEST_DAYS
    assert tr["date"].max() < te["date"].min()
    return tr, te
