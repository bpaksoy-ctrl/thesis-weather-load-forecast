"""Model factory: every family goes through the same fold-fitted preprocessing protocol (Sprint 2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .hist_booster import HistBooster


def xgboost_available() -> bool:
    try:
        import xgboost  # noqa: F401
        return True
    except Exception:
        return False


def resolve_engine(engine: str) -> str:
    if engine == "auto":
        return "real" if xgboost_available() else "replica"
    return engine


def build_estimator(family: str, seed: int, params: dict | None, engine: str):
    params = dict(params or {})
    if family in ("Linear Regression", "Polynomial LR"):
        return LinearRegression()
    if family == "Random Forest":
        return RandomForestRegressor(n_estimators=C.RF_N_TREES, n_jobs=-1, random_state=seed, **params)
    if family == "XGBoost":
        config = {**C.XGB_BASE, **params}
        if resolve_engine(engine) == "real":
            from xgboost import XGBRegressor
            return XGBRegressor(objective="reg:squarederror", tree_method="hist", n_jobs=1, random_state=seed, **config)
        return HistBooster(random_state=seed, **config)
    raise ValueError(family)


def make_pipeline(family: str, info: str, seed: int = 42, params: dict | None = None, engine: str = "auto"):
    polynomial = family == "Polynomial LR"
    columns, numeric, categorical = C.predictors(info, polynomial=polynomial)
    scale = StandardScaler() if family in ("Linear Regression", "Polynomial LR") else "passthrough"
    pre = ColumnTransformer([
        ("numeric", scale, numeric),
        ("calendar", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), categorical),
    ])
    return columns, Pipeline([("preprocess", pre), ("model", build_estimator(family, seed, params, engine))])


def metrics_row(y, yhat) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    error = yhat - y
    return {"mae_mw": float(np.mean(np.abs(error))), "rmse_mw": float(np.sqrt(np.mean(error ** 2))),
            "mape_pct": float(100 * np.mean(np.abs(error) / y)), "bias_mw": float(error.mean())}


def fit_predict(family: str, info: str, train: pd.DataFrame, others: dict[str, pd.DataFrame], seed: int = 42, params: dict | None = None, engine: str = "auto"):
    columns, model = make_pipeline(family, info, seed, params, engine)
    if set(columns) & C.FORBIDDEN_PREDICTORS:
        raise AssertionError("Leakage risk in predictor list.")
    model.fit(train[columns], train[C.TARGET])
    return {name: np.asarray(model.predict(frame[columns]), dtype=float) for name, frame in others.items()}
