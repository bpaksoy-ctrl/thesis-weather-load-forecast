"""Central configuration: paths, the 1,070-day sample design, folds and feature sets.

Everything that defines the experiment lives here so that all modules share one definition.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Inputs. RAW holds 01_ENTSOE_Origineel/, 02_KNMI_Uurmetingen_De_Bilt/, 03_OPSD_Raw/ and 04_HARMONIE_Uit_GRIB_Geextraheerd/.
# The repository ships the subsets the pipeline needs in data/raw (see data/README.md); THESIS_RAW can point to the full original downloads instead.
RAW = Path(os.environ.get("THESIS_RAW", str(ROOT / "data" / "raw"))).expanduser()
DATA = ROOT / "data"                       # shipped inputs: raw subsets, holidays, CBS table, reference files
HOLIDAYS = DATA / "dutch_public_holidays.csv"
EXTERNAL = DATA / "external"               # cached downloads used by the break investigation and the regional check
# Outputs. THESIS_OUTPUT redirects everything the pipeline writes (derived table, results, figures), so that a full rerun
# can be compared with the frozen results without overwriting them. By default the outputs live in the repository itself.
OUTPUT = Path(os.environ.get("THESIS_OUTPUT", str(ROOT))).expanduser()
RESULTS = OUTPUT / "results"
FIGURES = OUTPUT / "figures"
MODEL_READY = OUTPUT / "data" / "model_ready_v2.csv"


def display_path(path: Path) -> str:
    """Path relative to the output root or the repository, for manifests and logs."""
    path = Path(path).resolve()
    for base in (OUTPUT.resolve(), ROOT.resolve()):
        try:
            return str(path.relative_to(base))
        except ValueError:
            continue
    return str(path)

TZ = "Europe/Amsterdam"
TARGET = "demand_mw"
ORIGIN_HOUR_UTC = 6
LAG_DAYS = (2, 7, 14)

SAMPLE_START = "2020-10-02"
SAMPLE_END = "2023-09-30"
TEST_START = pd.Timestamp("2022-10-01")
TEST_END = pd.Timestamp("2023-09-30")
N_DAYS = 1070
N_PRETEST_DAYS = 713
N_TEST_DAYS = 357

# Expanding-window validation design (Sprint 2): unchanged.
FOLDS = [
    {"fold": "Fold 1", "train_end": "2021-09-30", "valid_start": "2021-10-01", "valid_end": "2021-12-31", "n_train_days": 356, "n_valid_days": 88},
    {"fold": "Fold 2", "train_end": "2021-12-31", "valid_start": "2022-01-01", "valid_end": "2022-03-31", "n_train_days": 444, "n_valid_days": 88},
    {"fold": "Fold 3", "train_end": "2022-03-31", "valid_start": "2022-04-01", "valid_end": "2022-06-30", "n_train_days": 532, "n_valid_days": 89},
    {"fold": "Fold 4", "train_end": "2022-06-30", "valid_start": "2022-07-01", "valid_end": "2022-09-30", "n_train_days": 621, "n_valid_days": 92},
]

NUMERIC_LAGS = ["demand_lag_2d", "demand_lag_7d", "demand_lag_14d"]
CALENDAR = ["hour", "day_of_week", "month"]
WEATHER = {
    "A": [],
    "B": ["temperature_obs_prev24h_mean_c", "temperature_obs_prev24h_min_c", "temperature_obs_prev24h_max_c"],
    "B-mean": ["temperature_obs_prev24h_mean_c"],
    "C": ["temperature_fcst_c"],
    "D": ["temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2"],
}
INFO_SETS = ("A", "B", "C", "D")
SQUARE_SOURCE = {"B": "temperature_obs_prev24h_mean_c", "B-mean": "temperature_obs_prev24h_mean_c", "C": "temperature_fcst_c", "D": "temperature_fcst_c"}

# Columns that may exist in the table but must never be used as predictors.
FORBIDDEN_PREDICTORS = {
    TARGET, "temperature_obs_target_c", "relative_humidity_obs_target_pct", "solar_radiation_obs_target_j_m2",
    "daily_obs_tmax_c", "daily_obs_tmin_c", "candidate_hot_day_ge30C", "candidate_hot_day_ge35C",
    "candidate_cold_day_le_minus5C", "target_time_utc", "target_time_local", "forecast_origin_utc", "lead_hour",
}


def predictors(info: str, polynomial: bool = False) -> tuple[list[str], list[str], list[str]]:
    """Return (all columns, numeric columns, categorical columns) for an information set."""
    if info not in WEATHER:
        raise ValueError(f"Unknown information set: {info}")
    numeric = NUMERIC_LAGS + WEATHER[info]
    if polynomial:
        if info == "A":
            raise ValueError("The quadratic term needs a temperature variable (B/C/D only).")
        numeric = numeric + [SQUARE_SOURCE[info] + "_squared"]
    columns = numeric + CALENDAR
    if set(columns) & FORBIDDEN_PREDICTORS:
        raise AssertionError("Forbidden predictor in information set " + info)
    return columns, numeric, CALENDAR


# ---------------------------------------------------------------------------------------------------------------------
# Hyperparameter search spaces. Fixed in advance; selection uses only the four validation folds (mean-fold MAE, set D).
# The eight XGBoost configurations of Sprint 4 are kept unchanged. Four higher-capacity configurations are added so that the
# search is not truncated at shallow trees (documented as amendment A4 in docs/protocol_amendments.md).
XGB_BASE = dict(n_estimators=300, max_depth=3, learning_rate=0.05, min_child_weight=10.0, subsample=0.8, colsample_bytree=0.9, reg_lambda=10.0)
XGB_GRID = {
    "sprint3_original": {},
    "depth2_reg20": dict(max_depth=2, n_estimators=300, learning_rate=0.05, min_child_weight=15, subsample=0.9, colsample_bytree=1.0, reg_lambda=20.0),
    "depth2_slow": dict(max_depth=2, n_estimators=500, learning_rate=0.03, min_child_weight=15, subsample=0.85, colsample_bytree=0.9, reg_lambda=20.0),
    "depth2_strongreg": dict(max_depth=2, n_estimators=250, learning_rate=0.04, min_child_weight=30, subsample=0.9, colsample_bytree=1.0, reg_lambda=30.0),
    "depth3_reg30": dict(max_depth=3, n_estimators=300, learning_rate=0.035, min_child_weight=20, subsample=0.8, colsample_bytree=0.9, reg_lambda=30.0),
    "depth2_short": dict(max_depth=2, n_estimators=180, learning_rate=0.06, min_child_weight=20, subsample=0.85, colsample_bytree=0.9, reg_lambda=15.0),
    "depth3_sparse": dict(max_depth=3, n_estimators=350, learning_rate=0.04, min_child_weight=10, subsample=0.85, colsample_bytree=0.85, reg_lambda=20.0, reg_alpha=1.0),
    "depth4_check": dict(max_depth=4, n_estimators=200, learning_rate=0.04, min_child_weight=20, subsample=0.85, colsample_bytree=0.9, reg_lambda=20.0),
    # Amendment A4: higher-capacity candidates, declared before any corrected-data validation run of XGBoost.
    "depth4_more": dict(max_depth=4, n_estimators=500, learning_rate=0.05, min_child_weight=10, subsample=0.8, colsample_bytree=0.9, reg_lambda=10.0),
    "depth5_slow": dict(max_depth=5, n_estimators=600, learning_rate=0.03, min_child_weight=10, subsample=0.8, colsample_bytree=0.9, reg_lambda=10.0),
    "depth6_slow": dict(max_depth=6, n_estimators=400, learning_rate=0.03, min_child_weight=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=20.0),
    "depth8_slow": dict(max_depth=8, n_estimators=500, learning_rate=0.02, min_child_weight=30, subsample=0.8, colsample_bytree=0.7, reg_lambda=30.0),
}
RF_GRID = {
    "leaf5_feat33": dict(min_samples_leaf=5, max_features=0.33, max_depth=None),
    "leaf20_feat33": dict(min_samples_leaf=20, max_features=0.33, max_depth=None),
    "leaf5_feat60": dict(min_samples_leaf=5, max_features=0.60, max_depth=None),
    "leaf20_feat60": dict(min_samples_leaf=20, max_features=0.60, max_depth=None),
    "leaf50_feat60": dict(min_samples_leaf=50, max_features=0.60, max_depth=None),
    "depth12_leaf10_feat50": dict(min_samples_leaf=10, max_features=0.50, max_depth=12),
}
RF_N_TREES = 300
SEEDS = (42, 1, 2, 3, 4)   # five fixed seeds (Sprint 2 protocol); 42 is the reference seed of the earlier sprints.

# Candidate SARIMA orders (literature-motivated double-seasonal specifications, compared on the pre-test folds only).
SARIMA_CANDIDATES = [
    dict(name="S1", p=1, d=0, q=1, P24=0, D24=0, Q24=0, P168=0, D168=1, Q168=1),
    dict(name="S2", p=1, d=0, q=1, P24=1, D24=0, Q24=1, P168=0, D168=1, Q168=1),
    dict(name="S3", p=2, d=0, q=1, P24=1, D24=0, Q24=1, P168=0, D168=1, Q168=1),
    dict(name="S4", p=1, d=0, q=1, P24=0, D24=1, Q24=1, P168=0, D168=1, Q168=1),
    dict(name="S5", p=1, d=0, q=1, P24=1, D24=0, Q24=1, P168=1, D168=1, Q168=1),
]
FAMILY_ORDER = ["Weekly naive", "SARIMA/SARIMAX", "Linear Regression", "Polynomial LR", "Random Forest", "XGBoost"]


def xgb_label() -> str:
    """Display name: the dagger marks numbers that come from the NumPy replica; results from the real xgboost library carry no mark."""
    import json as _json
    frozen = RESULTS / "sprint4" / "frozen_hyperparameters.json"
    engine = _json.loads(frozen.read_text()).get("xgboost_engine", "") if frozen.exists() else ""
    return "XGBoost" if "library" in engine else "XGBoost\u2020"
