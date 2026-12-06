"""Sprint 6, RQ3: which demand-history, calendar and weather inputs drive the forecasts of the best-performing models.

RQ3 (Sprint 2): "Which historical demand, calendar, and weather features contribute most consistently to the predictions of the
best-performing forecasting models?"

Models explained: the best configuration of each of the four strongest families on the validation folds, all with feature set D:
XGBoost D (validation winner, 469.4 MW), SARIMAX D (487.6), Polynomial LR D (491.6) and Random Forest D (501.9). Every model is
refitted exactly as in the validation and held-out stages (same training windows, frozen hyperparameters, the five seeds) and its
unpermuted forecasts are checked against the stored forecasts before anything is explained. The explanations therefore describe
the models that were scored, not look-alikes.

Methods. Items marked post-hoc were added in Sprint 6 and are logged as P6 and P7 in docs/post_hoc_analyses.md.
  1. Permutation feature importance (PFI), the primary method (Fisher, Rudin & Dominici, 2019; Molnar, 2025, ch. 8.5).
     For each validation fold, one input is permuted across the fold's validation hours and the increase in MAE (MW) is recorded;
     20 repeats per input and fold. The same permutations are used for every model, so model comparisons are paired.
     Inputs are permuted at the semantic level: the raw hour column is permuted before one-hot encoding, so all hour dummies move
     together, and the squared temperature of the Polynomial LR is recomputed from the permuted temperature.
  2. Grouped PFI for demand history, calendar and the weather forecast (all inputs of a group share one permutation).
  3. Conditional PFI (post-hoc). Whole days are swapped within the same month and weekday, so a permuted input keeps its hour,
     weekday and seasonal pattern and only the information specific to the day is removed. This answers the known weakness of
     marginal PFI with correlated inputs (Lecture 3): marginal permutation can, for example, put midday sunshine at midnight.
  4. TreeSHAP for XGBoost D (Lundberg & Lee, 2017), computed exactly by xgboost (pred_contribs) and cross-checked with the shap
     package. Contributions of the one-hot columns are summed back to their calendar input, which SHAP's additivity allows.
  5. First-order ALE curves for the three weather inputs (post-hoc; Apley & Zhu, 2020), for direction and shape.
  6. Supporting, model-internal measures: XGBoost total gain, Random Forest impurity decrease, exact linear attributions and
     standardised coefficients of the Polynomial LR, regression coefficients of SARIMAX.
  7. PFI and SHAP of the final models (refitted on the 713 pre-test days) on the held-out year, before and after the 1 April 2023
     change (post-hoc). The held-out year was scored earlier; these numbers describe the models and change no score or selection.

SARIMAX. Demand history and calendar enter SARIMAX through its seasonal error model, not as regressors, so SARIMAX has importance
values for its three weather regressors only. The forecast is linear in the regressors at the target hours,
    forecast = error-model forecast + x_target' beta,
so permuting a regressor changes the forecast by exactly (x_permuted - x) beta. Demand history before the origin stays as observed.

Interpretation is predictive, not causal: a large importance means the model relies on the input to reach its accuracy.

Outputs: results/sprint6/. Usage: python -m src.sprint6_explain [--repeats 20] [--quick] [--summarise-only]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config as C
from . import data_utils as D
from . import models as M
from .run_validation import S4, VAL, _frozen_params, _sarima_fit_fold
from .sarima_setup import build_grid, day_targets
from .sarimax_css import SarimaOrder
from .sprint5_common import BREAK, DAYPARTS

OUT = C.RESULTS / "sprint6"
TEST_DIR = C.RESULTS / "test"
INFO = "D"
PFI_SEED = 2026      # seeds the permutations; fixed so that every rerun draws the same permutations
REPEATS = 20         # permutations per input and evaluation window (pre-registered)
ALE_BINS = 20        # quantile bins of the pooled validation hours
SHAP_CHECK_ROWS = 300
STORED_TOLERANCE_MW = 0.01

FEATURES = {
    "demand_lag_2d": ("Demand 2 days before", "Demand history"),
    "demand_lag_7d": ("Demand 7 days before", "Demand history"),
    "demand_lag_14d": ("Demand 14 days before", "Demand history"),
    "hour": ("Hour of day", "Calendar"),
    "day_of_week": ("Day of week", "Calendar"),
    "month": ("Month", "Calendar"),
    "temperature_fcst_c": ("Temperature forecast", "Weather forecast"),
    "relative_humidity_fcst_pct": ("Humidity forecast", "Weather forecast"),
    "solar_radiation_fcst_j_m2": ("Radiation forecast", "Weather forecast"),
}
GROUPS = {g: [f for f, (_, grp) in FEATURES.items() if grp == g] for g in ("Demand history", "Calendar", "Weather forecast")}
WEATHER = list(C.WEATHER[INFO])
# Calendar inputs define the strata of the conditional permutation, so they cannot be permuted conditionally.
CONDITIONAL_FEATURES = list(C.NUMERIC_LAGS) + WEATHER
assert set(FEATURES) == set(C.NUMERIC_LAGS + C.CALENDAR + WEATHER), "feature list out of step with config.py"


@dataclass(frozen=True)
class ModelSpec:
    name: str        # column name in the stored forecast files
    family: str
    seeds: tuple     # (None,) for deterministic models


MODELS = (
    ModelSpec("XGBoost D", "XGBoost", tuple(C.SEEDS)),
    ModelSpec("SARIMAX D", "SARIMA/SARIMAX", (None,)),
    ModelSpec("Polynomial LR D", "Polynomial LR", (None,)),
    ModelSpec("Random Forest D", "Random Forest", tuple(C.SEEDS)),
)


def _log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def seed_label(seed) -> str:
    return "-" if seed is None else str(seed)


# ---------------------------------------------------------------------------------------------------------------------
# Evaluation windows and fitting contexts
@dataclass
class Window:
    period: str            # "validation", "held-out before change" or "held-out after change"
    name: str              # "Fold 1" ... "Fold 4", "before change", "after change"
    number: int            # enters the permutation seed, so each window has its own permutations
    frame: pd.DataFrame    # evaluation hours, sorted by date and hour, 24 rows per day

    @property
    def y(self) -> np.ndarray:
        return self.frame[C.TARGET].to_numpy(dtype=float)


@dataclass
class Context:
    label: str             # "Fold 1" ... "Fold 4" or "Final model"
    train: pd.DataFrame
    sarima_window: dict    # train_end / valid_start / valid_end, as used by the SARIMA stages
    windows: list = field(default_factory=list)


def build_contexts(df: pd.DataFrame, folds: list[str] | None, heldout: bool) -> list[Context]:
    contexts = []
    for number, fold in enumerate(C.FOLDS, start=1):
        if folds and fold["fold"] not in folds:
            continue
        train, valid = D.fold_frames(df, fold)
        contexts.append(Context(fold["fold"], train, fold, [Window("validation", fold["fold"], number, valid.reset_index(drop=True))]))
    if heldout:
        train, test = D.holdout_frames(df)
        test = test.reset_index(drop=True)
        before = test["local_date"] < BREAK
        windows = [Window("held-out before change", "before change", 11, test[before].reset_index(drop=True)),
                   Window("held-out after change", "after change", 12, test[~before].reset_index(drop=True))]
        contexts.append(Context("Final model", train, {"train_end": "2022-09-30", "valid_start": "2022-10-01", "valid_end": "2023-09-30"}, windows))
    return contexts


def load_stored_forecasts() -> pd.DataFrame:
    """Stored validation and held-out forecasts of the explained models, keyed by local date and hour."""
    val = pd.read_csv(VAL / "ml_predictions.csv").merge(
        pd.read_csv(VAL / "sarima_predictions.csv")[["local_date", "hour", "SARIMAX D"]], on=["local_date", "hour"], validate="one_to_one")
    test = pd.read_csv(TEST_DIR / "test_predictions.csv")
    keep = ["local_date", "hour"] + [c for c in test.columns if c.split("|")[0] in {m.name for m in MODELS}]
    return pd.concat([val[keep], test[keep]], ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------------
# Forecasters: one interface for the tabular pipelines and SARIMAX
class TabularForecaster:
    """A fitted scikit-learn pipeline (fold-fitted preprocessing plus model), built and fitted exactly as in the validation stage."""

    def __init__(self, spec: ModelSpec, seed, train: pd.DataFrame, params: dict | None = None):
        if params is None and spec.family in ("XGBoost", "Random Forest"):
            params = _frozen_params(spec.family)    # the frozen configuration; tests pass small settings instead
        self.family = spec.family
        self.columns, self.pipe = M.make_pipeline(spec.family, INFO, seed=42 if seed is None else seed, params=params, engine="real")
        self.pipe.fit(train[self.columns], train[C.TARGET])
        self.train = train

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.pipe.predict(frame[self.columns]), dtype=float)

    def predict_with(self, frame: pd.DataFrame, replacements: dict[str, np.ndarray]) -> np.ndarray:
        """Forecasts after replacing inputs. Each replacement has shape (k, n): k versions of the input for the n rows.

        The k versions are stacked and predicted in one call; returns an array of shape (k, n).
        """
        k = next(iter(replacements.values())).shape[0]
        base = frame[self.columns].reset_index(drop=True)
        stacked = pd.concat([base] * k, ignore_index=True)
        for feature, values in replacements.items():
            stacked[feature] = np.asarray(values).ravel()
            if feature + "_squared" in stacked.columns:   # Polynomial LR: keep the squared term consistent with the new temperature
                stacked[feature + "_squared"] = stacked[feature].astype(float) ** 2
        return self.predict(stacked).reshape(k, len(base))

    def transformed(self, frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        """Model matrix after preprocessing, with the semantic input of every column."""
        pre = self.pipe.named_steps["preprocess"]
        names = []
        for name in pre.get_feature_names_out():
            kind, column = name.split("__", 1)
            if kind == "calendar":
                column = next(f for f in C.CALENDAR if column.startswith(f + "_"))
            names.append(column.removesuffix("_squared"))
        return np.asarray(pre.transform(frame[self.columns]), dtype=float), names


class SarimaxForecaster:
    """SARIMAX D with fixed parameters, restricted to the hours of one evaluation window.

    The forecast at a target hour is the error-model forecast plus x' beta (regressors standardised with the constants of the first
    fold's training window). Replacing the regressors at the target hours therefore shifts the forecast by (z_new - z) beta.
    """

    def __init__(self, model, base: np.ndarray, z: np.ndarray, frame: pd.DataFrame):
        self.model = model
        self.beta = np.asarray(model.beta_, dtype=float)
        self.base = base
        self.z = z
        # Recover the standardisation constants: the raw table value equals mu + sd * z exactly at every evaluation hour.
        self.mu, self.sd, self.max_residual = np.empty(len(WEATHER)), np.empty(len(WEATHER)), 0.0
        for j, column in enumerate(WEATHER):
            raw = frame[column].to_numpy(dtype=float)
            design = np.column_stack([np.ones(len(raw)), z[:, j]])
            (self.mu[j], self.sd[j]), *_ = np.linalg.lstsq(design, raw, rcond=None)
            self.max_residual = max(self.max_residual, float(np.max(np.abs(raw - design @ np.array([self.mu[j], self.sd[j]]))) / np.std(raw)))

    def predict(self, frame: pd.DataFrame | None = None) -> np.ndarray:
        return self.base.copy()

    def predict_with(self, frame: pd.DataFrame, replacements: dict[str, np.ndarray]) -> np.ndarray:
        k = next(iter(replacements.values())).shape[0]
        delta = np.zeros((k, len(self.base)))
        for feature, values in replacements.items():
            j = WEATHER.index(feature)
            z_new = (np.asarray(values, dtype=float) - self.mu[j]) / self.sd[j]
            delta += (z_new - self.z[None, :, j]) * self.beta[j]
        return self.base[None, :] + delta


@dataclass
class SarimaxFit:
    model: object
    days: list             # forecast days, in order
    origins: np.ndarray    # grid index of the last load observation usable for each day
    targets: list          # grid indices of the 24 target hours of each day
    forecasters: dict      # window name -> SarimaxForecaster


def fit_sarimax(context: Context, grid, y_grid, X, order, df_days) -> SarimaxFit:
    """Fit SARIMAX D on the context's training window, as the validation and held-out stages do; one forecaster per window."""
    model, days, targets, preds = _sarima_fit_fold(order, y_grid, X, grid, context.sarima_window, df_days)
    origins, _ = day_targets(grid, days)
    rows = pd.DataFrame({"local_date": np.repeat(days, 24), "hour": np.tile(np.arange(24), len(days))})
    base = np.concatenate(preds)
    z = X[np.concatenate(targets)]
    forecasters = {}
    for window in context.windows:
        mask = rows["local_date"].isin(set(window.frame["local_date"])).to_numpy()
        assert (rows.loc[mask, "local_date"].to_numpy() == window.frame["local_date"].to_numpy()).all()
        assert (rows.loc[mask, "hour"].to_numpy() == window.frame["hour"].to_numpy()).all()
        forecasters[window.name] = SarimaxForecaster(model, base[mask], z[mask], window.frame)
    return SarimaxFit(model, list(days), origins, targets, forecasters)


# ---------------------------------------------------------------------------------------------------------------------
# Permutations
def marginal_orders(n: int, rng: np.random.Generator, repeats: int) -> np.ndarray:
    """Row permutations of the evaluation hours, shape (repeats, n)."""
    return np.stack([rng.permutation(n) for _ in range(repeats)])


def day_swap_orders(frame: pd.DataFrame, rng: np.random.Generator, repeats: int) -> np.ndarray:
    """Conditional permutation: each day takes the 24 hourly values of another day with the same month and weekday.

    Within each (month, weekday) stratum the days are put in random order and every day receives the values of the next day in that
    cycle, so no day keeps its own values. The hour of a value never changes. Returns row indices, shape (repeats, n).
    """
    hours = frame["hour"].to_numpy()
    assert len(frame) % 24 == 0 and (hours.reshape(-1, 24) == np.arange(24)).all(), "window must hold complete days sorted by hour"
    per_day = frame.iloc[::24]
    strata = pd.Series(np.arange(len(per_day))).groupby([per_day["month"].to_numpy(), per_day["day_of_week"].to_numpy()]).indices
    out = np.empty((repeats, len(frame)), dtype=np.int64)
    for r in range(repeats):
        source = np.arange(len(per_day))
        for members in strata.values():
            if len(members) > 1:
                cycle = rng.permutation(members)
                source[cycle] = np.roll(cycle, -1)
        out[r] = (source[:, None] * 24 + np.arange(24)).ravel()
    return out


def window_orders(window: Window, repeats: int) -> dict[str, np.ndarray]:
    return {
        "marginal": marginal_orders(len(window.frame), np.random.default_rng([PFI_SEED, window.number, 1]), repeats),
        "conditional": day_swap_orders(window.frame, np.random.default_rng([PFI_SEED, window.number, 2]), repeats),
    }


def units_for(spec: ModelSpec, method: str) -> list[tuple[str, str, list[str]]]:
    """(unit type, unit name, inputs) permuted together. SARIMAX only has the weather regressors."""
    if spec.family == "SARIMA/SARIMAX":
        features, groups = WEATHER, {"Weather forecast": WEATHER}
    elif method == "marginal":
        features, groups = list(FEATURES), GROUPS
    else:
        features, groups = CONDITIONAL_FEATURES, {g: m for g, m in GROUPS.items() if g != "Calendar"}
    return [("feature", f, [f]) for f in features] + [("group", g, list(m)) for g, m in groups.items()]


def permutation_importance(forecaster, window: Window, units, orders: dict[str, np.ndarray], base_pred: np.ndarray, keys: dict):
    """Increase in MAE (MW) per unit, method and repeat; also the increase per daypart (mean over repeats)."""
    y = window.y
    abs_base = np.abs(base_pred - y)
    mae_base = float(abs_base.mean())
    hours = window.frame["hour"].to_numpy()
    parts = {name: np.isin(hours, list(hrs)) for name, hrs in DAYPARTS.items()}
    rows, daypart_rows = [], []
    for method, idx in orders.items():
        for unit_type, unit, inputs in units[method]:
            replacements = {f: window.frame[f].to_numpy()[idx] for f in inputs}
            abs_perm = np.abs(forecaster.predict_with(window.frame, replacements) - y[None, :])
            mae_perm = abs_perm.mean(axis=1)
            for r, value in enumerate(mae_perm):
                rows.append({**keys, "method": method, "unit_type": unit_type, "unit": unit, "repeat": r,
                             "mae_base_mw": mae_base, "mae_permuted_mw": float(value), "importance_mw": float(value - mae_base)})
            for part, mask in parts.items():
                daypart_rows.append({**keys, "method": method, "unit_type": unit_type, "unit": unit, "daypart": part,
                                     "mae_base_mw": float(abs_base[mask].mean()), "importance_mw": float(abs_perm[:, mask].mean() - abs_base[mask].mean())})
    return rows, daypart_rows


# ---------------------------------------------------------------------------------------------------------------------
# ALE, SHAP and model-internal measures
def ale_edges(values: np.ndarray, bins: int = ALE_BINS) -> np.ndarray:
    """Quantile bin edges; repeated quantiles (night-time radiation is zero) collapse into one edge."""
    return np.unique(np.quantile(np.asarray(values, dtype=float), np.linspace(0, 1, bins + 1)))


def ale_local_effects(forecaster, frame: pd.DataFrame, feature: str, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sums and counts of f(upper edge) - f(lower edge) per bin, over the rows whose value falls in the bin (Apley & Zhu, 2020)."""
    x = frame[feature].to_numpy(dtype=float)
    k = np.clip(np.searchsorted(edges, x, side="left"), 1, len(edges) - 1)
    pred = forecaster.predict_with(frame, {feature: np.stack([edges[k - 1], edges[k]])})
    diff = pred[1] - pred[0]
    n_bins = len(edges) - 1
    return np.bincount(k - 1, weights=diff, minlength=n_bins), np.bincount(k - 1, minlength=n_bins).astype(float)


def ale_curve(sums: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Accumulated, centred ALE at the bin edges (empty bins add nothing)."""
    local = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    ale = np.concatenate([[0.0], np.cumsum(local)])
    centre = np.sum(counts * (ale[:-1] + ale[1:]) / 2) / counts.sum()
    return ale - centre


def xgb_contributions(forecaster: TabularForecaster, frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Exact TreeSHAP values per semantic input (one-hot columns summed), the bias term and the additivity error (MW)."""
    import xgboost as xgb

    matrix, names = forecaster.transformed(frame)
    booster = forecaster.pipe.named_steps["model"].get_booster()
    contrib = booster.predict(xgb.DMatrix(matrix), pred_contribs=True).astype(float)
    per_input = pd.DataFrame({f: contrib[:, [i for i, n in enumerate(names) if n == f]].sum(axis=1) for f in FEATURES})
    additivity = float(np.max(np.abs(contrib.sum(axis=1) - forecaster.predict(frame))))
    return per_input, contrib[:, -1], additivity


def shap_package_check(forecaster: TabularForecaster, frame: pd.DataFrame) -> float:
    """Largest difference (MW) between xgboost's pred_contribs and the shap package's TreeExplainer on a sample of rows."""
    import shap
    import xgboost as xgb

    matrix, _ = forecaster.transformed(frame.iloc[:SHAP_CHECK_ROWS])
    model = forecaster.pipe.named_steps["model"]
    ours = model.get_booster().predict(xgb.DMatrix(matrix), pred_contribs=True)[:, :-1]
    theirs = shap.TreeExplainer(model).shap_values(matrix)
    return float(np.max(np.abs(ours - theirs)))


def linear_attributions(forecaster: TabularForecaster, frame: pd.DataFrame) -> pd.DataFrame:
    """Exact attributions of a linear model: coefficient times (value minus training mean), summed per semantic input.

    For a linear model these are the interventional SHAP values; the linear and squared temperature terms are one input.
    """
    matrix, names = forecaster.transformed(frame)
    train_matrix, _ = forecaster.transformed(forecaster.train)
    coef = forecaster.pipe.named_steps["model"].coef_
    phi = (matrix - train_matrix.mean(axis=0)) * coef
    return pd.DataFrame({f: phi[:, [i for i, n in enumerate(names) if n == f]].sum(axis=1) for f in FEATURES})


def internal_measures(spec: ModelSpec, forecaster, context: str, seed) -> list[dict]:
    """Model-internal (type 1) importance measures; supporting evidence only."""
    rows = []
    keys = {"context": context, "model": spec.name, "seed": seed_label(seed)}
    if spec.family == "XGBoost":
        _, names = forecaster.transformed(forecaster.train.iloc[:1])
        gain = forecaster.pipe.named_steps["model"].get_booster().get_score(importance_type="total_gain")
        totals = {f: 0.0 for f in FEATURES}
        for key, value in gain.items():
            totals[names[int(key[1:])]] += value
        whole = sum(totals.values())
        rows += [{**keys, "measure": "total gain share", "feature": f, "value": v / whole} for f, v in totals.items()]
    elif spec.family == "Random Forest":
        _, names = forecaster.transformed(forecaster.train.iloc[:1])
        mdi = forecaster.pipe.named_steps["model"].feature_importances_
        rows += [{**keys, "measure": "impurity decrease share", "feature": f, "value": float(sum(v for v, n in zip(mdi, names) if n == f))} for f in FEATURES]
    elif spec.family == "Polynomial LR":
        pre = forecaster.pipe.named_steps["preprocess"]
        coef = forecaster.pipe.named_steps["model"].coef_
        for name, value in zip(pre.get_feature_names_out(), coef):
            kind, column = name.split("__", 1)
            if kind == "numeric":   # standardised inputs: MW per training standard deviation
                rows.append({**keys, "measure": "standardised coefficient (MW per SD)", "feature": column, "value": float(value)})
    else:
        for j, f in enumerate(WEATHER):
            rows.append({**keys, "measure": "coefficient (MW per SD)", "feature": f, "value": float(forecaster.beta[j])})
            rows.append({**keys, "measure": "coefficient (MW per unit)", "feature": f, "value": float(forecaster.beta[j] / forecaster.sd[j])})
    return rows




def sarimax_recursion_check(fit: SarimaxFit, window: Window, forecaster: SarimaxForecaster, y_grid, X, order: np.ndarray, n_days: int = 5) -> float:
    """Largest difference (MW) between the closed-form permuted SARIMAX forecast and the full forecasting recursion.

    For a few days, the three regressors at the day's 24 target hours are replaced by permuted values and the day is forecast again
    with SarimaxCSS.forecast_rolling. The history before the origin is untouched, as in the closed form.
    """
    position = {d: i for i, d in enumerate(fit.days)}
    window_days = window.frame["local_date"].to_numpy()[::24]
    closed = forecaster.predict_with(window.frame, {f: window.frame[f].to_numpy()[order][None, :] for f in WEATHER})[0]
    worst = 0.0
    for d in np.unique(np.linspace(0, len(window_days) - 1, n_days).astype(int)):
        i = position[window_days[d]]
        rows = np.arange(d * 24, d * 24 + 24)
        X_mod = X.copy()
        X_mod[fit.targets[i]] = forecaster.z[order[rows]]
        recursion = fit.model.forecast_rolling(y_grid, X_mod, fit.origins[i:i + 1], [fit.targets[i]])[0]
        worst = max(worst, float(np.max(np.abs(recursion - closed[rows]))))
    return worst


# ---------------------------------------------------------------------------------------------------------------------
def run(out, repeats: int, seeds: tuple | None, folds: list[str] | None, heldout: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    df = D.load_model_ready()
    stored = load_stored_forecasts()
    grid, y_grid, X_sets = build_grid()
    X = X_sets[INFO]
    sarima_order = SarimaOrder(**json.loads((S4 / "frozen_sarima_order.json").read_text())["spec"])
    df_days = set(df["local_date"])
    contexts = build_contexts(df, folds, heldout)
    validation_rows = pd.concat([w.frame for c in contexts for w in c.windows if w.period == "validation"])
    edges = {f: ale_edges(validation_rows[f].to_numpy()) for f in WEATHER}
    pfi, dayparts, ale, shap_rows, attributions, internal, checks = [], [], [], [], [], [], []
    shap_package_done = False
    for context in contexts:
        orders = {w.name: window_orders(w, repeats) for w in context.windows}
        t0 = time.time()
        sarimax = fit_sarimax(context, grid, y_grid, X, sarima_order, df_days)
        _log(context.label, "SARIMAX D fitted", f"{time.time() - t0:.1f}s")
        for spec in MODELS:
            units = {method: units_for(spec, method) for method in ("marginal", "conditional")}
            for seed in spec.seeds:
                if seeds and seed is not None and seed not in seeds:
                    continue
                t0 = time.time()
                if spec.family == "SARIMA/SARIMAX":
                    forecasters = sarimax.forecasters
                else:
                    tabular = TabularForecaster(spec, seed, context.train)
                    forecasters = {w.name: tabular for w in context.windows}
                internal += internal_measures(spec, forecasters[context.windows[0].name], context.label, seed)
                for window in context.windows:
                    forecaster = forecasters[window.name]
                    keys = {"period": window.period, "window": window.name, "model": spec.name, "seed": seed_label(seed)}
                    base = forecaster.predict(window.frame)
                    # The refitted model must reproduce the stored forecast exactly, otherwise we would explain a different model.
                    column = spec.name if seed is None else f"{spec.name}|seed{seed}"
                    reference = window.frame[["local_date", "hour"]].merge(stored[["local_date", "hour", column]], on=["local_date", "hour"], how="left", validate="one_to_one")[column].to_numpy()
                    gap = float(np.max(np.abs(base - reference)))
                    checks.append({**keys, "check": "largest |refitted - stored forecast| (MW)", "value": gap})
                    if not gap <= STORED_TOLERANCE_MW:
                        raise AssertionError(f"{column} in {window.name} does not reproduce the stored forecast (gap {gap:.4f} MW)")
                    rows, parts = permutation_importance(forecaster, window, units, orders[window.name], base, keys)
                    pfi += rows
                    dayparts += parts
                    if window.period == "validation":
                        for feature in WEATHER:
                            sums, counts = ale_local_effects(forecaster, window.frame, feature, edges[feature])
                            ale += [{**keys, "feature": feature, "bin": b, "lower": edges[feature][b], "upper": edges[feature][b + 1],
                                     "n_rows": counts[b], "sum_difference_mw": sums[b]} for b in range(len(counts))]
                    if spec.family == "XGBoost":
                        values, bias, additivity = xgb_contributions(forecaster, window.frame)
                        checks.append({**keys, "check": "largest |sum of SHAP values - forecast| (MW)", "value": additivity})
                        attributions += [{**keys, "method": "TreeSHAP", "feature": f, "mean_abs_mw": float(values[f].abs().mean()), "mean_mw": float(values[f].mean())} for f in FEATURES]
                        if seed == 42:
                            block = window.frame[["local_date", "hour"] + list(FEATURES)].copy()
                            block.insert(0, "window", window.name)
                            block.insert(0, "period", window.period)
                            for f in FEATURES:
                                block["shap_" + f] = values[f].to_numpy()
                            block["shap_bias"] = bias
                            block["forecast"] = base
                            shap_rows.append(block)
                        if not shap_package_done:
                            checks.append({**keys, "check": f"largest |pred_contribs - shap.TreeExplainer| on {SHAP_CHECK_ROWS} rows (MW)", "value": shap_package_check(forecaster, window.frame)})
                            shap_package_done = True
                    elif spec.family == "Polynomial LR":
                        phi = linear_attributions(forecaster, window.frame)
                        attributions += [{**keys, "method": "exact linear attribution", "feature": f, "mean_abs_mw": float(phi[f].abs().mean()), "mean_mw": float(phi[f].mean())} for f in FEATURES]
                    elif spec.family == "SARIMA/SARIMAX":
                        checks.append({**keys, "check": "largest relative residual of raw = mu + sd * z", "value": forecaster.max_residual})
                        if window is context.windows[0]:
                            checks.append({**keys, "check": "largest |closed form - full recursion| for permuted regressors (MW)",
                                           "value": sarimax_recursion_check(sarimax, window, forecaster, y_grid, X, orders[window.name]["marginal"][0])})
                _log(context.label, spec.name, "seed", seed_label(seed), f"{time.time() - t0:.1f}s")
    write = dict(index=False, float_format="%.4f")
    pd.DataFrame(pfi).to_csv(out / "pfi_long.csv", **write)
    pd.DataFrame(dayparts).to_csv(out / "pfi_dayparts.csv", **write)
    pd.DataFrame(ale).to_csv(out / "ale_bins.csv", **write)
    pd.DataFrame(attributions).to_csv(out / "attributions.csv", **write)
    pd.DataFrame(internal).to_csv(out / "internal_importance.csv", index=False, float_format="%.6f")
    pd.DataFrame(checks).to_csv(out / "checks.csv", index=False, float_format="%.6g")
    if shap_rows:
        pd.concat(shap_rows, ignore_index=True).to_csv(out / "shap_xgboost_seed42_rows.csv", index=False, float_format="%.3f")
    (out / "run_settings.json").write_text(json.dumps({
        "repeats": repeats, "seeds": "all" if not seeds else list(seeds), "folds": "all" if not folds else folds, "heldout": heldout,
        "permutation_seed": PFI_SEED, "ale_bins": ALE_BINS, "models": [m.name for m in MODELS], "information_set": INFO,
    }, indent=2))
    _log("explanations finished", f"{(time.time() - started) / 60:.1f} min")


# ---------------------------------------------------------------------------------------------------------------------
# Summaries
WINDOW_KEYS = ["period", "window", "model", "method", "unit_type", "unit"]


def kendall_w(ranks: np.ndarray) -> float:
    """Kendall's coefficient of concordance for m raters (rows) ranking n items (columns); 1 means identical rankings."""
    m, n = ranks.shape
    totals = ranks.sum(axis=0)
    return float(12 * np.sum((totals - totals.mean()) ** 2) / (m ** 2 * (n ** 3 - n)))


def mean_pairwise_spearman(matrix: np.ndarray) -> float:
    """Average Spearman correlation between all pairs of rows (each row is one ranking of the same items)."""
    values = [spearmanr(matrix[i], matrix[j]).statistic for i in range(len(matrix)) for j in range(i + 1, len(matrix))]
    return float(np.mean(values)) if values else float("nan")


def label(unit: str) -> str:
    return FEATURES[unit][0] if unit in FEATURES else unit


def group_of(unit: str) -> str:
    return FEATURES[unit][1] if unit in FEATURES else unit


def summarise(out) -> dict:
    pfi = pd.read_csv(out / "pfi_long.csv", dtype={"seed": str})
    per_seed = (pfi.groupby(WINDOW_KEYS + ["seed"], sort=False)
                .agg(importance_mw=("importance_mw", "mean"), repeat_sd_mw=("importance_mw", "std"), mae_base_mw=("mae_base_mw", "first"))
                .reset_index())
    per_window = (per_seed.groupby(WINDOW_KEYS, sort=False)
                  .agg(importance_mw=("importance_mw", "mean"), seed_sd_mw=("importance_mw", "std"), repeat_sd_mw=("repeat_sd_mw", "mean"),
                       mae_base_mw=("mae_base_mw", "mean"), n_seeds=("seed", "size"))
                  .reset_index())
    per_window["importance_pct_of_mae"] = 100 * per_window["importance_mw"] / per_window["mae_base_mw"]
    features_only = per_window["unit_type"].eq("feature")
    per_window["rank"] = np.nan
    per_window.loc[features_only, "rank"] = (per_window[features_only]
                                             .groupby(["period", "window", "model", "method"])["importance_mw"].rank(ascending=False, method="average"))
    per_window.insert(per_window.columns.get_loc("unit") + 1, "label", per_window["unit"].map(label))
    per_window.to_csv(out / "pfi_by_window.csv", index=False, float_format="%.4f")

    # Validation: consistency over the four folds.
    val = per_window[per_window["period"] == "validation"]
    summary = (val.groupby(["model", "method", "unit_type", "unit", "label"], sort=False)
               .agg(mean_importance_mw=("importance_mw", "mean"), sd_across_folds_mw=("importance_mw", "std"),
                    min_fold_mw=("importance_mw", "min"), max_fold_mw=("importance_mw", "max"), mean_pct_of_mae=("importance_pct_of_mae", "mean"),
                    mean_seed_sd_mw=("seed_sd_mw", "mean"), mean_repeat_sd_mw=("repeat_sd_mw", "mean"),
                    best_rank=("rank", "min"), worst_rank=("rank", "max"), folds_in_top3=("rank", lambda r: int((r <= 3).sum())),
                    folds_positive=("importance_mw", lambda v: int((v > 0).sum())), n_folds=("importance_mw", "size"))
               .reset_index())
    summary.insert(summary.columns.get_loc("label") + 1, "group", summary["unit"].map(group_of))
    is_feature = summary["unit_type"].eq("feature")
    summary["overall_rank"] = np.nan
    summary.loc[is_feature, "overall_rank"] = summary[is_feature].groupby(["model", "method"])["mean_importance_mw"].rank(ascending=False, method="min")
    summary.to_csv(out / "pfi_summary.csv", index=False, float_format="%.4f")

    # Held-out year: before and after the change, side by side.
    held = per_window[per_window["period"] != "validation"].copy()
    if len(held):
        held["side"] = np.where(held["window"] == "before change", "before", "after")
        wide = held.pivot_table(index=["model", "method", "unit_type", "unit", "label"], columns="side",
                                values=["importance_mw", "importance_pct_of_mae", "seed_sd_mw", "rank", "mae_base_mw"], sort=False)
        wide.columns = [f"{side}_{value}" for value, side in wide.columns]
        wide = wide.reset_index()
        wide.to_csv(out / "pfi_heldout.csv", index=False, float_format="%.4f")

    # Stability of the rankings: over folds, seeds, models and methods.
    stability = []
    val_features = val[val["unit_type"] == "feature"]
    for (model, method), group in val_features.groupby(["model", "method"], sort=False):
        table = group.pivot(index="window", columns="unit", values="importance_mw")
        if len(table) > 1:
            ranks = table.rank(axis=1, ascending=False).to_numpy()
            stability.append({"comparison": "folds", "model": model, "method": method, "n_rankings": len(table), "n_inputs": table.shape[1],
                              "kendall_w": kendall_w(ranks), "mean_spearman": mean_pairwise_spearman(ranks)})
    seed_level = per_seed[(per_seed["period"] == "validation") & (per_seed["unit_type"] == "feature") & (per_seed["seed"] != "-")]
    for (model, method), group in seed_level.groupby(["model", "method"], sort=False):
        values = []
        for _, part in group.groupby("window"):
            table = part.pivot(index="seed", columns="unit", values="importance_mw")
            if len(table) > 1:
                values.append(mean_pairwise_spearman(table.rank(axis=1, ascending=False).to_numpy()))
        if values:
            stability.append({"comparison": "seeds within a fold", "model": model, "method": method, "n_rankings": len(group["seed"].unique()),
                              "n_inputs": group["unit"].nunique(), "kendall_w": np.nan, "mean_spearman": float(np.mean(values))})
    marginal = summary[(summary["method"] == "marginal") & is_feature].pivot(index="model", columns="unit", values="mean_importance_mw")
    models = list(marginal.index)
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            common = marginal.loc[[a, b]].dropna(axis=1)
            if common.shape[1] > 2:
                stability.append({"comparison": f"models: {a} vs {b}", "model": "", "method": "marginal", "n_rankings": 2, "n_inputs": common.shape[1],
                                  "kendall_w": np.nan, "mean_spearman": float(spearmanr(common.loc[a], common.loc[b]).statistic)})
    stability = pd.DataFrame(stability)
    stability.to_csv(out / "rank_stability.csv", index=False, float_format="%.4f")

    # Agreement between explanation methods (validation, averaged over folds and seeds).
    attributions = pd.read_csv(out / "attributions.csv", dtype={"seed": str})
    internal = pd.read_csv(out / "internal_importance.csv", dtype={"seed": str})
    vectors = {}
    for (model, method), group in summary[is_feature].groupby(["model", "method"], sort=False):
        vectors[(model, f"PFI {method}")] = group.set_index("unit")["mean_importance_mw"]
    for (model, method), group in attributions[attributions["period"] == "validation"].groupby(["model", "method"], sort=False):
        vectors[(model, f"{method}, mean |value|")] = group.groupby("feature")["mean_abs_mw"].mean()
    fold_internal = internal[internal["context"] != "Final model"]
    for (model, measure), group in fold_internal.groupby(["model", "measure"], sort=False):
        if "share" in measure:
            vectors[(model, measure)] = group.groupby("feature")["value"].mean()
    agreement = []
    for model in dict.fromkeys(m for m, _ in vectors):
        names = [k for k in vectors if k[0] == model]
        reference = vectors[(model, "PFI marginal")] if (model, "PFI marginal") in vectors else None
        for key in names:
            if reference is None or key[1] == "PFI marginal":
                continue
            common = reference.index.intersection(vectors[key].index)
            agreement.append({"model": model, "method": key[1], "compared_with": "PFI marginal", "n_inputs": len(common),
                              "spearman": float(spearmanr(reference[common], vectors[key][common]).statistic),
                              "top3_method": ", ".join(label(u) for u in vectors[key].sort_values(ascending=False).index[:3]),
                              "top3_pfi": ", ".join(label(u) for u in reference[common].sort_values(ascending=False).index[:3])})
    pd.DataFrame(agreement).to_csv(out / "method_agreement.csv", index=False, float_format="%.4f")

    # ALE curves: pooled over folds and seeds, and per fold.
    ale = pd.read_csv(out / "ale_bins.csv", dtype={"seed": str})
    curves = []
    for (model, feature), group in ale.groupby(["model", "feature"], sort=False):
        scopes = [("all folds", group)] + [(w, g) for w, g in group.groupby("window", sort=False)]
        for scope, part in scopes:
            bins = part.groupby("bin").agg(lower=("lower", "first"), upper=("upper", "first"), n_rows=("n_rows", "sum"), total=("sum_difference_mw", "sum"))
            curve = ale_curve(bins["total"].to_numpy(), bins["n_rows"].to_numpy())
            points = np.r_[bins["lower"].iloc[0], bins["upper"].to_numpy()]
            n_seeds = part["seed"].nunique()
            curves += [{"model": model, "feature": feature, "scope": scope, "point": i, "value": points[i], "ale_mw": curve[i],
                        "n_rows_in_bin": 0 if i == 0 else int(bins["n_rows"].iloc[i - 1] / n_seeds)} for i in range(len(points))]
    pd.DataFrame(curves).to_csv(out / "ale_curves.csv", index=False, float_format="%.4f")

    # Link with RQ2: the validation gain from adding humidity and radiation (C to D) next to their importance in the D model.
    metrics = pd.concat([pd.read_csv(VAL / "ml_fold_metrics.csv"), pd.read_csv(VAL / "sarima_fold_metrics.csv")])
    mae = metrics[metrics["split"] == "validation"].groupby("model")["mae_mw"].mean()
    exploratory_path = C.RESULTS / "sprint3_exploratory" / "exploratory_fold_metrics.csv"
    exploratory = pd.read_csv(exploratory_path) if exploratory_path.exists() else pd.DataFrame(columns=["kind", "family", "variant", "mae_mw"])
    ablation = exploratory[exploratory["kind"] == "ablation"].groupby(["family", "variant"])["mae_mw"].mean()
    link = []
    for spec in MODELS:
        family = spec.name.rsplit(" ", 1)[0]
        c_model = spec.name[:-1] + "C"
        row = {"model": spec.name, "validation_mae_c_mw": mae.get(c_model, np.nan), "validation_mae_d_mw": mae.get(spec.name, np.nan)}
        row["gain_c_to_d_mw"] = row["validation_mae_c_mw"] - row["validation_mae_d_mw"]
        for variant, name in (("C+RH", "c_plus_humidity"), ("C+Solar", "c_plus_radiation")):
            row[f"validation_mae_{name}_mw"] = ablation.get((family, variant), np.nan)
        for method in ("marginal", "conditional"):
            for feature in WEATHER:
                hit = summary[(summary["model"] == spec.name) & (summary["method"] == method) & (summary["unit"] == feature)]
                row[f"pfi_{method}_{feature}_mw"] = float(hit["mean_importance_mw"].iloc[0]) if len(hit) else np.nan
        link.append(row)
    pd.DataFrame(link).to_csv(out / "rq2_link.csv", index=False, float_format="%.4f")

    # Headline numbers.
    checks = pd.read_csv(out / "checks.csv")
    headline = {"settings": json.loads((out / "run_settings.json").read_text()), "checks": checks.groupby("check")["value"].max().to_dict(), "models": {}}
    for spec in MODELS:
        part = summary[(summary["model"] == spec.name)]
        entry = {}
        for method in ("marginal", "conditional"):
            feats = part[(part["method"] == method) & part["unit_type"].eq("feature")].sort_values("mean_importance_mw", ascending=False)
            groups = part[(part["method"] == method) & part["unit_type"].eq("group")]
            entry[method] = {
                "ranking": [{"input": r.label, "mean_mw": round(r.mean_importance_mw, 1), "pct_of_mae": round(r.mean_pct_of_mae, 1),
                             "folds_in_top3": int(r.folds_in_top3), "min_fold_mw": round(r.min_fold_mw, 1), "max_fold_mw": round(r.max_fold_mw, 1)} for r in feats.itertuples()],
                "groups": {r.unit: round(r.mean_importance_mw, 1) for r in groups.itertuples()},
            }
        stab = stability[(stability["model"] == spec.name) & (stability["comparison"] == "folds")]
        entry["kendall_w_over_folds"] = {r.method: round(r.kendall_w, 3) for r in stab.itertuples()}
        headline["models"][spec.name] = entry
    (out / "sprint6_summary.json").write_text(json.dumps(headline, indent=2, default=float))
    return headline


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repeats", type=int, default=REPEATS, help="Permutations per input and window (default 20, pre-registered).")
    parser.add_argument("--quick", action="store_true", help="Smoke test: Fold 1 and the held-out year, seed 42, 2 repeats; writes to results/sprint6_quick.")
    parser.add_argument("--summarise-only", action="store_true", help="Rebuild the summary tables from the stored long tables.")
    parser.add_argument("--no-heldout", action="store_true", help="Skip the post-hoc held-out explanations.")
    args = parser.parse_args()
    out = C.RESULTS / ("sprint6_quick" if args.quick else "sprint6")
    if not args.summarise_only:
        if args.quick:
            run(out, repeats=2, seeds=(42,), folds=["Fold 1"], heldout=not args.no_heldout)
        else:
            run(out, repeats=args.repeats, seeds=None, folds=None, heldout=not args.no_heldout)
    headline = summarise(out)
    for model, entry in headline["models"].items():
        top = ", ".join(f"{r['input']} {r['mean_mw']:.0f}" for r in entry["marginal"]["ranking"][:4])
        print(f"{model:16s} marginal PFI (MW): {top}")


if __name__ == "__main__":
    main()
