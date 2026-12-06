"""Post hoc robustness analyses P8 to P10 (plan: docs/robustness_plan.md, written 14 November 2026).

P8  Equal information: the tabular models receive the load published up to the forecast origin, the information SARIMAX already
    uses (sets A+ to D+).
P9  Tuning per information set: Random Forest and XGBoost are tuned separately for every set instead of on set D only.
P10 Monthly refits over the held-out year (expanding window), an operational backtest.

The held-out year had already been scored for the pre-registered design when these analyses were planned, so their held-out results
are descriptive. Settings are chosen on the validation folds only. None of this changes the frozen primary results.

Stages, run from the repository root:
    python -m src.robustness --stage tune       # validation folds only; writes frozen_robustness.json
    python -m src.robustness --stage validate   # five seeds on the validation folds; validation contrasts
    python -m src.robustness --stage heldout    # one refit on the pre-test days; held-out scores and contrasts
    python -m src.robustness --stage monthly    # monthly refits over the held-out year
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from . import data_utils as D
from . import models as M
from .build_dataset import read_entsoe_nl
from .evaluate_tables import daily_loss_table
from .inference import holm_adjust, paired_summary
from .run_validation import S4, VAL, _sarima_fit_fold, apply_selection_rule
from .sarima_setup import build_grid
from .sarimax_css import SarimaOrder

OUT = C.RESULTS / "robustness"
PLAN = C.ROOT / "docs" / "robustness_plan.md"
TEST_DIR = C.RESULTS / "test"
BREAK = pd.Timestamp("2023-04-01")
RECENT = ["recent_load_last_mw", "recent_load_24h_mean_mw", "recent_load_24h_change_mw"]
BASE_SETS = ("A", "B", "C", "D")
PLUS_SETS = ("A+", "B+", "C+", "D+")
ALL_SETS = BASE_SETS + PLUS_SETS
TREE_FAMILIES = ("Random Forest", "XGBoost")
GRIDS = {"XGBoost": C.XGB_GRID, "Random Forest": C.RF_GRID}
FOLD_NAMES = [f["fold"] for f in C.FOLDS]
FOLD_SIZES = [(f["n_train_days"] * 24, f["n_valid_days"] * 24) for f in C.FOLDS]
META = ["fold", "local_date", "hour", "target_time_utc", C.TARGET]


def _log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# P8 features: the load that is published at the origin
def last_usable_hour(local_dates) -> pd.DatetimeIndex:
    """Start of the last hourly interval published at the D-1 06:00 UTC origin: 04:00 UTC on D-1 (same cut-off as SARIMAX)."""
    return pd.DatetimeIndex([pd.Timestamp(d, tz="UTC") - pd.Timedelta(days=1) + pd.Timedelta(hours=4) for d in local_dates])


def recent_load_features(local_dates, load: pd.Series | None = None) -> pd.DataFrame:
    """Three columns per target day, computed only from load up to and including the last usable hour."""
    load = read_entsoe_nl() if load is None else load
    hourly = load.sort_index().asfreq("h")
    days = sorted(pd.unique(pd.Series(local_dates).astype(str)))
    last = last_usable_hour(days)
    roll = hourly.rolling(24, min_periods=24).mean()          # mean of the 24 hours ending with each stamp
    mean_now = roll.reindex(last).to_numpy()
    mean_week_before = roll.reindex(last - pd.Timedelta(hours=168)).to_numpy()
    frame = pd.DataFrame({"local_date": days,
                          "recent_load_last_mw": hourly.reindex(last).to_numpy(),
                          "recent_load_24h_mean_mw": mean_now,
                          "recent_load_24h_change_mw": mean_now - mean_week_before})
    if frame[RECENT].isna().any().any():
        raise ValueError("Missing load before an origin; the recent-load features cannot be computed.")
    return frame


def load_table() -> pd.DataFrame:
    df = D.load_model_ready()
    feats = recent_load_features(df["local_date"])
    out = df.merge(feats, on="local_date", how="left", validate="many_to_one")
    assert len(out) == len(df) and not out[RECENT].isna().any().any()
    return out.sort_values(["date", "hour"]).reset_index(drop=True)


def predictors(info: str, polynomial: bool = False):
    columns, numeric, categorical = C.predictors(info.rstrip("+"), polynomial=polynomial)
    numeric, categorical = list(numeric), list(categorical)
    if info.endswith("+"):
        numeric = numeric + RECENT
    columns = numeric + categorical
    if set(columns) & C.FORBIDDEN_PREDICTORS:
        raise AssertionError("Forbidden predictor in information set " + info)
    return columns, numeric, categorical


def make_pipeline(family: str, info: str, seed: int = 42, params: dict | None = None, engine: str = "real"):
    """Same preprocessing as models.make_pipeline; only the predictor list differs for the plus sets."""
    columns, numeric, categorical = predictors(info, polynomial=family == "Polynomial LR")
    scale = StandardScaler() if family in ("Linear Regression", "Polynomial LR") else "passthrough"
    pre = ColumnTransformer([
        ("numeric", scale, numeric),
        ("calendar", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), categorical),
    ])
    return columns, Pipeline([("preprocess", pre), ("model", M.build_estimator(family, seed, params, engine))])


def fit_predict(family, info, train, others, seed=42, params=None, engine="real"):
    columns, model = make_pipeline(family, info, seed, params, engine)
    model.fit(train[columns], train[C.TARGET])
    return {name: np.asarray(model.predict(frame[columns]), dtype=float) for name, frame in others.items()}


def model_sets(family: str):
    return [s for s in ALL_SETS if not (family == "Polynomial LR" and s.rstrip("+") == "A")]


# ---------------------------------------------------------------------------------------------------------------------
def stage_tune(engine: str):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plan_manifest.json").write_text(json.dumps({"plan": C.display_path(PLAN), "plan_sha256": sha256(PLAN),
                                                        "written_before_any_robustness_run": True}, indent=2))
    df = load_table()
    rows = []
    for family in ("XGBoost", "Random Forest"):
        for info in ALL_SETS:
            for name, params in GRIDS[family].items():
                for fold in C.FOLDS:
                    tr, va = D.fold_frames(df, fold)
                    out = fit_predict(family, info, tr, {"training": tr, "validation": va}, seed=42, params=params, engine=engine)
                    for split, frame in (("training", tr), ("validation", va)):
                        rows.append(dict(family=family, info_set=info, config=name, fold=fold["fold"], split=split,
                                         **M.metrics_row(frame[C.TARGET], out[split])))
            _log("tuned", family, info)
            pd.DataFrame(rows).to_csv(OUT / "tuning_fold_metrics.csv", index=False, float_format="%.4f")
    metrics = pd.DataFrame(rows)
    val = metrics.query("split == 'validation'")
    summary = val.groupby(["family", "info_set", "config"], as_index=False, sort=False).agg(
        mean_fold_mae_mw=("mae_mw", "mean"), sd_fold_mae_mw=("mae_mw", "std"), mean_fold_rmse_mw=("rmse_mw", "mean"))
    frames, frozen = [], {}
    for (family, info), group in summary.groupby(["family", "info_set"], sort=False):
        chosen = apply_selection_rule(group)
        frames.append(chosen)
        winner = chosen.query("selected")["config"].iloc[0]
        params = {**C.XGB_BASE, **C.XGB_GRID[winner]} if family == "XGBoost" else dict(C.RF_GRID[winner])
        frozen.setdefault(family, {})[info] = {"config": winner, "params": params}
    pd.concat(frames).to_csv(OUT / "tuning_summary.csv", index=False, float_format="%.4f")
    protocol = json.loads((S4 / "frozen_hyperparameters.json").read_text())
    frozen["check"] = {"xgboost_D_equals_protocol": frozen["XGBoost"]["D"]["config"] == protocol["xgboost_config"],
                       "random_forest_D_equals_protocol": frozen["Random Forest"]["D"]["config"] == protocol["random_forest_config"]}
    frozen["rule"] = "Per information set: lowest unweighted mean of the four validation-fold MAEs (seed 42); within 1 MW lower RMSE, then lower fold SD."
    frozen["held_out_year_used"] = False
    frozen["xgboost_engine"] = "xgboost " + __import__("xgboost").__version__ if M.resolve_engine(engine) == "real" else "replica"
    (OUT / "frozen_robustness.json").write_text(json.dumps(frozen, indent=2))
    _log("selections:", {f: {i: v["config"] for i, v in frozen[f].items()} for f in TREE_FAMILIES}, frozen["check"])


def frozen_params(family: str, info: str, source: str = "robustness"):
    """Settings for the tree ensembles: per-set selections (P8/P9) or the protocol settings (source='protocol')."""
    if source == "protocol":
        frozen = json.loads((S4 / "frozen_hyperparameters.json").read_text())
        if family == "XGBoost":
            return dict(frozen["xgboost_params"])
        params = dict(frozen["random_forest_params"])
        params.pop("n_estimators", None)
        return params
    frozen = json.loads((OUT / "frozen_robustness.json").read_text())
    return dict(frozen[family][info]["params"])


def _predict_all(tr, frame, out, engine, train_mae=None):
    """Fill `out` with predictions on `frame` of every robustness model; returns training MAE per model."""
    train_mae = {} if train_mae is None else train_mae
    for family in ("Linear Regression", "Polynomial LR"):
        for info in model_sets(family):
            res = fit_predict(family, info, tr, {"train": tr, "target": frame}, engine=engine)
            out[f"{family} {info}"] = res["target"]
            train_mae[f"{family} {info}"] = M.metrics_row(tr[C.TARGET], res["train"])["mae_mw"]
    for family in TREE_FAMILIES:
        for info in ALL_SETS:
            params, values = frozen_params(family, info), []
            for seed in C.SEEDS:
                res = fit_predict(family, info, tr, {"train": tr, "target": frame}, seed=seed, params=params, engine=engine)
                out[f"{family} {info}|seed{seed}"] = res["target"]
                values.append(M.metrics_row(tr[C.TARGET], res["train"])["mae_mw"])
            train_mae[f"{family} {info}"] = float(np.mean(values))
            _log(family, info, "five seeds")
    return train_mae


def stage_validate(engine: str):
    df = load_table()
    frames = []
    for fold in C.FOLDS:
        tr, va = D.fold_frames(df, fold)
        out = va[["local_date", "hour", "target_time_utc", C.TARGET]].copy()
        out.insert(0, "fold", fold["fold"])
        out["Weekly naive"] = va["demand_lag_7d"].to_numpy()
        _predict_all(tr, va, out, engine)
        frames.append(out)
        _log("validation", fold["fold"], "done")
    pred = pd.concat(frames, ignore_index=True)
    sarima = pd.read_csv(VAL / "sarima_predictions.csv")
    assert (sarima["local_date"].to_numpy() == pred["local_date"].to_numpy()).all() and (sarima["hour"].to_numpy() == pred["hour"].to_numpy()).all()
    for col in ("SARIMA A", "SARIMAX D"):
        pred[col] = sarima[col].to_numpy()
    pred.to_csv(OUT / "validation_predictions.csv", index=False, float_format="%.3f")
    daily = daily_loss_table(pred)
    daily.to_csv(OUT / "validation_daily_losses.csv", float_format="%.4f")
    summary = []
    for model in daily.columns:
        fold_mae = daily[model].groupby(level=0).mean()
        summary.append(dict(model=model, mean_fold_mae_mw=float(fold_mae.mean()), sd_fold_mae_mw=float(fold_mae.std()),
                            **{f"mae_{f.replace(' ', '_').lower()}": float(fold_mae[f]) for f in FOLD_NAMES}))
    pd.DataFrame(summary).sort_values("mean_fold_mae_mw").to_csv(OUT / "validation_summary.csv", index=False, float_format="%.4f")
    contrasts(daily, by_fold=True).to_csv(OUT / "validation_contrasts.csv", index=False, float_format="%.4f")
    _log("validation contrasts written")


# ---------------------------------------------------------------------------------------------------------------------
def contrast_list(names):
    """(group, reference, candidate) for every pre-specified contrast whose models exist."""
    pairs = []
    for family in ("Linear Regression", "Polynomial LR", "Random Forest", "XGBoost"):
        for ref, cand in (("A", "B"), ("A", "C"), ("B", "C"), ("C", "D")):
            for suffix, group in (("", "RQ2 per-set tuned"), ("+", "RQ2 equal information")):
                pairs.append((group, f"{family} {ref}{suffix}", f"{family} {cand}{suffix}"))
        for info in BASE_SETS:
            pairs.append(("value of recent load", f"{family} {info}", f"{family} {info}+"))
        pairs.append(("against SARIMAX D", "SARIMAX D", f"{family} D+"))
        pairs.append(("against SARIMAX D, protocol inputs", "SARIMAX D", f"{family} D"))
    return [p for p in pairs if p[1] in names and p[2] in names]


def contrasts(daily: pd.DataFrame, by_fold: bool, label: str = "validation folds") -> pd.DataFrame:
    rows = []
    for group, ref, cand in contrast_list(set(daily.columns)):
        diff = daily[ref] - daily[cand]
        if by_fold:
            groups = {f: diff.xs(f, level=0).to_numpy() for f in FOLD_NAMES}
            row = paired_summary(groups, fold_means={f: float(v.mean()) for f, v in groups.items()}, fold_sizes=FOLD_SIZES)
        else:
            row = paired_summary({"period": diff.to_numpy()})
        rows.append(dict(period=label, group=group, reference=ref, candidate=cand,
                         ref_mae_mw=float(daily[ref].groupby(level=0).mean().mean()),
                         cand_mae_mw=float(daily[cand].groupby(level=0).mean().mean()), **row))
    table = pd.DataFrame(rows)
    table["dm_p_holm"] = np.nan
    for _, idx in table.groupby("group").groups.items():
        table.loc[idx, "dm_p_holm"] = holm_adjust(table.loc[idx, "dm_p"].to_numpy())
    return table


def period_masks(dates: pd.Series) -> dict[str, np.ndarray]:
    dates = pd.to_datetime(dates)
    return {"full held-out year": np.ones(len(dates), dtype=bool), "before 1 April 2023": (dates < BREAK).to_numpy(),
            "from 1 April 2023": (dates >= BREAK).to_numpy()}


def score(pred: pd.DataFrame, train_mae: dict | None = None, extra_periods: dict | None = None) -> pd.DataFrame:
    y = pred[C.TARGET].to_numpy()
    groups: dict[str, list] = {}
    for col in pred.columns:
        if col not in META:
            groups.setdefault(col.partition("|")[0], []).append(col)
    periods = {**period_masks(pred["local_date"]), **(extra_periods or {})}
    rows = []
    for model, cols in groups.items():
        for period, mask in periods.items():
            per_seed = [M.metrics_row(y[mask], pred[c].to_numpy()[mask]) for c in cols]
            rows.append(dict(model=model, period=period, n_days=int(pred.loc[mask, "local_date"].nunique()),
                             seed_sd_mae_mw=float(np.std([s["mae_mw"] for s in per_seed], ddof=1)) if len(cols) > 1 else 0.0,
                             train_mae_mw=(train_mae or {}).get(model, np.nan),
                             **{k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}))
    return pd.DataFrame(rows)


def period_contrasts(pred: pd.DataFrame) -> pd.DataFrame:
    daily = daily_loss_table(pred)
    dates = pd.to_datetime(daily.index.get_level_values(1))
    tables = []
    for label, mask in {"full held-out year": np.ones(len(dates), dtype=bool), "before 1 April 2023": dates < BREAK,
                        "from 1 April 2023": dates >= BREAK}.items():
        tables.append(contrasts(daily.loc[np.asarray(mask)], by_fold=False, label=label))
    return pd.concat(tables, ignore_index=True)


def stage_heldout(engine: str, force: bool = False):
    manifest = json.loads((OUT / "plan_manifest.json").read_text())
    if manifest["plan_sha256"] != sha256(PLAN):
        raise SystemExit("docs/robustness_plan.md changed after the tuning stage; refusing to score the held-out year.")
    if (OUT / "heldout_scores.csv").exists() and not force:
        raise SystemExit("Robustness held-out scores already exist; refusing to overwrite.")
    df = load_table()
    tr, te = D.holdout_frames(df)
    out = te[["local_date", "hour", "target_time_utc", C.TARGET]].copy()
    out.insert(0, "fold", "Held-out year")
    out["Weekly naive"] = te["demand_lag_7d"].to_numpy()
    train_mae = _predict_all(tr, te, out, engine)
    stored = pd.read_csv(TEST_DIR / "test_predictions.csv")
    assert (stored["local_date"].to_numpy() == out["local_date"].to_numpy()).all() and (stored["hour"].to_numpy() == out["hour"].to_numpy()).all()
    for col in ("SARIMA A", "SARIMAX D"):
        out[col] = stored[col].to_numpy()
    # Check: for set D with the protocol settings the robustness pipeline reproduces the stored held-out forecasts.
    check = {}
    for model in ("Linear Regression D", "Polynomial LR D"):
        check[model] = float(np.max(np.abs(out[model].to_numpy() - stored[model].to_numpy())))
    for family in TREE_FAMILIES:
        if frozen_params(family, "D") == frozen_params(family, "D", source="protocol"):
            check[f"{family} D"] = float(max(np.max(np.abs(out[f"{family} D|seed{s}"].to_numpy() - stored[f"{family} D|seed{s}"].to_numpy())) for s in C.SEEDS))
    out.to_csv(OUT / "heldout_predictions.csv", index=False, float_format="%.3f")
    score(out, train_mae).to_csv(OUT / "heldout_scores.csv", index=False, float_format="%.4f")
    period_contrasts(out).to_csv(OUT / "heldout_contrasts.csv", index=False, float_format="%.4f")
    (OUT / "heldout_reproduction_check.json").write_text(json.dumps({"max_abs_difference_mw": check}, indent=2))
    _log("held-out scoring done; reproduction check", check)


# ---------------------------------------------------------------------------------------------------------------------
MONTHLY_MODELS = [("Linear Regression", "D"), ("Linear Regression", "D+"), ("Polynomial LR", "D"), ("Polynomial LR", "D+"),
                  ("Random Forest", "D"), ("Random Forest", "D+"), ("XGBoost", "C"), ("XGBoost", "D"), ("XGBoost", "D+")]


def stage_monthly(engine: str):
    df = load_table()
    grid, y, sets = build_grid()
    order = SarimaOrder(**json.loads((S4 / "frozen_sarima_order.json").read_text())["spec"])
    df_days = set(df["local_date"])
    frames = []
    for month in pd.period_range("2022-10", "2023-09", freq="M"):
        train_end = (month.start_time - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        tr = df.loc[(df["date"] >= C.SAMPLE_START) & (df["date"] <= train_end)]
        te = df.loc[(df["date"] >= month.start_time) & (df["date"] <= month.end_time)]
        out = te[["local_date", "hour", "target_time_utc", C.TARGET]].copy()
        out.insert(0, "fold", str(month))
        out["Weekly naive"] = te["demand_lag_7d"].to_numpy()
        for family, info in MONTHLY_MODELS:
            source = "protocol" if not info.endswith("+") else "robustness"
            seeds = C.SEEDS if family in TREE_FAMILIES else (42,)
            params = frozen_params(family, info, source) if family in TREE_FAMILIES else None
            for seed in seeds:
                res = fit_predict(family, info, tr, {"target": te}, seed=seed, params=params, engine=engine)
                out[f"{family} {info}" + (f"|seed{seed}" if family in TREE_FAMILIES else "")] = res["target"]
        fold = {"train_end": train_end, "valid_start": month.start_time.strftime("%Y-%m-%d"), "valid_end": month.end_time.strftime("%Y-%m-%d")}
        for info, name in (("A", "SARIMA A"), ("D", "SARIMAX D")):
            _, day_list, _, preds = _sarima_fit_fold(order, y, None if info == "A" else sets[info], grid, fold, df_days)
            forecast = pd.DataFrame({"local_date": np.repeat(day_list, 24), "hour": np.tile(np.arange(24), len(day_list)), name: np.concatenate(preds)})
            out = out.merge(forecast, on=["local_date", "hour"], how="left", validate="one_to_one")
            assert not out[name].isna().any()
        frames.append(out)
        _log("monthly refit", month, "trained to", train_end, "days", tr["date"].nunique())
    pred = pd.concat(frames, ignore_index=True)
    pred.to_csv(OUT / "monthly_predictions.csv", index=False, float_format="%.3f")
    months = pd.to_datetime(pred["local_date"]).dt.to_period("M").astype(str)
    score(pred, extra_periods={f"month {m}": (months == m).to_numpy() for m in sorted(months.unique())}).to_csv(
        OUT / "monthly_scores.csv", index=False, float_format="%.4f")
    daily = daily_loss_table(pred.assign(fold="Monthly refits"))
    dates = pd.to_datetime(daily.index.get_level_values(1))
    rows = []
    for label, mask in {"full held-out year": np.ones(len(dates), dtype=bool), "before 1 April 2023": dates < BREAK,
                        "from 1 April 2023": dates >= BREAK}.items():
        sub = daily.loc[np.asarray(mask)]
        for ref, cand in (("SARIMAX D", "XGBoost D"), ("SARIMAX D", "XGBoost D+"), ("SARIMAX D", "Random Forest D+"), ("XGBoost D", "XGBoost D+")):
            row = paired_summary({"period": (sub[ref] - sub[cand]).to_numpy()})
            rows.append(dict(period=label, reference=ref, candidate=cand, **row))
    pd.DataFrame(rows).to_csv(OUT / "monthly_contrasts.csv", index=False, float_format="%.4f")
    _log("monthly refits done")


# ---------------------------------------------------------------------------------------------------------------------
VARIANTS = [  # (label, file with held-out scores, model name, validation summary file or None)
    ("XGBoost D, protocol", "test", "XGBoost D", "protocol"),
    ("XGBoost D+, recent load (P8)", "heldout", "XGBoost D+", "robustness"),
    ("XGBoost D, monthly refits (P10)", "monthly", "XGBoost D", None),
    ("XGBoost D~, anchored (P11)", "anchor", "XGBoost D~", "anchor"),
    ("Random Forest D+, recent load (P8)", "heldout", "Random Forest D+", "robustness"),
    ("Polynomial LR D+, recent load (P8)", "heldout", "Polynomial LR D+", "robustness"),
    ("Linear Regression D~, anchored (P11)", "anchor", "Linear Regression D~", "anchor"),
    ("SARIMAX D, protocol", "test", "SARIMAX D", "protocol"),
]


def _scores(kind: str) -> pd.DataFrame:
    if kind == "test":
        frame = pd.read_csv(TEST_DIR / "test_scores.csv")
        return frame.replace({"period": {"pre-break (Oct 2022-Mar 2023)": "before 1 April 2023", "post-break (Apr-Sep 2023)": "from 1 April 2023"}})
    return pd.read_csv(OUT / {"heldout": "heldout_scores.csv", "monthly": "monthly_scores.csv", "anchor": "anchor_heldout_scores.csv"}[kind])


def _validation_mae(kind, model):
    if kind is None:
        return np.nan
    if kind == "protocol":
        frame = pd.read_csv(VAL / "model_summary.csv")
        col = "mean_fold_mae_mw" if "mean_fold_mae_mw" in frame.columns else [c for c in frame.columns if "mae" in c][0]
        return float(frame.set_index("model").loc[model, col])
    frame = pd.read_csv(OUT / ("validation_summary.csv" if kind == "robustness" else "anchor_validation_summary.csv"))
    return float(frame.set_index("model").loc[model, "mean_fold_mae_mw"])


def monthly_mae(pred: pd.DataFrame, model: str) -> pd.Series:
    cols = [c for c in pred.columns if c.partition("|")[0] == model]
    err = np.mean([np.abs(pred[c].to_numpy() - pred[C.TARGET].to_numpy()) for c in cols], axis=0)
    return pd.Series(err).groupby(pd.to_datetime(pred["local_date"]).dt.to_period("M").astype(str).to_numpy()).mean()


def _fmt(x, signed=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if signed:
        return f"${x:+.0f}$".replace("+", "+").replace("$-", "$-")
    return f"{x:,.1f}"


def write_latex_tables():
    """LaTeX tables for Appendices B and D of the thesis, written straight from the result files."""
    val = pd.concat([pd.read_csv(OUT / "validation_summary.csv")[["model", "mean_fold_mae_mw"]],
                     pd.read_csv(OUT / "anchor_validation_summary.csv")[["model", "mean_fold_mae_mw"]]]).drop_duplicates("model").set_index("model")["mean_fold_mae_mw"]
    held = pd.concat([pd.read_csv(OUT / "heldout_scores.csv"), pd.read_csv(OUT / "anchor_heldout_scores.csv")]).drop_duplicates(["model", "period"])
    def ho(model, period, col="mae_mw"):
        hit = held[(held["model"] == model) & (held["period"] == period)]
        return float(hit[col].iloc[0]) if len(hit) else np.nan
    lines = [r"\begin{table}[htbp]",
             r"\caption[Robustness analyses: all model variants]{Robustness analyses P8, P9 and P11: MAE of every model variant on the validation folds and the held-out year (one refit on the pre-test days), and the bias after the change. Random Forest and XGBoost are tuned per set (P9); + marks the recent-load sets (P8), \textasciitilde{} the anchored models (P11).}\label{tab:app-robust-all}",
             r"\scriptsize", r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}", r"\toprule",
             r"Model & Validation & Full year & Before & After & Bias after \\", r"\midrule"]
    groups = [("Linear Regression", [f"Linear Regression {i}" for i in ALL_SETS] + ["Linear Regression A~", "Linear Regression C~", "Linear Regression D~"]),
              ("Polynomial LR", [f"Polynomial LR {i}" for i in ALL_SETS if i.rstrip("+") != "A"]),
              ("Random Forest", [f"Random Forest {i}" for i in ALL_SETS]),
              ("XGBoost", [f"XGBoost {i}" for i in ALL_SETS] + ["XGBoost A~", "XGBoost C~", "XGBoost D~"]),
              ("Benchmarks", ["SARIMA A", "SARIMAX D", "Weekly naive"])]
    for title, models in groups:
        lines.append(r"\multicolumn{6}{@{}l}{\emph{" + title + r"}} \\")
        for m in models:
            label = m.replace("~", r"\textasciitilde{}")
            lines.append(f"{label} & {_fmt(val.get(m, np.nan))} & {_fmt(ho(m, 'full held-out year'))} & {_fmt(ho(m, 'before 1 April 2023'))} & "
                         f"{_fmt(ho(m, 'from 1 April 2023'))} & {_fmt(ho(m, 'from 1 April 2023', 'bias_mw'), signed=True)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]

    mon = pd.read_csv(OUT / "monthly_scores.csv")
    lines += [r"\begin{table}[htbp]",
              r"\caption[Monthly refits over the held-out year]{Monthly refits over the held-out year (P10): MAE by period, compared with the one-time refit after the change.}\label{tab:app-robust-monthly}",
              r"\scriptsize", r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}", r"\toprule",
              r"Model & Full year & Before & After & Bias after & After, one refit \\", r"\midrule"]
    protocol = pd.read_csv(TEST_DIR / "test_scores.csv")
    for m in ["Linear Regression D", "Linear Regression D+", "Polynomial LR D", "Polynomial LR D+", "Random Forest D", "Random Forest D+",
              "XGBoost C", "XGBoost D", "XGBoost D+", "SARIMA A", "SARIMAX D", "Weekly naive"]:
        get = lambda period, col="mae_mw": float(mon[(mon["model"] == m) & (mon["period"] == period)][col].iloc[0])
        if m.endswith("+"):
            once = ho(m, "from 1 April 2023")
        else:
            hit = protocol[(protocol["model"] == m) & (protocol["period"] == "post-break (Apr-Sep 2023)")]
            once = float(hit["mae_mw"].iloc[0])
        lines.append(f"{m} & {_fmt(get('full held-out year'))} & {_fmt(get('before 1 April 2023'))} & {_fmt(get('from 1 April 2023'))} & "
                     f"{_fmt(get('from 1 April 2023', 'bias_mw'), signed=True)} & {_fmt(once)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}",
              r"\tablenote{Random Forest and XGBoost use the protocol settings for the original sets and the P8 selections for the plus sets. The weekly naive forecast is not refitted.}",
              r"\end{table}", ""]

    rq2 = pd.read_csv(OUT / "rq2_c_to_d_by_variant.csv")
    lines += [r"\begin{table}[htbp]",
              r"\caption[Gain of humidity and radiation under each variant]{Gain (MW) of adding humidity and radiation to the temperature forecast (C$\to$D) under each variant, with 95\% block-bootstrap intervals.}\label{tab:app-robust-rq2}",
              r"\scriptsize", r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrr@{}}", r"\toprule",
              r"Family & Variant & Validation folds & Before change & After change \\", r"\midrule"]
    for _, r in rq2.dropna(subset=["validation_gain_mw"]).iterrows():
        cell = lambda k: f"{r[k + '_gain_mw']:.1f} [{r[k + '_ci_low']:.1f}, {r[k + '_ci_high']:.1f}]".replace("-", "$-$")
        variant = r["variant"].replace("~", r"\textasciitilde{}")
        lines.append(f"{r['family']} & {variant} & {cell('validation')} & {cell('before')} & {cell('after')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}",
              r"\tablenote{Anchored variant: C\textasciitilde{} to D\textasciitilde{}, the changes of humidity and radiation against the week before.}",
              r"\end{table}", ""]

    rob = json.loads((OUT / "frozen_robustness.json").read_text())
    anc = json.loads((OUT / "frozen_anchor.json").read_text())
    lines += [r"\begin{table}[htbp]",
              r"\caption{Settings selected per information set on the validation folds (P8, P9 and P11; seed 42, protocol rule).}\label{tab:app-perset}",
              r"\small", r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llll@{}}", r"\toprule",
              r"Set & Random Forest & XGBoost & XGBoost, anchored (P11) \\", r"\midrule"]
    anchored_for = {"A": "A~", "C": "C~", "D": "D~"}
    for info in ALL_SETS:
        rf = rob["Random Forest"][info]["config"].replace("_", r"\_")
        xg = rob["XGBoost"][info]["config"].replace("_", r"\_")
        an = anc[anchored_for[info]]["config"].replace("_", r"\_") if info in anchored_for else "--"
        lines.append(f"{info} & {rf} & {xg} & {an} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}",
              r"\tablenote{For set D the per-set search reproduces the protocol choices (depth4\_more and leaf5\_feat33). The anchored models use the sets A\textasciitilde{}, C\textasciitilde{} and D\textasciitilde{}, shown in the rows A, C and D.}",
              r"\end{table}", ""]
    (OUT / "thesis_tables.tex").write_text("\n".join(lines))


def stage_report(engine: str = "real"):
    """Summary tables and the robustness figure for the thesis (reads only files written by the stages above)."""
    from . import plot_style as PS
    import matplotlib.pyplot as plt

    rows = []
    for label, kind, model, vkind in VARIANTS:
        frame = _scores(kind)
        row = {"variant": label, "validation_mae_mw": _validation_mae(vkind, model)}
        for period, key in (("full held-out year", "full"), ("before 1 April 2023", "before"), ("from 1 April 2023", "after")):
            hit = frame[(frame["model"] == model) & (frame["period"] == period)].iloc[0]
            row[f"{key}_mae_mw"], row[f"{key}_bias_mw"] = float(hit["mae_mw"]), float(hit["bias_mw"])
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary_table.csv", index=False, float_format="%.1f")

    # RQ2 step C to D under each variant (validation folds, before and after the change).
    def pick(table, period, ref, cand):
        hit = table[(table["period"] == period) & (table["reference"] == ref) & (table["candidate"] == cand)]
        return hit.iloc[0] if len(hit) else None
    protocol_val = pd.read_csv(VAL / "pairwise_contrasts.csv")
    protocol_test = pd.read_csv(TEST_DIR / "test_pairwise_contrasts.csv")
    rob = pd.concat([pd.read_csv(OUT / "validation_contrasts.csv"), pd.read_csv(OUT / "heldout_contrasts.csv")])
    anc = pd.read_csv(OUT / "anchor_contrasts.csv")
    rq2 = []
    for family in ("Random Forest", "XGBoost"):
        for label, table, ref, cand in (("protocol settings", None, f"{family} C", f"{family} D"),
                                        ("tuned per set (P9)", rob, f"{family} C", f"{family} D"),
                                        ("recent load (P8)", rob, f"{family} C+", f"{family} D+"),
                                        ("anchored (P11)", anc, f"{family} C~", f"{family} D~")):
            row = {"family": family, "variant": label}
            for period, key in (("validation folds", "validation"), ("before 1 April 2023", "before"), ("from 1 April 2023", "after")):
                if table is None:
                    src = protocol_val if period == "validation folds" else protocol_test
                    pmap = {"validation folds": None, "before 1 April 2023": "pre-break (Oct 2022-Mar 2023)", "from 1 April 2023": "post-break (Apr-Sep 2023)"}
                    hit = src[(src["reference"] == ref) & (src["candidate"] == cand)]
                    if pmap[period] is not None and "period" in hit.columns:
                        hit = hit[hit["period"] == pmap[period]]
                    hit = hit.iloc[0] if len(hit) else None
                else:
                    hit = pick(table, period, ref, cand)
                row[f"{key}_gain_mw"] = float(hit["mean_diff_mw"]) if hit is not None else np.nan
                row[f"{key}_ci_low"] = float(hit["ci95_low_mw"]) if hit is not None else np.nan
                row[f"{key}_ci_high"] = float(hit["ci95_high_mw"]) if hit is not None else np.nan
            rq2.append(row)
    pd.DataFrame(rq2).to_csv(OUT / "rq2_c_to_d_by_variant.csv", index=False, float_format="%.1f")

    # Figure. (A) MAE before and after the change for the XGBoost variants and SARIMAX D; (B) monthly MAE over the held-out year.
    PS.apply()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    shown = [v for v in VARIANTS if v[2].startswith("XGBoost") or v[2] == "SARIMAX D"]
    names = ["D, protocol", "D+, recent\nload", "D, monthly\nrefits", "D~, anchored", "SARIMAX D"]
    xs = np.arange(len(shown))
    for i, (label, kind, model, _) in enumerate(shown):
        colour = PS.FAMILY_COLOR["SARIMA/SARIMAX"] if model == "SARIMAX D" else PS.FAMILY_COLOR["XGBoost"]
        row = summary[summary["variant"] == label].iloc[0]
        ax.bar(i - 0.19, row["before_mae_mw"], width=0.36, color="white", edgecolor=colour, linewidth=1.3, label="before 1 April 2023" if i == 0 else None)
        ax.bar(i + 0.19, row["after_mae_mw"], width=0.36, color=colour, edgecolor=colour, linewidth=1.3, label="from 1 April 2023" if i == 0 else None)
        ax.text(i + 0.19, row["after_mae_mw"] + 12, f"{row['after_bias_mw']:+.0f}", ha="center", va="bottom", fontsize=7, color=PS.MUTED)
    ax.set_xticks(xs, names, fontsize=8)
    ax.set_ylabel("Held-out MAE (MW)")
    ax.set_title("A  XGBoost variants and SARIMAX D", loc="left")
    ax.set_ylim(0, 900)
    ax.legend(loc="upper center", ncol=2, fontsize=7)
    ax = axes[1]
    test = pd.read_csv(TEST_DIR / "test_predictions.csv")
    monthly = pd.read_csv(OUT / "monthly_predictions.csv")
    anchor = pd.read_csv(OUT / "anchor_heldout_predictions.csv")
    lines = [("XGBoost D, protocol", monthly_mae(test, "XGBoost D"), PS.FAMILY_COLOR["XGBoost"], (0, (4, 2)), "o"),
             ("XGBoost D, monthly refits", monthly_mae(monthly, "XGBoost D"), PS.FAMILY_COLOR["XGBoost"], "-", "s"),
             ("XGBoost D~, anchored", monthly_mae(anchor, "XGBoost D~"), PS.FAMILY_COLOR["XGBoost"], (0, (1, 1.5)), "^"),
             ("SARIMAX D, protocol", monthly_mae(test, "SARIMAX D"), PS.FAMILY_COLOR["SARIMA/SARIMAX"], "-", "o")]
    for label, series, colour, style, marker in lines:
        ax.plot(np.arange(len(series)), series.to_numpy(), linestyle=style, color=colour, marker=marker, markersize=3.5, linewidth=1.6, label=label)
    months = lines[0][1].index
    ax.axvline(5.5, color=PS.MUTED, linewidth=0.9)
    ax.text(5.6, 0.98, "1 April 2023", transform=ax.get_xaxis_transform(), fontsize=7, color=PS.MUTED, va="top")
    ax.set_xticks(np.arange(len(months)), [pd.Period(m).strftime("%b") for m in months], fontsize=7)
    ax.set_ylabel("MAE (MW)")
    ax.set_title("B  Monthly MAE over the held-out year", loc="left")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig_dir = C.FIGURES / "robustness"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig_robustness.png")
    plt.close(fig)
    write_latex_tables()
    _log("report written")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["tune", "validate", "heldout", "monthly", "report"])
    parser.add_argument("--engine", default="real", choices=["real", "replica", "auto"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"tune": stage_tune, "validate": stage_validate, "monthly": stage_monthly, "report": stage_report}.get(args.stage, lambda e: stage_heldout(e, args.force))(args.engine)


if __name__ == "__main__":
    main()
