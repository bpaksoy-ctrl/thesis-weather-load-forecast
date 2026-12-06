"""Post-hoc check: do the tabular models recover when they are trained on the new definition only?

The frozen models were trained on data before the 1 April 2023 change. This script keeps every frozen hyperparameter and refits the tabular models
on load published after the change, then forecasts the next month. It uses no target correction and no choice made on held-out results.

Design, fixed before running:
  * Test months: June to September 2023 (the first month with enough post-change history is June).
  * Training window: 15 April 2023 up to two days before the first day of the test month. 15 April is the first day whose 2-, 7- and 14-day lags all fall after the change.
  * Features: the same information sets, without the month and season dummies, which a window of a few months cannot estimate.
  * Refit once per test month. Seeds as in the protocol: five for Random Forest and XGBoost.
  * Comparison on the same days: the frozen models (trained up to 30 September 2022) and the frozen SARIMAX models.

This is a descriptive sensitivity analysis. It does not change model selection or the frozen held-out scores.
Outputs: results/break_investigation/post_break_refit_*.csv and figures/report/fig17_post_break.png.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from . import data_utils as D
from . import models as M
from . import plot_style as PS
from .break_investigation import FIG, OUT
from .inference import moving_block_ci
from .run_validation import _frozen_params

import matplotlib.pyplot as plt  # noqa: E402

TRAIN_START = "2023-04-15"
MONTHS = ["2023-06", "2023-07", "2023-08", "2023-09"]
FAMILIES = ("Linear Regression", "Polynomial LR", "Random Forest", "XGBoost")
INFO = ("A", "C", "D")
DROP = {"month", "season"}


def pipeline(family: str, info: str, seed: int, params: dict | None):
    polynomial = family == "Polynomial LR"
    columns, numeric, categorical = C.predictors(info, polynomial=polynomial)
    categorical = [c for c in categorical if c not in DROP]
    columns = [c for c in columns if c not in DROP]
    scale = StandardScaler() if family in ("Linear Regression", "Polynomial LR") else "passthrough"
    pre = ColumnTransformer([("numeric", scale, numeric), ("calendar", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), categorical)])
    return columns, Pipeline([("preprocess", pre), ("model", M.build_estimator(family, seed, params, "auto"))])


def refit_predictions(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for month in MONTHS:
        first = pd.Period(month, "M").start_time
        train_end = (first - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
        tr = df[(df["local_date"] >= TRAIN_START) & (df["local_date"] <= train_end)]
        te = df[df["local_date"].str.startswith(month)]
        block = te[["local_date", "hour", C.TARGET]].copy()
        for family in FAMILIES:
            params = None if family in ("Linear Regression", "Polynomial LR") else _frozen_params(family)
            seeds = (42,) if family in ("Linear Regression", "Polynomial LR") else C.SEEDS
            for info in INFO:
                if family == "Polynomial LR" and info == "A":
                    continue
                preds = []
                for seed in seeds:
                    columns, model = pipeline(family, info, seed, params)
                    model.fit(tr[columns], tr[C.TARGET])
                    preds.append(np.asarray(model.predict(te[columns]), dtype=float))
                for i, pred in enumerate(preds):
                    block[f"{family} {info}|seed{seeds[i]}"] = pred
        rows.append(block)
        print(month, "train days", tr["local_date"].nunique(), "test days", te["local_date"].nunique(), flush=True)
    return pd.concat(rows, ignore_index=True)


def seed_groups(frame: pd.DataFrame) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for col in frame.columns:
        if col in ("fold", "local_date", "hour", "target_time_utc", C.TARGET):
            continue
        groups.setdefault(col.partition("|")[0], []).append(col)
    return groups


def score(frame: pd.DataFrame, scheme: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = frame[C.TARGET].to_numpy()
    hour = frame["hour"].to_numpy()
    mid = (hour >= 11) & (hour <= 15)
    rows, daily = [], {}
    for name, cols in seed_groups(frame).items():
        maes = [np.mean(np.abs(frame[c].to_numpy() - y)) for c in cols]
        rmses = [np.sqrt(np.mean((frame[c].to_numpy() - y) ** 2)) for c in cols]
        bias = [np.mean(frame[c].to_numpy() - y) for c in cols]
        midday = [np.mean((frame[c].to_numpy() - y)[mid]) for c in cols]
        rows.append(dict(model=name, scheme=scheme, mae_mw=float(np.mean(maes)), rmse_mw=float(np.mean(rmses)), bias_mw=float(np.mean(bias)), midday_bias_mw=float(np.mean(midday))))
        errors = pd.DataFrame({c: np.abs(frame[c].to_numpy() - y) for c in cols})
        errors["local_date"] = frame["local_date"].to_numpy()
        daily[name] = errors.groupby("local_date").mean().mean(axis=1)
    return pd.DataFrame(rows), pd.DataFrame(daily)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = D.load_model_ready()
    refit = refit_predictions(df)
    stored = pd.read_csv(C.RESULTS / "test" / "test_predictions.csv")
    days = sorted(set(refit["local_date"]))
    frozen = stored[stored["local_date"].isin(days)].sort_values(["local_date", "hour"]).reset_index(drop=True)
    refit = refit.sort_values(["local_date", "hour"]).reset_index(drop=True)
    assert (frozen["local_date"].to_numpy() == refit["local_date"].to_numpy()).all() and (frozen["hour"].to_numpy() == refit["hour"].to_numpy()).all()
    scores_refit, daily_refit = score(refit, "refit after the change")
    keep = [c for c in frozen.columns if c.partition("|")[0] in set(scores_refit["model"]) or c.partition("|")[0] in ("SARIMA A", "SARIMAX C", "SARIMAX D", "Weekly naive") or c in ("local_date", "hour", C.TARGET)]
    scores_frozen, daily_frozen = score(frozen[keep], "frozen, trained before the change")
    table = pd.concat([scores_frozen, scores_refit], ignore_index=True)
    table.to_csv(OUT / "post_break_refit_scores.csv", index=False, float_format="%.3f")

    rows = []
    for scheme, daily in (("frozen, trained before the change", daily_frozen), ("refit after the change", daily_refit)):
        for family in FAMILIES:
            for a, b in (("A", "C"), ("C", "D")):
                ref, cand = f"{family} {a}", f"{family} {b}"
                if ref not in daily.columns or cand not in daily.columns:
                    continue
                diff = (daily[ref] - daily[cand]).to_numpy()
                point, lo, hi = moving_block_ci({"period": diff}, block=7, reps=2000)
                rows.append(dict(scheme=scheme, family=family, reference=ref, candidate=cand, gain_mw=point, ci95_low_mw=lo, ci95_high_mw=hi, n_days=len(diff)))
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(OUT / "post_break_refit_contrasts.csv", index=False, float_format="%.3f")

    # Sunny-day load profile: what changed in the published series, without any model.
    obs = df.copy()
    obs["Q_MJ"] = obs["solar_radiation_obs_target_j_m2"] / 1e6
    day = obs.groupby("local_date").agg(q=("Q_MJ", "sum"), dow=("day_of_week", "first"))
    sunny = set(day[(day["q"] >= 16) & (day["dow"] < 5)].index)
    def profile(a, b):
        w = obs[(obs["local_date"] >= a) & (obs["local_date"] <= b) & obs["local_date"].isin(sunny)]
        return w.groupby("hour")[C.TARGET].mean(), w["local_date"].nunique()
    p22, n22 = profile("2022-04-15", "2022-09-15")
    p23, n23 = profile("2023-04-15", "2023-09-15")
    profiles = pd.DataFrame({"2022": p22, "2023": p23})
    profiles.to_csv(OUT / "sunny_weekday_profile.csv", float_format="%.1f")

    PS.apply()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    ax.plot(profiles.index, profiles["2022"] / 1000, color=PS.BLUE, marker="o", markersize=2.5, label=f"2022 ({n22} days)")
    ax.plot(profiles.index, profiles["2023"] / 1000, color=PS.ORANGE, marker="o", markersize=2.5, label=f"2023 ({n23} days)")
    ax.set_xlabel("Hour (local)")
    ax.set_ylabel("Mean published load (GW)")
    ax.set_title("A  Sunny weekdays, mid-April to mid-September")
    ax.legend(loc="lower right")
    ax = axes[1]
    picks = ["Linear Regression C", "Linear Regression D", "Polynomial LR D", "Random Forest D", "XGBoost C", "XGBoost D"]
    t = table[table["model"].isin(picks)].pivot(index="model", columns="scheme", values="mae_mw").loc[picks]
    y_pos = np.arange(len(picks))[::-1]
    frozen_col, refit_col = "frozen, trained before the change", "refit after the change"
    ax.hlines(y_pos, t[refit_col], t[frozen_col], color="#d9d8d2", linewidth=2, zorder=1)
    ax.scatter(t[frozen_col], y_pos, color=PS.ORANGE, label="Frozen (trained before the change)", zorder=3, s=42, edgecolor="white", linewidth=0.8)
    ax.scatter(t[refit_col], y_pos, color=PS.AQUA, label="Refit on data after the change", zorder=3, s=42, edgecolor="white", linewidth=0.8)
    sarimax = float(table[(table["model"] == "SARIMAX D")]["mae_mw"].iloc[0])
    ax.axvline(sarimax, color=PS.VIOLET, linewidth=1.2, linestyle="--")
    ax.text(sarimax + 5, len(picks) - 0.42, f"SARIMAX D {sarimax:.0f}", color=PS.VIOLET, fontsize=8, ha="left")
    ax.set_yticks(y_pos, picks)
    ax.set_ylim(-0.6, len(picks) - 0.2)
    ax.set_xlabel("MAE, June to September 2023 (MW)")
    ax.set_title("B  Tabular models trained on the old and the new series")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93))
    fig.tight_layout()
    fig.savefig(FIG / "fig17_post_break.png")
    plt.close(fig)
    print(table.pivot(index="model", columns="scheme", values="mae_mw").round(1).to_string())
    print(contrasts.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
