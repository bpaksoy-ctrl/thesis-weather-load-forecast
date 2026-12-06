"""Assumption diagnostics on pre-test data only (Sprint 2 section 14; rubric criterion 3D).

Linear model: multicollinearity (VIF), residual autocorrelation, heteroskedasticity (Breusch-Pagan), residual shape by prediction decile, influence (Cook's D).
SARIMA: one-step residual autocorrelation and the Ljung-Box statistic on the selected specification.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats as st

from . import config as C
from . import data_utils as D
from . import models as M
from .run_validation import S4, _sarima_fit_fold
from .sarima_setup import build_grid
from .sarimax_css import SarimaOrder

OUT = C.RESULTS / "sprint3"


def residual_acf(res: np.ndarray, lags) -> dict[int, float]:
    x = res - res.mean()
    denom = np.dot(x, x)
    return {k: float(np.dot(x[:-k], x[k:]) / denom) for k in lags}


def ljung_box(res: np.ndarray, m: int, n_params: int = 0):
    n = len(res)
    x = res - res.mean()
    gamma0 = np.dot(x, x)
    rho = np.array([np.dot(x[:-k], x[k:]) / gamma0 for k in range(1, m + 1)])
    q = float(n * (n + 2) * np.sum(rho ** 2 / (n - np.arange(1, m + 1))))
    return q, float(st.chi2.sf(q, df=max(m - n_params, 1)))


def fold_demand_levels(df: pd.DataFrame) -> pd.DataFrame:
    """Demand and HARMONIE weather in each validation window and in the same calendar window one year earlier.

    Explains why fold MAEs differ: 2022 demand was well below the year before. Weather means use the forecasts that the models see.
    """
    rows = []
    for fold in C.FOLDS:
        start, end = pd.Timestamp(fold["valid_start"]), pd.Timestamp(fold["valid_end"])
        valid = df[(df["date"] >= start) & (df["date"] <= end)]
        prev = df[(df["date"] >= start - pd.DateOffset(years=1)) & (df["date"] <= end - pd.DateOffset(years=1))]
        rows.append(dict(fold=fold["fold"], period=f"{fold['valid_start']} to {fold['valid_end']}",
                         valid_mean_demand_mw=valid[C.TARGET].mean(), same_period_previous_year_mw=prev[C.TARGET].mean(), n_prev_days=prev["local_date"].nunique(),
                         valid_mean_temp=valid["temperature_fcst_c"].mean(), prev_mean_temp=prev["temperature_fcst_c"].mean(),
                         valid_mean_solar_MJ=valid["solar_radiation_fcst_j_m2"].mean() / 1e6, prev_mean_solar_MJ=prev["solar_radiation_fcst_j_m2"].mean() / 1e6))
    table = pd.DataFrame(rows)
    table["demand_change_mw"] = table["valid_mean_demand_mw"] - table["same_period_previous_year_mw"]
    return table


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = D.load_model_ready()
    fold_demand_levels(df).to_csv(OUT / "fold_demand_levels.csv", index=False, float_format="%.2f")
    fold = C.FOLDS[3]
    tr, va = D.fold_frames(df, fold)
    rows = []
    for name, family, info in (("Linear Regression D", "Linear Regression", "D"), ("Polynomial LR D", "Polynomial LR", "D")):
        columns, model = M.make_pipeline(family, info, engine="replica")
        model.fit(tr[columns], tr[C.TARGET])
        X = model.named_steps["preprocess"].transform(tr[columns])
        y = tr[C.TARGET].to_numpy()
        pred_tr = model.predict(tr[columns])
        res_tr = y - pred_tr
        X_full = np.column_stack([np.ones(len(X)), X])
        n, p = X_full.shape
        # Leverage and Cook's distance through QR
        Q, _ = np.linalg.qr(X_full)
        h = np.sum(Q ** 2, axis=1)
        s2 = float(res_tr @ res_tr / (n - p))
        cook = res_tr ** 2 / (p * s2) * h / (1 - h) ** 2
        # Breusch-Pagan LM on the standardized numeric part and the fitted values
        bp_x = np.column_stack([np.ones(n), pred_tr])
        e2 = res_tr ** 2
        beta_bp, *_ = np.linalg.lstsq(bp_x, e2, rcond=None)
        fit_bp = bp_x @ beta_bp
        r2_bp = 1 - np.sum((e2 - fit_bp) ** 2) / np.sum((e2 - e2.mean()) ** 2)
        lm = float(n * r2_bp)
        pred_va = model.predict(va[columns])
        res_va = va[C.TARGET].to_numpy() - pred_va
        rows.append(dict(model=name, n_train=n, n_params=p, train_mae_mw=float(np.mean(np.abs(res_tr))), valid_mae_mw=float(np.mean(np.abs(res_va))),
                         residual_acf_lag1=residual_acf(res_tr, [1])[1], residual_acf_lag24=residual_acf(res_tr, [24])[24], residual_acf_lag168=residual_acf(res_tr, [168])[168],
                         breusch_pagan_lm=lm, breusch_pagan_p=float(st.chi2.sf(lm, df=1)), cook_share_above_4_over_n=float(np.mean(cook > 4 / n)), max_cook=float(cook.max())))
        if name == "Linear Regression D":
            numeric = C.predictors("D")[1]
            matrix = tr[numeric].to_numpy(dtype=float)
            vif_rows = []
            for j, col in enumerate(numeric):
                others = np.delete(matrix, j, axis=1)
                X_o = np.column_stack([np.ones(len(matrix)), others])
                b, *_ = np.linalg.lstsq(X_o, matrix[:, j], rcond=None)
                r2 = 1 - np.sum((matrix[:, j] - X_o @ b) ** 2) / np.sum((matrix[:, j] - matrix[:, j].mean()) ** 2)
                vif_rows.append(dict(predictor=col, vif=float(1 / (1 - r2))))
            pd.DataFrame(vif_rows).to_csv(OUT / "vif_linear_d.csv", index=False, float_format="%.3f")
            deciles = pd.qcut(pred_tr, 10, labels=False)
            shape = pd.DataFrame({"decile": deciles, "res": res_tr}).groupby("decile")["res"].agg(["mean", "std"]).reset_index()
            shape.to_csv(OUT / "residual_shape_linear_d.csv", index=False, float_format="%.2f")
    pd.DataFrame(rows).to_csv(OUT / "linear_model_diagnostics.csv", index=False, float_format="%.4f")

    grid, y, sets = build_grid()
    frozen = json.loads((S4 / "frozen_sarima_order.json").read_text())
    order = SarimaOrder(**frozen["spec"])
    df_days = set(df["local_date"])
    res_rows = []
    for name, X in (("SARIMA A", None), ("SARIMAX D", sets["D"])):
        model, *_ = _sarima_fit_fold(order, y, X, grid, fold, df_days)
        r = model.resid_
        acf = residual_acf(r, [1, 2, 24, 48, 168, 336])
        lb_24 = ljung_box(r, 24, n_params=len(model.params_))
        lb_168 = ljung_box(r, 168, n_params=len(model.params_))
        res_rows.append(dict(model=name, order=order.label(), n_obs=len(r), css_sigma_mw=float(np.std(r)), acf_lag1=acf[1], acf_lag2=acf[2], acf_lag24=acf[24], acf_lag48=acf[48], acf_lag168=acf[168], acf_lag336=acf[336], ljung_box_24=lb_24[0], ljung_box_24_p=lb_24[1], ljung_box_168=lb_168[0], ljung_box_168_p=lb_168[1], params=";".join(f"{p:.3f}" for p in model.params_), aic=model.aic_, bic=model.bic_))
    pd.DataFrame(res_rows).to_csv(OUT / "sarima_diagnostics.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).round(3).T.to_string())
    print(pd.read_csv(OUT / "vif_linear_d.csv").round(2).to_string(index=False))
    print(pd.DataFrame(res_rows).round(3).T.to_string())


if __name__ == "__main__":
    main()
