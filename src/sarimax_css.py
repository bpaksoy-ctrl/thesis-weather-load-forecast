"""Seasonal ARIMA with regressors, estimated by conditional sum of squares (CSS).

Model (regression with SARIMA errors, as in Hyndman & Athanasopoulos, 2021, ch. 10):

    y_t = x_t' beta + n_t,
    phi(B) Phi_24(B^24) Phi_168(B^168) nabla n_t = theta(B) Theta_24(B^24) Theta_168(B^168) e_t,
    nabla = (1 - B)^d (1 - B^24)^D24 (1 - B^168)^D168.

beta is profiled out by least squares on the filtered series, so the numerical search only runs over the ARMA
coefficients. The filter is causal: forecasts issued at time t0 use data up to t0 only.

Implemented with NumPy/SciPy so the pipeline has no statsmodels dependency; `tests/test_sarimax.py` checks parameter
recovery on simulated data and the forecasting recursion against closed-form results.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter


@dataclass(frozen=True)
class SarimaOrder:
    p: int = 1
    d: int = 0
    q: int = 1
    P24: int = 0
    D24: int = 0
    Q24: int = 0
    P168: int = 0
    D168: int = 1
    Q168: int = 1

    def label(self) -> str:
        return f"({self.p},{self.d},{self.q})x({self.P24},{self.D24},{self.Q24})24x({self.P168},{self.D168},{self.Q168})168"


def _poly(coefs, season: int, sign: float) -> np.ndarray:
    """Polynomial 1 + sign*c1*B^s + sign*c2*B^(2s) ... as coefficients of B^0, B^1, ..."""
    arr = np.zeros(season * len(coefs) + 1)
    arr[0] = 1.0
    for k, c in enumerate(coefs, start=1):
        arr[season * k] = sign * c
    return arr


def _diff_poly(order: SarimaOrder) -> np.ndarray:
    poly = np.array([1.0])
    for _ in range(order.d):
        poly = np.convolve(poly, [1.0, -1.0])
    for _ in range(order.D24):
        poly = np.convolve(poly, _poly([1.0], 24, -1.0))
    for _ in range(order.D168):
        poly = np.convolve(poly, _poly([1.0], 168, -1.0))
    return poly


def _ar_ma(order: SarimaOrder, params):
    i = 0
    take = lambda n: params[i:i + n]
    ar = np.array([1.0])
    ma = np.array([1.0])
    for n, season, sign, sink in [(order.p, 1, -1.0, "ar"), (order.q, 1, 1.0, "ma"), (order.P24, 24, -1.0, "ar"), (order.Q24, 24, 1.0, "ma"), (order.P168, 168, -1.0, "ar"), (order.Q168, 168, 1.0, "ma")]:
        coefs = take(n)
        i += n
        poly = _poly(coefs, season, sign)
        if sink == "ar":
            ar = np.convolve(ar, poly)
        else:
            ma = np.convolve(ma, poly)
    return ar, ma


def _to_coefs(raw: np.ndarray) -> np.ndarray:
    """Map unconstrained values to AR-style coefficients of a stationary polynomial via partial autocorrelations."""
    r = np.tanh(np.asarray(raw, dtype=float))
    coefs = np.empty(0)
    for k, rk in enumerate(r):
        coefs = np.r_[coefs - rk * coefs[::-1], rk] if k else np.array([rk])
    return coefs


def _params_from_raw(order: SarimaOrder, raw) -> np.ndarray:
    out, i = [], 0
    for n, ar_like in [(order.p, True), (order.q, False), (order.P24, True), (order.Q24, False), (order.P168, True), (order.Q168, False)]:
        coefs = _to_coefs(raw[i:i + n])
        i += n
        # For AR-type factors the polynomial is 1 - c1 B - c2 B^2; for MA-type factors it is 1 + c1 B + c2 B^2.
        out.append(coefs if ar_like else -coefs)
    return np.concatenate(out) if out else np.empty(0)


def _is_stable(order: SarimaOrder, params) -> bool:
    i = 0
    for n, sign in [(order.p, -1.0), (order.q, 1.0), (order.P24, -1.0), (order.Q24, 1.0), (order.P168, -1.0), (order.Q168, 1.0)]:
        coefs = params[i:i + n]
        i += n
        if n:
            roots = np.roots(np.r_[1.0, sign * np.asarray(coefs)][::-1])
            if np.any(np.abs(roots) <= 1.0005):
                return False
    return True


class SarimaxCSS:
    def __init__(self, order: SarimaOrder, burn: int = 200):
        self.order = order
        self.burn = burn
        self.params_: np.ndarray | None = None
        self.beta_: np.ndarray | None = None
        self.sse_: float | None = None
        self.nobs_: int | None = None

    # -----------------------------------------------------------------------------------------------------------------
    def _objective(self, raw, y_d, X_d):
        params = _params_from_raw(self.order, raw)
        ar, ma = _ar_ma(self.order, params)
        y_f = lfilter(ar, ma, y_d)
        if X_d is not None:
            X_f = lfilter(ar, ma, X_d, axis=0)
            beta, *_ = np.linalg.lstsq(X_f[self.burn:], y_f[self.burn:], rcond=None)
            resid = y_f[self.burn:] - X_f[self.burn:] @ beta
        else:
            resid = y_f[self.burn:]
        return float(np.dot(resid, resid))

    def fit(self, y: np.ndarray, X: np.ndarray | None = None):
        """y has no gaps. X (optional) contains the regressors (no constant is added; a differenced model has mean 0)."""
        y = np.asarray(y, dtype=float)
        diff = _diff_poly(self.order)
        keep_from = len(diff) - 1
        y_d = lfilter(diff, [1.0], y)[keep_from:]
        X_d = None
        if X is not None:
            X = np.asarray(X, dtype=float)
            X_d = lfilter(diff, [1.0], X, axis=0)[keep_from:]
        n_par = sum([self.order.p, self.order.q, self.order.P24, self.order.Q24, self.order.P168, self.order.Q168])
        if n_par:
            bounds = [(-3.0, 3.0)] * n_par   # tanh(3) = 0.995: keeps every root safely outside the unit circle
            best = None
            for trial in (0.0, 0.3):
                x0 = np.full(n_par, trial)
                result = minimize(self._objective, x0, args=(y_d, X_d), method="L-BFGS-B", bounds=bounds, options={"maxiter": 500, "maxfun": 20000, "ftol": 1e-9, "eps": 1e-4})
                if best is None or result.fun < best.fun:
                    best = result
            polish = minimize(self._objective, best.x, args=(y_d, X_d), method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-3, "fatol": 1e-2})
            if polish.fun < best.fun:
                best = polish
            self.raw_ = np.clip(np.asarray(best.x, dtype=float), -3.0, 3.0)
            self.params_ = _params_from_raw(self.order, self.raw_)
            self.optim_ok_ = bool(np.isfinite(best.fun))
            assert _is_stable(self.order, self.params_), "unstable ARMA factor after optimisation"
        else:
            self.params_ = np.empty(0)
            self.optim_ok_ = True
        ar, ma = _ar_ma(self.order, self.params_)
        y_f = lfilter(ar, ma, y_d)
        if X_d is not None:
            X_f = lfilter(ar, ma, X_d, axis=0)
            self.beta_, *_ = np.linalg.lstsq(X_f[self.burn:], y_f[self.burn:], rcond=None)
            resid = y_f[self.burn:] - X_f[self.burn:] @ self.beta_
        else:
            self.beta_ = np.empty(0)
            resid = y_f[self.burn:]
        self.sse_ = float(resid @ resid)
        self.nobs_ = len(resid)
        self.resid_ = resid
        k = n_par + len(self.beta_)
        sigma2 = self.sse_ / self.nobs_
        loglik = -0.5 * self.nobs_ * (np.log(2 * np.pi * sigma2) + 1)
        self.aic_ = -2 * loglik + 2 * (k + 1)
        self.bic_ = -2 * loglik + np.log(self.nobs_) * (k + 1)
        return self

    # -----------------------------------------------------------------------------------------------------------------
    def forecast_rolling(self, y: np.ndarray, X: np.ndarray | None, origins: np.ndarray, horizons: list[np.ndarray]):
        """Fixed-parameter, fixed-origin forecasts.

        y, X: full series on a gap-free hourly grid (future y are only read through the causal filter).
        origins[i]: index of the last observation usable at forecast i.
        horizons[i]: array of target indices (> origins[i]) of the 24 forecast hours.
        Returns list of arrays with the forecasts for each origin.
        """
        y = np.asarray(y, dtype=float)
        beta = self.beta_
        n_series = y - (X @ beta if X is not None and len(beta) else 0.0)
        diff = _diff_poly(self.order)
        ar, ma = _ar_ma(self.order, self.params_)
        full_ar = np.convolve(ar, diff)
        wd = lfilter(diff, [1.0], n_series)
        wd[: len(diff) - 1] = 0.0
        resid = lfilter(ar, ma, wd)
        p_full = len(full_ar) - 1
        q_full = len(ma) - 1
        out = []
        for t0, targets in zip(origins, horizons):
            h_max = int(targets.max() - t0)
            n_hat = np.empty(h_max + 1)
            n_hat[0] = np.nan
            for h in range(1, h_max + 1):
                s = 0.0
                for k in range(1, p_full + 1):
                    if full_ar[k] != 0:
                        s -= full_ar[k] * (n_hat[h - k] if h - k >= 1 else n_series[t0 + h - k])
                for k in range(h, q_full + 1):  # innovations at t0+h-k <= t0 are known; future innovations are zero
                    if ma[k] != 0:
                        s += ma[k] * resid[t0 + h - k]
                n_hat[h] = s
            n_y = n_hat[(targets - t0).astype(int)]
            if X is not None and len(beta):
                out.append(n_y + X[targets] @ beta)
            else:
                out.append(n_y)
        return out
