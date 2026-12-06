"""Tests for the CSS seasonal ARIMA estimator: parameter recovery, recursion, regression and causality."""
import unittest

import numpy as np
from scipy.signal import lfilter

from src.sarimax_css import SarimaOrder, SarimaxCSS, _ar_ma, _diff_poly


def simulate_arma(phi, theta, n, seed=0, sigma=1.0):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, sigma, n + 500)
    y = lfilter([1, theta], [1, -phi], e)
    return y[500:]


class TestCSS(unittest.TestCase):
    def test_arma11_recovery(self):
        y = simulate_arma(0.8, 0.4, 12000, seed=1)
        m = SarimaxCSS(SarimaOrder(p=1, q=1, D168=0, Q168=0), burn=50).fit(y)
        self.assertAlmostEqual(m.params_[0], 0.8, delta=0.03)
        self.assertAlmostEqual(m.params_[1], 0.4, delta=0.04)

    def test_seasonal_and_regression_recovery(self):
        rng = np.random.default_rng(3)
        n = 12000
        e = rng.normal(size=n + 2000)
        # (1-0.6B)(1-B^168) n = (1+0.3B)(1+0.5B^168) e
        ma = np.convolve([1, 0.3], np.r_[1, np.zeros(167), 0.5])
        ar = np.convolve([1, -0.6], np.r_[1, np.zeros(167), -1.0])
        noise = lfilter(ma, ar, e)[2000:]
        x = rng.normal(size=n)
        beta = 2.5
        y = beta * x + noise
        m = SarimaxCSS(SarimaOrder(p=1, q=1, D168=1, Q168=1), burn=400).fit(y, x[:, None])
        self.assertAlmostEqual(m.params_[0], 0.6, delta=0.04)   # phi
        self.assertAlmostEqual(m.params_[1], 0.3, delta=0.05)   # theta
        self.assertAlmostEqual(m.params_[2], 0.5, delta=0.05)   # seasonal MA
        self.assertAlmostEqual(m.beta_[0], 2.5, delta=0.05)

    def test_forecast_matches_ar1_closed_form(self):
        y = simulate_arma(0.7, 0.0, 3000, seed=5)
        m = SarimaxCSS(SarimaOrder(p=1, q=0, D168=0, Q168=0), burn=10).fit(y)
        phi = m.params_[0]
        t0 = 2500
        targets = np.array([t0 + 1, t0 + 5, t0 + 30])
        pred = m.forecast_rolling(y, None, np.array([t0]), [targets])[0]
        expected = y[t0] * phi ** np.array([1, 5, 30])
        np.testing.assert_allclose(pred, expected, atol=1e-8)

    def test_forecast_uses_only_data_up_to_origin(self):
        rng = np.random.default_rng(7)
        y = np.cumsum(rng.normal(size=4000)) * 0.1 + np.sin(np.arange(4000) * 2 * np.pi / 168) * 5
        x = rng.normal(size=(4000, 1))
        order = SarimaOrder(p=1, q=1, D168=1, Q168=1)
        m = SarimaxCSS(order, burn=300).fit(y[:3000], x[:3000])
        t0, targets = 3500, np.arange(3518, 3542)
        a = m.forecast_rolling(y, x, np.array([t0]), [targets])[0]
        y_mod = y.copy()
        y_mod[t0 + 1:] += 123.0          # change everything after the origin
        b = m.forecast_rolling(y_mod, x, np.array([t0]), [targets])[0]
        np.testing.assert_allclose(a, b, atol=1e-8)

    def test_diff_poly(self):
        p = _diff_poly(SarimaOrder(D24=1, D168=1, d=0, p=0, q=0, Q168=0))
        self.assertEqual(len(p), 193)
        self.assertEqual(p[0], 1.0)
        self.assertEqual(p[24], -1.0)
        self.assertEqual(p[168], -1.0)
        self.assertEqual(p[192], 1.0)

    def test_ar_ma_polynomials(self):
        ar, ma = _ar_ma(SarimaOrder(p=1, q=1, P24=1, Q24=1, D168=1, Q168=0), [0.5, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(ar[1], -0.5)
        self.assertAlmostEqual(ar[24], -0.3)
        self.assertAlmostEqual(ar[25], 0.15)
        self.assertAlmostEqual(ma[1], 0.2)
        self.assertAlmostEqual(ma[24], 0.4)
        self.assertAlmostEqual(ma[25], 0.08)


if __name__ == "__main__":
    unittest.main()
