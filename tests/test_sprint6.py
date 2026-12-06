"""Tests for the Sprint 6 explanation code: permutation schemes, the PFI arithmetic, ALE, the SARIMAX closed form and SHAP additivity."""
import unittest

import numpy as np
import pandas as pd

from src import config as C
from src import sprint6_explain as E
from src.sarimax_css import SarimaOrder, SarimaxCSS


def synthetic_table(n_days=60, start="2022-01-03", seed=0):
    """A frame with every column of feature set D, 24 hours per day, and a target built from three of the inputs."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days)
    frame = pd.DataFrame({"local_date": np.repeat(dates.strftime("%Y-%m-%d"), 24), "hour": np.tile(np.arange(24), n_days)})
    day = pd.to_datetime(frame["local_date"])
    frame["day_of_week"] = day.dt.dayofweek
    frame["month"] = day.dt.month
    for lag in C.NUMERIC_LAGS:
        frame[lag] = 12000 + 1500 * rng.normal(size=len(frame))
    frame["temperature_fcst_c"] = 10 + 6 * rng.normal(size=len(frame))
    frame["relative_humidity_fcst_pct"] = 80 + 8 * rng.normal(size=len(frame))
    frame["solar_radiation_fcst_j_m2"] = np.clip(rng.normal(size=len(frame)), 0, None) * 1e6
    frame["temperature_fcst_c_squared"] = frame["temperature_fcst_c"] ** 2
    frame[C.TARGET] = 0.8 * frame["demand_lag_7d"] - 60 * frame["temperature_fcst_c"] + 30 * frame["hour"] + rng.normal(0, 50, len(frame))
    return frame


class StubForecaster:
    """f(x) = sum of coefficient * input, with the same predict / predict_with interface as the real forecasters."""

    def __init__(self, coefficients):
        self.coefficients = coefficients

    def predict(self, frame):
        return sum(c * frame[f].to_numpy(dtype=float) for f, c in self.coefficients.items())

    def predict_with(self, frame, replacements):
        k = next(iter(replacements.values())).shape[0]
        out = np.tile(self.predict(frame), (k, 1))
        for f, values in replacements.items():
            if f in self.coefficients:
                out += self.coefficients[f] * (np.asarray(values, dtype=float) - frame[f].to_numpy(dtype=float)[None, :])
        return out


class TestPermutations(unittest.TestCase):
    def test_marginal_orders_are_permutations(self):
        orders = E.marginal_orders(50, np.random.default_rng(1), 4)
        self.assertEqual(orders.shape, (4, 50))
        for row in orders:
            self.assertTrue(np.array_equal(np.sort(row), np.arange(50)))

    def test_day_swap_keeps_hour_month_and_weekday_and_moves_every_day(self):
        frame = synthetic_table(n_days=70, start="2022-02-01")   # February and March complete, 1-11 April partly
        orders = E.day_swap_orders(frame, np.random.default_rng(3), 5)
        days = np.arange(len(frame)) // 24
        per_day = frame.iloc[::24]
        stratum_size = per_day.groupby(["month", "day_of_week"])["hour"].transform("size").to_numpy()
        for row in orders:
            self.assertTrue(np.array_equal(np.sort(row), np.arange(len(frame))))              # a permutation of the rows
            np.testing.assert_array_equal(frame["hour"].to_numpy()[row], frame["hour"].to_numpy())
            np.testing.assert_array_equal(frame["month"].to_numpy()[row], frame["month"].to_numpy())
            np.testing.assert_array_equal(frame["day_of_week"].to_numpy()[row], frame["day_of_week"].to_numpy())
            moved = days[row][::24] != days[::24]
            np.testing.assert_array_equal(moved, stratum_size > 1)   # every day moves unless it is alone in its month and weekday
            self.assertTrue(all(len(set(row[d * 24:(d + 1) * 24] // 24)) == 1 for d in range(70)))   # whole days move together

    def test_calendar_inputs_are_never_permuted_conditionally(self):
        xgb = E.ModelSpec("XGBoost D", "XGBoost", (42,))
        sarimax = E.ModelSpec("SARIMAX D", "SARIMA/SARIMAX", (None,))
        conditional = {inp for _, _, inputs in E.units_for(xgb, "conditional") for inp in inputs}
        self.assertFalse(conditional & set(C.CALENDAR))
        self.assertEqual({inp for _, _, inputs in E.units_for(sarimax, "marginal") for inp in inputs}, set(E.WEATHER))


class TestImportance(unittest.TestCase):
    def setUp(self):
        frame = synthetic_table()
        self.window = E.Window("validation", "test", 1, frame)
        self.forecaster = StubForecaster({"demand_lag_7d": 0.8, "temperature_fcst_c": -60.0, "hour": 30.0})

    def test_unused_input_has_exactly_zero_importance(self):
        spec = E.ModelSpec("XGBoost D", "XGBoost", (42,))
        units = {"marginal": E.units_for(spec, "marginal"), "conditional": E.units_for(spec, "conditional")}
        orders = E.window_orders(self.window, 3)
        base = self.forecaster.predict(self.window.frame)
        rows, parts = E.permutation_importance(self.forecaster, self.window, units, orders, base, {"model": "stub"})
        table = pd.DataFrame(rows).groupby(["method", "unit"])["importance_mw"].mean()
        self.assertEqual(table[("marginal", "relative_humidity_fcst_pct")], 0.0)
        self.assertEqual(table[("marginal", "demand_lag_14d")], 0.0)
        self.assertGreater(table[("marginal", "demand_lag_7d")], 500)
        self.assertGreater(table[("marginal", "hour")], 100)
        self.assertEqual(len(parts), len({(r["method"], r["unit"]) for r in rows}) * len(E.DAYPARTS))

    def test_importance_is_mae_difference(self):
        y = self.window.y
        order = E.marginal_orders(len(y), np.random.default_rng(0), 1)
        base = self.forecaster.predict(self.window.frame)
        units = {"marginal": [("feature", "temperature_fcst_c", ["temperature_fcst_c"])]}
        rows, _ = E.permutation_importance(self.forecaster, self.window, units, {"marginal": order}, base, {})
        permuted = self.window.frame.copy()
        permuted["temperature_fcst_c"] = permuted["temperature_fcst_c"].to_numpy()[order[0]]
        expected = np.mean(np.abs(self.forecaster.predict(permuted) - y)) - np.mean(np.abs(base - y))
        self.assertAlmostEqual(rows[0]["importance_mw"], expected, places=8)


class TestTabularForecaster(unittest.TestCase):
    def test_squared_temperature_follows_the_replacement(self):
        frame = synthetic_table()
        spec = E.ModelSpec("Polynomial LR D", "Polynomial LR", (None,))
        model = E.TabularForecaster(spec, None, frame)
        new_temperature = frame["temperature_fcst_c"].to_numpy()[::-1]
        stacked = model.predict_with(frame, {"temperature_fcst_c": new_temperature[None, :]})[0]
        manual = frame.copy()
        manual["temperature_fcst_c"] = new_temperature
        manual["temperature_fcst_c_squared"] = new_temperature ** 2
        np.testing.assert_allclose(stacked, model.predict(manual), rtol=1e-12, atol=1e-6)
        same = model.predict_with(frame, {"hour": np.stack([frame["hour"].to_numpy()] * 2)})
        np.testing.assert_allclose(same, np.stack([model.predict(frame)] * 2), atol=1e-6)

    def test_linear_attributions_sum_to_forecast_minus_mean_forecast(self):
        frame = synthetic_table()
        model = E.TabularForecaster(E.ModelSpec("Polynomial LR D", "Polynomial LR", (None,)), None, frame)
        phi = E.linear_attributions(model, frame)
        np.testing.assert_allclose(phi.sum(axis=1).to_numpy(), model.predict(frame) - model.predict(frame).mean(), atol=1e-6)

    def test_treeshap_is_additive_and_matches_the_shap_package(self):
        frame = synthetic_table()
        spec = E.ModelSpec("XGBoost D", "XGBoost", (42,))
        model = E.TabularForecaster(spec, 42, frame, params=dict(n_estimators=40, max_depth=3, learning_rate=0.2))
        values, bias, additivity = E.xgb_contributions(model, frame)
        self.assertLess(additivity, 0.05)
        self.assertEqual(list(values.columns), list(E.FEATURES))
        self.assertLess(E.shap_package_check(model, frame), 0.01)


class TestALE(unittest.TestCase):
    def test_linear_effect_gives_a_straight_line_with_the_slope(self):
        frame = synthetic_table()
        edges = E.ale_edges(frame["temperature_fcst_c"].to_numpy(), bins=10)
        sums, counts = E.ale_local_effects(StubForecaster({"temperature_fcst_c": -60.0}), frame, "temperature_fcst_c", edges)
        curve = E.ale_curve(sums, counts)
        np.testing.assert_allclose(np.diff(curve) / np.diff(edges), -60.0, rtol=1e-9)
        centre = np.sum(counts * (curve[:-1] + curve[1:]) / 2) / counts.sum()
        self.assertAlmostEqual(centre, 0.0, places=9)

    def test_repeated_quantiles_collapse(self):
        values = np.r_[np.zeros(500), np.linspace(1, 100, 500)]
        edges = E.ale_edges(values, bins=20)
        self.assertEqual(edges[0], 0.0)
        self.assertTrue(np.all(np.diff(edges) > 0))


class TestSarimaxClosedForm(unittest.TestCase):
    def test_closed_form_equals_recursion(self):
        rng = np.random.default_rng(11)
        n = 24 * 7 * 12
        z = rng.normal(size=(n, 3))
        y = 10000 + z @ np.array([300.0, -20.0, -150.0]) + np.cumsum(rng.normal(0, 30, n)) + 500 * np.sin(np.arange(n) * 2 * np.pi / 24)
        model = SarimaxCSS(SarimaOrder(p=1, q=1, D24=1, Q24=1, D168=0, Q168=0), burn=100).fit(y[: n - 24 * 14], z[: n - 24 * 14])
        days = 5
        origins = np.array([n - 24 * (days - d) - 20 for d in range(days)])
        targets = [np.arange(o + 2, o + 26) for o in origins]
        base = np.concatenate(model.forecast_rolling(y, z, origins, targets))
        z_target = z[np.concatenate(targets)]
        frame = pd.DataFrame({f: 5 + 2 * z_target[:, j] for j, f in enumerate(E.WEATHER)})
        forecaster = E.SarimaxForecaster(model, base, z_target, frame)
        self.assertLess(forecaster.max_residual, 1e-9)
        order = np.random.default_rng(2).permutation(len(base))
        closed = forecaster.predict_with(frame, {f: frame[f].to_numpy()[order][None, :] for f in E.WEATHER})[0]
        for d in range(days):
            z_mod = z.copy()
            z_mod[targets[d]] = z_target[order[d * 24:(d + 1) * 24]]
            recursion = model.forecast_rolling(y, z_mod, origins[d:d + 1], [targets[d]])[0]
            np.testing.assert_allclose(recursion, closed[d * 24:(d + 1) * 24], atol=1e-6)


class TestSummaries(unittest.TestCase):
    def test_kendall_w(self):
        self.assertAlmostEqual(E.kendall_w(np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]])), 1.0)
        self.assertAlmostEqual(E.kendall_w(np.array([[1, 2, 3, 4], [4, 3, 2, 1]])), 0.0)


@unittest.skipUnless((E.OUT / "checks.csv").exists(), "Sprint 6 results not present")
class TestStoredChecks(unittest.TestCase):
    """The stored run passed every built-in check: refitted models reproduce the scored forecasts, SHAP is exact, SARIMAX closed form holds."""

    def test_checks_within_tolerance(self):
        checks = pd.read_csv(E.OUT / "checks.csv").groupby("check")["value"].max()
        limits = {"largest |refitted - stored forecast| (MW)": E.STORED_TOLERANCE_MW, "largest |sum of SHAP values - forecast| (MW)": 0.1,
                  "largest relative residual of raw = mu + sd * z": 1e-5, "largest |closed form - full recursion| for permuted regressors (MW)": 0.01}
        for check, limit in limits.items():
            self.assertLessEqual(checks[check], limit, check)
        shap_check = [c for c in checks.index if "shap.TreeExplainer" in c]
        self.assertTrue(shap_check and checks[shap_check[0]] <= 0.01)


if __name__ == "__main__":
    unittest.main()
