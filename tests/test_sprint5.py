"""Tests for the Sprint 5 helpers: no look-ahead, group boundaries from pre-test data only, correct group scores and valid resampling."""
import unittest

import numpy as np
import pandas as pd

from src import config as C
from src import sprint5_common as S
from src import sprint5_mitigation as MIT


def _errors(n_days=60, value=None, start="2022-01-03"):
    days = pd.date_range(start, periods=n_days).strftime("%Y-%m-%d")
    rows = []
    for d_i, day in enumerate(days):
        for hour in range(24):
            e = float(d_i) if value is None else value
            rows.append(dict(local_date=day, hour=hour, signed_error=e))
    return pd.DataFrame(rows)


class TestRollingCorrection(unittest.TestCase):
    """A correction for day D may only use errors known at the forecast origin (D-1 06:00 UTC), so at most those of day D-2."""

    def test_first_two_days_have_no_information(self):
        out = MIT.rolling_same_hour_correction(_errors(), window=7, shrink=1.0).reset_index()
        first_days = sorted(out["local_date"].unique())[:2]
        self.assertTrue((out.loc[out["local_date"].isin(first_days), "correction"] == 0.0).all())

    def test_uses_only_days_up_to_d_minus_2(self):
        out = MIT.rolling_same_hour_correction(_errors(), window=3, shrink=1.0).reset_index()
        by_day = out[out["hour"] == 10].sort_values("local_date")["correction"].to_numpy()
        # The error on day i equals i, so the mean over days i-4 to i-2 equals i-3 and the correction is its negative.
        for i in range(6, 60):
            self.assertAlmostEqual(by_day[i], -(i - 3))

    def test_future_change_does_not_alter_past_corrections(self):
        errors = _errors()
        a = MIT.rolling_same_hour_correction(errors, window=7, shrink=0.5).sort_index()
        changed = errors.copy()
        days = sorted(errors["local_date"].unique())
        changed.loc[changed["local_date"] >= days[40], "signed_error"] += 5000.0
        b = MIT.rolling_same_hour_correction(changed, window=7, shrink=0.5).sort_index()
        # Because of the two-day gap, days up to and including days[41] cannot see the change.
        safe = a.index.get_level_values("local_date") <= days[41]
        self.assertTrue(np.allclose(a[safe].to_numpy(), b[safe].to_numpy()))
        self.assertFalse(np.allclose(a[~safe].to_numpy(), b[~safe].to_numpy()))

    def test_shrinkage_scales_the_correction(self):
        full = MIT.rolling_same_hour_correction(_errors(value=100.0), window=7, shrink=1.0)
        half = MIT.rolling_same_hour_correction(_errors(value=100.0), window=7, shrink=0.5)
        self.assertAlmostEqual(full.iloc[-1], -100.0)
        self.assertAlmostEqual(half.iloc[-1], -50.0)

    def test_constant_bias_is_removed(self):
        errors = _errors(value=100.0)
        errors["forecast"] = 1100.0
        errors[C.TARGET] = 1000.0
        corrected = MIT.apply_correction(errors, MIT.rolling_same_hour_correction(errors, window=7, shrink=1.0))
        last = corrected[corrected["local_date"] == corrected["local_date"].max()]
        self.assertTrue(np.allclose(last["signed_error"], 0.0))


class TestPerSeedCorrection(unittest.TestCase):
    def _wide(self):
        days = pd.date_range("2022-01-03", periods=30).strftime("%Y-%m-%d")
        rows = []
        for day in days:
            for hour in range(24):
                rows.append({"period": "validation", "local_date": day, "hour": hour, "target_time_utc": f"{day} {hour:02d}:00", C.TARGET: 1000.0, "M|seed1": 1100.0, "M|seed2": 900.0})
        return pd.DataFrame(rows)

    def test_each_seed_is_corrected_with_its_own_errors(self):
        out = MIT.corrected_long(self._wide(), "M", window=7, shrink=1.0)
        last = out[out["local_date"] == out["local_date"].max()]
        # Seed 1 is +100 and seed 2 is -100. Each must be corrected by its own bias, so every error becomes zero.
        self.assertTrue(np.allclose(last["abs_error"], 0.0))

    def test_uncorrected_days_match_the_frozen_score(self):
        wide = self._wide()
        corrected = MIT.corrected_long(wide, "M", window=7, shrink=1.0)
        frozen = S.long_errors(wide, ["M"])
        first_day = corrected["local_date"] == corrected["local_date"].min()
        self.assertTrue(np.allclose(corrected.loc[first_day, "abs_error"], frozen.loc[first_day, "abs_error"]))


@unittest.skipUnless(C.MODEL_READY.exists(), "modelling table not built (it needs the ENTSO-E files; see data/README.md)")
class TestThresholds(unittest.TestCase):
    def test_only_pre_test_days_are_used(self):
        limits = S.thresholds()
        table = pd.read_csv(C.MODEL_READY, low_memory=False)
        pre = table[pd.to_datetime(table["local_date"]) < pd.Timestamp(C.TEST_START)]
        self.assertEqual(limits["n_pretest_days"], 713)
        self.assertAlmostEqual(limits["demand_q90"], pre[C.TARGET].quantile(0.90))
        self.assertNotAlmostEqual(limits["demand_q90"], table[C.TARGET].quantile(0.90), places=1)

    def test_order(self):
        limits = S.thresholds()
        self.assertLess(limits["demand_q33"], limits["demand_q67"])
        self.assertLess(limits["demand_q67"], limits["demand_q90"])
        self.assertLess(limits["temperature_q33"], limits["temperature_q67"])


class TestGroupTable(unittest.TestCase):
    def _frame(self):
        rows = []
        for day in pd.date_range("2022-01-03", periods=28).strftime("%Y-%m-%d"):
            for hour in range(24):
                group = "a" if hour < 12 else "b"
                e = 10.0 if group == "a" else -30.0
                rows.append(dict(local_date=day, hour=hour, grp=group, signed_error=e, abs_error=abs(e), squared_error=e**2, under=float(e < 0), forecast=100.0 + e, **{C.TARGET: 100.0}))
        return pd.DataFrame(rows)

    def test_scores(self):
        t = S.group_table(self._frame(), "grp", ["a", "b"], reps=200, reference="a").set_index("level")
        self.assertAlmostEqual(t.loc["a", "mae_mw"], 10.0)
        self.assertAlmostEqual(t.loc["b", "mae_mw"], 30.0)
        self.assertAlmostEqual(t.loc["a", "bias_mw"], 10.0)
        self.assertAlmostEqual(t.loc["b", "bias_mw"], -30.0)
        self.assertAlmostEqual(t.loc["b", "rmse_mw"], 30.0)
        self.assertAlmostEqual(t.loc["b", "gap_to_reference_mw"], 20.0)
        self.assertEqual(t.loc["a", "n_days"], 28)
        self.assertEqual(t.loc["a", "n_hours"], 28 * 12)

    def test_interval_contains_constant_value(self):
        t = S.group_table(self._frame(), "grp", ["a", "b"], reps=200).set_index("level")
        self.assertAlmostEqual(t.loc["b", "mae_lo"], 30.0)
        self.assertAlmostEqual(t.loc["b", "mae_hi"], 30.0)

    def test_effect_size_sign(self):
        frame = self._frame()
        mask = frame["grp"] == "b"
        frame.loc[mask, "abs_error"] = frame.loc[mask, "abs_error"] + np.random.default_rng(1).normal(0, 3, mask.sum())
        self.assertGreater(S.effect_size(frame, "grp", "b", "a"), 0)


class TestBlockIndices(unittest.TestCase):
    def test_shape_and_range(self):
        idx = S.block_indices(100, 7, 50, np.random.default_rng(0))
        self.assertEqual(idx.shape, (50, 100))
        self.assertGreaterEqual(idx.min(), 0)
        self.assertLess(idx.max(), 100)

    def test_blocks_are_consecutive_and_wrap(self):
        idx = S.block_indices(20, 5, 10, np.random.default_rng(1))
        for row in idx:
            for start in range(0, 20, 5):
                block = row[start:start + 5]
                self.assertTrue(np.all(np.diff(block) % 20 == 1))


class TestCalendarGroups(unittest.TestCase):
    def test_labels(self):
        dates = pd.Series(["2022-04-27", "2022-04-26", "2022-04-28", "2022-04-30", "2022-05-01", "2022-05-03"])
        out = S.calendar_groups(dates).set_index("local_date")["day_type"]
        self.assertEqual(out["2022-04-27"], "public holiday")
        self.assertEqual(out["2022-04-26"], "day next to a holiday")
        self.assertEqual(out["2022-04-28"], "day next to a holiday")
        self.assertEqual(out["2022-04-30"], "Saturday")
        self.assertEqual(out["2022-05-01"], "Sunday")
        self.assertEqual(out["2022-05-03"], "working day")

    def test_held_out_holidays_are_listed(self):
        table = S.holiday_table()
        for day in ("2022-12-26", "2023-04-10", "2023-04-27", "2023-05-18", "2023-05-29"):
            self.assertIn(day, set(table["date"]))


if __name__ == "__main__":
    unittest.main()
