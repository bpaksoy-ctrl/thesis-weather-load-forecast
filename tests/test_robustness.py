"""Leakage and consistency checks for the post hoc robustness analyses P8 to P11 (src/robustness.py, src/robustness_anchor.py)."""
import json
import unittest

import numpy as np
import pandas as pd

from src import config as C
from src import robustness as R

CUT = pd.Timestamp("2022-02-09 04:00", tz="UTC")


def toy_load():
    index = pd.date_range("2022-01-01", "2022-03-01", freq="h", tz="UTC")
    return pd.Series(np.arange(len(index), dtype=float), index=index)


class TestRecentLoadFeatures(unittest.TestCase):
    def test_last_usable_hour_matches_sarimax_cut_off(self):
        self.assertEqual(R.last_usable_hour(["2022-02-10"])[0], CUT)

    def test_features_ignore_load_after_the_cut_off(self):
        load = toy_load()
        base = R.recent_load_features(["2022-02-10"], load)
        later = load.copy()
        later[later.index > CUT] += 1e6
        pd.testing.assert_frame_equal(base, R.recent_load_features(["2022-02-10"], later))
        at_cut = load.copy()
        at_cut[CUT] += 240.0
        changed = R.recent_load_features(["2022-02-10"], at_cut).iloc[0]
        self.assertEqual(changed["recent_load_last_mw"], base["recent_load_last_mw"].iloc[0] + 240.0)
        self.assertTrue(np.isclose(changed["recent_load_24h_mean_mw"], base["recent_load_24h_mean_mw"].iloc[0] + 10.0))

    def test_feature_values(self):
        load = toy_load()   # the value is the number of hours since the start
        row = R.recent_load_features(["2022-02-10"], load).iloc[0]
        last = (CUT - load.index[0]) / pd.Timedelta(hours=1)
        self.assertEqual(row["recent_load_last_mw"], last)
        self.assertEqual(row["recent_load_24h_mean_mw"], last - 11.5)
        self.assertEqual(row["recent_load_24h_change_mw"], 168.0)

    def test_plus_sets_add_only_the_recent_columns(self):
        for info in R.BASE_SETS:
            base, plus = R.predictors(info)[0], R.predictors(info + "+")[0]
            self.assertEqual(set(plus) - set(base), set(R.RECENT))
            self.assertFalse(set(plus) & C.FORBIDDEN_PREDICTORS)


@unittest.skipUnless((R.OUT / "heldout_reproduction_check.json").exists() and (R.OUT / "monthly_predictions.csv").exists(),
                     "robustness outputs not available")
class TestRobustnessOutputs(unittest.TestCase):
    def test_set_d_tuning_reproduces_the_protocol(self):
        frozen = json.loads((R.OUT / "frozen_robustness.json").read_text())
        self.assertTrue(all(frozen["check"].values()))
        self.assertFalse(frozen["held_out_year_used"])

    def test_heldout_pipeline_reproduces_stored_forecasts(self):
        check = json.loads((R.OUT / "heldout_reproduction_check.json").read_text())["max_abs_difference_mw"]
        self.assertTrue(all(v < 0.001 for v in check.values()), check)

    def test_first_monthly_refit_equals_the_one_time_refit(self):
        monthly = pd.read_csv(R.OUT / "monthly_predictions.csv")
        test = pd.read_csv(C.RESULTS / "test" / "test_predictions.csv")
        m, t = monthly[monthly["local_date"] < "2022-11-01"], test[test["local_date"] < "2022-11-01"]
        for col in ("Linear Regression D", "XGBoost D|seed42", "Random Forest D|seed42", "SARIMAX D"):
            self.assertLess(float(np.max(np.abs(m[col].to_numpy() - t[col].to_numpy()))), 0.001, col)

    def test_plan_unchanged_since_tuning(self):
        manifest = json.loads((R.OUT / "plan_manifest.json").read_text())
        self.assertEqual(manifest["plan_sha256"], R.sha256(R.PLAN))


if __name__ == "__main__":
    unittest.main()
