"""Checks on the audit of the 1 April 2023 change. Skipped when raw data or cached external data are absent."""
import unittest

import pandas as pd

from src import config as C


def available() -> bool:
    return (C.RAW / "01_ENTSOE_Origineel").exists() and (C.EXTERNAL / "cbs_84575NED_monthly.json").exists()


@unittest.skipUnless(available(), "raw ENTSO-E files or cached CBS data not available")
class TestBreakInvestigation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.break_investigation import reconcile_with_cbs
        from src.build_dataset import read_entsoe_nl
        cls.load = read_entsoe_nl()
        cls.table, cls.model = reconcile_with_cbs(cls.load)

    def test_coverage_jumps_at_the_change(self):
        march, april = self.table.loc["2023-03", "coverage_ratio"], self.table.loc["2023-04", "coverage_ratio"]
        self.assertLess(march, 0.90)
        self.assertGreater(april, 0.98)

    def test_cbs_supply_does_not_jump(self):
        march, april = self.table.loc["2023-03", "cbs_supply_gwh"], self.table.loc["2023-04", "cbs_supply_gwh"]
        self.assertLess(abs(april / march - 1), 0.15)

    def test_step_at_local_midnight(self):
        local = self.load.tz_convert(C.TZ)
        one_week = local.shift(24 * 7)
        difference = local - one_week
        before = difference.loc["2023-03-31 23:00":"2023-03-31 23:00"].iloc[0]
        after = difference.loc["2023-04-01 00:00":"2023-04-01 00:00"].iloc[0]
        self.assertGreater(after - before, 500)


@unittest.skipUnless(available() and C.MODEL_READY.exists(), "raw ENTSO-E files, cached CBS data or the modelling table not available")
class TestRefitWindow(unittest.TestCase):
    def test_training_window_avoids_old_definition_lags(self):
        from src.post_break_refit import TRAIN_START, MONTHS
        df = pd.read_csv(C.MODEL_READY, usecols=["local_date"]).drop_duplicates()
        start = pd.Timestamp(TRAIN_START)
        self.assertEqual(start - pd.Timedelta(days=14), pd.Timestamp("2023-04-01"))
        for month in MONTHS:
            self.assertTrue(df["local_date"].str.startswith(month).any())
            self.assertGreater(pd.Period(month, "M").start_time, start)


if __name__ == "__main__":
    unittest.main()
