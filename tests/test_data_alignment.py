"""Data-integrity tests on the corrected modelling table (time base, lags, feature windows, sample design)."""
import unittest

import numpy as np
import pandas as pd

from src import config as C
from src.build_dataset import read_entsoe_nl, read_knmi, local_clock_lookup
from src import data_utils as D


class TestAlignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (C.RAW / "01_ENTSOE_Origineel").exists():
            raise unittest.SkipTest("Raw data not found: set THESIS_RAW to the unzipped source-data folder to run the alignment tests.")
        if not C.MODEL_READY.exists():
            raise unittest.SkipTest("Modelling table not built: run the pipeline and set THESIS_OUTPUT to its output folder.")
        cls.df = D.load_model_ready()
        cls.load = read_entsoe_nl()
        cls.knmi = read_knmi()
        cls.utc = pd.to_datetime(cls.df["target_time_utc"], utc=True)

    def test_demand_equals_entsoe_value_at_true_utc(self):
        values = self.load.reindex(pd.DatetimeIndex(self.utc)).to_numpy()
        self.assertTrue(np.allclose(self.df[C.TARGET].to_numpy(), values, atol=1e-3))

    def test_hour_is_true_local_hour(self):
        local = self.utc.dt.tz_convert(C.TZ)
        self.assertTrue((local.dt.hour.to_numpy() == self.df["hour"].to_numpy()).all())
        self.assertTrue((local.dt.strftime("%Y-%m-%d").to_numpy() == self.df["local_date"].to_numpy()).all())

    def test_lags_are_same_local_clock_hour(self):
        lookup = local_clock_lookup(self.load)
        dates = pd.to_datetime(self.df["local_date"])
        for days in C.LAG_DAYS:
            keys = list(zip((dates - pd.Timedelta(days=days)).dt.strftime("%Y-%m-%d"), self.df["hour"]))
            expected = lookup.reindex(keys).to_numpy()
            self.assertTrue(np.allclose(self.df[f"demand_lag_{days}d"].to_numpy(), expected, atol=1e-3), f"lag {days}")

    def test_lag_inputs_are_known_at_the_origin(self):
        origin = pd.to_datetime(self.df["forecast_origin_utc"], utc=True)
        dates = pd.to_datetime(self.df["local_date"])
        # The 2-day lag of hour h on date D is hour h of D-2: it ends no later than local midnight of D-1 -> always before D-1 06:00 UTC.
        lag_time = (dates - pd.Timedelta(days=2)).dt.tz_localize(C.TZ) + pd.to_timedelta(self.df["hour"] + 1, unit="h")
        self.assertTrue((lag_time.dt.tz_convert("UTC") <= origin).all())

    def test_one_origin_per_day_at_0600_utc_day_before(self):
        origin = pd.to_datetime(self.df["forecast_origin_utc"], utc=True)
        self.assertTrue((origin.dt.hour == C.ORIGIN_HOUR_UTC).all())
        self.assertTrue(((pd.to_datetime(self.df["local_date"]) - pd.Timedelta(days=1)).dt.date == origin.dt.date).all())
        self.assertEqual(self.df.groupby("local_date")["forecast_origin_utc"].nunique().max(), 1)
        self.assertTrue((self.utc > origin).all())

    def test_set_b_window_matches_protocol(self):
        sample = self.df.drop_duplicates("local_date").sample(120, random_state=3)
        for row in sample.itertuples():
            origin = pd.Timestamp(row.forecast_origin_utc)
            window = self.knmi["T_c"].loc[origin - pd.Timedelta(hours=24): origin - pd.Timedelta(hours=1)]
            self.assertEqual(len(window), 24)
            self.assertAlmostEqual(window.mean(), row.temperature_obs_prev24h_mean_c, places=5)

    def test_sample_design(self):
        self.assertEqual(self.df["local_date"].nunique(), C.N_DAYS)
        self.assertEqual(self.df[self.df["date"] < C.TEST_START]["local_date"].nunique(), C.N_PRETEST_DAYS)
        self.assertEqual(self.df[self.df["date"] >= C.TEST_START]["local_date"].nunique(), C.N_TEST_DAYS)
        for fold in C.FOLDS:
            tr, va = D.fold_frames(self.df, fold)
            self.assertLess(tr["date"].max(), va["date"].min())

    def test_no_forbidden_columns_in_any_information_set(self):
        for info in C.WEATHER:
            self.assertFalse(set(C.predictors(info)[0]) & C.FORBIDDEN_PREDICTORS)
            if info != "A":
                self.assertFalse(set(C.predictors(info, polynomial=True)[0]) & C.FORBIDDEN_PREDICTORS)

    def test_weather_inputs_are_complete(self):
        cols = sorted(set(sum(C.WEATHER.values(), [])))
        self.assertEqual(int(self.df[cols].isna().sum().sum()), 0)
        self.assertGreaterEqual(float(self.df["solar_radiation_fcst_j_m2"].min()), 0.0)


if __name__ == "__main__":
    unittest.main()
