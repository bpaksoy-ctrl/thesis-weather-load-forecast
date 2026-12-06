"""Checks for P12 (test on January to June 2026) and the run-availability script."""
import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "new_test_2026"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestPlan(unittest.TestCase):
    def test_plan_and_amendment_unchanged(self):
        from src.new_test_2026 import check_plan
        manifest = check_plan()
        self.assertLess(manifest["recorded_utc"], manifest["amendment1_recorded_utc"])

    def test_plan_recorded_before_any_score(self):
        manifest = json.loads((OUT / "plan_manifest.json").read_text())
        for f in OUT.glob("predictions_*.csv"):
            stamp = pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC")
            self.assertGreater(stamp, pd.Timestamp(manifest["amendment1_recorded_utc"]))


class TestExtraction(unittest.TestCase):
    def test_leads_of_a_winter_and_a_summer_day(self):
        ext = _load_script("extract_harmonie_operational_2026")
        origin, local, utc, leads = ext.target_hours("2026-01-09")
        self.assertEqual(str(origin), "2026-01-08 06:00:00+00:00")
        self.assertEqual((leads[0], leads[-1]), (17, 40))
        origin, local, utc, leads = ext.target_hours("2026-06-30")
        self.assertEqual((leads[0], leads[-1]), (16, 39))
        self.assertIsNone(ext.target_hours("2026-03-29"))


class TestAvailability(unittest.TestCase):
    def test_gate_closure_in_summer_and_winter(self):
        from src import availability as mod
        files = pd.DataFrame({"filename": ["a", "b", "c"], "run_utc": ["2026-01-08T06:00:00+00:00", "2026-07-01T06:00:00+00:00", "2026-07-02T06:00:00+00:00"],
                              "run_hour": [6, 6, 6], "created_utc": ["2026-01-08T10:59:00+00:00", "2026-07-01T09:59:00+00:00", "2026-07-02T10:01:00+00:00"],
                              "delay_min": [299, 239, 241], "size_mb": [1, 1, 1]})
        r6, summary = mod.summarise(files)
        self.assertEqual(r6["before_gate_closure"].tolist(), [True, True, False])
        self.assertEqual(summary["winter time"]["before_tso_deadline"], 0)


@unittest.skipUnless((C.OUTPUT / "data" / "model_ready_2026.csv").exists(), "2026 table not built")
class TestTable2026(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.new_test_2026 import load_table_2026
        cls.df = load_table_2026()

    def test_complete_days_and_origin(self):
        df = self.df
        self.assertTrue((df.groupby("local_date").size() == 24).all())
        origin = pd.to_datetime(df["forecast_origin_utc"], utc=True)
        self.assertTrue((origin.dt.hour == 6).all())
        target = pd.to_datetime(df["target_time_utc"], utc=True)
        self.assertTrue(((target - origin) / pd.Timedelta(hours=1)).between(16, 41).all())

    def test_inputs_known_at_the_origin(self):
        from src.new_test_2026 import read_load
        df, load = self.df.sample(200, random_state=1), read_load()
        for _, row in df.iterrows():
            origin = pd.Timestamp(row["forecast_origin_utc"])
            for days in (2, 7, 14):
                local = pd.Timestamp(row["local_date"]) - pd.Timedelta(days=days) + pd.Timedelta(hours=int(row["hour"]))
                stamp = local.tz_localize(C.TZ).tz_convert("UTC")
                self.assertLess(stamp + pd.Timedelta(hours=1), origin + pd.Timedelta(hours=1e-9))
                self.assertAlmostEqual(row[f"demand_lag_{days}d"], load[stamp], places=3)
            last = pd.Timestamp(row["local_date"], tz="UTC") - pd.Timedelta(days=1) + pd.Timedelta(hours=4)
            self.assertAlmostEqual(row["recent_load_last_mw"], load[last], places=3)
            self.assertLessEqual(last + pd.Timedelta(hours=2), origin)


@unittest.skipUnless((C.OUTPUT / "data" / "model_ready_2026.csv").exists(), "2026 table not built")
class TestSarimax2026(unittest.TestCase):
    def test_forecast_ignores_data_after_the_origin(self):
        from src.new_test_2026 import grid_2026
        from src.sarima_setup import day_targets
        from src.sarimax_css import SarimaOrder, SarimaxCSS
        grid, y, series, history = grid_2026()
        order = SarimaOrder(p=1, d=0, q=1, P24=0, D24=1, Q24=1, P168=0, D168=1, Q168=1)
        model = SarimaxCSS(order, burn=400).fit(y[:6000])
        origins, targets = day_targets(grid, ["2026-03-10"])
        a = model.forecast_rolling(y, None, origins, targets)[0]
        y2 = y.copy()
        y2[origins[0] + 1:] += 500.0
        b = model.forecast_rolling(y2, None, origins, targets)[0]
        np.testing.assert_allclose(a, b, atol=1e-8)
        self.assertTrue(history[: np.flatnonzero(~history)[0]].all())


if __name__ == "__main__":
    unittest.main()
