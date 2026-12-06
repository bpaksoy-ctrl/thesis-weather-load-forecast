"""Offline tests for verification/reproduce_harmonie_sample.py. The network and GRIB parts need the KNMI archive and cannot run here."""
import importlib.util
import unittest
from pathlib import Path

import pandas as pd

PATH = Path(__file__).resolve().parents[1] / "verification" / "reproduce_harmonie_sample.py"
spec = importlib.util.spec_from_file_location("reproduce_harmonie_sample", PATH)
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def fake_parsed(date, offset_run="20201001", data_time=600):
    """Values follow the extraction's arithmetic: temperature in K, humidity as a fraction, radiation accumulated."""
    _, _, leads = R.target_hours(date)
    parsed = {}
    for lead in sorted(set(leads + [h + 1 for h in leads])):
        parsed[lead] = {
            "temperature": {"value": 283.15 + lead / 100, "data_date": int(offset_run), "data_time": data_time, "step": str(lead)},
            "humidity": {"value": 0.5 + lead / 1000, "data_date": int(offset_run), "data_time": data_time, "step": str(lead)},
            "radiation": {"value": 1000.0 * lead, "data_date": int(offset_run), "data_time": data_time, "step": f"0-{lead}"},
        }
    return parsed


class TestNamesAndLeads(unittest.TestCase):
    def test_summer_day_has_leads_16_to_39(self):
        self.assertEqual(R.target_hours("2020-10-02")[2], list(range(16, 40)))

    def test_winter_day_has_leads_17_to_40(self):
        self.assertEqual(R.target_hours("2021-01-15")[2], list(range(17, 41)))

    def test_clock_change_day_is_skipped(self):
        self.assertIsNone(R.target_hours("2020-10-25"))
        self.assertIsNone(R.target_hours("2021-03-28"))

    def test_names_follow_the_notebook(self):
        self.assertEqual(R.archive_name("2020-10-02"), "HA43_P1_2020100106.zip")
        self.assertEqual(R.member_name("2020-10-02", 16), "HA43_N20_202010010600_01600_GB")


class TestHeaders(unittest.TestCase):
    def test_correct_headers_pass(self):
        self.assertEqual(R.check_headers("2020-10-02", fake_parsed("2020-10-02")), [])

    def test_wrong_run_time_is_reported(self):
        self.assertTrue(R.check_headers("2020-10-02", fake_parsed("2020-10-02", data_time=1200)))

    def test_wrong_run_date_is_reported(self):
        self.assertTrue(R.check_headers("2020-10-02", fake_parsed("2020-10-02", offset_run="20200930")))


class TestRebuildAndCompare(unittest.TestCase):
    def _csv(self):
        rebuilt = R.rebuild_day("2020-10-02", fake_parsed("2020-10-02"))
        return rebuilt.copy()

    def test_arithmetic(self):
        rebuilt = R.rebuild_day("2020-10-02", fake_parsed("2020-10-02"))
        first = rebuilt.iloc[0]
        self.assertAlmostEqual(first["temperature_fcst_c"], 10.16)
        self.assertAlmostEqual(first["relative_humidity_fcst_pct"], 51.6)
        self.assertAlmostEqual(first["solar_radiation_fcst_j_m2"], 1000.0)
        self.assertEqual(first["target_time_utc"], pd.Timestamp("2020-10-01 22:00:00", tz="UTC"))

    def test_identical_values_pass(self):
        rebuilt = R.rebuild_day("2020-10-02", fake_parsed("2020-10-02"))
        self.assertTrue(R.compare_day(self._csv(), rebuilt)["pass"].all())

    def test_changed_value_fails(self):
        changed = self._csv()
        changed.loc[3, "temperature_fcst_c"] += 0.01
        result = R.compare_day(changed, R.rebuild_day("2020-10-02", fake_parsed("2020-10-02")))
        self.assertEqual(int((~result["pass"]).sum()), 1)

    def test_sample_is_reproducible_and_within_the_file(self):
        frame = pd.DataFrame({"local_date": ["2020-10-02", "2020-10-03", "2020-10-04", "2020-10-05"]})
        a = R.sample_days(frame, 2, 1)
        self.assertEqual(a, R.sample_days(frame, 2, 1))
        self.assertTrue(set(a) <= set(frame["local_date"]))


if __name__ == "__main__":
    unittest.main()
