"""Tests for the pre-specified selection rules and the held-out guard."""
import unittest

import pandas as pd

from src import config as C, data_utils as D
from src.run_validation import apply_selection_rule


class TestSelectionRule(unittest.TestCase):
    def test_lowest_mae_wins_when_clear(self):
        t = pd.DataFrame({"family": ["X", "X"], "config": ["a", "b"], "mean_fold_mae_mw": [500.0, 510.0], "mean_fold_rmse_mw": [800.0, 700.0], "sd_fold_mae_mw": [10.0, 5.0]})
        out = apply_selection_rule(t)
        self.assertEqual(out.loc[out["selected"], "config"].iloc[0], "a")

    def test_tie_within_one_mw_broken_by_rmse(self):
        t = pd.DataFrame({"family": ["X", "X"], "config": ["a", "b"], "mean_fold_mae_mw": [500.0, 500.5], "mean_fold_rmse_mw": [800.0, 700.0], "sd_fold_mae_mw": [10.0, 5.0]})
        out = apply_selection_rule(t)
        self.assertEqual(out.loc[out["selected"], "config"].iloc[0], "b")

    def test_one_winner_per_family(self):
        t = pd.DataFrame({"family": ["X", "X", "Y", "Y"], "config": ["a", "b", "c", "d"], "mean_fold_mae_mw": [500.0, 510.0, 300.0, 300.1], "mean_fold_rmse_mw": [800.0, 700.0, 500.0, 400.0], "sd_fold_mae_mw": [1.0, 1.0, 1.0, 1.0]})
        out = apply_selection_rule(t)
        self.assertEqual(int(out["selected"].sum()), 2)


class TestFoldIsolation(unittest.TestCase):
    @unittest.skipUnless(C.MODEL_READY.exists(), "modelling table not built (it needs the ENTSO-E files; see data/README.md)")
    def test_fold_windows_never_contain_held_out_days(self):
        df = D.load_model_ready()
        for fold in C.FOLDS:
            tr, va = D.fold_frames(df, fold)
            self.assertTrue((tr["date"] < C.TEST_START).all())
            self.assertTrue((va["date"] < C.TEST_START).all())
        tr, te = D.holdout_frames(df)
        self.assertTrue((tr["date"] < C.TEST_START).all())
        self.assertTrue((te["date"] >= C.TEST_START).all())

    def test_folds_are_expanding_and_non_overlapping(self):
        ends = [pd.Timestamp(f["train_end"]) for f in C.FOLDS]
        self.assertEqual(ends, sorted(ends))
        for a, b in zip(C.FOLDS, C.FOLDS[1:]):
            self.assertEqual(pd.Timestamp(a["valid_end"]) + pd.Timedelta(days=1), pd.Timestamp(b["valid_start"]))


if __name__ == "__main__":
    unittest.main()
