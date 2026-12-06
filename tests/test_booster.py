"""Tests for the histogram boosting replica used when the xgboost package is unavailable."""
import unittest

import numpy as np

from src.hist_booster import HistBooster


def toy(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = 3 * (X[:, 0] > 0.2) + 2 * X[:, 1] * (X[:, 2] > 0) + np.sin(X[:, 3]) + rng.normal(scale=0.2, size=n)
    return X, y


class TestBooster(unittest.TestCase):
    def test_deterministic_given_seed(self):
        X, y = toy()
        a = HistBooster(n_estimators=40, random_state=7).fit(X, y).predict(X)
        b = HistBooster(n_estimators=40, random_state=7).fit(X, y).predict(X)
        np.testing.assert_array_equal(a, b)

    def test_different_seeds_change_predictions_with_subsampling(self):
        X, y = toy()
        a = HistBooster(n_estimators=40, random_state=1).fit(X, y).predict(X)
        b = HistBooster(n_estimators=40, random_state=2).fit(X, y).predict(X)
        self.assertGreater(np.mean(np.abs(a - b)), 1e-3)

    def test_learns_nonlinearity(self):
        X, y = toy()
        model = HistBooster(n_estimators=250, max_depth=3, learning_rate=0.1, subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0, min_child_weight=5).fit(X, y)
        self.assertLess(np.mean((model.predict(X) - y) ** 2), 0.2 * np.var(y))

    def test_leaf_weight_matches_formula_for_stump(self):
        # One tree, one split: leaf value must be -eta * G / (H + lambda), with G the sum of (pred-y) in the leaf.
        X = np.r_[np.zeros(50), np.ones(50)].reshape(-1, 1)
        y = np.r_[np.full(50, 1.0), np.full(50, 5.0)]
        m = HistBooster(n_estimators=1, max_depth=1, learning_rate=1.0, subsample=1.0, colsample_bytree=1.0, reg_lambda=10.0, min_child_weight=1).fit(X, y)
        base = y.mean()
        pred_left = base - (50 * (base - 1.0)) / (50 + 10.0)
        pred_right = base - (50 * (base - 5.0)) / (50 + 10.0)
        p = m.predict(np.array([[0.0], [1.0]]))
        self.assertAlmostEqual(p[0], pred_left, places=8)
        self.assertAlmostEqual(p[1], pred_right, places=8)

    def test_min_child_weight_blocks_small_leaves(self):
        X = np.arange(30, dtype=float).reshape(-1, 1)
        y = (X[:, 0] > 27).astype(float) * 100
        m = HistBooster(n_estimators=1, max_depth=1, learning_rate=1.0, subsample=1.0, colsample_bytree=1.0, reg_lambda=0.0, min_child_weight=10).fit(X, y)
        pred = m.predict(X)
        self.assertLess(pred.max() - pred.min(), 100 * 0.9)   # the 2-row leaf the signal asks for is not allowed


if __name__ == "__main__":
    unittest.main()
