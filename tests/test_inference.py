"""Tests for the paired inference helpers."""
import unittest

import numpy as np

from src.inference import corrected_t_test, dm_test, holm_adjust, moving_block_ci


class TestInference(unittest.TestCase):
    def test_block_bootstrap_centres_on_mean_and_is_reproducible(self):
        rng = np.random.default_rng(0)
        v = rng.normal(5, 1, 400)
        a = moving_block_ci({"x": v}, block=7, reps=800, seed=1)
        b = moving_block_ci({"x": v}, block=7, reps=800, seed=1)
        self.assertEqual(a, b)
        self.assertLess(a[1], 5.2)
        self.assertGreater(a[2], 4.8)
        self.assertAlmostEqual(a[0], v.mean(), places=8)

    def test_dm_detects_clear_difference_and_not_noise(self):
        rng = np.random.default_rng(2)
        self.assertLess(dm_test(rng.normal(30, 20, 300))[1], 1e-3)
        self.assertGreater(dm_test(rng.normal(0, 20, 300))[1], 0.05)

    def test_corrected_t_formula_matches_lecture(self):
        d = np.array([1.0, 2.0, 3.0, 4.0])
        t, _ = corrected_t_test(d, np.array([100, 100, 100, 100]), np.array([25, 25, 25, 25]))
        expected = d.mean() / np.sqrt(d.var(ddof=1) * (1 / 4 + 0.25))
        self.assertAlmostEqual(t, expected)

    def test_holm(self):
        p = [0.01, 0.04, 0.03]
        out = holm_adjust(p)
        self.assertAlmostEqual(out[0], 0.03)
        self.assertAlmostEqual(out[2], 0.06)
        self.assertAlmostEqual(out[1], 0.06)


if __name__ == "__main__":
    unittest.main()
