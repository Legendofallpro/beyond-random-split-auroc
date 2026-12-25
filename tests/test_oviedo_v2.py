"""Unit tests for Oviedo v2 completeness controls (research/preregistration_oviedo_v2.md)."""
import unittest
import numpy as np

from tools import oviedo_v2_controls as ov2
from tools import verify_oviedo_v2 as v2


class TestOviedoV2(unittest.TestCase):
    def test_stratified_random_folds_balanced(self):
        y = np.repeat(np.arange(6), 100)
        f = ov2.make_stratified_random_folds(y, seed=2026, n_folds=5)
        for c in range(6):
            counts = np.bincount(f[y == c], minlength=5)
            np.testing.assert_array_equal(counts, [20, 20, 20, 20, 20])

    def test_fit_m0_binary_separates_synthetic(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(200, 10)).astype(np.float32)
        y = np.array([1] * 100 + [0] * 100)
        X[:100, 0] += 3.0
        p = ov2.fit_m0_binary(X, y, [X])[0]
        self.assertGreater(v2.auc(p, y), 0.98)

    def test_verifier_thr90_matches_oviedo(self):
        from tools import oviedo_benchmark as ov
        rng = np.random.default_rng(9)
        s = rng.normal(size=200)
        y = (rng.random(200) < 0.6)
        self.assertAlmostEqual(v2.thr90(s, y), ov.threshold_at_sensitivity(s, y), delta=1e-12)


if __name__ == "__main__":
    unittest.main()
