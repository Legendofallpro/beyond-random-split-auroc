import unittest

import numpy as np

from tools.physics_evaluate import decision, features, fit_logreg, logmag


class EvaluateTests(unittest.TestCase):
    def test_logmag_is_scale_invariant(self):
        rng = np.random.default_rng(0)
        z = rng.normal(size=(2, 8, 8)) + 1j * rng.normal(size=(2, 8, 8))
        np.testing.assert_allclose(logmag(z), logmag(1e5 * z), atol=1e-5)

    def test_features_shape_and_rotation_tolerance(self):
        rng = np.random.default_rng(1)
        L = rng.normal(size=(3, 40, 40)).astype(np.float32)
        F = features(L)
        self.assertEqual(F.shape[0], 3)
        Fr = features(np.rot90(L, axes=(1, 2)).copy())
        np.testing.assert_allclose(F[:, :16], Fr[:, :16])          # histograms identical
        np.testing.assert_allclose(F[:, 16:22], Fr[:, 16:22])       # quantiles identical

    def test_logreg_separates_easy_data(self):
        rng = np.random.default_rng(2)
        X = np.r_[rng.normal(0, 1, (100, 3)), rng.normal(3, 1, (100, 3))]; y = np.r_[np.zeros(100), np.ones(100)]
        from tools.uclm_baseline import auroc
        self.assertGreater(auroc(fit_logreg(X, y)(X), y), 0.95)

    def test_decision_rules(self):
        self.assertEqual(decision(0.95, 0.5), "physically_promising")
        self.assertEqual(decision(0.8, 0.5), "uncertain")
        self.assertEqual(decision(0.6, 0.5), "not_supported")
        self.assertEqual(decision(0.95, 0.7), "FLAGGED_LEAKAGE")
