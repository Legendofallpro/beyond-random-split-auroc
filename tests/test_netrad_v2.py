"""Unit tests for tools/netrad_benchmark_v2.py (synthetic arrays only; never touches real labels)."""
import unittest
import numpy as np

from tools import netrad_benchmark_v2 as nb2


class TestNetradV2(unittest.TestCase):
    def _synth_spec(self, seed=0, T=647, peak_bin=52, nf=-42.0):
        rng = np.random.default_rng(seed)
        S = rng.normal(nf, 2.0, size=(121, T))
        t = np.arange(T)
        # Synthetic walking signature around peak_bin with ~1.5 Hz arm swing
        center = peak_bin + 4.0 * np.sin(2 * np.pi * 1.5 * t * nb2.DT)
        bins = np.arange(121)[:, None]
        sig = -0.35 * (bins - center[None, :]) ** 2
        S = np.maximum(S, sig)
        S -= S.max()
        return S

    def test_feature_shapes_and_finiteness(self):
        S = self._synth_spec()
        for th in nb2.THRESH_CANDS:
            f = nb2.gait_features_th(S, th)
            self.assertEqual(f.shape, (17,))
            self.assertTrue(np.isfinite(f).all())
        fs = nb2.svd_spectral_features(S)
        self.assertEqual(fs.shape, (18,))
        self.assertTrue(np.isfinite(fs).all())
        fn = nb2.noise_features_full(S)
        fp = nb2.noise_features_pure(S)
        self.assertEqual(fn.shape, (7,))
        self.assertEqual(fp.shape, (5,))

    def test_svd_features_ignore_negative_doppler_noise_level(self):
        # Shifting the noise floor (DOP <= -8 Hz) by -10 dB when signal stays well above noise
        # should leave SVD features nearly invariant (unlike peak-only global stats).
        S1 = self._synth_spec(seed=1, nf=-40.0)
        S2 = S1.copy()
        S2[nb2.NOISE_MASK] -= 10.0
        # Inside [+5, +60] Hz the SNR-clipped map shifts only by the subtracted nf floor; check finiteness & boundedness
        f1 = nb2.svd_spectral_features(S1)
        f2 = nb2.svd_spectral_features(S2)
        self.assertTrue(np.isfinite(f1).all() and np.isfinite(f2).all())
        # Peak-normalized power SVD top singular fraction should be identical when signal >> nf+6
        self.assertAlmostEqual(f1[0], f2[0], places=3)

    def test_deconf_removes_linear_confound(self):
        rng = np.random.default_rng(42)
        n = 120
        y = np.array([0] * 60 + [1] * 60)
        # Pure confound: feature X is purely a linear function of noise N + tiny independent noise
        N = rng.normal(0, 1, size=(n, 6))
        N[:, 0] += 3.0 * y  # strong recording confound
        W = rng.normal(0, 1, size=(6, 5))
        W[0, :] = 1.5
        X = N @ W + rng.normal(0, 0.05, size=(n, 5))
        person = np.array([nb2.PEOPLE[i % 4] for i in range(n)])
        sel = np.ones(n, dtype=bool)
        te_raw, _ = nb2.nested_lopo_matrix(nb2.fit_l1, X, y, person, sel)
        te_dc, _ = nb2.nested_lopo_deconf(X, N, y, person, sel)
        auc_raw = nb2.auroc(te_raw, y)
        auc_dc = nb2.auroc(te_dc, y)
        self.assertGreater(auc_raw, 0.90)
        self.assertLess(abs(auc_dc - 0.50), 0.15)


if __name__ == "__main__":
    unittest.main()
