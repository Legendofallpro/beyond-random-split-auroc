"""Unit tests for THz Liang v5 controls (research/preregistration_thz_liang_v5.md)."""
import unittest
import numpy as np

from tools import thz_v5_controls as tv5


class TestThzV5Controls(unittest.TestCase):
    def test_acquisition_random_folds_keep_views_together(self):
        recs = []
        for m in ("M1", "M2", "F1", "F2"):
            for ts in range(15):
                ex = "P" if ts < 10 else "N"
                items = [{"item": "GA"}] if ts < 5 else ([{"item": "CP"}] if ts < 10 else [])
                for view in ("front", "back"):
                    recs.append({"model": m, "timestamp": f"{ts:04d}", "view": view, "exists_flag": ex, "items": items})
        info = [{"any": bool(r["items"])} for r in recs]
        f = tv5.build_acquisition_random_folds(recs, info, seed=2026, n_folds=5)
        self.assertEqual(len(f), len(recs))
        # Front and back of every acquisition must share the exact same fold
        for i in range(0, len(recs), 2):
            self.assertEqual(f[i], f[i + 1])
        # All 5 folds populated
        self.assertEqual(set(f.tolist()), {0, 1, 2, 3, 4})

    def test_apply_s1_img_respects_pad(self):
        a = np.zeros((100, 100), dtype=np.float32)
        b = np.ones((100, 100), dtype=np.float32)
        im4 = tv5.apply_s1_img(a, b, [(40, 40, 50, 50)], pad=4)
        im12 = tv5.apply_s1_img(a, b, [(40, 40, 50, 50)], pad=12)
        self.assertEqual(int(im4.sum()), 18 * 18)
        self.assertEqual(int(im12.sum()), 34 * 34)

    def test_batched_window_scoring_matches_v2(self):
        import torch
        from tools import thz_patch_detector as pdet
        torch.manual_seed(0)
        net = pdet.make_net(torch)
        rng = np.random.default_rng(1)
        imgs = rng.random((2, pdet.H2, pdet.W2)).astype(np.float32)
        recs = [{"objects": [{"name": "HUMAN", "box": (40, 80, 290, 800)}]} for _ in range(2)]
        ref = pdet.score_images(net, torch, imgs, recs, [0, 1], stride=16)
        wins = tv5.score_window_probs_mps(net, torch, imgs, recs, [0, 1], stride=16, dev="cpu")
        got = np.stack([w.max(axis=0) for w in wins])
        np.testing.assert_allclose(got, ref, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
