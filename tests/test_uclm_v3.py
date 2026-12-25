"""Unit tests for UCLM Thermal v3 (research/preregistration_uclm_v3.md)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import uclm_v3_detector as u3
from tools import verify_uclm_v3 as v3


class TestUclmV3(unittest.TestCase):
    def test_munoz_random_split_stratified_and_every_5th(self):
        y = np.array(([1] * 50 + [0] * 50) * 5, dtype=np.int8)
        fidx = np.tile(np.arange(50), 10)
        sp = u3.make_munoz_random_split(y, fidx, seed=2026)
        used = sp != "unused"
        self.assertTrue(np.all((fidx[used] % 5) == 0))
        self.assertEqual(int(used.sum()), 100)
        self.assertEqual(int((sp == "train").sum()), 60)
        self.assertEqual(int((sp == "val").sum()), 10)
        self.assertEqual(int((sp == "test").sum()), 30)

    def test_masking_controls_shapes_and_non_overlap(self):
        rng = np.random.default_rng(3)
        x = rng.integers(0, 255, size=(6, u3.H, u3.W, 3), dtype=np.uint8)
        y = np.array([1, 1, 0, 0, 1, 0], dtype=np.int8)
        pbox = np.tile(np.array([30, 30, 160, 230], dtype=np.float32), (6, 1))
        gbox = np.tile(np.array([70, 90, 95, 130], dtype=np.float32), (6, 1))
        gbox[y == 0] = -1.0
        gidx, d3, d3c, d4, ok = u3.make_masked_controls(x, y, pbox, gbox, seed=2026)
        self.assertEqual(list(gidx), [0, 1, 4])
        self.assertEqual(d3.shape, (3, u3.H, u3.W, 3))
        self.assertTrue(ok.all())
        # D3 modifies gun region; D4 preserves gun region exactly
        gx0, gy0, gx1, gy1 = u3.expand_box(gbox[0], 0.20)
        np.testing.assert_array_equal(d4[0, gy0:gy1, gx0:gx1], x[0, gy0:gy1, gx0:gx1])

    def test_collect_training_items_edge_person_box(self):
        rng = np.random.default_rng(7)
        # Edge-touching person box where hx0 > W - P/4 must not crash rng.uniform
        pbox = np.array([[u3.W - 5.0, u3.H - 5.0, float(u3.W), float(u3.H)]], dtype=np.float32)
        pos, bg = u3.collect_training_items([0], pbox, [[]], rng)
        self.assertEqual(len(pos), 0)
        self.assertGreaterEqual(len(bg), 1)

    def test_verifier_matches_driver_exact(self):
        rng = np.random.default_rng(19)
        n_va, n_te = 40, 80
        y_va = np.array([1] * 20 + [0] * 20, dtype=np.int8)
        y_te = np.array([1] * 40 + [0] * 40, dtype=np.int8)
        sv = rng.normal(size=n_va) + 2.0 * y_va
        st = rng.normal(size=n_te) + 2.0 * y_te
        cy, cx = u3.window_grid_centers(u3.STRIDE_TEST)
        argmax_idx = rng.integers(0, len(cy), size=n_te).astype(np.int32)
        pbox = np.tile(np.array([20, 20, 170, 240], dtype=np.float32), (n_te, 1))
        gbox = np.tile(np.array([60, 80, 120, 150], dtype=np.float32), (n_te, 1))
        gbox[y_te == 0] = -1.0
        gun_idx = np.flatnonzero(y_te == 1)
        s_d3 = rng.normal(size=len(gun_idx)) - 1.5
        s_d3c = st[gun_idx] - 0.1
        s_d4 = rng.normal(size=len(gun_idx)) + 1.5
        rec = np.array([f"rec_{i // 10}" for i in range(n_te)])

        summ = u3.summarize_regime(sv, st, argmax_idx, s_d3, s_d3c, s_d4, gun_idx, y_va, y_te, rec, pbox, gbox, cluster_ci=False)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "scores_test.npz"
            np.savez(p, sv=sv, st=st, argmax_idx=argmax_idx, s_d3=s_d3, s_d3c=s_d3c, s_d4=s_d4,
                     gun_idx=gun_idx, y_va=y_va, y_te=y_te, rec_te=rec, pbox_te=pbox, gbox_te=gbox)
            mine = v3.recompute_from_npz(p)
        for k, v in mine.items():
            if isinstance(v, bool):
                self.assertEqual(summ[k], v, k)
            else:
                self.assertAlmostEqual(summ[k], v, delta=1e-12, msg=k)


if __name__ == "__main__":
    unittest.main()
