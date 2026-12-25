import unittest

import numpy as np

from tools import tsa_benchmark as t
from tools.uclm_baseline import auroc


def synthetic_groups(seed=0, n_groups=35):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 90, n_groups)
    return np.repeat(np.arange(n_groups) * 3 + 1, sizes), sizes


class FoldTests(unittest.TestCase):
    def test_deterministic_disjoint_and_covering(self):
        g, _ = synthetic_groups()
        f1, f2 = t.group_folds(g), t.group_folds(g.copy())
        np.testing.assert_array_equal(f1, f2)
        self.assertEqual(len(f1), len(g))
        self.assertEqual(set(f1), set(range(5)))
        for grp in np.unique(g):                       # a group lives in exactly one fold
            self.assertEqual(len(set(f1[g == grp])), 1)
        # shuffling the scan order does not change the group -> fold map
        perm = np.random.default_rng(1).permutation(len(g))
        fp = t.group_folds(g[perm])
        for grp in np.unique(g):
            self.assertEqual(f1[g == grp][0], fp[g[perm] == grp][0])

    def test_greedy_rule_and_tie_break(self):
        # sizes 5,5,3,3,1 : g1->f0 (5), g2->f1 (5), g3->f2 (3), g4->f3 (3), g5->f4 (1)
        g = np.repeat([1, 2, 3, 4, 5], [5, 5, 3, 3, 1])
        f = t.group_folds(g)
        self.assertEqual([int(f[g == x][0]) for x in (1, 2, 3, 4, 5)], [0, 1, 2, 3, 4])
        # sixth group (size 1, id 6) goes to the fold with fewest scans = fold 4 (1) ... ties -> lowest index
        g2 = np.repeat([1, 2, 3, 4, 5, 6], [5, 5, 3, 3, 1, 1])
        f2 = t.group_folds(g2)
        self.assertEqual(int(f2[g2 == 6][0]), 4)       # loads 5,5,3,3,1 -> min is fold 4
        # equal sizes are ordered by group id: id 2 before id 9
        g3 = np.repeat([9, 2], [4, 4])
        f3 = t.group_folds(g3)
        self.assertEqual((int(f3[g3 == 2][0]), int(f3[g3 == 9][0])), (0, 1))

    def test_validation_fold_and_train_disjoint(self):
        g, _ = synthetic_groups()
        f = t.group_folds(g)
        for k in range(5):
            tr, va, te = t.split_indices(f, k)
            self.assertTrue(np.all(f[te] == k))
            self.assertTrue(np.all(f[va] == (k + 1) % 5))
            self.assertTrue(np.all((f[tr] != k) & (f[tr] != (k + 1) % 5)))
            self.assertEqual(len(tr) + len(va) + len(te), len(f))
            self.assertEqual(len(set(tr) | set(va) | set(te)), len(f))
            self.assertEqual(len(set(g[tr]) & set(g[te])), 0)
            self.assertEqual(len(set(g[tr]) & set(g[va])), 0)
        _, va4, _ = t.split_indices(f, 4)
        self.assertTrue(np.all(f[va4] == 0))

    def test_random_folds_balanced_and_seeded(self):
        a, b = t.random_folds(103), t.random_folds(103)
        np.testing.assert_array_equal(a, b)
        self.assertLessEqual(np.ptp(np.bincount(a)), 1)
        self.assertFalse(np.array_equal(a, t.random_folds(103, seed=1)))


class PSetTests(unittest.TestCase):
    def test_p_set_excludes_no_threat_scans(self):
        Y = np.zeros((6, 17), np.int8)
        Y[1, 3] = 1; Y[4, [0, 16]] = 1
        np.testing.assert_array_equal(t.p_set(Y), [False, True, False, False, True, False])
        rng = np.random.default_rng(0)
        S = rng.random((6, 17))
        S[[0, 2, 3, 5]] = 99.0                          # huge scores on no-threat scans must not change P
        base = S.copy(); base[[0, 2, 3, 5]] = 0.0
        self.assertEqual(t.P_auroc(S, Y), t.P_auroc(base, Y))
        self.assertNotEqual(t.A_auroc(S, Y), t.A_auroc(base, Y))
        m = t.p_set(Y)
        self.assertEqual(t.P_auroc(S, Y), auroc(S[m].ravel(), Y[m].ravel()))

    def test_operating_point(self):
        pos = np.arange(1, 11) / 10.0                   # 0.1 .. 1.0
        thr = t.threshold_at_sensitivity(pos, 0.9)
        self.assertAlmostEqual(thr, 0.2)                # 9 of 10 positives >= 0.2
        self.assertGreaterEqual((pos >= thr).mean(), 0.9)
        self.assertLess((pos > thr).mean(), 0.9)
        Y = np.zeros((3, 17), np.int8); Y[0, 2] = 1
        S = np.zeros((3, 17)); S[0, 2] = 0.9; S[0, 5] = 0.8; S[1, 1] = 0.7      # scan 1,2 no-threat
        c = t.operating_counts(S, Y, 0.5)
        self.assertEqual((c["n_pos"], c["hit"], c["n_neg"], c["fa"]), (1, 1, 16, 1))
        self.assertEqual((c["n_nothreat_scans"], c["nothreat_any_alarm"]), (2, 1))


class TransformTests(unittest.TestCase):
    def test_bg_mask_keeps_exactly_top_bottom_10pct(self):
        m = t.edge_rows(100)
        self.assertEqual(int(m.sum()), 20)
        self.assertTrue(m[:10].all() and m[-10:].all() and not m[10:-10].any())
        m165 = t.edge_rows(165)
        self.assertEqual(int(m165.sum()), 32)           # 16 top + 16 bottom (10% of 165 truncated)
        self.assertTrue(m165[:16].all() and m165[-16:].all() and not m165[16:-16].any())
        x = np.random.default_rng(0).random((2, 16, 100, 8)).astype(np.float32) + 0.5
        y = t.apply_bg(x)
        np.testing.assert_array_equal(y[:, :, :10], x[:, :, :10])
        np.testing.assert_array_equal(y[:, :, -10:], x[:, :, -10:])
        self.assertTrue(np.all(y[:, :, 10:-10] == 0))

    def test_cstd_zero_mean_unit_std_per_view(self):
        x = np.random.default_rng(0).random((3, 16, 40, 30)).astype(np.float32) * np.linspace(0.1, 5, 16)[None, :, None, None] + 2
        y = t.apply_std(x)
        np.testing.assert_allclose(y.mean(axis=(2, 3)), 0, atol=1e-4)
        np.testing.assert_allclose(y.std(axis=(2, 3)), 1, atol=1e-3)

    def test_prep_modes_from_uint16(self):
        xu = np.random.default_rng(0).integers(0, 65536, (2, 16, 20, 10), dtype=np.uint16)
        np.testing.assert_allclose(t.prep(xu, "none"), xu / 65535.0, rtol=1e-6)
        self.assertEqual(t.prep(xu, "bg").shape, xu.shape)
        np.testing.assert_allclose(t.prep(xu, "std").std(axis=(2, 3)), 1, atol=1e-3)

    def test_ds4_block_mean(self):
        a = np.random.default_rng(0).integers(0, 65536, (2, 12, 8), dtype=np.uint16)
        got = t.ds4_mean(a)
        want = np.zeros((2, 3, 2), np.float64)
        for v in range(2):
            for i in range(3):
                for j in range(2):
                    want[v, i, j] = a[v, 4 * i:4 * i + 4, 4 * j:4 * j + 4].astype(np.float64).mean() / 65535.0
        np.testing.assert_allclose(got, want, rtol=1e-6)
        self.assertLessEqual(np.abs(t.ds4_u16(a) / 65535.0 - want).max(), 0.5 / 65535 + 1e-9)
        # full-size shape
        big = np.full((16, 660, 512), 65535, np.uint16)
        self.assertEqual(t.ds4_mean(big).shape, (16, 165, 128))
        np.testing.assert_allclose(t.ds4_mean(big), 1.0, rtol=1e-6)
        self.assertEqual(int(t.ds4_u16(big).max()), 65535)


class PathAndMetricTests(unittest.TestCase):
    def test_smoke_paths_never_equal_real_paths(self):
        real = t.output_paths(t.get_config({}))
        self.assertFalse(t.get_config({})["smoke"])
        self.assertEqual(real[1].name, "results_v1.json")
        for env in ({"TSA_EPOCHS": "1"}, {"TSA_FOLDS": "0"}, {"TSA_MODELS": "M1"}, {"TSA_MAX_SCANS": "300"},
                    {"TSA_EPOCHS": "1", "TSA_FOLDS": "0", "TSA_MAX_SCANS": "300"}, {"TSA_EPOCHS": "14"}):
            cfg = t.get_config(env)
            self.assertTrue(cfg["smoke"], env)
            sm = t.output_paths(cfg)
            for a, b in zip(sm, real):
                self.assertNotEqual(a, b)
            self.assertEqual(sm[0].name, "parts_smoke")
            self.assertTrue(sm[1].name.startswith("results_smoke_"))
        # explicitly spelling out the defaults is not a smoke run
        full = t.get_config({"TSA_EPOCHS": "15", "TSA_FOLDS": "0,1,2,3,4", "TSA_MODELS": "M1,Cbg,Cstd,Crand"})
        self.assertFalse(full["smoke"])

    def test_auroc_matches_uclm_baseline_and_bruteforce(self):
        rng = np.random.default_rng(0)
        s = np.round(rng.random(400), 1)                  # many ties
        y = (rng.random(400) < 0.3).astype(int)
        self.assertEqual(t.auroc(s, y), auroc(s, y))
        pos, neg = s[y == 1], s[y == 0]
        brute = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
        self.assertAlmostEqual(auroc(s, y), brute, places=12)
        S = rng.random((50, 17)); Y = (rng.random((50, 17)) < 0.1).astype(np.int8)
        self.assertEqual(t.A_auroc(S, Y), auroc(S.ravel(), Y.ravel()))

    def test_decision_rules(self):
        def mk(p, fa=0.1):
            return {"mean_over_folds": {"P": p}, "operating_pooled": {"false_alarm_rate": fa},
                    "operating_mean_over_folds": {"false_alarm_rate": fa}}
        d = t.decide({"M1": mk(0.92), "Cbg": mk(0.55), "Cstd": mk(0.90), "Crand": mk(0.97)})
        self.assertEqual(d["band"], "promising")
        self.assertTrue(d["object_linked"] and d["screening_usable_(FA<=0.20)"])
        self.assertAlmostEqual(d["identity_leak_inflation_(Crand_P-M1_P)"], 0.05)
        d = t.decide({"M1": mk(0.80, 0.3), "Cbg": mk(0.70), "Cstd": mk(0.60)})
        self.assertEqual(d["band"], "uncertain")
        self.assertFalse(d["object_linked"])
        self.assertIn("flag", d)
        self.assertFalse(d["screening_usable_(FA<=0.20)"])
        self.assertEqual(t.decide({"M1": mk(0.5)})["band"], "not supported")


if __name__ == "__main__":
    unittest.main()
