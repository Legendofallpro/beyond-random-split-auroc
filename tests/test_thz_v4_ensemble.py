import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import thz_pretrained_detector as d
from tools import thz_v4_ensemble as e


def rec(model, ts, view, flag, items, objects=()):
    return {"model": model, "timestamp": ts, "view": view, "exists_flag": flag,
            "items": [{"item": i, "direction": "F", "position": "S"} for i in items],
            "objects": [{"name": "HUMAN", "box": [0, 0, 100, 100]}] + [{"name": n, "box": [1, 1, 5, 5]} for n in objects]}


class EnsembleBeforeMax(unittest.TestCase):
    def test_mean_per_window_then_max(self):
        # two images; net A peaks at window 0, net B peaks at window 1 -> mean of maxes would be 0.9, ensemble max is 0.5
        a = [np.array([[0.9, 0, 0], [0.1, 0, 0]], np.float32), np.array([[0.2, 0, 0]], np.float32)]
        b = [np.array([[0.1, 0, 0], [0.9, 0, 0]], np.float32), np.array([[0.4, 0, 0]], np.float32)]
        pa, pb = e.pack(a), e.pack(b)
        ens = e.reduce_pack(*e.ensemble_pack([pa, pb]))
        np.testing.assert_allclose(ens[:, 0], [0.5, 0.3], rtol=1e-6)
        mean_of_max = (e.reduce_pack(*pa)[:, 0] + e.reduce_pack(*pb)[:, 0]) / 2
        self.assertGreater(mean_of_max[0], ens[0, 0] + 0.3)           # distinguishes the two orders of operation
        np.testing.assert_allclose(e.reduce_pack(*pa)[:, 0], [0.9, 0.2])

    def test_mismatched_layouts_rejected(self):
        with self.assertRaises(ValueError):
            e.ensemble_pack([e.pack([np.zeros((2, 3), np.float32)]), e.pack([np.zeros((3, 3), np.float32)])])

    def test_window_probs_max_equals_v3_score_image(self):
        import torch
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, len(d.LABELS))).eval()
        img = np.random.default_rng(0).integers(0, 255, (200, 150), dtype=np.uint8)
        r = {"objects": [{"name": "HUMAN", "box": [10, 20, 140, 190]}]}
        w = e.window_probs(net, torch, img, r, 16, "cpu")
        self.assertEqual(w.shape[1], 3)
        np.testing.assert_allclose(w.max(0), d.score_image(net, torch, img, r, 16, "cpu"), rtol=1e-5, atol=1e-6)

    def test_pack_roundtrip_and_part_files(self):
        arrs = [np.random.default_rng(i).random((i + 1, 3)).astype(np.float32) for i in range(3)]
        with tempfile.TemporaryDirectory() as td:
            p = e.part_path(td, 2, 1)
            e.save_part(p, {"version": e.PART_VERSION, "epochs": 12, "seed": 3028}, {"te": ([5, 6, 7], arrs)})
            self.assertTrue(e.part_valid(p, 12, 3028))
            self.assertFalse(e.part_valid(p, 1, 3028))           # different epochs -> not reused
            self.assertFalse(e.part_valid(p, 12, 2028))
            meta, sets = e.load_part(p)
            idx, off, flat = sets["te"]
            self.assertEqual(list(idx), [5, 6, 7])
            np.testing.assert_array_equal(e.reduce_pack(off, flat), e.reduce_pack(*e.pack(arrs)))
            self.assertFalse(e.part_valid(Path(td) / "missing.npz", 12, 1))


class Thresholds(unittest.TestCase):
    def test_threshold_gives_90_percent_sensitivity(self):
        pos = np.arange(1, 11, dtype=float)                      # 1..10
        th = e.threshold_at_sensitivity(pos, 0.90)
        self.assertAlmostEqual(th, np.quantile(pos, 0.10))
        self.assertGreaterEqual((pos >= th).mean(), 0.90)
        self.assertEqual(th, 1.9)

    def test_nan_when_no_positives(self):
        self.assertTrue(np.isnan(e.threshold_at_sensitivity([], 0.9)))

    def test_far_curve_monotone(self):
        rng = np.random.default_rng(0)
        folds = np.repeat([0, 1], 200); pos = np.tile([True] * 50 + [False] * 150, 2)
        scores = np.where(pos, rng.normal(1.5, 1, 400), rng.normal(0, 1, 400))
        val = {0: rng.normal(1.5, 1, 100), 1: rng.normal(1.5, 1, 100)}
        c = e.far_curve(scores, pos, ~pos, folds, val)
        self.assertEqual(list(c), ["0.80", "0.85", "0.90", "0.95"])
        sens = [c[k]["pooled_test_sensitivity"] for k in c]; far = [c[k]["pooled_false_alarm_rate"] for k in c]
        self.assertEqual(sens, sorted(sens)); self.assertEqual(far, sorted(far))
        for f in (0, 1):
            ths = [next(x for x in c[k]["per_fold"] if x["fold"] == f)["threshold"] for k in c]
            self.assertEqual(ths, sorted(ths, reverse=True))
        self.assertEqual(c["0.90"]["per_fold"][0]["threshold"], e.threshold_at_sensitivity(val[0], 0.90))


class Acquisitions(unittest.TestCase):
    def setUp(self):
        self.recs = [
            rec("F1", "1", "front", "P", ["GA", "CP"], ["GA", "CP"]), rec("F1", "1", "back", "P", ["GA", "CP"], ["CP"]),      # gun +
            rec("F1", "2", "front", "P", ["CP", "KC"], ["CP", "KC"]), rec("F1", "2", "back", "P", ["CP", "KC"], []),          # benign set
            rec("F1", "3", "front", "N", ["GA"], []), rec("F1", "3", "back", "N", ["GA"], []),                                # N -> negative
            rec("F1", "4", "front", "P", ["KK"], ["KK"]), rec("F1", "4", "back", "P", ["KK"], ["KK"]),                        # other threat -> unused
            rec("F1", "5", "front", "N", ["CP"], ["CP"]),                                                                      # N with object -> unused
        ]

    def test_labels_and_sets(self):
        t = e.acquisition_table(self.recs)
        self.assertEqual({a: (v["label"], v["set"]) for a, v in t.items()},
                         {"F1_1": (1, "gun"), "F1_2": (0, "CP+KC"), "F1_3": (0, "none"), "F1_4": (None, None), "F1_5": (None, None)})
        self.assertEqual(t["F1_1"]["views"], [0, 1])

    def test_score_is_max_over_views(self):
        t = e.acquisition_table(self.recs)
        s = np.zeros((len(self.recs), 3)); s[0, 2], s[1, 2] = 0.2, 0.7; s[2, 2], s[3, 2] = 0.5, 0.1; s[0, 1] = 9.0
        out = e.acquisition_scores(t, s)
        self.assertAlmostEqual(out["F1_1"], 0.7); self.assertAlmostEqual(out["F1_2"], 0.5)
        self.assertAlmostEqual(e.acquisition_scores(t, s[:, 1], col=0)["F1_1"], 9.0)   # 1-D input accepted


class SmokeSeparation(unittest.TestCase):
    def test_default_writes_real_paths(self):
        cfg = e.config_from_env({})
        self.assertFalse(cfg["smoke"])
        p = e.output_paths(cfg)
        self.assertEqual(p["results"].name, "results_v4_ensemble.json"); self.assertEqual(p["scores"].name, "v4_image_scores.jsonl")
        self.assertEqual(p["parts"], Path("cache/thz_v4/parts"))

    def test_any_non_default_setting_is_smoke(self):
        real = e.output_paths(e.config_from_env({}))
        for env in ({"THZ_EPOCHS": "1"}, {"THZ_FOLDS": "0"}, {"THZ_SEEDS": "2"}, {"THZ_FOLDS": "4,3,2,1,0"}, {"THZ_EPOCHS": "12", "THZ_SEEDS": "1"}):
            cfg = e.config_from_env(env)
            self.assertTrue(cfg["smoke"], env)
            p = e.output_paths(cfg)
            for k in p:
                self.assertNotEqual(p[k], real[k], env)
            self.assertTrue(p["results"].name.startswith("results_smoke_")); self.assertIn("parts_smoke", str(p["parts"]))
            self.assertNotEqual(p["parts"].name, "parts")

    def test_explicit_defaults_are_not_smoke(self):
        self.assertFalse(e.config_from_env({"THZ_EPOCHS": "12", "THZ_FOLDS": "0,1,2,3,4", "THZ_SEEDS": "3"})["smoke"])

    def test_bad_settings_rejected(self):
        for env in ({"THZ_SEEDS": "0"}, {"THZ_SEEDS": "4"}, {"THZ_FOLDS": "5"}):
            with self.assertRaises(ValueError):
                e.config_from_env(env)

    def test_seeds_follow_plan(self):
        self.assertEqual(e.seeds_for(3, 3), [2029, 3029, 4029])
        self.assertEqual(e.seeds_for(0, 2), [2026, 3026])


if __name__ == "__main__":
    unittest.main()
