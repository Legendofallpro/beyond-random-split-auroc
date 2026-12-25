"""Score arithmetic checks, with deliberately contradictory validation/test scores."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import verify_study67_scores as a


class IndependentScoreAuditTests(unittest.TestCase):
    def test_auc_ties_and_score_direction(self):
        self.assertEqual(a.auc([1, 2, 0, 1], [1, 1, 0, 0]), .875)
        self.assertEqual(a.auc([0, 0, 0, 0], [1, 1, 0, 0]), .5)
        self.assertEqual(a.auc([0, 1], [1, 0]), 0)

    def test_threshold_uses_validation_positives_and_greater_equal(self):
        nv = np.repeat(a.CLASSES, 60)
        nt = np.repeat(a.CLASSES, 100)
        sv = np.full(480, -1000.)
        sv[a.target(nv, "T1")] = np.arange(120.)
        # The hand-computed 10th percentile is 11.9. All test scores equal it.
        st = np.full(800, 11.9)
        sm = np.zeros(800)
        modes = np.tile(np.arange(100) % 3, 8)
        r = a.metrics((sv, st, sm), "T1", modes)
        self.assertAlmostEqual(r["val_threshold"], 11.9)
        self.assertEqual(r["test_sensitivity_at_val_threshold"], 1.)
        self.assertTrue(all(x == 1. for x in r["false_alarm_by_class"].values()))
        self.assertEqual(r["leakage_masked_auroc"], .5)
        self.assertFalse(r["detectable"])

    def test_learner_selected_on_validation_even_if_test_would_reverse_it(self):
        yv = a.target(np.repeat(a.CLASSES, 60), "T1").astype(float)
        yt = a.target(np.repeat(a.CLASSES, 100), "T1").astype(float)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "scores.npz"
            np.savez(p, image_L1_val=yv, image_L1_te=-yt, image_L1_tem=yt,
                     image_L2_val=-yv, image_L2_te=yt, image_L2_tem=yt)
            name, scores, _ = a.load_scores(p, "T1", None)
            self.assertEqual(name, "image_L1")
            self.assertEqual(a.auc(scores[1], yt), 0.)
            # On equal validation scores the preregistered tie rule picks L1.
            np.savez(p, **{f"{learner}_{split}": x for learner in a.LEARNERS
                           for split, x in (("val", yv), ("te", yt), ("tem", yt))})
            self.assertEqual(a.load_scores(p, "T1", None)[0], "image_L1")

    def test_nonfinite_scores_and_report_tampering_fail(self):
        check = a.Audit()
        check.compare({"auroc": .5, "detectable": False}, {"auroc": .6, "detectable": True}, "fixture")
        self.assertEqual(len(check.failures), 2)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "scores.npz"
            values = {f"{k}_{s}": np.zeros(n) for k in a.LEARNERS for s, n in (("val", 480), ("te", 800), ("tem", 800))}
            values["image_L1_val"][0] = np.nan
            np.savez(p, **values)
            with self.assertRaises(ValueError):
                a.load_scores(p, "T1", None)


if __name__ == "__main__":
    unittest.main()
