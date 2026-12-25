#!/usr/bin/env python3
"""Unit tests for tools/rescue_controls.py (polarity invariance, TSA mirror automorphism, GroupDRO, Veranyurt loader)."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import rescue_controls as rc  # noqa: E402


class TestRescueControls(unittest.TestCase):
    def test_tsa_bilateral_mirror_is_involution_and_graph_automorphism(self):
        m = rc.BILATERAL_MIRROR
        self.assertEqual(len(m), 17)
        self.assertEqual(set(m), set(range(17)))
        # Non-identity involution
        self.assertNotEqual(tuple(m), tuple(range(17)))
        for i in range(17):
            self.assertEqual(m[m[i]], i)
        # Graph automorphism of 17-zone adjacency graph
        edge_set = {(a - 1, b - 1) for a, b in rc.TSA_ADJ_1BASED} | {(b - 1, a - 1) for a, b in rc.TSA_ADJ_1BASED}
        for u, v in edge_set:
            self.assertIn((m[u], m[v]), edge_set)
        for z in rc.MIDLINE_ZONES:
            self.assertEqual(m[z], z)
            self.assertGreater(len(rc.TSA_ADJ_0[z]), 0)

    def test_tsa_contralateral_cancels_bilateral_global_shift(self):
        rng = np.random.default_rng(7)
        base = rng.uniform(0.1, 0.9, size=(10, 17))
        # Shift scan intensities monotonically across whole body -> logits shift uniformly
        L0 = rc.logit_clip(base)
        L1 = L0 + np.linspace(-2.0, 2.0, 10)[:, None]
        P1 = 1.0 / (1.0 + np.exp(-L1))
        c0 = rc.tsa_transform_scores(base, "contralateral")
        c1 = rc.tsa_transform_scores(P1, "contralateral")
        np.testing.assert_allclose(c0, c1, atol=1e-4)

    def test_d_abs_strict_polarity_invariance(self):
        rng = np.random.default_rng(42)
        p = rng.uniform(0.0, 1.0, size=(8, 1, 64, 64)).astype(np.float32)
        t_pos = torch.from_numpy(p)
        t_inv = torch.from_numpy(1.0 - p)
        o_pos = rc.normalize_lum_patch_tensor(t_pos, "abs", 0.05, 0.10)
        o_inv = rc.normalize_lum_patch_tensor(t_inv, "abs", 0.05, 0.10)
        np.testing.assert_allclose(o_pos.numpy(), o_inv.numpy(), atol=1e-6)

    def test_batched_1ch_scorer_matches_single_frame_unfold(self):
        torch.manual_seed(123)
        net = rc.make_patch_net_1ch(torch).eval()
        rng = np.random.default_rng(123)
        x = rng.uniform(0.0, 1.0, size=(4, 256, 192)).astype(np.float32)
        m_batched = rc.score_frames_1ch(net, torch, x, "centered", 0.0, 0.25, stride=12, dev="cpu")
        single = [
            rc.score_frames_1ch(net, torch, x[i:i + 1], "centered", 0.0, 0.25, stride=12, dev="cpu")[0]
            for i in range(4)
        ]
        np.testing.assert_allclose(m_batched, np.stack(single), atol=1e-5)

    def test_logreg_metadata_audit_smoke(self):
        rng = np.random.default_rng(9)
        y = np.array([0] * 40 + [1] * 40)
        X = np.column_stack([
            np.where(y == 1, 480.0, 1080.0) + rng.normal(0, 5, 80),
            np.where(y == 1, 640.0, 1440.0) + rng.normal(0, 5, 80),
            np.zeros(80),
        ])
        auc, _ = rc.fit_predict_logreg_cv(X, y)
        self.assertGreater(auc, 0.99)

    def test_veranyurt_loader_if_present(self):
        if not rc.VERANYURT_ROOT.exists():
            self.skipTest("Veranyurt dataset not present")
        audit, y, matched, x_dir, x_lb = rc.load_veranyurt_dataset()
        self.assertEqual(audit["n_total"], 358)
        self.assertEqual(audit["n_pos"], 171)
        self.assertEqual(audit["n_neg"], 187)
        self.assertEqual(int(matched.sum()), 82)
        self.assertEqual(x_dir.shape, (358, 256, 192))
        self.assertEqual(x_lb.shape, (358, 256, 192))
        self.assertGreater(audit["metadata_only_quad_logreg_5fold_auroc"], 0.85)


if __name__ == "__main__":
    unittest.main()
