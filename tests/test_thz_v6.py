#!/usr/bin/env python3
"""Unit tests for tools/thz_v6_resnet_split.py (batched ResNet-18 scoring equivalence & split integrity)."""
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))

from tools import thz_pretrained_detector as pd3  # noqa: E402
from tools import thz_v6_resnet_split as v6  # noqa: E402
from tools.thz_v5_controls import build_acquisition_random_folds  # noqa: E402


class TestThzV6(unittest.TestCase):
    def test_offline_resnet18_weights_load_cleanly(self):
        net = pd3.make_net()
        self.assertEqual(net.fc.out_features, len(pd3.LABELS))

    def test_batched_resnet_scorer_matches_score_image_under_1e5(self):
        torch.manual_seed(2026)
        net = pd3.make_net().eval()
        rng = np.random.default_rng(2026)
        imgs = rng.integers(0, 256, size=(2, pd3.H, pd3.W), dtype=np.uint8)
        recs = [
            {"objects": [{"name": "HUMAN", "box": [40, 80, 290, 820]}]},
            {"objects": [{"name": "HUMAN", "box": [10, 20, 320, 860]}]},
        ]
        for stride in (pd3.STRIDE_VAL, pd3.STRIDE_TEST):
            patches, counts = v6.extract_patches_u8(imgs, recs, [0, 1], stride)
            wins = v6.score_patches_resnet(net, torch, patches, counts, "cpu", bs=128)
            batched_scores = np.stack([w.max(axis=0) for w in wins])
            ref_scores = np.stack([
                pd3.score_image(net, torch, imgs[k], recs[k], stride, "cpu")
                for k in (0, 1)
            ])
            max_diff = float(np.max(np.abs(batched_scores - ref_scores)))
            self.assertLess(max_diff, 1e-5)

    def test_acquisition_random_folds_have_zero_acquisition_overlap(self):
        recs = []
        info = []
        for p in ("M1", "M2", "F1"):
            for ts in range(10):
                for view in ("front", "back"):
                    recs.append({"model": p, "timestamp": f"{ts:04d}", "view": view, "exists_flag": "N" if ts < 5 else "P",
                                 "items": [{"item": "GA"}] if ts >= 7 else ([{"item": "KK"}] if ts >= 5 else [])})
                    info.append({"any": ts >= 5})
        f = build_acquisition_random_folds(recs, info, seed=2026, n_folds=5)
        self.assertEqual(set(f.tolist()), {0, 1, 2, 3, 4})
        for p in ("M1", "M2", "F1"):
            for ts in range(10):
                idx = [i for i, r in enumerate(recs) if r["model"] == p and r["timestamp"] == f"{ts:04d}"]
                self.assertEqual(f[idx[0]], f[idx[1]])


if __name__ == "__main__":
    unittest.main()
