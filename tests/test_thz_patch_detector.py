import unittest

import numpy as np

from tools import thz_patch_detector as d


class PatchTests(unittest.TestCase):
    def test_patch_is_clipped_inside_image(self):
        img = np.arange(d.H2 * d.W2, dtype=np.uint8).reshape(d.H2, d.W2)
        for cy, cx in ((0, 0), (d.H2, d.W2), (200, 80)):
            self.assertEqual(d.patch(img, cy, cx).shape, (d.P, d.P))

    def test_box_scaling(self):
        o = {"box": [0, 0, 335, 880]}
        self.assertEqual(d.box2(o), (0.0, 0.0, float(d.W2), float(d.H2)))

    def test_background_candidates_avoid_boxes(self):
        rec = {"objects": [{"name": "HUMAN", "box": [0, 0, 335, 880]}, {"name": "GA", "box": [100, 300, 200, 400]}]}
        rng = np.random.default_rng(0)
        for k, cy, cx in d.bg_candidates([rec], [0], rng, per_image=20):
            x0, y0, x1, y1 = d.box2(rec["objects"][1])
            self.assertTrue(cx + d.P / 2 <= x0 or x1 <= cx - d.P / 2 or cy + d.P / 2 <= y0 or y1 <= cy - d.P / 2)

    def test_labels(self):
        self.assertEqual(d.LABELS[0], "background")
        self.assertEqual(len(d.LABELS), 12)
