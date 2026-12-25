import unittest

import numpy as np

from tools import thz_pretrained_detector as d


class PretrainedDetectorTests(unittest.TestCase):
    def test_sliding_window_matches_training_patch(self):
        import torch
        F = torch.nn.functional
        rng = np.random.default_rng(0)
        img = rng.integers(0, 255, (d.H, d.W), dtype=np.uint8)
        cols = F.unfold(torch.tensor(img, dtype=torch.float32)[None, None], d.P, stride=16)[0].T
        nx = (d.W - d.P) // 16 + 1
        iy, ix = 7, 3
        win = cols[iy * nx + ix].reshape(d.P, d.P).numpy()
        cy, cx = iy * 16 + d.P / 2, ix * 16 + d.P / 2
        np.testing.assert_array_equal(win, d.patch(img, cy, cx).astype(np.float32))

    def test_input_normalisation_consistent(self):
        import torch
        x = np.full((2, d.P, d.P), 128, np.uint8)
        t = d.to_input(torch, x, "cpu").numpy()
        self.assertEqual(t.shape, (2, 3, d.P, d.P))
        np.testing.assert_allclose(t[0, :, 0, 0], ((128 / 255.0) - d.MEAN[:, 0, 0]) / d.STD[:, 0, 0], rtol=1e-5)

    def test_background_avoids_objects(self):
        rec = {"objects": [{"name": "HUMAN", "box": [0, 0, d.W, d.H]}, {"name": "GA", "box": [100, 300, 200, 400]}]}
        for k, cy, cx in d.bg_candidates([rec], [0], np.random.default_rng(1), per_image=30):
            self.assertTrue(cx + d.P / 2 <= 100 or 200 <= cx - d.P / 2 or cy + d.P / 2 <= 300 or 400 <= cy - d.P / 2)

    def test_control_boxes_disjoint(self):
        rec = {"objects": [{"name": "HUMAN", "box": [0, 0, d.W, d.H]}]}
        boxes = [(100, 300, 150, 360)]
        c = d.control_boxes(rec, boxes, np.random.default_rng(2))
        (a, b, cc, dd), = c
        self.assertTrue(a + (cc - a) <= 100 or 150 <= a or b + (dd - b) <= 300 or 360 <= b)
