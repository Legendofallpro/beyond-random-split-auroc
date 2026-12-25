import math
import unittest

import numpy as np

from tools import physics_model as m
from tools.physics_motion import looks, rot_y, rotate_scene


class MotionGeometry(unittest.TestCase):
    def test_rotation_preserves_distance_to_axis(self):
        p = np.array([[0.1, 0.0, 1.0], [-0.05, 0.2, 1.2]])
        q = rot_y(p, math.radians(10), 1.15)
        np.testing.assert_allclose(np.hypot(p[:, 0], p[:, 2] - 1.15), np.hypot(q[:, 0], q[:, 2] - 1.15))
        np.testing.assert_allclose(p[:, 1], q[:, 1])

    def test_rotating_scene_equals_counter_rotating_array(self):
        cfg = m.make_config("t", 62e9, 4e9, 1.0, (8, 2, m.C / 62e9 / 2, m.C / 62e9 / 2), n_freq=4, n_pix=8)
        scene, meta = m.make_scene("phone", cfg, 1, 2)
        a, axis_z = math.radians(7), meta["range_true"] + meta["body_radius"]
        d1 = m.forward(rotate_scene(scene, a, axis_z), cfg)
        cfg2 = dict(cfg); cfg2["elements"] = rot_y(cfg["elements"], -a, axis_z)
        d2 = m.forward(scene, cfg2)
        self.assertLess(np.abs(d1 - d2).max() / np.abs(d1).max(), 1e-5)

    def test_look_spacing_meets_sampling(self):
        a = looks(15)
        self.assertEqual(len(a), 87)
        self.assertLessEqual(np.degrees(np.diff(a)).max(), 0.351)
