import unittest

from tools.physics_q1q2 import specular_visible_fraction
from tools import physics_configs as pc


class SpecularCoverage(unittest.TestCase):
    def test_bigger_aperture_and_closer_range_see_more(self):
        small, big = specular_visible_fraction([0.05, 1.0], 2.0, 78e9, 0.15, 10.0, n=20000)
        self.assertLess(small, big)
        near, = specular_visible_fraction([0.4], 0.5, 78e9, 0.15, 10.0, n=20000)
        far, = specular_visible_fraction([0.4], 15.0, 78e9, 0.15, 10.0, n=20000)
        self.assertGreater(near, far)

    def test_zero_tilt_always_visible(self):
        self.assertEqual(specular_visible_fraction([0.1], 5, 78e9, 0.15, 1e-9, n=1000)[0], 1.0)


class Configs(unittest.TestCase):
    def test_all_preregistered_runs_present(self):
        runs = pc.all_runs()
        self.assertEqual(len([r for r in runs if r[0].startswith("C1")]), 18)
        self.assertIn(("B1", 0.5), runs)
        self.assertEqual(len(runs), 4 * 3 + 2 + 18)

    def test_snr_decreases_with_range(self):
        self.assertGreater(pc.image_snr_db("A3", 0.5, cap=1e9), pc.image_snr_db("A3", 3.0, cap=1e9))
