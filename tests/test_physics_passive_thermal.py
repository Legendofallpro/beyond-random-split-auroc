import math
import unittest

from tools.physics_passive_thermal import passive_contrast, passive_resolution, thermal_transient


class PassiveThermal(unittest.TestCase):
    def test_contrast_formula(self):
        self.assertAlmostEqual(passive_contrast(1.0, 0.615, 307, 295), 0.385 * 12)
        self.assertEqual(passive_contrast(0.5, 0.6, 300, 300), 0.0)        # no contrast at equal temps
        self.assertGreater(passive_contrast(1, 0.6, 307, 150), passive_contrast(1, 0.6, 307, 295))

    def test_passive_resolution_is_one_way(self):
        self.assertAlmostEqual(passive_resolution(94e9, 15, 1.0), 299_792_458 / 94e9 * 15)

    def test_thermal_transient(self):
        tau, teq, t05 = thermal_transient(480, 0.01, 100, 10)
        self.assertAlmostEqual(tau, 480 / 1.1)
        self.assertAlmostEqual(teq, (100 * 34 + 10 * 22) / 110)
        self.assertAlmostEqual(t05, tau * math.log((teq - 22) / 0.5))
