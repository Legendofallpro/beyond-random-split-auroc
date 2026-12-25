"""Unit tests for Study 4 active 78 GHz L2_deep sanity check."""
import unittest
from tools import physics_study4 as s4
from tools import physics_study4_cnn_check as s4c


class TestStudy4CnnCheck(unittest.TestCase):
    def test_config_matches_study4_D1_R8(self):
        c = s4.b_cfg(s4c.D_M, s4c.R_M)
        self.assertEqual(c["range"], 8.0)
        self.assertEqual(c["aperture_m"], (1.0, 1.0))
        self.assertEqual(s4.RANGES[s4c.IL_R8], 8.0)
        self.assertEqual(s4.APERTURES[s4c.IA_D1], 1.0)


if __name__ == "__main__":
    unittest.main()
