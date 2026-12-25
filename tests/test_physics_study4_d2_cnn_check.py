#!/usr/bin/env python3
"""Unit tests for tools/physics_study4_d2_cnn_check.py (D=2.0 m, R=8.0 m geometry, seed, and verifier)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import physics_study4 as s4  # noqa: E402
from tools import physics_study4_d2_cnn_check as d2  # noqa: E402


class TestStudy4D2CnnCheck(unittest.TestCase):
    def test_d2_r8_config_matches_study4_partB_grid(self):
        self.assertEqual(s4.APERTURES[d2.IA_D2], 2.0)
        self.assertEqual(s4.RANGES[d2.IL_R8], 8.0)
        self.assertEqual(d2.POOL_SEED, 4012)
        cfg = s4.b_cfg(d2.D_M, d2.R_M)
        self.assertEqual(len(cfg["elements"]), 38809)
        self.assertEqual(len(cfg["freqs"]), 16)
        self.assertAlmostEqual(s4.b_snr(d2.D_M, d2.R_M), 37.2, delta=0.15)


if __name__ == "__main__":
    unittest.main()
