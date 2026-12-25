"""Unit tests for deterministic analytical physics and queueing bounds."""
import math
import tempfile
import unittest
from pathlib import Path

from tools import analytical_bounds as ab


class TestAnalyticalBounds(unittest.TestCase):
    def test_magnetic_r6_and_r12_laws(self):
        res = ab.compute_magnetic_bounds(ref_radii=(0.45,), target_radii=(8.0, 25.0))["ref_0.45m"]
        r8, r25 = res[0], res[1]
        self.assertTrue(math.isclose(r8["active_emi_voltage_atten"], (8.0 / 0.45) ** 6, rel_tol=1e-12))
        self.assertAlmostEqual(r8["active_emi_voltage_drop_db"], -149.985, places=2)
        self.assertTrue(math.isclose(r8["required_tx_power_multiplier"], (8.0 / 0.45) ** 12, rel_tol=1e-12))
        self.assertTrue(math.isclose(r25["active_emi_voltage_atten"], (25.0 / 0.45) ** 6, rel_tol=1e-12))

    def test_interferometric_fill_factor_identity(self):
        res = ab.compute_interferometric_bounds(d_m=1.0, freqs_ghz=(94.0,), n_receivers=(500,))
        d = res["94GHz"]
        sw = d["thinning_sweep"][0]
        self.assertAlmostEqual(sw["fill_factor"] * sw["netd_penalty_factor"], 1.0, places=12)
        self.assertGreater(sw["netd_penalty_factor"], 700.0)

    def test_queueing_stability_and_ppv(self):
        ops = ab.compute_queueing_and_ppv(n_entrants=600, window_min=20.0, mu1_pax_per_min=30.0,
                                          t_sec_list=(45.0,), far_list=(0.05, 0.50), prevalences=(1e-4,), tpr=0.90, s_fixed=2)
        q45 = {r["far"]: r for r in ops["queueing"]["Tsec_45s"]}
        self.assertAlmostEqual(q45[0.50]["blocked_throughput_pax_min"], 1.0 / (1.0 / 30.0 + 0.50 * 0.75), places=12)
        self.assertAlmostEqual(q45[0.50]["required_secondary_officers_exact"], 30.0 * 0.50 * 0.75, places=12)
        self.assertEqual(q45[0.50]["required_secondary_officers_ceil"], 12)
        ppv50 = [r for r in ops["bayesian_ppv"] if math.isclose(r["far"], 0.50)][0]
        expected_ppv = (1e-4 * 0.90) / (1e-4 * 0.90 + (1.0 - 1e-4) * 0.50)
        self.assertAlmostEqual(ppv50["ppv"], expected_ppv, places=15)

    def test_cli_writes_files(self):
        with tempfile.TemporaryDirectory() as td:
            oj = Path(td) / "b.json"
            om = Path(td) / "b.md"
            ab.main(["--out-json", str(oj), "--out-md", str(om)])
            self.assertTrue(oj.exists() and om.exists())


if __name__ == "__main__":
    unittest.main()
