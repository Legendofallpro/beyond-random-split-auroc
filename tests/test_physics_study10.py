"""Unit tests for Desk Study 10 (physics/PREREGISTRATION_STUDY10.md)."""
import unittest
import numpy as np

from tools import passive_transfer_reference as ptr
from tools import physics_study10 as s10
from tools import physics_study7 as s7


class TestPhysicsStudy10(unittest.TestCase):
    def test_planar_cavity_vec_matches_reference(self):
        rng = np.random.default_rng(7)
        n = 50
        tau = rng.uniform(0.3, 0.9, n)
        rho = np.minimum(0.03, 1.0 - tau)
        alpha = 1.0 - tau - rho
        refl = rng.uniform(0.05, 0.99, n)
        t_phys = rng.uniform(290.0, 307.0, n)
        f_g = 294.5
        e_env = rng.uniform(60.0, 295.0, n)
        got = s10.planar_cavity_vec(tau, rho, alpha, refl, t_phys, f_g, e_env)
        ref = np.array([
            ptr.planar_cavity(
                layer=ptr.PowerLayer(transmission=float(tau[i]), reflection=float(rho[i]), absorption=float(alpha[i])),
                reflectance=float(refl[i]),
                object_brightness_k=float(t_phys[i]),
                cloth_brightness_k=f_g,
                environment_brightness_k=float(e_env[i]),
            ).exterior_k
            for i in range(n)
        ])
        np.testing.assert_allclose(got, ref, atol=1e-12)

    def test_env_temp_canopy_and_overcast_monotonic(self):
        ry = np.array([-0.5, 0.2, 0.5735764, 0.95])
        clear = s10.env_temp_s10(ry, tau_z=0.22, canopy=False)
        over = s10.env_temp_s10(ry, tau_z=0.70, canopy=False)
        heavy = s10.env_temp_s10(ry, tau_z=1.20, canopy=False)
        self.assertTrue(np.all(clear[ry > 0] < over[ry > 0]))
        self.assertTrue(np.all(over[ry > 0] < heavy[ry > 0]))
        can = s10.env_temp_s10(ry, tau_z=0.22, canopy=True)
        self.assertAlmostEqual(can[0], s7.T_GROUND_K)
        self.assertAlmostEqual(can[2], clear[2])
        self.assertAlmostEqual(can[3], s10.T_CANOPY_ROOF_K)

    def test_smoke_draw_include_object_false_is_symmetric_with_none(self):
        env_p = s10.draw_s10_env_params(12345)
        g_none, _ = s10.build_passive_facets_s10("none", "front_vertical", 12345, 999, 5.0, 15.0, 0, env_p,
                                                 include_object=True, gait_crowd=True)
        g_empty, _ = s10.build_passive_facets_s10("rifle", "front_vertical", 12345, 777, 5.0, 15.0, 0, env_p,
                                                  include_object=False, gait_crowd=True)
        np.testing.assert_array_equal(g_none["cen"], g_empty["cen"])
        np.testing.assert_array_equal(g_none["ry_wrinkle"], g_empty["ry_wrinkle"])

    def test_smoke_sim_float16_delta_precision(self):
        r = s10.simulate_draw_s10("walking_stick", "side_leg", 99999)
        self.assertEqual(r["T0_delta"].shape, (len(s10.PART_B_CONFIGS), 3, s10.N_OUT, s10.N_OUT))
        self.assertEqual(r["T0_delta"].dtype, np.float16)
        self.assertTrue(np.all(np.isfinite(r["T0_delta"])))


if __name__ == "__main__":
    unittest.main()
