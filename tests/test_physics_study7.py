"""Study 7 gate G1 (physics/PREREGISTRATION_STUDY7.md): passive mmW radiometry forward model (specular reflection
direction, slant-path sky + warm near-horizon + ground profile, Owda 2020 skin reflectance with emissivity 1 - R at both bands,
Kirchhoff isothermal identity, pinhole-free sub-sampled facet z-buffer, one-way diffraction PSF, matched-empty
bit-identity, and driver evaluation / Study 4 baseline comparison)."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import physics_model as m
from tools import physics_study4 as s4
from tools import physics_study4_geometry as geo
from tools import physics_study7 as s7


class SpecularAndEnvironmentModel(unittest.TestCase):
    """G1.1: specular reflection vector r and sky/horizon/ground elevation mapping."""

    def test_specular_reflection_directions(self):
        # 1. Facet at (0, 0, 15) tilted 45 deg upward toward the sensor: normal (0, 1/sqrt(2), -1/sqrt(2))
        # Incident d = (0, 0, 1) -> d.n = -1/sqrt(2) -> r = d - 2(d.n)n = (0, 1, 0) (points straight up to zenith!)
        cen = np.array([[0.0, 0.0, 15.0]])
        s2 = math.sqrt(0.5)
        nrm_up45 = np.array([[0.0, s2, -s2]])
        r, ry, cos_ob = s7.specular_reflection_dir(cen, nrm_up45)
        np.testing.assert_allclose(r[0], [0.0, 1.0, 0.0], atol=1e-12)
        self.assertAlmostEqual(float(ry[0]), 1.0, places=12)
        self.assertAlmostEqual(float(cos_ob[0]), s2, places=12)

        # 2. Strictly vertical mirror/cylinder strip at eye level (0, 0.1, 15) with horizontal normal (sin phi, 0, -cos phi)
        for phi_deg in (0.0, 30.0, -60.0):
            ph = math.radians(phi_deg)
            nrm_vert = np.array([[math.sin(ph), 0.0, -math.cos(ph)]])
            _, ry_v, _ = s7.specular_reflection_dir( np.array([[0.0, 0.10, 15.0]]), nrm_vert)
            # r_y equals d_y = 0.10 / sqrt(15^2 + 0.1^2) ~ 0.00667 (inside the warm near-horizon band!)
            self.assertLess(abs(float(ry_v[0])), 0.02)

        # 3. Downward-tilted facet: normal (0, -1/sqrt(2), -1/sqrt(2)) -> reflects straight down to ground (ry = -1)
        nrm_dn45 = np.array([[0.0, -s2, -s2]])
        _, ry_d, _ = s7.specular_reflection_dir(cen, nrm_dn45)
        self.assertAlmostEqual(float(ry_d[0]), -1.0, places=12)

    def test_outdoor_and_indoor_environment_temperatures(self):
        ry = np.array([-0.5, 0.0, 0.01, math.sin(math.radians(10.0)), 0.5, 1.0])
        # Indoor: constant 295 K everywhere
        t_in = s7.env_temperature(ry, "indoor", 94e9)
        np.testing.assert_allclose(t_in, 295.0, atol=1e-12)

        # Outdoor 94 GHz:
        t94 = s7.env_temperature(ry, "outdoor", 94e9)
        self.assertAlmostEqual(float(t94[0]), 285.0, places=9)                       # downward -> ground 285 K
        self.assertAlmostEqual(float(t94[1]), 285.0, places=9)                       # ry = 0 -> 285 K
        self.assertTrue(275.0 < float(t94[2]) < 285.0, f"near-horizon ry=0.01 got {t94[2]}")  # vertical barrel sees warm horizon!
        # At 10 deg (ry = sin 10 deg): T_atm*(1 - exp(-0.22/sin 10)) + T_cmb*exp(-0.22/sin 10) ~ 205.5 K
        s10 = math.sin(math.radians(10.0))
        exp10 = 285.0 * (1 - math.exp(-0.22 / s10)) + 2.7 * math.exp(-0.22 / s10)
        self.assertAlmostEqual(float(t94[3]), exp10, places=6)
        # Zenith (ry = 1.0): ~ 58.3 K
        exp_zen = 285.0 * (1 - math.exp(-0.22)) + 2.7 * math.exp(-0.22)
        self.assertAlmostEqual(float(t94[5]), exp_zen, places=6)
        self.assertAlmostEqual(float(t94[5]), 58.3, delta=0.2)

        # Outdoor 250 GHz: warmer sky than 94 GHz at every upward elevation
        t250 = s7.env_temperature(ry, "outdoor", 250e9)
        self.assertAlmostEqual(float(t250[0]), 285.0, places=9)
        self.assertAlmostEqual(float(t250[5]), 285.0 * (1 - math.exp(-0.60)) + 2.7 * math.exp(-0.60), places=6)
        self.assertTrue((t250[3:] > t94[3:]).all())


class KirchhoffAndSkinModel(unittest.TestCase):
    """G1.2 & G1.5: Kirchhoff isothermal identity and Owda 2020 skin reflectance reused at 94 and 250 GHz."""

    def test_skin_reflectance_and_emissivity_owda_draw_at_both_bands(self):
        # At 94 GHz: R_skin is the Owda 2020 reflectance draw (mean 0.615, clipped [0.323, 0.83]).
        # Emissivity is 1 - R (mean 0.385). The realized interval [0.17, 0.677] sits inside [0.17, 0.68].
        r94, eps94 = s7.skin_refl_and_emissivity(0.615, 94e9)
        self.assertAlmostEqual(r94, 0.615, places=12)
        self.assertAlmostEqual(eps94, 0.385, places=12)
        for draw in (0.10, 0.323, 0.50, 0.83, 0.99):
            r, e = s7.skin_refl_and_emissivity(draw, 94e9)
            self.assertAlmostEqual(r + e, 1.0, places=12)
            self.assertGreaterEqual(r, m.SKIN_REFLECTANCE_RANGE[0])
            self.assertLessEqual(r, m.SKIN_REFLECTANCE_RANGE[1])
            self.assertGreaterEqual(e, 0.17 - 1e-12)
            self.assertLessEqual(e, 0.68 + 1e-12)

        # At 250 GHz the same draw is reused. No cited measurement supplies a numerical shift.
        r250, eps250 = s7.skin_refl_and_emissivity(0.615, 250e9)
        self.assertAlmostEqual(r250, r94, places=12)
        self.assertAlmostEqual(eps250, eps94, places=12)
        self.assertFalse(hasattr(s7, "SKIN_REFL_SHIFT_250"))

    def test_isothermal_enclosure_produces_exact_zero_contrast(self):
        """G1.2: When T_env = T_skin = T_obj = T_fabric = 295 K, every facet and pixel equals 295 K."""
        T0 = 295.0
        for kind in ("none", "rifle", "crutch", "laptop"):
            for mode in geo.MODES:
                grid, meta = s7.render_scene_temperature(
                    kind, mode, 11, 22, yaw_deg=12.0, f_hz=94e9, scene_kind="indoor",
                    temps={"skin": T0, "obj_coat": T0, "obj_side": T0, "fabric": T0, "indoor": T0},
                )
                np.testing.assert_allclose(grid, T0, atol=1e-5, err_msg=f"non-zero isothermal contrast for {kind} {mode}")


class PinholeFreeProjectionAndPSF(unittest.TestCase):
    """G1.3, G1.4, G1.5: pinhole-free sub-sampled z-buffer, one-way diffraction PSF, and matched-empty bit-identity."""

    def test_subsampled_zbuffer_leaves_zero_pinholes_along_rifle_barrel(self):
        """G1.3: A vertical rifle in front of the torso must continuously occlude the torso along its barrel/receiver."""
        grid_obj, meta = s7.render_scene_temperature("rifle", "front_vertical", 7, 8, yaw_deg=0.0, f_hz=94e9, scene_kind="outdoor")
        grid_emp, _ = s7.render_scene_temperature("rifle", "front_vertical", 7, 8, yaw_deg=0.0, f_hz=94e9, scene_kind="outdoor", include_object=False)
        diff = np.abs(grid_obj - grid_emp)
        # Find the column with the strongest object presence and verify contiguous vertical coverage along the receiver/barrel
        col = int(np.argmax((diff > 0.5).sum(axis=1)))
        active_rows = np.flatnonzero(diff[col] > 1e-3)
        self.assertGreater(len(active_rows), 60, "rifle should span > 30 cm (60 pixels at 5 mm pitch)")
        # Check interior of the barrel/receiver segment has no isolated 0-diff pinhole gaps
        span = diff[col, active_rows[5]:active_rows[-5]] > 1e-3
        # At 5 mm grid pitch and <= 3.5 mm facet sub-sampling, there should be zero 1-pixel dropouts inside the vertical span
        gaps = np.flatnonzero(~span)
        self.assertEqual(len(gaps), 0, f"found pinhole gaps at interior rows: {gaps}")

    def test_matched_empty_is_bit_identical_to_none_class(self):
        """G1.5: include_object=False reproduces kind='none' bit-for-bit."""
        for f_hz in (94e9, 250e9):
            for scene_kind in ("outdoor", "indoor"):
                a, _ = s7.render_scene_temperature("rifle", "front_diagonal", 19, 99, yaw_deg=-8.0, f_hz=f_hz, scene_kind=scene_kind, include_object=False)
                b, _ = s7.render_scene_temperature("none", "front_vertical", 19, 123, yaw_deg=-8.0, f_hz=f_hz, scene_kind=scene_kind, include_object=True)
                np.testing.assert_array_equal(a, b)

    def test_one_way_psf_width_and_constant_field_preservation(self):
        """G1.4: One-way PSF width matches lambda*R/D and preserves constant fields."""
        for f_hz, D, R in ((94e9, 1.0, 15.0), (250e9, 0.5, 8.0)):
            psf, H = s7.psf_and_fft(f_hz, D, R)
            self.assertAlmostEqual(float(psf.sum()), 1.0, places=6)
            # Constant field of 285 K convolved with PSF stays 285 K everywhere
            const_grid = np.full((s7.N_GRID, s7.N_GRID), 285.0, dtype=np.float64)
            blurred = s7.convolve_psf(const_grid, H, bg_temp=285.0)
            np.testing.assert_allclose(blurred, 285.0, atol=1e-5)

            # Check 1-D profile half-power width ~ 0.886 * lambda * R / D (within 1 grid pixel = 5 mm)
            c = psf.shape[0] // 2
            prof = psf[c, :] / psf[c, c]
            above_half = np.flatnonzero(prof >= 0.5)
            fwhm_m = (above_half[-1] - above_half[0]) * s7.GRID_STEP
            expected_fwhm = 0.886 * (m.C / f_hz) * R / D
            self.assertAlmostEqual(fwhm_m, expected_fwhm, delta=s7.GRID_STEP * 1.5)


class DriverAndEvaluation(unittest.TestCase):
    """G1.6: Evaluation pipeline, noise sensitivity sweep, and Study 4 active baseline comparison."""

    def test_config_keys_and_paths_protection(self):
        self.assertEqual(len(s7.CONFIGS), 8)
        for argv in (["smoke"], ["run", "--n-train", "6"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                s7.main(argv)

    def test_smoke_end_to_end_in_tempdir(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            old_seeds, old_ep = s7.CNN_SEEDS, s7.CNN_EPOCHS
            s7.CNN_SEEDS = (2026,)
            s7.CNN_EPOCHS = 2
            try:
                P = s7.paths_for(tmp)
                rep = s7.smoke(P, configs=s7.CONFIGS[:2], n=2, pool_n=4, reps=6)
                self.assertIn("projected_sim_minutes_all_configs", rep)
                self.assertTrue((Path(P["out"]) / "smoke_report.json").exists())
            finally:
                s7.CNN_SEEDS, s7.CNN_EPOCHS = old_seeds, old_ep
                s4._LOG["path"] = None


if __name__ == "__main__":
    unittest.main()
