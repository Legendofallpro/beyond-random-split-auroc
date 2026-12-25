"""Study-4 spike: faceted-cylinder primitive vs analytic physical optics (fast, CPU, single frequency).

Method: one monostatic element, 78 GHz, far-field range. A flat 10 x 10 cm plate (one facet, RCS
4 pi A^2 / lambda^2 at normal incidence) is simulated at the same range; sigma_cyl = sigma_plate *
|s_cyl|^2 / |s_plate|^2 (the ratio removes the absolute calibration). Reference for the cylinder:
sigma = 2 pi a L^2 / lambda at broadside and sigma(theta)/sigma(0) = sinc^2(k L sin(theta)) cos(theta)
for tilt theta of the axis away from broadside (Knott), first null at sin(theta) = lambda / (2 L).
Range 2 km (>= 8 x Fraunhofer 2 L^2 / lambda = 255 m for the 70 cm shaft) so the far-field formulas
apply; a separate case checks the simulator's near-field behaviour against a direct line integral.
"""
import math
import unittest

import numpy as np

from tools import physics_model as m
from tools import physics_objects3d as o3

F = 78e9
LAM = m.C / F
K = 2 * math.pi / LAM
CASES = {"rifle_barrel": (0.01, 0.40), "umbrella_shaft": (0.004, 0.70)}   # (a, L) metres
R_FAR = 2000.0


def cfg_at(R):
    cfg = m.make_config("cyl", F, 1e9, R, (1, 1, 0.001, 0.001), n_freq=1)
    cfg["freqs"] = np.array([F])
    return cfg


def plate_power(R, side=0.10):
    sc = [np.array([[0, 0, R]]), np.array([[0, 0, -1.0]]), np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]),
          np.array([side]), np.array([side]), np.array([1.0])]
    return abs(m.forward(sc, cfg_at(R))[0, 0]) ** 2, m.plate_rcs(side ** 2, F)


def cyl_sigma(a, L, R, tilt=0.0, axis0=(0, 1, 0), **kw):
    """RCS (m^2) of the faceted cylinder via the plate ratio method; tilt rotates the axis about x towards +z."""
    ax = np.array(axis0, float)
    if tilt:
        ax = np.array([ax[0], ax[1] * math.cos(tilt), ax[1] * math.sin(tilt)])
    sc, _ = o3.cylinder_facets(a, L, (0, 0, R), ax, F, **kw)
    p_plate, sig_plate = plate_power(R)
    return abs(m.forward(sc, cfg_at(R))[0, 0]) ** 2 / p_plate * sig_plate


def db(x):
    return 10 * np.log10(x)


class CylinderGeometry(unittest.TestCase):
    def test_strip_width_and_area(self):
        for a, L in CASES.values():
            (cen, nrm, uax, vax, su, sv, gam), meta = o3.cylinder_facets(a, L, (0, 0, 5), (0, 1, 0), F)
            self.assertLessEqual(su.max(), LAM / 4 + 1e-12)
            self.assertAlmostEqual(float((su * sv).sum()), 2 * math.pi * a * L, places=9)    # full lateral area
            np.testing.assert_allclose(np.linalg.norm(nrm, axis=1), 1, atol=1e-12)
            np.testing.assert_allclose((nrm * uax).sum(1), 0, atol=1e-12)
            np.testing.assert_allclose((nrm * vax).sum(1), 0, atol=1e-12)
            # facet centres lie on the cylinder surface
            r = np.linalg.norm((cen - np.array([0, 0, 5]))[:, [0, 2]], axis=1)
            np.testing.assert_allclose(r, a, atol=1e-12)

    def test_cull_towards_sensor_keeps_forward_unchanged(self):
        a, L = CASES["rifle_barrel"]
        full, mf = o3.cylinder_facets(a, L, (0, 0, 20), (0, 1, 0), F)
        cull, mc = o3.cylinder_facets(a, L, (0, 0, 20), (0, 1, 0), F, toward=(0, 0, -1))
        self.assertLess(mc["n_facets"], 0.6 * mf["n_facets"])
        c = cfg_at(20.0)
        np.testing.assert_allclose(m.forward(full, c), m.forward(cull, c), rtol=1e-4)

    def test_arbitrary_axis_direction_is_rotation_invariant(self):
        a, L = CASES["rifle_barrel"]
        ref = cyl_sigma(a, L, R_FAR)
        for ax in ((1, 0, 0), (1, 1, 0), (1, -2, 0)):
            self.assertLess(abs(db(cyl_sigma(a, L, R_FAR, axis0=ax) / ref)), 0.05)


class BroadsideRCS(unittest.TestCase):
    def test_broadside_matches_2_pi_a_L2_over_lambda(self):
        for name, (a, L) in CASES.items():
            err = db(cyl_sigma(a, L, R_FAR) / (2 * math.pi * a * L ** 2 / LAM))
            self.assertLess(abs(err), 1.5, f"{name}: {err:+.2f} dB")
            self.assertLess(abs(err), 0.25, f"{name}: {err:+.2f} dB (expected ~0.05 dB: finite ka only)")

    def test_near_field_matches_direct_line_integral(self):
        """At 100 m the 70 cm shaft is inside its Fraunhofer distance (255 m); facets must reproduce the
        spherical-wave line integral of the same PO surface current (the far-field formula is then wrong)."""
        def line(L, R, th, n=20001):
            z = np.linspace(-L / 2, L / 2, n); s = np.array([0, math.cos(th), math.sin(th)])
            P = np.array([0, 0, R]) + z[:, None] * s; r = np.linalg.norm(P, axis=1)
            cl = np.sqrt(np.clip(1 - ((P @ s) / r) ** 2, 0, 1))
            return abs(np.trapezoid(np.sqrt(cl) * np.exp(-2j * K * r) / r ** 2, z)) ** 2
        a, L = CASES["umbrella_shaft"]
        R = 100.0
        far = 2 * math.pi * a * L ** 2 / LAM
        sim0 = cyl_sigma(a, L, R)
        self.assertGreater(abs(db(sim0 / far)), 0.8)            # the far-field formula really is off here ...
        for Rn in (25.0, 100.0):                                 # ... and the facets match the exact PO line integral in absolute terms
            self.assertLess(abs(db(cyl_sigma(a, L, Rn) / (far * line(L, Rn, 0.0) * Rn ** 4 / L ** 2))), 0.2)
        for th in (0.0, 0.1 * math.asin(LAM / (2 * L)), 0.5 * math.asin(LAM / (2 * L))):
            ratio = (cyl_sigma(a, L, R, tilt=th) / sim0) / (line(L, R, th) / line(L, R, 0.0))
            self.assertLess(abs(db(ratio)), 0.1)                 # ... but the facets track the exact integral


class TiltResponse(unittest.TestCase):
    def test_tilt_matches_sinc2_and_first_null(self):
        for name, (a, L) in CASES.items():
            th0 = math.asin(LAM / (2 * L))
            ths = np.linspace(0, 2.0 * th0, 41)                  # through the first sidelobe
            sig = np.array([cyl_sigma(a, L, R_FAR, tilt=t) for t in ths])
            rel = sig / sig[0]
            ref = np.sinc(K * L * np.sin(ths) / math.pi) ** 2 * np.cos(ths)
            err = db(rel[ref > 0.01] / ref[ref > 0.01])           # wherever the reference is above -20 dB
            self.assertLess(np.abs(err).max(), 1.0, f"{name}: max tilt error {np.abs(err).max():.2f} dB")
            fine = np.linspace(0.8 * th0, 1.2 * th0, 81)
            s_f = np.array([cyl_sigma(a, L, R_FAR, tilt=t) for t in fine])
            self.assertLess(abs(fine[np.argmin(s_f)] / th0 - 1), 0.03, f"{name}: first null off")
            self.assertLess(s_f.min() / sig[0], 10 ** -3)         # deep null (< -30 dB)
            side = db(rel[20:].max())                             # first sidelobe peak: -13.26 dB for sinc^2
            self.assertLess(abs(side + 13.26), 0.7)


class Dielectric(unittest.TestCase):
    def test_reflectance_formula(self):
        self.assertAlmostEqual(o3.dielectric_reflectance(3.0), o3.POLYMER_R, places=2)
        self.assertEqual(o3.dielectric_reflectance(1.0), 0.0)

    def test_dielectric_power_scales_with_reflectance(self):
        a, L = CASES["umbrella_shaft"]
        metal = cyl_sigma(a, L, R_FAR)
        for refl in (o3.POLYMER_R, 0.25):
            self.assertAlmostEqual(cyl_sigma(a, L, R_FAR, refl=refl) / metal, refl, places=5)


class BodyStep(unittest.TestCase):
    cfg = m.make_config("t", F, 4e9, 5.0, (8, 2, LAM / 2, LAM / 2), n_pix=8)

    def test_step_default_unchanged_and_coarse_option(self):
        a, _ = m.make_scene("none", self.cfg, 1, 2)
        b, _ = m.make_scene("none", self.cfg, 1, 2, params={"step": 0.01})
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        c, _ = m.make_scene("none", self.cfg, 1, 2, params={"step": 0.02})
        self.assertEqual(len(c[0]) * 4, len(a[0]))
        d, _ = o3.make_scene3d("none", self.cfg, 1, 2, params={"step": 0.02})
        self.assertEqual(len(d[0]), len(c[0]))


if __name__ == "__main__":
    unittest.main()
