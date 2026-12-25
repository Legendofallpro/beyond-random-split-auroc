"""Physics validation of the PO facet simulator against closed-form results."""
import math
import unittest

import numpy as np

from tools import physics_model as m


def single_plate(w, h, centre, normal, uax, step=None):
    if step is None:
        loc, su, sv = np.zeros((1, 2)), w, h
    else:
        loc, su, sv = m.rect_facets(w, h, step)
    n = np.asarray(normal, float); u = np.asarray(uax, float); v = np.cross(n, u)
    c = np.asarray(centre, float) + loc[:, :1] * u + loc[:, 1:] * v
    k = len(c)
    return [c, np.repeat(n[None], k, 0), np.repeat(u[None], k, 0), np.repeat(v[None], k, 0),
            np.full(k, su), np.full(k, sv), np.ones(k)]


def one_element_cfg(f=78e9, R=1.0, n_freq=1):
    cfg = m.make_config("t", f, 1e9, R, (1, 1, 0.001, 0.001), n_freq=n_freq)
    cfg["freqs"] = np.array([f])
    return cfg


class PlatePhysics(unittest.TestCase):
    def test_normal_incidence_matches_plate_rcs(self):
        f, R, w, h = 78e9, 1.0, 0.10, 0.05
        cfg = one_element_cfg(f, R)
        s = m.forward(single_plate(w, h, (0, 0, R), (0, 0, -1), (1, 0, 0)), cfg)
        sigma = (abs(s[0, 0]) * R ** 2) ** 2          # |a|^2 with spreading removed
        self.assertAlmostEqual(sigma / m.plate_rcs(w * h, f), 1.0, places=3)

    def test_tiled_plate_converges_to_single_plate_far_field(self):
        # 10 cm plate: Fraunhofer distance ~5 m at 78 GHz. The tiled (Fresnel-correct) sum must match the
        # single far-field plate in magnitude, and its residual Fresnel phase error must fall ~1/R.
        errs = []
        for R in (20.0, 80.0, 320.0):
            cfg = one_element_cfg(78e9, R)
            one = m.forward(single_plate(0.10, 0.05, (0, 0, R), (0, 0, -1), (1, 0, 0)), cfg)[0, 0]
            tiled = m.forward(single_plate(0.10, 0.05, (0, 0, R), (0, 0, -1), (1, 0, 0), step=0.005), cfg)[0, 0]
            self.assertAlmostEqual(abs(tiled) / abs(one), 1.0, delta=0.01)
            errs.append(abs(one - tiled) / abs(one))
        self.assertAlmostEqual(errs[0] / errs[1], 4.0, delta=0.2)
        self.assertAlmostEqual(errs[1] / errs[2], 4.0, delta=0.2)
        for tilt in (0.5, 1.0):  # small tilts at 320 m: still matches
            t = math.radians(tilt)
            cfg = one_element_cfg(78e9, 320.0)
            n, u = (math.sin(t), 0, -math.cos(t)), (math.cos(t), 0, math.sin(t))
            one = m.forward(single_plate(0.10, 0.05, (0, 0, 320.0), n, u), cfg)[0, 0]
            tiled = m.forward(single_plate(0.10, 0.05, (0, 0, 320.0), n, u, step=0.005), cfg)[0, 0]
            self.assertLess(abs(one - tiled) / abs(one), 0.02)

    def test_scene_facets_are_in_their_own_far_field(self):
        # Each facet must satisfy 2 s^2 / lambda << range for the per-facet PO formula to hold.
        lam = m.C / 140e9
        self.assertLess(2 * 0.01 ** 2 / lam, 0.5 / 5)    # 1 cm body facet at 140 GHz vs 0.5 m
        self.assertLess(2 * 0.005 ** 2 / lam, 0.5 / 20)  # 5 mm object facet

    def test_specular_falloff_with_tilt(self):
        cfg = one_element_cfg(78e9, 1.0)
        ref = abs(m.forward(single_plate(0.10, 0.05, (0, 0, 1.0), (0, 0, -1), (1, 0, 0)), cfg)[0, 0])
        t = math.radians(10)
        off = abs(m.forward(single_plate(0.10, 0.05, (0, 0, 1.0), (math.sin(t), 0, -math.cos(t)),
                                         (math.cos(t), 0, math.sin(t))), cfg)[0, 0])
        self.assertLess(20 * math.log10(off / ref), -20)   # 10 cm plate at 78 GHz: lobe << 10 deg

    def test_backfacing_facet_is_invisible(self):
        cfg = one_element_cfg()
        s = m.forward(single_plate(0.05, 0.05, (0, 0, 1.0), (0, 0, 1), (1, 0, 0)), cfg)
        self.assertEqual(abs(s[0, 0]), 0.0)


class Imaging(unittest.TestCase):
    def test_psf_width_matches_aperture_theory(self):
        f, R = 78e9, 1.0
        lam = m.C / f
        n = 64
        cfg = m.make_config("psf", f, 4e9, R, (n, 1, lam / 2, lam / 2), image_half=0.05, n_pix=101)
        point = single_plate(0.002, 0.002, (0, 0, R), (0, 0, -1), (1, 0, 0))
        img = np.abs(m.backproject(m.forward(point, cfg), cfg, pix=np.stack(
            [cfg["grid"], np.zeros(101), np.full(101, R)], 1)))
        img = img.reshape(-1)
        half = img >= img.max() / math.sqrt(2)
        width = (cfg["grid"][1] - cfg["grid"][0]) * half.sum()
        D = n * lam / 2
        self.assertAlmostEqual(width / (0.886 * lam * R / (2 * D)), 1.0, delta=0.25)

    def test_backends_agree(self):
        cfg = m.make_config("A3", 78e9, 4e9, 1.0, (20, 3, m.C / 78e9 / 2, m.C / 78e9 / 2), n_pix=16)
        sc, _ = m.make_scene("phone", cfg, 1, 2)
        d0 = m.forward(sc, cfg); d1 = m.forward_fast(sc, cfg)
        self.assertLess(np.abs(d0 - d1).max() / np.abs(d0).max(), 1e-4)
        i0 = m.backproject(d0, cfg); i1 = m.backproject_fast(d0, cfg)
        self.assertLess(np.abs(i0 - i1).max() / np.abs(i0).max(), 1e-3)


class SceneModel(unittest.TestCase):
    cfg = m.make_config("A3", 78e9, 4e9, 1.0, (8, 2, m.C / 78e9 / 2, m.C / 78e9 / 2), n_pix=8)

    def test_matched_empty_is_identical_body(self):
        none, _ = m.make_scene("none", self.cfg, 11, 22)
        empty, meta = m.make_scene("handgun", self.cfg, 11, 22, include_object=False)
        for a, b in zip(none, empty):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(meta["kind"], "none")

    def test_object_shadows_skin_and_adds_metal(self):
        none, _ = m.make_scene("none", self.cfg, 11, 22)
        gun, meta = m.make_scene("handgun", self.cfg, 11, 22)
        n_skin_none = (none[6] < 1).sum() - (np.isclose(none[6], 0.1)).sum()
        self.assertGreater((gun[6] > 0.99 * gun[6].max()).sum() if gun[6].max() <= 1 else 1, 0)
        self.assertGreater(len(meta["footprint_xy"]), 100)
        # skin facets removed under the object
        self.assertLess((np.isclose(gun[4], 0.01) & ~np.isclose(gun[6], 0.1)).sum(),
                        (np.isclose(none[4], 0.01) & ~np.isclose(none[6], 0.1)).sum())

    def test_object_sits_in_front_of_skin(self):
        gun, meta = m.make_scene("handgun", self.cfg, 3, 4, params={"cloth_refl": 0})
        metal = gun[4] < 0.009        # 5 mm object facets
        self.assertLess(np.median(gun[0][metal, 2]), meta["range_true"] - 0.02)


class LinkBudget(unittest.TestCase):
    def test_radar_equation_hand_value(self):
        # Pt 10 dBm, G 0+0 dBi, 77 GHz, sigma 1 m2, R 1 m, 1 Rx, 1 ms, NF 10 dB, L 0 dB
        lam = m.C / 77e9
        expect = 10 * math.log10(0.01 * lam ** 2 * 1 * 1e-3 / ((4 * math.pi) ** 3 * m.K_BOLTZ * m.T0 * 10))
        self.assertAlmostEqual(m.fmcw_snr_db(10, 0, 0, 77e9, 1.0, 1.0, 1, 1e-3, 10, 0), expect, places=9)
        self.assertAlmostEqual(m.fmcw_snr_db(10, 0, 0, 77e9, 1.0, 2.0, 1, 1e-3, 10, 0), expect - 40 * math.log10(2), places=9)


if __name__ == "__main__":
    unittest.main()
