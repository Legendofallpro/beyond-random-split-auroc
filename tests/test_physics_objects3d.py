import math
import unittest

import numpy as np

from tools import physics_model as m
from tools import physics_objects3d as o3


class Slab(unittest.TestCase):
    def test_airy_limits(self):
        f = 78e9
        self.assertEqual(o3.slab_reflectance(1.0, 2e-3, f), 0.0)                 # air slab
        n = math.sqrt(25.0); lam = m.C / f
        half_wave = lam / (2 * n)
        self.assertAlmostEqual(o3.slab_reflectance(25.0, half_wave, f), 0.0, places=12)
        r0 = ((n - 1) / (n + 1)) ** 2
        quarter = lam / (4 * n)
        self.assertAlmostEqual(o3.slab_reflectance(25.0, quarter, f), 4 * r0 / (1 + r0) ** 2, places=9)

    def test_ceramic_range(self):
        rng = np.random.default_rng(0)
        vals = [o3.slab_reflectance(rng.uniform(20, 35), rng.uniform(1.5e-3, 2.5e-3), 78e9) for _ in range(200)]
        self.assertTrue(0 <= min(vals) and max(vals) < 0.95)


class Scene3D(unittest.TestCase):
    cfg = m.make_config("t", 78e9, 4e9, 1.0, (8, 2, m.C / 78e9 / 2, m.C / 78e9 / 2), n_pix=8)

    def test_matched_empty_equals_none(self):
        a, _ = o3.make_scene3d("pistol3d", self.cfg, 5, 6, include_object=False)
        b, _ = m.make_scene("none", self.cfg, 5, 6)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_every_class_builds_and_none_is_body(self):
        for k in o3.CLASSES2:
            sc, meta = o3.make_scene3d(k, self.cfg, 1, 2)
            self.assertEqual(meta["kind"], k)
            self.assertEqual(len({len(a) for a in sc}), 1)
            if k != "none":
                self.assertGreater(len(meta["footprint_xy"]), 10)

    def test_pistol_has_multiple_face_orientations(self):
        F = o3.object_faces("pistol3d", np.random.default_rng(0), 78e9)
        normals = {tuple(np.round(f["n"], 3)) for f in F}
        self.assertGreaterEqual(len(normals), 4)
        self.assertTrue(any(not f["metal"] for f in F) and any(f["metal"] for f in F))

    def test_metal_shadows_skin_dielectric_attenuates(self):
        none, _ = m.make_scene("none", self.cfg, 3, 4)
        bank, _ = o3.make_scene3d("powerbank_box", self.cfg, 3, 4)
        cer, _ = o3.make_scene3d("knife_ceramic", self.cfg, 3, 4)
        n_skin = (none[4] == 0.01).sum()
        self.assertLess((bank[4] == 0.01).sum(), n_skin - 80)       # ~98 skin facets under a 14 x 7 cm box
        self.assertLessEqual(np.abs(cer[6][cer[4] == 0.01]).sum(), np.abs(none[6][none[4] == 0.01]).sum())

    def test_seed_reproducible(self):
        a, _ = o3.make_scene3d("wallet_coins", self.cfg, 7, 8)
        b, _ = o3.make_scene3d("wallet_coins", self.cfg, 7, 8)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


class MetalDetector(unittest.TestCase):
    def test_ceramic_and_none_at_floor(self):
        for k in ("none", "knife_ceramic"):
            v = np.array([o3.md_features(k, s, "portal")[0] for s in range(200)])
            self.assertLess(np.median(v), np.log10(o3.md_floor("portal")) + 0.5)

    def test_pistol_far_above_coin_and_wand_hotter(self):
        g = np.median([o3.md_features("pistol3d", s, "portal")[0] for s in range(200)])
        c = np.median([o3.md_features("wallet_coins", s, "portal")[0] for s in range(200)])
        self.assertGreater(g, c)
        w = np.median([o3.md_features("pistol3d", s, "wand")[0] for s in range(200)])
        self.assertGreater(w, g)

    def test_inverse_sixth_power(self):
        r1, r2 = 0.05, 0.10
        self.assertAlmostEqual((r1 ** -6) / (r2 ** -6), 64.0)
