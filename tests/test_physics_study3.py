import math
import unittest

import numpy as np

from tools import physics_model as m
from tools import physics_objects3d as o3
from tools import physics_study3 as s3
from tools.physics_configs import image_snr_db
from tools.physics_motion import rot_y, rotate_scene


CFG = m.make_config("t", 78e9, 4e9, 1.0, (8, 2, m.C / 78e9 / 2, m.C / 78e9 / 2), n_freq=4, n_pix=8)


class BodyReflectance(unittest.TestCase):
    def test_default_unchanged(self):
        for kind in ("none", "pistol3d"):
            a, ma = o3.make_scene3d(kind, CFG, 5, 6)
            b, mb = o3.make_scene3d(kind, CFG, 5, 6, params={"body_refl": None})
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(ma["skin_reflectance"], mb["skin_reflectance"])
        a, _ = m.make_scene("phone", CFG, 3, 4)
        b, _ = m.make_scene("phone", CFG, 3, 4, params={"tilt_sd": m.FACET_TILT_SD_DEG})
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_changes_only_body_contribution(self):
        R = 0.04
        a, ma = o3.make_scene3d("pistol3d", CFG, 5, 6)
        b, mb = o3.make_scene3d("pistol3d", CFG, 5, 6, params={"body_refl": R})
        self.assertEqual(mb["skin_reflectance"], R)
        self.assertEqual(len({len(x) for x in a}), 1)
        for i in range(6):                                   # geometry, normals, sizes identical
            np.testing.assert_array_equal(a[i], b[i])
        n_skin = 900                                         # 30 cm patch at 1 cm facets
        t_amp = 10 ** (-ma["cloth_loss_db"] / 20)
        ga, gb = a[6], b[6]
        diff = ga != gb
        # only (unshadowed or dielectric-shadowed) body facets change, by exactly sqrt(R / default draw)
        np.testing.assert_allclose(gb[diff] / ga[diff], math.sqrt(R / ma["skin_reflectance"]), rtol=1e-12)
        self.assertLessEqual(diff.sum(), n_skin)
        self.assertGreater(diff.sum(), 700)
        self.assertGreater((~diff).sum(), n_skin)            # clothing layer (900) and object facets untouched
        sn, _ = o3.make_scene3d("none", CFG, 5, 6, params={"body_refl": R})
        np.testing.assert_allclose(sn[6][:n_skin], math.sqrt(R) * t_amp)             # unshadowed body = sqrt(R) * clothing
        np.testing.assert_array_equal(ga[n_skin:], gb[n_skin:])                    # clothing layer and object untouched
        self.assertTrue(np.any(ga[:n_skin] != gb[:n_skin]))

    def test_other_draws_identical_across_R(self):
        _, m1 = o3.make_scene3d("keys", CFG, 9, 10, params={"body_refl": 0.15})
        _, m2 = o3.make_scene3d("keys", CFG, 9, 10, params={"body_refl": 0.04})
        for k in ("range_true", "body_radius", "cloth_loss_db", "object_centre"):
            self.assertEqual(m1[k], m2[k])

    def test_simulate3d_default_matches_params_none(self):
        pool = m.noise_pool(CFG, 2, 1)
        a, _, _ = o3.simulate3d("knife_metal", CFG, 42, 50.0, pool)
        b, _, _ = o3.simulate3d("knife_metal", CFG, 42, 50.0, pool, params=None)
        np.testing.assert_array_equal(a, b)


class Rotation(unittest.TestCase):
    def test_rigid(self):
        scene, meta = o3.make_scene3d("pistol3d", CFG, 1, 2)
        axis_z = meta["range_true"] + s3.AXIS_BEHIND_SURFACE_M
        ang = math.radians(10)
        rs = rotate_scene(scene, ang, axis_z)
        rng = np.random.default_rng(0)
        i, j = rng.integers(0, len(scene[0]), (2, 200))
        np.testing.assert_allclose(np.linalg.norm(scene[0][i] - scene[0][j], axis=1),
                                   np.linalg.norm(rs[0][i] - rs[0][j], axis=1), atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(rs[1], axis=1), np.linalg.norm(scene[1], axis=1), atol=1e-12)
        np.testing.assert_allclose((scene[1][i] * scene[1][j]).sum(1), (rs[1][i] * rs[1][j]).sum(1), atol=1e-12)
        # normals rotated about the vertical axis: y component kept, x-z angle turned by exactly the look angle
        np.testing.assert_allclose(rs[1][:, 1], scene[1][:, 1], atol=1e-12)
        d = np.arctan2(rs[1][:, 0], rs[1][:, 2]) - np.arctan2(scene[1][:, 0], scene[1][:, 2])
        d = (d + np.pi) % (2 * np.pi) - np.pi
        self.assertLess(np.abs(np.abs(d) - ang).max(), 1e-9)
        np.testing.assert_allclose(rs[0][:, 1], scene[0][:, 1])                       # vertical axis: y unchanged

    def test_zero_look_is_unrotated(self):
        scene, meta = o3.make_scene3d("knife_ceramic", CFG, 3, 4)
        axis_z = meta["range_true"] + s3.AXIS_BEHIND_SURFACE_M
        for a, b in zip(scene, rotate_scene(scene, 0.0, axis_z)):
            np.testing.assert_allclose(a, b, atol=1e-12)
        np.testing.assert_allclose(rot_y(meta["footprint_xyz"], 0.0, axis_z), meta["footprint_xyz"], atol=1e-12)

    def test_look_noise_indices(self):
        idx = s3.look_noise_indices(12345, 64, s3.LOOK_ANGLES_DEG)
        self.assertEqual(idx[1], 12345 % 64)                    # 0 deg look = study-2 noise unit
        self.assertEqual(len(set(idx)), 3)

    def test_zero_look_image_equals_study2_path(self):
        pool = m.noise_pool(CFG, 8, 1)
        img_a, _, _ = o3.simulate3d("keys", CFG, 77, 50.0, pool, obj_offset=0.04)
        img_b, _, _ = s3.simulate_looks("keys", CFG, 77, 50.0, pool, (0.0,), False, 0.02)
        np.testing.assert_allclose(np.abs(img_a), img_b, rtol=1e-5, atol=1e-6 * np.abs(img_a).max())

    def test_footprint_xyz_matches_xy(self):
        _, meta = o3.make_scene3d("pistol3d", CFG, 1, 2)
        np.testing.assert_array_equal(meta["footprint_xyz"][:, :2], meta["footprint_xy"])


class PMR(unittest.TestCase):
    def test_scale_invariance(self):
        rng = np.random.default_rng(1)
        img = rng.normal(size=(3, 20, 20)) + 1j * rng.normal(size=(3, 20, 20))
        np.testing.assert_allclose(s3.pmr_batch(img), s3.pmr_batch(37.5 * img), rtol=1e-12)
        np.testing.assert_allclose(s3.pmr_batch(img), s3.pmr_batch(np.abs(img) * 0.01), rtol=1e-12)

    def test_value(self):
        a = np.ones((1, 10, 10)); a[0, 0, 0] = 100.0
        self.assertAlmostEqual(s3.pmr_batch(a)[0], np.percentile(a, 99) / 1.0)

    def test_snr_helper_matches_study1_formula(self):
        self.assertAlmostEqual(s3.b1_snr_db(0.4), image_snr_db("B1", 1.0), places=9)


class Splits(unittest.TestCase):
    def test_validation_indices_240_299(self):
        labels = np.repeat(np.arange(9), 400)
        splits = np.tile(np.r_[np.full(300, "train"), np.full(100, "test")], 9)
        roles = s3.split_roles(labels, splits, 300)
        for c in range(9):
            r = roles[labels == c]
            self.assertTrue(np.all(r[:240] == "fit"))
            self.assertTrue(np.all(r[240:300] == "val"))
            self.assertTrue(np.all(r[300:] == "test"))
        self.assertEqual(s3.val_start(300), 240)

    def test_threshold_from_validation_only(self):
        sv = np.arange(100, dtype=float); yv = np.ones(100, int)
        res = s3._learner_result(sv, np.array([5.0, 20.0, 95.0, 80.0]), np.array([0.0, 0, 0, 0]), yv,
                                 np.array([1, 0, 1, 1]), np.array(["w", "keys", "w", "w"]))
        self.assertAlmostEqual(res["val_threshold"], np.quantile(sv, 0.10))
        self.assertAlmostEqual(res["test_sensitivity_at_val_threshold"], 2 / 3)
        self.assertEqual(res["false_alarm_by_class"], {"keys": 1.0})


class Paths(unittest.TestCase):
    def test_smoke_never_real(self):
        for scale in (0.05, 0.5, 2.0, 0.999):
            d = s3.dirs_for(scale)
            self.assertNotEqual(d["cache"], s3.REAL_DIRS["cache"])
            self.assertNotEqual(d["out"], s3.REAL_DIRS["out"])
            self.assertIn("smoke", str(d["cache"])); self.assertIn("smoke", str(d["out"]))
        self.assertEqual(s3.dirs_for(1.0), s3.REAL_DIRS)
        self.assertNotEqual(s3.SMOKE_DIRS["cache"], s3.REAL_DIRS["cache"])
        self.assertNotEqual(s3.SMOKE_DIRS["out"], s3.REAL_DIRS["out"])


class Decisions(unittest.TestCase):
    def test_part_a_rules(self):
        def sim(vals):   # vals[R] -> {class: mean}
            return {k: np.array([[vals[R][k]] * 4 for R in s3.R_VALUES]) for k in s3.PART_A_CLASSES}
        vals = {0.615: dict(none=10, knife_metal=11, knife_ceramic=10.5, pistol3d=12),
                0.15: dict(none=10, knife_metal=20, knife_ceramic=15, pistol3d=30),
                0.04: dict(none=10, knife_metal=50, knife_ceramic=30, pistol3d=90)}
        real = {k: {b: np.full(3, v) for b in range(5)} for k, v in dict(none=10, knife_metal=20, knife_ceramic=15, pistol3d=30).items()}
        out = s3.part_a_decisions(sim(vals), real)
        self.assertEqual(out["best_R"], 0.15)
        self.assertIn("transfer_discount", out)
        self.assertEqual(out["ordering_agrees_at"], [0.615, 0.15, 0.04])
        self.assertFalse(out["no_R_reproduces_ordering"])
        self.assertTrue(out["sim"]["0.15"]["ordering_agrees"])


if __name__ == "__main__":
    unittest.main()
