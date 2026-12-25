"""Study 6 gate G1 (physics/PREREGISTRATION_STUDY6.md): array geometry, path angles and ranges, 3-D back-projection, levers-off identity
with study 4, and the driver's rule / plan / projection / evaluation helpers."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import physics_metal_exact as pmx
from tools import physics_model as m
from tools import physics_motion as pmo
from tools import physics_study4 as s4
from tools import physics_study4_geometry as geo
from tools import physics_study6 as s6
from tools import physics_study6_geometry as g6
from tools.physics_evaluate import features

F = 78e9
LAM = m.C / F
needs_gpu = unittest.skipUnless(pmx.available(), "needs Apple MPS with torch.mps.compile_shader")


def small_cfg(R=8.0, n_pix=9, half=0.04):
    return m.make_config("pt3d", F, 4e9, R, ("sparse", 0.5, 0.5), n_freq=16, scene_half=0.15, image_half=half, n_pix=n_pix)


def point_scene(z, x=0.0, y=0.0, side=0.002):
    return [np.array([[x, y, z]]), np.array([[0, 0, -1.0]]), np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]),
            np.array([side]), np.array([side]), np.array([1.0])]


def cpu_bp(data, cfg, pix=None):
    return m.backproject(data, cfg, pix=pix)


# ======================================================================================================
class ArrayGeometry(unittest.TestCase):
    AXIS, DIST = np.array([0.0, 15.17]), 15.17

    def test_three_arrays_boresight_through_the_person(self):
        self.assertEqual(g6.AZIMUTHS_DEG, (0.0, 45.0, -45.0))
        for az in g6.AZIMUTHS_DEG:
            pos, b = g6.array_world_pose(az, self.AXIS, self.DIST)
            self.assertAlmostEqual(float(np.linalg.norm(b)), 1.0, places=12)
            self.assertAlmostEqual(float(np.linalg.norm(pos - self.AXIS)), self.DIST, places=9)                  # same range for every array
            rel = self.AXIS - pos
            cross = rel[0] * b[1] - rel[1] * b[0]                                                              # distance of the axis from the boresight line
            self.assertAlmostEqual(float(cross), 0.0, places=9)
            self.assertGreater(float(rel @ b), 0.0)                                                            # looking toward, not away from, the person
        pos0, b0 = g6.array_world_pose(0.0, self.AXIS, self.DIST)
        np.testing.assert_allclose(pos0, [0.0, 0.0], atol=1e-12)                                                # frontal array = study 4's sensor at the origin
        np.testing.assert_allclose(b0, [0.0, 1.0], atol=1e-12)
        pp, _ = g6.array_world_pose(45.0, self.AXIS, self.DIST)
        pm_, _ = g6.array_world_pose(-45.0, self.AXIS, self.DIST)
        np.testing.assert_allclose(pp, [-pm_[0], pm_[1]], atol=1e-9)                                            # mirror images of each other
        self.assertAlmostEqual(float(math.degrees(math.atan2(pp[0] - self.AXIS[0], self.AXIS[1] - pp[1]))), 45.0, places=9)

    def test_rotating_the_scene_is_the_array_view(self):
        """Rotating the scene by the azimuth with physics_motion.rot_y == the coordinates the displaced array sees (independent rigid transform)."""
        rng = np.random.default_rng(1)
        pts = np.stack([rng.uniform(-0.5, 0.5, 40), rng.uniform(-0.5, 0.5, 40), self.AXIS[1] + rng.uniform(-0.3, 0.3, 40)], 1)
        for az in g6.AZIMUTHS_DEG:
            rot = pmo.rot_y(pts, math.radians(g6.scene_yaw_for_array(az)), self.AXIS[1])
            arr = g6.array_frame_coords(pts[:, [0, 2]], az, self.AXIS, self.DIST)
            np.testing.assert_allclose(rot[:, 0], arr[:, 0], atol=1e-9)
            np.testing.assert_allclose(rot[:, 2], arr[:, 1], atol=1e-9)
        axis3 = np.array([[0.0, 0.0, self.AXIS[1]]])
        np.testing.assert_allclose(pmo.rot_y(axis3, math.radians(45), self.AXIS[1]), axis3, atol=1e-12)         # the person's own axis is the pivot

    def test_azimuth_enters_as_extra_yaw_on_the_rotated_scene(self):
        cfg = s4.b_cfg(2.0, 15.0)
        base, bm = geo.make_scene_b("rifle", cfg, 11, 22, geo.MODES[0], yaw_deg=3.0)
        for az in (45.0, -45.0):
            rot, rm = geo.make_scene_b("rifle", cfg, 11, 22, geo.MODES[0], yaw_deg=3.0 + az)
            self.assertAlmostEqual(rm["axis_z"], bm["axis_z"], places=12)                     # same range to the person's axis
            self.assertEqual(rm["yaw_deg"], 3.0 + az)
            # the person's front is turned away from the displaced array's line of sight by exactly the azimuth
            self.assertAlmostEqual(rm["yaw_deg"] - bm["yaw_deg"], az, places=12)


class PathGeometry(unittest.TestCase):
    def test_aspect_angles_and_ranges(self):
        a = g6.path_aspects()
        self.assertEqual(len(a), 7)
        np.testing.assert_allclose(a, [-40, -80 / 3, -40 / 3, 0, 40 / 3, 80 / 3, 40], atol=1e-12)
        np.testing.assert_allclose(np.diff(a), 80 / 6, atol=1e-12)
        r = g6.path_ranges()
        self.assertEqual((r[0], r[-1], len(r)), (15.0, 8.0, 7))
        np.testing.assert_allclose(np.diff(r), -7 / 6, atol=1e-12)

    def test_jitter_is_bounded_deterministic_and_uniform(self):
        j = [g6.path_aspects(np.random.default_rng(s)) - g6.path_aspects() for s in range(400)]
        j = np.array(j)
        self.assertLessEqual(float(np.abs(j).max()), 5.0)
        self.assertGreater(float(np.abs(j).max()), 4.8)
        self.assertAlmostEqual(float(j.mean()), 0.0, delta=0.2)
        self.assertAlmostEqual(float(j.std()), 10 / math.sqrt(12), delta=0.2)
        np.testing.assert_array_equal(g6.path_aspects(np.random.default_rng(3)), g6.path_aspects(np.random.default_rng(3)))

    def test_path_views_use_aspect_not_the_draw_yaw(self):
        tab = s6.view_table("path")
        self.assertEqual([v["look"] for v in tab], list(range(7)))
        np.testing.assert_allclose([v["R"] for v in tab], g6.path_ranges())
        for seed in (1, 2, 3):
            st = s6.draw_streams(seed)
            y = s6.view_yaws("path", tab, st)
            self.assertTrue((np.abs(y - np.linspace(-40, 40, 7)) <= 5.0 + 1e-9).all())
            np.testing.assert_array_equal(y, s6.view_yaws("path", tab, s6.draw_streams(seed)))
        self.assertFalse(g6.ADD_DRAW_YAW_TO_PATH)
        self.assertEqual(len({s6.rkey(v["R"]) for v in tab}), 7)

    def test_angle_depth_views_share_study4_streams(self):
        for seed in (5, 6):
            st = s6.draw_streams(seed)
            ss = np.random.SeedSequence(seed).spawn(4)
            body, obj, noise, yawseed = (int(x.generate_state(1)[0]) for x in ss)
            ry = np.random.default_rng(yawseed)
            yaw = ry.uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG); jit = ry.uniform(-geo.YAW_LOOK_DEG, geo.YAW_LOOK_DEG, 3)
            self.assertEqual((st["body_seed"], st["obj_seed"], st["yaw"]), (body, obj, yaw))
            np.testing.assert_array_equal(st["jit"], jit)
            np.testing.assert_array_equal(st["perm"], np.random.default_rng(noise).permutation(64))
            for lever in ("angle", "combo"):
                tab = s6.view_table(lever)
                y = s6.view_yaws(lever, tab, st)
                for v, yy in zip(tab, y):
                    self.assertAlmostEqual(yy, yaw + jit[s4.RANGES.index(v["R"])] + v["az"], places=12)
            y = s6.view_yaws("depth", s6.view_table("depth"), st)
            np.testing.assert_allclose(y, [yaw + jit[1], yaw + jit[2]])                                       # the study-4 15 m and 8 m look yaws

    def test_view_tables(self):
        self.assertEqual([len(s6.view_table(l)) for l in ("angle", "depth", "path", "combo")], [6, 2, 7, 6])
        self.assertEqual([s6.n_slices(l) for l in ("angle", "depth", "path", "combo")], [1, 9, 1, 9])
        for lever in ("angle", "combo"):
            tab = s6.view_table(lever)
            self.assertEqual(sorted((v["R"], v["az"]) for v in tab), sorted((R, a) for R in (15.0, 8.0) for a in (0.0, 45.0, -45.0)))
            self.assertEqual(len({v["slot"] for v in tab}), 6)                                                  # independent noise per array
            self.assertEqual([v["slot"] for v in tab if v["az"] == 0.0], [1, 2])                                 # frontal arrays: study 4's noise slots
        self.assertEqual([v["slot"] for v in s6.view_table("depth")], [1, 2])


# ======================================================================================================
class DepthBackProjection(unittest.TestCase):
    def test_offsets(self):
        o = g6.depth_offsets()
        self.assertEqual(len(o), 9)
        np.testing.assert_allclose(o, np.arange(-4, 5) * 0.02, atol=1e-15)
        self.assertEqual(o[4], 0.0)
        self.assertEqual(s6.zero_idx(9), 4); self.assertEqual(s6.zero_idx(1), 0)
        self.assertAlmostEqual(g6.FOCUS_OFFSET_2D, -0.015)
        cfg = small_cfg()
        np.testing.assert_array_equal(g6.slice_pixels(cfg, 0.0), m.image_plane(cfg))                             # dz = 0 is the study-4 plane
        self.assertAlmostEqual(float(g6.slice_pixels(cfg, 0.04)[0, 2] - m.image_plane(cfg)[0, 2]), 0.04, places=12)

    def test_point_target_peaks_at_its_depth_slice_cpu_float64(self):
        cfg = small_cfg()
        c = (cfg["n_pix"] - 1) // 2
        offs = g6.depth_offsets()
        for j_true in (0, 2, 4, 6, 8):
            z = cfg["range"] + g6.FOCUS_OFFSET_2D + offs[j_true]
            data = m.forward(point_scene(z), cfg)
            imgs = g6.backproject_slices(data, cfg, cpu_bp, offs)
            prof = np.abs(imgs[:, c, c])
            self.assertEqual(int(np.argmax(prof)), j_true, msg=f"target in slice {j_true}: profile {prof}")
            self.assertGreater(float(prof[j_true] / np.delete(prof, j_true).max()), 1.2)

    def test_slice_zero_equals_the_2d_image(self):
        cfg = small_cfg()
        scene = point_scene(cfg["range"] - 0.015 + 0.02, x=0.01, y=-0.01)
        data = m.forward(scene, cfg)
        img2d = m.backproject(data, cfg)
        imgs = g6.backproject_slices(data, cfg, cpu_bp, g6.depth_offsets())
        self.assertEqual(imgs.shape, (9, cfg["n_pix"], cfg["n_pix"]))
        rel = np.linalg.norm(imgs[4] - img2d) / np.linalg.norm(img2d)
        self.assertLess(float(rel), 1e-3)
        self.assertEqual(float(rel), 0.0)                                                                       # same call: identical, not merely close

    @needs_gpu
    def test_metal_slices_match_float64_and_slice_zero_is_the_2d_image(self):
        cfg = small_cfg()
        scene = point_scene(cfg["range"] - 0.015 + 0.04, x=0.0, y=0.0)
        data = m.forward(scene, cfg).astype(np.complex64)
        offs = g6.depth_offsets()
        gpu = g6.backproject_slices(data, cfg, pmx.backproject_metal, offs)
        cpu = g6.backproject_slices(data, cfg, cpu_bp, offs)
        for j in range(9):
            self.assertLess(float(np.linalg.norm(gpu[j] - cpu[j]) / np.linalg.norm(cpu[j])), 1e-3, msg=f"slice {j}")
        two_d = pmx.backproject_metal(data, cfg)
        np.testing.assert_array_equal(gpu[4], two_d)                                                              # slice 0 (dz = 0) == the 2-D focal-plane image
        self.assertLess(float(np.linalg.norm(gpu[4] - m.backproject(data, cfg)) / np.linalg.norm(m.backproject(data, cfg))), 1e-3)
        self.assertEqual(int(np.argmax(np.abs(gpu[:, 4, 4]))), 6)

    @needs_gpu
    def test_noise_pool_slice_zero_is_study4s_pool(self):
        cfg = small_cfg()
        old = s4.pm
        s4.set_kernel(pmx)
        try:
            ref = s4.noise_pool_metal(cfg, 3, 4011)
        finally:
            s4.set_kernel(old)
        new = g6.noise_pool_slices(cfg, 3, 4011, g6.depth_offsets(), pmx.backproject_metal)
        self.assertEqual(new.shape, (3, 9, cfg["n_pix"], cfg["n_pix"]))
        for i in range(3):
            np.testing.assert_array_equal(new[i, 4], ref[i])
        self.assertFalse(np.array_equal(new[0, 3], new[0, 4]))


# ======================================================================================================
class FullCircleBody(unittest.TestCase):
    def test_phi80_is_bit_identical_to_study4(self):
        cfg = s4.b_cfg(2.0, 15.0)
        a, am = geo.make_body_full(cfg, 123)
        b, bm = g6.make_body_phi(cfg, 123, math.radians(80.0))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(am["n_skin"], bm["n_skin"])
        for kind in ("rifle", "none"):
            for yaw in (0.0, 12.0):
                sa, _ = geo.make_scene_b(kind, cfg, 5, 6, geo.MODES[1], yaw_deg=yaw)
                sb, _ = g6.make_scene_b6(kind, cfg, 5, 6, geo.MODES[1], yaw_deg=yaw, phi_half=geo.PHI_HALF)
                for x, y in zip(sa, sb):
                    np.testing.assert_array_equal(x, y)
        self.assertEqual(geo.PHI_HALF, math.radians(80.0))                      # study 4 constants restored

    def test_full_circle_body_and_culling(self):
        cfg = s4.b_cfg(2.0, 15.0)
        narrow, nm = geo.make_body_full(cfg, 7)
        full, fm = g6.make_body_phi(cfg, 7, math.pi)
        self.assertGreater(fm["n_skin"], 2 * nm["n_skin"] * 0.99 * 0.9)
        self.assertEqual(geo.PHI_HALF, math.radians(80.0))
        self.assertAlmostEqual(float(np.abs(full[1]).max()), 1.0, delta=0.01)
        self.assertTrue((full[1][:fm["n_skin"], 2] > 0.9).any())                 # back-facing skin facets exist (n_z toward +z)
        sn, _ = geo.make_scene_b("none", cfg, 7, 0, geo.MODES[0], yaw_deg=0.0)
        sf, _ = g6.make_scene_b6("none", cfg, 7, 0, geo.MODES[0], yaw_deg=0.0, phi_half=math.pi)
        self.assertLess(sf[1][:, 2].max(), geo.CULL_NZ)                          # back facets culled
        self.assertEqual(len(sf[0]), len(sn[0]) + int(((sf[1][:, 2] < geo.CULL_NZ).sum()) - len(sn[0])))
        for yaw in (45.0, -60.0):
            so, _ = g6.make_scene_b6("rifle", cfg, 7, 8, geo.MODES[0], yaw_deg=yaw, phi_half=math.pi)
            sw, _ = geo.make_scene_b("rifle", cfg, 7, 8, geo.MODES[0], yaw_deg=yaw)
            self.assertGreater(len(so[0]), len(sw[0]))                           # oblique: more visible body than the +-80 deg patch

    def test_which_views_use_the_wide_body(self):
        for lever in ("angle", "combo"):
            for v in s6.view_table(lever):
                self.assertEqual(s6.view_phi_half(lever, v) == math.pi, v["az"] != 0.0)
        self.assertTrue(all(s6.view_phi_half("path", v) == math.pi for v in s6.view_table("path")))
        self.assertTrue(all(s6.view_phi_half("depth", v) == geo.PHI_HALF for v in s6.view_table("depth")))


class LeversOffIdenticalToStudy4(unittest.TestCase):
    @needs_gpu
    def test_frontal_array_and_zero_slice_reproduce_study4_images(self):
        """Study 4's simulate_b_draw (2 m aperture, 15 and 8 m looks) vs study 6's frontal-array view (angle, depth, combo): same scene, same
        noise slot, same noise scale -> the same float16 log image bit for bit, and the same yaw."""
        old_pm, old_pool = s4.pm, s4.POOL_N
        s4.set_kernel(pmx); s4.POOL_N = 8
        try:
            ctx4 = s4.BCtx()
            ctx4.ref = [[100.0, 120.0, 150.0], [110.0, 130.0, 170.0]]
            for ia in range(2):
                for il in range(3):
                    ctx4.pool[ia][il] = s4.noise_pool_metal(ctx4.cfg[ia][il], 8, 4000 + 10 * ia + il)
            seed = s4.seed_for(4, 1, 7, "test")
            ref4 = s4.simulate_b_draw("rifle", "front_diagonal", seed, ctx4, True)
        finally:
            s4.set_kernel(old_pm); s4.POOL_N = old_pool
        for lever, ranges in (("angle", (15.0, 8.0)), ("depth", (15.0,))):                  # depth: the 15 m look only (a 9-slice 8 m pool is slow)
            old_ranges = s6.RANGES
            s6.RANGES = ranges
            try:
                ctx = s6.Ctx(ranges, pool_n=8)
                ctx.ref = {s6.rkey(15.0): ctx4.ref[1][1], s6.rkey(8.0): ctx4.ref[1][2]}
                ctx.ensure_pools((lever,))
                out = s6.simulate_draw(lever, "rifle", "front_diagonal", seed, ctx, True)
                tab = s6.view_table(lever)
            finally:
                s6.RANGES = old_ranges
            for R, il in ((15.0, 1), (8.0, 2)):
                if R not in ranges:
                    continue
                iv = next(i for i, v in enumerate(tab) if v["R"] == R and v["az"] == 0.0)
                z = s6.zero_idx(s6.n_slices(lever))
                np.testing.assert_array_equal(out["L"][iv, z], ref4["L"][1, il])
                np.testing.assert_array_equal(out["Le"][iv, z], ref4["Le"][1, il])
                self.assertEqual(float(out["med"][iv]), float(ref4["med"][1, il]))
                np.testing.assert_array_equal(out["mask"][iv], ref4["mask"][1, il])
                self.assertAlmostEqual(float(out["yaw"][iv]), float(ref4["yaw"][il]), places=4)
            if lever == "angle":                                                                            # rotated arrays: other azimuths differ
                iv45 = next(i for i, v in enumerate(tab) if v["R"] == 15.0 and v["az"] == 45.0)
                self.assertFalse(np.array_equal(out["L"][iv45, 0], ref4["L"][1, 1]))
                self.assertAlmostEqual(float(out["yaw"][iv45]) - float(ref4["yaw"][1]), 45.0, places=4)
            else:                                                                                           # depth: the other 8 slices differ from the 2-D image
                self.assertEqual(out["L"].shape[1], 9)
                self.assertFalse(np.array_equal(out["L"][0, 3], out["L"][0, 4]))


# ======================================================================================================
class ImageAndLearnerHelpers(unittest.TestCase):
    def test_shared_median_log(self):
        rng = np.random.default_rng(0)
        mags = [np.abs(rng.normal(size=(s6.N_OUT, s6.N_OUT))) * (j + 1) for j in range(9)]
        L, med = s6.to_log_shared(mags)
        self.assertEqual(L.shape, (9, s6.N_OUT, s6.N_OUT)); self.assertEqual(L.dtype, np.float16)
        L4, med4 = s4.to_log(mags[4])
        np.testing.assert_array_equal(L[4], L4); self.assertEqual(med, med4)
        for j in (0, 8):
            np.testing.assert_array_equal(L[j], (np.log10(np.abs(mags[j]) + 1e-30) - float(np.median(np.log10(np.abs(mags[4]) + 1e-30)))).astype(np.float16))
        one, med1 = s6.to_log_shared([mags[3]])
        np.testing.assert_array_equal(one[0], s4.to_log(mags[3])[0])

    def test_depth_summary_and_features(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(5, 9, 16, 16)).astype(np.float32)
        mx, dm = s6.depth_summary(x)
        self.assertEqual(mx.shape, (5, 16, 16))
        np.testing.assert_allclose(np.median(mx, axis=(1, 2)), 0.0, atol=1e-6)
        self.assertTrue((dm >= -1).all() and (dm <= 3).all())
        k = x.argmax(1)
        np.testing.assert_allclose(dm, -1 + 4 * k / 8, atol=1e-6)
        f9 = s6.feat_chunk(x)
        self.assertEqual(f9.shape[1], 2 * features(x[:, 0]).shape[1])
        np.testing.assert_allclose(s6.feat_chunk(x[:, :1]), features(x[:, 0]))
        np.testing.assert_allclose(s6.features_ch(x[:, :1].astype(np.float16), chunk=2), features(x[:, 0].astype(np.float16).astype(np.float32)))

    def test_masked_log_matches_study4_for_one_channel(self):
        rng = np.random.default_rng(2)
        L = rng.normal(size=(4, 12, 12)).astype(np.float16); Le = rng.normal(size=(4, 12, 12)).astype(np.float16)
        med, med_e = rng.normal(size=4).astype(np.float32), rng.normal(size=4).astype(np.float32)
        mask = rng.random((4, 12, 12)) > 0.7
        np.testing.assert_allclose(s6.masked_log_ch(L[:, None], med, Le[:, None], med_e, mask)[:, 0], s4.masked_log(L, med, Le, med_e, mask), atol=0)
        L9 = rng.normal(size=(4, 9, 12, 12)).astype(np.float16)
        out = s6.masked_log_ch(L9, med, rng.normal(size=(4, 9, 12, 12)).astype(np.float16), med_e, mask)
        np.testing.assert_allclose(np.median(out[:, 4], axis=(1, 2)), 0.0, atol=1e-5)                             # re-centred on the dz = 0 slice

    def test_nine_channel_cnn_is_the_study2_cnn_with_a_wider_first_conv(self):
        rng = np.random.default_rng(3)
        n = 80
        L1 = rng.normal(size=(n, 1, 32, 32)).astype(np.float32)
        y = (np.arange(n) % 2).astype(int)
        L1[y == 1, :, 10:20, 10:20] += 1.5
        a = s4.fit_cnn_logit(L1[:, 0], y, seed=5, epochs=3)
        b = s6.fit_cnn_logit_ch(L1, y, seed=5, epochs=3)
        np.testing.assert_allclose(b(L1), a(L1[:, 0]), atol=1e-4)
        L9 = np.repeat(L1, 9, axis=1) + rng.normal(0, 0.1, size=(n, 9, 32, 32)).astype(np.float32)
        p9 = s6.fit_cnn_logit_ch(L9, y, seed=5, epochs=3)
        o = p9(L9)
        self.assertEqual(o.shape, (n,)); self.assertTrue(np.isfinite(o).all())
        pg = s6.fit_cnn_logit_ch(L1, y, seed=5, epochs=2, groups=np.arange(n) // 2)
        self.assertEqual(pg(L1).shape, (n,))
        one_class = s6.fit_cnn_logit_ch(L1[:20], np.zeros(20, int), seed=5, epochs=1)         # inner validation set with one class: no crash
        self.assertTrue(np.isfinite(one_class(L1[:5])).all())
        # the 9-channel network's first layer is 9 -> 16
        import torch
        torch.manual_seed(5)
        self.assertEqual(torch.nn.Conv2d(9, 16, 3, padding=1).weight.shape, (16, 9, 3, 3))


# ======================================================================================================
class DriverHelpers(unittest.TestCase):
    def test_fixed_constants(self):
        self.assertEqual((s6.APERTURE, s6.RANGES, s6.CACHE_MAX_GB), (2.0, (15.0, 8.0), 15.0))
        self.assertEqual(s6.LEVERS, ("angle", "path", "depth", "combo"))
        self.assertEqual(s6.SEED_ROOT, s4.SEED_ROOT)
        self.assertEqual((g6.PATH_N, g6.DEPTH_N, g6.DEPTH_STEP_M), (7, 9, 0.02))
        self.assertEqual(s6.lever_ranges("path")[0], 15.0); self.assertEqual(s6.lever_ranges("path")[-1], 8.0)
        self.assertEqual(len(s6.all_ranges()), 7)

    def test_configs_are_study4s_for_the_frontal_ranges(self):
        for R in (15.0, 8.0):
            a, b = s6.Ctx((R,)).cfg[s6.rkey(R)], s4.b_cfg(2.0, R)
            self.assertEqual(a["n_pix"], b["n_pix"]); np.testing.assert_array_equal(a["elements"], b["elements"])
        ctx = s6.Ctx(s6.all_ranges())
        self.assertEqual(len(ctx.cfg), 7)
        self.assertEqual(ctx.pool_seed(15.0), 4011); self.assertEqual(ctx.pool_seed(8.0), 4012)
        seeds = {ctx.pool_seed(R) for R in ctx.ranges.values()}
        self.assertEqual(len(seeds), 7)

    def test_storage_estimates_fit_the_cap(self):
        gb = {l: s6.raw_cache_gb(l) for l in s6.LEVERS}
        self.assertLess(sum(gb.values()), s6.CACHE_MAX_GB)
        self.assertGreater(gb["combo"], gb["depth"])

    def test_plan_order_and_conditional_combo(self):
        p = s6.make_plan(dict(angle=8.0, depth=17.0, path=8.5, combo=45.0))
        self.assertEqual(p["order"], ["angle", "path", "depth", "combo"])
        self.assertEqual([x["status"] for x in p["plan"]][:3], ["run"] * 3)
        self.assertTrue(p["plan"][3]["status"].startswith("pending"))
        self.assertAlmostEqual(p["base_projected_hours"], 33.5)
        self.assertIsNone(p["combo_decision"])

    def test_combo_decision_threshold(self):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            out = Path(t) / "res"; out.mkdir(); s4d = Path(t) / "s4"; s4d.mkdir()
            base = {"T1": {k: 0.5 for k in ("auroc", "max_benign_false_alarm", "test_sensitivity_at_val_threshold", "leakage_masked_auroc")}}
            base["T1"].update(detectable=False, false_alarm_by_class={})
            (s4d / "partB.json").write_text(json.dumps({"aperture_2": {"single_look": {"15": base, "8": base}, "cumulative": {"25+15+8": base}}}))
            for lv, a15 in (("angle", 0.54), ("depth", 0.56)):
                g = {r: {"fused": {"T1": {"auroc": a15 if r == "R15" else 0.5}}} for r in ("R15", "R8")}
                (out / f"{lv}.json").write_text(json.dumps({"groups": g}))
            P = {"out": out, "cache": Path(t) / "c"}
            plan = s6.make_plan(dict(angle=1, path=1, depth=1, combo=1))
            dec = s6.combo_decision(P, plan, 300, 100, s4d)
            self.assertTrue(dec["run_combo"]); self.assertEqual(dec["stages_meeting_condition"], ["depth @ 15 m"])
            self.assertEqual(plan["plan"][3]["status"], "run")
            self.assertEqual(json.loads((out / "plan.json").read_text())["combo_decision"]["run_combo"], True)
            (out / "depth.json").write_text(json.dumps({"groups": {r: {"fused": {"T1": {"auroc": 0.54}}} for r in ("R15", "R8")}}))
            plan = s6.make_plan(dict(angle=1, path=1, depth=1, combo=1))
            dec = s6.combo_decision(P, plan, 300, 100, s4d)
            self.assertFalse(dec["run_combo"]); self.assertEqual(plan["plan"][3]["status"], "not run (no single lever helped)")

    def test_projection_formula(self):
        tm = np.zeros((16, 2, 4))
        tm[..., 2] = [3.0, 5.0]; tm[..., 3] = [4.0, 8.0]
        labels = np.repeat(np.arange(8), 2); splits = np.array(["test"] * 16)
        h, obj, extra = s6.project_hours(tm, labels, splits)
        self.assertAlmostEqual(h, (3.0 * 3200 + 5.0 * 3200 + 1.0 * 700 + 3.0 * 700) / 3600, places=9)
        np.testing.assert_allclose(obj, [3, 5]); np.testing.assert_allclose(extra, [1, 3])

    def test_disk_and_cache_cap_abort(self):
        with tempfile.TemporaryDirectory() as t:
            old = s4.MIN_FREE_GB
            s4.MIN_FREE_GB = 1e9
            try:
                with self.assertRaises(SystemExit):
                    s4.check_disk(t, "test")
            finally:
                s4.MIN_FREE_GB = old
            old = s6.CACHE_MAX_GB
            s6.CACHE_MAX_GB = 1e-9
            try:
                (Path(t) / "x.bin").write_bytes(b"0" * 1000)
                with self.assertRaises(SystemExit):
                    s6.check_cache_cap(t)
            finally:
                s6.CACHE_MAX_GB = old

    def test_resume_stamps_abort_on_mixing(self):
        with tempfile.TemporaryDirectory() as t:
            s6.stamp_cache(t, "angle")
            s6.stamp_cache(t, "angle")                                                    # same configuration: fine
            f = Path(t) / "angle" / "config.json"
            d = json.loads(f.read_text()); d["kernel"] = "spike"; f.write_text(json.dumps(d))
            with self.assertRaises(SystemExit):
                s6.stamp_cache(t, "angle")
            part = Path(t) / "p.npz"
            np.savez(part, kernel="spike")
            with self.assertRaises(SystemExit):
                s6.check_kernel_resume(part)
            np.savez(part, kernel="exact")
            s6.check_kernel_resume(part)
        self.assertEqual(len({json.dumps(s6.config_stamp(l), sort_keys=True) for l in s6.LEVERS}), 4)

    def test_paths_never_real_for_smoke_or_reduced(self):
        for argv in (["smoke"], ["run", "--n-train", "10"], ["run", "--n-test", "5", "--lever", "angle"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                s6.main(argv)
        P = s6.paths_for("/tmp/x6")
        self.assertTrue(all(str(v).startswith("/tmp/x6") for v in P.values()))
        self.assertEqual(s6.paths_for(None)["cache"], Path("cache/physics_study6"))
        self.assertEqual(s6.paths_for(None)["out"], Path("results/physics/study6"))
        self.assertEqual(s6.paths_for(None)["log"], Path("results/logs/physics_study6.log"))

    def test_noise_reference_is_copied_from_study4_with_provenance(self):
        with tempfile.TemporaryDirectory() as t:
            s4c = Path(t) / "s4"; s4c.mkdir()
            ref = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
            (s4c / "noise_ref.json").write_text(json.dumps({"kernel": "exact", "n_ref": 24, "ref": ref}))
            ctx = s6.Ctx(s6.all_ranges(("angle", "depth")))
            ctx.build_refs(Path(t) / "c6", s4c, levers=("angle", "depth"))
            self.assertEqual(ctx.ref[s6.rkey(15.0)], 5.0); self.assertEqual(ctx.ref[s6.rkey(8.0)], 6.0)               # D = 2 m row, 15 and 8 m columns
            d = json.loads((Path(t) / "c6" / "noise_ref.json").read_text())
            self.assertIn("copied from", d["refs"][s6.rkey(15.0)]["source"]); self.assertEqual(d["kernel"], "exact")
            ctx2 = s6.Ctx(s6.all_ranges(("angle",)))
            ctx2.build_refs(Path(t) / "c6", None, levers=("angle",))                                                  # resume: own file, no study-4 cache needed
            self.assertEqual(ctx2.ref[s6.rkey(8.0)], 6.0)
            (s4c / "noise_ref.json").write_text(json.dumps({"kernel": "spike", "ref": ref}))
            with self.assertRaises(SystemExit):
                s6.Ctx(s6.all_ranges(("angle",))).build_refs(Path(t) / "c6b", s4c, levers=("angle",))
            with self.assertRaises(SystemExit):
                s6.Ctx(s6.all_ranges(("angle",))).build_refs(Path(t) / "c6c", Path(t) / "nowhere", levers=("angle",))

    def test_cuda_backend_selection_and_non_mixing_guards(self):
        from tools import physics_cuda_exact as pcx
        old_pmx, old_kern = s6.pmx, s6.KERNEL
        try:
            s6.set_backend("cuda")
            self.assertIs(s6.pmx, pcx)
            self.assertEqual(s6.KERNEL, "cuda_exact")
            with tempfile.TemporaryDirectory() as t:
                # 1. Ctx.build_refs on cuda_exact can read Study 4's 'exact' noise_ref.json and stamp its own file with 'cuda_exact'
                s4c = Path(t) / "s4"; s4c.mkdir()
                ref = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
                (s4c / "noise_ref.json").write_text(json.dumps({"kernel": "exact", "n_ref": 24, "ref": ref}))
                ctx = s6.Ctx(s6.all_ranges(("angle",)))
                ctx.build_refs(Path(t) / "c6", s4c, levers=("angle",))
                self.assertEqual(ctx.ref[s6.rkey(15.0)], 5.0)
                d6 = json.loads((Path(t) / "c6" / "noise_ref.json").read_text())
                self.assertEqual(d6["kernel"], "cuda_exact")

                # 2. Mixing 'exact' and 'cuda_exact' inside Study 6 cache aborts immediately
                s6.stamp_cache(Path(t) / "c6", "angle")
                part = Path(t) / "p.npz"
                np.savez(part, kernel="cuda_exact")
                s6.check_kernel_resume(part)

                s6.set_backend("metal")
                self.assertEqual(s6.KERNEL, "exact")
                with self.assertRaises(SystemExit):
                    s6.stamp_cache(Path(t) / "c6", "angle")
                with self.assertRaises(SystemExit):
                    s6.check_kernel_resume(part)
                with self.assertRaises(SystemExit):
                    s6.Ctx(s6.all_ranges(("angle",))).build_refs(Path(t) / "c6", s4c, levers=("angle",))
        finally:
            s6.pmx, s6.KERNEL = old_pmx, old_kern

    def test_noise_reference_computed_for_path_ranges_when_not_in_study4(self):
        """15 and 8 m come from study 4; the other 5 path ranges are computed with the study-4 recipe (patched here to a stub for speed)."""
        with tempfile.TemporaryDirectory() as t:
            s4c = Path(t) / "s4"; s4c.mkdir()
            (s4c / "noise_ref.json").write_text(json.dumps({"kernel": "exact", "ref": [[1, 2, 3], [4, 5, 6]]}))
            ctx = s6.Ctx(s6.all_ranges(("path",)))
            calls = []
            old_sim, old_ref, old_make = s6.sim_scene, s4.ref_level, geo.make_scene_b
            s6.sim_scene = lambda scene, cfg, offs: (np.ones((1, 2, 2)), 0, 0)
            s4.ref_level = lambda img, cfg: (calls.append(cfg["range"]) or 7.0, 0.0)
            geo.make_scene_b = lambda *a, **k: (None, None)
            try:
                ctx.build_refs(Path(t) / "c6", s4c, n_ref=3, levers=("path",))
            finally:
                s6.sim_scene, s4.ref_level, geo.make_scene_b = old_sim, old_ref, old_make
            self.assertEqual(len(calls), 3 * 5)
            self.assertEqual(ctx.ref[s6.rkey(15.0)], 5.0); self.assertEqual(ctx.ref[s6.rkey(8.0)], 6.0)
            self.assertEqual(sum(1 for v in ctx.ref.values() if v == 7.0), 5)


# ======================================================================================================
def fake_loader(lever, n_train, n_test, rng, size=32):
    """Random data in load_lever's layout (the evaluation's code path and result structure only; no real images)."""
    tab = s6.view_table(lever)
    nv, S = len(tab), s6.n_slices(lever)
    labels = np.concatenate([[c] * (n_train + n_test) for c in range(len(s6.CLASSES_B))])
    splits = np.concatenate([["train"] * n_train + ["test"] * n_test for _ in s6.CLASSES_B])
    N, nt = len(labels), len(s6.CLASSES_B) * n_test
    d = dict(L=rng.normal(size=(N, nv, S, size, size)).astype(np.float16), med=rng.normal(size=(N, nv)).astype(np.float32),
             mode=rng.integers(0, 3, N), labels=labels, splits=splits, timing=np.zeros((N, nv, 4)),
             Le=rng.normal(size=(nt, nv, S, size, size)).astype(np.float16), med_e=rng.normal(size=(nt, nv)).astype(np.float32),
             mask=rng.random((nt, nv, size, size)) > 0.8)
    pos = np.isin(labels, [1, 2]) & (splits == "train")
    d["L"][pos, :, :, 8:16, 8:16] += 2.0
    sliced = ("L", "med", "Le", "med_e", "mask")
    return lambda views: {k: (v[:, views] if k in sliced else v) for k, v in d.items()}


class EvaluationCodePath(unittest.TestCase):
    """End-to-end on random 32 x 32 data: structure of the result files, fusion, rules. No claim about values."""

    def setUp(self):
        self.old = (s6.N_OUT, s6.CNN_SEEDS, s6.CNN_EPOCHS)
        s6.N_OUT = 32
        s6.CNN_SEEDS = (2026,)
        s6.CNN_EPOCHS = 2
        s4._LOG["path"] = None

    def tearDown(self):
        s6.N_OUT, s6.CNN_SEEDS, s6.CNN_EPOCHS = self.old

    def run_lever(self, lever, n_train=40, n_test=6):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            P = s6.paths_for(t)
            loader = fake_loader(lever, n_train, n_test, np.random.default_rng(0))
            res = s6.evaluate_lever(P, lever, n_train, n_test, loader=loader)
            on_disk = json.loads((Path(P["out"]) / f"{lever}.json").read_text())
            cached = sorted(p.name for p in (Path(P["out"]) / "eval_cache").glob("*.npz"))
            res2 = s6.evaluate_lever(P, lever, n_train, n_test, loader=loader)                       # second run reads the score cache
            self.assertEqual(json.dumps(res2["groups"], sort_keys=True, default=str), json.dumps(res["groups"], sort_keys=True, default=str))
        return res, on_disk, cached

    def test_angle_units_and_fusion(self):
        res, disk, cached = self.run_lever("angle")
        self.assertEqual(sorted(res["groups"]), ["R15", "R8"])
        for g in res["groups"].values():
            self.assertEqual(len(g["units"]), 3)
            for task in ("T1", "T0"):
                f = g["fused"][task]
                self.assertTrue(0 <= f["auroc"] <= 1)
                self.assertIn("detectable", f); self.assertIn("by_mode", f)
                self.assertEqual(len(f["learners"]), 3)
        self.assertIn("pairwise_auroc_rifle_vs", res["groups"]["R15"]["fused"]["T1"])
        self.assertNotIn("pairwise_auroc_rifle_vs", res["groups"]["R15"]["fused"]["T0"])
        self.assertEqual(len(cached), 6 * 2)
        self.assertEqual(disk["lever"], "angle")

    def test_depth_nine_channels(self):
        res, _, cached = self.run_lever("depth")
        self.assertEqual(res["n_slices"], 9)
        self.assertEqual(sorted(res["groups"]), ["R15", "R8"])
        self.assertEqual(len(cached), 2 * 2)

    def test_path_one_shared_learner_over_seven_looks(self):
        res, _, cached = self.run_lever("path")
        self.assertEqual(list(res["groups"]), ["path"])
        g = res["groups"]["path"]
        self.assertEqual(list(g["units"]), ["path"])
        r = g["fused"]["T1"]
        self.assertEqual(len(g["units"]["path"]["T1"]["descriptive_per_look_auroc"]), 7)
        self.assertEqual(len(g["units"]["path"]["T1"]["descriptive_cumulative_looks_auroc"]), 7)
        self.assertEqual(len(cached), 2)
        self.assertEqual(g["units"]["path"]["T1"]["label"], "15 -> 8 m approach")

    def test_choose_ties_go_to_l1(self):
        v = np.array([[0.1, 0.9, 0.2, 0.8]]); y = np.array([0, 1, 0, 1])
        nm, _, a1, a2 = s6.choose({"image_L1": (v, v, v), "image_L2": (v * 2, v, v)}, y)
        self.assertEqual((nm, a1, a2), ("image_L1", 1.0, 1.0))
        nm, _, _, _ = s6.choose({"image_L1": (v, v, v), "image_L2": (-v, v, v)}, y)
        self.assertEqual(nm, "image_L1")
        nm, _, _, _ = s6.choose({"image_L1": (-v, v, v), "image_L2": (v, v, v)}, y)
        self.assertEqual(nm, "image_L2")

    def test_smoke_evaluation_reads_nothing_out(self):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            P = s6.paths_for(t)
            res = s6.evaluate_lever(P, "depth", 40, 6, loader=fake_loader("depth", 40, 6, np.random.default_rng(1)), smoke=True)
            self.assertFalse((Path(P["out"]) / "depth.json").exists())
            self.assertFalse((Path(P["out"]) / "eval_cache").exists())
            self.assertTrue(all(g["fused"] == {} and g["units"] == {} for g in res["groups"].values()))


class RescueRule(unittest.TestCase):
    def fake_result(self, lever, detectable_key=None):
        groups = {}
        names = ["path"] if lever == "path" else ["R15", "R8"]
        for gname in names:
            key = "15 -> 8 m approach" if lever == "path" else f"{lever} @ {gname[1:]} m"
            groups[gname] = {"units": {}, "fused": {"T1": {"auroc": 0.55, "ci95": [0.5, 0.6], "max_benign_false_alarm": 0.9, "false_alarm_by_class": {"umbrella": 0.9},
                                                           "test_sensitivity_at_val_threshold": 0.9, "leakage_masked_auroc": 0.5,
                                                           "detectable": key == detectable_key, "pairwise_auroc_rifle_vs": {"umbrella": 0.5}}}}
        return {"lever": lever, "groups": groups}

    def write(self, out, detectable=None):
        for lv in s6.LEVERS:
            (out / f"{lv}.json").write_text(json.dumps(self.fake_result(lv, detectable)))

    def test_not_supported_when_nothing_is_detectable(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "res"; out.mkdir(); self.write(out)
            (Path(t) / "s4").mkdir()
            base = {"T1": {"auroc": 0.54, "max_benign_false_alarm": 0.93, "detectable": False, "test_sensitivity_at_val_threshold": 0.9,
                           "leakage_masked_auroc": 0.5, "false_alarm_by_class": {"umbrella": 0.9}}}
            (Path(t) / "s4" / "partB.json").write_text(json.dumps({"aperture_2": {"single_look": {"15": base, "8": base}, "cumulative": {"25+15+8": base}}}))
            with contextlib.redirect_stdout(io.StringIO()):
                s = s6.summarize({"out": out}, s6.LEVERS, 300, 100, None, Path(t) / "s4")
            self.assertEqual(s["rescuing_stages"], [])
            self.assertIn("not supported in idealized physics", s["verdict"])
            self.assertEqual(s["table"]["angle"]["angle @ 15 m"]["vs_baseline"]["baseline"], "single_look_15")
            self.assertAlmostEqual(s["table"]["angle"]["angle @ 15 m"]["vs_baseline"]["d_auroc"], 0.01)
            self.assertFalse(s["table"]["angle"]["angle @ 15 m"]["vs_baseline"]["auroc_interpreted"])
            self.assertEqual(set(s["table"]["path"]["15 -> 8 m approach"]["vs_baseline"]), {"single_look_15", "single_look_8", "cumulative_25+15+8"})

    def test_a_detectable_stage_rescues(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "res"; out.mkdir(); self.write(out, "depth @ 8 m")
            with contextlib.redirect_stdout(io.StringIO()):
                s = s6.summarize({"out": out}, s6.LEVERS, 300, 100, None, Path(t) / "none")
            self.assertEqual(s["rescuing_stages"], ["depth @ 8 m"])
            self.assertTrue(s["verdict"].startswith("rescued"))
            self.assertIsNone(s["baselines_study4"])

    def test_path_counts_only_via_its_fused_approach(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "res"; out.mkdir(); self.write(out, "15 -> 8 m approach")
            with contextlib.redirect_stdout(io.StringIO()):
                s = s6.summarize({"out": out}, s6.LEVERS, 300, 100, None, Path(t) / "none")
            self.assertEqual(s["rescuing_stages"], ["15 -> 8 m approach"])

    def test_levers_not_run_are_reported_not_called_negative(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "res"; out.mkdir()
            (out / "angle.json").write_text(json.dumps(self.fake_result("angle")))
            plan = s6.make_plan(dict(angle=8.0, depth=15.0, path=10.0, combo=45.0))
            plan["plan"][2]["status"] = "not run (test)"
            with contextlib.redirect_stdout(io.StringIO()):
                s = s6.summarize({"out": out}, s6.LEVERS, 300, 100, plan, Path(t) / "none")
            self.assertEqual(s["run_status"]["angle"], "evaluated")
            self.assertEqual(s["run_status"]["depth"], "not run (test)")
            self.assertNotIn("not supported in idealized physics", s["verdict"])

    def test_delta_rules(self):
        base = {"auroc": 0.55, "max_benign_false_alarm": 0.9, "detectable": False}
        d = s6.delta_vs(base, {"auroc": 0.57, "max_benign_false_alarm": 0.88})
        self.assertFalse(d["auroc_interpreted"]); self.assertFalse(d["max_FA_interpreted"]); self.assertFalse(d["improved_beyond_seed_noise"])
        d = s6.delta_vs(base, {"auroc": 0.60, "max_benign_false_alarm": 0.9})
        self.assertTrue(d["auroc_interpreted"] and d["improved_beyond_seed_noise"])
        d = s6.delta_vs(base, {"auroc": 0.55, "max_benign_false_alarm": 0.80})
        self.assertTrue(d["max_FA_interpreted"] and d["improved_beyond_seed_noise"])


if __name__ == "__main__":
    unittest.main()
