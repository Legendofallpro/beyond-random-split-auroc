"""Study 5 gate G1 (physics/PREREGISTRATION_STUDY5.md): ground image method, gait poses, second person, new objects, bit-identity with
every factor off, and the driver's rule / plan / projection helpers."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import physics_metal as pm
from tools import physics_metal_exact as pmx
from tools import physics_model as m
from tools import physics_study4 as s4
from tools import physics_study4_geometry as geo
from tools import physics_study5 as s5
from tools import physics_study5_geometry as g5
from tools import physics_study5_metal as pm5

F = 78e9
LAM = m.C / F
needs_gpu = unittest.skipUnless(pm5.available(), "needs Apple MPS with torch.mps.compile_shader")


def point_cfg(R, ey, f=F):
    cfg = m.make_config("pt", f, 1e9, R, (1, 1, 0.001, 0.001), n_freq=1)
    cfg["freqs"] = np.array([f]); cfg["elements"] = np.array([[0.0, ey, 0.0]])
    return cfg


def point_scene(R, yT, side=0.002):
    return [np.array([[0, yT, R]]), np.array([[0, 0, -1.0]]), np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]),
            np.array([side]), np.array([side]), np.array([1.0])]


def analytic_two_ray(R, ey, yT, eps, yg=g5.GROUND_Y):
    """Complex return of a point scatterer over a plane, normalised so the direct term has the model's amplitude and phase:
    direct + 2 Gamma (cross) + Gamma^2 (double), Gamma from the incidence-angle Fresnel formulas (independent of fresnel_gamma)."""
    k = 2 * math.pi * F / m.C
    d1 = math.hypot(yT - ey, R)
    d2 = math.hypot(yT + ey - 2 * yg, R)                   # |E - T'|, T' the mirror image
    th_i = math.acos((ey + yT - 2 * yg) / d2)               # angle of incidence from the normal
    root = np.sqrt(eps - math.sin(th_i) ** 2 + 0j)
    rs = (math.cos(th_i) - root) / (math.cos(th_i) + root)
    rp = (eps * math.cos(th_i) - root) / (eps * math.cos(th_i) + root)
    G = 0.5 * (rs + rp)
    return (np.exp(-2j * k * d1) / d1 ** 2 + 2 * G * np.exp(-1j * k * (d1 + d2)) / (d1 * d2) + G ** 2 * np.exp(-2j * k * d2) / d2 ** 2) * d1 ** 2


def db(z):
    return 20 * math.log10(abs(z))


class GroundImageMethod(unittest.TestCase):
    """G1: ground image facets reproduce the analytic two-ray interference of a point scatterer over a plane within 0.5 dB."""
    EPS = (4.0, 5.0, 6.0)

    def test_fresnel_matches_incidence_angle_form(self):
        for eps in self.EPS:
            for graze_deg in (5, 12, 20, 30, 60):
                th_i = math.radians(90 - graze_deg)
                root = np.sqrt(eps - math.sin(th_i) ** 2 + 0j)
                rs = (math.cos(th_i) - root) / (math.cos(th_i) + root)
                rp = (eps * math.cos(th_i) - root) / (eps * math.cos(th_i) + root)
                self.assertAlmostEqual(float(g5.fresnel_gamma(eps, math.sin(math.radians(graze_deg)))), float(((rs + rp) / 2).real), places=12)
        self.assertTrue(-1 < g5.fresnel_gamma(5.0, 0.1) < 0)           # grazing: close to -1 (phase inversion)
        self.assertAlmostEqual(float(g5.fresnel_gamma(5.0, 1e-4)), -1.0, places=2)

    def sweep(self):
        for R in (15.0, 25.0):
            for yT in (0.1, 0.5):
                for ey in np.linspace(-0.8, 1.0, 10):
                    for eps in self.EPS:
                        yield R, float(ey), yT, eps

    def two_ray_errors(self, direct, ground_term):
        errs = []
        for R, ey, yT, eps in self.sweep():
            cfg, sc = point_cfg(R, ey), point_scene(R, yT)
            gr = dict(eps_r=eps, y_ground=g5.GROUND_Y)
            d = direct(sc, cfg)[0, 0]
            tot = d + ground_term(sc, cfg, gr)[0, 0]
            k = 2 * math.pi * F / m.C
            ref = d * analytic_two_ray(R, ey, yT, eps) * np.exp(2j * k * math.hypot(yT - ey, R))      # direct term of the model x analytic ratio
            if db(ref) - db(d) < -25:                                  # skip the deepest nulls, where dB is ill-conditioned
                continue
            errs.append(abs(db(tot) - db(ref)))
        return np.array(errs)

    def test_cpu_reference_within_half_db_of_two_ray_analytic(self):
        e = self.two_ray_errors(lambda sc, cfg: m.forward(sc, cfg), lambda sc, cfg, gr: g5.ground_forward_cpu(sc, cfg, gr))
        self.assertGreater(len(e), 100)
        self.assertLess(e.max(), 0.5, f"max error {e.max():.3f} dB")

    @needs_gpu
    def test_metal_kernel_within_half_db_of_two_ray_analytic(self):
        e = self.two_ray_errors(lambda sc, cfg: pmx.forward_metal(sc, cfg), lambda sc, cfg, gr: pm5.ground_forward_metal(sc, cfg, gr))
        self.assertGreater(len(e), 100)
        self.assertLess(e.max(), 0.5, f"max error {e.max():.3f} dB")

    def test_double_bounce_is_the_monostatic_return_of_the_mirrored_facets(self):
        """With a fixed Gamma, the double-bounce term equals m.forward of the mirror-image scene with amplitude x Gamma^2."""
        cfg = m.make_config("t", F, 4e9, 15.0, ("sparse", 1.0, 1.0), n_freq=4, scene_half=0.6, image_half=0.6, n_pix=8)
        cfg["elements"] = cfg["elements"][::37][:20]
        sc, _ = g5.make_scene_s5("rifle", cfg, 3, 4, "front_diagonal", 5.0, cull=False)
        sub = [a[::7] for a in sc]
        G = -0.7
        dbl = g5.ground_forward_cpu(sub, cfg, dict(eps_r=5.0, y_ground=g5.GROUND_Y, gamma=G), terms=("double",))
        img = m.forward(g5.mirror_scene(sub, g5.GROUND_Y, G ** 2), cfg)
        np.testing.assert_allclose(dbl, img, rtol=1e-5, atol=1e-5 * np.abs(img).max())     # m.forward keeps amplitudes in float32

    @needs_gpu
    def test_metal_matches_float64_reference_on_a_study5_scene(self):
        cfg = s4.b_cfg(2.0, 25.0)
        F_ = {"ground": dict(eps_r=5.2, y_ground=g5.GROUND_Y)}
        sc, _ = g5.make_scene_s5("rifle", cfg, 3, 4, "front_diagonal", 5.0, factors=F_)
        sc = [a[::3] for a in sc]
        ce = dict(cfg); ce["elements"] = cfg["elements"][np.sort(np.random.default_rng(0).choice(len(cfg["elements"]), 24, replace=False))]
        ref = g5.ground_forward_cpu(sc, ce, F_["ground"])
        got = pm5.ground_forward_metal(sc, ce, F_["ground"])
        self.assertLess(np.linalg.norm(got - ref) / np.linalg.norm(ref), 1e-3)
        # and with the actual array geometry at 8 m, where the grazing angle is largest
        cfg8 = s4.b_cfg(1.0, 8.0)
        sc8, _ = g5.make_scene_s5("laptop", cfg8, 5, 6, "side_leg", -7.0)
        sc8 = [a[::3] for a in sc8]
        ce8 = dict(cfg8); ce8["elements"] = cfg8["elements"][np.sort(np.random.default_rng(1).choice(len(cfg8["elements"]), 24, replace=False))]
        ref8 = g5.ground_forward_cpu(sc8, ce8, F_["ground"]); got8 = pm5.ground_forward_metal(sc8, ce8, F_["ground"])
        self.assertLess(np.linalg.norm(got8 - ref8) / np.linalg.norm(ref8), 1e-3)

    def test_ground_is_a_forward_property_scene_arrays_unchanged(self):
        cfg = s4.b_cfg(1.0, 25.0)
        a, ma = g5.make_scene_s5("rifle", cfg, 3, 4, "front_vertical", 3.0)
        b, mb = g5.make_scene_s5("rifle", cfg, 3, 4, "front_vertical", 3.0, factors={"ground": dict(eps_r=5.0, y_ground=g5.GROUND_Y)})
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        self.assertNotIn("ground", ma); self.assertEqual(mb["ground"]["eps_r"], 5.0)
        self.assertLess(g5.GROUND_Y, geo.Y_KNEE)                       # ground below the lowest modelled body point

    @needs_gpu
    def test_forward_s5_without_factors_is_the_study4_kernel(self):
        cfg = s4.b_cfg(1.0, 25.0)
        sc, meta = g5.make_scene_s5("rifle", cfg, 3, 4, "front_vertical", 3.0)
        np.testing.assert_array_equal(s5.forward_s5(sc, cfg, meta), pmx.forward_metal(sc, cfg))


class BitIdentity(unittest.TestCase):
    cfg = m.make_config("t", F, 4e9, 15.0, ("sparse", 1.0, 1.0), n_freq=16, scene_half=0.6, image_half=0.6, n_pix=20)

    def same(self, a, b):
        for x, y in zip(a[0], b[0]):
            np.testing.assert_array_equal(x, y)
            self.assertEqual(x.dtype, y.dtype)
        self.assertEqual(sorted(a[1]), sorted(b[1]))
        for k in a[1]:
            np.testing.assert_array_equal(np.asarray(a[1][k]), np.asarray(b[1][k]))

    def test_factors_off_returns_make_scene_b(self):
        for kind in geo.CLASSES_B:
            for mode in geo.MODES:
                ref = geo.make_scene_b(kind, self.cfg, 3, 4, mode, 7.0)
                for fac in (None, {}, {"ground": None, "gait": None, "second": None, "motion_err": None}):
                    self.same(g5.make_scene_s5(kind, self.cfg, 3, 4, mode, 7.0, factors=fac), ref)
        self.same(g5.make_scene_s5("rifle", self.cfg, 3, 4, "side_leg", -9.0, include_object=False),
                  geo.make_scene_b("rifle", self.cfg, 3, 4, "side_leg", -9.0, include_object=False))
        self.same(g5.make_scene_s5("rifle", self.cfg, 3, 4, "side_leg", 0.0, cull=False), geo.make_scene_b("rifle", self.cfg, 3, 4, "side_leg", 0.0, cull=False))

    def test_pipeline_copy_matches_make_scene_b_without_gait_or_second_person(self):
        """The study-5 scene pipeline (needed for the new objects and for pose / second person) reproduces make_scene_b exactly."""
        for kind in geo.CLASSES_B:
            for mode in geo.MODES:
                for yaw in (0.0, -11.0):
                    ref = geo.make_scene_b(kind, self.cfg, 5, 6, mode, yaw)
                    got = g5._pipeline(kind, self.cfg, 5, 6, mode, yaw, True, None, True, geo.DIM_JITTER, {})
                    self.same(got, ref)

    def test_ground_and_motion_only_leave_the_scene_arrays_identical(self):
        ref = geo.make_scene_b("shotgun", self.cfg, 3, 4, "front_diagonal", 4.0)
        got = g5.make_scene_s5("shotgun", self.cfg, 3, 4, "front_diagonal", 4.0, factors={"ground": {"eps_r": 4.5, "y_ground": -1.2},
                                                                                           "motion_err": {"range_m": 0.001, "seed": 3}})
        for x, y in zip(got[0], ref[0]):
            np.testing.assert_array_equal(x, y)
        self.assertIn("motion_err", got[1])

    def test_factors_off_helper(self):
        self.assertTrue(g5.factors_off(None)); self.assertTrue(g5.factors_off({"ground": None}))
        self.assertFalse(g5.factors_off({"gait": {"phase": 0.2, "sway_deg": 0.0}}))


class GaitAndSecondPerson(unittest.TestCase):
    cfg = m.make_config("t", F, 4e9, 15.0, ("sparse", 1.0, 1.0), n_freq=16, scene_half=0.6, image_half=0.6, n_pix=20)

    def test_gait_pose_function_and_draws_deterministic_per_seed(self):
        a, b = g5.gait_angles(0.3), g5.gait_angles(0.3)
        for k in ("leg", "arm"):
            np.testing.assert_array_equal(a[k], b[k])
        self.assertEqual(a["bob"], b["bob"])
        self.assertAlmostEqual(math.degrees(g5.gait_angles(0.25)["leg"][0]), 20.0); self.assertAlmostEqual(math.degrees(g5.gait_angles(0.25)["arm"][1]), 15.0)
        self.assertAlmostEqual(g5.gait_angles(0.0)["bob"], 0.02); self.assertAlmostEqual(g5.gait_angles(0.25)["bob"], -0.02)
        np.testing.assert_allclose(g5.gait_angles(0.7)["leg"][0], -g5.gait_angles(0.7)["leg"][1])      # legs in antiphase
        d1, d2, d3 = g5.draw_factors(123, 3), g5.draw_factors(123, 3), g5.draw_factors(124, 3)
        self.assertEqual(d1, d2); self.assertNotEqual(d1, d3)
        self.assertTrue(all(0 <= g["phase"] < 1 and abs(g["sway_deg"]) <= 5 for g in d1["gait"]))
        sc1 = g5.make_scene_s5("umbrella", self.cfg, 3, 4, "front_vertical", 3.0, factors={"gait": d1["gait"][0]})
        sc2 = g5.make_scene_s5("umbrella", self.cfg, 3, 4, "front_vertical", 3.0, factors={"gait": d1["gait"][0]})
        for x, y in zip(sc1[0], sc2[0]):
            np.testing.assert_array_equal(x, y)
        sc3 = g5.make_scene_s5("umbrella", self.cfg, 3, 4, "front_vertical", 3.0, factors={"gait": {"phase": 0.1, "sway_deg": 0.0}})
        sc4 = g5.make_scene_s5("umbrella", self.cfg, 3, 4, "front_vertical", 3.0, factors={"gait": {"phase": 0.2, "sway_deg": 0.0}})
        self.assertFalse(np.array_equal(sc3[0][0], sc4[0][0]))

    def test_factor_draws_ranges_and_probability(self):
        ds = [g5.draw_factors(s, 3) for s in range(400)]
        self.assertTrue(all(g5.EPS_R_RANGE[0] <= d["ground"]["eps_r"] <= g5.EPS_R_RANGE[1] for d in ds))
        frac = np.mean([d["second"] is not None for d in ds])
        self.assertTrue(0.40 < frac < 0.60, frac)
        sec = [d["second"] for d in ds if d["second"] is not None]
        self.assertTrue(all(0.3 <= abs(s["dx"]) <= 0.9 and 0.5 <= s["dz"] <= 2.0 for s in sec))
        self.assertTrue({-1, 1} == {int(np.sign(s["dx"])) for s in sec})
        self.assertTrue(all(abs(d["motion"][0]["range_m"]) < 0.012 for d in ds))
        self.assertAlmostEqual(float(np.std([d["motion"][i]["range_m"] for d in ds for i in range(3)])), g5.RANGE_ERR_SD_M, delta=0.0004)

    def test_limbs_swing_rigidly_about_their_joints_torso_only_bobs(self):
        body, bm = geo.make_body_full(self.cfg, 7)
        ns, R, rb = bm["n_skin"], bm["range_true"], bm["body_radius"]
        pose = g5.gait_angles(0.25)
        out = g5.pose_body([a.copy() for a in body], bm, pose)
        for name, (s, e) in bm["part_ranges"].items():
            sl = np.r_[s:e, ns + s:ns + e]
            if name == "torso":
                np.testing.assert_allclose(out[0][sl] - body[0][sl], np.broadcast_to([0, pose["bob"], 0], (len(sl), 3)), atol=1e-12)
                continue
            i = int(name[3:])
            H = np.array([bm["x_leg"][i], geo.Y_HIP, R + bm["leg_radius"][i]]) if name.startswith("leg") else \
                np.array([bm["x_arm"][i], geo.ARM_TOP, R + rb])
            c0, c1 = body[0][sl], out[0][sl] - np.array([0, pose["bob"], 0])
            np.testing.assert_allclose(np.linalg.norm(c1 - H, axis=1), np.linalg.norm(c0 - H, axis=1), atol=1e-9)
            np.testing.assert_allclose(np.linalg.norm(out[1][sl], axis=1), 1, atol=1e-9)
            th = pose["leg" if name.startswith("leg") else "arm"][i]
            self.assertGreater(np.abs(c1[:, 2] - c0[:, 2]).max(), 0.25 * 0.45 * abs(math.sin(th)))     # the far end moved in z
            np.testing.assert_allclose(c1[:, 0], c0[:, 0], atol=1e-12)                                   # swing is in the sagittal plane

    def test_objects_follow_the_arm_or_the_torso(self):
        # side_leg: rigid rotation of the whole object about the shoulder with the arm
        pose = g5.gait_angles(0.25)
        a, ma = geo.make_scene_b("umbrella", self.cfg, 3, 4, "side_leg", 0.0, cull=False)
        b, mb = g5.make_scene_s5("umbrella", self.cfg, 3, 4, "side_leg", 0.0, factors={"gait": {"phase": 0.25, "sway_deg": 3.0}}, cull=False)
        n = ma["n_object_facets"]
        ca, cb = a[0][-n:], b[0][-n:]
        i = 1 if np.median(ca[:, 0]) > 0 else 0
        H = np.array([ma["x_arm"][i], geo.ARM_TOP, ma["range_true"] + ma["body_radius"]])
        th = pose["arm"][i]
        y, z = ca[:, 1] - H[1], ca[:, 2] - H[2]
        exp = np.stack([ca[:, 0], H[1] + y * math.cos(th) - z * math.sin(th) + pose["bob"], H[2] + y * math.sin(th) + z * math.cos(th)], 1)
        np.testing.assert_allclose(cb, exp, atol=1e-9)
        # under coat: torso bob plus sway about the vertical torso axis
        a, ma = geo.make_scene_b("crutch", self.cfg, 3, 4, "front_vertical", 0.0, cull=False)
        n = ma["n_object_facets"]
        for sway in (0.0, 4.0):
            b, mb = g5.make_scene_s5("crutch", self.cfg, 3, 4, "front_vertical", 0.0, factors={"gait": {"phase": 0.0, "sway_deg": sway}}, cull=False)
            ca, cb = a[0][-n:], b[0][-n:]
            al = math.radians(sway)
            x, z = ca[:, 0], ca[:, 2] - ma["axis_z"]
            exp = np.stack([x * math.cos(al) + z * math.sin(al), ca[:, 1] + 0.02, -x * math.sin(al) + z * math.cos(al) + ma["axis_z"]], 1)
            np.testing.assert_allclose(cb, exp, atol=1e-9)

    def test_matched_empty_keeps_the_pose(self):
        fac = {"gait": {"phase": 0.37, "sway_deg": 2.0}}
        e, _ = g5.make_scene_s5("rifle", self.cfg, 3, 4, "side_leg", 5.0, factors=fac, include_object=False)
        n, _ = g5.make_scene_s5("none", self.cfg, 3, 99, "front_vertical", 5.0, factors=fac)
        for x, y in zip(e, n):
            np.testing.assert_array_equal(x, y)

    def spec(self, dx, dz=1.0, gait=None):
        return {"seed": 77, "dx": dx, "dz": dz, "yaw_deg": 0.0, "gait": gait}

    def test_second_person_geometry_and_shadowing(self):
        base, mb = g5.make_scene_s5("none", self.cfg, 3, 4, "front_vertical", 0.0, cull=False)
        far, mf = g5.make_scene_s5("none", self.cfg, 3, 4, "front_vertical", 0.0, factors={"second": self.spec(0.9)}, cull=False)
        near, mn = g5.make_scene_s5("none", self.cfg, 3, 4, "front_vertical", 0.0, factors={"second": self.spec(0.0)}, cull=False)
        self.assertTrue(mf["second_present"])
        self.assertEqual(mf["second_hidden_facets"], 0)                     # beside, no overlap in projection
        self.assertGreater(mn["second_hidden_facets"], 0.5 * mb["n_skin"])  # directly behind: mostly hidden by the nearer body
        body2, bm2 = geo.make_body_full(self.cfg, 77)
        added = far[0][len(base[0]):]
        np.testing.assert_allclose(added[:bm2["n_skin"]], body2[0][:bm2["n_skin"]] + np.array([0.9, 0, 1.0]), atol=1e-12)
        self.assertGreater(added[:, 2].min(), base[0][:, 2].max() - 0.2)    # the second person is farther away
        # the first person's facets are untouched
        for x, y in zip(far, base):
            np.testing.assert_array_equal(x[:len(base[0])], y)
        # deterministic, and its own gait moves it
        again, _ = g5.make_scene_s5("none", self.cfg, 3, 4, "front_vertical", 0.0, factors={"second": self.spec(0.9)}, cull=False)
        for x, y in zip(far, again):
            np.testing.assert_array_equal(x, y)
        walk, _ = g5.make_scene_s5("none", self.cfg, 3, 4, "front_vertical", 0.0, factors={"second": self.spec(0.9, gait={"phase": 0.25})}, cull=False)
        self.assertFalse(np.array_equal(walk[0], far[0]))

    def test_look_factors_respect_flags(self):
        d = g5.draw_factors(5, 3)
        self.assertEqual(g5.look_factors(d, 0, set()), {})
        f = g5.look_factors(d, 1, {"ground", "gait", "motion", "second"})
        self.assertEqual(set(f) - {"second"}, {"ground", "gait", "motion_err"})
        self.assertEqual(("second" in f), d["second"] is not None)
        self.assertEqual(set(g5.look_factors(d, 1, {"second"})), {"second"} if d["second"] is not None else set())


class MotionError(unittest.TestCase):
    def test_phase_ramp_and_noise(self):
        cfg = s4.b_cfg(1.0, 25.0)
        p0 = g5.motion_phase(cfg, {"range_m": 0.0, "seed": 5})
        p1 = g5.motion_phase(cfg, {"range_m": 0.002, "seed": 5})
        np.testing.assert_allclose(np.abs(p1), 1, atol=1e-6)
        np.testing.assert_array_equal(p1, g5.motion_phase(cfg, {"range_m": 0.002, "seed": 5}))
        self.assertFalse(np.array_equal(p0, g5.motion_phase(cfg, {"range_m": 0.0, "seed": 6})))
        x = cfg["elements"][:, 0]
        u = (x - 0.5 * (x.max() + x.min())) / (x.max() - x.min())
        ks = 2 * math.pi * cfg["freqs"] / m.C
        np.testing.assert_allclose(p1 / p0, np.exp(2j * ks[:, None] * 0.002 * u[None, :]), atol=1e-6)
        ph = np.angle(p0[0])
        self.assertAlmostEqual(float(np.degrees(np.std(ph))), g5.PHASE_SD_DEG, delta=1.0)           # white 10 deg phase noise
        self.assertTrue(np.allclose(p0, p0[0:1], atol=1e-12))                                       # shared across frequencies


class NewObjects(unittest.TestCase):
    """G1: each new object's facet area is within 1 % of the analytic area (nominal dimensions, hand-computed from the plan)."""
    NOMINAL_CM2 = {
        "golf_club": 2 * math.pi * 0.6 * 100 + 2 * (10 * 4 + 10 * 3 + 4 * 3),
        "guitar_case": 2 * (100 * 38 + 100 * 12 + 38 * 12) + 6 * 2 * math.pi * 0.05 * 65 + 4 * 2 * (3 * 2 + 3 * 1 + 2 * 1),
        "walking_stick": 2 * math.pi * 1.0 * 90 + 4 * 2 * math.pi * 1.0 * (2 * 4.0 * math.sin(math.pi / 8)),
        "hockey_stick": 2 * math.pi * 1.4 * 120 + 2 * (30 * 7 + 30 * 2 + 7 * 2),
    }

    def facet_area(self, obj, seed=1):
        arrs, fp, _ = geo.build_object_facets(obj, np.eye(3), np.array([0.0, 0.0, 5.0]), F, np.random.default_rng(seed))
        area = 0.0
        for a in arrs:
            np.testing.assert_allclose(np.linalg.norm(a[1], axis=1), 1, atol=1e-9)
            self.assertTrue(np.isfinite(np.concatenate([x.ravel() for x in a])).all())
            area += float((a[4] * a[5]).sum())
        self.assertGreater(len(fp), 0)
        return area

    def test_nominal_area_within_one_percent(self):
        for kind in g5.NEW_CLASSES:
            obj = g5.long_object_s5(kind, np.random.default_rng(0), jitter=0)
            area = self.facet_area(obj)
            self.assertAlmostEqual(area * 1e4 / self.NOMINAL_CM2[kind], 1.0, delta=0.01, msg=f"{kind}: {area * 1e4:.1f} vs {self.NOMINAL_CM2[kind]:.1f} cm^2")
            self.assertAlmostEqual(area / geo.object_area(obj), 1.0, delta=0.01)

    def test_jittered_objects(self):
        for kind in g5.NEW_CLASSES:
            for seed in range(5):
                obj = g5.long_object_s5(kind, np.random.default_rng(seed))
                area = self.facet_area(obj)
                self.assertAlmostEqual(area / geo.object_area(obj), 1.0, delta=0.01)
                self.assertTrue(0.7 < area * 1e4 / self.NOMINAL_CM2[kind] < 1.4, kind)
        a, b = g5.long_object_s5("guitar_case", np.random.default_rng(5)), g5.long_object_s5("guitar_case", np.random.default_rng(5))
        for x, y in zip(a["cyls"], b["cyls"]):
            np.testing.assert_array_equal(x["c"], y["c"])

    def test_materials_and_parts(self):
        gc = g5.long_object_s5("guitar_case", np.random.default_rng(0), 0)
        self.assertEqual(len(gc["cyls"]), 6); self.assertTrue(all(c["metal"] and abs(c["a"] - 0.0005) < 1e-12 and abs(c["L"] - 0.65) < 1e-12 for c in gc["cyls"]))
        shell = [f for f in gc["faces"] if not f["metal"]]
        self.assertEqual(len(shell), 6); self.assertTrue(all(abs(f["refl"] - g5.POLY_R) < 1e-12 for f in shell))
        self.assertEqual(len([f for f in gc["faces"] if f["metal"]]), 24)                     # 4 latches x 6 faces
        ws = g5.long_object_s5("walking_stick", np.random.default_rng(0), 0)
        self.assertEqual(len(ws["cyls"]), 5); self.assertTrue(all(c["metal"] and abs(c["a"] - 0.01) < 1e-12 for c in ws["cyls"]))
        hs = g5.long_object_s5("hockey_stick", np.random.default_rng(0), 0)
        self.assertTrue(all(not c["metal"] and c["refl"] == 0.1 for c in hs["cyls"]) and all(not f["metal"] and f["refl"] == 0.1 for f in hs["faces"]))
        gk = g5.long_object_s5("golf_club", np.random.default_rng(0), 0)
        self.assertTrue(gk["cyls"][0]["metal"] and abs(gk["cyls"][0]["a"] - 0.006) < 1e-12 and abs(gk["cyls"][0]["L"] - 1.0) < 1e-12)
        self.assertEqual(len(gk["faces"]), 6)

    def test_overall_lengths(self):
        def extent(o):
            arrs, _, _ = geo.build_object_facets(o, np.eye(3), np.zeros(3), F, np.random.default_rng(0))
            x = np.concatenate([a[0][:, 0] for a in arrs])
            return float(x.max() - x.min()) + 0.02
        self.assertTrue(0.98 <= extent(g5.long_object_s5("golf_club", np.random.default_rng(0), 0)) <= 1.06)
        self.assertTrue(0.98 <= extent(g5.long_object_s5("guitar_case", np.random.default_rng(0), 0)) <= 1.04)
        self.assertTrue(0.90 <= extent(g5.long_object_s5("walking_stick", np.random.default_rng(0), 0)) <= 1.02)
        self.assertTrue(1.46 <= extent(g5.long_object_s5("hockey_stick", np.random.default_rng(0), 0)) <= 1.54)

    def test_study4_classes_delegate_unchanged(self):
        for kind in geo.CLASSES_B[1:]:
            a, b = g5.long_object_s5(kind, np.random.default_rng(3)), geo.long_object(kind, np.random.default_rng(3))
            self.assertEqual(len(a["cyls"]), len(b["cyls"])); self.assertEqual(a["standoff"], b["standoff"])
            for x, y in zip(a["cyls"], b["cyls"]):
                np.testing.assert_array_equal(x["c"], y["c"])

    def test_scenes_for_new_classes(self):
        cfg = m.make_config("t", F, 4e9, 15.0, ("sparse", 1.0, 1.0), n_freq=16, scene_half=0.6, image_half=0.6, n_pix=20)
        for kind in g5.NEW_CLASSES:
            for mode in geo.MODES:
                a, ma = g5.make_scene_s5(kind, cfg, 3, 4, mode, 6.0)
                b, _ = g5.make_scene_s5(kind, cfg, 3, 4, mode, 6.0)
                for x, y in zip(a, b):
                    np.testing.assert_array_equal(x, y)
                np.testing.assert_allclose(np.linalg.norm(a[1], axis=1), 1, atol=1e-9)
                self.assertTrue(np.isfinite(np.concatenate([x.ravel() for x in a])).all())
                self.assertGreater(ma["n_object_facets"], 0); self.assertGreater(len(ma["footprint_xy"]), 0)
                e, me = g5.make_scene_s5(kind, cfg, 3, 4, mode, 6.0, include_object=False)
                n, _ = geo.make_scene_b("none", cfg, 3, 99, "front_vertical", 6.0)
                for x, y in zip(e, n):
                    np.testing.assert_array_equal(x, y)
        self.assertEqual(len(g5.CLASSES_S5), 12); self.assertEqual(g5.CLASSES_S5[:8], geo.CLASSES_B)


# ======================================================================================================
# Driver
# ======================================================================================================
def stage_entry(det, fa=0.1, au=0.95):
    return {"T1": {"auroc": au, "max_benign_false_alarm": fa, "false_alarm_by_class": {"umbrella": fa, "crutch": fa / 2},
                   "detectable": det, "test_sensitivity_at_val_threshold": 0.9, "leakage_masked_auroc": 0.5}}


def fake_partB(single1, cum1, single2, cum2, n_train=300, n_test=100):
    def ap(single, cum):
        return {"answer": {"single_look": {"farthest_detectable_stage": single}, "cumulative": {"farthest_detectable_stage": cum}},
                "single_look": {s: stage_entry(s == single) for s in ("25", "15", "8")},
                "cumulative": {s: stage_entry(s == cum, fa=0.12) for s in ("25", "25+15", "25+15+8")}}
    return {"meta": {"n_train": n_train, "n_test": n_test}, "aperture_1": ap(single1, cum1), "aperture_2": ap(single2, cum2)}


class ConfigurationRule(unittest.TestCase):
    def resolve(self, pb):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "partB.json").write_text(json.dumps(pb))
            return s5.resolve_configs(d)

    def test_farthest_stage_ties_to_single_look_and_fallback(self):
        r = self.resolve(fake_partB("15", "25+15", "not detectable by 8 m", "25+15+8"))
        self.assertEqual((r["1"]["kind"], r["1"]["stage"]), ("single_look", "15"))                 # tie at 15 m -> single look
        self.assertEqual((r["2"]["kind"], r["2"]["stage"]), ("cumulative", "25+15+8"))
        self.assertFalse(r["1"]["fallback_no_detectable_stage"]); self.assertFalse(r["2"]["fallback_no_detectable_stage"])
        r = self.resolve(fake_partB("8", "25+15", "not detectable by 8 m", "not detectable by 8 m"))
        self.assertEqual((r["1"]["kind"], r["1"]["stage"], r["1"]["ranges"]), ("cumulative", "25+15", [25.0, 15.0]))       # cumulative is farther
        self.assertEqual((r["2"]["kind"], r["2"]["stage"], r["2"]["fallback_no_detectable_stage"]), ("cumulative", "25+15+8", True))
        self.assertFalse(r["2"]["baseline"]["detectable"])
        r = self.resolve(fake_partB("not detectable by 8 m", "25", "25", "25"))
        self.assertEqual((r["1"]["kind"], r["1"]["stage"]), ("single_look", "25"))                  # cumulative {25} is the 25 m look

    def test_missing_or_reduced_result_is_not_guessed(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(s5.ConfigUnavailable):
                s5.resolve_configs(d)
            (Path(d) / "partB.json").write_text(json.dumps(fake_partB("15", "15", "15", "15", n_train=10, n_test=10)))
            with self.assertRaises(s5.ConfigUnavailable):
                s5.resolve_configs(d)

    def test_run_aborts_cleanly_without_partB(self):
        with tempfile.TemporaryDirectory() as d:
            for cmd in ("run", "evaluate"):
                buf = io.StringIO()
                try:
                    with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                        s5.main([cmd, "--study4-dir", d])
                finally:
                    s4._LOG["path"] = None; s4.set_kernel(pm)
                self.assertIn("ABORT", str(cm.exception)); self.assertIn("partB.json", str(cm.exception))

    def test_no_hard_coded_configuration(self):
        src = Path(s5.__file__).read_text()
        self.assertIn("partB.json", src)
        body = src.split("def resolve_configs")[1].split("def parse_config_arg")[0]
        self.assertEqual(body.count('"25+15+8"'), 1)                                   # only the prereg's no-detectable-stage fallback

    def test_smoke_options_need_root(self):
        for argv in (["smoke"], ["smoke", "--config", "1,25"], ["run", "--n-train", "10"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                s5.main(argv)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            s5.main(["run", "--config", "1,25", "--root", "/tmp/x"])                               # --config is smoke-only
        key, c = s5.parse_config_arg("2,25+15")
        self.assertEqual((key, c["ia"], c["kind"], c["ranges"]), ("2", 1, "cumulative", [25.0, 15.0]))
        self.assertEqual(s5.parse_config_arg("1,8")[1]["kind"], "single_look")
        with self.assertRaises(ValueError):
            s5.parse_config_arg("3,25")
        np.testing.assert_array_equal(s5.need_mask({"1": s5.parse_config_arg("1,25")[1], "2": s5.parse_config_arg("2,25+15")[1]}),
                                      [[True, False, False], [True, True, False]])


class PlanAndProjection(unittest.TestCase):
    def test_within_budget_runs_everything_in_factor_order(self):
        p = s5.make_plan({"F1": 3, "F2": 2, "F3": 3, "F4": 2, "Fall": 5})
        self.assertFalse(p["over_budget"]); self.assertEqual(p["order"], list(s5.ORDER_NORMAL))
        self.assertTrue(all(x["status"] == "run" for x in p["plan"]))

    def test_over_budget_fall_first_then_f2_f1_f3_f4_and_not_run_is_reported(self):
        p = s5.make_plan({"F1": 4, "F2": 3, "F3": 4, "F4": 2, "Fall": 9})                  # total 22 > 16
        self.assertTrue(p["over_budget"]); self.assertEqual(p["order"], ["Fall", "F2", "F1", "F3", "F4"])
        st = {x["run"]: x["status"] for x in p["plan"]}
        self.assertEqual(st["Fall"], "run"); self.assertEqual(st["F2"], "run")             # 9 + 3 = 12
        self.assertEqual(st["F1"], "run")                                                   # 9 + 3 + 4 = 16 <= 16
        self.assertTrue(st["F3"].startswith("not run") and st["F4"].startswith("not run"))
        p2 = s5.make_plan({"F1": 5, "F2": 3, "F3": 4, "F4": 2, "Fall": 9})
        st2 = {x["run"]: x["status"] for x in p2["plan"]}
        self.assertTrue(st2["F1"].startswith("not run") and st2["F4"].startswith("not run"))
        self.assertEqual(st2["F3"], "run")                                                  # greedy in priority order: 9 + 3 + 4 = 16

    def test_hours_formula(self):
        need = np.array([[True, False, False], [False, False, True]])
        obj, extra = np.full((2, 3), 2.0), np.full((2, 3), 3.0)
        h, per = s5.project_hours(obj, extra, need, 12, 11)
        self.assertAlmostEqual(h, 2 * (2.0 * 12 * 400 + 3.0 * 11 * 100) / 3600)
        self.assertEqual(per[0, 1], 0.0)

    def test_timings_by_pair(self):
        d = {"timing": np.zeros((4, 2, 3, 4)), "labels": np.array([0, 1, 1, 1]), "splits": np.array(["test", "train", "test", "test"])}
        d["timing"][..., 2] = 2.0; d["timing"][..., 3] = 5.0
        obj, extra = s5.timings_by_pair(d)
        np.testing.assert_allclose(obj, 2.0); np.testing.assert_allclose(extra, 3.0)


class Classification(unittest.TestCase):
    base = dict(auroc=0.95, max_benign_false_alarm=0.15, detectable=True)

    def r(self, **kw):
        return {**dict(auroc=0.95, max_benign_false_alarm=0.15, detectable=True), **kw}

    def test_break_degrade_negligible(self):
        self.assertEqual(s5.classify(self.base, self.r(detectable=False, auroc=0.93))["label"], "breaks")
        self.assertEqual(s5.classify(self.base, self.r(auroc=0.91))["label"], "degrades")              # -0.04
        self.assertEqual(s5.classify(self.base, self.r(max_benign_false_alarm=0.20))["label"], "degrades")   # +5 pp
        self.assertEqual(s5.classify(self.base, self.r(auroc=0.93, max_benign_false_alarm=0.18))["label"], "negligible")
        c = s5.classify({**self.base, "detectable": False}, self.r(detectable=False, auroc=0.9))
        self.assertEqual(c["label"], "degrades")                                                      # nothing detectable to break
        self.assertTrue(s5.classify(self.base, self.r(auroc=0.99))["improved_beyond_seed_noise"])

    def test_verdicts(self):
        cfgs = {"1": {"baseline": {"detectable": True}}, "2": {"baseline": {"detectable": False}}}
        res = {"Fall": {"apertures": {"1": {"result": {"detectable": True}}, "2": {"result": {"detectable": False}}}}}
        v = s5.verdicts(res, cfgs)
        self.assertEqual(v["1"]["verdict"], "robust in simulation"); self.assertEqual(v["2"]["verdict"], "not detectable")
        res["Fall"]["apertures"]["1"]["result"]["detectable"] = False
        self.assertEqual(s5.verdicts(res, cfgs)["1"]["verdict"], "fragile")
        self.assertEqual(s5.verdicts({}, cfgs)["1"]["verdict"], "F-all not run")


class DriverHelpers(unittest.TestCase):
    def test_paths_and_classes(self):
        self.assertEqual(s5.paths_for(None), s5.REAL)
        self.assertNotEqual(s5.paths_for("/tmp/x")["cache"], s5.REAL["cache"])
        self.assertEqual(str(s5.REAL["cache"]), "cache/physics_study5"); self.assertEqual(str(s5.REAL["out"]), "results/physics/study5")
        self.assertEqual(str(s5.REAL["log"]), "results/logs/physics_study5.log")
        self.assertEqual(len(s5.run_classes("F4")), 12); self.assertEqual(len(s5.run_classes("Fall")), 12); self.assertEqual(len(s5.run_classes("F1")), 8)
        self.assertEqual(s5.SEED_ROOT, s4.SEED_ROOT)

    def test_seeds_modes_for_new_classes(self):
        old = {s4.seed_for(4, ci, i, sp) for ci in range(8) for i in range(30) for sp in ("train", "test")}
        new = {s4.seed_for(4, ci, i, sp) for ci in range(8, 12) for i in range(30) for sp in ("train", "test")}
        self.assertEqual(len(new), 4 * 60); self.assertFalse(old & new)
        for ci in range(8, 12):
            cnt = np.bincount(s4.modes_for(ci, "train", 300), minlength=3)
            self.assertLessEqual(cnt.max() - cnt.min(), 1)
        self.assertEqual([g5.CLASSES_S5.index(k) for k in g5.NEW_CLASSES], [8, 9, 10, 11])

    def test_study4_reuse_only_for_f4_old_classes_with_exact_kernel(self):
        with tempfile.TemporaryDirectory() as d:
            for kind in geo.CLASSES_B:
                for split, st, _ in s4.block_list(3, 2):
                    p = s4.b_part(Path(d), kind, split, st); p.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(p, kernel="exact")
            self.assertTrue(s5.study4_reusable("F4", "rifle", d, 3, 2))
            self.assertFalse(s5.study4_reusable("Fall", "rifle", d, 3, 2)); self.assertFalse(s5.study4_reusable("F1", "rifle", d, 3, 2))
            self.assertFalse(s5.study4_reusable("F4", "golf_club", d, 3, 2)); self.assertFalse(s5.study4_reusable("F4", "rifle", None, 3, 2))
            self.assertEqual(s5.sim_classes("F4", d, 3, 2), list(g5.NEW_CLASSES))
            self.assertEqual(s5.n_sim("F4", d, 3, 2), (4, 4)); self.assertEqual(s5.n_sim("Fall", d, 3, 2), (12, 11))
            self.assertEqual(s5.resolve_part("x", "F4", "rifle", "train", 0, d, 3, 2), s4.b_part(Path(d), "rifle", "train", 0))
            self.assertEqual(s5.resolve_part("x", "F4", "golf_club", "train", 0, d, 3, 2), Path("x/F4/parts/B__golf_club__train000.npz"))
            np.savez(s4.b_part(Path(d), "rifle", "test", 0), kernel="spike")
            self.assertFalse(s5.study4_reusable("F4", "rifle", d, 3, 2))

    def test_noise_reference_comes_from_study4_or_aborts(self):
        need = np.ones((2, 3), bool)
        with tempfile.TemporaryDirectory() as d4, tempfile.TemporaryDirectory() as d5:
            ctx = s5.Ctx(need, pool_n=2)
            with self.assertRaises(SystemExit):
                ctx.load_study4_refs(d4, d5)
            ref = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
            (Path(d4) / "noise_ref.json").write_text(json.dumps({"kernel": "exact", "n_ref": 24, "ref": ref}))
            ctx.load_study4_refs(d4, d5)
            self.assertEqual(ctx.ref, ref)
            self.assertEqual(json.loads((Path(d5) / "noise_ref.json").read_text())["copied_from"], str(Path(d4) / "noise_ref.json"))
            (Path(d4) / "noise_ref.json").write_text(json.dumps({"kernel": "exact", "n_ref": 24, "ref": [[9.0] * 3] * 2}))
            ctx2 = s5.Ctx(need, pool_n=2); ctx2.load_study4_refs(d4, d5)
            self.assertEqual(ctx2.ref, ref)                                                    # the stored copy is reused on resume
        with tempfile.TemporaryDirectory() as d4, tempfile.TemporaryDirectory() as d5:
            (Path(d4) / "noise_ref.json").write_text(json.dumps({"kernel": "spike", "ref": ref}))
            with self.assertRaises(SystemExit):
                s5.Ctx(need).load_study4_refs(d4, d5)

    def test_stamp_blocks_a_changed_configuration(self):
        cfgs = {"1": s5.parse_config_arg("1,25")[1]}
        with tempfile.TemporaryDirectory() as d:
            s5.stamp_cache(d, "F1", cfgs); s5.stamp_cache(d, "F1", cfgs)
            with self.assertRaises(SystemExit):
                s5.stamp_cache(d, "F1", {"1": s5.parse_config_arg("1,15")[1]})
            s5.stamp_cache(d, "F2", {"1": s5.parse_config_arg("1,15")[1]})                    # other run: own stamp

    def test_cuda_backend_selection_and_non_mixing_in_study5(self):
        from tools import physics_cuda_exact as pcx
        old_pm, old_pm5, old_s4pm = s5.pm_exact, s5.pm5, s4.pm
        try:
            s5.set_backend("cuda")
            self.assertIs(s5.pm_exact, pcx)
            self.assertIs(s5.pm5, pcx)
            self.assertEqual(s4.kernel_name(), "cuda_exact")
            cfgs = {"1": s5.parse_config_arg("1,25")[1]}
            with tempfile.TemporaryDirectory() as d:
                s5.stamp_cache(d, "F1", cfgs)
                s5.set_backend("metal")
                self.assertEqual(s4.kernel_name(), "exact")
                with self.assertRaises(SystemExit):
                    s5.stamp_cache(d, "F1", cfgs)
        finally:
            s5.pm_exact, s5.pm5 = old_pm, old_pm5
            s4.set_kernel(old_s4pm)

    def test_disk_and_cache_caps(self):
        import shutil
        import types
        real = shutil.disk_usage
        shutil.disk_usage = lambda p: types.SimpleNamespace(free=10e9, total=1e12, used=1e12)
        try:
            with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
                s4.check_disk(d)
        finally:
            shutil.disk_usage = real
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "x.bin").write_bytes(b"0" * 1000)
            self.assertAlmostEqual(s5.cache_gb(d), 1e-6)
            self.assertLess(s5.check_cache_cap(d), 1)
            old = s5.CACHE_MAX_GB
            s5.CACHE_MAX_GB = 1e-7
            try:
                with self.assertRaises(SystemExit):
                    s5.check_cache_cap(d)
            finally:
                s5.CACHE_MAX_GB = old

    def test_flags_and_order_constants(self):
        self.assertEqual(s5.FLAGS["Fall"], s5.FLAGS["F1"] | s5.FLAGS["F2"] | s5.FLAGS["F3"] | s5.FLAGS["F4"])
        self.assertEqual(s5.ORDER_OVER_BUDGET, ("Fall", "F2", "F1", "F3", "F4")); self.assertEqual(s5.BUDGET_H, 16.0)

    @needs_gpu
    def test_simulate_draw_shapes_and_matched_empty(self):
        need = np.zeros((2, 3), bool); need[0, 0] = True
        ctx = s5.Ctx(need, pool_n=2)
        ctx.ref = [[1.0] * 3 for _ in range(2)]
        s4.set_kernel(pmx)
        try:
            ctx.build_pools()
            out = s5.simulate_draw("rifle", "front_diagonal", 12345, ctx, True, s5.FLAGS["Fall"])
            off = s5.simulate_draw("rifle", "front_diagonal", 12345, ctx, True, set())
            new = s5.simulate_draw("hockey_stick", "side_leg", 321, ctx, False, set())
        finally:
            s4.set_kernel(pm)
        for o in (out, off, new):
            self.assertEqual(o["L"].shape, (2, 3, 128, 128)); self.assertTrue(np.isfinite(o["L"].astype(np.float32)).all())
            self.assertTrue(np.all(o["L"][1] == 0) and np.all(o["L"][0, 1:] == 0))                  # only the needed pair is simulated
            self.assertGreater(o["timing"][0, 0, 3], 0)
        self.assertEqual(out["mask"].shape, (2, 3, 128, 128)); self.assertTrue(out["mask"][0, 0].any())
        self.assertFalse(np.array_equal(out["L"][0, 0], off["L"][0, 0]))                            # the factors change the image
        self.assertFalse(np.array_equal(out["Le"][0, 0], out["L"][0, 0]))


if __name__ == "__main__":
    unittest.main()
