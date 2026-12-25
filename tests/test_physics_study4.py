"""Study 4 gate G1 (physics/PREREGISTRATION_STUDY4.md): new geometry, old code bit-identical, driver helpers."""
import hashlib
import json
import math
import subprocess
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from tools import physics_metal as pm
from tools import physics_metal_exact as pmx
from tools import physics_model as m
from tools import physics_objects3d as o3
from tools import physics_study4 as s4
from tools import physics_study4_geometry as geo
from tools.physics_configs import image_snr_db
from tools.physics_evaluate import fit_cnn, fit_logreg

ROOT = Path(__file__).resolve().parents[1]
F = 78e9
LAM = m.C / F


# ---- helpers copied from the study-4 spike's cylinder test (same far-field method) ------------------
def cfg_at(R):
    cfg = m.make_config("cyl", F, 1e9, R, (1, 1, 0.001, 0.001), n_freq=1)
    cfg["freqs"] = np.array([F])
    return cfg


def plate_power(R, side=0.10):
    sc = [np.array([[0, 0, R]]), np.array([[0, 0, -1.0]]), np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]),
          np.array([side]), np.array([side]), np.array([1.0])]
    return abs(m.forward(sc, cfg_at(R))[0, 0]) ** 2, m.plate_rcs(side ** 2, F)


def old_hashes(mm, oo):
    """SHA-256 over seeded make_scene / make_scene3d / forward outputs (the same script produced the constants below from HEAD)."""
    cfg = mm.make_config("t", 78e9, 4e9, 2.0, (8, 2, mm.C / 78e9 / 2, mm.C / 78e9 / 2), n_freq=4, n_pix=8)
    out = {}
    h = hashlib.sha256()
    for i, k in enumerate(mm.CLASSES):
        sc, meta = mm.make_scene(k, cfg, 10 + i, 20 + i)
        for a in sc:
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(repr(sorted((kk, vv) for kk, vv in meta.items() if kk != "footprint_xy")).encode())
        h.update(np.ascontiguousarray(meta["footprint_xy"]).tobytes())
    out["make_scene"] = h.hexdigest()
    h = hashlib.sha256()
    for i, k in enumerate(oo.CLASSES2):
        sc, meta = oo.make_scene3d(k, cfg, 30 + i, 40 + i)
        for a in sc:
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(np.ascontiguousarray(meta["footprint_xy"]).tobytes())
        h.update(np.ascontiguousarray(meta["footprint_xyz"]).tobytes())
    sc, meta = oo.make_scene3d("pistol3d", cfg, 5, 6, params={"step": 0.02, "body_refl": 0.2})
    for a in sc:
        h.update(np.ascontiguousarray(a).tobytes())
    out["make_scene3d"] = h.hexdigest()
    h = hashlib.sha256()
    for k in ("keys", "pistol3d", "none"):
        sc, _ = oo.make_scene3d(k, cfg, 7, 8)
        h.update(np.ascontiguousarray(mm.forward(sc, cfg)).tobytes())
    out["forward"] = h.hexdigest()
    return out


# Freeze the pre-Study-4 sources, rather than Mac-specific floating-point bytes.
# Linux libm/NumPy may differ by an ulp with identical source and seeds. The
# same-runtime HEAD comparison below still requires bit-identical outputs;
# physics_cuda_gate.py separately checks cross-backend numerical agreement.
# SHA-256 values are from commit 6c0bb73cae3c323520ddd26573cfda6eae1e1658.
FROZEN_SOURCE_HASHES = {
    "tools/physics_model.py": "e590e82e1a62021c2c8b38f9d3830bd96d4adb57a65cc92b26db9bacdcc0143b",
    "tools/physics_objects3d.py": "577c4f621dd6813165ddef1aa2ab706a523b320bd41e3d42c74ff6556ccc02f9",
}


def _git_head(path):
    r = subprocess.run(["git", "show", f"HEAD:./{path}"], capture_output=True, text=True, cwd=ROOT, timeout=30)
    if r.returncode:
        raise unittest.SkipTest(f"git show failed: {r.stderr.strip()[:80]}")
    return r.stdout


class OldCodeBitIdentical(unittest.TestCase):
    def test_legacy_sources_match_frozen_baseline(self):
        for path, expected in FROZEN_SOURCE_HASHES.items():
            with self.subTest(path=path):
                self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected)

    def test_hashes_equal_git_head_modules(self):
        head_m = types.ModuleType("head_physics_model")
        exec(compile(_git_head("tools/physics_model.py"), "head_model", "exec"), head_m.__dict__)
        head_o = types.ModuleType("head_physics_objects3d"); head_o.__package__ = "tools"
        exec(compile(_git_head("tools/physics_objects3d.py"), "head_objects3d", "exec"), head_o.__dict__)
        head_o.m = head_m
        self.assertEqual(old_hashes(head_m, head_o), old_hashes(m, o3))

    def test_part_a_old_classes_delegate_unchanged(self):
        cfg = m.make_config("t", 78e9, 4e9, 1.0, (8, 2, LAM / 2, LAM / 2), n_freq=4, n_pix=8)
        for k in o3.CLASSES2:
            a, _ = geo.make_scene_a(k, cfg, 5, 6)
            b, _ = o3.make_scene3d(k, cfg, 5, 6, obj_offset=0.04)
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)


class BodyFull(unittest.TestCase):
    cfg = m.make_config("t", F, 4e9, 15.0, ("sparse", 1.0, 1.0), n_freq=16, scene_half=0.6, image_half=0.6, n_pix=20)

    def test_deterministic_per_seed(self):
        a, ma = geo.make_body_full(self.cfg, 7)
        b, mb = geo.make_body_full(self.cfg, 7)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(ma["skin_reflectance"], mb["skin_reflectance"])
        c, _ = geo.make_body_full(self.cfg, 8)
        self.assertFalse(np.array_equal(a[0], c[0]))

    def test_torso_draws_match_make_scene(self):
        _, mf = geo.make_body_full(self.cfg, 7)
        _, mo = m.make_scene("none", self.cfg, 7, 0)
        for k in ("range_true", "skin_reflectance", "cloth_loss_db", "body_radius"):
            self.assertEqual(mf[k], mo[k])

    def test_geometry_and_unit_normals(self):
        a, meta = geo.make_body_full(self.cfg, 3)
        for i in (1, 2):                                                       # normals and u-axes (v-axis = n x u as in make_scene)
            np.testing.assert_allclose(np.linalg.norm(a[i], axis=1), 1, atol=1e-9)
        self.assertEqual(len({len(x) for x in a}), 1)
        ns = meta["n_skin"]
        self.assertEqual(len(a[0]), 2 * ns)                                   # one clothing facet per skin facet
        self.assertTrue(np.isfinite(np.concatenate([x.ravel() for x in a])).all())
        skin = a[0][:ns]
        self.assertAlmostEqual(skin[:, 1].min(), geo.Y_KNEE, delta=0.011); self.assertAlmostEqual(skin[:, 1].max(), geo.Y_TOP, delta=0.011)
        self.assertGreater(skin[:, 0].max() - skin[:, 0].min(), 0.45)          # shoulders / arms: about 0.5 m wide
        self.assertTrue(0.07 <= min(meta["leg_radius"]) and max(meta["leg_radius"]) <= 0.09)
        self.assertTrue(0.04 <= min(meta["arm_radius"]) and max(meta["arm_radius"]) <= 0.05)
        self.assertTrue(0.02 <= meta["leg_gap"] <= 0.06)
        self.assertTrue(all(0.0 <= g <= 0.08 for g in meta["arm_gap"]))
        np.testing.assert_allclose(skin[:, 2][a[1][:ns, 2] < 0].min(), meta["range_true"], atol=0.01)   # front surface at the true range
        r = meta["part_ranges"]
        self.assertEqual(r["torso"][0], 0); self.assertEqual(r["arm1"][1], ns)

    def test_step_is_one_cm(self):
        a, meta = geo.make_body_full(self.cfg, 3)
        self.assertTrue(np.all(a[4] == 0.01))
        np.testing.assert_allclose(a[5], 0.01, rtol=1e-9)

    def test_clothing_amplitude_and_skin_amplitude(self):
        a, meta = geo.make_body_full(self.cfg, 3)
        ns = meta["n_skin"]
        np.testing.assert_allclose(a[6][:ns], math.sqrt(meta["skin_reflectance"]) * 10 ** (-meta["cloth_loss_db"] / 20))
        np.testing.assert_allclose(a[6][ns:], math.sqrt(m.CLOTH_POWER_REFLECTANCE))


class ObjectGeometry(unittest.TestCase):
    """Unit normals and total facet area within 1 % of the analytic area for every new object (nominal dimensions)."""
    NOMINAL_CM2 = {   # hand-computed from the preregistered dimensions (ASSUMED polymer handle r 1.2 x 12 cm for the umbrella)
        "rifle": 2 * math.pi * 0.95 * 41 + 2 * math.pi * 2.0 * 30 + 2 * (20 * 8 + 20 * 3 + 8 * 3) + 2 * (7 * 18 + 7 * 2.5 + 18 * 2.5) + 2 * (25 * 10 + 25 * 4 + 10 * 4),
        "shotgun": 2 * math.pi * 1.1 * 48 + 2 * math.pi * 1.1 * 45 + 2 * (22 * 7 + 22 * 3.5 + 7 * 3.5) + 2 * (35 * 12 + 35 * 4 + 12 * 4),
        "umbrella": 2 * math.pi * 0.4 * 80 + 8 * 2 * math.pi * 0.1 * 55 + 2 * math.pi * 1.2 * 12,
        "crutch": 2 * math.pi * 1.1 * 100 + 2 * (10 * 6 + 10 * 3 + 6 * 3),
        "tripod": 3 * 2 * math.pi * 1.2 * 60 + 2 * (8 * 6 + 8 * 6 + 6 * 6),
        "laptop": 2 * (33 * 23 + 33 * 1.6 + 23 * 1.6),
        "water_bottle": 2 * math.pi * 3.5 * 25,
        "chromebook": 2 * (29 * 20 + 29 * 1.8 + 20 * 1.8) + 2 * (25 * 17 + 25 * 0.1 + 17 * 0.1) + 2 * (20 * 6 + 20 * 0.6 + 6 * 0.6),
        "binder_rings": 2 * (25 * 3 + 25 * 0.1 + 3 * 0.1) + 3 * 2 * math.pi * 0.15 * 1.9 * math.radians(270),
        "compact_umbrella": 2 * math.pi * 0.5 * 25 + 8 * 2 * math.pi * 0.1 * 22,
    }

    def facets(self, obj, seed=1):
        return geo.build_object_facets(obj, np.eye(3), np.array([0.0, 0.0, 5.0]), F, np.random.default_rng(seed))

    def check(self, kind, obj, nominal=True):
        arrs, fp, sh = self.facets(obj)
        area = 0.0
        for a in arrs:
            np.testing.assert_allclose(np.linalg.norm(a[1], axis=1), 1, atol=1e-9)        # unit normals
            self.assertTrue(np.isfinite(np.concatenate([x.ravel() for x in a])).all())
            area += float((a[4] * a[5]).sum())
        self.assertAlmostEqual(area / geo.object_area(obj), 1.0, delta=0.01, msg=kind)
        if nominal:
            self.assertAlmostEqual(area * 1e4 / self.NOMINAL_CM2[kind], 1.0, delta=0.01, msg=f"{kind}: {area * 1e4:.1f} vs {self.NOMINAL_CM2[kind]:.1f} cm^2")
        self.assertGreater(len(fp), 0)

    def test_part_b_objects_nominal(self):
        for kind in geo.CLASSES_B[1:]:
            self.check(kind, geo.long_object(kind, np.random.default_rng(0), jitter=0))

    def test_part_b_objects_jittered(self):
        for kind in geo.CLASSES_B[1:]:
            for seed in range(3):
                obj = geo.long_object(kind, np.random.default_rng(seed))
                self.check(kind, obj, nominal=False)
                ratio = geo.object_area(obj) * 1e4 / self.NOMINAL_CM2[kind]
                self.assertTrue(0.75 < ratio < 1.30, f"{kind}: area ratio {ratio:.2f}")      # +-10 % per dimension

    def test_part_a_objects(self):
        for kind in geo.PART_A_NEW:
            self.check(kind, geo.part_a_object(kind, np.random.default_rng(0)))

    def test_jitter_bounds_and_determinism(self):
        for seed in range(20):
            o = geo.long_object("rifle", np.random.default_rng(seed))
            r_bar, L_bar = o["cyls"][0]["a"], o["cyls"][0]["L"]
            self.assertTrue(0.0095 * 0.9 - 1e-12 <= r_bar <= 0.0095 * 1.1 + 1e-12)
            self.assertTrue(0.41 * 0.9 - 1e-12 <= L_bar <= 0.41 * 1.1 + 1e-12)
        a, b = geo.long_object("tripod", np.random.default_rng(5)), geo.long_object("tripod", np.random.default_rng(5))
        for x, y in zip(a["cyls"], b["cyls"]):
            np.testing.assert_array_equal(x["c"], y["c"])

    def test_overall_lengths_and_materials(self):
        def extent(o):                                              # along the object's long axis (x with G = identity), from facets
            arrs, fp, _ = geo.build_object_facets(o, np.eye(3), np.zeros(3), F, np.random.default_rng(0))
            x = np.concatenate([a[0][:, 0] for a in arrs])
            return float(x.max() - x.min()) + 0.02                  # facet centres sit up to one segment (2 cm) inside the ends
        self.assertTrue(0.83 <= extent(geo.long_object("rifle", np.random.default_rng(0), 0)) <= 0.90)
        self.assertTrue(0.95 <= extent(geo.long_object("shotgun", np.random.default_rng(0), 0)) <= 1.02)
        sg = geo.long_object("shotgun", np.random.default_rng(0), 0)
        self.assertTrue(any(abs(f["refl"] - geo.WOOD_R) < 1e-12 and not f["metal"] for f in sg["faces"]))
        rf = geo.long_object("rifle", np.random.default_rng(0), 0)
        self.assertTrue(any(abs(f["refl"] - o3.POLYMER_R) < 1e-12 for f in rf["faces"]))
        self.assertEqual(sum(1 for c in geo.long_object("umbrella", np.random.default_rng(0))["cyls"] if c["a"] < 0.0015), 8)   # 8 ribs

    def test_rifle_barrel_far_field_within_0p25_db(self):
        """Barrel alone through the study-4 object path, 2 km, plate-ratio method of the spike's cylinder test."""
        nominal = geo.long_object("rifle", np.random.default_rng(0), 0)
        bar = nominal["cyls"][0]
        self.assertAlmostEqual(bar["a"], 0.0095); self.assertAlmostEqual(bar["L"], 0.41)
        R = 2000.0
        G = np.stack([[0, 1.0, 0], [-1.0, 0, 0], [0, 0, 1.0]], 1)                  # gun axis a -> world y
        obj = dict(cyls=[dict(bar, c=np.zeros(3))], faces=[])
        arrs, _, _ = geo.build_object_facets(obj, G, np.array([0, 0, R]), F, np.random.default_rng(0))
        p_plate, sig_plate = plate_power(R)
        sigma = abs(m.forward(arrs[0], cfg_at(R))[0, 0]) ** 2 / p_plate * sig_plate
        ref = 2 * math.pi * bar["a"] * bar["L"] ** 2 / LAM
        self.assertLess(abs(10 * math.log10(sigma / ref)), 0.25)


@unittest.skipUnless(pm.available(), "needs Apple MPS with torch.mps.compile_shader")
class ExactKernel(unittest.TestCase):
    """Opt-in precise kernel (physics_metal_exact): far tighter than the spike kernel at 25 m, same interface."""
    cfg = m.make_config("t", F, 4e9, 25.0, ("sparse", 2.0, 2.0), n_freq=16, scene_half=0.6, image_half=0.6, n_pix=8)

    def test_forward_and_backproject_match_float64_closely(self):
        sc, _ = geo.make_scene_b("laptop", self.cfg, 3, 4, "side_leg", 5.0)
        E = self.cfg["elements"]
        ce = dict(self.cfg); ce["elements"] = E[np.sort(np.random.default_rng(0).choice(len(E), 24, replace=False))]
        ref = m.forward(sc, ce)
        e_x, e_s = (np.linalg.norm(f(sc, ce) - ref) / np.linalg.norm(ref) for f in (pmx.forward_metal, pm.forward_metal))
        self.assertLess(e_x, 1e-4); self.assertLess(e_x, e_s / 5)
        data = pm.forward_metal(sc, self.cfg)
        pix = m.image_plane(self.cfg)[np.sort(np.random.default_rng(1).choice(len(m.image_plane(self.cfg)), 64, replace=False))]
        ref_b = m.backproject(data, self.cfg, pix=pix)
        e_bx = np.linalg.norm(pmx.backproject_metal(data, self.cfg, pix=pix) - ref_b) / np.linalg.norm(ref_b)
        self.assertLess(e_bx, 1e-4)

    def test_kernel_stamp_blocks_mixing(self):
        with tempfile.TemporaryDirectory() as d:
            part = Path(d) / "x.npz"
            np.savez(part, kernel="spike")
            s4.check_kernel_resume(part)                                   # same kernel: fine
            s4.set_kernel(pmx)
            try:
                with self.assertRaises(SystemExit):
                    s4.check_kernel_resume(part)
            finally:
                s4.set_kernel(pm)
        self.assertEqual(s4.kernel_name(), "spike")


class SceneB(unittest.TestCase):
    cfg = m.make_config("t", F, 4e9, 15.0, ("sparse", 1.0, 1.0), n_freq=16, scene_half=0.6, image_half=0.6, n_pix=20)

    def test_deterministic_and_unit_normals(self):
        for kind in geo.CLASSES_B:
            a, ma = geo.make_scene_b(kind, self.cfg, 3, 4, "front_diagonal", 7.0)
            b, mb = geo.make_scene_b(kind, self.cfg, 3, 4, "front_diagonal", 7.0)
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_allclose(np.linalg.norm(a[1], axis=1), 1, atol=1e-9)
            self.assertTrue(np.isfinite(np.concatenate([x.ravel() for x in a])).all())
            self.assertEqual(len({len(x) for x in a}), 1)
        c, _ = geo.make_scene_b("rifle", self.cfg, 3, 5, "front_diagonal", 7.0)
        d, _ = geo.make_scene_b("rifle", self.cfg, 3, 4, "front_diagonal", 7.0)
        self.assertFalse(len(c[0]) == len(d[0]) and np.array_equal(c[0], d[0]))

    def test_matched_empty_is_the_same_body(self):
        for kind in ("rifle", "umbrella"):
            e, me = geo.make_scene_b(kind, self.cfg, 3, 4, "side_leg", -9.0, include_object=False)
            n, mn = geo.make_scene_b("none", self.cfg, 3, 99, "front_vertical", -9.0)
            for x, y in zip(e, n):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(me["kind"], "none")
            self.assertEqual(len(me["footprint_xy"]), 0)

    def test_modes_coat_loss_and_footprint(self):
        for kind in geo.CLASSES_B[1:]:
            for mode in geo.MODES:
                _, meta = geo.make_scene_b(kind, self.cfg, 3, 4, mode, 0.0)
                if mode in geo.UNDER_COAT:
                    self.assertTrue(geo.COAT_LOSS_DB[0] <= meta["coat_db"] <= geo.COAT_LOSS_DB[1])
                else:
                    self.assertEqual(meta["coat_db"], 0.0)
                self.assertGreater(len(meta["footprint_xy"]), 0)
                self.assertGreater(meta["n_object_facets"], 0)

    def test_metal_object_shadows_skin(self):
        none, _ = geo.make_scene_b("none", self.cfg, 3, 4, "front_vertical", 0.0)
        rifle, meta = geo.make_scene_b("rifle", self.cfg, 3, 4, "front_vertical", 0.0, cull=False)
        none_nc, _ = geo.make_scene_b("none", self.cfg, 3, 4, "front_vertical", 0.0, cull=False)
        self.assertLess(len(rifle[0]) - meta["n_object_facets"], len(none_nc[0]))   # some skin facets removed behind the metal

    def test_side_leg_object_is_outside_the_torso(self):
        _, meta = geo.make_scene_b("rifle", self.cfg, 3, 4, "side_leg", 0.0)
        xs = meta["footprint_xy"][:, 0]
        self.assertGreater(np.abs(np.median(xs)), 0.12)

    def test_yaw_is_rigid_rotation_about_the_body_axis(self):
        a, ma = geo.make_scene_b("none", self.cfg, 3, 4, "front_vertical", 0.0, cull=False)
        b, mb = geo.make_scene_b("none", self.cfg, 3, 4, "front_vertical", 20.0, cull=False)
        self.assertEqual(len(a[0]), len(b[0]))
        np.testing.assert_allclose(a[0][:, 1], b[0][:, 1], atol=1e-12)
        ra = np.hypot(a[0][:, 0], a[0][:, 2] - ma["axis_z"]); rb_ = np.hypot(b[0][:, 0], b[0][:, 2] - ma["axis_z"])
        np.testing.assert_allclose(ra, rb_, atol=1e-9)

    def test_cull_does_not_change_forward(self):
        full, _ = geo.make_scene_b("rifle", self.cfg, 3, 4, "front_diagonal", 25.0, cull=False)
        cull, _ = geo.make_scene_b("rifle", self.cfg, 3, 4, "front_diagonal", 25.0, cull=True)
        self.assertLess(len(cull[0]), len(full[0]))
        E = self.cfg["elements"]
        cfg = dict(self.cfg); cfg["elements"] = E[np.r_[0, 1, len(E) // 2, len(E) - 2, len(E) - 1]]   # corners and centre of the aperture
        a, b = m.forward(full, cfg), m.forward(cull, cfg)
        self.assertLess(np.linalg.norm(a - b) / np.linalg.norm(a), 1e-4)

    def test_part_a_new_classes(self):
        cfg = m.make_config("a", F, 4e9, 1.0, ("sparse", 0.4, 0.4), n_freq=16, n_pix=40)
        for kind in geo.PART_A_NEW:
            a, ma = geo.make_scene_a(kind, cfg, 3, 4)
            b, _ = geo.make_scene_a(kind, cfg, 3, 4)
            e, _ = geo.make_scene_a(kind, cfg, 3, 4, include_object=False)
            n, _ = o3.make_scene3d("none", cfg, 3, 4)
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)
            for x, y in zip(e, n):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_allclose(np.linalg.norm(a[1], axis=1), 1, atol=1e-9)
            self.assertGreater(len(a[0]), len(n[0]))
            self.assertEqual(ma["kind"], kind)
            self.assertEqual(ma["footprint_xyz"].shape[1], 3)

    @unittest.skipUnless(pm.available(), "needs Apple MPS with torch.mps.compile_shader")
    def test_metal_matches_float64_on_a_study4_scene(self):
        sc, _ = geo.make_scene_b("rifle", self.cfg, 3, 4, "front_diagonal", 5.0)
        E = self.cfg["elements"]
        cfg = dict(self.cfg); cfg["elements"] = E[np.sort(np.random.default_rng(0).choice(len(E), 24, replace=False))]
        ref = m.forward(sc, cfg)
        self.assertLess(np.linalg.norm(pm.forward_metal(sc, cfg) - ref) / np.linalg.norm(ref), 6e-3)


class DriverHelpers(unittest.TestCase):
    def test_configs_match_spike_table(self):
        n_pix = {(D, R): s4.b_cfg(D, R)["n_pix"] for D in s4.APERTURES for R in s4.RANGES}
        self.assertEqual(n_pix, {(1.0, 25.0): 50, (1.0, 15.0): 84, (1.0, 8.0): 157, (2.0, 25.0): 100, (2.0, 15.0): 167, (2.0, 8.0): 313})
        c = s4.b_cfg(2.0, 25.0)
        self.assertEqual(len(c["elements"]), 4096)
        self.assertAlmostEqual(c["scene_half"], 0.6); self.assertAlmostEqual(c["grid"][-1], 0.6)

    def test_snr_uses_the_study1_formula(self):
        for D in s4.APERTURES:
            for R in s4.RANGES:
                self.assertAlmostEqual(s4.b_snr(D, R), image_snr_db(f"C1_78G_D{D:g}", R), places=9)
        self.assertLess(s4.b_snr(2.0, 25.0), s4.b_snr(1.0, 25.0))          # finer cell, less area, less SNR (formula property)

    def test_resample_and_log(self):
        x = np.linspace(0, 1, 50)
        img = np.add.outer(x, 2 * x)                                       # bilinear-exact
        out = s4.resample(img)
        self.assertEqual(out.shape, (128, 128))
        np.testing.assert_allclose(out[0, 0], img[0, 0]); np.testing.assert_allclose(out[-1, -1], img[-1, -1])
        np.testing.assert_allclose(out, np.add.outer(np.linspace(0, 1, 128), 2 * np.linspace(0, 1, 128)), atol=1e-12)
        L, med = s4.to_log(np.full((128, 128), 3.0))
        self.assertEqual(L.dtype, np.float16); self.assertAlmostEqual(float(med), math.log10(3.0), places=6); self.assertTrue(np.all(L == 0))

    def test_raster_mask(self):
        pts = np.array([[0.0, 0.0]])
        mk = s4.raster_mask(pts, 0.03)
        self.assertTrue(mk[64, 64] or mk[63, 63])
        ys, xs = np.nonzero(mk)
        self.assertLessEqual(np.hypot(ys - 63.5, xs - 63.5).max() * 1.2 / 127, 0.03 + 0.01)
        self.assertEqual(s4.raster_mask(np.zeros((0, 2)), 0.03).sum(), 0)
        self.assertEqual(s4.raster_mask(np.array([[5.0, 5.0]]), 0.03).sum(), 0)

    def test_modes_balanced_and_class_independent(self):
        for ci in range(8):
            for split, n in (("train", 300), ("test", 100)):
                cnt = np.bincount(s4.modes_for(ci, split, n), minlength=3)
                self.assertLessEqual(cnt.max() - cnt.min(), 1)
        self.assertFalse(np.array_equal(s4.modes_for(0, "test", 100), s4.modes_for(1, "test", 100)))
        self.assertEqual(len({s4.seed_for(4, ci, i, sp) for ci in range(8) for i in range(50) for sp in ("train", "test")}), 800)

    def test_validation_split_rule(self):
        labels = np.repeat(np.arange(8), 400)
        splits = np.tile(np.r_[np.full(300, "train"), np.full(100, "test")], 8)
        roles = s4.split_roles(labels, splits, 300)
        for c in range(8):
            r = roles[labels == c]
            self.assertTrue(np.all(r[:240] == "fit") and np.all(r[240:300] == "val") and np.all(r[300:] == "test"))
        self.assertEqual(s4.val_start(300), 240)
        self.assertGreaterEqual(s4.val_start(2), 1)

    def test_paths_never_real_for_reduced(self):
        self.assertEqual(s4.paths_for(None), s4.REAL)
        d = s4.paths_for("/tmp/x")
        for k in ("cache", "out", "log"):
            self.assertNotEqual(d[k], s4.REAL[k])
        import contextlib, io
        for argv in (["smoke"],                                             # needs --root
                     ["partB", "--n-train", "10"],                          # reduced counts need --root
                     ["partA", "--panel", "B1-look3", "--root", "/tmp/x"]): # forced panel only in reduced runs
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                s4.main(argv)

    def test_disk_check_aborts(self):
        import shutil
        real = shutil.disk_usage
        shutil.disk_usage = lambda p: types.SimpleNamespace(free=10e9, total=1e12, used=1e12)
        try:
            with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
                s4.check_disk(d)
        finally:
            shutil.disk_usage = real

    def test_logit_learners_match_study2_learners(self):
        rng = np.random.default_rng(0)
        L = rng.normal(size=(60, 16, 16)).astype(np.float32); y = (rng.random(60) < 0.4).astype(int)
        L[y == 1, 4:8, 4:8] += 1.5
        X = rng.normal(size=(60, 7)); X[:, 0] += y
        np.testing.assert_allclose(1 / (1 + np.exp(-s4.fit_logreg_logit(X, y)(X))), fit_logreg(X, y)(X), atol=1e-12)
        np.testing.assert_allclose(1 / (1 + np.exp(-s4.fit_cnn_logit(L, y, epochs=3)(L))), fit_cnn(L, y, epochs=3)(L), atol=2e-6)


class PanelRule(unittest.TestCase):
    def write(self, d, vals):
        for cid, v in vals.items():
            r = {"T1_weapon_vs_nonweapon": {"image_bound": {"learner": "image_L2", "max_benign_false_alarm": v}}, "smoke": False}
            (Path(d) / f"{cid}.json").write_text(json.dumps(r))

    def test_lowest_max_false_alarm_wins_and_ties_go_to_less_hardware(self):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, {"B1-look3": 0.33, "B1-ap0.6": 0.25, "B1-ap0.8": 0.20})
            self.assertEqual(s4.resolve_panel(d)["panel"], "B1-ap0.8")
            self.write(d, {"B1-look3": 0.25, "B1-ap0.6": 0.25, "B1-ap0.8": 0.25})
            self.assertEqual(s4.resolve_panel(d)["panel"], "B1-look3")
            self.write(d, {"B1-look3": 0.30, "B1-ap0.6": 0.22, "B1-ap0.8": 0.22})
            self.assertEqual(s4.resolve_panel(d)["panel"], "B1-ap0.6")

    def test_missing_input_is_not_guessed(self):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, {"B1-look3": 0.33, "B1-ap0.6": 0.25})
            with self.assertRaises(s4.PanelUnavailable):
                s4.resolve_panel(d)

    def test_no_hard_coded_panel(self):
        src = Path(s4.__file__).read_text()
        self.assertNotIn('panel = "B1', src)


class Decisions(unittest.TestCase):
    base = dict(auroc=0.95, max_benign_false_alarm=0.15, test_sensitivity_at_val_threshold=0.90, leakage_masked_auroc=0.50)

    def test_detectable_needs_all_four(self):
        self.assertTrue(s4.detectable(self.base))
        for k, v in (("auroc", 0.89), ("max_benign_false_alarm", 0.21), ("test_sensitivity_at_val_threshold", 0.84), ("leakage_masked_auroc", 0.60)):
            self.assertFalse(s4.detectable({**self.base, k: v}), k)

    def test_answers_pick_farthest_stage(self):
        def r(det, fa):
            return {"T1": {"detectable": det, "false_alarm_by_class": fa}}
        ares = {"single_look": {"25": r(False, {"a": .5}), "15": r(True, {"a": .1, "crutch": .19}), "8": r(True, {"a": .1})},
                "cumulative": {"25": r(False, {"a": .5}), "25+15": r(False, {"a": .5}), "25+15+8": r(False, {"a": .3, "tripod": .4})}}
        out = s4.answers(ares)
        self.assertEqual(out["single_look"]["farthest_detectable_stage"], "15")
        self.assertEqual(out["single_look"]["weakest_link_at_farthest_detectable"]["class"], "crutch")
        self.assertEqual(out["cumulative"]["farthest_detectable_stage"], "not detectable by 8 m")


if __name__ == "__main__":
    unittest.main()
