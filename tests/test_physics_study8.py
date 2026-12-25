"""Study 8 gate G1 (physics/PREREGISTRATION_STUDY8.md): two-path garment transfer, a = 1 reduction to study 7,
garment-layer invariance between object and empty scenes, uncovered side_leg objects, coat on skin and object alike,
two-sided control logic and checkpoint layout."""
import json
import unittest
from pathlib import Path

import numpy as np

from tools import physics_study4 as s4
from tools import physics_study4_geometry as geo
from tools import physics_study7 as s7
from tools import physics_study8 as s8

MATH = Path(__file__).resolve().parents[1] / "results" / "physics" / "study67_parent_review_math_2026-10-21.json"


class TwoPathFormula(unittest.TestCase):
    def test_analytic_example_3_17625(self):
        # warm-horizon example of the parent review: a = b = 0.5 (here a = 0.5 for both passes), F = 301, E = 280, P = 307, R = 0.615
        a, F, E, P, R = 0.5, 301.0, 280.0, 307.0, 0.615
        skin = s8.two_path_apparent_temp(E, R, P, a, f_garment=F)
        metal = s8.two_path_apparent_temp(E, 1.0, P, a, f_garment=F)
        self.assertAlmostEqual(skin - metal, 3.17625, delta=1e-9)
        self.assertAlmostEqual(metal, 295.75, delta=1e-9)
        if MATH.exists():
            j = json.loads(MATH.read_text())
            ex = [e for e in j["examples"] if e["case"] == "warm_horizon_example"][0]
            self.assertAlmostEqual(skin - metal, ex["two_path_skin_minus_metal_K"], delta=1e-9)
            self.assertAlmostEqual(metal, ex["two_path_metal_K"], delta=1e-9)

    def test_matches_literal_two_step_form(self):
        rng = np.random.default_rng(1)
        E, R, P, a = rng.uniform(200, 300, 50), rng.uniform(0.3, 1.0, 50), rng.uniform(295, 310, 50), rng.uniform(0.3, 1.0, 50)
        e_in = a * E + (1 - a) * 301.0
        want = a * ((1 - R) * P + R * e_in) + (1 - a) * 301.0
        np.testing.assert_allclose(s8.two_path_apparent_temp(E, R, P, a), want, rtol=0, atol=1e-12)

    def test_a_equals_one_reproduces_study7_uncovered_exactly(self):
        rng = np.random.default_rng(2)
        ry = rng.uniform(-1, 1, 400)
        R = rng.uniform(0.17, 1.0, 400)
        P = rng.uniform(290, 310, 400)
        for scene in ("outdoor", "indoor"):
            e = s7.env_temperature(ry, scene, 94e9)
            new = s8.two_path_apparent_temp(e, R, P, np.ones(400))
            old = s7.facet_apparent_temp(ry, R, P, np.ones(400), scene, 94e9)
            np.testing.assert_array_equal(new, old)                       # bit-identical
            np.testing.assert_array_equal(new, (1 - R) * P + R * e)

    def test_opaque_garment_emits_f(self):
        self.assertAlmostEqual(float(s8.two_path_apparent_temp(250.0, 0.6, 307.0, 0.0)), 301.0, places=12)


class GarmentLayers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for kind in ("rifle", "umbrella"):
            ci = s8.CLASSES_B.index(kind)
            for i in range(6):
                seed = s4.seed_for(4, ci, i, "train")
                ss = np.random.SeedSequence(seed).spawn(4)
                bs, os_ = int(ss[0].generate_state(1)[0]), int(ss[1].generate_state(1)[0])
                mode = s8.MODES[i % 3]
                g, mt = s8.build_passive_facets(kind, mode, bs, os_, 7.0, range_m=15.0, include_object=True)
                ge, mte = s8.build_passive_facets(kind, mode, bs, os_, 7.0, range_m=15.0, include_object=False)
                cls.cases.append((kind, mode, g, mt, ge, mte))

    def test_geometry_identical_to_study7(self):
        ci = s8.CLASSES_B.index("rifle")
        ss = np.random.SeedSequence(s4.seed_for(4, ci, 1, "train")).spawn(4)
        bs, os_ = int(ss[0].generate_state(1)[0]), int(ss[1].generate_state(1)[0])
        for inc in (True, False):
            g8, m8 = s8.build_passive_facets("rifle", "front_vertical", bs, os_, 9.0, 15.0, inc)
            g7, m7 = s7.build_passive_facets("rifle", "front_vertical", bs, os_, 9.0, 15.0, inc)
            for k in g7:
                np.testing.assert_array_equal(g8[k], g7[k])
            self.assertEqual(m8["cloth_2w_db"], m7["cloth_2w_db"])

    def test_garment_layers_identical_object_vs_empty(self):
        for kind, mode, g, mt, ge, mte in self.cases:
            for a_coat in s8.COAT_LEVELS:
                self.assertEqual(s8.garment_layers(mt, a_coat), s8.garment_layers(mte, a_coat))
                a_o = s8.facet_transmission(g, mt, a_coat)
                a_e = s8.facet_transmission(ge, mte, a_coat)
                np.testing.assert_array_equal(a_o[~g["is_obj"]], a_e)             # bit-identical on the skin facets
                np.testing.assert_array_equal(g["covered_skin"][~g["is_obj"]], ge["covered_skin"])

    def test_coat_on_torso_arms_base_on_legs(self):
        kind, mode, g, mt, ge, mte = self.cases[0]
        a_coat = 0.7
        a = s8.facet_transmission(ge, mte, a_coat)
        ab = s8.a_base_from_meta(mte)
        cov = ge["covered_skin"]
        self.assertTrue(cov.any() and (~cov).any())
        np.testing.assert_allclose(a[cov], ab * a_coat, rtol=0, atol=0)
        np.testing.assert_allclose(a[~cov], ab, rtol=0, atol=0)

    def test_side_leg_object_uncovered(self):
        n = 0
        for kind, mode, g, mt, ge, mte in self.cases:
            if mode != "side_leg" or not g["is_obj"].any():
                continue
            n += 1
            for a_coat in s8.COAT_LEVELS:
                a = s8.facet_transmission(g, mt, a_coat)
                self.assertTrue(np.all(a[g["is_obj"]] == 1.0))
                self.assertTrue(np.all(a[~g["is_obj"]] < 1.0))
        self.assertGreater(n, 0)

    def test_under_coat_object_uses_covered_region_a(self):
        n = 0
        for kind, mode, g, mt, ge, mte in self.cases:
            if mode not in geo.UNDER_COAT or not g["is_obj"].any():
                continue
            n += 1
            a = s8.facet_transmission(g, mt, 0.5)
            np.testing.assert_allclose(a[g["is_obj"]], s8.a_base_from_meta(mt) * 0.5, rtol=0, atol=0)
        self.assertGreater(n, 0)

    def test_coat_applied_to_skin_and_object_alike(self):
        # an under-coat object facet and a torso skin facet carry the same transmission a (same garment), and the coat is present for every a_coat
        for kind, mode, g, mt, ge, mte in self.cases:
            if mode not in geo.UNDER_COAT or not g["is_obj"].any():
                continue
            for a_coat in s8.COAT_LEVELS:
                a = s8.facet_transmission(g, mt, a_coat)
                torso_skin = a[(~g["is_obj"]) & g["covered_skin"]]
                self.assertTrue(np.all(torso_skin == a[g["is_obj"]][0]))
                self.assertAlmostEqual(float(a[g["is_obj"]][0]), s8.a_base_from_meta(mt) * a_coat, places=15)
            # the empty scene carries the same coat on the same skin facets
            ae = s8.facet_transmission(ge, mte, 0.5)
            self.assertTrue(np.all(ae[ge["covered_skin"]] == s8.a_base_from_meta(mte) * 0.5))

    def test_a_base_range(self):
        for kind, mode, g, mt, ge, mte in self.cases:
            ab = s8.a_base_from_meta(mt)
            self.assertTrue(0.5 - 1e-12 <= ab <= 1.0)                       # one-way loss 0..3 dB at 94 GHz


class RenderingAndConfigs(unittest.TestCase):
    def test_nine_configs(self):
        self.assertEqual(len(s8.CONFIGS), 9)
        self.assertEqual(len(set(s8.CONFIGS)), 9)
        p = s8.parse_config_id("94G_D0.5_outdoor_a0.7")
        self.assertEqual((p["aperture_m"], p["scene"], p["a_coat"], p["f_hz"]), (0.5, "outdoor", 0.7, 94e9))

    def test_a1_render_equals_study7_formula_on_side_leg(self):
        # with a_coat = 1 and an uncovered side_leg object, object facets in study 8 == study 7's tau = 1 formula
        ci = s8.CLASSES_B.index("rifle")
        ss = np.random.SeedSequence(s4.seed_for(4, ci, 0, "train")).spawn(4)
        bs, os_ = int(ss[0].generate_state(1)[0]), int(ss[1].generate_state(1)[0])
        g, mt = s8.build_passive_facets("rifle", "side_leg", bs, os_, 3.0, 15.0, True)
        win = s7.zbuffer_winner_map(g)
        grid8 = s8.eval_apparent_temp_on_winner_map(g, mt, win, "outdoor", 1.0)
        grid7 = s7.eval_apparent_temp_on_winner_map(g, mt, win, 94e9, "outdoor")
        obj_pix = np.isin(win, np.flatnonzero(g["is_obj"]))
        self.assertTrue(obj_pix.any())
        np.testing.assert_array_equal(grid8[obj_pix], grid7[obj_pix])

    def test_simulate_draw8_empty_shares_garment_and_none_class(self):
        ctx = s8.Ctx8(("94G_D1_outdoor_a0.9", "94G_D1_indoor_a0.5"), pool_n=4)
        seed = s4.seed_for(4, 0, 0, "train")
        r = s8.simulate_draw8("none", "front_vertical", seed, ctx)
        np.testing.assert_array_equal(r["T0"], r["T0_e"])                       # no object: matched empty is the same scene
        self.assertFalse(r["mask"].any())
        self.assertTrue(np.isfinite(r["T0"]).all())


class DecisionRules(unittest.TestCase):
    def base(self, **kw):
        r = dict(auroc=0.95, max_benign_false_alarm=0.1, test_sensitivity_at_val_threshold=0.9, leakage_masked_auroc=0.5, detectable=True)
        r.update(kw)
        return r

    def test_two_sided_window(self):
        yte = np.r_[np.ones(50), np.zeros(50)].astype(int)
        tie = np.zeros(100)                                                   # AUROC exactly 0.5
        for masked, want in ((0.39, False), (0.40, True), (0.60, True), (0.61, False)):
            r = s8.finish_stage(self.base(leakage_masked_auroc=masked), tie, yte)
            self.assertEqual(r["masked_auroc_in_window"], want)
            self.assertEqual(r["detectable"], want)
            self.assertEqual(r["flagged_invalid"], not want)
        inverted = np.r_[np.zeros(50), np.ones(50)].astype(float)            # AUROC 0 -> below 0.40: an inverted cue is invalid
        r = s8.finish_stage(self.base(), inverted, yte)
        self.assertFalse(r["detectable"])
        self.assertTrue(r["flagged_invalid"])
        leaking = np.r_[np.ones(50), np.zeros(50)].astype(float)             # AUROC 1 -> above 0.60
        r = s8.finish_stage(self.base(), leaking, yte)
        self.assertFalse(r["detectable"])
        self.assertTrue(r["flagged_invalid"])

    def test_core_criteria_required(self):
        yte = np.r_[np.ones(50), np.zeros(50)].astype(int)
        # a control score with AUROC exactly 0.5 (all ties)
        tie = np.zeros(100)
        self.assertTrue(s8.finish_stage(self.base(), tie, yte)["detectable"])
        self.assertFalse(s8.finish_stage(self.base(auroc=0.89), tie, yte)["detectable"])
        self.assertFalse(s8.finish_stage(self.base(max_benign_false_alarm=0.21), tie, yte)["detectable"])
        self.assertFalse(s8.finish_stage(self.base(test_sensitivity_at_val_threshold=0.84), tie, yte)["detectable"])
        self.assertFalse(s8.finish_stage(self.base(), None, yte)["detectable"])          # no learnable control -> never detectable

    def test_primary_answer_logic(self):
        def stage(det):
            return {"T1": {"detectable": det}}

        def cfg(det15, det8):
            return {"single_look": {"25": stage(False), "15": stage(det15), "8": stage(det8)},
                    "cumulative": {"25": stage(False), "25+15": stage(False), "25+15+8": stage(det8)}}
        res = {"94G_D1_outdoor_a0.9": cfg(True, True), "94G_D1_outdoor_a0.7": cfg(True, True), "94G_D1_outdoor_a0.5": cfg(False, True)}
        ans = s8.primary_answer(res)
        self.assertEqual(ans["sets"]["ge15_literal_single15_or_cum25+15"]["lowest_a_coat_passing"], 0.7)
        self.assertEqual(ans["sets"]["ge8_any_stage"]["lowest_a_coat_passing"], 0.5)
        self.assertTrue(ans["supported_at_a_coat_0.9"])
        res = {k: cfg(False, False) for k in res}
        ans = s8.primary_answer(res)
        self.assertFalse(ans["supported_at_a_coat_0.9"])
        self.assertIn("NOT SUPPORTED", ans["verdict"])

    def test_projection_counts(self):
        self.assertEqual(s8.n_cnn_fits(9, 3), 9 * 3 * 3 * 3 + 3 * 2 * 3 * 3)


class VerifierAgreesWithDriver(unittest.TestCase):
    """The independent score-only verifier must reproduce the driver's stage numbers on synthetic random scores (no simulation data)."""

    def test_stage_numbers_match(self):
        from tools import verify_study8 as v8
        nv, nte, mte = v8.layout()
        self.assertEqual((len(nv), len(nte)), (8 * 60, 8 * 100))
        rng = np.random.default_rng(5)
        yv, yte = v8.y_t1(nv), v8.y_t1(nte)
        for sep in (0.0, 1.0, 3.0):
            sv = rng.normal(size=len(yv)) + sep * yv
            st = rng.normal(size=len(yte)) + sep * yte
            sm = rng.normal(size=len(yte))
            ctrl = rng.normal(size=len(yte))
            r = s4.stage_result(sv, st, sm, yv, yte, nte, mte, True)
            r = s8.finish_stage(r, ctrl, yte)
            mine = v8.stage_numbers(sv, st, sm, yv, yte, nte, ctrl)
            for k in ("auroc", "val_auroc", "val_threshold", "test_sensitivity_at_val_threshold", "max_benign_false_alarm", "leakage_masked_auroc", "empty_control_auroc"):
                self.assertAlmostEqual(r[k], mine[k], delta=1e-12, msg=k)
            self.assertEqual(r["detectable"], mine["detectable"])

    def test_layout_matches_study4_modes(self):
        from tools import verify_study8 as v8
        _, nte, mte = v8.layout()
        want = np.concatenate([s4.modes_for(ci, "test", 100) for ci in range(8)])
        np.testing.assert_array_equal(mte, want)


if __name__ == "__main__":
    unittest.main()
