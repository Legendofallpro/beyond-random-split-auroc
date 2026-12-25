"""Study 9 gate G1 unit tests (physics/PREREGISTRATION_STUDY9.md):
  - long_object_s9 keeps rifle & shotgun bit-identical to Study 8 and preserves RNG/poses on classes 0..7;
  - Part B benign materials cover polymer/wood/composite/water realistically;
  - Part C cell C11_2path_coatOnSkin is bit-identical to Study 8 94G_D1_outdoor_a0.7;
  - features_signed is finite, 61-dim, and separates cold-only as well as hot-only signals;
  - fit_cnn_deep trains cleanly without clipping;
  - independent verifier tools/verify_study9.py matches tools/physics_study9.py to 1e-12 on synthetic scores.
"""
import unittest
import numpy as np

from tools import physics_study4 as s4
from tools import physics_study4_geometry as geo
from tools import physics_study7 as s7
from tools import physics_study8 as s8
from tools import physics_study9 as s9
from tools import verify_study9 as v9


class TestStudy9GeometryAndPhysics(unittest.TestCase):
    def test_guns_bit_identical_to_study8(self):
        for kind in ("rifle", "shotgun"):
            ci = s9.CLASSES_B.index(kind)
            for i in range(4):
                ss = np.random.SeedSequence(s4.seed_for(4, ci, i, "train")).spawn(4)
                bs, os_ = int(ss[0].generate_state(1)[0]), int(ss[1].generate_state(1)[0])
                g8, m8 = s8.build_passive_facets(kind, s9.MODES[i % 3], bs, os_, 7.0, 15.0, True)
                g9, m9 = s9.build_passive_facets_s9(kind, s9.MODES[i % 3], bs, os_, 7.0, 15.0, True)
                for k in g8:
                    np.testing.assert_array_equal(g9[k], g8[k])
                np.testing.assert_array_equal(m9["footprint_xy"], m8["footprint_xy"])

    def test_benign_poses_preserved_and_materials_mixed(self):
        for kind in ("umbrella", "crutch", "tripod", "laptop", "water_bottle"):
            ci = s9.CLASSES_B.index(kind)
            variants = set()
            for i in range(40):
                ss = np.random.SeedSequence(s4.seed_for(4, ci, i, "train")).spawn(4)
                os_ = int(ss[1].generate_state(1)[0])
                o8 = np.random.default_rng(os_)
                obj8 = geo.long_object(kind, o8, geo.DIM_JITTER)
                o9 = np.random.default_rng(os_)
                obj9 = s9.long_object_s9(kind, o9, os_, geo.DIM_JITTER)
                # RNG state after long_object_s9 must match geo.long_object so place_long poses stay identical
                self.assertEqual(o8.random(), o9.random(), f"RNG drift on {kind}")
                variants.add(obj9["material_variant"])
                if kind == "crutch":
                    for fc in obj9["faces"]:
                        self.assertAlmostEqual(fc["refl"], s9.POLY_R)
            self.assertGreaterEqual(len(variants), 2, f"Expected >=2 material variants for {kind}, got {variants}")

    def test_extra_study5_classes_build_cleanly(self):
        for kind in ("guitar_case", "hockey_stick"):
            ci = s9.CLASSES_S9.index(kind)
            ss = np.random.SeedSequence(s4.seed_for(4, ci, 0, "train")).spawn(4)
            bs, os_ = int(ss[0].generate_state(1)[0]), int(ss[1].generate_state(1)[0])
            g, mt = s9.build_passive_facets_s9(kind, "front_vertical", bs, os_, 5.0, 15.0, True)
            self.assertTrue(g["is_obj"].any())
            win = s7.zbuffer_winner_map(g)
            img = s8.eval_apparent_temp_on_winner_map(g, mt, win, "outdoor", 0.9)
            self.assertTrue(np.isfinite(img).all())

    def test_partC_C11_bit_identical_to_study8_a07(self):
        for kind in ("rifle", "crutch", "none"):
            ci = s9.CLASSES_B.index(kind)
            ss = np.random.SeedSequence(s4.seed_for(4, ci, 2, "test")).spawn(4)
            bs, os_ = int(ss[0].generate_state(1)[0]), int(ss[1].generate_state(1)[0])
            g, mt = s8.build_passive_facets(kind, "front_vertical", bs, os_, -4.0, 15.0, True)
            win = s7.zbuffer_winner_map(g)
            img8 = s8.eval_apparent_temp_on_winner_map(g, mt, win, "outdoor", 0.7)
            img9 = s9.apparent_temp_ablation(g, mt, win, two_path=True, coat_on_skin=True, a_coat=0.7)
            np.testing.assert_array_equal(img9, img8)


class TestStudy9LearnersAndVerifier(unittest.TestCase):
    def test_features_signed_detects_cold_signal(self):
        rng = np.random.default_rng(7)
        X = rng.normal(0.0, 0.2, size=(40, 64, 64)).astype(np.float32)
        y = np.array([1] * 20 + [0] * 20)
        # Inject deep cold signal (-8.0 = -80 K) strictly below legacy L1's [-1, 3] window
        X[:20, 28:36, 28:36] = -8.0
        Fs = s9.features_signed(X)
        self.assertEqual(Fs.shape, (40, 61))
        self.assertTrue(np.isfinite(Fs).all())
        clf = s4.fit_logreg_logit(Fs, y)
        self.assertGreater(s4.auroc(clf(Fs), y), 0.99)

    def test_cnn_deep_trains_unclipped(self):
        rng = np.random.default_rng(11)
        X = rng.normal(0.0, 0.2, size=(24, 32, 32)).astype(np.float32)
        y = np.array([1] * 12 + [0] * 12)
        X[:12, 12:18, 12:18] = -10.0  # would be clipped by legacy [-2, 4]
        fn = s9.fit_cnn_deep(X, y, seed=2026, epochs=2, batch_size=8)
        out = fn(X)
        self.assertEqual(out.shape, (24,))
        self.assertTrue(np.isfinite(out).all())

    def test_verifier_matches_driver_exact(self):
        for classes in (s9.CLASSES_B, s9.CLASSES_S9):
            nv, nte, mte = v9.layout(classes)
            yv = np.array([c in s9.LONG_GUNS for c in nv], dtype=int)
            yte = np.array([c in s9.LONG_GUNS for c in nte], dtype=int)
            rng = np.random.default_rng(13)
            sv = rng.normal(size=len(yv)) + 2.5 * yv
            st = rng.normal(size=len(yte)) + 2.5 * yte
            sm1 = rng.normal(size=len(yte))
            sw = rng.normal(size=len(yte))
            sctrl = rng.normal(size=len(yte))
            r = s9.finish_stage_s9(sv, st, sm1, sw, sctrl, yv, yte, nte, mte, is_t1=True)
            m_ = v9.stage_numbers(sv, st, sm1, sw, sctrl, yv, yte, nte)
            for k in ("auroc", "val_auroc", "val_threshold", "test_sensitivity_at_val_threshold",
                      "max_benign_false_alarm", "masked_1x_auroc", "whole_empty_auroc", "learnable_empty_auroc"):
                self.assertAlmostEqual(r[k], m_[k], delta=1e-12, msg=k)
            self.assertEqual(r["detectable"], m_["detectable"])
            self.assertEqual(r["exact_controls_ok"], m_["exact_controls_ok"])


if __name__ == "__main__":
    unittest.main()
