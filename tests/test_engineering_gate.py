"""Regression tests for the engineering-gate QA findings (written before the fixes)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import gao_radar as g
from tools import thz_audit as t
from tools.sequence_split import split


def rows(spec):
    out = []
    for seq, loc, lab, n in spec:
        out += [{"frame_key": f"{seq}:{i}", "sequence_id": seq, "location_id": loc, "label": lab} for i in range(n)]
    return out


class OneClassPartitions(unittest.TestCase):
    def test_train_one_class_refused(self):
        # Held-out location carries all 'open' sequences -> train/val only 'concealed'.
        spec = [(f"a{i}", "lab", "concealed", 3) for i in range(6)] + \
               [(f"b{i}", "lobby", "open", 3) for i in range(2)] + [(f"c{i}", "lobby", "concealed", 3) for i in range(2)]
        with self.assertRaisesRegex(ValueError, "train"):
            split(rows(spec), heldout_location="lobby")

    def test_val_one_class_refused(self):
        spec = [(f"p{i}", "x", "concealed", 2) for i in range(12)] + [(f"n{i}", "x", "open", 2) for i in range(2)]
        for seed in range(30):
            try:
                assign, summ = split(rows(spec), seed=seed)
            except ValueError as e:
                self.assertRegex(str(e), "one class|only labels|<2")
                continue
            for part in ("train", "val", "test"):
                self.assertEqual(len(summ[part]["labels"]), 2, (seed, part))

    def test_explicit_opt_out_for_one_class_methods(self):
        spec = [(f"a{i}", "lab", "concealed", 3) for i in range(6)] + \
               [(f"b{i}", "lobby", "open", 3) for i in range(2)] + [(f"c{i}", "lobby", "concealed", 3) for i in range(2)]
        assign, summ = split(rows(spec), heldout_location="lobby", allow_one_class=("train", "val"))
        self.assertEqual(summ["train"]["labels"], ["concealed"])


class StaticVersusClutter(unittest.TestCase):
    def test_mode_is_explicit(self):
        cube = g.synthetic_cube(2.0)
        with self.assertRaises(TypeError):
            g.range_doppler(cube)
        with self.assertRaises(ValueError):
            g.range_doppler(cube, mode="maybe")

    def test_static_preserved_vs_suppressed(self):
        cube = g.synthetic_cube(2.0, velocity_mps=0.0)
        keep = g.range_doppler(cube, mode=g.STATIC_PRESERVING)
        drop = g.range_doppler(cube, mode=g.CLUTTER_SUPPRESSED)
        _, dbin = np.unravel_index(np.argmax(keep), keep.shape)
        self.assertEqual(dbin, keep.shape[1] // 2)
        self.assertGreater(keep.max() - drop.max(), 100)


class AntennaGeometry(unittest.TestCase):
    def test_range_angle_requires_declared_geometry(self):
        cube = g.synthetic_cube(2.0, velocity_mps=0.5, azimuth_deg=20)
        with self.assertRaises(TypeError):
            g.range_angle(cube, list(range(16)), [0] * 16, mode=g.CLUTTER_SUPPRESSED)

    def test_gao_geometry_refused_until_verified(self):
        with self.assertRaisesRegex(NotImplementedError, "unverified"):
            g.virtual_positions(g.GAO_TIDEP_01012)

    def test_idealized_geometry_is_labelled(self):
        pos = g.virtual_positions(g.IDEALIZED_ULA)
        self.assertEqual(pos.shape, (16, 12))
        self.assertEqual(pos[3, 1], 1 * 16 + 3)


class TdmMotion(unittest.TestCase):
    def tx_phase_step(self, cube):
        r = g.range_fft(cube)
        prof = np.abs(r).mean(axis=(1, 2, 3))
        b = int(np.argmax(prof[: len(prof) // 2]))
        ph = np.angle(r[b, 0, 0, :])
        return np.angle(np.exp(1j * np.diff(ph))).mean()

    def test_tdm_phase_ramp_and_compensation(self):
        p = g.derived_parameters()
        v = 1.2
        expected = 4 * np.pi * v * g.RADAR_CONFIG["chirpDuration_usec"] * 1e-6 / p["wavelength_m"]
        moving = g.synthetic_cube(2.0, velocity_mps=v, azimuth_deg=0.0, tdm=True)
        self.assertAlmostEqual(self.tx_phase_step(moving), expected, places=3)
        self.assertAlmostEqual(self.tx_phase_step(g.tdm_motion_compensation(moving, v)), 0.0, places=6)
        ideal = g.synthetic_cube(2.0, velocity_mps=v, azimuth_deg=0.0)
        self.assertAlmostEqual(self.tx_phase_step(ideal), 0.0, places=6)


class MatValidation(unittest.TestCase):
    def test_validate_cube(self):
        good = np.zeros((61, 256, 12, 16), np.complex64)
        rep = g.validate_cube(good, ("chirps", "samples", "tx", "rx"))
        self.assertEqual(rep["canonical_shape"], [256, 61, 16, 12])
        self.assertTrue(rep["complex"])
        with self.assertRaisesRegex(ValueError, "shape"):
            g.validate_cube(good, ("samples", "chirps", "tx", "rx"))
        with self.assertRaisesRegex(ValueError, "4-D"):
            g.validate_cube(np.zeros((256, 61)), ("samples", "chirps"))
        bad = good.copy(); bad[0, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            g.validate_cube(bad, ("chirps", "samples", "tx", "rx"))
        with self.assertRaisesRegex(ValueError, "dtype"):
            g.validate_cube(good.astype(object), ("chirps", "samples", "tx", "rx"))


VOC = "<annotation><size><width>100</width><height>200</height><depth>3</depth></size>{objs}</annotation>"
OBJ = "<object><name>{n}</name><bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin><xmax>{b[2]}</xmax><ymax>{b[3]}</ymax></bndbox></object>"


class ThzAuditExtended(unittest.TestCase):
    def test_orphans_boxes_classes_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / "Annotations").mkdir(); (d / "JPEGImages").mkdir()
            def ann(stem, objs):
                (d / "Annotations" / f"{stem}.xml").write_text(VOC.format(objs="".join(OBJ.format(n=n, b=b) for n, b in objs)))
            ann("S_P_M1_GA_F_S_front_0906154134", [("GA", (1, 2, 30, 40)), ("UN", (5, 5, 9, 9))])
            ann("S_P_M2_KK_F_C_front_0906154135", [("KK", (50, 2, 40, 40)), ("XX", (1, 1, 5, 5)), ("CP", (90, 190, 120, 210))])
            ann("S_P_M3_SS_F_C_front_0906154136", [("SS", (1, 1, 5, 5))])  # image missing
            (d / "JPEGImages" / "S_P_M1_GA_F_S_front_0906154134.jpg").write_bytes(b"a")
            (d / "JPEGImages" / "S_P_M2_KK_F_C_front_0906154135.jpg").write_bytes(b"b")
            (d / "JPEGImages" / "S_P_M4_GA_F_S_front_0906154137.jpg").write_bytes(b"c")  # orphan
            recs, errors = t.audit(d)
            s = t.summarize(recs, errors)
            self.assertEqual(s["orphan_images"], ["S_P_M4_GA_F_S_front_0906154137"])
            self.assertEqual(s["missing_images"], 1)
            self.assertEqual(s["unknown_UN_boxes"], 1)
            self.assertEqual(s["unrecognized_box_classes"], {"XX": 1})
            self.assertEqual(s["invalid_boxes"]["inverted_or_empty"], 1)
            self.assertEqual(s["invalid_boxes"]["out_of_bounds"], 1)

    def test_unparseable_xml_reported(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / "Annotations").mkdir(); (d / "JPEGImages").mkdir()
            (d / "Annotations" / "S_P_M1_GA_F_S_front_0906154134.xml").write_text("<annotation><object>")
            recs, errors = t.audit(d)
            self.assertEqual(len(recs), 0)
            self.assertEqual(len(errors), 1)


if __name__ == "__main__":
    unittest.main()
