import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import gao_radar as g
from tools.sequence_split import split


class DerivedParams(unittest.TestCase):
    def test_matches_paper_table(self):
        p = g.derived_parameters()
        self.assertAlmostEqual(p["range_resolution_nominal_m"], 0.06, places=3)
        self.assertAlmostEqual(p["max_range_m"], 15.18, places=2)
        self.assertAlmostEqual(p["max_velocity_mps"], 1.80, places=2)
        self.assertAlmostEqual(p["frame_rate_hz"], 30.0, places=3)
        self.assertEqual(p["virtual_elements"], 192)
        # 61 loops (config) vs paper's 50: 0.059 vs 0.072 m/s
        self.assertAlmostEqual(p["velocity_resolution_mps"], 0.059, places=3)


class Labels(unittest.TestCase):
    def test_decode(self):
        self.assertEqual(g.decode_class(2), ("knife_or_butter_knife",))
        self.assertEqual(g.decode_class(15), ("phone", "laptop"))
        for bad in (3, 33, 7, 123):
            with self.assertRaises(ValueError):
                g.decode_class(bad)

    def test_parse_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "l.txt"
            p.write_text("0 1 10.5 20 5 6 2\n1,1,11,20,5,6,12\n\n")
            rows = g.parse_label_file(p)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["classes"], ("phone", "knife_or_butter_knife"))
            p.write_text("0 1 2 3\n")
            with self.assertRaises(ValueError):
                g.parse_label_file(p)

    def test_sequence_name(self):
        d = g.parse_sequence_name("2021_05_11_bk_cc000")
        self.assertEqual(d["date"], "2021_05_11")
        self.assertEqual(d["objects"], ["butter_knife"])
        self.assertEqual(d["tag"], "cc")
        self.assertIsNone(g.parse_sequence_name("random"))


class Processing(unittest.TestCase):
    def test_range_peak(self):
        p = g.derived_parameters()
        cube = g.synthetic_cube(3.0, noise=0.01)
        prof = g.range_profile(cube)
        peak = int(np.argmax(prof[: len(prof) // 2]))
        self.assertAlmostEqual(peak * p["range_bin_m"], 3.0, delta=p["range_bin_m"])

    def test_doppler_sign_and_bin(self):
        p = g.derived_parameters()
        rd = g.range_doppler(g.synthetic_cube(2.0, velocity_mps=0.6), mode=g.CLUTTER_SUPPRESSED)
        _, dbin = np.unravel_index(np.argmax(rd), rd.shape)
        v = (dbin - rd.shape[1] // 2) * p["velocity_resolution_mps"]
        self.assertAlmostEqual(v, 0.6, delta=p["velocity_resolution_mps"])

    def test_static_removed(self):
        rd = g.range_doppler(g.synthetic_cube(2.0, velocity_mps=0.0), mode=g.CLUTTER_SUPPRESSED)
        self.assertLess(rd.max(), 0)  # static clutter suppressed to numerical noise

    def test_angle(self):
        cube = g.synthetic_cube(2.0, velocity_mps=0.5, azimuth_deg=20)
        rx = list(range(16)) * 2
        tx = [0] * 16 + [1] * 16
        ra = g.range_angle(cube, rx, tx, geometry=g.IDEALIZED_ULA, mode=g.CLUTTER_SUPPRESSED, n_angle=128)
        _, abin = np.unravel_index(np.argmax(ra), ra.shape)
        est = np.degrees(np.arcsin((abin - 64) / 64))
        self.assertAlmostEqual(est, 20, delta=2.5)

    def test_axes(self):
        cube = np.zeros((256, 61, 16, 12))
        out = g.to_canonical(np.transpose(cube, (1, 0, 3, 2)), ("chirps", "samples", "tx", "rx"))
        self.assertEqual(out.shape, (256, 61, 16, 12))
        with self.assertRaises(ValueError):
            g.to_canonical(cube, ("a", "b", "c", "d"))


def rows(spec):
    out = []
    for seq, loc, lab, n in spec:
        out += [{"frame_key": f"{seq}:{i}", "sequence_id": seq, "location_id": loc, "label": lab} for i in range(n)]
    return out


class SequenceSplit(unittest.TestCase):
    spec = [(f"s{i}", "lobby" if i % 2 else "lab", "concealed" if i % 3 else "open", 300) for i in range(20)]

    def test_sequences_intact(self):
        assign, summ = split(rows(self.spec))
        self.assertEqual(set(assign), {s for s, *_ in self.spec})
        self.assertEqual(sum(v["frames"] for v in summ.values()), 6000)

    def test_location_holdout(self):
        assign, _ = split(rows(self.spec), heldout_location="lab")
        for s, loc, *_ in self.spec:
            self.assertEqual(assign[s] == "test", loc == "lab")

    def test_refusals(self):
        with self.assertRaises(ValueError):
            split(rows([("a", "x", "open", 5), ("b", "x", "open", 5), ("c", "y", "open", 5)]))
        bad = rows([("a", "x", "open", 2)]) + [{"frame_key": "a:9", "sequence_id": "a", "location_id": "y", "label": "open"}]
        with self.assertRaises(ValueError):
            split(bad)
        with self.assertRaises(ValueError):
            split(rows(self.spec), heldout_location="mars")


if __name__ == "__main__":
    unittest.main()


class Aperture(unittest.TestCase):
    def test_numbers(self):
        from tools.aperture_table import table
        t = table()
        self.assertAlmostEqual(t["gao_77ghz_aperture_m"], 0.1655, places=3)
        self.assertAlmostEqual(t["cross_range_m"]["2"]["gao_77ghz_cascade"], 0.047, places=3)
        self.assertAlmostEqual(t["aperture_needed_m"]["77GHz_0.05m_at_15m"], 1.168, places=2)
