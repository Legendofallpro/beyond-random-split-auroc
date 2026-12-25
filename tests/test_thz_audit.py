import tempfile
import unittest
from pathlib import Path

from tools import thz_audit as t

VOC = """<annotation><size><width>{w}</width><height>{h}</height><depth>3</depth></size>{objs}</annotation>"""
OBJ = "<object><name>{n}</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>30</xmax><ymax>40</ymax></bndbox></object>"


class Names(unittest.TestCase):
    def test_readme_examples(self):
        r = t.parse_name("D_N_F1_CK_F_LA_WB_F_S_back_0907140917")
        self.assertEqual((r["count"], r["model"], r["view"]), (2, "F1", "back"))
        self.assertEqual([i["item"] for i in r["items"]], ["CK", "WB"])
        r = t.parse_name("T_P_M6_MD_F_LL_CK_F_C_WB_F_RT_front_0906154134")
        self.assertEqual(r["acquisition_id"], "M6_0906154134")
        self.assertEqual(len(r["items"]), 3)

    def test_rejects(self):
        for bad in ("S_P_M7_GA_F_S_front_0906154134",
                    "S_P_M1_GA_F_S_side_0906154134", "S_P_M1_XX_F_S_front_0906154134", "junk"):
            with self.assertRaises(ValueError):
                t.parse_name(bad)

    def test_count_token_mismatch_is_flagged_not_rejected(self):
        # Real files contradict the README count token (e.g. S with two items): keep, flag.
        r = t.parse_name("S_N_F1_CK_F_C_WB_V_B_back_0907094051")
        self.assertFalse(r["count_token_matches"])
        self.assertEqual(r["n_items_in_name"], 2)
        self.assertTrue(t.parse_name("D_P_M1_GA_F_S_KK_F_C_front_0906154134")["count_token_matches"])


class Audit(unittest.TestCase):
    def make(self, d, files):
        (d / "Annotations").mkdir()
        (d / "JPEGImages").mkdir()
        for stem, objs, content in files:
            (d / "Annotations" / f"{stem}.xml").write_text(
                VOC.format(w=335, h=880, objs="".join(OBJ.format(n=n) for n in objs)))
            (d / "JPEGImages" / f"{stem}.jpg").write_bytes(content)

    def test_summary_and_split(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.make(d, [
                ("S_P_M1_GA_F_S_front_0906154134", ["GA"], b"a"),
                ("S_P_M1_GA_F_S_back_0906154134", ["GA"], b"b"),
                ("S_N_F2_CP_F_W_front_0907000000", [], b"a"),  # dup of a across models; N w/o boxes
                ("S_P_M3_KK_F_C_front_0908000000", [], b"c"),  # P with no boxes -> disagreement
                ("bad_name", [], b"z"),
            ])
            recs, errors = t.audit(d)
            s = t.summarize(recs, errors)
            self.assertEqual(s["images"], 4)
            self.assertEqual(s["n_parse_errors"], 1)
            self.assertEqual(s["acquisitions"], 3)
            self.assertEqual(s["acquisitions_view_counts"], {2: 1, 1: 2})
            self.assertEqual(s["exact_duplicate_groups"], 1)
            self.assertEqual(s["cross_model_duplicate_groups"], 1)
            self.assertEqual(s["flag_box_disagreements"], ["S_P_M3_KK_F_C_front_0908000000"])
            sp = t.identity_disjoint_split(recs, test_models={"M1"}, val_models={"F2"})
            self.assertEqual(sp["S_P_M1_GA_F_S_front_0906154134"], sp["S_P_M1_GA_F_S_back_0906154134"])
            self.assertEqual(sp["S_P_M3_KK_F_C_front_0908000000"], "train")
            with self.assertRaises(ValueError):
                t.identity_disjoint_split(recs, {"M1"}, {"M1"})


if __name__ == "__main__":
    unittest.main()
