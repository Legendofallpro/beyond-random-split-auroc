import csv
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools.radiocd_inventory import inventory, parse_path, read_points


class RadiocdTests(unittest.TestCase):
    def test_member_limit_is_parameterised_and_default_unchanged(self):
        from tools.archive_safety import MAX_MEMBERS, validate_archive
        self.assertEqual(MAX_MEMBERS, 10_000)
        with tempfile.TemporaryDirectory() as d:
            zp = Path(d) / "m.zip"
            with zipfile.ZipFile(zp, "w") as z:
                for i in range(3):
                    z.writestr(f"f{i}.txt", "x")
            with zipfile.ZipFile(zp) as z:
                with self.assertRaisesRegex(ValueError, "exceeds 2"):
                    validate_archive(z, max_members=2)
                validate_archive(z)

    def test_parse_path(self):
        d = parse_path("RadIOCD/dataset/subject_10/env_2/chair/moving_1685454309.0061283.csv")
        self.assertEqual((d["subject"], d["env"], d["object"], d["motion"]), (10, "env_2", "chair", "moving"))
        self.assertIsNone(parse_path("dataset/readme.txt"))

    def test_read_points_flags_bad_cells(self):
        h, rows, bad = read_points("a,b\n1,2\nx,nan\n")
        self.assertEqual(h, ["a", "b"]); self.assertEqual(len(rows), 2); self.assertEqual(bad, 2)

    def test_inventory_and_annotation_crosscheck(self):
        with tempfile.TemporaryDirectory() as d:
            zp = Path(d) / "r.zip"
            with zipfile.ZipFile(zp, "w") as z:
                for s in (1, 2):
                    for o in ("chair", "wall"):
                        z.writestr(f"dataset/subject_{s}/env_1/{o}/moving_1.0.csv", "x,y,z\n1,2,3\n")
                z.writestr("dataset/notes.txt", "hi")
                z.writestr("RadIOCD/subject_1/env_1/chair/moving_1.0.csv", "x,y,z\n1,2,3\n")
                z.writestr("RadIOCD/subject_2/env_1/chair/moving_1.0.csv", "different\n")
            ann = Path(d) / "a.csv"
            with open(ann, "w", newline="") as f:
                w = csv.writer(f); w.writerow(["Frame #", "X", "Y", "Object", "CSV", "Label", "Frame_ids"])
                w.writerow([1, 1, 2, "chair", "dataset/subject_1/env_1/chair/moving_1.0.csv", 0.0, 1])
                w.writerow([1, 1, 2, "desk", "dataset/subject_9/env_1/desk/moving_1.0.csv", 0.0, 2])
            s = inventory(zp, ann)
            self.assertEqual(s["recording_files"], 4)
            self.assertEqual(s["n_unparsed"], 1)
            self.assertEqual(s["subjects"], [1, 2])
            self.assertEqual(s["annotation_csv"]["referenced_missing_from_zip"], 1)
            self.assertEqual(s["annotation_csv"]["zip_files_not_referenced"], 3)
            self.assertEqual(s["smoke_test"][0]["row_widths"], {3: 1})
            cmp = s["duplicate_tree_comparison"]["RadIOCD"]
            self.assertEqual((cmp["files"], cmp["identical_crc_size_to_dataset"], cmp["only_in_primary"]), (2, 1, 2))
