#!/usr/bin/env python3
"""Inventory and reader smoke test for RadIOCD (Zenodo 10731407, CC BY 4.0).

RadIOCD = sparse mmWave point clouds of ordinary INDOOR OBJECTS (backpack, chair, desk,
human, wall) recorded by 10 volunteers wearing a 77-81 GHz radar, in env_1, env_2 and a
'new_objects' setting. It has NO concealed objects or weapons. Use only to exercise
radar data handling and cross-subject / cross-environment evaluation methodology.

Path grammar (observed): dataset/subject_<k>/<env>/<object>/<motion>_<unix_time>.csv
"""
import argparse
import csv
import io
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

try:
    from .archive_safety import validate_archive
except ImportError:
    from archive_safety import validate_archive

# RadIOCD v1 has 11,934 members (~543 MB uncompressed); other archive limits stay default.
RADIOCD_MAX_MEMBERS = 20_000

PATH_RE = re.compile(r"(?:^|/)(?P<tree>dataset|RadIOCD)/subject_(?P<subject>\d+)/(?P<env>[^/]+)/(?P<object>[^/]+)/(?P<motion>[a-z]+)_(?P<t>[\d.]+)\.csv$")


def parse_path(name):
    m = PATH_RE.search(name)
    if not m:
        return None
    d = m.groupdict()
    d["relpath"] = name[m.start("tree") + len(d["tree"]) + 1:]
    d["subject"] = int(d["subject"])
    d["t"] = float(d["t"])
    return d


def read_points(text, max_rows=None):
    """Parse one recording CSV into numeric rows; reports non-numeric/non-finite cells."""
    rows = csv.reader(io.StringIO(text))
    header = next(rows)
    out, bad = [], 0
    for i, r in enumerate(rows):
        if max_rows is not None and i >= max_rows:
            break
        vals = []
        for v in r:
            try:
                x = float(v)
            except ValueError:
                x = math.nan
            bad += not math.isfinite(x)
            vals.append(x)
        out.append(vals)
    return header, out, bad


def inventory(zip_path, annotation_csv=None, smoke=3):
    with zipfile.ZipFile(zip_path) as z:
        meta = validate_archive(z, max_members=RADIOCD_MAX_MEMBERS)
        infos = [i for i in z.infolist() if not i.is_dir()]
        trees, unparsed = defaultdict(dict), []
        for i in infos:
            p = parse_path(i.filename)
            if p:
                trees[p["tree"]][p["relpath"]] = (i.CRC, i.file_size, {**p, "member": i.filename})
            else:
                unparsed.append(i.filename)
        # The release ships parallel trees; compare them, then inventory one copy.
        primary = "dataset" if "dataset" in trees else next(iter(trees), None)
        tree_cmp = {}
        for t, files in trees.items():
            if t == primary:
                continue
            same = sum(1 for k, v in files.items() if k in trees[primary] and trees[primary][k][:2] == v[:2])
            tree_cmp[t] = {"files": len(files), "identical_crc_size_to_" + primary: same,
                           "only_in_this_tree": len(set(files) - set(trees[primary])),
                           "only_in_primary": len(set(trees[primary]) - set(files))}
        recs = [v[2] for v in trees[primary].values()] if primary else []
        # Per-tree Presence counts (the only column observed to differ between trees) and
        # header variants; files without a Presence column are counted, not guessed.
        presence, headers = {}, {}
        for t, files in trees.items():
            c, h = Counter(), Counter()
            for _, _, r in files.values():
                lines = z.read(r["member"]).decode("utf-8", "replace").splitlines()
                if not lines:
                    h["<empty>"] += 1
                    continue
                cols = next(csv.reader([lines[0]]))
                h[",".join(cols)] += 1
                if "Presence" in cols:
                    j = cols.index("Presence")
                    c.update(row[j] if len(row) > j else "<short_row>" for row in csv.reader(lines[1:]) if row)
                else:
                    c["<file_without_presence_column>"] += 1
            presence[t] = dict(c)
            headers[t] = dict(h)
        per = Counter((r["subject"], r["env"], r["object"]) for r in recs)
        smoke_out = []
        for r in sorted(recs, key=lambda r: r["member"])[:smoke]:
            header, rows, bad = read_points(z.read(r["member"]).decode("utf-8", "replace"))
            widths = Counter(len(x) for x in rows)
            smoke_out.append({"member": r["member"], "header": header, "rows": len(rows),
                              "row_widths": dict(widths), "non_numeric_or_nonfinite_cells": bad})
    s = {"archive": str(zip_path), "primary_tree": primary, "duplicate_tree_comparison": tree_cmp,
         "presence_column_counts_by_tree": presence, "header_variants_by_tree": headers, "archive_checks": {k: v for k, v in meta.items() if k != "limits"} if isinstance(meta, dict) else None,
         "recording_files": len(recs), "unparsed_files": unparsed[:20], "n_unparsed": len(unparsed),
         "subjects": sorted({r["subject"] for r in recs}), "environments": dict(Counter(r["env"] for r in recs)),
         "objects": dict(Counter(r["object"] for r in recs)), "motions": dict(Counter(r["motion"] for r in recs)),
         "files_per_subject": dict(sorted(Counter(r["subject"] for r in recs).items())),
         "subject_env_object_cells": len(per), "min_files_per_cell": min(per.values()) if per else 0,
         "smoke_test": smoke_out}
    if annotation_csv:
        members = {r["relpath"] for r in recs}
        refs, labels, objs = set(), Counter(), Counter()
        with open(annotation_csv, newline="") as f:
            for row in csv.DictReader(f):
                refs.add(row["CSV"].split("dataset/", 1)[-1]); labels[row["Label"]] += 1; objs[row["Object"]] += 1
        s["annotation_csv"] = {"rows": sum(labels.values()), "referenced_files": len(refs),
                               "referenced_missing_from_zip": len(refs - members), "zip_files_not_referenced": len(members - refs),
                               "Label_column_values": dict(labels), "Object_column_counts": dict(objs)}
    return s


def subject_holdout_feasible(summary, n_train=3, n_val=1, n_test=1):
    """Subject-disjoint train/val/test is feasible if enough subjects exist and every
    subject covers every (env, object) cell, so each partition keeps all classes."""
    subs, envs, objs = summary["subjects"], summary["environments"], summary["objects"]
    return len(subs) >= n_train + n_val + n_test and summary["subject_env_object_cells"] == len(subs) * len(envs) * len(objs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("zip")
    ap.add_argument("--annotations")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = inventory(a.zip, a.annotations)
    s["subject_holdout_feasible"] = subject_holdout_feasible(s)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(s, indent=2))
    print(json.dumps({k: v for k, v in s.items() if k != "smoke_test"}, indent=2))
    print(json.dumps(s["smoke_test"], indent=1)[:2000])


if __name__ == "__main__":
    main()
