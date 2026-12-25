#!/usr/bin/env python3
"""Independent score-only verifier for THz Liang v5 controls (research/preregistration_thz_liang_v5.md).

Pure numpy + stdlib (reads saved score files and raw label XMLs only via stdlib xml.etree); does NOT import thz_v5_controls.
"""
import argparse
import collections
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

TOL = 1e-9
THREAT = {"GA", "KK", "SS", "MD", "KC", "CL"}
BENIGN = {"CP", "WB", "LW", "CK"}
S1_PADS = (4, 8, 12)


def auc(score, y):
    score, y = np.asarray(score, dtype=np.float64), np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/thz_benchmark")
    a = ap.parse_args(argv)
    out = Path(a.out)
    res = json.loads((out / "results_v5_controls.json").read_text())
    z = np.load(out / "scores_v5_controls.npz", allow_pickle=False)
    rows = [json.loads(line) for line in open(out / "v4_image_scores.jsonl")]
    issues = []

    # Verify Part 1 pooled oracle & per-code AUROC directly from v4_image_scores.jsonl
    im_s = np.array([r["scores"]["ensemble"][2] for r in rows if r["labels"]["A3_gun"] is not None], dtype=np.float64)
    im_y = np.array([r["labels"]["A3_gun"] for r in rows if r["labels"]["A3_gun"] is not None], dtype=int)
    t_or = float(np.quantile(im_s[im_y == 1], 0.10))
    fa_or = float((im_s[im_y == 0] >= t_or).mean())
    if abs(fa_or - res["part1_frozen_v4_audit"]["image_A3_gun"]["pooled_oracle_fa"]) > TOL:
        issues.append(f"Part1 image pooled_oracle_fa mismatch: {fa_or} vs {res['part1_frozen_v4_audit']['image_A3_gun']['pooled_oracle_fa']}")
    if abs(auc(im_s, im_y) - res["part1_frozen_v4_audit"]["image_A3_gun"]["pooled_auroc"]) > TOL:
        issues.append("Part1 image pooled_auroc mismatch")

    # Verify Part 2 scores_v5_controls.npz against results_v5_controls.json
    # Build labels directly from v4_image_scores.jsonl (identical record order to load_records())
    assert len(rows) == len(z["sc_pd"]), f"len mismatch {len(rows)} vs {len(z['sc_pd'])}"
    tasks_lbl = {
        "A1_presence": (np.array([r["labels"]["A1_presence"] == 1 for r in rows]), np.array([r["labels"]["A1_presence"] == 0 for r in rows]), 0),
        "A2_threat": (np.array([r["labels"]["A2_threat"] == 1 for r in rows]), np.array([r["labels"]["A2_threat"] == 0 for r in rows]), 1),
        "A3_gun": (np.array([r["labels"]["A3_gun"] == 1 for r in rows]), np.array([r["labels"]["A3_gun"] == 0 for r in rows]), 2),
    }

    p2 = res["part2_offline_v2_ensemble_controls"]
    for split_key, sc_key, f_key, check_s1 in (
        ("person_disjoint", "sc_pd", "fold_person", True),
        ("acquisition_random", "sc_ar", "fold_acq_rand", False),
    ):
        sc = z[sc_key]
        fid = z[f_key]
        for tname, (pm, nm, col) in tasks_lbl.items():
            use = pm | nm
            y = pm.astype(int)
            pf = [auc(sc[(fid == fi) & use, col], y[(fid == fi) & use]) for fi in range(5)]
            saved = p2[split_key]["tasks"][tname]
            if abs(float(np.mean(pf)) - saved["mean_fold_auroc"]) > TOL:
                issues.append(f"{split_key}.{tname} mean_fold mismatch")
            if abs(auc(sc[use, col], y[use]) - saved["pooled_auroc"]) > TOL:
                issues.append(f"{split_key}.{tname} pooled mismatch")
            if check_s1:
                for pad in S1_PADS:
                    s1 = z[f"s1_pad{pad}"]
                    s1v = np.where(np.isnan(s1[:, col]), sc[:, col], s1[:, col])
                    m1 = use & (~np.isnan(s1[:, col]) | ~pm)
                    if abs(auc(s1v[m1], y[m1]) - saved["S1_by_pad_440x168"][f"pad_{pad}px"]) > TOL:
                        issues.append(f"{split_key}.{tname}.S1_pad{pad} mismatch")

    status = "VERIFIED" if not issues else "MISMATCH"
    print(f"{status} ({len(issues)} issues)")
    for x in issues[:30]:
        print(" -", x)
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
