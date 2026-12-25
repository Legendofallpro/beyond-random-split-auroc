#!/usr/bin/env python3
"""Independent numpy-only verifier for Study 4 active 78 GHz D=2.0 m, R=8.0 m L2_deep check."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

CLASSES = ("none", "rifle", "shotgun", "umbrella", "crutch", "tripod", "laptop", "water_bottle")
GUNS = ("rifle", "shotgun")
TOL = 1e-9


def auc(score, y):
    score, y = np.asarray(score, dtype=np.float64), np.asarray(y)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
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
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/physics/study4_d2_cnn_check")
    a = ap.parse_args(argv)
    out = Path(a.out)
    rp = out / "results_active_D2_R8.json"
    if not rp.exists():
        print(f"MISSING: {rp}")
        return 1
    res = json.loads(rp.read_text())
    nv = np.array([c for c in CLASSES for _ in range(60)])
    nte = np.array([c for c in CLASSES for _ in range(100)])
    issues = []

    for task in ("T1", "T0"):
        z = np.load(out / f"scores_active_D2_R8_{task}.npz")
        assert [str(x) for x in z["names_te"]] == list(nte)
        yv = np.array([(c in GUNS) if task == "T1" else (c != "none") for c in nv], dtype=int)
        yte = np.array([(c in GUNS) if task == "T1" else (c != "none") for c in nte], dtype=int)
        for lrn in ("L1_legacy", "L1_signed", "L2_deep"):
            sv, st, sw, ct = z[f"{lrn}_val"], z[f"{lrn}_te"], z[f"{lrn}_we"], z[f"ctrl_{lrn}_te"]
            thr = float(np.quantile(sv[yv == 1], 0.10))
            far = {c: float((st[nte == c] >= thr).mean()) for c in np.unique(nte[yte == 0])}
            saved = res["tasks"][task][lrn]
            for k, v in (
                ("auroc", auc(st, yte)),
                ("val_threshold", thr),
                ("test_sensitivity_at_val_threshold", float((st[yte == 1] >= thr).mean())),
                ("max_benign_false_alarm", max(far.values())),
                ("whole_empty_auroc", auc(sw, yte)),
                ("learnable_empty_auroc", auc(ct, yte)),
            ):
                if abs(saved[k] - v) > TOL:
                    issues.append(f"{task}.{lrn}.{k}: saved {saved[k]} vs {v}")
            for ck in ("whole_empty_auroc", "learnable_empty_auroc"):
                if not (0.40 <= saved[ck] <= 0.60):
                    issues.append(f"{task}.{lrn}.{ck}={saved[ck]:.4f} outside [0.40, 0.60]")

    status = "VERIFIED" if not issues else "MISMATCH"
    print(f"{status} ({len(issues)} issues)")
    for x in issues[:20]:
        print(" -", x)
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
