#!/usr/bin/env python3
"""Independent numpy-only verifier for Oviedo 60 GHz v2 completeness controls (research/preregistration_oviedo_v2.md).

Pure numpy + stdlib; does NOT import oviedo_v2_controls or oviedo_benchmark.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

CLASSES = ("Ceramic_Knife", "Flour", "Gun", "Metal_Knife", "NoObject", "Synthetic_Bomb")
THREAT = (2, 3, 0, 5)  # Gun, Metal_Knife, Ceramic_Knife, Synthetic_Bomb (exact float32 sum order in oviedo_benchmark.py)
FLOUR, NOOBJ, CERAMIC = 1, 4, 0
TASKS = {"T1": (THREAT, (0, 1, 2, 3, 4, 5)), "T2": ((CERAMIC,), (CERAMIC, FLOUR, NOOBJ)), "T3": ((0, 1, 2, 3, 5), (0, 1, 2, 3, 4, 5))}
TOL = 1e-9


def auc(scores, labels):
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    npos, nneg = int(labels.sum()), int((~labels).sum())
    _, inv, cnt = np.unique(scores, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(cnt) - (cnt - 1) / 2.0
    return float((avg_rank[inv][labels].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def thr90(scores, y):
    pos = np.sort(np.asarray(scores, dtype=np.float64)[np.asarray(y, dtype=bool)])
    kneed = int(np.ceil(0.90 * len(pos) - 1e-9))
    return float(pos[len(pos) - kneed])


def check_multiclass(saved, probs_te, probs_va, y_cls, te_idx, va_idx, prefix, issues):
    for k in range(5):
        ct, cv = y_cls[te_idx[k]], y_cls[va_idx[k]]
        pt, pv = probs_te[k], probs_va[k]
        F = saved["folds"][str(k)]
        for t, (pos, sub) in TASKS.items():
            m = np.isin(ct, sub)
            val = auc(pt[m][:, list(pos)].sum(1), np.isin(ct[m], pos))
            if abs(val - F[f"auroc_{t}"]) > TOL:
                issues.append(f"{prefix}.f{k}.auroc_{t}: {F[f'auroc_{t}']} vs {val}")
        acc = float((pt.argmax(1) == ct).mean())
        if abs(acc - F["acc_T4_frame"]) > TOL:
            issues.append(f"{prefix}.f{k}.acc_T4 mismatch")
        sv = pv[:, list(THREAT)].sum(1)
        th = thr90(sv, np.isin(cv, THREAT))
        if abs(th - F["op_threshold"]) > TOL:
            issues.append(f"{prefix}.f{k}.op_threshold mismatch")
        al = pt[:, list(THREAT)].sum(1) >= th
        for nm, got in (("op_far_flour", float(al[ct == FLOUR].mean())), ("op_far_noobject", float(al[ct == NOOBJ].mean()))):
            if abs(got - F[nm]) > TOL:
                issues.append(f"{prefix}.f{k}.{nm} mismatch")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/oviedo_benchmark")
    ap.add_argument("--index", default="cache/oviedo/unique_frames_index.npz")
    a = ap.parse_args(argv)
    out = Path(a.out)
    sd = out / "v2_scores"
    res = json.loads((out / "results_v2_controls.json").read_text())
    y_cls = np.load(a.index)["u_class"].astype(np.int64)
    issues = []

    # Check 1
    for mname in ("M0", "M1_magnitude", "Cshuf_magnitude"):
        pt, pv, te, va = {}, {}, {}, {}
        for k in range(5):
            z = np.load(sd / f"c1_rand_{mname}_f{k}.npz")
            pt[k], pv[k], te[k], va[k] = z["test_probs"], z["val_probs"], z["test_idx"], z["val_idx"]
        check_multiclass(res["check1_random_frame_split"]["models"][mname], pt, pv, y_cls, te, va, f"c1.{mname}", issues)

    # Check 2
    for tc in THREAT:
        cname = CLASSES[tc]
        for mname in ("M0", "M1_magnitude", "Cshuf_magnitude"):
            z = np.load(sd / f"c2_loto_{cname}_{mname}.npz")
            sv, st, va, te = z["sv"], z["st"], z["val_idx"], z["test_idx"]
            got = auc(st, y_cls[te] == tc)
            saved = res["check2_leave_one_threat_out_block0"][cname][mname]
            if abs(got - saved["auroc_unseen_threat_vs_benign"]) > TOL:
                issues.append(f"c2.{cname}.{mname} auroc mismatch")
            th = thr90(sv, np.isin(y_cls[va], THREAT))
            if abs(float((st[y_cls[te] == tc] >= th).mean()) - saved["unseen_threat_recall"]) > TOL:
                issues.append(f"c2.{cname}.{mname} recall mismatch")

    # Check 3
    ens_te, ens_va, te_l, va_l = {}, {}, {}, {}
    for si in range(3):
        pt, pv, te, va = {}, {}, {}, {}
        for k in range(5):
            z = np.load(sd / f"c3_loco_M1mag_f{k}_s{si}.npz")
            pt[k], pv[k], te[k], va[k] = z["test_probs"], z["val_probs"], z["test_idx"], z["val_idx"]
        check_multiclass(res["check3_loco_M1_magnitude_3seed"]["per_seed"][f"seed_{si+1}"], pt, pv, y_cls, te, va, f"c3.s{si+1}", issues)
        for k in range(5):
            ens_te.setdefault(k, []).append(pt[k])
            ens_va.setdefault(k, []).append(pv[k])
            te_l[k], va_l[k] = te[k], va[k]
    ens_te = {k: np.mean(v, axis=0) for k, v in ens_te.items()}
    ens_va = {k: np.mean(v, axis=0) for k, v in ens_va.items()}
    check_multiclass(res["check3_loco_M1_magnitude_3seed"]["ensemble"], ens_te, ens_va, y_cls, te_l, va_l, "c3.ens", issues)

    status = "VERIFIED" if not issues else "MISMATCH"
    print(f"{status} ({len(issues)} issues)")
    for x in issues[:30]:
        print(" -", x)
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
