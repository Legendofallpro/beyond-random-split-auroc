#!/usr/bin/env python3
"""Independent score-only verifier for UCLM Thermal v3 (research/preregistration_uclm_v3.md).

Pure numpy + stdlib; does NOT import uclm_v3_detector or any benchmark module.
Recomputes every metric, control, localization hit rate, and decision flag from saved scores_*.npz.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

W, H, P, STRIDE_TEST = 192, 256, 64, 12
SENS_TARGET = 0.90
TOL = 1e-9


def auc(score, y):
    score, y = np.asarray(score, dtype=np.float64), np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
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


def thr_at_fpr(scores, y, max_fpr=0.05):
    neg = np.sort(np.asarray(scores)[np.asarray(y) == 0])
    for t in np.unique(scores):
        if (neg >= t).mean() <= max_fpr:
            return float(t)
    return float("inf")


def expand_box(box, frac=0.20):
    x0, y0, x1, y1 = [float(v) for v in box]
    bw, bh = x1 - x0, y1 - y0
    return (
        max(0, int(np.floor(x0 - frac * bw))),
        max(0, int(np.floor(y0 - frac * bh))),
        min(W, int(np.ceil(x1 + frac * bw))),
        min(H, int(np.ceil(y1 + frac * bh))),
    )


def recompute_from_npz(path):
    z = np.load(path, allow_pickle=False)
    sv, st, argmax_idx = z["sv"], z["st"], z["argmax_idx"]
    s_d3, s_d3c, s_d4, gun_idx = z["s_d3"], z["s_d3c"], z["s_d4"], z["gun_idx"]
    y_va, y_te, pbox_te, gbox_te = z["y_va"], z["y_te"], z["pbox_te"], z["gbox_te"]

    ny = (H - P) // STRIDE_TEST + 1
    nx = (W - P) // STRIDE_TEST + 1
    cy_grid = np.repeat(np.arange(ny) * STRIDE_TEST + P / 2.0, nx)
    cx_grid = np.tile(np.arange(nx) * STRIDE_TEST + P / 2.0, ny)

    thr90 = float(np.quantile(sv[y_va == 1], 1.0 - SENS_TARGET))
    thr5 = thr_at_fpr(sv, y_va, 0.05)
    pm = pbox_te[:, 0] >= 0

    al90 = st >= thr90
    sens90 = float(al90[y_te == 1].mean())
    fpr90 = float(al90[y_te == 0].mean())
    al5 = st >= thr5
    sens5 = float(al5[y_te == 1].mean())
    fpr5 = float(al5[y_te == 0].mean())

    hits = []
    for i in gun_idx:
        if st[i] >= thr90:
            gx0, gy0, gx1, gy1 = expand_box(gbox_te[i], 0.20)
            wi = int(argmax_idx[i])
            hits.append(bool(gx0 <= cx_grid[wi] <= gx1 and gy0 <= cy_grid[wi] <= gy1))
    loc_hit = float(np.mean(hits)) if hits else 0.0

    d3_sens = float((s_d3 >= thr90).mean())
    d3c_sens = float((s_d3c >= thr90).mean())
    d4_sens = float((s_d4 >= thr90).mean())
    d3_excess = (sens90 - d3_sens) * 100.0 - (sens90 - d3c_sens) * 100.0

    st_d3 = st.copy()
    st_d3[gun_idx] = s_d3
    auc_pers = auc(st[pm], y_te[pm])
    return {
        "auroc": auc(st, y_te),
        "person_present_auroc": auc_pers,
        "val_auroc": auc(sv, y_va),
        "thr_val_sens90": thr90,
        "test_sens_at_val90": sens90,
        "test_fpr_at_val90": fpr90,
        "thr_val_fpr5": thr5,
        "test_sens_at_val_fpr5": sens5,
        "test_fpr_at_val_fpr5": fpr5,
        "bbox_loc_hit_rate": loc_hit,
        "D3_sens": d3_sens,
        "D3c_sens": d3c_sens,
        "D4_sens": d4_sens,
        "D3_minus_D3c_drop_pp": d3_excess,
        "D3_auroc": auc(st_d3, y_te),
        "D3_person_present_auroc": auc(st_d3[pm], y_te[pm]),
        "usable_operating_point": bool(sens90 >= 0.85 and fpr90 <= 0.20),
        "genuine_localized_signal": bool(auc_pers >= 0.70 and d3_excess >= 30.0 and loc_hit >= 0.50),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/uclm_v3")
    a = ap.parse_args(argv)
    out = Path(a.out)
    res = json.loads((out / "results_v3.json").read_text())
    issues = []
    checked = 0

    for mname, mres in res["models"].items():
        items = [
            (f"{mname}_R1_munoz_random", mres["R1_munoz_random"]),
            (f"{mname}_R2_recording_disjoint", mres["R2_recording_disjoint"]),
        ] + [(f"{mname}_R3_{fam}", mres["R3_family_holdout"]["folds"][fam]) for fam in ("M_NC", "NM_C", "NM_NC")]

        for tag, saved in items:
            mine = recompute_from_npz(out / f"scores_{tag}.npz")
            checked += 1
            for k, v in mine.items():
                if isinstance(v, bool):
                    if bool(saved[k]) != v:
                        issues.append(f"{tag}.{k}: saved {saved[k]} vs {v}")
                else:
                    if abs(float(saved[k]) - float(v)) > TOL:
                        issues.append(f"{tag}.{k}: saved {saved[k]!r} vs {v!r}")

    status = "VERIFIED" if not issues else "MISMATCH"
    print(f"{status} ({checked} score files checked, {len(issues)} issues)")
    for x in issues[:30]:
        print(" -", x)
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
