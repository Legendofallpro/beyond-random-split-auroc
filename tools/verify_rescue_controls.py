#!/usr/bin/env python3
"""NumPy-only independent verifier for results/rescue_controls/results_rescue_v1.json and NPZ dumps."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def auroc_np(scores, labels):
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    sr = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sr[j] == sr[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    r_pos = ranks[y == 1].sum()
    n1 = float(len(pos))
    n0 = float(len(neg))
    return float((r_pos - n1 * (n1 + 1.0) / 2.0) / (n1 * n0))


def verify(res_dir=ROOT / "results/rescue_controls"):
    issues = []
    res_dir = Path(res_dir)
    rpath = res_dir / "results_rescue_v1.json"
    if not rpath.exists():
        print(f"MISSING: {rpath}")
        return 1
    d = json.loads(rpath.read_text())

    # Part 1 checks
    p1 = d.get("part1_thz_selfcal")
    if not p1:
        issues.append("missing part1_thz_selfcal")
    else:
        a3 = p1["tasks"].get("A3_gun", {})
        if abs(a3.get("max_all_minus_v4_ref", 999.0)) > 1e-6:
            issues.append(f"Part1 A3_gun max_all != v4 ref: diff={a3.get('max_all_minus_v4_ref')}")
        for rname in ("oracle_person_mean", "oracle_person_median"):
            if not a3["rules"][rname].get("non_deployable_oracle"):
                issues.append(f"Part1 {rname} missing non_deployable_oracle=True flag")
        thz_npz = res_dir / "thz_selfcal_scores.npz"
        if not thz_npz.exists():
            issues.append("missing thz_selfcal_scores.npz")
        else:
            z = np.load(thz_npz)
            for t in ("A1_presence", "A2_threat", "A3_gun"):
                auc_np = auroc_np(z[f"{t}_pair_diff_logit"], z[f"{t}_pair_y"])
                auc_j = p1["tasks"][t]["rules"]["diff_logit"]["pooled_auroc"]
                if abs(auc_np - auc_j) > 1e-6:
                    issues.append(f"Part1 {t} diff_logit AUROC mismatch: np={auc_np} json={auc_j}")

    # Part 2 checks
    p2 = d.get("part2_tsa_cal")
    if not p2:
        issues.append("missing part2_tsa_cal")
    else:
        tsa_npz = res_dir / "tsa_cal_scores.npz"
        if not tsa_npz.exists():
            issues.append("missing tsa_cal_scores.npz")
        else:
            z = np.load(tsa_npz)
            Y = z["labels"].astype(int)
            mp = Y.sum(1) >= 1
            for m in ("M1", "Cbg", "Cstd", "Crand"):
                md = p2["models"][m]
                if md["raw_P_diff_from_v1"] > 1e-6 or md["raw_A_diff_from_v1"] > 1e-6:
                    issues.append(f"Part2 {m} raw != v1 ref: Pdiff={md['raw_P_diff_from_v1']} Adiff={md['raw_A_diff_from_v1']}")
                for kind in ("raw", "scan_centered", "scan_zscored", "contralateral"):
                    S = z[f"{m}_{kind}"].astype(np.float64)
                    p_np = auroc_np(S[mp].ravel(), Y[mp].ravel())
                    p_j = md["transforms"][kind]["all_17_zones"]["P_auroc"]
                    if abs(p_np - p_j) > 1e-4:
                        issues.append(f"Part2 {m} {kind} P_auroc mismatch: np={p_np} json={p_j}")

    # Part 3 checks
    p3 = d.get("part3_uclm_and_veranyurt")
    if not p3:
        issues.append("missing part3_uclm_and_veranyurt")
    else:
        for mname in ("D_abs", "D_signflip", "D_groupdro"):
            md = p3["uclm_models"].get(mname)
            if not md:
                issues.append(f"missing uclm model {mname}")
                continue
            for reg in ("R1_munoz_random", "R2_recording_disjoint"):
                if not np.isfinite(md[reg]["auroc"]):
                    issues.append(f"{mname} {reg} non-finite auroc")
            for fam in ("M_NC", "NM_C", "NM_NC"):
                if not np.isfinite(md["R3_family_holdout"]["folds"][fam]["person_present_auroc"]):
                    issues.append(f"{mname} R3 {fam} non-finite person_present_auroc")
        ver = p3.get("veranyurt_external", {})
        aud = ver.get("audit", {})
        if aud.get("n_total") != 358 or aud.get("n_pos") != 171 or aud.get("n_neg") != 187:
            issues.append(f"Unexpected Veranyurt counts: {aud}")
        if aud.get("n_matched_1080x1440_flir") != 82:
            issues.append(f"Unexpected Veranyurt matched count: {aud.get('n_matched_1080x1440_flir')}")
        # Exact D_abs polarity invariance check on Veranyurt
        dabs = ver["models"]["D_abs"]["direct"]
        if abs(dabs["polarity_Y"]["all_358_auroc"] - dabs["polarity_1mY"]["all_358_auroc"]) > 1e-6:
            issues.append("D_abs failed exact polarity invariance Y vs 1-Y on Veranyurt")

    if issues:
        for iss in issues:
            print(f"ISSUE: {iss}")
        return 1
    print("VERIFIED: rescue_controls_v1 (0 issues)")
    return 0


if __name__ == "__main__":
    sys.exit(verify())
