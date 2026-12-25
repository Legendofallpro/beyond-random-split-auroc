#!/usr/bin/env python3
"""NumPy-only independent verifier for results/thz_benchmark/results_v6_resnet_split.json."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def verify(out_dir=ROOT / "results/thz_benchmark"):
    out_dir = Path(out_dir)
    rp = out_dir / "results_v6_resnet_split.json"
    sp = out_dir / "scores_v6_resnet_split.npz"
    issues = []
    if not rp.exists():
        print(f"MISSING: {rp}")
        return 1
    if not sp.exists():
        issues.append(f"missing {sp}")
    d = json.loads(rp.read_text())
    ar = d.get("acquisition_random", {}).get("tasks", {})
    v4 = d.get("person_disjoint_v4_reference", {})
    inf = d.get("subject_leakage_inflation", {})

    for t in ("A1_presence", "A2_threat", "A3_gun", "B_gun_acquisition"):
        if t not in ar or t not in v4 or t not in inf:
            issues.append(f"missing task {t}")
            continue
        pf = ar[t]["per_fold_auroc"]
        if len(pf) != 5 or any(not np.isfinite(x) for x in pf):
            issues.append(f"{t} invalid per_fold_auroc: {pf}")
        if abs(float(np.mean(pf)) - ar[t]["mean_fold_auroc"]) > 1e-9:
            issues.append(f"{t} mean_fold_auroc mismatch")
        if abs((ar[t]["mean_fold_auroc"] - v4[t]["mean_fold_auroc"]) - inf[t]["inflation_mean_fold"]) > 1e-9:
            issues.append(f"{t} inflation_mean_fold mismatch")
        if abs((ar[t]["pooled_auroc"] - v4[t]["pooled_auroc"]) - inf[t]["inflation_pooled"]) > 1e-9:
            issues.append(f"{t} inflation_pooled mismatch")

    if d.get("person_disjoint_fold0_parity"):
        for t, val in d["person_disjoint_fold0_parity"].items():
            ref0 = v4[t]["per_fold_auroc"][0]
            if not np.isfinite(val):
                issues.append(f"fold0 parity {t} non-finite")
            elif abs(val - ref0) > 0.05:
                issues.append(f"fold0 parity {t} diverged unusually: {val} vs v4 {ref0}")

    if issues:
        for i in issues:
            print("ISSUE:", i)
        return 1
    print("VERIFIED: thz_liang_v6 (0 issues)")
    return 0


if __name__ == "__main__":
    sys.exit(verify())
