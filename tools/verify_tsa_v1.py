"""Independent recompute of TSA v1 primary metric P (zone AUROC within threat-bearing test scans) per fold, from
results/tsa_benchmark/test_scores_v1.npz, without importing tools/tsa_benchmark.py. Also checks group-fold integrity.
    .venv/bin/python -I tools/verify_tsa_v1.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent

def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    order = np.argsort(s); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                       # average ranks for ties
        m = s == v
        if m.sum() > 1: r[m] = r[m].mean()
    n1, n0 = y.sum(), (1 - y).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

z = np.load(ROOT / "results/tsa_benchmark/test_scores_v1.npz")
res = json.loads((ROOT / "results/tsa_benchmark/results_v1.json").read_text())
Y, G = z["labels"], z["group_ids"]
for m in ("M1", "Cbg", "Cstd", "Crand"):
    S, F = z[f"{m}_scores"], z[f"{m}_test_fold"]
    per = []
    for f in range(5):
        k = (F == f) & (Y.sum(1) > 0)
        per.append(auroc(S[k].ravel(), Y[k].ravel()))
    leak = "" if m == "Crand" else f" groups in >1 test fold: {sum(len(np.unique(F[G == g])) > 1 for g in np.unique(G))}"
    print(f"{m:5s} P per fold {[round(p, 3) for p in per]} mean {np.mean(per):.4f}{leak}")
d = res["decision"]
print("stored: M1", round(d["M1_P_mean_over_folds"], 4), "Cbg", round(d["Cbg_P"], 4), "Cstd", round(d["Cstd_P"], 4), "Crand", round(d["Crand_P"], 4))
