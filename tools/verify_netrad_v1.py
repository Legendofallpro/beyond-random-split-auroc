"""Independent check of results/netrad_benchmark/results_v1.json (research/preregistration_netrad_v1.md).

Does not import the benchmark's evaluation code. Three checks:
  A. Labels, node and person are re-derived from the sample names ("N1_P01_CL4_C03"), and every reported per-fold AUROC
     is recomputed from the saved test scores with a pairwise (Mann-Whitney) AUROC.
  B. Split hygiene from the saved scores: scores exist exactly on the task/node rows; every fold has both classes.
  C. The L1 learner for T1/N1 is refitted from scratch with a different optimiser (Newton/IRLS, same objective:
     class-weighted logistic, L2 1e-2, training-set standardisation) under the same nested leave-one-person-out
     protocol, and the AUROCs, thresholds, sensitivity and false-alarm rates are compared. Only the feature
     function is shared with the benchmark.

    .venv/bin/python tools/verify_netrad_v1.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/netrad_benchmark"
PEOPLE = ("P01", "P02", "P03", "P04")
TASKS = {"T1": ({"CL4", "CL5", "CL6", "CL7"}, {"CL1", "CL2", "CL3"}), "T2": ({"CL4", "CL5"}, {"CL1"}),
         "T3a": ({"CL4", "CL5"}, {"CL2", "CL3"}), "T3b": ({"CL6", "CL7"}, {"CL2", "CL3"})}


def auc_pairs(s, y):
    p, n = s[y == 1], s[y == 0]
    d = p[:, None] - n[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def irls(X, y, l2=1e-2, iters=100):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A = np.c_[(X - mu) / sd, np.ones(len(X))]
    pw = (y == 0).sum() / max((y == 1).sum(), 1)
    sw = np.where(y == 1, pw, 1.0); sw = sw / sw.mean()
    R = np.eye(A.shape[1]) * l2 * len(A); R[-1, -1] = 0.0
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -50, 50)))
        g = A.T @ (sw * (p - y)) + R @ w
        H = (A * (sw * p * (1 - p))[:, None]).T @ A + R + 1e-9 * np.eye(A.shape[1])
        step = np.linalg.solve(H, g)
        w = w - step
        if np.abs(step).max() < 1e-10:
            break
    return lambda Z: np.c_[(Z - mu) / sd, np.ones(len(Z))] @ w


def main():
    res = json.loads((OUT / "results_v1.json").read_text())
    sc = np.load(OUT / "scores_v1.npz")
    z = np.load(ROOT / "cache/netrad/spectrograms.npz")
    sid = [s.decode() if isinstance(s, bytes) else str(s) for s in z["sample_id"]]
    node = np.array([s.split("_")[0] for s in sid]); person = np.array([s.split("_")[1] for s in sid])
    group = np.array([s.split("_")[2] for s in sid])
    assert (node == sc["node"]).all() and (person == sc["person"]).all() and (group == sc["group"]).all()
    bad, worst = [], 0.0

    # A + B
    for key in sc.files:
        if key in ("node", "person", "group", "cell"):
            continue
        t, n, learner = key.split("_")
        pos, neg = TASKS[t]
        sel = np.isin(group, sorted(pos | neg)) & (node == n)
        y = np.isin(group, sorted(pos)).astype(int)
        s = sc[key]
        if not (np.isfinite(s) == sel).all():
            bad.append(f"{key}: scores not exactly on the task/node rows")
            continue
        rep = res["tasks"][t][n][{"L1": "L1", "L2": "L2", "Cnoise": "C_noise"}[learner]]
        for p in PEOPLE:
            m = sel & (person == p)
            if len(set(y[m])) < 2:
                bad.append(f"{key} fold {p}: one class only")
                continue
            d = abs(auc_pairs(s[m], y[m]) - rep["auroc_per_fold"][p])
            worst = max(worst, d)
            if d > 1e-9:
                bad.append(f"{key} fold {p}: AUROC differs by {d:.2e}")
        d = abs(np.mean([auc_pairs(s[sel & (person == p)], y[sel & (person == p)]) for p in PEOPLE]) - rep["auroc_mean"])
        if d > 1e-9:
            bad.append(f"{key}: mean AUROC differs by {d:.2e}")
    print(f"A/B: {len(sc.files) - 4} score sets checked; worst per-fold AUROC difference {worst:.1e}")

    # C: refit L1 on T1/N1 with IRLS
    from tools.netrad_benchmark import gait_features
    X, nt = z["X"], z["n_time"]
    pos, neg = TASKS["T1"]
    sel = np.isin(group, sorted(pos | neg)) & (node == "N1")
    y = np.isin(group, sorted(pos)).astype(int)
    F = np.full((len(X), 17), np.nan)
    for i in np.flatnonzero(sel):
        F[i] = gait_features(X[i, :, :nt[i]].astype(np.float64))
    rep = res["tasks"]["T1"]["N1"]["L1"]
    alarm = np.zeros(len(y), bool); aucs = {}
    for p in PEOPLE:
        tr, te = sel & (person != p), sel & (person == p)
        inn = np.full(len(y), np.nan)
        for q in PEOPLE:
            if q != p:
                a, b = tr & (person != q), tr & (person == q)
                inn[b] = irls(F[a], y[a])(F[b])
        thr = np.quantile(inn[tr & (y == 1)], 0.10)
        s = irls(F[tr], y[tr])(F[te])
        aucs[p] = auc_pairs(s, y[te]); alarm[te] = s >= thr
    mean = float(np.mean(list(aucs.values())))
    sens = float(alarm[sel & (y == 1)].mean())
    fa = {g: float(alarm[sel & (group == g)].mean()) for g in sorted(neg)}
    print(f"C: T1/N1 L1 refit AUROC mean {mean:.4f} (reported {rep['auroc_mean']:.4f}); sensitivity {sens:.3f} "
          f"(reported {rep['test_sensitivity_pooled']:.3f}); false alarms {fa} (reported {rep['false_alarm_by_benign_group']})")
    if abs(mean - rep["auroc_mean"]) > 0.01:
        bad.append(f"C: refit mean AUROC differs by {abs(mean - rep['auroc_mean']):.4f}")
    if abs(sens - rep["test_sensitivity_pooled"]) > 0.03:
        bad.append("C: refit sensitivity differs by more than 3 pp")
    for g in fa:
        if abs(fa[g] - rep["false_alarm_by_benign_group"][g]) > 0.05:
            bad.append(f"C: refit false-alarm rate for {g} differs by more than 5 pp")

    # decision block re-derived from the reported numbers
    t1 = res["tasks"]["T1"]["N1"]; c = t1[t1["chosen"]]; d = res["decision"]
    exp_band = "promising" if c["auroc_mean"] >= 0.90 else ("uncertain" if c["auroc_mean"] >= 0.70 else "not supported")
    exp_use = max(c["false_alarm_by_benign_group"].values()) <= 0.20 and c["test_sensitivity_pooled"] >= 0.85
    exp_spec = res["tasks"]["T3a"]["N1"]["L1"]["auroc_mean"] >= 0.70 and res["tasks"]["T3b"]["N1"]["L1"]["auroc_mean"] >= 0.70
    if d["T1_band"] != exp_band or d["T1_usable_operating_point"] != exp_use or d["rifle_specific"] != exp_spec \
            or d["C_noise_flag"] != (t1["C_noise"]["auroc_mean"] > 0.60):
        bad.append("decision block inconsistent with the reported numbers")
    if "L2" in t1 and t1["chosen"] != ("L2" if t1["L2"]["inner_cv_auroc_mean"] > t1["L1"]["inner_cv_auroc_mean"] else "L1"):
        bad.append("learner choice inconsistent with inner-CV AUROCs")

    print("VERIFY FAIL:\n  " + "\n  ".join(bad) if bad else "VERIFY PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
