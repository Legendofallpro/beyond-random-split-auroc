#!/usr/bin/env python3
"""Independent score-level verifier for NetRAD v2 (results/netrad_benchmark/results_v2.json).

Does NOT import tools.netrad_benchmark_v2 for evaluation or metric logic.
Checks:
  A. Re-derives node, person, group, cell from sample_id in cache/netrad/spectrograms.npz and
     recomputes every per-fold AUROC, mean AUROC, inner-CV 90%-sensitivity threshold, pooled test
     sensitivity, and per-benign-group false alarm rate from saved scores_v2.npz using pairwise
     Mann-Whitney AUROC.
  B. Verifies all 3-node fusion metrics (AUROCs, thresholds, sensitivity, benign FAs, fused C-noise).
  C. Independently refits L2-svd on T1/N1 using Newton/IRLS (different optimizer) and checks AUROC,
     sensitivity, and benign FAs agree within tight tolerances.
  D. Re-derives the entire decision block from the verified metrics.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/netrad_benchmark"
PEOPLE = ("P01", "P02", "P03", "P04")
NODES = ("N1", "N2", "N3")
TASKS = {
    "T1": ({"CL4", "CL5", "CL6", "CL7"}, {"CL1", "CL2", "CL3"}),
    "T2": ({"CL4", "CL5"}, {"CL1"}),
    "T3a": ({"CL4", "CL5"}, {"CL2", "CL3"}),
    "T3b": ({"CL6", "CL7"}, {"CL2", "CL3"}),
}


def auc_pairs(s, y):
    p, n = s[y == 1], s[y == 0]
    d = p[:, None] - n[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def irls(X, y, l2=1e-2, iters=100):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A = np.c_[(X - mu) / sd, np.ones(len(X))]
    pw = (y == 0).sum() / max((y == 1).sum(), 1)
    sw = np.where(y == 1, pw, 1.0)
    sw = sw / sw.mean()
    R = np.eye(A.shape[1]) * l2 * len(A)
    R[-1, -1] = 0.0
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ w, -50, 50)))
        g = A.T @ (sw * (p - y)) + R @ w
        H = (A * (sw * p * (1.0 - p))[:, None]).T @ A + R + 1e-9 * np.eye(A.shape[1])
        step = np.linalg.solve(H, g)
        w = w - step
        if np.abs(step).max() < 1e-10:
            break
    return lambda Z: np.c_[(Z - mu) / sd, np.ones(len(Z))] @ w


def check_block(name, s_test, inn_map, y, person, group, sel, rep, bad):
    worst = 0.0
    if not (np.isfinite(s_test) == sel).all():
        bad.append(f"{name}: test score finiteness mismatch")
        return worst
    alarm = np.zeros(len(y), bool)
    for p in PEOPLE:
        te = sel & (person == p)
        tr = sel & (person != p)
        a = auc_pairs(s_test[te], y[te])
        d = abs(a - rep["auroc_per_fold"][p])
        worst = max(worst, d)
        if d > 1e-9:
            bad.append(f"{name} fold {p}: AUROC diff {d:.2e}")
        if inn_map is not None:
            thr = float(np.quantile(inn_map[p][tr & (y == 1)], 0.10))
            if abs(thr - rep["thresholds"][p]) > 1e-9:
                bad.append(f"{name} fold {p}: threshold diff")
            alarm[te] = s_test[te] >= thr
    dm = abs(np.mean([auc_pairs(s_test[sel & (person == p)], y[sel & (person == p)]) for p in PEOPLE]) - rep["auroc_mean"])
    worst = max(worst, dm)
    if dm > 1e-9:
        bad.append(f"{name}: mean AUROC diff {dm:.2e}")
    if inn_map is not None:
        sens = float(alarm[sel & (y == 1)].mean())
        if abs(sens - rep["test_sensitivity_pooled"]) > 1e-9:
            bad.append(f"{name}: pooled sens diff")
        for g, rep_fa in rep["false_alarm_by_benign_group"].items():
            fa = float(alarm[sel & (group == g)].mean())
            if abs(fa - rep_fa) > 1e-9:
                bad.append(f"{name} FA {g}: diff {abs(fa - rep_fa):.2e}")
    return worst


def main(out_dir=None):
    out_dir = Path(out_dir) if out_dir else OUT
    res = json.loads((out_dir / "results_v2.json").read_text())
    sc = np.load(out_dir / "scores_v2.npz")
    z = np.load(ROOT / "cache/netrad/spectrograms.npz")
    sid = [s.decode() if isinstance(s, bytes) else str(s) for s in z["sample_id"]]
    node = np.array([s.split("_")[0] for s in sid])
    person = np.array([s.split("_")[1] for s in sid])
    group = np.array([s.split("_")[2] for s in sid])
    assert (node == sc["node"]).all() and (person == sc["person"]).all() and (group == sc["group"]).all()

    bad = []
    worst = 0.0
    n_checked = 0

    # A: single-node blocks
    tag_map = {
        "L1envCV": "L1_envCV", "L2svd": "L2_svd", "L3deconfSvd": "L3_deconf_svd",
        "Cnoise": "C_noise", "CnoisePure": "C_noise_pure", "L4cnnNf": "L4_cnn_nf",
    }
    for tname, (pos, neg) in TASKS.items():
        y = np.isin(group, sorted(pos)).astype(int)
        for n in NODES:
            sel = np.isin(group, sorted(pos | neg)) & (node == n)
            for tag, rkey in tag_map.items():
                k = f"{tname}_{n}_{tag}"
                if k not in sc.files:
                    continue
                inn = {p: sc[f"{k}_inn_{p}"] for p in PEOPLE} if f"{k}_inn_P01" in sc.files else None
                worst = max(worst, check_block(k, sc[k], inn, y, person, group, sel, res["tasks"][tname][n][rkey], bad))
                n_checked += 1

        # Sensitivity table N1
        sel_n1 = np.isin(group, sorted(pos | neg)) & (node == "N1")
        for th in (20, 15, 12, 10):
            k = f"sens_{tname}_N1_th{th}"
            inn = {p: sc[f"{k}_inn_{p}"] for p in PEOPLE}
            worst = max(worst, check_block(k, sc[k], inn, y, person, group, sel_n1, res["threshold_sensitivity_N1"][tname][f"minus_{th}dB"], bad))
            n_checked += 1

        # B: 3-node fusion blocks
        for lname in ("L1_envCV", "L2_svd", "L3_deconf_svd", "C_noise", "C_noise_pure", "L4_cnn_nf"):
            kt = f"fus_{tname}_{lname}_test"
            if kt not in sc.files:
                continue
            keys = [str(x) for x in sc[f"fus_{tname}_{lname}_keys"]]
            fp = np.array([x.split("_")[0] for x in keys])
            fg = np.array([x.split("_")[1] for x in keys])
            fy = np.isin(fg, sorted(pos)).astype(int)
            inn = {p: sc[f"fus_{tname}_{lname}_inn_{p}"] for p in PEOPLE}
            worst = max(worst, check_block(f"fus_{tname}_{lname}", sc[kt], inn, fy, fp, fg, np.ones(len(keys), bool),
                                           res["tasks"][tname]["fusion_3node"][lname], bad))
            n_checked += 1

    print(f"A/B: {n_checked} score sets checked (incl. operating points and fusion); worst AUROC diff {worst:.1e}")

    # C: Independent IRLS refit of L2_svd on T1 / N1
    from tools.netrad_benchmark_v2 import svd_spectral_features
    X, nt = z["X"], z["n_time"]
    pos, neg = TASKS["T1"]
    sel = np.isin(group, sorted(pos | neg)) & (node == "N1")
    y = np.isin(group, sorted(pos)).astype(int)
    F = np.full((len(X), 18), np.nan)
    for i in np.flatnonzero(sel):
        F[i] = svd_spectral_features(X[i, :, :nt[i]].astype(np.float64))
    rep = res["tasks"]["T1"]["N1"]["L2_svd"]
    alarm = np.zeros(len(y), bool)
    aucs = {}
    for p in PEOPLE:
        tr, te = sel & (person != p), sel & (person == p)
        inn = np.full(len(y), np.nan)
        for q in PEOPLE:
            if q != p:
                a, b = tr & (person != q), tr & (person == q)
                inn[b] = irls(F[a], y[a])(F[b])
        thr = float(np.quantile(inn[tr & (y == 1)], 0.10))
        s = irls(F[tr], y[tr])(F[te])
        aucs[p] = auc_pairs(s, y[te])
        alarm[te] = s >= thr
    mean = float(np.mean(list(aucs.values())))
    sens = float(alarm[sel & (y == 1)].mean())
    fa = {g: float(alarm[sel & (group == g)].mean()) for g in sorted(neg)}
    print(f"C: T1/N1 L2_svd IRLS refit AUROC={mean:.4f} (rep {rep['auroc_mean']:.4f}), sens={sens:.3f} (rep {rep['test_sensitivity_pooled']:.3f}), FA={fa}")
    if abs(mean - rep["auroc_mean"]) > 0.01:
        bad.append(f"C: L2_svd refit AUROC diff {abs(mean - rep['auroc_mean']):.4f}")
    if abs(sens - rep["test_sensitivity_pooled"]) > 0.03:
        bad.append("C: L2_svd refit sensitivity diff > 3 pp")
    for g in fa:
        if abs(fa[g] - rep["false_alarm_by_benign_group"][g]) > 0.05:
            bad.append(f"C: L2_svd refit FA diff > 5 pp on {g}")

    # D: decision block consistency
    d = res["decision"]
    t1n1 = res["tasks"]["T1"]["N1"]
    cands = [k for k in ("L1_envCV", "L2_svd", "L4_cnn_nf") if k in t1n1]
    exp_best = max(cands, key=lambda k: t1n1[k]["inner_cv_auroc_mean"])
    if d["T1_N1_chosen_by_inner_cv"] != exp_best:
        bad.append("D: chosen learner mismatch")
    exp_band = "promising" if t1n1[exp_best]["auroc_mean"] >= 0.90 else ("uncertain" if t1n1[exp_best]["auroc_mean"] >= 0.70 else "not supported")
    if d["T1_N1_band"] != exp_band:
        bad.append("D: band mismatch")

    print("VERIFY FAIL:\n  " + "\n  ".join(bad) if bad else "VERIFY PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
