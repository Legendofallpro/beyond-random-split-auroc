#!/usr/bin/env python3
"""UCL Shenley NetRAD benchmark v2 (follow-up, research/preregistration_netrad_v2.md).

Tests:
  1. Nested-CV envelope threshold selection (th in {10, 12, 15, 20} dB) + fixed-threshold sensitivity table.
  2. Literature-matched Fioranelli-style SVD + walking-band spectral features (L2-svd).
  3. Linearly de-confounded learners (L3-deconf-env, L3-deconf-svd) residualized against recording-level Fn6.
  4. Noise-floor-normalized 3-seed CNN (L4-cnn-nf) on T1 and T2.
  5. Full 3-node fusion with inner-CV operating-point FAs, fused C-noise / C-noise-pure,
     cross-node synchronization audit, and 50-permutation random-cell-pairing control.

Never modifies results_v1.json or scores_v1.npz. Writes results_v2.json and scores_v2.npz.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.physics_evaluate import fit_logreg  # noqa: E402
from tools.uclm_baseline import auroc  # noqa: E402

OUT = ROOT / "results/netrad_benchmark"
PEOPLE = ("P01", "P02", "P03", "P04")
NODES = ("N1", "N2", "N3")
DOP = -20.0 + np.arange(121) * (100.0 / 120.0)
DT = 10.0 / 646.0
TASKS = {
    "T1": (("CL4", "CL5", "CL6", "CL7"), ("CL1", "CL2", "CL3")),
    "T2": (("CL4", "CL5"), ("CL1",)),
    "T3a": (("CL4", "CL5"), ("CL2", "CL3")),
    "T3b": (("CL6", "CL7"), ("CL2", "CL3")),
}
THRESH_CANDS = (20.0, 15.0, 12.0, 10.0)  # ties favor 20.0 dB (v1 default)
SENS = 0.90
CNN_SEEDS = (2026, 2027, 2028)
BAND_LO, BAND_HI = 5.0, 60.0
BAND_MASK = (DOP >= BAND_LO) & (DOP <= BAND_HI)
DOP_BAND = DOP[BAND_MASK]
NOISE_MASK = DOP <= -8.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _dominant(x):
    s = x - x.mean()
    f = np.fft.rfftfreq(len(s), DT)
    p = np.abs(np.fft.rfft(s)) ** 2
    band = (f >= 0.5) & (f <= 3.0)
    if p[1:].sum() <= 0 or not band.any():
        return 0.0, 0.0
    return float(f[band][np.argmax(p[band])]), float(p[band].max() / p[1:].sum())


def gait_features_th(S, th_db=20.0):
    """Exact 17 gait features from v1 parameterized by envelope threshold `th_db` below column peak."""
    peak = S.max(0)
    fc = DOP[S.argmax(0)]
    above = S >= (peak - float(th_db))[None, :]
    idx = np.arange(121)[:, None]
    u = DOP[np.where(above, idx, -1).max(0)]
    l = DOP[np.where(above, idx, 999).min(0)]
    fcs = np.maximum(np.abs(fc), 5.0)
    up, lo, w = (u - fc) / fcs, (fc - l) / fcs, (u - l) / fcs
    P = 10.0 ** (S / 10.0)
    cen = (P * DOP[:, None]).sum(0) / P.sum(0)
    spread = np.sqrt((P * (DOP[:, None] - cen[None, :]) ** 2).sum(0) / P.sum(0)) / fcs
    fmed = max(abs(float(np.median(fc))), 5.0)
    tot = P.sum()
    q = lambda a: (np.median(a), np.subtract(*np.percentile(a, [75, 25])), np.percentile(a, 90))
    du, dc = _dominant(u), _dominant(fc)
    return np.array([
        np.median(fc), fc.std(), *q(up), *q(lo), np.median(w), spread.mean(), spread.std(),
        du[0], du[1], dc[0], dc[1], P[DOP > 1.5 * fmed].sum() / tot, P[DOP < 0.5 * fmed].sum() / tot,
    ], dtype=np.float64)


def svd_spectral_features(S):
    """18 literature-matched SVD + walking-band spectral features strictly in [+5, +60] Hz (Fioranelli-style)."""
    nf = float(np.median(S[NOISE_MASK]))
    Sb = S[BAND_MASK]
    peak_b = Sb.max(0)
    # SNR-clipped dB map strictly above noise floor
    S_snr = np.clip(Sb - nf, 0.0, 45.0)
    # Column-peak-normalized linear power masked to >= max(peak - 15, nf + 6)
    thr_col = np.maximum(peak_b - 15.0, nf + 6.0)
    mask_sig = Sb >= thr_col[None, :]
    # Ensure at least peak bin per column is kept so columns are never all zero
    argmax_b = Sb.argmax(0)
    mask_sig[argmax_b, np.arange(Sb.shape[1])] = True
    P = np.where(mask_sig, 10.0 ** ((Sb - peak_b[None, :]) / 10.0), 0.0)

    # SVD on linear power matrix P
    U, s, Vt = np.linalg.svd(P, full_matrices=False)
    e = s ** 2
    e_sum = float(e.sum()) + 1e-12
    e_frac = e / e_sum
    top5_p = [float(e_frac[k]) if k < len(e_frac) else 0.0 for k in range(5)]
    ent_p = float(-np.sum(e_frac * np.log(np.maximum(e_frac, 1e-12))) / np.log(max(len(e_frac), 2)))

    # SVD on SNR-clipped dB map
    _, s_db, _ = np.linalg.svd(S_snr, full_matrices=False)
    e_db = s_db ** 2
    e_db_frac = e_db / (float(e_db.sum()) + 1e-12)
    top3_db = [float(e_db_frac[k]) if k < len(e_db_frac) else 0.0 for k in range(3)]

    # Left singular vectors U[:, 0:2] Doppler-weighted centroid & spread
    u_stats = []
    for k in range(2):
        w = (U[:, k] ** 2) if k < U.shape[1] else np.ones(len(DOP_BAND)) / len(DOP_BAND)
        w = w / (w.sum() + 1e-12)
        c = float((w * DOP_BAND).sum())
        sd = float(np.sqrt(max(((w * (DOP_BAND - c) ** 2).sum()), 0.0)))
        u_stats.extend([c, sd])

    # Cadence from first right singular vector V[0, :]
    v0 = Vt[0] if Vt.shape[0] > 0 else np.zeros(Sb.shape[1])
    cad_f, cad_p = _dominant(v0)

    # Column-wise centroid & speed-normalized bandwidth strictly inside [+5, +60] Hz
    Psum = np.maximum(P.sum(0), 1e-12)
    cen = (P * DOP_BAND[:, None]).sum(0) / Psum
    bw = np.sqrt(np.maximum((P * (DOP_BAND[:, None] - cen[None, :]) ** 2).sum(0) / Psum, 0.0))
    bw_norm = bw / np.maximum(np.abs(cen), 5.0)

    return np.array([
        *top5_p, ent_p, *top3_db, *u_stats, cad_f, cad_p,
        float(np.median(cen)), float(bw_norm.mean()), float(bw_norm.std()),
    ], dtype=np.float64)


def noise_features_full(S):
    N = S[NOISE_MASK]
    return np.array([N.mean(), N.std(), *np.percentile(N, [10, 50, 90]), np.median(S), S.shape[1]], dtype=np.float64)


def noise_features_pure(S):
    N = S[NOISE_MASK]
    return np.array([N.mean(), N.std(), *np.percentile(N, [10, 50, 90])], dtype=np.float64)


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def fit_l1(Xtr, ytr):
    f = fit_logreg(Xtr, ytr)
    return lambda X: logit(f(X))


def fit_deconf(Xtr, Ntr, ytr, alpha=1e-2):
    """Fit ridge regression X ~ N on training split ONLY, residualize X, then fit L2-logistic."""
    mu_n, sd_n = Ntr.mean(0), Ntr.std(0) + 1e-9
    Ztr = (Ntr - mu_n) / sd_n
    A = np.c_[Ztr, np.ones(len(Ztr))]
    reg = np.eye(A.shape[1]) * alpha
    reg[-1, -1] = 0.0
    B = np.linalg.solve(A.T @ A + reg, A.T @ Xtr)
    Rtr = Xtr - A @ B
    clf = fit_l1(Rtr, ytr)

    def predict(Xte, Nte):
        Ate = np.c_[(Nte - mu_n) / sd_n, np.ones(len(Nte))]
        return clf(Xte - Ate @ B)

    return predict


def fit_cnn_nf(specs, ytr, seed, epochs=30, crop=256):
    """Noise-floor-normalized 4-block BatchNorm CNN."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nn = torch.nn
    dev = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"

    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]

    net = nn.Sequential(
        *block(1, 16), *block(16, 32), *block(32, 64), *block(64, 64),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1),
    ).to(dev)

    def prep(S):
        nf = float(np.median(S[NOISE_MASK]))
        return ((np.clip(S - nf, 6.0, 46.0) - 6.0) / 40.0).astype(np.float32)

    X = [prep(s) for s in specs]
    Y = torch.tensor(ytr, dtype=torch.float32, device=dev)
    pw = torch.tensor(float((ytr == 0).sum() / max((ytr == 1).sum(), 1)), dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    n = len(X)
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(n)
        for i in range(0, n, 32):
            b = perm[i:i + 32]
            xb = np.stack([X[j][:, (st := int(rng.integers(0, X[j].shape[1] - crop + 1))):st + crop] for j in b])
            out = net(torch.from_numpy(xb)[:, None].to(dev)).squeeze(1)
            loss = lossf(out, Y[torch.from_numpy(b).to(dev)])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()

    def predict(specs_te):
        outs = []
        with torch.no_grad():
            for s in specs_te:
                x = prep(s)
                starts = np.linspace(0, x.shape[1] - crop, 5).astype(int)
                xb = np.stack([x[:, a:a + crop] for a in starts])
                outs.append(float(net(torch.from_numpy(xb)[:, None].to(dev)).mean().cpu()))
        return np.array(outs, dtype=np.float64)

    return predict


def fit_cnn_nf_ens(specs, ytr, epochs=30):
    members = [fit_cnn_nf(specs, ytr, sd, epochs=epochs) for sd in CNN_SEEDS]
    return lambda te: np.mean([m(te) for m in members], axis=0)


# ---- nested LOPO helpers -------------------------------------------------------------------------
def nested_lopo_matrix(fit_fn, X, y, person, sel):
    test = np.full(len(y), np.nan)
    inner = {}
    for p in PEOPLE:
        tr, te = sel & (person != p), sel & (person == p)
        inn = np.full(len(y), np.nan)
        for q in PEOPLE:
            if q == p:
                continue
            a, b = tr & (person != q), tr & (person == q)
            inn[b] = fit_fn(X[a], y[a])(X[b])
        inner[p] = inn
        test[te] = fit_fn(X[tr], y[tr])(X[te])
    return test, inner


def nested_lopo_deconf(X, N6, y, person, sel):
    test = np.full(len(y), np.nan)
    inner = {}
    for p in PEOPLE:
        tr, te = sel & (person != p), sel & (person == p)
        inn = np.full(len(y), np.nan)
        for q in PEOPLE:
            if q == p:
                continue
            a, b = tr & (person != q), tr & (person == q)
            inn[b] = fit_deconf(X[a], N6[a], y[a])(X[b], N6[b])
        inner[p] = inn
        test[te] = fit_deconf(X[tr], N6[tr], y[tr])(X[te], N6[te])
    return test, inner


def nested_lopo_env_cv(F_by_th, y, person, sel):
    """Select envelope threshold th in THRESH_CANDS strictly by inner-LOPO AUROC inside each outer fold."""
    test = np.full(len(y), np.nan)
    inner = {}
    chosen_th = {}
    for p in PEOPLE:
        tr, te = sel & (person != p), sel & (person == p)
        best_th, best_auc, best_inn = THRESH_CANDS[0], -1.0, None
        for th in THRESH_CANDS:
            X = F_by_th[th]
            inn = np.full(len(y), np.nan)
            per_q = []
            for q in PEOPLE:
                if q == p:
                    continue
                a, b = tr & (person != q), tr & (person == q)
                inn[b] = fit_l1(X[a], y[a])(X[b])
                per_q.append(auroc(inn[b], y[b]))
            mean_q = float(np.mean(per_q))
            if mean_q > best_auc + 1e-12:
                best_auc, best_th, best_inn = mean_q, th, inn
        chosen_th[p] = float(best_th)
        inner[p] = best_inn
        X_sel = F_by_th[best_th]
        test[te] = fit_l1(X_sel[tr], y[tr])(X_sel[te])
    return test, inner, chosen_th


def summarise(test, inner, y, person, group, sel):
    per, thr, sens = {}, {}, {}
    pooled_alarm = np.zeros(len(y), bool)
    for p in PEOPLE:
        te = sel & (person == p)
        tr = sel & (person != p)
        per[p] = auroc(test[te], y[te])
        t = float(np.quantile(inner[p][tr & (y == 1)], 1.0 - SENS))
        thr[p] = t
        pooled_alarm[te] = test[te] >= t
        sens[p] = float(pooled_alarm[te & (y == 1)].mean())
    benign = sorted(set(group[sel & (y == 0)]))
    fa = {str(g): float(pooled_alarm[sel & (group == g)].mean()) for g in benign}
    pos_r = {str(g): float(pooled_alarm[sel & (group == g)].mean()) for g in sorted(set(group[sel & (y == 1)]))}
    inner_auc = float(np.mean([auroc(inner[p][sel & (person != p)], y[sel & (person != p)]) for p in PEOPLE]))
    sens_pooled = float(pooled_alarm[sel & (y == 1)].mean())
    max_fa = max(fa.values()) if fa else float("nan")
    return {
        "auroc_per_fold": per,
        "auroc_mean": float(np.mean(list(per.values()))),
        "auroc_min": float(min(per.values())),
        "auroc_max": float(max(per.values())),
        "inner_cv_auroc_mean": inner_auc,
        "thresholds": thr,
        "test_sensitivity_per_fold": sens,
        "test_sensitivity_pooled": sens_pooled,
        "false_alarm_by_benign_group": fa,
        "max_benign_false_alarm": float(max_fa),
        "usable_operating_point": bool(max_fa <= 0.20 and sens_pooled >= 0.85),
        "detection_by_positive_group": pos_r,
        "n_pos": int((sel & (y == 1)).sum()),
        "n_neg": int((sel & (y == 0)).sum()),
    }


def fusion_eval(test_by_node, inner_by_node, pos_groups, neg_groups, person, group, node, cell, seed=2026, n_perm=50):
    """Evaluate 3-node mean-logit fusion with inner-CV operating-point FAs and random-cell averaging control."""
    in_task = np.isin(group, pos_groups + neg_groups) & ~((person == "P04") & (group == "CL2"))
    # Map (person, group, cell) -> index per node
    idx_map = {n: {} for n in NODES}
    for i in np.flatnonzero(in_task):
        idx_map[str(node[i])][(str(person[i]), str(group[i]), int(cell[i]))] = i
    keys = sorted(set(idx_map["N1"]) & set(idx_map["N2"]) & set(idx_map["N3"]))
    fy = np.array([int(k[1] in pos_groups) for k in keys], dtype=int)
    fp = np.array([k[0] for k in keys])
    fg = np.array([k[1] for k in keys])
    fs_test = np.array([np.mean([test_by_node[n][idx_map[n][k]] for n in NODES]) for k in keys], dtype=np.float64)

    # Fused inner-CV scores for each outer fold p
    f_inner = {}
    for p in PEOPLE:
        arr = np.full(len(keys), np.nan)
        for ki, k in enumerate(keys):
            if k[0] != p:
                arr[ki] = np.mean([inner_by_node[n][p][idx_map[n][k]] for n in NODES])
        f_inner[p] = arr

    sel_all = np.ones(len(keys), dtype=bool)
    summ = summarise(fs_test, f_inner, fy, fp, fg, sel_all)

    # Random-cell-pairing control: shuffle N2 and N3 cell assignments within each (person, group)
    rng = np.random.default_rng(seed)
    by_pg = {}
    for ki, k in enumerate(keys):
        by_pg.setdefault((k[0], k[1]), []).append(ki)
    n1_vals = np.array([test_by_node["N1"][idx_map["N1"][k]] for k in keys])
    n2_vals = np.array([test_by_node["N2"][idx_map["N2"][k]] for k in keys])
    n3_vals = np.array([test_by_node["N3"][idx_map["N3"][k]] for k in keys])
    rand_aucs = []
    for _ in range(n_perm):
        p2 = np.empty(len(keys), dtype=int)
        p3 = np.empty(len(keys), dtype=int)
        for kis in by_pg.values():
            a = np.array(kis)
            p2[a] = rng.permutation(a)
            p3[a] = rng.permutation(a)
        rfs = (n1_vals + n2_vals[p2] + n3_vals[p3]) / 3.0
        rand_aucs.append(float(np.mean([auroc(rfs[fp == p], fy[fp == p]) for p in PEOPLE])))

    summ["n_triplets"] = len(keys)
    summ["random_cell_fusion_auroc_mean"] = float(np.mean(rand_aucs))
    summ["random_cell_fusion_auroc_sd"] = float(np.std(rand_aucs))
    summ["matched_minus_random_cell"] = float(summ["auroc_mean"] - np.mean(rand_aucs))
    summ["matched_beats_random_cell_by_005"] = bool(summ["matched_minus_random_cell"] >= 0.05)
    return summ, keys, fs_test, f_inner


def sync_audit(specs, nt, node, person, group, cell):
    """Cross-node synchronization audit from exact recording length and upper-envelope correlations."""
    idx_map = {}
    for i in range(len(specs)):
        idx_map[(str(node[i]), str(person[i]), str(group[i]), int(cell[i]))] = i
    # Compute 15 dB upper envelope per recording
    envs = {}
    for k, i in idx_map.items():
        s = specs[i]
        pk = s.max(0)
        u = DOP[np.where(s >= (pk - 15.0)[None, :], np.arange(121)[:, None], -1).max(0)]
        envs[k] = (int(nt[i]), u)

    exact_nt, total_trip = 0, 0
    pair_stats = {}
    for na, nb_ in (("N1", "N2"), ("N1", "N3"), ("N2", "N3")):
        same_c, diff_c = [], []
        for p in PEOPLE:
            for g in sorted(set(group)):
                if p == "P04" and g == "CL2":
                    continue
                cells = sorted({int(c) for (nn, pp, gg, c) in idx_map if nn == na and pp == p and gg == g})
                for c in cells:
                    if na == "N1" and nb_ == "N2":
                        if all((nn, p, g, c) in envs for nn in NODES):
                            total_trip += 1
                            if len({envs[(nn, p, g, c)][0] for nn in NODES}) == 1:
                                exact_nt += 1
                    if (na, p, g, c) not in envs or (nb_, p, g, c) not in envs:
                        continue
                    ua = envs[(na, p, g, c)][1]
                    ub = envs[(nb_, p, g, c)][1]
                    L = min(len(ua), len(ub))
                    if np.std(ua[:L]) > 0 and np.std(ub[:L]) > 0:
                        same_c.append(float(np.corrcoef(ua[:L], ub[:L])[0, 1]))
                    for c2 in cells:
                        if c2 == c or (nb_, p, g, c2) not in envs:
                            continue
                        ub2 = envs[(nb_, p, g, c2)][1]
                        L2 = min(len(ua), len(ub2))
                        if np.std(ua[:L2]) > 0 and np.std(ub2[:L2]) > 0:
                            diff_c.append(float(np.corrcoef(ua[:L2], ub2[:L2])[0, 1]))
        pair_stats[f"{na}_{nb_}"] = {
            "n_matched_pairs": len(same_c),
            "matched_corr_mean": float(np.mean(same_c)),
            "matched_corr_median": float(np.median(same_c)),
            "mismatched_corr_mean": float(np.mean(diff_c)),
            "mismatched_corr_median": float(np.median(diff_c)),
        }
    return {
        "n_triplets_checked": total_trip,
        "exact_n_time_match_count": exact_nt,
        "exact_n_time_match_fraction": float(exact_nt / max(total_trip, 1)),
        "envelope_correlations": pair_stats,
    }


def random_split_auroc(X, y, sel, seed=2026):
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(sel)
    fold = np.empty(len(y), int)
    fold[idx] = rng.permutation(len(idx)) % 4
    rs = np.full(len(y), np.nan)
    for k in range(4):
        tr, tt = sel & (fold != k), sel & (fold == k)
        rs[tt] = fit_l1(X[tr], y[tr])(X[tt])
    return float(np.mean([auroc(rs[sel & (fold == k)], y[sel & (fold == k)]) for k in range(4)]))


def band(a):
    return "promising" if a >= 0.90 else ("uncertain" if a >= 0.70 else "not supported")


def in_clean(a):
    return bool(0.40 <= a <= 0.60)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--cnn-epochs", type=int, default=30)
    ap.add_argument("--out-dir", default=str(OUT))
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)

    t_all = time.time()
    z = np.load(ROOT / "cache/netrad/spectrograms.npz")
    X, nt, node, person, group, cell = z["X"], z["n_time"], z["node"], z["person"], z["group"], z["cell"]
    specs = np.empty(len(X), dtype=object)
    for i in range(len(X)):
        specs[i] = X[i, :, :nt[i]].astype(np.float64)

    log(f"Loaded {len(specs)} spectrograms; extracting features (env thresholds {THRESH_CANDS}, SVD, noise)")
    F_by_th = {th: np.stack([gait_features_th(s, th) for s in specs]) for th in THRESH_CANDS}
    F_svd = np.stack([svd_spectral_features(s) for s in specs])
    Fn_full = np.stack([noise_features_full(s) for s in specs])
    Fn_pure = np.stack([noise_features_pure(s) for s in specs])
    Fn6 = Fn_full[:, :6]  # excludes constant n_cols for residualization
    for th, M in F_by_th.items():
        assert np.isfinite(M).all(), f"non-finite in F_by_th[{th}]"
    assert np.isfinite(F_svd).all() and np.isfinite(Fn_full).all() and np.isfinite(Fn_pure).all()

    sync = sync_audit(specs, nt, node, person, group, cell)
    log(f"Sync audit: exact n_time {sync['exact_n_time_match_count']}/{sync['n_triplets_checked']} "
        f"({sync['exact_n_time_match_fraction']:.1%}); N1-N2 corr {sync['envelope_correlations']['N1_N2']['matched_corr_mean']:.3f} vs "
        f"{sync['envelope_correlations']['N1_N2']['mismatched_corr_mean']:.3f}")

    res = {
        "preregistration": "research/preregistration_netrad_v2.md",
        "n": int(len(specs)),
        "sync_audit": sync,
        "tasks": {},
        "threshold_sensitivity_N1": {},
        "random_split_controls_T1_N1": {},
    }
    scores = {"node": node, "person": person, "group": group, "cell": cell}

    # Fixed-threshold sensitivity table on N1 across all tasks (transparent reporting)
    for tname, (pos, neg) in TASKS.items():
        y = np.isin(group, pos).astype(int)
        sel = np.isin(group, pos + neg) & (node == "N1")
        res["threshold_sensitivity_N1"][tname] = {}
        for th in THRESH_CANDS:
            te, inn = nested_lopo_matrix(fit_l1, F_by_th[th], y, person, sel)
            s = summarise(te, inn, y, person, group, sel)
            res["threshold_sensitivity_N1"][tname][f"minus_{int(th)}dB"] = s
            scores[f"sens_{tname}_N1_th{int(th)}"] = te
            for p_ in PEOPLE:
                scores[f"sens_{tname}_N1_th{int(th)}_inn_{p_}"] = inn[p_]

    # Main tasks x nodes x learners
    for tname, (pos, neg) in TASKS.items():
        y = np.isin(group, pos).astype(int)
        in_task = np.isin(group, pos + neg)
        res["tasks"][tname] = {}
        node_tests = {k: {} for k in ("L1_envCV", "L2_svd", "L3_deconf_env20", "L3_deconf_svd", "C_noise", "C_noise_pure", "L4_cnn_nf")}
        node_inns = {k: {} for k in node_tests}

        for n in NODES:
            sel = in_task & (node == n)
            r = {}

            # L1_envCV
            te, inn, chosen_th = nested_lopo_env_cv(F_by_th, y, person, sel)
            s = summarise(te, inn, y, person, group, sel)
            s["chosen_threshold_dB_per_fold"] = chosen_th
            r["L1_envCV"] = s
            node_tests["L1_envCV"][n], node_inns["L1_envCV"][n] = te, inn
            scores[f"{tname}_{n}_L1envCV"] = te
            for p_ in PEOPLE:
                scores[f"{tname}_{n}_L1envCV_inn_{p_}"] = inn[p_]

            # L2_svd
            te, inn = nested_lopo_matrix(fit_l1, F_svd, y, person, sel)
            r["L2_svd"] = summarise(te, inn, y, person, group, sel)
            node_tests["L2_svd"][n], node_inns["L2_svd"][n] = te, inn
            scores[f"{tname}_{n}_L2svd"] = te
            for p_ in PEOPLE:
                scores[f"{tname}_{n}_L2svd_inn_{p_}"] = inn[p_]

            # L3_deconf_env (using each outer fold's inner-CV selected threshold from L1_envCV -> clean deconf)
            # And also fixed L3_deconf_env12 / L3_deconf_env20 and L3_deconf_svd!
            # For strict reproducibility without nested complexity, deconf both v1 (-20 dB) and SVD (+5..+60 Hz), plus inner-CV env!
            te_d20, inn_d20 = nested_lopo_deconf(F_by_th[20.0], Fn6, y, person, sel)
            r["L3_deconf_env20"] = summarise(te_d20, inn_d20, y, person, group, sel)
            node_tests["L3_deconf_env20"][n], node_inns["L3_deconf_env20"][n] = te_d20, inn_d20
            scores[f"{tname}_{n}_L3deconfEnv20"] = te_d20

            te_d12, inn_d12 = nested_lopo_deconf(F_by_th[12.0], Fn6, y, person, sel)
            r["L3_deconf_env12"] = summarise(te_d12, inn_d12, y, person, group, sel)
            scores[f"{tname}_{n}_L3deconfEnv12"] = te_d12

            te_ds, inn_ds = nested_lopo_deconf(F_svd, Fn6, y, person, sel)
            r["L3_deconf_svd"] = summarise(te_ds, inn_ds, y, person, group, sel)
            node_tests["L3_deconf_svd"][n], node_inns["L3_deconf_svd"][n] = te_ds, inn_ds
            scores[f"{tname}_{n}_L3deconfSvd"] = te_ds
            for p_ in PEOPLE:
                scores[f"{tname}_{n}_L3deconfSvd_inn_{p_}"] = inn_ds[p_]

            # Controls: C_noise (v1 7-feat) and C_noise_pure (5-feat strictly DOP <= -8 Hz)
            te_cn, inn_cn = nested_lopo_matrix(fit_l1, Fn_full, y, person, sel)
            r["C_noise"] = summarise(te_cn, inn_cn, y, person, group, sel)
            node_tests["C_noise"][n], node_inns["C_noise"][n] = te_cn, inn_cn
            scores[f"{tname}_{n}_Cnoise"] = te_cn
            for p_ in PEOPLE:
                scores[f"{tname}_{n}_Cnoise_inn_{p_}"] = inn_cn[p_]

            te_cp, inn_cp = nested_lopo_matrix(fit_l1, Fn_pure, y, person, sel)
            r["C_noise_pure"] = summarise(te_cp, inn_cp, y, person, group, sel)
            node_tests["C_noise_pure"][n], node_inns["C_noise_pure"][n] = te_cp, inn_cp
            scores[f"{tname}_{n}_CnoisePure"] = te_cp
            for p_ in PEOPLE:
                scores[f"{tname}_{n}_CnoisePure_inn_{p_}"] = inn_cp[p_]

            # L4_cnn_nf on T1 and T2
            if tname in ("T1", "T2") and not a.no_cnn:
                t0 = time.time()
                te_c, inn_c = nested_lopo_matrix(lambda x, yy: fit_cnn_nf_ens(x, yy, epochs=a.cnn_epochs), specs, y, person, sel)
                r["L4_cnn_nf"] = summarise(te_c, inn_c, y, person, group, sel)
                node_tests["L4_cnn_nf"][n], node_inns["L4_cnn_nf"][n] = te_c, inn_c
                scores[f"{tname}_{n}_L4cnnNf"] = te_c
                for p_ in PEOPLE:
                    scores[f"{tname}_{n}_L4cnnNf_inn_{p_}"] = inn_c[p_]
                log(f"  {tname} {n} L4_cnn_nf done in {time.time() - t0:.1f}s: AUROC={r['L4_cnn_nf']['auroc_mean']:.3f} maxFA={r['L4_cnn_nf']['max_benign_false_alarm']:.1%}")

            res["tasks"][tname][n] = r
            log(f"{tname} {n}: envCV={r['L1_envCV']['auroc_mean']:.3f}(maxFA {r['L1_envCV']['max_benign_false_alarm']:.0%}) "
                f"svd={r['L2_svd']['auroc_mean']:.3f}(maxFA {r['L2_svd']['max_benign_false_alarm']:.0%}) "
                f"deconfSvd={r['L3_deconf_svd']['auroc_mean']:.3f} "
                f"Cnoise={r['C_noise']['auroc_mean']:.3f} Cpure={r['C_noise_pure']['auroc_mean']:.3f}")

        # 3-node fusion with full operating point, fused controls, and random-cell control
        fus = {}
        for lname in ("L1_envCV", "L2_svd", "L3_deconf_svd", "C_noise", "C_noise_pure", "L4_cnn_nf"):
            if len(node_tests[lname]) != 3:
                continue
            fsumm, fkeys, fs_test, f_inn = fusion_eval(
                node_tests[lname], node_inns[lname], pos, neg, person, group, node, cell
            )
            fus[lname] = fsumm
            scores[f"fus_{tname}_{lname}_test"] = fs_test
            scores[f"fus_{tname}_{lname}_keys"] = np.array([f"{k[0]}_{k[1]}_{k[2]}" for k in fkeys])
            for p_ in PEOPLE:
                scores[f"fus_{tname}_{lname}_inn_{p_}"] = f_inn[p_]
        res["tasks"][tname]["fusion_3node"] = fus
        log(f"{tname} FUSION: envCV={fus['L1_envCV']['auroc_mean']:.3f}(rand {fus['L1_envCV']['random_cell_fusion_auroc_mean']:.3f}, maxFA {fus['L1_envCV']['max_benign_false_alarm']:.0%}) "
            f"svd={fus['L2_svd']['auroc_mean']:.3f}(maxFA {fus['L2_svd']['max_benign_false_alarm']:.0%}) "
            f"Cnoise={fus['C_noise']['auroc_mean']:.3f} Cpure={fus['C_noise_pure']['auroc_mean']:.3f}")

    # Random-split controls on T1 / N1
    pos, neg = TASKS["T1"]
    y1 = np.isin(group, pos).astype(int)
    sel1 = np.isin(group, pos + neg) & (node == "N1")
    for th in THRESH_CANDS:
        lopo = res["threshold_sensitivity_N1"]["T1"][f"minus_{int(th)}dB"]["auroc_mean"]
        rand = random_split_auroc(F_by_th[th], y1, sel1)
        res["random_split_controls_T1_N1"][f"env_minus_{int(th)}dB"] = {
            "lopo_auroc": lopo, "random_split_auroc": rand, "inflation": rand - lopo,
        }
    lopo_svd = res["tasks"]["T1"]["N1"]["L2_svd"]["auroc_mean"]
    rand_svd = random_split_auroc(F_svd, y1, sel1)
    res["random_split_controls_T1_N1"]["L2_svd"] = {
        "lopo_auroc": lopo_svd, "random_split_auroc": rand_svd, "inflation": rand_svd - lopo_svd,
    }

    # Decisions (primary node N1)
    t1n1 = res["tasks"]["T1"]["N1"]
    t3a_n1 = res["tasks"]["T3a"]["N1"]
    t3b_n1 = res["tasks"]["T3b"]["N1"]
    # Choose best among preregistered non-control learners on inner CV
    cands = [k for k in ("L1_envCV", "L2_svd", "L4_cnn_nf") if k in t1n1]
    best_t1 = max(cands, key=lambda k: t1n1[k]["inner_cv_auroc_mean"])
    c_best = t1n1[best_t1]
    any_usable_single = any(t1n1[k]["usable_operating_point"] for k in cands)
    fus_t1 = res["tasks"]["T1"]["fusion_3node"]
    fus_cands = [k for k in ("L1_envCV", "L2_svd", "L4_cnn_nf") if k in fus_t1]
    any_usable_fusion = any(fus_t1[k]["usable_operating_point"] for k in fus_cands)

    def rifle_spec_clean(lname):
        a = t3a_n1[lname]["auroc_mean"]
        b = t3b_n1[lname]["auroc_mean"]
        cp_a = t3a_n1["C_noise_pure"]["auroc_mean"]
        cp_b = t3b_n1["C_noise_pure"]["auroc_mean"]
        return bool(a >= 0.70 and b >= 0.70 and in_clean(cp_a) and in_clean(cp_b))

    res["decision"] = {
        "T1_N1_chosen_by_inner_cv": best_t1,
        "T1_N1_chosen_auroc": c_best["auroc_mean"],
        "T1_N1_band": band(c_best["auroc_mean"]),
        "T1_N1_chosen_usable_operating_point": c_best["usable_operating_point"],
        "T1_N1_any_learner_usable": any_usable_single,
        "T1_fusion_any_learner_usable": any_usable_fusion,
        "T1_fusion_C_noise_flagged": bool(not in_clean(fus_t1["C_noise"]["auroc_mean"])),
        "T1_fusion_C_noise_pure_flagged": bool(not in_clean(fus_t1["C_noise_pure"]["auroc_mean"])),
        "T2_N1_C_noise_pure": res["tasks"]["T2"]["N1"]["C_noise_pure"]["auroc_mean"],
        "T2_N1_deconf_svd": res["tasks"]["T2"]["N1"]["L3_deconf_svd"]["auroc_mean"],
        "rifle_specific_clean_L1_envCV": rifle_spec_clean("L1_envCV"),
        "rifle_specific_clean_L2_svd": rifle_spec_clean("L2_svd"),
        "rifle_specific_clean_L3_deconf_svd": rifle_spec_clean("L3_deconf_svd"),
    }
    res["wall_seconds"] = round(time.time() - t_all, 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results_v2.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out_dir / "scores_v2.npz", **scores)
    log("DONE v2 in %.1fs; decision: %s" % (res["wall_seconds"], json.dumps(res["decision"])))


if __name__ == "__main__":
    main()
