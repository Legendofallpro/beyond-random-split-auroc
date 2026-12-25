"""UCL Shenley NetRAD benchmark, research/preregistration_netrad_v1.md: leave-one-person-out rifle detection from
micro-Doppler spectrograms, with shortcut controls. Reads cache/netrad/spectrograms.npz (built by tools/netrad_audit.py).

    .venv/bin/python tools/netrad_benchmark.py            # full run -> results/netrad_benchmark/results_v1.json, scores_v1.npz
    .venv/bin/python tools/netrad_benchmark.py --no-cnn   # features and controls only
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
DOP = -20.0 + np.arange(121) * (100.0 / 120.0)            # Hz, from the stored Dop_axis_lim_vals
DT = 10.0 / 646.0                                          # s per time column
TASKS = {                                                  # name: (positive groups, negative groups)
    "T1": (("CL4", "CL5", "CL6", "CL7"), ("CL1", "CL2", "CL3")),
    "T2": (("CL4", "CL5"), ("CL1",)),
    "T3a": (("CL4", "CL5"), ("CL2", "CL3")),
    "T3b": (("CL6", "CL7"), ("CL2", "CL3")),
}
SENS = 0.90
CNN_SEEDS = (2026, 2027, 2028)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---- features ------------------------------------------------------------------------------------
def _dominant(x):
    """Dominant frequency in 0.5-3 Hz of a time series and its share of non-DC power."""
    s = x - x.mean()
    f = np.fft.rfftfreq(len(s), DT)
    p = np.abs(np.fft.rfft(s)) ** 2
    band = (f >= 0.5) & (f <= 3.0)
    if p[1:].sum() <= 0 or not band.any():
        return 0.0, 0.0
    return float(f[band][np.argmax(p[band])]), float(p[band].max() / p[1:].sum())


def gait_features(S):
    """18 features of one dB spectrogram [121, T] (0 dB peak), as preregistered."""
    T = S.shape[1]
    peak = S.max(0)
    fc = DOP[S.argmax(0)]
    above = S >= (peak - 20.0)[None, :]
    idx = np.arange(121)[:, None]
    u = DOP[np.where(above, idx, -1).max(0)]
    l = DOP[np.where(above, idx, 999).min(0)]
    fcs = np.maximum(np.abs(fc), 5.0)                      # guard against clutter-dominated columns
    up, lo, w = (u - fc) / fcs, (fc - l) / fcs, (u - l) / fcs
    P = 10.0 ** (S / 10.0)
    cen = (P * DOP[:, None]).sum(0) / P.sum(0)
    spread = np.sqrt((P * (DOP[:, None] - cen[None, :]) ** 2).sum(0) / P.sum(0)) / fcs
    fmed = max(abs(float(np.median(fc))), 5.0)
    tot = P.sum()
    q = lambda a: (np.median(a), np.subtract(*np.percentile(a, [75, 25])), np.percentile(a, 90))
    du, dc = _dominant(u), _dominant(fc)
    return np.array([np.median(fc), fc.std(), *q(up), *q(lo), np.median(w), spread.mean(), spread.std(),
                     du[0], du[1], dc[0], dc[1], P[DOP > 1.5 * fmed].sum() / tot, P[DOP < 0.5 * fmed].sum() / tot], float)


def noise_features(S):
    """Signal-free content only: Doppler bins -20..-8 Hz, plus overall median level and number of columns."""
    N = S[DOP <= -8.0]
    return np.array([N.mean(), N.std(), *np.percentile(N, [10, 50, 90]), np.median(S), S.shape[1]], float)


# ---- learners ------------------------------------------------------------------------------------
def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def fit_l1(Xtr, ytr):
    f = fit_logreg(Xtr, ytr)
    return lambda X: logit(f(X))


def fit_cnn(specs, ytr, seed, epochs=40, crop=256):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nn = torch.nn
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
    net = nn.Sequential(*block(1, 16), *block(16, 32), *block(32, 64), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1)).to(dev)
    prep = lambda S: np.clip(S, -50.0, 0.0) / 50.0 + 1.0
    X = [prep(s).astype(np.float32) for s in specs]
    Y = torch.tensor(ytr, dtype=torch.float32, device=dev)
    pw = torch.tensor(float((ytr == 0).sum() / max((ytr == 1).sum(), 1)), device=dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    n = len(X)
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(n)
        for i in range(0, n, 32):
            b = perm[i:i + 32]
            xb = np.stack([X[j][:, (s := rng.integers(0, X[j].shape[1] - crop + 1)):s + crop] for j in b])
            out = net(torch.from_numpy(xb)[:, None].to(dev)).squeeze(1)
            loss = lossf(out, Y[torch.from_numpy(b).to(dev)])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()

    def predict(specs_te):
        outs = []
        with torch.no_grad():
            for s in specs_te:
                x = prep(s).astype(np.float32)
                starts = np.linspace(0, x.shape[1] - crop, 5).astype(int)
                xb = np.stack([x[:, a:a + crop] for a in starts])
                outs.append(float(net(torch.from_numpy(xb)[:, None].to(dev)).mean().cpu()))
        return np.array(outs)
    return predict


def fit_cnn_ens(specs, ytr):
    members = [fit_cnn(specs, ytr, sd) for sd in CNN_SEEDS]
    return lambda te: np.mean([m(te) for m in members], axis=0)


# ---- evaluation ----------------------------------------------------------------------------------
def nested_lopo(fit, data, y, person, sel):
    """Outer leave-one-person-out with inner out-of-person scores. `data` is indexable by an index array.
    Returns test scores (NaN outside `sel`) and, per outer fold, the inner-CV scores of the training rows."""
    test = np.full(len(y), np.nan)
    inner = {}
    for p in PEOPLE:
        tr, te = sel & (person != p), sel & (person == p)
        inn = np.full(len(y), np.nan)
        for q in PEOPLE:
            if q == p:
                continue
            a, b = tr & (person != q), tr & (person == q)
            inn[b] = fit(data(a), y[a])(data(b))
        inner[p] = inn
        test[te] = fit(data(tr), y[tr])(data(te))
    return test, inner


def summarise(test, inner, y, person, group, sel):
    per, thr, sens, fa = {}, {}, {}, {}
    pooled_alarm = np.zeros(len(y), bool)
    for p in PEOPLE:
        te = sel & (person == p)
        per[p] = auroc(test[te], y[te])
        tr = sel & (person != p)
        t = float(np.quantile(inner[p][tr & (y == 1)], 1 - SENS))
        thr[p] = t
        pooled_alarm[te] = test[te] >= t
        sens[p] = float(pooled_alarm[te & (y == 1)].mean())
    benign = sorted(set(group[sel & (y == 0)]))
    fa = {g: float(pooled_alarm[sel & (group == g)].mean()) for g in benign}
    pos = {g: float(pooled_alarm[sel & (group == g)].mean()) for g in sorted(set(group[sel & (y == 1)]))}
    inner_auc = float(np.mean([auroc(inner[p][sel & (person != p)], y[sel & (person != p)]) for p in PEOPLE]))
    return {"auroc_per_fold": per, "auroc_mean": float(np.mean(list(per.values()))), "auroc_min": float(min(per.values())),
            "auroc_max": float(max(per.values())), "inner_cv_auroc_mean": inner_auc, "thresholds": thr,
            "test_sensitivity_per_fold": sens, "test_sensitivity_pooled": float(pooled_alarm[sel & (y == 1)].mean()),
            "false_alarm_by_benign_group": fa, "detection_by_rifle_group": pos, "n_pos": int((sel & (y == 1)).sum()),
            "n_neg": int((sel & (y == 0)).sum())}


def band(a):
    return "promising" if a >= 0.90 else ("uncertain" if a >= 0.70 else "not supported")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cnn", action="store_true")
    a = ap.parse_args(argv)
    z = np.load(ROOT / "cache/netrad/spectrograms.npz")
    X, nt, node, person, group, cell = z["X"], z["n_time"], z["node"], z["person"], z["group"], z["cell"]
    specs = np.empty(len(X), dtype=object)
    for i in range(len(X)):
        specs[i] = X[i, :, :nt[i]].astype(np.float64)
    log(f"{len(specs)} spectrograms; computing features")
    F = np.stack([gait_features(s) for s in specs])
    Fn = np.stack([noise_features(s) for s in specs])
    assert np.isfinite(F).all() and np.isfinite(Fn).all()
    res = {"preregistration": "research/preregistration_netrad_v1.md", "n": int(len(specs)), "tasks": {}, "controls": {}}
    scores = {}
    feat = lambda M: (lambda idx: M[idx])
    spec = lambda idx: specs[idx]

    for tname, (pos, neg) in TASKS.items():
        y = np.isin(group, pos).astype(int)
        in_task = np.isin(group, pos + neg)
        res["tasks"][tname] = {}
        for n in NODES:
            sel = in_task & (node == n)
            te, inn = nested_lopo(fit_l1, feat(F), y, person, sel)
            r = {"L1": summarise(te, inn, y, person, group, sel)}
            scores[f"{tname}_{n}_L1"] = te
            te_n, inn_n = nested_lopo(fit_l1, feat(Fn), y, person, sel)
            r["C_noise"] = summarise(te_n, inn_n, y, person, group, sel)
            scores[f"{tname}_{n}_Cnoise"] = te_n
            if tname == "T1" and not a.no_cnn:
                t0 = time.time()
                te_c, inn_c = nested_lopo(fit_cnn_ens, spec, y, person, sel)
                r["L2"] = summarise(te_c, inn_c, y, person, group, sel)
                scores[f"{tname}_{n}_L2"] = te_c
                log(f"{tname} {n} CNN done in {time.time() - t0:.0f}s")
                r["chosen"] = "L2" if r["L2"]["inner_cv_auroc_mean"] > r["L1"]["inner_cv_auroc_mean"] else "L1"
            else:
                r["chosen"] = "L1"
            res["tasks"][tname][n] = r
            c = r[r["chosen"]]
            log(f"{tname} {n}: chosen {r['chosen']} AUROC mean {c['auroc_mean']:.3f} [{c['auroc_min']:.3f}-{c['auroc_max']:.3f}] "
                f"L1 {r['L1']['auroc_mean']:.3f} C-noise {r['C_noise']['auroc_mean']:.3f}")
        # fusion: mean logit over nodes, pairing by (person, group, cell); P04/CL2 excluded
        fus = {}
        for lname in ("L1", "L2"):
            if f"{tname}_N1_{lname}" not in scores:
                continue
            key = lambda i: (person[i], group[i], int(cell[i]))
            ok = in_task & ~((person == "P04") & (group == "CL2"))
            maps = {n: {key(i): scores[f"{tname}_{n}_{lname}"][i] for i in np.flatnonzero(ok & (node == n))} for n in NODES}
            keys = sorted(set(maps["N1"]) & set(maps["N2"]) & set(maps["N3"]))
            fs = np.array([np.mean([maps[n][k] for n in NODES]) for k in keys])
            fy = np.array([int(k[1] in pos) for k in keys]); fp = np.array([k[0] for k in keys])
            per = {p: auroc(fs[fp == p], fy[fp == p]) for p in PEOPLE}
            fus[lname] = {"auroc_per_fold": per, "auroc_mean": float(np.mean(list(per.values()))), "n": len(keys)}
        res["tasks"][tname]["fusion_mean_logit_unverified_pairing"] = fus

    # controls on T1 / N1
    y = np.isin(group, TASKS["T1"][0]).astype(int)
    sel = np.isin(group, TASKS["T1"][0] + TASKS["T1"][1]) & (node == "N1")
    rng = np.random.default_rng(2026)
    yp = y.copy()
    for p in PEOPLE:
        m = np.flatnonzero(sel & (person == p)); yp[m] = rng.permutation(y[m])
    te, inn = nested_lopo(fit_l1, feat(F), yp, person, sel)
    res["controls"]["C_perm_T1_N1_L1"] = {"auroc_mean": float(np.mean([auroc(te[sel & (person == p)], yp[sel & (person == p)]) for p in PEOPLE]))}
    idx = np.flatnonzero(sel); fold = np.empty(len(y), int); fold[idx] = rng.permutation(len(idx)) % 4
    rs = np.full(len(y), np.nan)
    for k in range(4):
        tr, tt = sel & (fold != k), sel & (fold == k)
        rs[tt] = fit_l1(F[tr], y[tr])(F[tt])
    rand = float(np.mean([auroc(rs[sel & (fold == k)], y[sel & (fold == k)]) for k in range(4)]))
    l1 = res["tasks"]["T1"]["N1"]["L1"]["auroc_mean"]
    res["controls"]["C_rand_T1_N1_L1"] = {"auroc_mean_random_split": rand, "inflation_over_person_split": rand - l1}

    # decisions (primary node N1)
    t1 = res["tasks"]["T1"]["N1"]; c = t1[t1["chosen"]]
    res["decision"] = {
        "T1_N1_learner": t1["chosen"], "T1_N1_auroc_mean": c["auroc_mean"], "T1_band": band(c["auroc_mean"]),
        "T1_usable_operating_point": bool(max(c["false_alarm_by_benign_group"].values()) <= 0.20 and c["test_sensitivity_pooled"] >= 0.85),
        "C_noise_T1_N1": t1["C_noise"]["auroc_mean"], "C_noise_flag": bool(t1["C_noise"]["auroc_mean"] > 0.60),
        "T2_N1": res["tasks"]["T2"]["N1"]["L1"]["auroc_mean"], "T3a_N1": res["tasks"]["T3a"]["N1"]["L1"]["auroc_mean"],
        "T3b_N1": res["tasks"]["T3b"]["N1"]["L1"]["auroc_mean"],
        "rifle_specific": bool(res["tasks"]["T3a"]["N1"]["L1"]["auroc_mean"] >= 0.70 and res["tasks"]["T3b"]["N1"]["L1"]["auroc_mean"] >= 0.70),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results_v1.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / "scores_v1.npz", node=node, person=person, group=group, cell=cell, **scores)
    log("decision: " + json.dumps(res["decision"]))


if __name__ == "__main__":
    main()
