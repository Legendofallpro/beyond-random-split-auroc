#!/usr/bin/env python3
"""Stage 2 of Q3: separability bounds from simulated images (physics/PREREGISTRATION.md).

Per run and task: (L1) logistic regression on rotation/translation-tolerant features, (L2) small
CNN; bound = max test AUROC (an optimistic upper bound by design). Leakage control: object pixels
(footprint + 1 PSF) replaced by the matched object-free draw; AUROC must collapse toward 0.5.
"""
import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .uclm_baseline import auroc
except ImportError:
    from uclm_baseline import auroc

TASKS = {"a_anomaly": lambda y: (y > 0).astype(int), "b_weapon_vs_benign": lambda y: (y == 1).astype(int)}


def logmag(images):
    L = np.log10(np.abs(images) + 1e-30)
    return (L - np.median(L, axis=(1, 2), keepdims=True)).astype(np.float32)


def features(L):
    n = len(L)
    flat = L.reshape(n, -1)
    hist = np.stack([np.histogram(x, bins=16, range=(-1, 3))[0] for x in flat]) / flat.shape[1]
    q = np.percentile(flat, [50, 75, 90, 95, 99, 100], axis=1).T
    F = np.abs(np.fft.fftshift(np.fft.fft2(L - L.mean(axis=(1, 2), keepdims=True)), axes=(1, 2))) ** 2
    h, w = L.shape[1:]
    yy, xx = np.indices((h, w)); rr = np.hypot(yy - h // 2, xx - w // 2)
    edges = np.linspace(0, rr.max() + 1e-9, 9)
    psd = np.stack([np.log1p(F[:, (rr >= a) & (rr < b)].mean(1)) for a, b in zip(edges[:-1], edges[1:])], 1)
    area = np.stack([(flat > t).mean(1) for t in (0.3, 0.6, 1.0, 1.5)], 1)
    shape = []
    for x in L:
        thr = np.percentile(x, 90)
        wgt = np.clip(x - thr, 0, None)
        s = wgt.sum() + 1e-9
        cy, cx = (yy * wgt).sum() / s, (xx * wgt).sum() / s
        cov = np.array([[((yy - cy) ** 2 * wgt).sum(), ((yy - cy) * (xx - cx) * wgt).sum()],
                        [((yy - cy) * (xx - cx) * wgt).sum(), ((xx - cx) ** 2 * wgt).sum()]]) / s
        ev = np.sqrt(np.clip(np.sort(np.linalg.eigvalsh(cov))[::-1], 0, None))
        shape.append([ev[0], ev[1], ev[1] / (ev[0] + 1e-9)])
    return np.concatenate([hist, q, psd, area, np.array(shape)], 1).astype(np.float64)


def fit_logreg(X, y, l2=1e-2, iters=3000, lr=0.2):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A = (X - mu) / sd
    w = np.zeros(A.shape[1]); b = 0.0
    pw = (y == 0).sum() / max((y == 1).sum(), 1)
    sw = np.where(y == 1, pw, 1.0); sw /= sw.mean()
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A @ w + b)))
        g = sw * (p - y)
        w -= lr * (A.T @ g / len(A) + l2 * w); b -= lr * g.mean()
    return lambda Z: 1 / (1 + np.exp(-np.clip(((Z - mu) / sd) @ w + b, -50, 50)))


def fit_cnn(Ltr, ytr, seed=2026, epochs=30):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Ltr)); nv = len(idx) // 5
    va, tr = idx[:nv], idx[nv:]
    nn = torch.nn
    net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))
    X = torch.tensor(np.clip(Ltr, -2, 4)[:, None]); Y = torch.tensor(ytr, dtype=torch.float32)
    pw = torch.tensor(float((ytr[tr] == 0).sum() / max((ytr[tr] == 1).sum(), 1)))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    best = (-1, None)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]; xb = X[b].clone()
            if torch.rand(1, generator=g) < 0.5: xb = xb.flip(3)
            if torch.rand(1, generator=g) < 0.5: xb = xb.flip(2)
            loss = lossf(net(xb).squeeze(1), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = auroc(torch.sigmoid(net(X[va])).squeeze(1).numpy(), ytr[va])
        if v > best[0]:
            best = (v, {k: t.clone() for k, t in net.state_dict().items()})
    net.load_state_dict(best[1]); net.eval()

    def predict(L):
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor(np.clip(L, -2, 4)[:, None]))).squeeze(1).numpy()
    return predict


def boot_ci(s, y, n=1000, seed=0):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(auroc(s[i], y[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def decision(bound, leak):
    if leak > 0.6:
        return "FLAGGED_LEAKAGE"
    return "physically_promising" if bound >= 0.90 else "uncertain" if bound >= 0.70 else "not_supported"


def evaluate_file(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    lab, sp = d["labels"], d["splits"]
    L = logmag(d["images"])
    masked = np.where(d["masks"], d["matched_empty"], d["images"])
    Lm = logmag(masked)
    tr, te = sp == "train", sp == "test"
    Ftr, Fte, Fm = features(L[tr]), features(L[te]), features(Lm[te])
    out = {k: meta[k] for k in ("run", "system", "range_m", "snr_db", "aperture_m", "n_elements", "res_cross_m")}
    for task, fy in TASKS.items():
        ytr, yte = fy(lab[tr]), fy(lab[te])
        lr = fit_logreg(Ftr, ytr); cnn = fit_cnn(L[tr], ytr)
        res = {}
        for name, s_te, s_m in (("L1_logreg_features", lr(Fte), lr(Fm)), ("L2_cnn", cnn(L[te]), cnn(Lm[te]))):
            res[name] = {"auroc": auroc(s_te, yte), "ci95": boot_ci(s_te, yte), "leakage_masked_auroc": auroc(s_m, yte)}
            if task == "b_weapon_vs_benign":
                res[name]["pairwise"] = {c: auroc(np.r_[s_te[lab[te] == 1], s_te[lab[te] == k]],
                                                  np.r_[np.ones((lab[te] == 1).sum()), np.zeros((lab[te] == k).sum())])
                                         for k, c in ((0, "vs_none"), (2, "vs_phone"), (3, "vs_keys"))}
        best = max(res, key=lambda k: res[k]["auroc"])
        res["bound"] = {"learner": best, "auroc": res[best]["auroc"], "ci95": res[best]["ci95"],
                        "leakage_masked_auroc": res[best]["leakage_masked_auroc"],
                        "decision": decision(res[best]["auroc"], res[best]["leakage_masked_auroc"])}
        out[task] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/physics")
    ap.add_argument("--out", default="results/physics/separability")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(a.cache).glob("*.npz")):
        o = Path(a.out) / (p.stem + ".json")
        if o.exists() and o.stat().st_mtime > p.stat().st_mtime:
            continue
        r = evaluate_file(p)
        o.write_text(json.dumps(r, indent=1))
        print(r["run"], {t: (round(r[t]["bound"]["auroc"], 3), round(r[t]["bound"]["leakage_masked_auroc"], 3),
                             r[t]["bound"]["decision"]) for t in TASKS}, flush=True)


if __name__ == "__main__":
    main()
