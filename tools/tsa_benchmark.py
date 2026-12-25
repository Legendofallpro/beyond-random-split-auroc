#!/usr/bin/env python3
"""Person-group-held-out zone detection on the DHS/TSA HD-AIT stage-1 scans, implementing
research/preregistration_tsa_v1.md exactly (no tuning).

Privacy: scans are body scans of volunteers. This script never saves, renders or plots any scan image or
per-pixel slice. The only on-disk derivative is the numeric 4x4-block-mean cache in cache/tsa/ (git-ignored);
results are numbers only.

  .venv/bin/python tools/tsa_benchmark.py build-cache    # one streaming pass over data/tsa_hdait/stage1_aps.tar.gz
  .venv/bin/python tools/tsa_benchmark.py                # benchmark (resumes from cache/tsa/parts/)

Env vars (smoke tests): TSA_EPOCHS (15), TSA_FOLDS ("0,1,2,3,4"), TSA_MODELS ("M1,Cbg,Cstd,Crand"),
TSA_MAX_SCANS (all). Any non-default value writes to results/tsa_benchmark/results_smoke_*.json and
cache/tsa/parts_smoke/ and never touches results_v1.json or cache/tsa/parts/.
"""
import csv
import json
import math
import os
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

try:
    from .thz_benchmark import cluster_boot
    from .uclm_baseline import auroc
except ImportError:  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from thz_benchmark import cluster_boot
    from uclm_baseline import auroc

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))

DATA = ROOT / "data" / "tsa_hdait"
CACHE = ROOT / "cache" / "tsa"
OUT = ROOT / "results" / "tsa_benchmark"
GROUPS_CSV = ROOT / "results" / "tsa_audit" / "person_groups.csv"
CACHE_X = CACHE / "aps_ds4.npy"
CACHE_INDEX = CACHE / "index.npz"

NA, NY, NX, HDR = 16, 660, 512, 512      # views, rows, cols (AYX uint16), header bytes
BLK = 4
NR, NC = NY // BLK, NX // BLK            # 165 x 128
NZONES = 17
K = 5
MODELS_ALL = ("M1", "Cbg", "Cstd", "Crand")
EDGE_FRAC = 0.10
SENS_TARGET = 0.90
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------ config / paths
def get_config(env=None):
    env = os.environ if env is None else env
    epochs = int(env.get("TSA_EPOCHS", 15))
    folds = tuple(int(f) for f in env.get("TSA_FOLDS", "0,1,2,3,4").split(",") if f.strip() != "")
    models = tuple(m.strip() for m in env.get("TSA_MODELS", ",".join(MODELS_ALL)).split(",") if m.strip())
    mx = env.get("TSA_MAX_SCANS", "")
    max_scans = int(mx) if mx.strip() else None
    for m in models:
        if m not in MODELS_ALL:
            raise ValueError(f"unknown model {m}")
    smoke = not (epochs == 15 and folds == (0, 1, 2, 3, 4) and models == MODELS_ALL and max_scans is None)
    return dict(epochs=epochs, folds=folds, models=models, max_scans=max_scans, smoke=smoke)


def output_paths(cfg):
    """(parts_dir, results_json, scores_npz). Smoke configs can never equal the real paths."""
    if not cfg["smoke"]:
        return CACHE / "parts", OUT / "results_v1.json", OUT / "test_scores_v1.npz"
    tag = "e%d_f%s_m%s_n%s" % (cfg["epochs"], "".join(map(str, cfg["folds"])), "-".join(cfg["models"]),
                                cfg["max_scans"] if cfg["max_scans"] is not None else "all")
    return CACHE / "parts_smoke", OUT / f"results_smoke_{tag}.json", OUT / f"test_scores_smoke_{tag}.npz"


# ------------------------------------------------------------------ cache building
def ds4_mean(a):
    """a: (16, 660, 512) uint16 -> (16, 165, 128) float32, 4x4 block means of the raw values / 65535."""
    s = a.reshape(a.shape[0], a.shape[1] // BLK, BLK, a.shape[2] // BLK, BLK).sum(axis=(2, 4), dtype=np.uint32)
    return (s.astype(np.float32) / float(BLK * BLK) / 65535.0).astype(np.float32)


def ds4_u16(a):
    """Cache representation: block mean of the raw values, rounded to uint16 (divide by 65535 on load)."""
    s = a.reshape(a.shape[0], a.shape[1] // BLK, BLK, a.shape[2] // BLK, BLK).sum(axis=(2, 4), dtype=np.uint32)
    return np.rint(s / float(BLK * BLK)).astype(np.uint16)


def read_labels():
    """Union of stage1_labels.csv and stage1_solution.csv -> {scan_id: (17,) int8}."""
    lab = {}
    for fn in ("stage1_labels.csv", "stage1_solution.csv"):
        with open(DATA / fn, newline="") as f:
            for r in csv.DictReader(f):
                sid, zone = r["Id"].rsplit("_Zone", 1)
                v = lab.setdefault(sid, np.full(NZONES, -1, np.int8))
                p = int(float(r["Probability"]))
                z = int(zone) - 1
                if v[z] not in (-1, p):
                    raise RuntimeError(f"conflicting label {sid} zone {zone}")
                v[z] = p
    for sid, v in lab.items():
        if (v < 0).any():
            raise RuntimeError(f"missing zone label for {sid}")
    return lab


def read_groups():
    with open(GROUPS_CSV, newline="") as f:
        return {r["scan_id"]: int(r["group_id"]) for r in csv.DictReader(f)}


def build_cache():
    CACHE.mkdir(parents=True, exist_ok=True)
    lab, grp = read_labels(), read_groups()
    ids = sorted(lab)
    missing = [i for i in ids if i not in grp]
    if missing:
        raise RuntimeError(f"{len(missing)} scans lack a group id")
    pos = {s: i for i, s in enumerate(ids)}
    tmp = CACHE / "aps_ds4.partial.npy"
    X = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint16, shape=(len(ids), NA, NR, NC))
    done = np.zeros(len(ids), bool)
    t0 = time.time()
    path = DATA / "stage1_aps.tar.gz"
    with tarfile.open(path, "r|*") as t:
        for m in t:
            if not m.isfile() or not m.name.endswith(".aps"):
                continue
            sid = os.path.basename(m.name)[:-4]
            if sid not in pos:
                raise RuntimeError(f"scan {sid} in tar but not in labels")
            if m.size != HDR + NA * NY * NX * 2:
                raise RuntimeError(f"unexpected member size for {sid}")
            b = t.extractfile(m).read()
            a = np.frombuffer(b, "<u2", count=NA * NY * NX, offset=HDR).reshape(NA, NY, NX)
            X[pos[sid]] = ds4_u16(a)
            done[pos[sid]] = True
            if done.sum() % 100 == 0:
                log(f"cache: {int(done.sum())} scans, {time.time() - t0:.0f}s")
    if not done.all():
        raise RuntimeError(f"{int((~done).sum())} labelled scans not found in the tar")
    X.flush()
    del X
    os.replace(tmp, CACHE_X)
    np.savez(CACHE_INDEX, scan_ids=np.array(ids), group_ids=np.array([grp[i] for i in ids], np.int64),
             labels=np.stack([lab[i] for i in ids]).astype(np.int8))
    log(f"cache done: {len(ids)} scans in {time.time() - t0:.0f}s -> {CACHE_X}")


def load_cache(max_scans=None):
    idx = np.load(CACHE_INDEX)
    ids, gid, Y = idx["scan_ids"], idx["group_ids"], idx["labels"]
    X = np.load(CACHE_X, mmap_mode="r")
    n = len(ids) if max_scans is None else min(max_scans, len(ids))
    sel = np.arange(n)
    Xs = np.ascontiguousarray(X[sel]) if max_scans is not None else np.load(CACHE_X)
    return Xs, Y[sel].astype(np.int8), gid[sel], ids[sel]


# ------------------------------------------------------------------ folds
def group_folds(group_ids, k=K):
    """Greedy by descending group size into the fold with fewest scans (ties -> lowest fold index);
    equal-size groups are ordered by group id. Returns the fold of each scan."""
    groups, counts = np.unique(group_ids, return_counts=True)
    order = sorted(range(len(groups)), key=lambda i: (-int(counts[i]), int(groups[i])))
    load = [0] * k
    fold_of_group = {}
    for i in order:
        f = min(range(k), key=lambda j: (load[j], j))
        fold_of_group[int(groups[i])] = f
        load[f] += int(counts[i])
    return np.array([fold_of_group[int(g)] for g in group_ids], int)


def random_folds(n, k=K, seed=2026):
    """Random balanced 5-fold split of scans, ignoring groups."""
    perm = np.random.default_rng(seed).permutation(n)
    f = np.empty(n, int)
    f[perm] = np.arange(n) % k
    return f


def split_indices(fold_of_scan, k, n_folds=K):
    """test = fold k, validation = fold (k+1) mod 5, train = the rest."""
    te = np.flatnonzero(fold_of_scan == k)
    va = np.flatnonzero(fold_of_scan == (k + 1) % n_folds)
    tr = np.flatnonzero((fold_of_scan != k) & (fold_of_scan != (k + 1) % n_folds))
    return tr, va, te


# ------------------------------------------------------------------ input transforms (numpy, on (B,16,H,W) in [0,1])
def edge_rows(h, frac=EDGE_FRAC):
    n = int(frac * h)       # 165 rows -> 16 rows at the top and at the bottom (16.5 truncated)
    m = np.zeros(h, bool)
    m[:n] = True
    m[h - n:] = True
    return m


def apply_bg(x):
    return (x * edge_rows(x.shape[-2]).astype(x.dtype)[:, None]).astype(x.dtype)


def apply_std(x, eps=1e-6):
    mu = x.mean(axis=(-2, -1), keepdims=True)
    sd = x.std(axis=(-2, -1), keepdims=True)
    return ((x - mu) / (sd + eps)).astype(x.dtype)


def prep(xu16, mode):
    """uint16 cache batch (B,16,H,W) -> float32 network input in [0,1] (or standardised for 'std')."""
    x = xu16.astype(np.float32) / 65535.0
    if mode == "bg":
        return apply_bg(x)
    if mode == "std":
        return apply_std(x)
    return x


# ------------------------------------------------------------------ metrics
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, np.float64)))


def p_set(Y):
    return Y.sum(1) >= 1


def P_auroc(S, Y):
    m = p_set(Y)
    return auroc(S[m].ravel(), Y[m].ravel())


def A_auroc(S, Y):
    return auroc(S.ravel(), Y.ravel())


def zone_aurocs(S, Y):
    m = p_set(Y)
    return [auroc(S[m, z], Y[m, z]) for z in range(NZONES)]


def threshold_at_sensitivity(pos_scores, sens=SENS_TARGET):
    """Largest threshold t with (score >= t) recall >= sens on the positives."""
    s = np.sort(np.asarray(pos_scores, float))[::-1]
    if len(s) == 0:
        return float("nan")
    k = max(1, int(math.ceil(round(sens * len(s), 9))))
    return float(s[k - 1])


def operating_counts(S, Y, t):
    """Counts at threshold t on a test set: zone hits within P, false alarms on threat-free zones of P scans
    (overall and per zone), any-alarm on no-threat scans."""
    m = p_set(Y)
    Sp, Yp = S[m], Y[m]
    pos, neg = Yp == 1, Yp == 0
    al = Sp >= t
    out = {"n_pos": int(pos.sum()), "hit": int((al & pos).sum()), "n_neg": int(neg.sum()), "fa": int((al & neg).sum()),
           "zone_n_pos": pos.sum(0).astype(int).tolist(), "zone_hit": (al & pos).sum(0).astype(int).tolist(),
           "zone_n_neg": neg.sum(0).astype(int).tolist(), "zone_fa": (al & neg).sum(0).astype(int).tolist(),
           "n_nothreat_scans": int((~m).sum()), "nothreat_any_alarm": int(((S[~m] >= t).any(1)).sum())}
    return out


def _rate(a, b):
    return float(a / b) if b else float("nan")


def operating_rates(c):
    return {"sensitivity": _rate(c["hit"], c["n_pos"]), "false_alarm_rate": _rate(c["fa"], c["n_neg"]),
            "zone_sensitivity": [_rate(a, b) for a, b in zip(c["zone_hit"], c["zone_n_pos"])],
            "zone_false_alarm_rate": [_rate(a, b) for a, b in zip(c["zone_fa"], c["zone_n_neg"])],
            "nothreat_scan_any_alarm_rate": _rate(c["nothreat_any_alarm"], c["n_nothreat_scans"]),
            "counts": c}


def add_counts(cs):
    out = {}
    for k in cs[0]:
        out[k] = ([sum(c[k][i] for c in cs) for i in range(len(cs[0][k]))] if isinstance(cs[0][k], list)
                  else sum(c[k] for c in cs))
    return out


def boot_diff(S, Y, groups, n=1000, seed=0):
    """Group-clustered bootstrap (same convention as cluster_boot) of A - P over resampled scans."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    vals = []
    for _ in range(n):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        St, Yt = S[take], Y[take]
        if 0 < Yt.sum() < Yt.size:
            p, a = P_auroc(St, Yt), A_auroc(St, Yt)
            if not (np.isnan(p) or np.isnan(a)):
                vals.append(a - p)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def pooled_ci(S, Y, groups, which):
    """cluster_boot CI (1000 resamples, seed 0) of P or A on scan-level arrays."""
    if which == "P":
        m = p_set(Y)
        s, y, g = S[m].ravel(), Y[m].ravel(), np.repeat(groups[m], NZONES)
    else:
        s, y, g = S.ravel(), Y.ravel(), np.repeat(groups, NZONES)
    return cluster_boot(s, y, g)


def evaluate_model(parts, Y_all, gid_all, ci=True):
    """parts: list of dicts (fold, test_idx, test_logits, val_idx, val_logits, best_epoch ...) for one model."""
    folds, per_zone_f, ops = [], [], []
    S_all, Y_cat, G_cat, F_cat, idx_cat = [], [], [], [], []
    for p in sorted(parts, key=lambda q: q["fold"]):
        St, Yt = sigmoid(p["test_logits"]), Y_all[p["test_idx"]].astype(int)
        Sv, Yv = sigmoid(p["val_logits"]), Y_all[p["val_idx"]].astype(int)
        P, A = P_auroc(St, Yt), A_auroc(St, Yt)
        zones = zone_aurocs(St, Yt)
        mv = p_set(Yv)
        thr = threshold_at_sensitivity(Sv[mv][Yv[mv] == 1])
        c = operating_counts(St, Yt, thr)
        folds.append({"fold": int(p["fold"]), "n_test_scans": int(len(St)), "n_test_P_scans": int(p_set(Yt).sum()),
                      "best_epoch": int(p["best_epoch"]), "val_P_best": float(p["val_P_best"]),
                      "val_P_history": [float(v) for v in p["val_P_history"]], "threshold": thr,
                      "P": P, "A": A, "A_minus_P": A - P, "per_zone_P_auroc": zones,
                      "operating": operating_rates(c), "train_seconds": float(p.get("seconds", float("nan")))})
        per_zone_f.append(zones)
        ops.append(c)
        S_all.append(St); Y_cat.append(Yt); G_cat.append(gid_all[p["test_idx"]]); F_cat.append(np.full(len(St), p["fold"]))
        idx_cat.append(p["test_idx"])
    S, Yc, G = np.concatenate(S_all), np.concatenate(Y_cat), np.concatenate(G_cat)
    mean = {k: float(np.nanmean([f[k] for f in folds])) for k in ("P", "A", "A_minus_P")}
    pooled = {"P": P_auroc(S, Yc), "A": A_auroc(S, Yc)}
    pooled["A_minus_P"] = pooled["A"] - pooled["P"]
    if ci:
        log("  bootstrap CIs ...")
        pooled["P_ci95"] = pooled_ci(S, Yc, G, "P")
        pooled["A_ci95"] = pooled_ci(S, Yc, G, "A")
        pooled["A_minus_P_ci95"] = boot_diff(S, Yc, G)
    pz = zone_aurocs(S, Yc)
    pooled_ops = add_counts(ops)
    out = {"folds": folds, "mean_over_folds": mean, "pooled": pooled,
           "per_zone_P_auroc": {"pooled": pz, "mean_over_folds": [float(np.nanmean([z[i] for z in per_zone_f])) if
                                                                   not all(np.isnan(z[i]) for z in per_zone_f) else float("nan")
                                                                   for i in range(NZONES)]},
           "operating_pooled": operating_rates(pooled_ops),
           "operating_mean_over_folds": {"sensitivity": float(np.nanmean([f["operating"]["sensitivity"] for f in folds])),
                                         "false_alarm_rate": float(np.nanmean([f["operating"]["false_alarm_rate"] for f in folds])),
                                         "nothreat_scan_any_alarm_rate": float(np.nanmean(
                                             [f["operating"]["nothreat_scan_any_alarm_rate"] for f in folds]))}}
    return out, np.concatenate(idx_cat), S, np.concatenate(F_cat)


def decide(res):
    """Decision rules of the preregistration, from mean-over-folds P."""
    d = {}
    m1 = res.get("M1")
    if not m1:
        return d
    p1 = m1["mean_over_folds"]["P"]
    d["M1_P_mean_over_folds"] = p1
    d["band"] = "promising" if p1 >= 0.90 else ("uncertain" if p1 >= 0.70 else "not supported")
    cbg, cstd, crand = res.get("Cbg"), res.get("Cstd"), res.get("Crand")
    if cbg:
        pb = cbg["mean_over_folds"]["P"]
        d["Cbg_P"] = pb
        d["Cbg_P_le_0.60"] = bool(pb <= 0.60)
        d["M1_minus_Cbg"] = p1 - pb
        d["M1_vs_Cbg_inconclusive_(<0.05)"] = bool(abs(p1 - pb) < 0.05)
        if pb > 0.60:
            d["flag"] = "C-bg P > 0.60: any M1 result is flagged as possibly shortcut-driven"
    if cstd:
        ps = cstd["mean_over_folds"]["P"]
        d["Cstd_P"] = ps
        d["abs(M1-Cstd)"] = abs(p1 - ps)
        d["Cstd_within_0.05_of_M1"] = bool(abs(p1 - ps) <= 0.05)
        d["M1_vs_Cstd_inconclusive_(<0.05)"] = bool(abs(p1 - ps) < 0.05)
    if cbg and cstd:
        d["object_linked"] = bool(d["Cbg_P_le_0.60"] and d["Cstd_within_0.05_of_M1"])
    fa = m1["operating_pooled"]["false_alarm_rate"]
    d["M1_false_alarm_rate_at_90pct_sens_pooled"] = fa
    d["M1_false_alarm_rate_mean_over_folds"] = m1["operating_mean_over_folds"]["false_alarm_rate"]
    d["screening_usable_(FA<=0.20)"] = bool(fa <= 0.20)
    if crand:
        d["Crand_P"] = crand["mean_over_folds"]["P"]
        d["identity_leak_inflation_(Crand_P-M1_P)"] = crand["mean_over_folds"]["P"] - p1
    return d


# ------------------------------------------------------------------ model
def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def make_net(h=NR, w=NC):
    import torch
    import torchvision

    class TSANet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            self.trunk = torch.nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
            self.reduce = torch.nn.Conv2d(512, 16, 1)
            with torch.no_grad():
                fh, fw = self.trunk(torch.zeros(1, 3, h, w)).shape[-2:]
            self.drop = torch.nn.Dropout(0.3)
            self.fc = torch.nn.Linear(NA * 16 * fh * fw, NZONES)
            self.register_buffer("mean", torch.tensor(MEAN))
            self.register_buffer("std", torch.tensor(STD))

        def forward(self, x, imagenet_norm=True):
            b = x.shape[0]
            v = x.reshape(b * NA, 1, x.shape[-2], x.shape[-1]).repeat(1, 3, 1, 1)
            if imagenet_norm:
                v = (v - self.mean) / self.std
            f = self.reduce(self.trunk(v))                 # (b*16, 16, fh, fw): spatial position kept
            return self.fc(self.drop(f.reshape(b, -1)))    # views concatenated

    return TSANet()


def predict(net, torch, X, idx, mode, dev, bs=16):
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            xb = torch.from_numpy(prep(X[idx[s:s + bs]], mode)).to(dev)
            out.append(net(xb, imagenet_norm=(mode != "std")).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, NZONES), np.float32)


def train_fold(X, Y, tr, va, te, mode, seed, epochs):
    import torch
    dev = device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss()
    Yf = Y.astype(np.float32)
    hist, best_v, best_state, best_ep = [], -np.inf, None, 0
    t_start = time.time()
    for ep in range(1, epochs + 1):
        t0 = time.time()
        net.train()
        order = rng.permutation(tr)
        tot = 0.0
        for s in range(0, len(order), 16):
            b = np.sort(order[s:s + 16])
            xb = torch.from_numpy(prep(X[b], mode)).to(dev)
            yb = torch.from_numpy(Yf[b]).to(dev)
            loss = lossf(net(xb, imagenet_norm=(mode != "std")), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(b)
        sv = sigmoid(predict(net, torch, X, va, mode, dev))
        v = P_auroc(sv, Y[va].astype(int))
        hist.append(v)
        log(f"    epoch {ep}/{epochs} train_loss {tot / max(len(order), 1):.4f} val_P {v:.4f} ({time.time() - t0:.0f}s)")
        sel = -np.inf if np.isnan(v) else v
        if best_state is None or sel > best_v:
            best_v, best_ep = sel, ep
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    val_logits = predict(net, torch, X, va, mode, dev)
    test_logits = predict(net, torch, X, te, mode, dev)
    secs = time.time() - t_start
    del net
    if dev == "mps":
        torch.mps.empty_cache()
    return dict(val_logits=val_logits, test_logits=test_logits, best_epoch=best_ep, val_P_best=best_v,
                val_P_history=np.array(hist, np.float64), seconds=secs)


def part_path(parts_dir, model, fold):
    return Path(parts_dir) / f"{model}_f{fold}.npz"


def run_part(cfg, parts_dir, model, fold, X, Y, fold_of_scan, sig):
    pp = part_path(parts_dir, model, fold)
    if pp.exists():
        z = np.load(pp, allow_pickle=False)
        if str(z["sig"]) == sig:
            log(f"[{model} fold {fold}] resume from {pp.name}")
            return {k: z[k] for k in z.files}
        log(f"[{model} fold {fold}] stale part (config changed), recomputing")
    tr, va, te = split_indices(fold_of_scan, fold)
    log(f"[{model} fold {fold}] train {len(tr)} val {len(va)} test {len(te)} scans")
    mode = {"M1": "none", "Cbg": "bg", "Cstd": "std", "Crand": "none"}[model]
    r = train_fold(X, Y, tr, va, te, mode, 2026 + fold, cfg["epochs"])
    r.update(fold=fold, test_idx=te, val_idx=va, sig=np.array(sig))
    Path(parts_dir).mkdir(parents=True, exist_ok=True)
    tmp = pp.with_name(pp.stem + ".tmp.npz")
    np.savez(tmp, **r)
    os.replace(tmp, pp)
    log(f"[{model} fold {fold}] done: best epoch {r['best_epoch']} val_P {r['val_P_best']:.4f} in {r['seconds']:.0f}s")
    return r


def main():
    cfg = get_config()
    parts_dir, res_path, sc_path = output_paths(cfg)
    log(f"config {cfg} -> {res_path.name}")
    X, Y, gid, ids = load_cache(cfg["max_scans"])
    log(f"loaded cache: {X.shape} uint16, {int(p_set(Y).sum())} threat-bearing scans, {len(np.unique(gid))} groups")
    gfold, rfold = group_folds(gid), random_folds(len(gid))
    sizes = [int((gfold == k).sum()) for k in range(K)]
    log(f"group-fold scan counts {sizes}; random-fold counts {np.bincount(rfold).tolist()}")
    sig_g = f"e{cfg['epochs']}|n{len(gid)}|group"
    sig_r = f"e{cfg['epochs']}|n{len(gid)}|random"
    results, all_scores, timing = {}, {}, {}
    for model in cfg["models"]:
        fo, sig = (rfold, sig_r) if model == "Crand" else (gfold, sig_g)
        parts = [run_part(cfg, parts_dir, model, f, X, Y, fo, sig) for f in cfg["folds"]]
        log(f"[{model}] evaluating")
        r, idx, S, F = evaluate_model(parts, Y, gid)
        results[model] = r
        timing[model] = float(sum(float(p["seconds"]) for p in parts))
        sc = np.full((len(gid), NZONES), np.nan, np.float32)
        fo_arr = np.full(len(gid), -1, np.int8)
        sc[idx] = S; fo_arr[idx] = F
        all_scores[model + "_scores"] = sc
        all_scores[model + "_test_fold"] = fo_arr
    out = {"preregistration": "research/preregistration_tsa_v1.md", "smoke": cfg["smoke"],
           "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
           "n_scans": int(len(gid)), "n_groups": int(len(np.unique(gid))),
           "group_fold_scan_counts": sizes, "models": results, "decision": decide(results),
           "train_seconds_total_by_model": timing}
    OUT.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(sc_path, scan_ids=ids, group_ids=gid, labels=Y, **all_scores)
    log(f"wrote {res_path} and {sc_path.name}")
    for m, r in results.items():
        log(f"{m}: mean-over-folds P {r['mean_over_folds']['P']:.3f} A {r['mean_over_folds']['A']:.3f} "
            f"pooled P {r['pooled']['P']:.3f} {r['pooled'].get('P_ci95')}")
    log(f"decision: {out['decision']}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build-cache":
        build_cache()
    else:
        main()
