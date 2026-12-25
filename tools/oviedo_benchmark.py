#!/usr/bin/env python3
"""Preregistered leave-one-clothing-out benchmark on the Oviedo handheld 60 GHz dataset
(research/preregistration_oviedo_v1.md, including its "Clarification" section).

Data: Mahdipour, Laviada, Las-Heras, Sookhak, IEEE DataPort doi:10.21227/t0pa-t236 (raw files stay in data/, git-ignored).
Only DataSetHandHeld1 is used (folders 2-5 are byte-identical re-splits); folds are defined here by clothing
block = (case - 1) // 50.

  .venv/bin/python -I tools/oviedo_benchmark.py                       # full run (5 folds, 10 epochs)
  OVIEDO_EPOCHS=1 OVIEDO_FOLDS=0 .venv/bin/python -I tools/oviedo_benchmark.py   # smoke test

Smoke settings (epochs != 10 or a fold subset) write to cache/oviedo/parts/e<E>/ and
results/oviedo_benchmark/results_smoke_*.json, never to results_v1.json.
No hyperparameter is tuned; everything not fixed in the plan is fixed here once and documented.
"""
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# --------------------------------------------------------------------------- constants (all from the plan)
CLASSES = ("Ceramic_Knife", "Flour", "Gun", "Metal_Knife", "NoObject", "Synthetic_Bomb")
CIDX = {c: i for i, c in enumerate(CLASSES)}
THREAT = (CIDX["Gun"], CIDX["Metal_Knife"], CIDX["Ceramic_Knife"], CIDX["Synthetic_Bomb"])
FLOUR, NOOBJ, CERAMIC = CIDX["Flour"], CIDX["NoObject"], CIDX["Ceramic_Knife"]
# task -> (positive classes, classes included in the evaluation set)
TASKS = {
    "T1": (THREAT, tuple(range(6))),
    "T2": ((CERAMIC,), (CERAMIC, FLOUR, NOOBJ)),
    "T3": (tuple(c for c in range(6) if c != NOOBJ), tuple(range(6))),
}
H = W = 81
OFF_RE, OFF_IM = 128, 122
N_BLOCKS = 5
CASES_PER_BLOCK = 50
EXPECTED_UNIQUE = 130127
SEED0 = 2026
BATCH = 256
LR = 1e-3
M0_L2 = 1e-3
OP_SENS = 0.90
BANDS = ((0.90, "promising"), (0.70, "uncertain"), (-1.0, "not supported"))
BOOT_N, BOOT_SEED = 1000, 0

DATA = ROOT / "data/oviedo_mmw/Dataset1-5_HR_MMW_CV_Data/DataSetHandHeld1"
MANIFEST = ROOT / "cache/oviedo/oviedo_manifest.tsv.gz"
FRAMES = ROOT / "cache/oviedo/unique_frames.npy"
INDEX = ROOT / "cache/oviedo/unique_frames_index.npz"
M0FEAT = ROOT / "cache/oviedo/m0_features.npy"
PARTS = ROOT / "cache/oviedo/parts"
OUT = ROOT / "results/oviedo_benchmark"

MODELS = ["M0", "M1_complex", "M1_magnitude", "Cstd_complex", "Cstd_magnitude", "Cshuf_complex", "Cshuf_magnitude"]
CNN_SPEC = {  # model -> (input, control)
    "M1_complex": ("complex", "none"), "M1_magnitude": ("magnitude", "none"),
    "Cstd_complex": ("complex", "std"), "Cstd_magnitude": ("magnitude", "std"),
    "Cshuf_complex": ("complex", "shuf"), "Cshuf_magnitude": ("magnitude", "shuf"),
}


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- metrics (identical to tools.uclm_baseline.auroc / thz_benchmark.cluster_boot,
# but with a vectorised rank computation so that 1000 bootstrap draws over 130k frames stay fast)
def auroc(scores, labels):
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=float)
    npos, nneg = int(labels.sum()), int((~labels).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    _, inv, cnt = np.unique(scores, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(cnt) - (cnt - 1) / 2.0  # 1-based average rank of each tie block
    return float((avg_rank[inv][labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def cluster_boot(s, y, groups, n=BOOT_N, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    vals = []
    for _ in range(n):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if 0 < y[take].sum() < len(take):
            vals.append(auroc(s[take], y[take]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def band(a):
    for lo, name in BANDS:
        if a >= lo:
            return name


# --------------------------------------------------------------------------- folds, recordings
def block_of_case(case):
    return (np.asarray(case) - 1) // CASES_PER_BLOCK


def fold_blocks(k):
    """Return (test_block, validation_block, [train_blocks]) for fold k (validation = (k+1) mod 5)."""
    val = (k + 1) % N_BLOCKS
    return k, val, [b for b in range(N_BLOCKS) if b not in (k, val)]


def recording_id(cls, block):
    """One recording = (class, clothing block): 30 clusters, id = class * 5 + block."""
    return np.asarray(cls) * N_BLOCKS + np.asarray(block)


def recording_name(rid):
    return f"{CLASSES[rid // N_BLOCKS]}|block{rid % N_BLOCKS}"


# --------------------------------------------------------------------------- decoding / inputs
def decode_png(a):
    """a: (162, 81) uint8 -> (re, im) float32 (81, 81) each, offsets 128 / 122 removed."""
    a = np.asarray(a)
    return a[:H].astype(np.float32) - OFF_RE, a[H:].astype(np.float32) - OFF_IM


def to_input(raw, kind):
    """raw: (B, 162, 81) uint8 tensor -> float (B, C, 81, 81).  complex: (re, im); magnitude: sqrt(re^2 + im^2)."""
    re = raw[:, :H].float() - OFF_RE
    im = raw[:, H:].float() - OFF_IM
    if kind == "complex":
        return torch.stack([re, im], 1)
    if kind == "magnitude":
        return torch.sqrt(re * re + im * im).unsqueeze(1)
    raise ValueError(kind)


def standardize(x):
    """C-std: per image, per channel, zero mean / unit (population) std over the 81x81 pixels."""
    m = x.mean(dim=(2, 3), keepdim=True)
    s = x.std(dim=(2, 3), keepdim=True, unbiased=False)
    return (x - m) / s.clamp_min(1e-6)


def make_perms(b, generator):
    """b independent random permutations of the 81*81 positions."""
    return torch.rand(b, H * W, generator=generator).argsort(dim=1)


def shuffle_pixels(x, perms):
    """C-shuf: image i is permuted by perms[i], the same permutation for every channel."""
    b, c = x.shape[:2]
    perms = perms.to(x.device)
    flat = x.reshape(b, c, H * W)
    return flat.gather(2, perms.unsqueeze(1).expand(b, c, H * W)).reshape(b, c, H, W)


# --------------------------------------------------------------------------- data cache (unique frames)
def _decode_file(path):
    from PIL import Image
    a = np.asarray(Image.open(path))
    if a.shape != (2 * H, W) or a.dtype != np.uint8:
        raise ValueError(f"unexpected PNG {path}: {a.shape} {a.dtype}")
    return a


def read_manifest():
    rows = []
    with gzip.open(MANIFEST, "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["dataset"] == "DataSetHandHeld1":
                rows.append((CIDX[r["class"]], int(r["case"]), int(r["index"]), r["split"], r["name"], r["pixel_sha1"]))
    rows.sort(key=lambda t: (t[0], t[1], t[2]))
    return rows


def build_cache(workers=8):
    """Decode unique frames (unique pixel_sha1 within (class, block)) into cache/oviedo/unique_frames.npy."""
    log("building unique-frame cache from the manifest")
    rows = read_manifest()
    assert len(rows) == 300000, len(rows)
    cls = np.array([r[0] for r in rows], np.int8)
    case = np.array([r[1] for r in rows], np.int32)
    block = block_of_case(case).astype(np.int8)
    key2u, rep = {}, []
    all_u = np.empty(len(rows), np.int32)
    for i, r in enumerate(rows):
        k = (int(cls[i]), int(block[i]), r[5])
        if k not in key2u:
            key2u[k] = len(rep)
            rep.append(i)
        all_u[i] = key2u[k]
    n = len(rep)
    assert n == EXPECTED_UNIQUE, f"expected {EXPECTED_UNIQUE} unique frames, got {n}"
    log(f"{n} unique frames (assertion passed); decoding PNGs")
    paths = [str(DATA / rows[i][3] / rows[i][4]) for i in rep]
    FRAMES.parent.mkdir(parents=True, exist_ok=True)
    tmp = FRAMES.with_name("unique_frames.tmp.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, 2 * H, W))
    seen = set()
    t0 = time.time()
    with Pool(workers) as p:
        for j, a in enumerate(p.imap(_decode_file, paths, chunksize=256)):
            arr[j] = a
            seen.add((int(cls[rep[j]]), int(block[rep[j]]), hashlib.sha1(a.tobytes()).digest()))
            if j % 20000 == 0:
                log(f"  decoded {j}/{n} ({time.time() - t0:.0f}s)")
    arr.flush()
    del arr
    assert len(seen) == n, "decoded representatives are not pixel-unique within (class, block)"
    os.replace(tmp, FRAMES)
    rep = np.array(rep)
    np.savez(INDEX, u_class=cls[rep], u_block=block[rep], u_case=case[rep],
             u_index=np.array([rows[i][2] for i in rep], np.int32),
             all_class=cls, all_case=case, all_uidx=all_u)
    log(f"cache written: {FRAMES} ({n} frames)")


def load_data():
    if not (FRAMES.exists() and INDEX.exists()):
        build_cache()
    ix = np.load(INDEX)
    frames = np.load(FRAMES)
    meta = {k: ix[k] for k in ix.files}
    assert frames.shape == (EXPECTED_UNIQUE, 2 * H, W) and len(meta["u_class"]) == EXPECTED_UNIQUE
    return frames, meta


# --------------------------------------------------------------------------- M0: global-statistics logistic regression
PCTS = (1, 5, 25, 50, 75, 95, 99)
HIST_RANGES = {"re": (-128.0, 128.0), "im": (-122.0, 134.0), "mag": (0.0, 192.0)}  # 16 fixed bins each (width 16 / 16 / 12)


def channel_stats(v, lo, hi):
    """v: (n, P) float tensor -> (n, 24): std, percentiles 1/5/25/50/75/95/99 (linear interpolation), 16-bin histogram fractions."""
    n, p = v.shape
    srt = v.sort(dim=1).values
    out = [v.std(dim=1, unbiased=False).unsqueeze(1)]
    for q in PCTS:
        pos = q / 100.0 * (p - 1)
        a, fr = int(np.floor(pos)), pos - np.floor(pos)
        b = min(a + 1, p - 1)
        out.append(((1 - fr) * srt[:, a] + fr * srt[:, b]).unsqueeze(1))
    bi = ((v - lo) / ((hi - lo) / 16.0)).floor().clamp(0, 15).long()
    hist = torch.zeros(n, 16, dtype=v.dtype).scatter_add_(1, bi, torch.ones_like(v)) / p
    out.append(hist)
    return torch.cat(out, 1)


def m0_features(raw_u8, chunk=2048):
    """raw_u8: (n, 162, 81) uint8 numpy -> (n, 72) float32 features: re, im, magnitude x (std, 7 pct, 16-bin hist)."""
    res = []
    for i in range(0, len(raw_u8), chunk):
        r = torch.from_numpy(np.ascontiguousarray(raw_u8[i:i + chunk]))
        re = (r[:, :H].float() - OFF_RE).reshape(len(r), -1)
        im = (r[:, H:].float() - OFF_IM).reshape(len(r), -1)
        mag = torch.sqrt(re * re + im * im)
        res.append(torch.cat([channel_stats(re, *HIST_RANGES["re"]), channel_stats(im, *HIST_RANGES["im"]),
                              channel_stats(mag, *HIST_RANGES["mag"])], 1))
    return torch.cat(res).numpy().astype(np.float32)


def get_m0_features(frames):
    if M0FEAT.exists():
        f = np.load(M0FEAT)
        if len(f) == len(frames):
            return f
    log("computing M0 features for all unique frames")
    f = m0_features(frames)
    np.save(M0FEAT, f)
    return f


def fit_m0(Xtr, ytr, Xev_list, l2=M0_L2):
    """Multinomial logistic regression, standardized features, loss = mean CE + 0.5 * l2 * ||W||^2 (L-BFGS, float64)."""
    Xtr = torch.from_numpy(Xtr).double()
    mu, sd = Xtr.mean(0), Xtr.std(0, unbiased=False).clamp_min(1e-8)
    A = (Xtr - mu) / sd
    y = torch.from_numpy(ytr).long()
    Wt = torch.zeros(A.shape[1], 6, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([Wt, b], lr=1.0, max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-10,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(A @ Wt + b, y) + 0.5 * l2 * (Wt ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return [torch.softmax(((torch.from_numpy(X).double() - mu) / sd) @ Wt + b, 1).numpy().astype(np.float32)
                for X in Xev_list]


# --------------------------------------------------------------------------- M1: small CNN
def build_net(in_ch):
    nn = torch.nn

    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*block(in_ch, 32), *block(32, 32), *block(32, 64), *block(64, 64),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 6))


def t1_score(probs):
    return probs[:, list(THREAT)].sum(1).astype(np.float64)


def predict_probs(net, raw_dev, idx, kind, control, dev, bs=1024):
    """Softmax outputs for frames idx (fixed order). C-shuf: fixed permutations from a generator seeded 2026."""
    net.eval()
    g = torch.Generator().manual_seed(SEED0) if control == "shuf" else None
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            x = to_input(raw_dev[idx[i:i + bs]], kind)
            if control == "std":
                x = standardize(x)
            elif control == "shuf":
                x = shuffle_pixels(x, make_perms(len(x), g))
            out.append(torch.softmax(net(x), 1).cpu())
    return torch.cat(out).numpy()


def train_cnn(raw_dev, y_np, tr, va, te, kind, control, seed, epochs, dev):
    torch.manual_seed(seed)
    net = build_net(2 if kind == "complex" else 1).to(dev)
    opt = torch.optim.Adam(net.parameters(), LR)
    g = torch.Generator().manual_seed(seed)
    y_dev = torch.from_numpy(y_np.astype(np.int64)).to(dev)
    yv1 = np.isin(y_np[va], THREAT)
    best = (-1.0, None, 0)
    curve = []
    tr_t = torch.from_numpy(tr)
    for ep in range(1, epochs + 1):
        net.train()
        t0 = time.time()
        perm = tr_t[torch.randperm(len(tr_t), generator=g)]
        tot, nb = torch.zeros((), device=dev), 0
        for i in range(0, len(perm), BATCH):
            bi = perm[i:i + BATCH]
            x = to_input(raw_dev[bi.to(dev)], kind)
            hflip = (torch.rand(len(bi), generator=g) < 0.5).to(dev).view(-1, 1, 1, 1)
            vflip = (torch.rand(len(bi), generator=g) < 0.5).to(dev).view(-1, 1, 1, 1)
            x = torch.where(hflip, x.flip(3), x)
            x = torch.where(vflip, x.flip(2), x)
            if control == "std":
                x = standardize(x)
            elif control == "shuf":
                x = shuffle_pixels(x, make_perms(len(bi), g))
            loss = torch.nn.functional.cross_entropy(net(x), y_dev[bi.to(dev)])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.detach()
            nb += 1
        pv = predict_probs(net, raw_dev, va, kind, control, dev)
        vauc = auroc(t1_score(pv), yv1)
        curve.append(vauc)
        log(f"    epoch {ep}/{epochs} loss {float(tot) / nb:.4f} val T1 AUROC {vauc:.4f} ({time.time() - t0:.0f}s)")
        if vauc > best[0]:
            best = (vauc, {k: v.detach().clone() for k, v in net.state_dict().items()}, ep, pv)
    net.load_state_dict(best[1])
    pt = predict_probs(net, raw_dev, te, kind, control, dev)
    return best[3], pt, best[2], curve


# --------------------------------------------------------------------------- part files (checkpointed RESULTS: scores, not weights)
def parts_dir(epochs):
    return PARTS / f"e{epochs}"


def part_path(epochs, fold, model):
    return parts_dir(epochs) / f"fold{fold}_{model}.npz"


def save_part(path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def fold_indices(meta, k):
    tb, vb, trb = fold_blocks(k)
    b = meta["u_block"]
    return (np.flatnonzero(np.isin(b, trb)), np.flatnonzero(b == vb), np.flatnonzero(b == tb))


def run_fold_model(k, model, frames, raw_dev, meta, m0feat, epochs, dev):
    path = part_path(epochs, k, model)
    if path.exists():
        log(f"fold {k} {model}: part exists, skipping")
        return
    tr, va, te = fold_indices(meta, k)
    y = meta["u_class"].astype(np.int64)
    t0 = time.time()
    log(f"fold {k} {model}: train {len(tr)} val {len(va)} test {len(te)} frames")
    if model == "M0":
        pv, pt = fit_m0(m0feat[tr], y[tr], [m0feat[va], m0feat[te]])
        best_ep, curve = 0, np.array([])
    else:
        kind, control = CNN_SPEC[model]
        pv, pt, best_ep, curve = train_cnn(raw_dev, y, tr, va, te, kind, control, SEED0 + k, epochs, dev)
        curve = np.array(curve)
    save_part(path, val_idx=va, test_idx=te, val_probs=pv, test_probs=pt, best_epoch=best_ep, val_curve=curve,
              seconds=time.time() - t0)
    log(f"fold {k} {model}: done in {time.time() - t0:.0f}s; val T1 AUROC {auroc(t1_score(pv), np.isin(y[va], THREAT)):.4f}; "
        f"test T1 AUROC {auroc(t1_score(pt), np.isin(y[te], THREAT)):.4f}; best epoch {best_ep}")


# --------------------------------------------------------------------------- analysis
def task_eval(probs, cls, task):
    """Return (mask over frames in the task's evaluation set, binary label for those, score for those)."""
    pos, subset = TASKS[task]
    m = np.isin(cls, subset)
    score = probs[:, list(pos)].sum(1).astype(np.float64)
    return m, np.isin(cls, pos)[m], score[m]


def threshold_at_sensitivity(score, y, sens=OP_SENS):
    """Largest threshold t such that the fraction of positives with score >= t is at least `sens`."""
    pos = np.sort(score[y.astype(bool)])
    n = len(pos)
    kneed = int(np.ceil(sens * n - 1e-9))
    return float(pos[n - kneed])


def majority_vote_accuracy(pred_unique, all_class, all_case, all_uidx, test_block):
    """Accuracy of the per-window majority vote (window = (class, case), all frames incl. duplicates, each mapped to
    its unique-frame prediction). Ties go to the lowest class index."""
    ok = tot = 0
    sel = block_of_case(all_case) == test_block
    for c in range(6):
        for case in range(test_block * CASES_PER_BLOCK + 1, (test_block + 1) * CASES_PER_BLOCK + 1):
            u = all_uidx[sel & (all_class == c) & (all_case == case)]
            if len(u) == 0:
                continue
            ok += int(np.bincount(pred_unique[u], minlength=6).argmax() == c)
            tot += 1
    return ok / tot if tot else float("nan"), tot


def analyse(epochs, folds, meta):
    cls_u, blk_u = meta["u_class"].astype(int), meta["u_block"].astype(int)
    res = {}
    parts = {m: {} for m in MODELS}
    for m in MODELS:
        for k in folds:
            p = np.load(part_path(epochs, k, m))
            parts[m][k] = {x: p[x] for x in p.files}
    for m in MODELS:
        per_fold = {}
        pooled_s = {t: [] for t in TASKS}
        pooled_y = {t: [] for t in TASKS}
        pooled_g = {t: [] for t in TASKS}
        pooled_pred, pooled_true = [], []
        rec_scores = {t: {} for t in TASKS}
        mv_all = []
        for k in folds:
            P = parts[m][k]
            te, va = P["test_idx"], P["val_idx"]
            ct, cv = cls_u[te], cls_u[va]
            F = {"best_epoch": int(P["best_epoch"]), "val_curve": [float(x) for x in P["val_curve"]]}
            for t in TASKS:
                msk, yy, ss = task_eval(P["test_probs"], ct, t)
                F[f"auroc_{t}"] = auroc(ss, yy)
                pooled_s[t].append(ss)
                pooled_y[t].append(yy)
                pooled_g[t].append(recording_id(ct, blk_u[te])[msk])
                for rid in np.unique(pooled_g[t][-1]):
                    rec_scores[t][int(rid)] = float(ss[pooled_g[t][-1] == rid].mean())
            _, yv, sv = task_eval(P["val_probs"], cv, "T1")
            F["val_auroc_T1"] = auroc(sv, yv)
            pred = P["test_probs"].argmax(1)
            F["acc_T4_frame"] = float((pred == ct).mean())
            pooled_pred.append(pred)
            pooled_true.append(ct)
            pu = np.full(len(cls_u), -1, np.int64)
            pu[te] = pred
            F["majority_vote_acc_T4"], F["majority_vote_windows"] = majority_vote_accuracy(
                pu, meta["all_class"], meta["all_case"], meta["all_uidx"], k)
            # operating point (T1): threshold at 90% sensitivity on validation frames
            s_t1 = t1_score(P["test_probs"])
            thr = threshold_at_sensitivity(sv, yv)
            alarm = s_t1 >= thr
            rids = recording_id(ct, blk_u[te])
            F["op_threshold"] = thr
            F["op_val_sensitivity"] = float((sv[yv] >= thr).mean())
            F["op_test_sensitivity"] = float(alarm[np.isin(ct, THREAT)].mean())
            F["op_far_flour"] = float(alarm[ct == FLOUR].mean())
            F["op_far_noobject"] = float(alarm[ct == NOOBJ].mean())
            F["alarm_fraction_per_recording"] = {recording_name(int(r)): float(alarm[rids == r].mean()) for r in np.unique(rids)}
            per_fold[str(k)] = F
        R = {"folds": per_fold}
        R["mean_fold"] = {f"auroc_{t}": float(np.mean([per_fold[str(k)][f"auroc_{t}"] for k in folds])) for t in TASKS}
        R["mean_fold"]["val_auroc_T1"] = float(np.mean([per_fold[str(k)]["val_auroc_T1"] for k in folds]))
        for key in ("acc_T4_frame", "majority_vote_acc_T4", "op_test_sensitivity", "op_far_flour", "op_far_noobject"):
            R["mean_fold"][key] = float(np.mean([per_fold[str(k)][key] for k in folds]))
        R["band"] = {t: band(R["mean_fold"][f"auroc_{t}"]) for t in TASKS}
        R["pooled"] = {}
        R["recording_level"] = {}
        for t in TASKS:
            s, y, g = (np.concatenate(pooled_s[t]), np.concatenate(pooled_y[t]), np.concatenate(pooled_g[t]))
            R["pooled"][t] = {"auroc": auroc(s, y), "ci95_cluster_bootstrap": cluster_boot(s, y, g),
                              "n_frames": int(len(s)), "n_clusters": int(len(np.unique(g)))}
            rids = sorted(rec_scores[t])
            if len(folds) == N_BLOCKS:
                ry = np.array([TASKS[t][0].count(r // N_BLOCKS) > 0 for r in rids])
                R["recording_level"][t] = {"auroc": auroc([rec_scores[t][r] for r in rids], ry),
                                           "n_pos": int(ry.sum()), "n_neg": int((~ry).sum())}
            R["recording_level"].setdefault("mean_score_table", {})[t] = {recording_name(r): rec_scores[t][r] for r in rids}
        pp, pt_ = np.concatenate(pooled_pred), np.concatenate(pooled_true)
        R["pooled"]["T4_frame_accuracy"] = float((pp == pt_).mean())
        res[m] = R
    return res


def decisions(res, folds):
    """Q1 bands, Q2 shape-adds, Q3 complex-adds. Only computed when all 5 folds ran."""
    out = {"q1_bands_T1_mean_fold": {m: {"auroc": res[m]["mean_fold"]["auroc_T1"], "band": res[m]["band"]["T1"]} for m in MODELS}}
    if len(folds) != N_BLOCKS:
        out["note"] = "partial fold set (smoke run): Q2/Q3 not evaluated"
        return out
    t1 = {m: np.array([res[m]["folds"][str(k)]["auroc_T1"] for k in folds]) for m in MODELS}
    val = {m: res[m]["mean_fold"]["val_auroc_T1"] for m in MODELS}
    best = "complex" if val["M1_complex"] >= val["M1_magnitude"] else "magnitude"
    m1, cs, sh = t1[f"M1_{best}"], t1[f"Cstd_{best}"], t1[f"Cshuf_{best}"]
    gain = float(m1.mean() - t1["M0"].mean())
    n_better = int((m1 > t1["M0"]).sum())
    d_std = float(m1.mean() - cs.mean())
    d_shuf = float(m1.mean() - sh.mean())
    c1 = bool(gain >= 0.05 - 1e-12 and n_better >= 4)
    c2 = bool(abs(d_std) <= 0.05 + 1e-12)
    c3 = bool(d_shuf >= 0.10 - 1e-12)
    out["q2_shape_adds"] = {
        "best_input_by_mean_validation_T1_auroc": best,
        "mean_validation_T1_auroc": {"complex": val["M1_complex"], "magnitude": val["M1_magnitude"]},
        "M1_mean_T1": float(m1.mean()), "M0_mean_T1": float(t1["M0"].mean()),
        "M1_minus_M0": gain, "folds_M1_beats_M0": n_better,
        "Cstd_mean_T1": float(cs.mean()), "M1_minus_Cstd": d_std,
        "Cshuf_mean_T1": float(sh.mean()), "M1_minus_Cshuf": d_shuf,
        "cond_M1_beats_M0_by_0.05_in_>=4_folds": c1, "cond_Cstd_within_0.05": c2, "cond_Cshuf_drops_>=0.10": c3,
        "shape_adds": bool(c1 and c2 and c3),
        "Cshuf_approx_M1_flag": bool(abs(d_shuf) < 0.10 - 1e-12),
    }
    dc = float(t1["M1_complex"].mean() - t1["M1_magnitude"].mean())
    nc = int((t1["M1_complex"] > t1["M1_magnitude"]).sum())
    out["q3_complex_adds"] = {"complex_mean_T1": float(t1["M1_complex"].mean()), "magnitude_mean_T1": float(t1["M1_magnitude"].mean()),
                              "complex_minus_magnitude": dc, "folds_complex_beats_magnitude": nc,
                              "complex_adds": bool(dc >= 0.03 - 1e-12 and nc >= 4)}
    return out


# --------------------------------------------------------------------------- main
def parse_folds(s):
    f = [int(x) for x in s.split(",") if x.strip() != ""]
    assert f and all(0 <= x < N_BLOCKS for x in f)
    return f


def main():
    epochs = int(os.environ.get("OVIEDO_EPOCHS", 10))
    folds = parse_folds(os.environ.get("OVIEDO_FOLDS", "0,1,2,3,4"))
    full = epochs == 10 and sorted(folds) == list(range(N_BLOCKS))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    log(f"Oviedo benchmark: epochs={epochs} folds={folds} device={dev} full_run={full}")
    t_start = time.time()
    frames, meta = load_data()
    log(f"loaded {len(frames)} unique frames; per-class counts {np.bincount(meta['u_class'].astype(int)).tolist()}")
    m0feat = get_m0_features(frames)
    raw_dev = torch.from_numpy(frames).to(dev)
    for k in folds:
        for m in MODELS:
            run_fold_model(k, m, frames, raw_dev, meta, m0feat, epochs, dev)
    log("all parts done; computing metrics")
    res = analyse(epochs, folds, meta)
    out = {
        "preregistration": "research/preregistration_oviedo_v1.md", "epochs": epochs, "folds": folds, "full_run": full,
        "seed_rule": "2026 + fold", "n_unique_frames": int(len(frames)),
        "unique_frames_per_class": {c: int((meta["u_class"] == i).sum()) for i, c in enumerate(CLASSES)},
        "device": dev, "torch": torch.__version__,
        "models": res, "decisions": decisions(res, folds),
        "wall_seconds_total_incl_resumed_parts": time.time() - t_start,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("results_v1.json" if full else f"results_smoke_e{epochs}_f{''.join(map(str, folds))}.json")
    path.write_text(json.dumps(out, indent=2))
    log(f"wrote {path}")
    for m in MODELS:
        mf = res[m]["mean_fold"]
        log(f"  {m:16s} mean-fold AUROC T1 {mf['auroc_T1']:.4f} T2 {mf['auroc_T2']:.4f} T3 {mf['auroc_T3']:.4f} T4 acc {mf['acc_T4_frame']:.4f}")
    log("decisions: " + json.dumps({k: v for k, v in out["decisions"].items() if k != "q1_bands_T1_mean_fold"}))


if __name__ == "__main__":
    main()
