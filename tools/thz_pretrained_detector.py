#!/usr/bin/env python3
"""v3: ImageNet-pretrained ResNet18 patch detector at full resolution on the Liang THz dataset
(research/preregistration_thz_liang_v3.md). Cite: Liang, Xue, Li, arXiv:2105.03677.

Weights: torchvision ResNet18 IMAGENET1K_V1 (resnet18-f37072fd.pth), cached under cache/torch (TORCH_HOME).
Raw images stay in data/ (git-ignored); only metrics are written.
"""
import collections
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from .thz_benchmark import CLASSES10, FOLDS, ROOT, THREAT, cluster_boot, image_label_info, load_records
    from .uclm_baseline import auroc
except ImportError:
    from thz_benchmark import CLASSES10, FOLDS, ROOT, THREAT, cluster_boot, image_label_info, load_records
    from uclm_baseline import auroc

os.environ.setdefault("TORCH_HOME", "cache/torch")
H, W, P = 880, 335, 96
STRIDE_TEST, STRIDE_VAL = 16, 32
JITTER = 12
LABELS = ("background",) + CLASSES10 + ("UNKNOWN",)
EPOCHS = int(os.environ.get("THZ_EPOCHS", 12))
OUT = Path("results/thz_benchmark")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_full(recs):
    return np.stack([np.asarray(Image.open(ROOT / "JPEGImages" / f"{r['stem']}.jpg").convert("L"), dtype=np.uint8) for r in recs])


def human_box(r):
    h = next((o for o in r["objects"] if o["name"] == "HUMAN"), None)
    return tuple(h["box"]) if h else (0, 0, W, H)


def obj_boxes(r):
    return [tuple(o["box"]) for o in r["objects"] if o["name"] != "HUMAN"]


def patch(img, cy, cx):
    y0 = int(np.clip(round(cy - P / 2), 0, img.shape[0] - P)); x0 = int(np.clip(round(cx - P / 2), 0, img.shape[1] - P))
    return img[y0:y0 + P, x0:x0 + P]


def pos_list(recs, idx):
    return [(k, (o["box"][1] + o["box"][3]) / 2, (o["box"][0] + o["box"][2]) / 2, LABELS.index(o["name"]))
            for k in idx for o in recs[k]["objects"] if o["name"] in LABELS[1:]]


def bg_candidates(recs, idx, rng, per_image=8):
    out = []
    for k in idx:
        hx0, hy0, hx1, hy1 = human_box(recs[k]); boxes = obj_boxes(recs[k]); n = 0
        for _ in range(per_image * 4):
            cx = rng.uniform(hx0 + P / 4, max(hx1 - P / 4, hx0 + P / 4 + 1)); cy = rng.uniform(hy0 + P / 4, max(hy1 - P / 4, hy0 + P / 4 + 1))
            if all(cx + P / 2 <= a or c <= cx - P / 2 or cy + P / 2 <= b or d <= cy - P / 2 for a, b, c, d in boxes):
                out.append((k, cy, cx)); n += 1
                if n >= per_image:
                    break
    return out


def make_net():
    import torch
    import torchvision
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Linear(512, len(LABELS))
    return net


def to_input(torch, x_uint8, dev):
    """(N, P, P) uint8 -> normalised (N, 3, P, P) float tensor on dev."""
    t = torch.tensor(np.asarray(x_uint8), dtype=torch.float32, device=dev)[:, None] / 255.0
    t = t.repeat(1, 3, 1, 1)
    return (t - torch.tensor(MEAN, device=dev)) / torch.tensor(STD, device=dev)


def score_image(net, torch, img, r, stride, dev):
    """(presence, threat, gun) = max over windows centred inside the HUMAN box."""
    F = torch.nn.functional
    x = torch.tensor(img, dtype=torch.float32, device=dev)[None, None] / 255.0
    cols = F.unfold(x, P, stride=stride)[0].T                          # (L, P*P)
    ny, nx = (img.shape[0] - P) // stride + 1, (img.shape[1] - P) // stride + 1
    cy = np.repeat(np.arange(ny) * stride + P / 2, nx); cx = np.tile(np.arange(nx) * stride + P / 2, ny)
    hx0, hy0, hx1, hy1 = human_box(r)
    keep = (cx >= hx0) & (cx <= hx1) & (cy >= hy0) & (cy <= hy1)
    if not keep.any():
        keep[:] = True
    t = cols[torch.tensor(np.flatnonzero(keep), device=dev)].reshape(-1, 1, P, P).repeat(1, 3, 1, 1)
    t = (t - torch.tensor(MEAN, device=dev)) / torch.tensor(STD, device=dev)
    with torch.no_grad():
        pr = torch.cat([torch.softmax(net(t[i:i + 512]), 1) for i in range(0, len(t), 512)]).cpu().numpy()
    thr_ids = [LABELS.index(c) for c in THREAT]
    return np.array([(1 - pr[:, 0]).max(), pr[:, thr_ids].sum(1).max(), pr[:, LABELS.index("GA")].max()], np.float32)


def score_many(net, torch, imgs, recs, idx, stride, dev):
    net.eval()
    return np.stack([score_image(net, torch, imgs[k], recs[k], stride, dev) for k in idx]) if len(idx) else np.zeros((0, 3))


def train_fold(imgs, recs, tr_idx, va_idx, va_y, seed):
    import torch
    dev = device()
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = make_net().to(dev)
    pos = pos_list(recs, tr_idx); bg = bg_candidates(recs, tr_idx, rng)
    counts = np.bincount([p[3] for p in pos], minlength=len(LABELS)).astype(np.float32); counts[0] = 3 * 4 * len(pos)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / np.maximum(counts, 1) / len(LABELS), device=dev))
    opt = torch.optim.Adam(net.parameters(), 1e-4)
    best = (-1.0, None, 0)
    for ep in range(EPOCHS):
        net.train()
        items = [(k, cy + rng.uniform(-JITTER, JITTER), cx + rng.uniform(-JITTER, JITTER), c) for _ in range(4) for k, cy, cx, c in pos]
        bi = rng.choice(len(bg), size=3 * len(items), replace=len(bg) < 3 * len(items))
        items += [(bg[i][0], bg[i][1], bg[i][2], 0) for i in bi]
        order = rng.permutation(len(items))
        for s in range(0, len(order), 64):
            batch = [items[i] for i in order[s:s + 64]]
            xb = np.stack([patch(imgs[k], cy, cx) for k, cy, cx, _ in batch])
            if rng.random() < 0.5:
                xb = xb[:, :, ::-1]
            out = net(to_input(torch, np.ascontiguousarray(xb), dev))
            loss = lossf(out, torch.tensor([c for *_, c in batch], device=dev))
            opt.zero_grad(); loss.backward(); opt.step()
        v = auroc(score_many(net, torch, imgs, recs, va_idx, STRIDE_VAL, dev)[:, 1], va_y)
        print(f"  epoch {ep + 1} val A2 AUROC {v:.3f}", flush=True)
        if v > best[0]:
            best = (v, {k: t.detach().clone() for k, t in net.state_dict().items()}, ep + 1)
    net.load_state_dict(best[1]); net.eval()
    return net, torch, dev, best[2], best[0]


def control_boxes(r, boxes, rng, pad=4):
    hx0, hy0, hx1, hy1 = (int(v) for v in human_box(r)); out = []
    for x0, y0, x1, y1 in boxes:
        w, h = int(x1 - x0) + 2 * pad, int(y1 - y0) + 2 * pad
        for _ in range(200):
            if hx1 - hx0 <= w or hy1 - hy0 <= h:
                return None
            cx0, cy0 = int(rng.integers(hx0, hx1 - w)), int(rng.integers(hy0, hy1 - h))
            if all(cx0 + w <= a or c <= cx0 or cy0 + h <= b or d <= cy0 for a, b, c, d in boxes):
                out.append((cx0, cy0, cx0 + w, cy0 + h)); break
        else:
            return None
    return out


def main():
    recs, partner, bad = load_records()
    info = [image_label_info(r) for r in recs]
    imgs = load_full(recs)
    model = np.array([r["model"] for r in recs]); flag = np.array([r["exists_flag"] for r in recs])
    acq_id = np.array([f'{r["model"]}_{r["timestamp"]}' for r in recs])
    anyb = np.array([i["any"] for i in info]); thr = np.array([i["threat"] for i in info])
    gun = np.array([i["gun"] for i in info]); ben = np.array([i["benign_only"] for i in info])
    neg = (flag == "N") & ~anyb
    tasks = {"A1_presence": ((flag == "P") & anyb, neg, 0), "A2_threat": (thr, ((flag == "P") & ben) | neg, 1),
             "A3_gun": (gun, ((flag == "P") & ben) | neg, 2)}
    stem_index = {(r["model"], r["timestamp"], r["view"]): k for k, r in enumerate(recs)}
    scores = np.full((len(recs), 3), np.nan); s1 = np.full_like(scores, np.nan); s2o = np.full_like(scores, np.nan); s2c = np.full_like(scores, np.nan)
    thresholds, fold_log = [], []
    rng = np.random.default_rng(2026)
    for fi, test_people in enumerate(FOLDS):
        val_people = FOLDS[(fi + 1) % len(FOLDS)]
        te = np.flatnonzero(np.isin(model, test_people))
        va = np.flatnonzero(np.isin(model, val_people) & (thr | ((flag == "P") & ben) | neg))
        tr = np.flatnonzero(~np.isin(model, test_people + val_people))
        net, torch, dev, ep, vauc = train_fold(imgs, recs, tr, va, thr[va].astype(int), seed=2026 + fi)
        scores[te] = score_many(net, torch, imgs, recs, te, STRIDE_TEST, dev)
        sv = score_many(net, torch, imgs, recs, va, STRIDE_TEST, dev)
        th = [float(np.quantile(sv[pm[va], col], 0.10)) if pm[va].any() else float("nan") for pm, nm, col in tasks.values()]
        thresholds.append(th)
        for k in [k for k in te if anyb[k] and flag[k] == "P"]:
            r = recs[k]; boxes = [(int(a), int(b), int(c), int(d)) for a, b, c, d in obj_boxes(r)]
            key = (r["model"], r["timestamp"])
            if key in partner and (j := stem_index.get((*partner[key], r["view"]))) is not None:
                im = imgs[k].copy()
                for x0, y0, x1, y1 in boxes:
                    im[max(y0 - 4, 0):y1 + 4, max(x0 - 4, 0):x1 + 4] = imgs[j][max(y0 - 4, 0):y1 + 4, max(x0 - 4, 0):x1 + 4]
                s1[k] = score_image(net, torch, im, r, STRIDE_TEST, dev)
            ctrl = control_boxes(r, boxes, rng)
            if ctrl is not None:
                med = np.median(imgs[k]); io, ic = imgs[k].copy(), imgs[k].copy()
                for (x0, y0, x1, y1), (c0, d0, c1, d1) in zip(boxes, ctrl):
                    io[max(y0 - 4, 0):y1 + 4, max(x0 - 4, 0):x1 + 4] = med; ic[d0:d1, c0:c1] = med
                s2o[k] = score_image(net, torch, io, r, STRIDE_TEST, dev); s2c[k] = score_image(net, torch, ic, r, STRIDE_TEST, dev)
        fold_log.append({"fold": fi, "test": test_people, "val": val_people, "epoch": ep, "val_A2_auroc": vauc,
                         "thresholds": dict(zip(tasks, th)),
                         **{f"test_{t}": auroc(scores[te][(pm | nm)[te], col], pm[te][(pm | nm)[te]].astype(int))
                            for t, (pm, nm, col) in tasks.items()}})
        print("fold", fold_log[-1], flush=True)
        del net
        if dev == "mps":
            torch.mps.empty_cache()
    res = {"method": "v3 pretrained ResNet18 full-resolution patch detector", "weights_sha256":
           "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec", "folds": fold_log, "tasks": {}}
    fold_of = lambda k: [i for i, tp in enumerate(FOLDS) if model[k] in tp][0]
    for t, (pm, nm, col) in tasks.items():
        use = pm | nm; y = pm.astype(int); ti = list(tasks).index(t)
        per_fold = [f[f"test_{t}"] for f in fold_log]
        far = collections.defaultdict(list); sens = []
        for fi, tp in enumerate(FOLDS):
            m = np.isin(model, tp) & use; thv = thresholds[fi][ti]
            sens.append(float((scores[m & pm, col] >= thv).mean()))
            for k in np.flatnonzero(m & ~pm):
                far["+".join(info[k]["classes"]) or "none"].append(bool(scores[k, col] >= thv))
        s1v = np.where(np.isnan(s1[:, col]), scores[:, col], s1[:, col])
        m1 = use & (~np.isnan(s1[:, col]) | ~pm)
        ok = pm & ~np.isnan(s2o[:, col])
        s2 = None
        if ok.any():
            thk = np.array([thresholds[fold_of(k)][ti] for k in np.flatnonzero(ok)])
            s2 = {"n": int(ok.sum()), "unmasked": float((scores[ok, col] >= thk).mean()),
                  "object_fill": float((s2o[ok, col] >= thk).mean()), "control_fill": float((s2c[ok, col] >= thk).mean())}
        res["tasks"][t] = {"per_fold_auroc": per_fold, "mean_fold_auroc": float(np.mean(per_fold)),
                           "pooled_auroc": auroc(scores[use, col], y[use]), "pooled_ci95": cluster_boot(scores[use, col], y[use], acq_id[use]),
                           "test_sensitivity_at_val_threshold": sens,
                           "false_alarm_by_negative_type": {k: {"n": len(v), "rate": float(np.mean(v))} for k, v in sorted(far.items())},
                           "per_person_auroc": {p: auroc(scores[use & (model == p), col], y[use & (model == p)]) for p in np.unique(model)},
                           "S1_substituted_pooled_auroc": auroc(s1v[m1], y[m1]), "S2": s2}
    acq = collections.defaultdict(lambda: [[], 0])
    for k, r in enumerate(recs):
        acq[acq_id[k]][0].append(scores[k, 1]); acq[acq_id[k]][1] = int(r["exists_flag"] == "P" and any(i["item"] in THREAT for i in r["items"]))
    ids = sorted(acq); sb = np.array([max(acq[i][0]) for i in ids]); yb = np.array([acq[i][1] for i in ids])
    fid = np.array([[i for i, tp in enumerate(FOLDS) if a.split("_")[0] in tp][0] for a in ids])
    res["tasks"]["B_threat_acquisition"] = {"pooled_auroc": auroc(sb, yb), "pooled_ci95": cluster_boot(sb, yb, np.array(ids)),
                                            "per_fold_auroc": [auroc(sb[fid == f], yb[fid == f]) for f in range(5)]}
    v2p = OUT / "results_v2_patch_detector.json"
    if v2p.exists():
        v2 = json.loads(v2p.read_text())["tasks"]
        res["v3_minus_v2_per_fold"] = {t: [a - b for a, b in zip(res["tasks"][t]["per_fold_auroc"], v2[t]["per_fold_auroc"])]
                                       for t in tasks}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results_v3_pretrained_detector.json").write_text(json.dumps(res, indent=1, default=float))
    for t, v in res["tasks"].items():
        print(t, {k: v[k] for k in v if k in ("mean_fold_auroc", "pooled_auroc", "per_fold_auroc", "S1_substituted_pooled_auroc", "S2")})


if __name__ == "__main__":
    main()
