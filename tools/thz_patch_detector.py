#!/usr/bin/env python3
"""v2 patch detector on the Liang THz dataset (research/preregistration_thz_liang_v2.md).

Cite: Liang, Xue, Li, arXiv:2105.03677. Raw images stay in data/ (git-ignored); metrics only are written.
"""
import collections
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from .thz_benchmark import (BENIGN, CLASSES10, FOLDS, ROOT, THREAT, cluster_boot, image_label_info, load_records)
    from .uclm_baseline import auroc
except ImportError:
    from thz_benchmark import (BENIGN, CLASSES10, FOLDS, ROOT, THREAT, cluster_boot, image_label_info, load_records)
    from uclm_baseline import auroc

H2, W2, P = 440, 168, 48
LABELS = ("background",) + CLASSES10 + ("UNKNOWN",)
CACHE = Path("cache/thz/images_440x168.npz")
OUT = Path("results/thz_benchmark")
EPOCHS = int(os.environ.get("THZ_EPOCHS", 20))


def box2(o):
    x0, y0, x1, y1 = o["box"]
    return x0 * W2 / 335.0, y0 * H2 / 880.0, x1 * W2 / 335.0, y1 * H2 / 880.0


def load_images(recs):
    if CACHE.exists():
        d = np.load(CACHE)
        if list(d["stems"]) == [r["stem"] for r in recs]:
            return d["img"]
    img = np.stack([np.asarray(Image.open(ROOT / "JPEGImages" / f"{r['stem']}.jpg").convert("L").resize((W2, H2), Image.BILINEAR),
                               dtype=np.uint8) for r in recs])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, img=img, stems=np.array([r["stem"] for r in recs]))
    return img


def patch(img, cy, cx):
    y0 = int(np.clip(round(cy - P / 2), 0, H2 - P)); x0 = int(np.clip(round(cx - P / 2), 0, W2 - P))
    return img[y0:y0 + P, x0:x0 + P]


def human_box(r):
    h = next((o for o in r["objects"] if o["name"] == "HUMAN"), None)
    return box2(h) if h else (0, 0, W2, H2)


def bg_candidates(recs, idx, rng, per_image=8):
    out = []
    for k in idx:
        r = recs[k]; hx0, hy0, hx1, hy1 = human_box(r)
        boxes = [box2(o) for o in r["objects"] if o["name"] != "HUMAN"]
        for _ in range(per_image * 4):
            cx, cy = rng.uniform(hx0 + P / 4, max(hx1 - P / 4, hx0 + P / 4 + 1)), rng.uniform(hy0 + P / 4, max(hy1 - P / 4, hy0 + P / 4 + 1))
            if all(cx + P / 2 <= a or c <= cx - P / 2 or cy + P / 2 <= b or d <= cy - P / 2 for a, b, c, d in boxes):
                out.append((k, cy, cx))
                if sum(1 for q in out if q[0] == k) >= per_image:
                    break
    return out


def pos_list(recs, idx):
    out = []
    for k in idx:
        for o in recs[k]["objects"]:
            if o["name"] in LABELS[1:]:
                x0, y0, x1, y1 = box2(o)
                out.append((k, (y0 + y1) / 2, (x0 + x1) / 2, LABELS.index(o["name"])))
    return out


def make_net(torch):
    nn = torch.nn
    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*block(1, 16), *block(16, 32), *block(32, 64), *block(64, 64),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, len(LABELS)))


def score_images(net, torch, imgs, recs, idx, stride=8):
    """Per image: (presence, threat, gun) = max over sliding windows inside the HUMAN box."""
    net.eval()
    F = torch.nn.functional
    out = np.zeros((len(idx), 3), np.float32)
    thr_ids = [LABELS.index(c) for c in THREAT]; gun_id = LABELS.index("GA")
    with torch.no_grad():
        for j, k in enumerate(idx):
            x = torch.tensor(imgs[k][None, None])
            pt = F.unfold(x, P, stride=stride)                              # (1, P*P, L)
            ny, nx = (H2 - P) // stride + 1, (W2 - P) // stride + 1
            cy = (np.arange(ny) * stride + P / 2)[:, None].repeat(nx, 1).ravel()
            cx = (np.arange(nx) * stride + P / 2)[None, :].repeat(ny, 0).ravel()
            hx0, hy0, hx1, hy1 = human_box(recs[k])
            keep = (cx >= hx0) & (cx <= hx1) & (cy >= hy0) & (cy <= hy1)
            if keep.sum() == 0:
                keep[:] = True
            pt = pt[0].T[torch.tensor(keep)]
            pt = (pt - pt.median(dim=1, keepdim=True).values).reshape(-1, 1, P, P)   # per-patch median, as in training
            pr = torch.softmax(torch.cat([net(pt[i:i + 1024]) for i in range(0, len(pt), 1024)]), 1).numpy()
            out[j] = [(1 - pr[:, 0]).max(), pr[:, thr_ids].sum(1).max(), pr[:, gun_id].max()]
    return out


def train_fold(imgs, recs, tr_idx, va_idx, va_y_threat, seed):
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = make_net(torch)
    pos = pos_list(recs, tr_idx); bg = bg_candidates(recs, tr_idx, rng)
    counts = np.bincount([p[3] for p in pos], minlength=len(LABELS)).astype(np.float32)
    counts[0] = 3 * len(pos) * 4
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / np.maximum(counts, 1) / len(LABELS)))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    # validation subset: all validation images labelled for A2 (threat or benign/none), stride 16 for speed
    best = (-1.0, None, 0)
    for ep in range(EPOCHS):
        net.train()
        items = [(k, cy + rng.uniform(-6, 6), cx + rng.uniform(-6, 6), c) for _ in range(4) for k, cy, cx, c in pos]
        bgi = rng.choice(len(bg), size=min(len(bg), 3 * len(items)), replace=len(bg) < 3 * len(items))
        items += [(bg[i][0], bg[i][1], bg[i][2], 0) for i in bgi]
        order = rng.permutation(len(items))
        for s in range(0, len(order), 128):
            batch = [items[i] for i in order[s:s + 128]]
            xb = np.stack([patch(imgs[k], cy, cx) for k, cy, cx, _ in batch]).astype(np.float32) / 255.0
            xb = xb - np.median(xb, axis=(1, 2), keepdims=True)
            if rng.random() < 0.5:
                xb = xb[:, :, ::-1]
            yb = torch.tensor([c for *_, c in batch])
            loss = lossf(net(torch.tensor(np.ascontiguousarray(xb[:, None]))), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        sv = score_images(net, torch, imgs_norm(imgs), recs, va_idx, stride=16)[:, 1]
        v = auroc(sv, va_y_threat)
        if v > best[0]:
            best = (v, {k: t.clone() for k, t in net.state_dict().items()}, ep + 1)
        print(f"  epoch {ep + 1} val A2 AUROC {v:.3f}", flush=True)
    net.load_state_dict(best[1])
    return net, torch, best[2], best[0]


_NORM = {}


def imgs_norm(imgs):
    """Scale to [0, 1]; per-patch median removal happens inside score_images (matches training)."""
    key = id(imgs)
    if key not in _NORM:
        _NORM.clear(); _NORM[key] = imgs.astype(np.float32) / 255.0
    return _NORM[key]


def main():
    recs, partner, bad = load_records()
    info = [image_label_info(r) for r in recs]
    raw = load_images(recs)
    Xn = imgs_norm(raw)
    model = np.array([r["model"] for r in recs]); flag = np.array([r["exists_flag"] for r in recs])
    acq_id = np.array([f'{r["model"]}_{r["timestamp"]}' for r in recs]); view = np.array([r["view"] for r in recs])
    anyb = np.array([i["any"] for i in info]); thr = np.array([i["threat"] for i in info])
    gun = np.array([i["gun"] for i in info]); ben = np.array([i["benign_only"] for i in info])
    neg = (flag == "N") & ~anyb
    tasks = {"A1_presence": ((flag == "P") & anyb, neg, 0), "A2_threat": (thr, ((flag == "P") & ben) | neg, 1),
             "A3_gun": (gun, ((flag == "P") & ben) | neg, 2)}
    stem_index = {(r["model"], r["timestamp"], r["view"]): k for k, r in enumerate(recs)}
    scores = np.full((len(recs), 3), np.nan); s1 = np.full((len(recs), 3), np.nan)
    s2o = np.full((len(recs), 3), np.nan); s2c = np.full((len(recs), 3), np.nan)
    thresholds, fold_log = [], []
    rng = np.random.default_rng(2026)
    for fi, test_people in enumerate(FOLDS):
        val_people = FOLDS[(fi + 1) % len(FOLDS)]
        te = np.flatnonzero(np.isin(model, test_people))
        va_mask = np.isin(model, val_people) & (thr | ((flag == "P") & ben) | neg)
        va = np.flatnonzero(va_mask)
        tr = np.flatnonzero(~np.isin(model, test_people + val_people))
        net, torch, ep, vauc = train_fold(raw, recs, tr, va, thr[va].astype(int), seed=2026 + fi)
        scores[te] = score_images(net, torch, Xn, recs, te)
        sv = score_images(net, torch, Xn, recs, va)
        th = []
        for t, (pm, nm, col) in tasks.items():
            vm = (pm | nm)[va]
            th.append(float(np.quantile(sv[vm & pm[va], col], 0.10)) if (vm & pm[va]).any() else np.nan)
        thresholds.append(th)
        # S1 / S2 on positive test images of any object
        pos_te = [k for k in te if anyb[k] and flag[k] == "P"]
        Xs, Xo, Xc = Xn.copy(), Xn.copy(), Xn.copy()
        ok1, ok2 = [], []
        for k in pos_te:
            r = recs[k]; boxes = [tuple(int(round(v)) for v in box2(o)) for o in r["objects"] if o["name"] != "HUMAN"]
            key = (r["model"], r["timestamp"])
            if key in partner:
                j = stem_index.get((*partner[key], r["view"]))
                if j is not None:
                    for x0, y0, x1, y1 in boxes:
                        Xs[k, y0 - 2:y1 + 2, x0 - 2:x1 + 2] = Xn[j, y0 - 2:y1 + 2, x0 - 2:x1 + 2]
                    ok1.append(k)
            hx0, hy0, hx1, hy1 = (int(v) for v in human_box(r)); ctrl = []
            for x0, y0, x1, y1 in boxes:
                w, h = x1 - x0 + 4, y1 - y0 + 4
                for _ in range(200):
                    if hx1 - hx0 <= w or hy1 - hy0 <= h:
                        break
                    cx0, cy0 = rng.integers(hx0, hx1 - w), rng.integers(hy0, hy1 - h)
                    if all(cx0 + w <= a or c <= cx0 or cy0 + h <= b or d <= cy0 for a, b, c, d in boxes):
                        ctrl.append((cx0, cy0, cx0 + w, cy0 + h)); break
            if len(ctrl) == len(boxes):
                med = np.median(Xn[k])
                for (x0, y0, x1, y1), (c0, d0, c1, d1) in zip(boxes, ctrl):
                    Xo[k, y0 - 2:y1 + 2, x0 - 2:x1 + 2] = med; Xc[k, d0:d1, c0:c1] = med
                ok2.append(k)
        if ok1:
            s1[ok1] = score_images(net, torch, Xs, recs, ok1)
        if ok2:
            s2o[ok2] = score_images(net, torch, Xo, recs, ok2); s2c[ok2] = score_images(net, torch, Xc, recs, ok2)
        fold_log.append({"fold": fi, "test": test_people, "val": val_people, "epoch": ep, "val_A2_auroc": vauc,
                         "thresholds": dict(zip(tasks, th)),
                         **{f"test_{t}": auroc(scores[te][(pm | nm)[te], col], pm[te][(pm | nm)[te]].astype(int))
                            for t, (pm, nm, col) in tasks.items()}})
        print("fold", fold_log[-1], flush=True)
    res = {"method": "v2 patch detector", "folds": fold_log, "tasks": {}}
    for t, (pm, nm, col) in tasks.items():
        use = pm | nm; y = pm.astype(int)
        per_fold = [f[f"test_{t}"] for f in fold_log]
        far = collections.defaultdict(list); sens = []
        for fi, test_people in enumerate(FOLDS):
            te = np.isin(model, test_people) & use; th = thresholds[fi][list(tasks).index(t)]
            sens.append(float((scores[te & pm, col] >= th).mean()))
            for k in np.flatnonzero(te & ~pm):
                far["+".join(info[k]["classes"]) or "none"].append(bool(scores[k, col] >= th))
        m1 = use & ~np.isnan(s1[:, col]) | (use & ~pm)
        s1v = np.where(np.isnan(s1[:, col]), scores[:, col], s1[:, col])
        ok = ~np.isnan(s2o[:, col]) & pm
        s2 = None
        if ok.any():
            th_k = np.array([thresholds[[i for i, tp in enumerate(FOLDS) if model[k] in tp][0]][list(tasks).index(t)] for k in np.flatnonzero(ok)])
            s2 = {"n": int(ok.sum()), "unmasked": float((scores[ok, col] >= th_k).mean()),
                  "object_fill": float((s2o[ok, col] >= th_k).mean()), "control_fill": float((s2c[ok, col] >= th_k).mean())}
        res["tasks"][t] = {
            "per_fold_auroc": per_fold, "mean_fold_auroc": float(np.mean(per_fold)),
            "pooled_auroc": auroc(scores[use, col], y[use]), "pooled_ci95": cluster_boot(scores[use, col], y[use], acq_id[use]),
            "test_sensitivity_at_val_threshold": sens,
            "false_alarm_by_negative_type": {k: {"n": len(v), "rate": float(np.mean(v))} for k, v in sorted(far.items())},
            "per_person_auroc": {p: auroc(scores[use & (model == p), col], y[use & (model == p)]) for p in np.unique(model)},
            "S1_substituted_pooled_auroc": auroc(s1v[m1], y[m1]),
            "S2": s2,
        }
    # acquisition level B
    acq = collections.defaultdict(lambda: [[], 0])
    for k, r in enumerate(recs):
        acq[acq_id[k]][0].append(scores[k, 1])
        acq[acq_id[k]][1] = int(r["exists_flag"] == "P" and any(i["item"] in THREAT for i in r["items"]))
    ids = sorted(acq); sb = np.array([max(acq[i][0]) for i in ids]); yb = np.array([acq[i][1] for i in ids])
    fold_of = {i: [fi for fi, tp in enumerate(FOLDS) if i.split("_")[0] in tp][0] for i in ids}
    res["tasks"]["B_threat_acquisition"] = {
        "pooled_auroc": auroc(sb, yb), "pooled_ci95": cluster_boot(sb, yb, np.array(ids)),
        "per_fold_auroc": [auroc(sb[[fold_of[i] == fi for i in ids]], yb[[fold_of[i] == fi for i in ids]]) for fi in range(5)]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results_v2_patch_detector.json").write_text(json.dumps(res, indent=1, default=float))
    for t, v in res["tasks"].items():
        print(t, {k: v[k] for k in v if k in ("mean_fold_auroc", "pooled_auroc", "per_fold_auroc", "S1_substituted_pooled_auroc", "S2")})


if __name__ == "__main__":
    main()
