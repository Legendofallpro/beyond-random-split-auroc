#!/usr/bin/env python3
"""Person-held-out benchmark on the Liang et al. active-THz dataset (research/preregistration_thz_liang_v1.md).

Cite: Liang, Xue, Li, "Active Terahertz Imaging Dataset for Concealed Object Detection", arXiv:2105.03677.
Raw images stay in data/ (git-ignored); this script writes only metrics to results/thz_benchmark/.

  python tools/thz_benchmark.py            # all tasks, 5 person-held-out folds
"""
import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from .physics_evaluate import features, fit_logreg
    from .uclm_baseline import auroc
except ImportError:
    from physics_evaluate import features, fit_logreg
    from uclm_baseline import auroc

ROOT = Path("data/thz_liang/THZ_dataset_det_VOC")
RECORDS = Path("results/thz_audit/records.jsonl")
CACHE = Path("cache/thz")
OUT = Path("results/thz_benchmark")
THREAT = ("GA", "KK", "MD", "CK", "SS")
BENIGN = ("CP", "KC", "LW", "CL", "WB")
CLASSES10 = THREAT + BENIGN
FOLDS = [("F1", "M1"), ("F2", "M2"), ("F3", "M3"), ("F4", "M4"), ("M5", "M6")]
H, W = 168, 64          # downsampled image (rows, cols); original 880 x 335
CROP = 64
MARGIN = 8


# ---------------------------------------------------------------- data
def load_records():
    recs = [json.loads(line) for line in RECORDS.read_text().splitlines()]
    by_hash = collections.defaultdict(list)
    for r in recs:
        by_hash[r["sha256"]].append(r)
    bad_acq = {(r["model"], r["timestamp"]) for g in by_hash.values() if len(g) > 1 for r in g}
    # pair P -> next N acquisition of same model with identical item spec
    acq = {}
    for r in recs:
        acq.setdefault((r["model"], r["timestamp"]), r)
    seq = sorted(acq)
    partner = {}
    for a, b in zip(seq, seq[1:]):
        ra, rb = acq[a], acq[b]
        if a[0] == b[0] and ra["exists_flag"] == "P" and rb["exists_flag"] == "N" and \
                [(i["item"], i["direction"], i["position"]) for i in ra["items"]] == \
                [(i["item"], i["direction"], i["position"]) for i in rb["items"]]:
            partner[a], partner[b] = b, a
    bad = set(bad_acq) | {partner[k] for k in bad_acq if k in partner}
    keep = [r for r in recs if (r["model"], r["timestamp"]) not in bad]
    return keep, partner, sorted(bad)


def image_label_info(r):
    names = [o["name"] for o in r["objects"] if o["name"] != "HUMAN"]
    return {"any": len(names) > 0, "threat": any(n in THREAT for n in names),
            "benign_only": len(names) > 0 and all(n in BENIGN for n in names),
            "gun": "GA" in names, "classes": sorted(set(n for n in names if n in CLASSES10))}


def load_pixels(recs):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / "images_168x64.npz"
    if p.exists():
        d = np.load(p)
        if list(d["stems"]) == [r["stem"] for r in recs]:
            return d["small"], d["crops"], json.loads(str(d["crop_index"]))
    small, crops, cidx = [], [], []
    for i, r in enumerate(recs):
        im = Image.open(ROOT / "JPEGImages" / f"{r['stem']}.jpg").convert("L")
        a = np.asarray(im)
        small.append(np.asarray(im.resize((W, H), Image.BILINEAR), dtype=np.uint8))
        for o in r["objects"]:
            if o["name"] in CLASSES10:
                x0, y0, x1, y1 = o["box"]
                x0, y0 = max(int(x0) - MARGIN, 0), max(int(y0) - MARGIN, 0)
                x1, y1 = min(int(x1) + MARGIN, a.shape[1]), min(int(y1) + MARGIN, a.shape[0])
                if x1 - x0 < 4 or y1 - y0 < 4:
                    continue
                crops.append(np.asarray(Image.fromarray(a[y0:y1, x0:x1]).resize((CROP, CROP), Image.BILINEAR), dtype=np.uint8))
                cidx.append({"image": i, "cls": o["name"], "w": x1 - x0, "h": y1 - y0, "x": (x0 + x1) / 2, "y": (y0 + y1) / 2})
    small, crops = np.stack(small), np.stack(crops)
    np.savez_compressed(p, small=small, crops=crops, crop_index=json.dumps(cidx), stems=np.array([r["stem"] for r in recs]))
    return small, crops, cidx


def norm(x):
    x = x.astype(np.float32) / 255.0
    return x - np.median(x, axis=(1, 2), keepdims=True)


# ---------------------------------------------------------------- models
def fit_cnn(X, y, Xv, yv, n_out=1, seed=2026, epochs=None):
    import os
    epochs = epochs or int(os.environ.get("THZ_EPOCHS", 30))
    import torch
    nn = torch.nn
    torch.manual_seed(seed)
    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
    net = nn.Sequential(*block(1, 16), *block(16, 32), *block(32, 64), *block(64, 64),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, n_out))
    Xt, Xvt = torch.tensor(X[:, None]), torch.tensor(Xv[:, None])
    if n_out == 1:
        Yt = torch.tensor(y, dtype=torch.float32)
        pw = torch.tensor(float((y == 0).sum() / max((y == 1).sum(), 1)))
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    else:
        Yt = torch.tensor(y, dtype=torch.long)
        cnt = np.bincount(y, minlength=n_out).astype(np.float32)
        lossf = nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum() / np.maximum(cnt, 1) / n_out))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    g = torch.Generator().manual_seed(seed)
    def predict(Z):
        net.eval()
        with torch.no_grad():
            o = torch.cat([net(Z[i:i + 256]) for i in range(0, len(Z), 256)])
            return torch.sigmoid(o).squeeze(1).numpy() if n_out == 1 else torch.softmax(o, 1).numpy()
    best = (-1.0, None, 0)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]; xb = Xt[b]
            if torch.rand(1, generator=g) < 0.5:
                xb = xb.flip(3)
            out = net(xb)
            loss = lossf(out.squeeze(1), Yt[b]) if n_out == 1 else lossf(out, Yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict(Xvt)
        v = auroc(pv, yv) if n_out == 1 else np.mean([auroc(pv[:, c], (yv == c).astype(int)) for c in range(n_out)
                                                      if 0 < (yv == c).sum() < len(yv)])
        if v > best[0]:
            best = (v, {k: t.clone() for k, t in net.state_dict().items()}, ep + 1)
    net.load_state_dict(best[1])
    return (lambda Z: predict(torch.tensor(Z[:, None]))), best[2], best[0]


def cluster_boot(s, y, groups, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups); idx = {g: np.flatnonzero(groups == g) for g in ug}
    vals = []
    for _ in range(n):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if 0 < y[take].sum() < len(take):
            vals.append(auroc(s[take], y[take]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ---------------------------------------------------------------- controls
def scaled_box(o):
    x0, y0, x1, y1 = o["box"]
    sx, sy = W / 335.0, H / 880.0
    return (max(int(np.floor(x0 * sx)) - 1, 0), max(int(np.floor(y0 * sy)) - 1, 0),
            min(int(np.ceil(x1 * sx)) + 1, W), min(int(np.ceil(y1 * sy)) + 1, H))


def control_box(r, w, h, rng):
    hum = next((o for o in r["objects"] if o["name"] == "HUMAN"), None)
    objs = [scaled_box(o) for o in r["objects"] if o["name"] != "HUMAN"]
    if hum is None:
        return None
    hx0, hy0, hx1, hy1 = scaled_box(hum)
    for _ in range(200):
        if hx1 - hx0 <= w or hy1 - hy0 <= h:
            return None
        x0, y0 = rng.integers(hx0, hx1 - w), rng.integers(hy0, hy1 - h)
        if all(x0 + w <= a or c <= x0 or y0 + h <= b or d <= y0 for a, b, c, d in objs):
            return x0, y0, x0 + w, y0 + h
    return None


# ---------------------------------------------------------------- tasks
def main():
    recs, partner, bad = load_records()
    info = [image_label_info(r) for r in recs]
    small, crops, cidx = load_pixels(recs)
    X = norm(small)
    model = np.array([r["model"] for r in recs]); view = np.array([r["view"] for r in recs])
    flag = np.array([r["exists_flag"] for r in recs]); acq_id = np.array([f'{r["model"]}_{r["timestamp"]}' for r in recs])
    has_any = np.array([i["any"] for i in info]); thr = np.array([i["threat"] for i in info])
    gun = np.array([i["gun"] for i in info]); ben = np.array([i["benign_only"] for i in info])
    neg = (flag == "N") & ~has_any
    stem_index = {(r["model"], r["timestamp"], r["view"]): k for k, r in enumerate(recs)}
    hum_geo = np.array([[*scaled_box(o), ] if (o := next((q for q in r["objects"] if q["name"] == "HUMAN"), None)) else [0, 0, 0, 0]
                        for r in recs], float)
    F_all = features(X)
    task_defs = {
        "A1_presence": (((flag == "P") & has_any), neg),
        "A2_threat": (thr, ((flag == "P") & ben) | neg),
        "A3_gun": (gun, ((flag == "P") & ben) | neg),
    }
    results = {"excluded_acquisitions": [f"{a}_{b}" for a, b in bad], "n_images_used": len(recs),
               "folds": FOLDS, "tasks": {}}
    rng = np.random.default_rng(2026)
    for tname, (pos_mask, neg_mask) in task_defs.items():
        use = pos_mask | neg_mask
        y_all = pos_mask.astype(int)
        S = {k: np.full(len(recs), np.nan) for k in ("L1", "L2", "human_geometry", "S1_substituted", "S2_object_fill", "S2_control_fill")}
        fold_log, far_rows, sens_rows = [], [], []
        for fi, test_people in enumerate(FOLDS):
            val_people = FOLDS[(fi + 1) % len(FOLDS)]
            te = use & np.isin(model, test_people); va = use & np.isin(model, val_people)
            tr = use & ~np.isin(model, test_people + val_people)
            lr = fit_logreg(F_all[tr], y_all[tr]); S["L1"][te] = lr(F_all[te])
            hg = fit_logreg(hum_geo[tr], y_all[tr]); S["human_geometry"][te] = hg(hum_geo[te])
            cnn, ep, vauc = fit_cnn(X[tr], y_all[tr], X[va], y_all[va])
            S["L2"][te] = cnn(X[te])
            thr_v = np.quantile(cnn(X[va])[y_all[va] == 1], 0.10)          # 90% sensitivity on validation
            # S1: substitute object regions from the matched N image (same person, view, seconds later)
            Xs, Xo, Xc, pos_te = X.copy(), X.copy(), X.copy(), np.flatnonzero(te & (y_all == 1))
            ok_s1, ok_s2 = [], []
            for k in pos_te:
                r = recs[k]; key = (r["model"], r["timestamp"])
                boxes = [scaled_box(o) for o in r["objects"] if o["name"] != "HUMAN"]
                if key in partner:
                    pm, pt = partner[key]; j = stem_index.get((pm, pt, r["view"]))
                    if j is not None:
                        for x0, y0, x1, y1 in boxes:
                            Xs[k, y0:y1, x0:x1] = X[j, y0:y1, x0:x1]
                        ok_s1.append(k)
                ctrl = []
                for x0, y0, x1, y1 in boxes:
                    cb = control_box(r, x1 - x0, y1 - y0, rng)
                    if cb is None:
                        break
                    ctrl.append(cb)
                if len(ctrl) == len(boxes):
                    med = np.median(X[k])
                    for (x0, y0, x1, y1), (c0, d0, c1, d1) in zip(boxes, ctrl):
                        Xo[k, y0:y1, x0:x1] = med; Xc[k, d0:d1, c0:c1] = med
                    ok_s2.append(k)
            neg_te = np.flatnonzero(te & (y_all == 0))
            S["S1_substituted"][neg_te] = S["L2"][neg_te]
            if ok_s1:
                S["S1_substituted"][ok_s1] = cnn(Xs[ok_s1])
            if ok_s2:
                S["S2_object_fill"][ok_s2] = cnn(Xo[ok_s2]); S["S2_control_fill"][ok_s2] = cnn(Xc[ok_s2])
                sens_rows.append({"fold": fi, "n": len(ok_s2), "unmasked": float((S["L2"][ok_s2] >= thr_v).mean()),
                                  "object_fill": float((S["S2_object_fill"][ok_s2] >= thr_v).mean()),
                                  "control_fill": float((S["S2_control_fill"][ok_s2] >= thr_v).mean())})
            # false alarms per benign class at validation threshold
            for k in neg_te:
                cls = info[k]["classes"] or ["none"]
                far_rows.append({"cls": "+".join(cls), "alarm": bool(S["L2"][k] >= thr_v)})
            fold_log.append({"fold": fi, "test": test_people, "val": val_people, "epoch": ep, "val_auroc": vauc,
                             "test_auroc_L2": auroc(S["L2"][te], y_all[te]), "test_auroc_L1": auroc(S["L1"][te], y_all[te]),
                             "test_sensitivity_at_val_threshold": float((S["L2"][te & (y_all == 1)] >= thr_v).mean())})
            print(tname, fold_log[-1], flush=True)
        m_ = use
        res = {}
        for k in ("L1", "L2", "human_geometry"):
            res[k] = {"auroc": auroc(S[k][m_], y_all[m_]), "ci95": cluster_boot(S[k][m_], y_all[m_], acq_id[m_])}
        s1 = m_ & ~np.isnan(S["S1_substituted"])
        res["S1_substituted_auroc"] = auroc(S["S1_substituted"][s1], y_all[s1])
        res["S2_sensitivity"] = {k: float(np.mean([r[k] for r in sens_rows])) for k in ("unmasked", "object_fill", "control_fill")} if sens_rows else None
        res["per_person_auroc_L2"] = {p: auroc(S["L2"][m_ & (model == p)], y_all[m_ & (model == p)]) for p in np.unique(model)}
        far = collections.defaultdict(list)
        for row in far_rows:
            far[row["cls"]].append(row["alarm"])
        res["false_alarm_by_negative_type"] = {k: {"n": len(v), "rate": float(np.mean(v))} for k, v in sorted(far.items())}
        res["folds"] = fold_log
        results["tasks"][tname] = res
    results["tasks"]["B_threat_acquisition"] = acquisition_level(recs, X, model, acq_id)
    results["tasks"]["A4_object_identity"] = crop_identity(recs, crops, cidx, model)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=float))
    summary(results)


def acquisition_level(recs, X, model, acq_id):
    """Train the image-level threat model (A2 definition) per fold, score ALL images of test people,
    acquisition score = max over views; label from filename items + P/N flag (physical presence)."""
    info = [image_label_info(r) for r in recs]
    flag = np.array([r["exists_flag"] for r in recs])
    thr = np.array([i["threat"] for i in info]); ben = np.array([i["benign_only"] for i in info])
    anyb = np.array([i["any"] for i in info])
    y_img = thr.astype(int); use = thr | ((flag == "P") & ben) | ((flag == "N") & ~anyb)
    scores = np.full(len(recs), np.nan)
    for fi, test_people in enumerate(FOLDS):
        val_people = FOLDS[(fi + 1) % len(FOLDS)]
        te_all = np.isin(model, test_people)
        tr = use & ~np.isin(model, test_people + val_people); va = use & np.isin(model, val_people)
        cnn, _, _ = fit_cnn(X[tr], y_img[tr], X[va], y_img[va], seed=2026 + fi)
        scores[te_all] = cnn(X[te_all])
    acq = collections.defaultdict(lambda: {"s": [], "label": None, "items": None, "model": None})
    for k, r in enumerate(recs):
        a = acq[acq_id[k]]; a["s"].append(scores[k]); a["model"] = r["model"]
        a["label"] = int(r["exists_flag"] == "P" and any(i["item"] in THREAT for i in r["items"]))
        a["items"] = (r["exists_flag"], tuple(sorted({i["item"] for i in r["items"]})))
    ids = sorted(acq)
    s = np.array([max(acq[i]["s"]) for i in ids]); y = np.array([acq[i]["label"] for i in ids])
    out = {"n_acquisitions": len(ids), "auroc": auroc(s, y), "ci95": cluster_boot(s, y, np.array(ids))}
    by_type = collections.defaultdict(list)
    thr90 = np.quantile(s[y == 1], 0.10)   # descriptive operating point on pooled test scores
    for i, sc, lab in zip(ids, s, y):
        flagv, items = acq[i]["items"]
        if lab == 0:
            by_type["N(no item)" if flagv == "N" else "P benign:" + "+".join(items)].append(sc >= thr90)
    out["descriptive_false_alarm_at_pooled_90pct"] = {k: {"n": len(v), "rate": float(np.mean(v))} for k, v in sorted(by_type.items())}
    out["note"] = "operating point set on pooled test scores (descriptive only); see A2 for validation-set thresholds"
    return out


def crop_identity(recs, crops, cidx, model):
    cls = np.array([c["cls"] for c in cidx]); img_model = np.array([recs[c["image"]]["model"] for c in cidx])
    y = np.array([CLASSES10.index(c) for c in cls])
    size = np.array([[np.log(c["w"]), np.log(c["h"]), np.log(c["w"] * c["h"]), c["w"] / c["h"]] for c in cidx])
    Xc = norm(crops)
    P_cnn = np.zeros((len(y), 10)); P_size = np.zeros((len(y), 10))
    for fi, test_people in enumerate(FOLDS):
        val_people = FOLDS[(fi + 1) % len(FOLDS)]
        te = np.isin(img_model, test_people); va = np.isin(img_model, val_people); tr = ~(te | va)
        cnn, _, _ = fit_cnn(Xc[tr], y[tr], Xc[va], y[va], n_out=10, seed=3000 + fi)
        P_cnn[te] = cnn(Xc[te])
        for c in range(10):
            yy = (y == c).astype(int)
            if 0 < yy[tr].sum() < tr.sum():
                P_size[te, c] = fit_logreg(size[tr], yy[tr])(size[te])
    out = {"n_crops": int(len(y)), "class_counts": {c: int((cls == c).sum()) for c in CLASSES10}}
    for name, P in (("cnn", P_cnn), ("box_size_only", P_size)):
        threat_score = P[:, :5].sum(1) if name == "cnn" else P[:, :5].max(1)
        is_threat = np.isin(cls, THREAT).astype(int)
        pw = {}
        for b in BENIGN:
            mk = (cls == "GA") | (cls == b)
            pw[f"GA_vs_{b}"] = auroc(P[mk, 0], (cls[mk] == "GA").astype(int))
        out[name] = {"threat_vs_benign_auroc": auroc(threat_score, is_threat),
                     "gun_vs_benign_pairwise": pw,
                     "top1_accuracy": float((P.argmax(1) == y).mean()),
                     "confusion": np.bincount(y * 10 + P.argmax(1), minlength=100).reshape(10, 10).tolist()}
    return out


def summary(res):
    for t, r in res["tasks"].items():
        if isinstance(r, dict) and "L2" in r:
            print(t, "L2", round(r["L2"]["auroc"], 3), r["L2"]["ci95"], "L1", round(r["L1"]["auroc"], 3),
                  "humangeo", round(r["human_geometry"]["auroc"], 3), "S1", round(r["S1_substituted_auroc"], 3),
                  "S2", r["S2_sensitivity"])
    print("B", {k: v for k, v in res["tasks"]["B_threat_acquisition"].items() if k in ("auroc", "ci95", "n_acquisitions")})
    a4 = res["tasks"]["A4_object_identity"]
    print("A4", {k: (round(a4[k]["threat_vs_benign_auroc"], 3), round(a4[k]["top1_accuracy"], 3)) for k in ("cnn", "box_size_only")})


if __name__ == "__main__":
    main()
