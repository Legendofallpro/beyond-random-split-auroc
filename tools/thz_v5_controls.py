#!/usr/bin/env python3
"""THz Liang v5 controls (research/preregistration_thz_liang_v5.md):
  Part 1: Formal audit of frozen v4 ensemble scores (M1-M6 vs F1-F4 disparity + pooled-oracle vs val-transferred FA).
  Part 2: Matched 5-fold person-disjoint vs acquisition-random split control + S1 margin sweep ({4, 8, 12} px at 440x168)
          using a 3-seed offline v2 48x48 patch CNN ensemble (zero external weights, MPS-accelerated).

Never modifies any v1-v4 results or score files.
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import thz_patch_detector as pdet  # noqa: E402
from tools.thz_benchmark import BENIGN, FOLDS, THREAT, cluster_boot, image_label_info, load_records  # noqa: E402
from tools.uclm_baseline import auroc  # noqa: E402

SEEDS = (2026, 2027, 2028)
EPOCHS = 15
STRIDE_VAL = 16
STRIDE_TEST = 8
S1_PADS = (4, 8, 12)
OUT = ROOT / "results/thz_benchmark"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ======================================================================================================
# Part 1: Formal audit of frozen v4_image_scores.jsonl (zero retraining)
# ======================================================================================================
def audit_v4_frozen(recs, scores_jsonl=OUT / "v4_image_scores.jsonl", v4_json=OUT / "results_v4_ensemble.json"):
    rec_by_stem = {r["stem"]: r for r in recs}
    rows = [json.loads(line) for line in open(scores_jsonl)]
    v4 = json.loads(Path(v4_json).read_text())
    th_by_fold = {
        fi: float(v4["thresholds_90_by_model"]["ensemble"][str(fi)]["A3_gun"])
        for fi in range(5)
    }

    # Image-level A3_gun arrays
    im_s, im_y, im_m, im_f, im_acq = [], [], [], [], []
    per_code_geo = collections.defaultdict(lambda: {"human_areas": [], "gun_cys": []})

    for row in rows:
        mcode = row["model"]
        r = rec_by_stem[row["stem"]]
        for o in r["objects"]:
            x0, y0, x1, y1 = o["box"]
            if o["name"] == "HUMAN":
                per_code_geo[mcode]["human_areas"].append((x1 - x0) * (y1 - y0))
            elif o["name"] == "GA":
                per_code_geo[mcode]["gun_cys"].append(0.5 * (y0 + y1))

        lbl = row["labels"]["A3_gun"]
        if lbl is not None:
            im_s.append(float(row["scores"]["ensemble"][2]))
            im_y.append(int(lbl))
            im_m.append(mcode)
            im_f.append(int(row["fold"]))
            im_acq.append(row["acquisition"])

    im_s = np.array(im_s, dtype=np.float64)
    im_y = np.array(im_y, dtype=int)
    im_m = np.array(im_m)
    im_f = np.array(im_f, dtype=int)
    im_acq = np.array(im_acq)

    # Pooled oracle single global threshold at 90% sensitivity
    t_oracle_im = float(np.quantile(im_s[im_y == 1], 0.10))
    al_oracle_im = im_s >= t_oracle_im
    al_val_im = np.array([im_s[i] >= th_by_fold[im_f[i]] for i in range(len(im_s))], dtype=bool)

    per_code = {}
    for code in sorted(set(im_m)):
        sel = im_m == code
        ys, ss = im_y[sel], im_s[sel]
        tc = float(np.quantile(ss[ys == 1], 0.10)) if (ys == 1).any() else float("nan")
        per_code[code] = {
            "n_pos": int((ys == 1).sum()),
            "n_neg": int((ys == 0).sum()),
            "auroc": auroc(ss, ys),
            "pos_median": float(np.median(ss[ys == 1])),
            "neg_median": float(np.median(ss[ys == 0])),
            "person_oracle_fa_at_90sens": float((ss[ys == 0] >= tc).mean()),
            "pooled_oracle_fa": float(al_oracle_im[sel & (im_y == 0)].mean()),
            "pooled_oracle_sens": float(al_oracle_im[sel & (im_y == 1)].mean()),
            "val_transferred_fa": float(al_val_im[sel & (im_y == 0)].mean()),
            "val_transferred_sens": float(al_val_im[sel & (im_y == 1)].mean()),
            "mean_human_box_area_px2": float(np.mean(per_code_geo[code]["human_areas"])) if per_code_geo[code]["human_areas"] else None,
            "mean_gun_cy_px": float(np.mean(per_code_geo[code]["gun_cys"])) if per_code_geo[code]["gun_cys"] else None,
        }

    m_codes = [c for c in per_code if c.startswith("M")]
    f_codes = [c for c in per_code if c.startswith("F")]
    group_comp = {
        "M_codes_median_auroc": float(np.median([per_code[c]["auroc"] for c in m_codes])),
        "F_codes_median_auroc": float(np.median([per_code[c]["auroc"] for c in f_codes])),
        "M_codes_median_person_oracle_fa": float(np.median([per_code[c]["person_oracle_fa_at_90sens"] for c in m_codes])),
        "F_codes_median_person_oracle_fa": float(np.median([per_code[c]["person_oracle_fa_at_90sens"] for c in f_codes])),
        "M_codes_mean_human_area": float(np.mean([per_code[c]["mean_human_box_area_px2"] for c in m_codes])),
        "F_codes_mean_human_area": float(np.mean([per_code[c]["mean_human_box_area_px2"] for c in f_codes])),
        "M_codes_mean_gun_cy": float(np.mean([per_code[c]["mean_gun_cy_px"] for c in m_codes])),
        "F_codes_mean_gun_cy": float(np.mean([per_code[c]["mean_gun_cy_px"] for c in f_codes])),
    }

    # Acquisition-level B_gun_acquisition pooled oracle
    acq_map = collections.OrderedDict()
    for i, row in enumerate(rows):
        aid = row["acquisition"]
        r = rec_by_stem[row["stem"]]
        acq_map.setdefault(aid, {"scores": [], "items": sorted({it["item"] for it in r["items"]}),
                                 "exists": r["exists_flag"], "any_obj": False, "fold": int(row["fold"])})
        acq_map[aid]["scores"].append(float(row["scores"]["ensemble"][2]))
        if row["classes"]:
            acq_map[aid]["any_obj"] = True

    acq_s, acq_y, acq_f = [], [], []
    for aid, info in acq_map.items():
        lbl = None
        if info["exists"] == "P" and "GA" in info["items"]:
            lbl = 1
        elif info["exists"] == "P" and info["items"] and all(it in BENIGN for it in info["items"]):
            lbl = 0
        elif info["exists"] == "N" and not info["any_obj"]:
            lbl = 0
        if lbl is not None:
            acq_s.append(max(info["scores"]))
            acq_y.append(lbl)
            acq_f.append(info["fold"])
    acq_s = np.array(acq_s, dtype=np.float64)
    acq_y = np.array(acq_y, dtype=int)
    acq_f = np.array(acq_f, dtype=int)
    t_oracle_acq = float(np.quantile(acq_s[acq_y == 1], 0.10))
    al_oracle_acq = acq_s >= t_oracle_acq

    acq_th_by_fold = {
        fi: float(v4["models"]["ensemble"]["Q3_acquisition_gun"]["thresholds_90"][str(fi)])
        for fi in range(5)
    }
    al_val_acq = np.array([acq_s[i] >= acq_th_by_fold[acq_f[i]] for i in range(len(acq_s))], dtype=bool)

    return {
        "image_A3_gun": {
            "n_pos": int((im_y == 1).sum()),
            "n_neg": int((im_y == 0).sum()),
            "pooled_auroc": auroc(im_s, im_y),
            "pooled_oracle_threshold": t_oracle_im,
            "pooled_oracle_sens": float(al_oracle_im[im_y == 1].mean()),
            "pooled_oracle_fa": float(al_oracle_im[im_y == 0].mean()),
            "val_transferred_sens": float(al_val_im[im_y == 1].mean()),
            "val_transferred_fa": float(al_val_im[im_y == 0].mean()),
            "oracle_fa_still_above_20pct": bool(al_oracle_im[im_y == 0].mean() > 0.20),
        },
        "acquisition_B_gun": {
            "n_pos": int((acq_y == 1).sum()),
            "n_neg": int((acq_y == 0).sum()),
            "pooled_auroc": auroc(acq_s, acq_y),
            "pooled_oracle_threshold": t_oracle_acq,
            "pooled_oracle_sens": float(al_oracle_acq[acq_y == 1].mean()),
            "pooled_oracle_fa": float(al_oracle_acq[acq_y == 0].mean()),
            "val_transferred_sens": float(al_val_acq[acq_y == 1].mean()),
            "val_transferred_fa": float(al_val_acq[acq_y == 0].mean()),
            "oracle_fa_still_above_20pct": bool(al_oracle_acq[acq_y == 0].mean() > 0.20),
        },
        "per_model_code_A3_gun": per_code,
        "M_vs_F_comparison": group_comp,
    }


# ======================================================================================================
# Part 2: Offline 3-seed patch CNN (v2 recipe on MPS) for person-disjoint vs acquisition-random + S1 pads
# ======================================================================================================
def build_acquisition_random_folds(recs, info, seed=2026, n_folds=5):
    """Assign each unique acquisition (model_timestamp) to one of 5 stratified folds, ignoring person ID."""
    acq_to_label = collections.OrderedDict()
    for k, r in enumerate(recs):
        aid = f'{r["model"]}_{r["timestamp"]}'
        if aid not in acq_to_label:
            items = {it["item"] for it in r["items"]}
            lbl = 2 if (r["exists_flag"] == "P" and "GA" in items) else (1 if r["exists_flag"] == "P" else 0)
            acq_to_label[aid] = lbl
    rng = np.random.default_rng(seed)
    acq_fold = {}
    for cls in (0, 1, 2):
        aids = [a for a, c in acq_to_label.items() if c == cls]
        perm = rng.permutation(len(aids))
        for rank, idx in enumerate(perm):
            acq_fold[aids[idx]] = int(rank % n_folds)
    return np.array([acq_fold[f'{r["model"]}_{r["timestamp"]}'] for r in recs], dtype=int)


def extract_window_patches(torch, imgs_f32, recs, idx, stride):
    """Pre-extract median-centered (48x48) windows inside each image's HUMAN box on CPU.
    Returns (all_patches_f32 [N, 1, P, P], counts [len(idx)]). Exact match to thz_patch_detector.score_images."""
    F = torch.nn.functional
    ny, nx = (pdet.H2 - pdet.P) // stride + 1, (pdet.W2 - pdet.P) // stride + 1
    cy = (np.arange(ny) * stride + pdet.P / 2.0)[:, None].repeat(nx, 1).ravel()
    cx = (np.arange(nx) * stride + pdet.P / 2.0)[None, :].repeat(ny, 0).ravel()
    chunks = []
    counts = []
    for k in idx:
        x = torch.from_numpy(imgs_f32[k][None, None])
        pt = F.unfold(x, pdet.P, stride=stride)[0].T  # (L, P*P)
        hx0, hy0, hx1, hy1 = pdet.human_box(recs[k])
        keep = (cx >= hx0) & (cx <= hx1) & (cy >= hy0) & (cy <= hy1)
        if not keep.any():
            keep[:] = True
        pt = pt[torch.from_numpy(np.flatnonzero(keep))]
        pt = (pt - pt.median(dim=1, keepdim=True).values).reshape(-1, 1, pdet.P, pdet.P)
        chunks.append(pt)
        counts.append(len(pt))
    return torch.cat(chunks, dim=0), counts


def score_patches_mps(net, torch, all_patches, counts, dev, bs=4096):
    """Run net on pre-extracted window patches in large MPS batches and split per image."""
    net.eval()
    thr_ids = [pdet.LABELS.index(c) for c in THREAT]
    gun_id = pdet.LABELS.index("GA")
    probs = []
    with torch.no_grad():
        for i in range(0, len(all_patches), bs):
            pr = torch.softmax(net(all_patches[i:i + bs].to(dev)), dim=1).cpu().numpy()
            probs.append(np.stack([1.0 - pr[:, 0], pr[:, thr_ids].sum(1), pr[:, gun_id]], axis=1).astype(np.float32))
    all_p = np.concatenate(probs, axis=0)
    out = []
    pos = 0
    for c in counts:
        out.append(all_p[pos:pos + c])
        pos += c
    return out


def score_window_probs_mps(net, torch, imgs_f32, recs, idx, stride, dev):
    """Per-image window probability list [(n_win, 3)] on MPS matching thz_patch_detector.py exactly."""
    all_patches, counts = extract_window_patches(torch, imgs_f32, recs, idx, stride)
    return score_patches_mps(net, torch, all_patches, counts, dev)


def train_patch_v2_mps(raw_u8, imgs_f32, recs, tr_idx, va_idx, va_y_threat, seed, epochs=EPOCHS, va_cache=None):
    import torch
    dev = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = pdet.make_net(torch).to(dev)
    pos = pdet.pos_list(recs, tr_idx)
    bg = pdet.bg_candidates(recs, tr_idx, rng)
    counts = np.bincount([p[3] for p in pos], minlength=len(pdet.LABELS)).astype(np.float32)
    counts[0] = 3.0 * 4.0 * len(pos)
    lossf = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(counts.sum() / np.maximum(counts, 1.0) / len(pdet.LABELS), device=dev)
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    if va_cache is None:
        va_cache = extract_window_patches(torch, imgs_f32, recs, va_idx, STRIDE_VAL)
    va_patches, va_counts = va_cache
    best = (-1.0, None, 0)
    for ep in range(epochs):
        net.train()
        items = [(k, cy + rng.uniform(-6, 6), cx + rng.uniform(-6, 6), c) for _ in range(4) for k, cy, cx, c in pos]
        bgi = rng.choice(len(bg), size=min(len(bg), 3 * len(items)), replace=len(bg) < 3 * len(items))
        items += [(bg[i][0], bg[i][1], bg[i][2], 0) for i in bgi]
        order = rng.permutation(len(items))
        for s in range(0, len(order), 128):
            batch = [items[i] for i in order[s:s + 128]]
            xb = np.stack([pdet.patch(raw_u8[k], cy, cx) for k, cy, cx, _ in batch]).astype(np.float32) / 255.0
            xb = xb - np.median(xb, axis=(1, 2), keepdims=True)
            if rng.random() < 0.5:
                xb = xb[:, :, ::-1]
            t = torch.from_numpy(np.ascontiguousarray(xb[:, None])).to(dev)
            yb = torch.tensor([c for *_, c in batch], dtype=torch.long, device=dev)
            loss = lossf(net(t), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        wins_v = score_patches_mps(net, torch, va_patches, va_counts, dev)
        sv = np.array([w[:, 1].max() for w in wins_v], dtype=np.float64)
        v = auroc(sv, va_y_threat)
        if v > best[0]:
            best = (v, {k: v_.detach().cpu().clone() for k, v_ in net.state_dict().items()}, ep + 1)
    if best[1] is not None:
        net.load_state_dict({k: v_.to(dev) for k, v_ in best[1].items()})
    net.eval()
    return net, torch, dev, best[2], best[0]


def apply_s1_img(img_k, img_j, boxes, pad):
    im = img_k.copy()
    for x0, y0, x1, y1 in boxes:
        a, b = max(int(np.floor(x0)) - pad, 0), max(int(np.floor(y0)) - pad, 0)
        c, d_ = min(int(np.ceil(x1)) + pad, im.shape[1]), min(int(np.ceil(y1)) + pad, im.shape[0])
        im[b:d_, a:c] = img_j[b:d_, a:c]
    return im


def run_split_cv(name, raw_u8, imgs_f32, recs, partner, info, fold_id, run_s1=False, epochs=EPOCHS):
    flag = np.array([r["exists_flag"] for r in recs])
    acq_id = np.array([f'{r["model"]}_{r["timestamp"]}' for r in recs])
    anyb = np.array([i["any"] for i in info])
    thr = np.array([i["threat"] for i in info])
    gun = np.array([i["gun"] for i in info])
    ben = np.array([i["benign_only"] for i in info])
    neg = (flag == "N") & ~anyb
    tasks = {
        "A1_presence": ((flag == "P") & anyb, neg, 0),
        "A2_threat": (thr, ((flag == "P") & ben) | neg, 1),
        "A3_gun": (gun, ((flag == "P") & ben) | neg, 2),
    }
    stem_index = {(r["model"], r["timestamp"], r["view"]): k for k, r in enumerate(recs)}

    scores = np.full((len(recs), 3), np.nan, dtype=np.float64)
    s1_scores = {pad: np.full((len(recs), 3), np.nan, dtype=np.float64) for pad in S1_PADS} if run_s1 else {}
    thresholds = np.full((5, 3), np.nan, dtype=np.float64)

    t0 = time.time()
    for fi in range(5):
        vf = (fi + 1) % 5
        te = np.flatnonzero(fold_id == fi)
        va = np.flatnonzero((fold_id == vf) & (thr | ((flag == "P") & ben) | neg))
        tr = np.flatnonzero((fold_id != fi) & (fold_id != vf))

        # Precompute S1 modified test images per pad if requested
        s1_idx = []
        s1_imgs_by_pad = {pad: [] for pad in S1_PADS}
        if run_s1:
            for k in te:
                if anyb[k] and flag[k] == "P":
                    r = recs[k]
                    key = (r["model"], r["timestamp"])
                    if key in partner and (j := stem_index.get((*partner[key], r["view"]))) is not None:
                        boxes = [pdet.box2(o) for o in r["objects"] if o["name"] != "HUMAN"]
                        s1_idx.append(k)
                        for pad in S1_PADS:
                            s1_imgs_by_pad[pad].append(apply_s1_img(imgs_f32[k], imgs_f32[j], boxes, pad))

        import torch
        va_val_cache = extract_window_patches(torch, imgs_f32, recs, va, STRIDE_VAL)
        te_test_cache = extract_window_patches(torch, imgs_f32, recs, te, STRIDE_TEST)
        va_test_cache = extract_window_patches(torch, imgs_f32, recs, va, STRIDE_TEST)
        s1_caches = {}
        if run_s1 and s1_idx:
            sub_recs = [recs[k] for k in s1_idx]
            sub_idx = np.arange(len(s1_idx))
            for pad in S1_PADS:
                s1_caches[pad] = extract_window_patches(torch, np.stack(s1_imgs_by_pad[pad]), sub_recs, sub_idx, STRIDE_TEST)

        te_wins_seeds, va_wins_seeds = [], []
        s1_wins_seeds = {pad: [] for pad in S1_PADS}
        for sd in SEEDS:
            net, torch, dev, best_ep, best_v = train_patch_v2_mps(
                raw_u8, imgs_f32, recs, tr, va, thr[va].astype(int), seed=sd + fi, epochs=epochs, va_cache=va_val_cache
            )
            te_wins_seeds.append(score_patches_mps(net, torch, *te_test_cache, dev))
            va_wins_seeds.append(score_patches_mps(net, torch, *va_test_cache, dev))
            if run_s1 and s1_idx:
                for pad in S1_PADS:
                    s1_wins_seeds[pad].append(score_patches_mps(net, torch, *s1_caches[pad], dev))
            del net
            if dev == "mps":
                torch.mps.empty_cache()

        # Per-window mean across 3 seeds, then max per image
        for j, k in enumerate(te):
            wmean = np.mean([te_wins_seeds[s][j] for s in range(len(SEEDS))], axis=0)
            scores[k] = wmean.max(axis=0)
        sv = np.stack([np.mean([va_wins_seeds[s][j] for s in range(len(SEEDS))], axis=0).max(axis=0) for j in range(len(va))])
        for ti, (pm, nm, col) in enumerate(tasks.values()):
            thresholds[fi, ti] = float(np.quantile(sv[pm[va], col], 0.10)) if pm[va].any() else float("nan")
        if run_s1 and s1_idx:
            for pad in S1_PADS:
                for j, k in enumerate(s1_idx):
                    wmean = np.mean([s1_wins_seeds[pad][s][j] for s in range(len(SEEDS))], axis=0)
                    s1_scores[pad][k] = wmean.max(axis=0)
        log(f"  {name} fold {fi} done ({time.time() - t0:.0f}s): "
            f"A3_gun={auroc(scores[te][(gun | ((flag == 'P') & ben) | neg)[te], 2], gun[te][(gun | ((flag == 'P') & ben) | neg)[te]].astype(int)):.3f}")

    # Summarize tasks + B_gun_acquisition + S1 pads
    res = {"tasks": {}}
    for ti, (tname, (pm, nm, col)) in enumerate(tasks.items()):
        use = pm | nm
        y = pm.astype(int)
        per_fold = [auroc(scores[(fold_id == fi) & use, col], y[(fold_id == fi) & use]) for fi in range(5)]
        # Operating point at val 90%-sens threshold
        al = np.zeros(len(recs), dtype=bool)
        for fi in range(5):
            m = (fold_id == fi) & use
            al[m] = scores[m, col] >= thresholds[fi, ti]
        td = {
            "per_fold_auroc": per_fold,
            "mean_fold_auroc": float(np.mean(per_fold)),
            "pooled_auroc": auroc(scores[use, col], y[use]),
            "pooled_ci95": list(cluster_boot(scores[use, col], y[use], acq_id[use])),
            "pooled_sens_at_val90": float(al[use & pm].mean()),
            "pooled_fa_at_val90": float(al[use & ~pm].mean()),
        }
        if run_s1:
            td["S1_by_pad_440x168"] = {}
            for pad in S1_PADS:
                s1v = np.where(np.isnan(s1_scores[pad][:, col]), scores[:, col], s1_scores[pad][:, col])
                m1 = use & (~np.isnan(s1_scores[pad][:, col]) | ~pm)
                td["S1_by_pad_440x168"][f"pad_{pad}px"] = auroc(s1v[m1], y[m1])
        res["tasks"][tname] = td

    # Acquisition-level B_gun_acquisition
    acq_map = collections.OrderedDict()
    for k, r in enumerate(recs):
        aid = acq_id[k]
        acq_map.setdefault(aid, {"ks": [], "r": r, "fold": int(fold_id[k])})
        acq_map[aid]["ks"].append(k)
    as_, ay_, af_, aids = [], [], [], []
    for aid, v in acq_map.items():
        r = v["r"]
        items = sorted({it["item"] for it in r["items"]})
        lbl = None
        if r["exists_flag"] == "P" and "GA" in items:
            lbl = 1
        elif r["exists_flag"] == "P" and items and all(it in BENIGN for it in items):
            lbl = 0
        elif r["exists_flag"] == "N" and not any(info[k]["any"] for k in v["ks"]):
            lbl = 0
        if lbl is not None:
            as_.append(float(np.max(scores[v["ks"], 2])))
            ay_.append(lbl)
            af_.append(v["fold"])
            aids.append(aid)
    as_, ay_, af_, aids = np.array(as_), np.array(ay_), np.array(af_), np.array(aids)
    pf_b = [auroc(as_[af_ == fi], ay_[af_ == fi]) for fi in range(5)]
    res["tasks"]["B_gun_acquisition"] = {
        "per_fold_auroc": pf_b,
        "mean_fold_auroc": float(np.mean(pf_b)),
        "pooled_auroc": auroc(as_, ay_),
        "pooled_ci95": list(cluster_boot(as_, ay_, aids)),
    }
    res["seconds"] = round(time.time() - t0, 1)
    return res, scores, s1_scores, thresholds


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out_dir = Path(a.out)
    t_all = time.time()

    recs, partner, _ = load_records()
    info = [image_label_info(r) for r in recs]

    log("Part 1: auditing frozen v4 ensemble scores (M1-M6 vs F1-F4 & pooled-oracle FA)")
    part1 = audit_v4_frozen(recs)
    log(f"  Part 1 done: image pooled-oracle FA={part1['image_A3_gun']['pooled_oracle_fa']:.1%} "
        f"(val-transferred {part1['image_A3_gun']['val_transferred_fa']:.1%}); "
        f"acq pooled-oracle FA={part1['acquisition_B_gun']['pooled_oracle_fa']:.1%} "
        f"(val-transferred {part1['acquisition_B_gun']['val_transferred_fa']:.1%})")

    log("Part 2: running offline 3-seed v2 patch CNN under person-disjoint vs acquisition-random splits + S1 pads")
    raw_u8 = pdet.load_images(recs)
    imgs_f32 = raw_u8.astype(np.float32) / 255.0

    model = np.array([r["model"] for r in recs])
    fold_person = np.array([[i for i, tp in enumerate(FOLDS) if m in tp][0] for m in model], dtype=int)
    fold_acq_rand = build_acquisition_random_folds(recs, info, seed=2026)

    res_pd, sc_pd, s1_pd, th_pd = run_split_cv("person_disjoint", raw_u8, imgs_f32, recs, partner, info, fold_person, run_s1=True, epochs=a.epochs)
    res_ar, sc_ar, _, th_ar = run_split_cv("acquisition_random", raw_u8, imgs_f32, recs, partner, info, fold_acq_rand, run_s1=False, epochs=a.epochs)

    inflation = {}
    for tname in ("A1_presence", "A2_threat", "A3_gun", "B_gun_acquisition"):
        inflation[tname] = {
            "person_disjoint_mean_fold": res_pd["tasks"][tname]["mean_fold_auroc"],
            "acquisition_random_mean_fold": res_ar["tasks"][tname]["mean_fold_auroc"],
            "inflation_mean_fold": res_ar["tasks"][tname]["mean_fold_auroc"] - res_pd["tasks"][tname]["mean_fold_auroc"],
            "person_disjoint_pooled": res_pd["tasks"][tname]["pooled_auroc"],
            "acquisition_random_pooled": res_ar["tasks"][tname]["pooled_auroc"],
            "inflation_pooled": res_ar["tasks"][tname]["pooled_auroc"] - res_pd["tasks"][tname]["pooled_auroc"],
        }

    out = {
        "preregistration": "research/preregistration_thz_liang_v5.md",
        "part1_frozen_v4_audit": part1,
        "part2_offline_v2_ensemble_controls": {
            "seeds": list(SEEDS),
            "epochs": a.epochs,
            "person_disjoint": res_pd,
            "acquisition_random": res_ar,
            "subject_leakage_inflation": inflation,
        },
        "wall_seconds": round(time.time() - t_all, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results_v5_controls.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(
        out_dir / "scores_v5_controls.npz",
        sc_pd=sc_pd, th_pd=th_pd, fold_person=fold_person,
        sc_ar=sc_ar, th_ar=th_ar, fold_acq_rand=fold_acq_rand,
        **{f"s1_pad{pad}": s1_pd[pad] for pad in S1_PADS},
    )
    log(f"DONE THz v5 in {out['wall_seconds']}s; A3_gun inflation={inflation['A3_gun']['inflation_mean_fold']:+.3f}")


if __name__ == "__main__":
    main()
