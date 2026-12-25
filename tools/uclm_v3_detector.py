#!/usr/bin/env python3
"""UCLM Thermal v3: box-supervised sliding-window patch detector across split regimes
(research/preregistration_uclm_v3.md).

Evaluates two 3-seed 4-class patch CNNs (D_box_centered [primary] and D_box_raw [comparator])
at 192x256 resolution (64x64 patches, deployable full-frame stride-12 scan, zero test-time box oracle)
across three regimes:
  1. R1_munoz_random: 1-in-5 frames, stratified random 60/10/30 split (Muñoz et al. 2025 style).
  2. R2_recording_disjoint: exact heldout_split.csv split (v1 parity).
  3. R3_family_holdout: exact 3 leave-one-scenario-family-out folds (M_NC, NM_C, NM_NC; v2 parity).

Includes D3 (gun mask) vs D3c (person control mask), D4 (gun-only), and argmax bbox localization hit rate.
Never modifies v1/v2 results, splits, or checkpoints.
"""
import argparse
import csv
import io
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.archive_safety import validate_archive  # noqa: E402
from tools.uclm_baseline import auroc, bootstrap_auroc, threshold_at_fpr  # noqa: E402
from tools.uclm_family_holdout import family, fold_split  # noqa: E402

W, H = 192, 256
NATIVE_W, NATIVE_H = 750.0, 1000.0
P = 64
STRIDE_VAL = 16
STRIDE_TEST = 12
JITTER = 8.0
EPOCHS = 15
BATCH = 128
SEEDS = (2026, 2027, 2028)
LABELS = ("background", "Handgun", "Smartphone", "Keys")
LIDX = {name: i for i, name in enumerate(LABELS)}
SENS_TARGET = 0.90
MIN_FREE_GB = 40.0

ZIP_PATH = ROOT / "data/UCLM_Thermal_Imaging_Dataset.zip"
SPLIT_CSV = ROOT / "results/benchmark/heldout_split.csv"
DUP_JSON = ROOT / "results/uclm_audit/duplicate_screen.json"
CACHE_NPZ = ROOT / "cache/uclm_v3_frames_192x256.npz"
OUT_DIR = ROOT / "results/uclm_v3"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_disk(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(Path(path).parent).free / 1e9
    if free_gb < MIN_FREE_GB:
        raise SystemExit(f"ABORT: free disk {free_gb:.1f} GB < {MIN_FREE_GB:.0f} GB")
    return free_gb


# ======================================================================================================
# 1. Dataset loading & 192x256 caching
# ======================================================================================================
def load_dataset(zip_path=ZIP_PATH, split_csv=SPLIT_CSV, cache_path=CACHE_NPZ):
    cache_path = Path(cache_path)
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=False)
        obj_boxes = json.loads(str(d["obj_boxes_json"]))
        return (
            d["x"], d["y"], d["rec"], d["fidx"], d["split_v1"],
            d["person_box"], d["gun_box"], obj_boxes,
        )

    check_disk(cache_path)
    import av
    from PIL import Image

    split_map = {r["recording_id"]: r["split"] for r in csv.DictReader(open(split_csv, newline=""))}
    sx, sy = W / NATIVE_W, H / NATIVE_H

    xs, ys, recs, fidxs, sp_v1 = [], [], [], [], []
    pboxes, gboxes, all_objs = [], [], []

    log(f"Decoding 60 recordings from {zip_path} to {W}x{H}...")
    with zipfile.ZipFile(zip_path) as z:
        validate_archive(z)
        for rid in sorted(split_map):
            obj = json.loads(z.read(rid + "/label.json"))
            cmap = {c["id"]: c["name"] for c in obj["categories"]}
            by_img = {}
            for a in obj["annotations"]:
                cname = cmap.get(a["category_id"], "")
                x0, y0, bw, bh = a["position"]
                box = [x0 * sx, y0 * sy, (x0 + bw) * sx, (y0 + bh) * sy]
                by_img.setdefault(a["image_id"], []).append((cname, box))
            frames = obj["video"]
            with av.open(io.BytesIO(z.read(rid + "/video.mp4"))) as c:
                for i, f in enumerate(c.decode(video=0)):
                    if i >= len(frames):
                        break
                    img_id = frames[i]["id"]
                    anns = by_img.get(img_id, [])
                    arr = np.asarray(f.to_image().resize((W, H), Image.BILINEAR), dtype=np.uint8)
                    xs.append(arr)
                    recs.append(rid)
                    fidxs.append(i)
                    sp_v1.append(split_map[rid])

                    # Largest Person box
                    persons = [b for cn, b in anns if cn == "Person"]
                    if persons:
                        pb = max(persons, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                    else:
                        pb = [-1.0, -1.0, -1.0, -1.0]
                    pboxes.append(pb)

                    # First Handgun box
                    guns = [b for cn, b in anns if cn == "Handgun"]
                    gb = guns[0] if guns else [-1.0, -1.0, -1.0, -1.0]
                    gboxes.append(gb)
                    ys.append(1 if guns else 0)

                    # All non-person labeled objects
                    olist = [[LIDX[cn], round(b[0], 2), round(b[1], 2), round(b[2], 2), round(b[3], 2)]
                             for cn, b in anns if cn in LIDX]
                    all_objs.append(olist)

    x = np.stack(xs)
    y = np.array(ys, dtype=np.int8)
    rec = np.array(recs)
    fidx = np.array(fidxs, dtype=np.int32)
    split_v1 = np.array(sp_v1)
    person_box = np.array(pboxes, dtype=np.float32)
    gun_box = np.array(gboxes, dtype=np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, x=x, y=y, rec=rec, fidx=fidx, split_v1=split_v1,
        person_box=person_box, gun_box=gun_box, obj_boxes_json=np.array(json.dumps(all_objs)),
    )
    tmp.rename(cache_path)
    log(f"Cached {len(x)} frames to {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)")
    return x, y, rec, fidx, split_v1, person_box, gun_box, all_objs


# ======================================================================================================
# 2. Split builders
# ======================================================================================================
def make_munoz_random_split(y, fidx, seed=2026):
    """Every 5th frame (fidx % 5 == 0), stratified random 60/10/30 split."""
    sub = np.flatnonzero((fidx % 5) == 0)
    sp = np.full(len(y), "unused", dtype=object)
    rng = np.random.default_rng(seed)
    for cls in (0, 1):
        idx = sub[y[sub] == cls]
        perm = rng.permutation(idx)
        n = len(perm)
        n_tr = int(round(0.60 * n))
        n_va = int(round(0.10 * n))
        sp[perm[:n_tr]] = "train"
        sp[perm[n_tr:n_tr + n_va]] = "val"
        sp[perm[n_tr + n_va:]] = "test"
    return sp


# ======================================================================================================
# 3. Patch extraction, 4-block BN CNN, full-frame sliding-window scoring
# ======================================================================================================
def crop_patch(img, cy, cx):
    y0 = int(np.clip(round(cy - P / 2.0), 0, img.shape[0] - P))
    x0 = int(np.clip(round(cx - P / 2.0), 0, img.shape[1] - P))
    return img[y0:y0 + P, x0:x0 + P]


def collect_training_items(tr_idx, person_box, obj_boxes, rng):
    """Build positive object centers + non-overlapping negative centers inside & outside Person."""
    pos, bg = [], []
    for k in tr_idx:
        objs = obj_boxes[k]
        oboxes = [(o[1], o[2], o[3], o[4]) for o in objs]
        for cls_id, x0, y0, x1, y1 in objs:
            pos.append((int(k), 0.5 * (y0 + y1), 0.5 * (x0 + x1), int(cls_id)))
        pb = person_box[k]
        has_p = pb[0] >= 0
        # 4 hard negatives inside person box (or frame if no person)
        n_in = 0
        hx0, hy0, hx1, hy1 = (pb[0], pb[1], pb[2], pb[3]) if has_p else (0.0, 0.0, float(W), float(H))
        lo_x = min(max(hx0, P / 4.0), W - P / 4.0 - 1.0)
        hi_x = max(lo_x + 1.0, min(hx1, W - P / 4.0))
        lo_y = min(max(hy0, P / 4.0), H - P / 4.0 - 1.0)
        hi_y = max(lo_y + 1.0, min(hy1, H - P / 4.0))
        for _ in range(24):
            cx = float(rng.uniform(lo_x, hi_x))
            cy = float(rng.uniform(lo_y, hi_y))
            if all(cx + 24 <= a or c <= cx - 24 or cy + 24 <= b or d <= cy - 24 for a, b, c, d in oboxes):
                bg.append((int(k), cy, cx))
                n_in += 1
                if n_in >= 4:
                    break
        # 1 room/background negative anywhere outside object boxes
        for _ in range(10):
            cx = float(rng.uniform(P / 2, W - P / 2))
            cy = float(rng.uniform(P / 2, H - P / 2))
            if all(cx + 24 <= a or c <= cx - 24 or cy + 24 <= b or d <= cy - 24 for a, b, c, d in oboxes):
                bg.append((int(k), cy, cx))
                break
    return pos, bg


def make_patch_net(torch):
    nn = torch.nn

    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]

    return nn.Sequential(
        *block(3, 16), *block(16, 32), *block(32, 64), *block(64, 128),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, len(LABELS)),
    )


def window_grid_centers(stride, h=H, w=W, p=P):
    ny = (h - p) // stride + 1
    nx = (w - p) // stride + 1
    cy = np.repeat(np.arange(ny) * stride + p / 2.0, nx)
    cx = np.tile(np.arange(nx) * stride + p / 2.0, ny)
    return cy.astype(np.float32), cx.astype(np.float32)


def score_frames_window_maps(net, torch, x_sub, tr_mean, tr_std, centered, stride, dev):
    """Return P(Handgun) map of shape (len(x_sub), n_windows) using deployable full-frame sliding windows."""
    net.eval()
    F = torch.nn.functional
    mean_t = torch.tensor(tr_mean, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    std_t = torch.tensor(tr_std, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    maps = []
    with torch.no_grad():
        for i in range(len(x_sub)):
            img = torch.from_numpy(x_sub[i].transpose(2, 0, 1)).float().to(dev)[None] / 255.0
            cols = F.unfold(img, P, stride=stride)[0].T.reshape(-1, 3, P, P)
            if centered:
                cols = (cols - cols.mean(dim=(2, 3), keepdim=True)) / std_t
            else:
                cols = (cols - mean_t) / std_t
            pr = torch.softmax(net(cols), dim=1)[:, 1].cpu().numpy().astype(np.float32)
            maps.append(pr)
    return np.stack(maps) if maps else np.zeros((0, 1), dtype=np.float32)


def train_patch_seed(x, y, tr_idx, va_idx, person_box, obj_boxes, centered, seed, epochs=EPOCHS):
    import torch
    dev = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    xf_tr = x[tr_idx].astype(np.float32) / 255.0
    tr_mean = xf_tr.mean(axis=(0, 1, 2))
    tr_std = xf_tr.std(axis=(0, 1, 2)) + 1e-6

    pos, bg = collect_training_items(tr_idx, person_box, obj_boxes, rng)
    counts = np.bincount([p[3] for p in pos], minlength=len(LABELS)).astype(np.float32)
    n_pos_draws = 2 * len(pos)
    n_bg_draws = max(len(bg), 2 * n_pos_draws)
    counts[0] = float(n_bg_draws)
    weights = counts.sum() / np.maximum(counts, 1.0) / len(LABELS)

    net = make_patch_net(torch).to(dev)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    mean_t = torch.tensor(tr_mean, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    std_t = torch.tensor(tr_std, dtype=torch.float32, device=dev).view(1, 3, 1, 1)

    best = (-1.0, None, 0)
    x_va = x[va_idx]
    y_va = y[va_idx]

    for ep in range(epochs):
        net.train()
        items = [(k, cy + rng.uniform(-JITTER, JITTER), cx + rng.uniform(-JITTER, JITTER), c)
                 for _ in range(2) for k, cy, cx, c in pos]
        bi = rng.choice(len(bg), size=min(len(bg), max(2 * len(items), 1)), replace=len(bg) < 2 * len(items))
        items += [(bg[i][0], bg[i][1], bg[i][2], 0) for i in bi]
        order = rng.permutation(len(items))

        for s in range(0, len(order), BATCH):
            batch = [items[j] for j in order[s:s + BATCH]]
            xb = np.stack([crop_patch(x[k], cy, cx) for k, cy, cx, _ in batch]).astype(np.float32) / 255.0
            if rng.random() < 0.5:
                xb = xb[:, :, ::-1, :]
            t = torch.from_numpy(np.ascontiguousarray(xb.transpose(0, 3, 1, 2))).to(dev)
            if centered:
                t = (t - t.mean(dim=(2, 3), keepdim=True)) / std_t
            else:
                t = (t - mean_t) / std_t
            yb = torch.tensor([c for *_, c in batch], dtype=torch.long, device=dev)
            loss = lossf(net(t), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        sv = score_frames_window_maps(net, torch, x_va, tr_mean, tr_std, centered, STRIDE_VAL, dev).max(axis=1)
        v = auroc(sv, y_va) if 0 < y_va.sum() < len(y_va) else 0.5
        if v > best[0]:
            best = (v, {k: v_.detach().cpu().clone() for k, v_ in net.state_dict().items()}, ep + 1)

    if best[1] is not None:
        net.load_state_dict({k: v_.to(dev) for k, v_ in best[1].items()})
    net.eval()
    return net, torch, dev, tr_mean, tr_std, best[2], best[0]


# ======================================================================================================
# 4. Masking controls (D3, D3c, D4) and evaluation summaries
# ======================================================================================================
def expand_box(box, frac=0.20, w=W, h=H):
    x0, y0, x1, y1 = [float(v) for v in box]
    bw, bh = x1 - x0, y1 - y0
    return (
        max(0, int(np.floor(x0 - frac * bw))),
        max(0, int(np.floor(y0 - frac * bh))),
        min(w, int(np.ceil(x1 + frac * bw))),
        min(h, int(np.ceil(y1 + frac * bh))),
    )


def make_masked_controls(x_te, y_te, pbox_te, gbox_te, seed=2026):
    """Build D3 (gun+20% filled with local person median), D3c (matched control inside Person),
    and D4 (only gun+20% kept, outside filled with frame median) for test gun frames."""
    rng = np.random.default_rng(seed)
    gun_idx = np.flatnonzero(y_te == 1)
    x_d3 = np.empty((len(gun_idx), H, W, 3), dtype=np.uint8)
    x_d3c = np.empty_like(x_d3)
    x_d4 = np.empty_like(x_d3)
    valid_d3c = np.zeros(len(gun_idx), dtype=bool)

    for j, i in enumerate(gun_idx):
        img = x_te[i]
        gx0, gy0, gx1, gy1 = expand_box(gbox_te[i], 0.20)
        pb = pbox_te[i]
        if pb[0] >= 0:
            px0, py0, px1, py1 = max(0, int(pb[0])), max(0, int(pb[1])), min(W, int(pb[2])), min(H, int(pb[3]))
            pmask = np.zeros((H, W), dtype=bool)
            pmask[py0:py1, px0:px1] = True
            pmask[gy0:gy1, gx0:gx1] = False
            fill = np.median(img[pmask], axis=0).astype(np.uint8) if pmask.any() else np.median(img.reshape(-1, 3), axis=0).astype(np.uint8)
        else:
            px0, py0, px1, py1 = 0, 0, W, H
            fill = np.median(img.reshape(-1, 3), axis=0).astype(np.uint8)

        # D3
        im3 = img.copy()
        im3[gy0:gy1, gx0:gx1] = fill
        x_d3[j] = im3

        # D3c: non-overlapping same-size box inside Person
        bw, bh = gx1 - gx0, gy1 - gy0
        im3c = img.copy()
        placed = False
        if (px1 - px0) > bw and (py1 - py0) > bh:
            for _ in range(200):
                cx0 = int(rng.integers(px0, px1 - bw))
                cy0 = int(rng.integers(py0, py1 - bh))
                if cx0 + bw <= gx0 or gx1 <= cx0 or cy0 + bh <= gy0 or gy1 <= cy0:
                    im3c[cy0:cy0 + bh, cx0:cx0 + bw] = fill
                    placed = True
                    break
        if not placed:
            # Fallback outside gun box anywhere in frame
            for _ in range(200):
                cx0 = int(rng.integers(0, max(W - bw, 1)))
                cy0 = int(rng.integers(0, max(H - bh, 1)))
                if cx0 + bw <= gx0 or gx1 <= cx0 or cy0 + bh <= gy0 or gy1 <= cy0:
                    im3c[cy0:cy0 + bh, cx0:cx0 + bw] = fill
                    placed = True
                    break
        x_d3c[j] = im3c
        valid_d3c[j] = placed

        # D4: gun box only
        med_all = np.median(img.reshape(-1, 3), axis=0).astype(np.uint8)
        im4 = np.broadcast_to(med_all, img.shape).copy()
        im4[gy0:gy1, gx0:gx1] = img[gy0:gy1, gx0:gx1]
        x_d4[j] = im4

    return gun_idx, x_d3, x_d3c, x_d4, valid_d3c


def summarize_regime(sv, st, argmax_idx, s_d3, s_d3c, s_d4, gun_idx, y_va, y_te, rec_te, pbox_te, gbox_te, cluster_ci=True):
    cy_grid, cx_grid = window_grid_centers(STRIDE_TEST)
    thr90 = float(np.quantile(sv[y_va == 1], 1.0 - SENS_TARGET))
    thr_fpr5 = float(threshold_at_fpr(sv, y_va, 0.05))

    person_mask = pbox_te[:, 0] >= 0
    auc_all = auroc(st, y_te)
    auc_pers = auroc(st[person_mask], y_te[person_mask])
    ci95 = list(bootstrap_auroc(st, y_te, rec_te)) if cluster_ci else None

    # Operating point at val 90%-sens threshold
    al90 = st >= thr90
    sens90 = float(al90[y_te == 1].mean())
    fpr90 = float(al90[y_te == 0].mean()) if (y_te == 0).any() else float("nan")
    fpr90_pers = float(al90[(y_te == 0) & person_mask].mean()) if ((y_te == 0) & person_mask).any() else float("nan")

    # Secondary operating point at val 5%-FPR threshold (v1/v2 parity)
    al5 = st >= thr_fpr5
    sens5 = float(al5[y_te == 1].mean())
    fpr5 = float(al5[y_te == 0].mean()) if (y_te == 0).any() else float("nan")

    # Localization hit rate on alarmed test gun frames (argmax window center inside GT gun box +20%)
    hits = []
    for i in gun_idx:
        if st[i] >= thr90:
            gx0, gy0, gx1, gy1 = expand_box(gbox_te[i], 0.20)
            wi = int(argmax_idx[i])
            hits.append(bool(gx0 <= cx_grid[wi] <= gx1 and gy0 <= cy_grid[wi] <= gy1))
    loc_hit = float(np.mean(hits)) if hits else 0.0

    # D3 / D3c / D4 controls at val-90%-sens threshold
    d3_sens = float((s_d3 >= thr90).mean())
    d3c_sens = float((s_d3c >= thr90).mean())
    d4_sens = float((s_d4 >= thr90).mean())
    d3_drop_pp = (sens90 - d3_sens) * 100.0
    d3c_drop_pp = (sens90 - d3c_sens) * 100.0
    d3_excess_pp = d3_drop_pp - d3c_drop_pp

    st_d3_all = st.copy()
    st_d3_all[gun_idx] = s_d3
    d3_auroc = auroc(st_d3_all, y_te)
    d3_auroc_pers = auroc(st_d3_all[person_mask], y_te[person_mask])

    usable = bool(sens90 >= 0.85 and fpr90 <= 0.20)
    localized = bool(auc_pers >= 0.70 and d3_excess_pp >= 30.0 and loc_hit >= 0.50)
    band = "promising" if auc_pers >= 0.90 else ("uncertain" if auc_pers >= 0.70 else "not supported")

    return {
        "n_test": int(len(y_te)),
        "n_test_pos": int((y_te == 1).sum()),
        "n_test_neg": int((y_te == 0).sum()),
        "n_test_person_present": int(person_mask.sum()),
        "auroc": auc_all,
        "auroc_95ci_recording_bootstrap": ci95,
        "person_present_auroc": auc_pers,
        "band": band,
        "val_auroc": auroc(sv, y_va),
        "thr_val_sens90": thr90,
        "test_sens_at_val90": sens90,
        "test_fpr_at_val90": fpr90,
        "test_fpr_person_present_at_val90": fpr90_pers,
        "usable_operating_point": usable,
        "thr_val_fpr5": thr_fpr5,
        "test_sens_at_val_fpr5": sens5,
        "test_fpr_at_val_fpr5": fpr5,
        "bbox_loc_hit_rate": loc_hit,
        "n_alarmed_gun_frames": len(hits),
        "D3_sens": d3_sens,
        "D3c_sens": d3c_sens,
        "D4_sens": d4_sens,
        "D3_drop_pp": d3_drop_pp,
        "D3c_drop_pp": d3c_drop_pp,
        "D3_minus_D3c_drop_pp": d3_excess_pp,
        "D3_auroc": d3_auroc,
        "D3_person_present_auroc": d3_auroc_pers,
        "genuine_localized_signal": localized,
    }


def run_split(name, x, y, rec, person_box, gun_box, obj_boxes, sp, centered, out_dir, epochs=EPOCHS, cluster_ci=True):
    tr_idx = np.flatnonzero(sp == "train")
    va_idx = np.flatnonzero(sp == "val")
    te_idx = np.flatnonzero(sp == "test")

    gun_idx, x_d3, x_d3c, x_d4, valid_d3c = make_masked_controls(
        x[te_idx], y[te_idx], person_box[te_idx], gun_box[te_idx], seed=2026
    )

    val_maps, te_maps, d3_maps, d3c_maps, d4_maps = [], [], [], [], []
    seed_logs = []
    t0 = time.time()
    for sd in SEEDS:
        net, torch, dev, tr_mean, tr_std, best_ep, best_v = train_patch_seed(
            x, y, tr_idx, va_idx, person_box, obj_boxes, centered=centered, seed=sd, epochs=epochs
        )
        val_maps.append(score_frames_window_maps(net, torch, x[va_idx], tr_mean, tr_std, centered, STRIDE_TEST, dev))
        te_maps.append(score_frames_window_maps(net, torch, x[te_idx], tr_mean, tr_std, centered, STRIDE_TEST, dev))
        d3_maps.append(score_frames_window_maps(net, torch, x_d3, tr_mean, tr_std, centered, STRIDE_TEST, dev))
        d3c_maps.append(score_frames_window_maps(net, torch, x_d3c, tr_mean, tr_std, centered, STRIDE_TEST, dev))
        d4_maps.append(score_frames_window_maps(net, torch, x_d4, tr_mean, tr_std, centered, STRIDE_TEST, dev))
        seed_logs.append({"seed": sd, "best_epoch": best_ep, "val_auroc_stride16": float(best_v)})
        del net
        if dev == "mps":
            torch.mps.empty_cache()

    # Per-window ensemble mean across the 3 seeds, then max over windows
    m_va = np.mean(val_maps, axis=0)
    m_te = np.mean(te_maps, axis=0)
    m_d3 = np.mean(d3_maps, axis=0)
    m_d3c = np.mean(d3c_maps, axis=0)
    m_d4 = np.mean(d4_maps, axis=0)

    sv = m_va.max(axis=1).astype(np.float64)
    st = m_te.max(axis=1).astype(np.float64)
    argmax_idx = m_te.argmax(axis=1).astype(np.int32)
    s_d3 = m_d3.max(axis=1).astype(np.float64)
    s_d3c = m_d3c.max(axis=1).astype(np.float64)
    s_d4 = m_d4.max(axis=1).astype(np.float64)

    summ = summarize_regime(
        sv, st, argmax_idx, s_d3, s_d3c, s_d4, gun_idx,
        y[va_idx], y[te_idx], rec[te_idx], person_box[te_idx], gun_box[te_idx], cluster_ci=cluster_ci,
    )
    summ["seeds"] = seed_logs
    summ["seconds"] = round(time.time() - t0, 1)

    sf = Path(out_dir) / f"scores_{name}.npz"
    sf.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        sf, sv=sv, st=st, argmax_idx=argmax_idx, s_d3=s_d3, s_d3c=s_d3c, s_d4=s_d4,
        gun_idx=gun_idx, y_va=y[va_idx], y_te=y[te_idx], rec_te=rec[te_idx],
        pbox_te=person_box[te_idx], gbox_te=gun_box[te_idx],
    )
    log(f"  {name}: AUROC={summ['auroc']:.3f} pers={summ['person_present_auroc']:.3f} "
        f"sens90={summ['test_sens_at_val90']:.2f} fpr90={summ['test_fpr_at_val90']:.2f} "
        f"loc={summ['bbox_loc_hit_rate']:.2f} D3-D3c={summ['D3_minus_D3c_drop_pp']:+.1f}pp "
        f"D4={summ['D4_sens']:.2f} ({summ['seconds']}s)")
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args(argv)
    out_dir = Path(a.out)
    t_all = time.time()

    x, y, rec, fidx, sp_v1, pbox, gbox, obj_boxes = load_dataset()
    labels_rec = {r["recording_id"]: r["label"] for r in csv.DictReader(open(SPLIT_CSV, newline=""))}
    pairs = sorted({(e["recording_a"], e["recording_b"]) for e in json.load(open(DUP_JSON))["candidate_examples"]})

    sp_munoz = make_munoz_random_split(y, fidx, seed=2026)

    res = {
        "preregistration": "research/preregistration_uclm_v3.md",
        "resolution": [W, H],
        "patch_size": P,
        "stride_test": STRIDE_TEST,
        "seeds": list(SEEDS),
        "epochs": a.epochs,
        "models": {},
    }

    for mname, centered in (("D_box_centered", True), ("D_box_raw", False)):
        log(f"=== Model: {mname} (centered={centered}) ===")
        mres = {}
        mres["R1_munoz_random"] = run_split(
            f"{mname}_R1_munoz_random", x, y, rec, pbox, gbox, obj_boxes, sp_munoz,
            centered, out_dir, epochs=a.epochs, cluster_ci=False,
        )
        mres["R2_recording_disjoint"] = run_split(
            f"{mname}_R2_recording_disjoint", x, y, rec, pbox, gbox, obj_boxes, sp_v1,
            centered, out_dir, epochs=a.epochs, cluster_ci=True,
        )
        fams = {}
        for fam in ("M_NC", "NM_C", "NM_NC"):
            fs = fold_split(labels_rec, pairs, fam)
            sp_f = np.array([fs[r] for r in rec])
            fams[fam] = run_split(
                f"{mname}_R3_{fam}", x, y, rec, pbox, gbox, obj_boxes, sp_f,
                centered, out_dir, epochs=a.epochs, cluster_ci=True,
            )
        mean_fam_auc = float(np.mean([fams[f]["auroc"] for f in ("M_NC", "NM_C", "NM_NC")]))
        mean_fam_pers = float(np.mean([fams[f]["person_present_auroc"] for f in ("M_NC", "NM_C", "NM_NC")]))
        mres["R3_family_holdout"] = {
            "folds": fams,
            "mean_auroc": mean_fam_auc,
            "mean_person_present_auroc": mean_fam_pers,
            "mean_loc_hit_rate": float(np.mean([fams[f]["bbox_loc_hit_rate"] for f in ("M_NC", "NM_C", "NM_NC")])),
            "mean_D3_minus_D3c_drop_pp": float(np.mean([fams[f]["D3_minus_D3c_drop_pp"] for f in ("M_NC", "NM_C", "NM_NC")])),
        }
        mres["inflation"] = {
            "R1_minus_R2_auroc": mres["R1_munoz_random"]["auroc"] - mres["R2_recording_disjoint"]["auroc"],
            "R1_minus_R3_mean_auroc": mres["R1_munoz_random"]["auroc"] - mean_fam_auc,
            "R1_minus_R3_mean_person_auroc": mres["R1_munoz_random"]["person_present_auroc"] - mean_fam_pers,
        }
        res["models"][mname] = mres

    res["wall_seconds"] = round(time.time() - t_all, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results_v3.json").write_text(json.dumps(res, indent=1))
    log(f"DONE UCLM v3 in {res['wall_seconds']}s")


if __name__ == "__main__":
    main()
