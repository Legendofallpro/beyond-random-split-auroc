#!/usr/bin/env python3
"""THz Liang et al. v6: Full-resolution (880x335) 3-seed ResNet-18 under acquisition-random vs frozen person-disjoint v4.

Uses batched CPU patch unfolding + batched MPS forward passes (verified < 1e-5 vs thz_pretrained_detector.score_image)
and checkpoints every (split, fold, seed) under cache/thz/v6_parts/.
"""
import argparse
import collections
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))

from tools import thz_pretrained_detector as pd3  # noqa: E402
from tools.thz_benchmark import BENIGN, FOLDS, THREAT, cluster_boot, image_label_info, load_records  # noqa: E402
from tools.thz_v4_ensemble import pack, reduce_pack, ensemble_pack, threshold_at_sensitivity  # noqa: E402
from tools.thz_v5_controls import build_acquisition_random_folds  # noqa: E402
from tools.uclm_baseline import auroc  # noqa: E402

SEED_BASES = (2026, 3026, 4026)
EPOCHS = 12
CACHE_PARTS = ROOT / "cache/thz/v6_parts"
OUT_DIR = ROOT / "results/thz_benchmark"
VERSION = "v6-resnet18-1"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def extract_patches_u8(imgs, recs, idx, stride):
    """Extract raw uint8 (96x96) patches inside each image's HUMAN box.
    Matches thz_pretrained_detector.score_image geometry exactly.
    Returns (all_patches_u8 [N, P, P], counts [len(idx)])."""
    import torch
    F = torch.nn.functional
    p = pd3.P
    chunks = []
    counts = []
    for k in idx:
        img = imgs[k]
        ny, nx = (img.shape[0] - p) // stride + 1, (img.shape[1] - p) // stride + 1
        cy = np.repeat(np.arange(ny) * stride + p / 2, nx)
        cx = np.tile(np.arange(nx) * stride + p / 2, ny)
        hx0, hy0, hx1, hy1 = pd3.human_box(recs[k])
        keep = (cx >= hx0) & (cx <= hx1) & (cy >= hy0) & (cy <= hy1)
        if not keep.any():
            keep[:] = True
        x = torch.from_numpy(img[None, None].astype(np.float32))
        cols = F.unfold(x, p, stride=stride)[0].T  # (L, P*P)
        pt = cols[torch.from_numpy(np.flatnonzero(keep))].reshape(-1, p, p).to(torch.uint8)
        chunks.append(pt)
        counts.append(len(pt))
    all_p = torch.cat(chunks, dim=0) if chunks else torch.zeros((0, p, p), dtype=torch.uint8)
    return all_p, counts


def score_patches_resnet(net, torch, all_patches_u8, counts, dev, bs=512):
    """Batched ResNet-18 scoring matching thz_pretrained_detector.score_image (< 1e-5)."""
    net.eval()
    thr_ids = [pd3.LABELS.index(c) for c in THREAT]
    gun_id = pd3.LABELS.index("GA")
    mean_t = torch.tensor(pd3.MEAN, dtype=torch.float32, device=dev)
    std_t = torch.tensor(pd3.STD, dtype=torch.float32, device=dev)
    probs = []
    with torch.no_grad():
        for i in range(0, len(all_patches_u8), bs):
            xb = all_patches_u8[i:i + bs].to(dev, dtype=torch.float32) / 255.0
            tb = (xb[:, None].repeat(1, 3, 1, 1) - mean_t) / std_t
            pr = torch.softmax(net(tb), dim=1).cpu().numpy()
            probs.append(np.stack([1.0 - pr[:, 0], pr[:, thr_ids].sum(1), pr[:, gun_id]], axis=1).astype(np.float32))
    all_p = np.concatenate(probs, axis=0) if probs else np.zeros((0, 3), dtype=np.float32)
    out = []
    pos = 0
    for c in counts:
        out.append(all_p[pos:pos + c])
        pos += c
    return out


def train_fold_fast(imgs, recs, tr_idx, va_idx, va_y_thr, seed, epochs=EPOCHS, va_cache=None):
    """Exact thz_pretrained_detector.train_fold training recipe with batched val scoring."""
    import torch
    dev = pd3.device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = pd3.make_net().to(dev)
    pos = pd3.pos_list(recs, tr_idx)
    bg = pd3.bg_candidates(recs, tr_idx, rng)
    counts = np.bincount([p[3] for p in pos], minlength=len(pd3.LABELS)).astype(np.float32)
    counts[0] = 3 * 4 * len(pos)
    lossf = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(counts.sum() / np.maximum(counts, 1) / len(pd3.LABELS), device=dev)
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    if va_cache is None:
        va_cache = extract_patches_u8(imgs, recs, va_idx, pd3.STRIDE_VAL)
    va_patches, va_counts = va_cache
    mean_t = torch.tensor(pd3.MEAN, dtype=torch.float32, device=dev)
    std_t = torch.tensor(pd3.STD, dtype=torch.float32, device=dev)

    best = (-1.0, None, 0)
    for ep in range(epochs):
        net.train()
        items = [(k, cy + rng.uniform(-pd3.JITTER, pd3.JITTER), cx + rng.uniform(-pd3.JITTER, pd3.JITTER), c)
                 for _ in range(4) for k, cy, cx, c in pos]
        bi = rng.choice(len(bg), size=3 * len(items), replace=len(bg) < 3 * len(items))
        items += [(bg[i][0], bg[i][1], bg[i][2], 0) for i in bi]
        order = rng.permutation(len(items))
        for s in range(0, len(order), 64):
            batch = [items[i] for i in order[s:s + 64]]
            xb = np.stack([pd3.patch(imgs[k], cy, cx) for k, cy, cx, _ in batch])
            if rng.random() < 0.5:
                xb = xb[:, :, ::-1]
            tb = torch.from_numpy(np.ascontiguousarray(xb)).to(dev, dtype=torch.float32) / 255.0
            tb = (tb[:, None].repeat(1, 3, 1, 1) - mean_t) / std_t
            out = net(tb)
            loss = lossf(out, torch.tensor([c for *_, c in batch], device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        wins_v = score_patches_resnet(net, torch, va_patches, va_counts, dev)
        sv = np.array([w[:, 1].max() for w in wins_v], dtype=np.float64)
        v = auroc(sv, va_y_thr)
        if v > best[0]:
            best = (v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}, ep + 1)

    if best[1] is not None:
        net.load_state_dict({k: t.to(dev) for k, t in best[1].items()})
    net.eval()
    return net, torch, dev, best[2], best[0]


def part_path(split_name, fi, si, cache_dir=CACHE_PARTS):
    return Path(cache_dir) / f"{split_name}_fold{fi}_seed{si}.npz"


def run_split(split_name, imgs, recs, info, fold_id, folds_to_run=(0, 1, 2, 3, 4), epochs=EPOCHS, cache_dir=CACHE_PARTS):
    flag = np.array([r["exists_flag"] for r in recs])
    acq_id = np.array([f'{r["model"]}_{r["timestamp"]}' for r in recs])
    anyb = np.array([i["any"] for i in info])
    thr = np.array([i["threat"] for i in info])
    gun = np.array([i["gun"] for i in info])
    ben = np.array([i["benign_only"] for i in info])
    neg = (flag == "N") & ~anyb
    val_subset = thr | ((flag == "P") & ben) | neg
    tasks = {
        "A1_presence": ((flag == "P") & anyb, neg, 0),
        "A2_threat": (thr, ((flag == "P") & ben) | neg, 1),
        "A3_gun": (gun, ((flag == "P") & ben) | neg, 2),
    }

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    seed_logs = []
    N = len(recs)
    ens_scores = np.full((N, 3), np.nan, dtype=np.float64)
    val_red = {}

    for fi in folds_to_run:
        vf = (fi + 1) % 5
        te = np.flatnonzero(fold_id == fi)
        va_all = np.flatnonzero(fold_id == vf)
        va = va_all[val_subset[va_all]]
        tr = np.flatnonzero((fold_id != fi) & (fold_id != vf))

        need_indices = [si for si in range(len(SEED_BASES)) if not part_path(split_name, fi, si, cache_dir).exists()]
        if need_indices:
            va_val_cache = extract_patches_u8(imgs, recs, va, pd3.STRIDE_VAL)
            te_test_cache = extract_patches_u8(imgs, recs, te, pd3.STRIDE_TEST)
            va_test_cache = extract_patches_u8(imgs, recs, va_all, pd3.STRIDE_TEST)
            for si in need_indices:
                seed = SEED_BASES[si] + fi
                t0 = time.time()
                net, torch, dev, best_ep, best_v = train_fold_fast(
                    imgs, recs, tr, va, thr[va].astype(int), seed=seed, epochs=epochs, va_cache=va_val_cache
                )
                t_train = (time.time() - t0) / 60.0
                t1 = time.time()
                te_w = score_patches_resnet(net, torch, *te_test_cache, dev)
                va_w = score_patches_resnet(net, torch, *va_test_cache, dev)
                t_score = (time.time() - t1) / 60.0
                te_off, te_flat = pack(te_w)
                va_off, va_flat = pack(va_w)
                meta = {
                    "version": VERSION, "split": split_name, "fold": fi, "seed_index": si, "seed": seed,
                    "epochs": epochs, "best_epoch": best_ep, "val_A2_auroc": float(best_v),
                    "train_min": t_train, "score_min": t_score,
                }
                pf = part_path(split_name, fi, si, cache_dir)
                tmp = pf.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp, meta=json.dumps(meta),
                    te_idx=te, te_off=te_off, te_flat=te_flat,
                    va_idx=va_all, va_off=va_off, va_flat=va_flat,
                )
                tmp.rename(pf)
                log(f"  {split_name} fold {fi} seed#{si+1} ({seed}): ep={best_ep} valA2={best_v:.3f} train={t_train:.1f}m score={t_score:.1f}m")
                del net
                gc.collect()
                if dev == "mps":
                    torch.mps.empty_cache()

        # Assemble fold from cached 3 seeds
        te_packs, va_packs = [], []
        te_idx0, va_idx0 = None, None
        for si in range(len(SEED_BASES)):
            z = np.load(part_path(split_name, fi, si, cache_dir))
            seed_logs.append(json.loads(str(z["meta"])))
            if te_idx0 is None:
                te_idx0, va_idx0 = z["te_idx"], z["va_idx"]
            te_packs.append((z["te_off"], z["te_flat"]))
            va_packs.append((z["va_off"], z["va_flat"]))
        ens_scores[te_idx0] = reduce_pack(*ensemble_pack(te_packs))
        val_red[fi] = (va_idx0, reduce_pack(*ensemble_pack(va_packs)))

    scored = ~np.isnan(ens_scores[:, 0])
    # Validation thresholds per fold
    th = {}
    for fi in folds_to_run:
        idx_v, sv = val_red[fi]
        vm = val_subset[idx_v]
        th[fi] = {}
        for tname, (pm, _, col) in tasks.items():
            pos_v = sv[vm & pm[idx_v], col]
            th[fi][tname] = threshold_at_sensitivity(pos_v, 0.90)

    out_tasks = {}
    for tname, (pm, nm, col) in tasks.items():
        use = (pm | nm) & scored
        y = pm.astype(int)
        per_fold = []
        al = np.zeros(N, dtype=bool)
        for fi in folds_to_run:
            m = (fold_id == fi) & use
            per_fold.append(auroc(ens_scores[m, col], y[m]))
            al[m] = ens_scores[m, col] >= th[fi][tname]
        s_u, y_u = ens_scores[use, col], y[use]
        t_or = float(np.quantile(s_u[y_u == 1], 0.10)) if (y_u == 1).any() else float("nan")
        al_or = s_u >= t_or
        out_tasks[tname] = {
            "per_fold_auroc": per_fold,
            "mean_fold_auroc": float(np.mean(per_fold)),
            "pooled_auroc": auroc(s_u, y_u),
            "pooled_ci95": list(cluster_boot(s_u, y_u, acq_id[use])),
            "pooled_sens_at_val90": float(al[use & pm].mean()),
            "pooled_fa_at_val90": float(al[use & ~pm].mean()),
            "pooled_oracle_threshold": t_or,
            "pooled_oracle_sens90": float(al_or[y_u == 1].mean()),
            "pooled_oracle_fa90": float(al_or[y_u == 0].mean()),
            "thresholds_90": {str(fi): th[fi][tname] for fi in folds_to_run},
        }

    # Acquisition-level B_gun_acquisition
    vscore = np.full(N, np.nan, dtype=np.float64)
    for fi in folds_to_run:
        idx_v, sv = val_red[fi]
        vscore[idx_v] = sv[:, 2]

    acq_map = collections.OrderedDict()
    for k, r in enumerate(recs):
        aid = acq_id[k]
        acq_map.setdefault(aid, {"ks": [], "r": r, "fold": int(fold_id[k])})
        acq_map[aid]["ks"].append(k)
    as_, ay_, af_, aids, avs = [], [], [], [], []
    val_by_fold = {fi: [] for fi in folds_to_run}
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
        if lbl is not None and v["fold"] in folds_to_run and not np.isnan(ens_scores[v["ks"], 2]).any():
            sc_acq = float(np.max(ens_scores[v["ks"], 2]))
            as_.append(sc_acq)
            ay_.append(lbl)
            af_.append(v["fold"])
            aids.append(aid)
        if lbl == 1 and v["fold"] in [(fi + 1) % 5 for fi in folds_to_run]:
            # Map back to folds whose val fold == v["fold"]
            for fi in folds_to_run:
                if (fi + 1) % 5 == v["fold"] and not np.isnan(vscore[v["ks"]]).any():
                    val_by_fold[fi].append(float(np.max(vscore[v["ks"]])))

    as_, ay_, af_, aids = np.array(as_), np.array(ay_), np.array(af_), np.array(aids)
    pf_b = [auroc(as_[af_ == fi], ay_[af_ == fi]) for fi in folds_to_run]
    th_b = {fi: threshold_at_sensitivity(val_by_fold[fi], 0.90) for fi in folds_to_run}
    al_b = np.array([as_[i] >= th_b[int(af_[i])] for i in range(len(as_))], dtype=bool)
    tb_or = float(np.quantile(as_[ay_ == 1], 0.10)) if (ay_ == 1).any() else float("nan")
    al_b_or = as_ >= tb_or
    out_tasks["B_gun_acquisition"] = {
        "n_pos": int((ay_ == 1).sum()),
        "n_neg": int((ay_ == 0).sum()),
        "per_fold_auroc": pf_b,
        "mean_fold_auroc": float(np.mean(pf_b)),
        "pooled_auroc": auroc(as_, ay_),
        "pooled_ci95": list(cluster_boot(as_, ay_, aids)),
        "pooled_sens_at_val90": float(al_b[ay_ == 1].mean()),
        "pooled_fa_at_val90": float(al_b[ay_ == 0].mean()),
        "pooled_oracle_sens90": float(al_b_or[ay_ == 1].mean()),
        "pooled_oracle_fa90": float(al_b_or[ay_ == 0].mean()),
        "thresholds_90": {str(fi): th_b[fi] for fi in folds_to_run},
    }
    return {"tasks": out_tasks, "seed_logs": seed_logs}, ens_scores


def extract_v4_reference(v4_json=OUT_DIR / "results_v4_ensemble.json"):
    v4 = json.loads(Path(v4_json).read_text())
    ens = v4["models"]["ensemble"]
    ref = {}
    for t in ("A1_presence", "A2_threat", "A3_gun"):
        td = ens["image_tasks"][t]
        ref[t] = {
            "per_fold_auroc": td["per_fold_auroc"],
            "mean_fold_auroc": td["mean_fold_auroc"],
            "pooled_auroc": td["pooled_auroc"],
            "pooled_ci95": td["pooled_ci95"],
            "pooled_sens_at_val90": td["pooled_test_sensitivity"],
            "pooled_fa_at_val90": td["false_alarm_all_negatives_pooled"],
        }
    qb = ens["Q3_acquisition_gun"]
    ref["B_gun_acquisition"] = {
        "per_fold_auroc": qb["per_fold_auroc"],
        "mean_fold_auroc": qb["mean_fold_auroc"],
        "pooled_auroc": qb["pooled_auroc"],
        "pooled_ci95": qb["pooled_ci95"],
        "pooled_sens_at_val90": qb["pooled_test_sensitivity"],
        "pooled_fa_at_val90": qb["false_alarm_all_negatives_pooled"],
    }
    return ref


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--skip-pd-fold0", action="store_true")
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args(argv)

    t_all = time.time()
    recs, _, _ = load_records()
    info = [image_label_info(r) for r in recs]
    imgs = pd3.load_full(recs)
    model = np.array([r["model"] for r in recs])
    fold_person = np.array([[i for i, tp in enumerate(FOLDS) if m in tp][0] for m in model], dtype=int)
    fold_acq_rand = build_acquisition_random_folds(recs, info, seed=2026, n_folds=5)

    log("THz v6: running 5-fold ResNet-18 under acquisition_random split")
    ar_res, ar_scores = run_split("acquisition_random", imgs, recs, info, fold_acq_rand, folds_to_run=(0, 1, 2, 3, 4), epochs=a.epochs)

    pd_fold0 = None
    if not a.skip_pd_fold0:
        log("THz v6: running fold-0 ResNet-18 person_disjoint parity check against frozen v4")
        pd_fold0_res, _ = run_split("person_disjoint_parity", imgs, recs, info, fold_person, folds_to_run=(0,), epochs=a.epochs)
        pd_fold0 = {t: pd_fold0_res["tasks"][t]["per_fold_auroc"][0] for t in ("A1_presence", "A2_threat", "A3_gun", "B_gun_acquisition")}

    v4_ref = extract_v4_reference()
    inflation = {}
    for t in ("A1_presence", "A2_threat", "A3_gun", "B_gun_acquisition"):
        ar_t = ar_res["tasks"][t]
        pd_t = v4_ref[t]
        inflation[t] = {
            "person_disjoint_v4_mean_fold": pd_t["mean_fold_auroc"],
            "acquisition_random_v6_mean_fold": ar_t["mean_fold_auroc"],
            "inflation_mean_fold": ar_t["mean_fold_auroc"] - pd_t["mean_fold_auroc"],
            "person_disjoint_v4_pooled": pd_t["pooled_auroc"],
            "acquisition_random_v6_pooled": ar_t["pooled_auroc"],
            "inflation_pooled": ar_t["pooled_auroc"] - pd_t["pooled_auroc"],
        }

    out = {
        "preregistration": "research/preregistration_thz_liang_v6.md",
        "method": "v6 3-seed ResNet-18 full-resolution (880x335) acquisition_random vs frozen v4 person_disjoint",
        "seeds": list(SEED_BASES),
        "epochs": a.epochs,
        "acquisition_random": ar_res,
        "person_disjoint_v4_reference": v4_ref,
        "person_disjoint_fold0_parity": pd_fold0,
        "subject_leakage_inflation": inflation,
        "wall_seconds": round(time.time() - t_all, 1),
    }
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results_v6_resnet_split.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(out_dir / "scores_v6_resnet_split.npz", ar_scores=ar_scores, fold_acq_rand=fold_acq_rand)
    log(f"DONE THz v6 in {out['wall_seconds']}s; A3_gun inflation(mean)={inflation['A3_gun']['inflation_mean_fold']:+.3f}")


if __name__ == "__main__":
    main()
