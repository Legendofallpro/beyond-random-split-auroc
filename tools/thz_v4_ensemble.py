#!/usr/bin/env python3
"""v4: three-seed ensemble of the v3 pretrained ResNet18 patch detector, acquisition-level gun task and
false-alarm curve on the Liang THz dataset (research/preregistration_thz_liang_v4.md).
Cite: Liang, Xue, Li, arXiv:2105.03677.

The v3 recipe is reused unchanged from tools/thz_pretrained_detector.py (training, window scoring, controls).
Only per-window softmax summaries are stored (never pixels, never weights): for every window the three
quantities that v3 maxes over, (1 - P(background), sum of P(threat classes), P(GA)). All three are linear in the
softmax output, so the per-window mean of the three nets' softmax equals the per-window mean of these columns.

Env vars (smoke tests): THZ_EPOCHS (default 12), THZ_FOLDS (default "0,1,2,3,4"), THZ_SEEDS (default 3).
Any non-default setting writes only to smoke paths (results_smoke_*.json, cache/thz_v4/parts_smoke/).
"""
import collections
import gc
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    from . import thz_pretrained_detector as d
    from .thz_benchmark import BENIGN, FOLDS, THREAT, cluster_boot, image_label_info, load_records
    from .uclm_baseline import auroc
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import thz_pretrained_detector as d
    from thz_benchmark import BENIGN, FOLDS, THREAT, cluster_boot, image_label_info, load_records
    from uclm_baseline import auroc

DEFAULT_EPOCHS, DEFAULT_FOLDS, DEFAULT_SEEDS = 12, (0, 1, 2, 3, 4), 3
SEED_BASES = (2026, 3026, 4026)            # seed for fold f = base + f
SENS_LEVELS = (0.80, 0.85, 0.90, 0.95)
TASK_NAMES = ("A1_presence", "A2_threat", "A3_gun")
OUT = Path("results/thz_benchmark")
CACHE = Path("cache/thz_v4")
PART_VERSION = 1
FAR_BAR = 0.20


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- configuration / paths
def config_from_env(env):
    epochs = int(env.get("THZ_EPOCHS", DEFAULT_EPOCHS))
    folds = tuple(int(x) for x in str(env.get("THZ_FOLDS", ",".join(map(str, DEFAULT_FOLDS)))).split(",") if x.strip() != "")
    n_seeds = int(env.get("THZ_SEEDS", DEFAULT_SEEDS))
    if not folds or any(f not in range(len(FOLDS)) for f in folds) or len(set(folds)) != len(folds):
        raise ValueError(f"bad THZ_FOLDS {folds}")
    if not 1 <= n_seeds <= len(SEED_BASES):
        raise ValueError(f"THZ_SEEDS must be 1..{len(SEED_BASES)}")
    smoke = epochs != DEFAULT_EPOCHS or folds != DEFAULT_FOLDS or n_seeds != DEFAULT_SEEDS
    return {"epochs": epochs, "folds": folds, "n_seeds": n_seeds, "smoke": smoke}


def output_paths(cfg):
    if cfg["smoke"]:
        return {"results": OUT / "results_smoke_v4_ensemble.json", "scores": OUT / "smoke_v4_image_scores.jsonl",
                "parts": CACHE / "parts_smoke"}
    return {"results": OUT / "results_v4_ensemble.json", "scores": OUT / "v4_image_scores.jsonl", "parts": CACHE / "parts"}


def seeds_for(fold, n_seeds):
    return [b + fold for b in SEED_BASES[:n_seeds]]


# ---------------------------------------------------------------- per-window scoring (wrapper around v3's score_image)
def window_probs(net, torch, img, r, stride, dev):
    """Per-window (1-P(bg), sum P(threat), P(GA)) for windows centred inside the HUMAN box; same windows and
    arithmetic as d.score_image, but without the max. Shape (n_windows, 3), float32."""
    F = torch.nn.functional
    x = torch.tensor(img, dtype=torch.float32, device=dev)[None, None] / 255.0
    cols = F.unfold(x, d.P, stride=stride)[0].T
    ny, nx = (img.shape[0] - d.P) // stride + 1, (img.shape[1] - d.P) // stride + 1
    cy = np.repeat(np.arange(ny) * stride + d.P / 2, nx); cx = np.tile(np.arange(nx) * stride + d.P / 2, ny)
    hx0, hy0, hx1, hy1 = d.human_box(r)
    keep = (cx >= hx0) & (cx <= hx1) & (cy >= hy0) & (cy <= hy1)
    if not keep.any():
        keep[:] = True
    t = cols[torch.tensor(np.flatnonzero(keep), device=dev)].reshape(-1, 1, d.P, d.P).repeat(1, 3, 1, 1)
    t = (t - torch.tensor(d.MEAN, device=dev)) / torch.tensor(d.STD, device=dev)
    with torch.no_grad():
        pr = torch.cat([torch.softmax(net(t[i:i + 512]), 1) for i in range(0, len(t), 512)]).cpu().numpy()
    thr_ids = [d.LABELS.index(c) for c in THREAT]
    return np.stack([1 - pr[:, 0], pr[:, thr_ids].sum(1), pr[:, d.LABELS.index("GA")]], 1).astype(np.float32)


def pack(arrs):
    """list of (n_i, 3) arrays -> (offsets int64 (len+1), flat (sum n_i, 3) float32)."""
    off = np.zeros(len(arrs) + 1, np.int64)
    for i, a in enumerate(arrs):
        off[i + 1] = off[i] + len(a)
    flat = np.concatenate(arrs).astype(np.float32) if len(arrs) else np.zeros((0, 3), np.float32)
    return off, flat


def reduce_pack(off, flat):
    """Image scores (n_images, 3) = max over windows of each column (v3's image-score reductions)."""
    if len(off) <= 1:
        return np.zeros((0, 3), np.float32)
    return np.stack([flat[off[i]:off[i + 1]].max(0) for i in range(len(off) - 1)])


def ensemble_pack(packs):
    """Per-WINDOW mean of the nets' outputs (the max over windows is taken afterwards, by reduce_pack)."""
    off = packs[0][0]
    for o, _ in packs[1:]:
        if not np.array_equal(o, off):
            raise ValueError("window layouts differ between seeds")
    return off, np.mean([f for _, f in packs], axis=0, dtype=np.float32)


# ---------------------------------------------------------------- thresholds, operating points
def threshold_at_sensitivity(pos_scores, sens=0.90):
    """Score threshold giving `sens` sensitivity on the given (validation) positives: the (1-sens) quantile."""
    pos_scores = np.asarray(pos_scores, float)
    if len(pos_scores) == 0:
        return float("nan")
    return float(np.quantile(pos_scores, round(1.0 - sens, 10)))


def far_curve(scores, pos, neg, fold_of_item, val_pos_by_fold, levels=SENS_LEVELS):
    """Descriptive operating curve. For each validation sensitivity level, fold-wise thresholds are set on that
    fold's validation positives; test sensitivity and false-alarm rate are pooled over the items given.
    scores/pos/neg/fold_of_item are aligned arrays over test items."""
    scores = np.asarray(scores, float); fold_of_item = np.asarray(fold_of_item)
    out = {}
    for s in levels:
        th = {f: threshold_at_sensitivity(v, s) for f, v in val_pos_by_fold.items()}
        thr_item = np.array([th.get(f, np.nan) for f in fold_of_item], float)
        alarm = scores >= thr_item
        per_fold = []
        for f in sorted(th):
            m = fold_of_item == f
            per_fold.append({"fold": int(f), "threshold": th[f],
                             "test_sensitivity": float(alarm[m & pos].mean()) if (m & pos).any() else float("nan"),
                             "false_alarm_rate": float(alarm[m & neg].mean()) if (m & neg).any() else float("nan")})
        out[f"{s:.2f}"] = {"per_fold": per_fold,
                           "pooled_test_sensitivity": float(alarm[pos].mean()) if pos.any() else float("nan"),
                           "pooled_false_alarm_rate": float(alarm[neg].mean()) if neg.any() else float("nan"),
                           "n_pos": int(pos.sum()), "n_neg": int(neg.sum())}
    return out


def safe_ci(s, y, groups):
    s, y, groups = np.asarray(s), np.asarray(y), np.asarray(groups)
    try:
        return cluster_boot(s, y, groups)
    except (IndexError, ValueError):
        return [float("nan"), float("nan")]


# ---------------------------------------------------------------- acquisition level
def acquisition_table(recs):
    """acquisition = (model code, timestamp). Gun task labels (plan v4):
    positive = P acquisition whose item list contains GA;
    negative = P acquisition with benign items only (set name = sorted benign items joined by '+'),
               or N acquisition (set name 'none') with no annotated object in any of its images;
    anything else is not used. Returns {acq_id: {"views": [record indices], "model", "label", "set"}}."""
    acq = collections.OrderedDict()
    for k, r in enumerate(recs):
        acq.setdefault(f'{r["model"]}_{r["timestamp"]}', []).append(k)
    out = {}
    for aid, ks in acq.items():
        r = recs[ks[0]]; items = sorted({i["item"] for i in r["items"]}); label, name = None, None
        if r["exists_flag"] == "P" and "GA" in items:
            label, name = 1, "gun"
        elif r["exists_flag"] == "P" and items and all(i in BENIGN for i in items):
            label, name = 0, "+".join(items)
        elif r["exists_flag"] == "N" and not any(image_label_info(recs[k])["any"] for k in ks):
            label, name = 0, "none"
        out[aid] = {"views": ks, "model": r["model"], "label": label, "set": name}
    return out


def acquisition_scores(acqs, img_scores, col=2):
    """Acquisition score = max over the available views of the image score in column `col`.
    img_scores is an (n_records,) or (n_records, 3) array."""
    a = np.asarray(img_scores, float)
    a = a[:, col] if a.ndim == 2 else a
    return {aid: float(np.max(a[v["views"]])) for aid, v in acqs.items()}


# ---------------------------------------------------------------- v3 image manipulations (controls)
def apply_s1(img_k, img_j, boxes):
    im = img_k.copy()
    for x0, y0, x1, y1 in boxes:
        im[max(y0 - 4, 0):y1 + 4, max(x0 - 4, 0):x1 + 4] = img_j[max(y0 - 4, 0):y1 + 4, max(x0 - 4, 0):x1 + 4]
    return im


def apply_s2(img, boxes, ctrl):
    med = np.median(img); io, ic = img.copy(), img.copy()
    for (x0, y0, x1, y1), (c0, d0, c1, d1) in zip(boxes, ctrl):
        io[max(y0 - 4, 0):y1 + 4, max(x0 - 4, 0):x1 + 4] = med; ic[d0:d1, c0:c1] = med
    return io, ic


def control_specs(recs, partner, stem_index, model, flag, anyb):
    """Per fold: S1 pairs [(k, j, boxes)], S2 items [(k, boxes, ctrl)]. Control boxes are drawn from one
    default_rng(2026) stream in the same order as v3's main(), so they match v3's draws exactly."""
    rng = np.random.default_rng(2026); specs = []
    for tp in FOLDS:
        te = np.flatnonzero(np.isin(model, tp)); s1, s2 = [], []
        for k in [k for k in te if anyb[k] and flag[k] == "P"]:
            r = recs[k]; boxes = [(int(a), int(b), int(c), int(e)) for a, b, c, e in d.obj_boxes(r)]
            key = (r["model"], r["timestamp"])
            if key in partner and (j := stem_index.get((*partner[key], r["view"]))) is not None:
                s1.append((k, j, boxes))
            ctrl = d.control_boxes(r, boxes, rng)
            if ctrl is not None:
                s2.append((k, boxes, ctrl))
        specs.append({"s1": s1, "s2": s2})
    return specs


# ---------------------------------------------------------------- per-(fold, seed) part
def part_path(parts_dir, fold, seed_index):
    return Path(parts_dir) / f"fold{fold}_seed{seed_index}.npz"


def save_part(path, meta, sets):
    """sets: {name: (idx array, [per-image window arrays])} -> one npz (atomic)."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    arrs = {"meta": np.array(json.dumps(meta))}
    for name, (idx, wins) in sets.items():
        off, flat = pack(list(wins))
        arrs[f"{name}_idx"], arrs[f"{name}_off"], arrs[f"{name}_p"] = np.asarray(idx, np.int64), off, flat
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrs)
    os.replace(tmp, path)


def load_part(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    names = sorted({k[:-4] for k in z.files if k.endswith("_idx")})
    return meta, {n: (z[f"{n}_idx"], z[f"{n}_off"], z[f"{n}_p"]) for n in names}


def part_valid(path, epochs, seed):
    try:
        meta, _ = load_part(path)
    except Exception:
        return False
    return meta.get("version") == PART_VERSION and meta.get("epochs") == epochs and meta.get("seed") == seed


def score_set(net, torch, dev, imgs, recs, idx, stride=d.STRIDE_TEST, label=""):
    net.eval(); out = []; t0 = time.time()
    for n, k in enumerate(idx):
        out.append(window_probs(net, torch, imgs[k], recs[k], stride, dev))
        if (n + 1) % 200 == 0:
            log(f"    {label}: scored {n + 1}/{len(idx)} images ({time.time() - t0:.0f}s)")
    return out


def run_fold_seed(C, fi, si, seed, epochs, path):
    """Train one net (v3 recipe), score everything needed, save scores (not weights)."""
    test_people = FOLDS[fi]; val_people = FOLDS[(fi + 1) % len(FOLDS)]
    te = np.flatnonzero(np.isin(C.model, test_people))
    va_all = np.flatnonzero(np.isin(C.model, val_people))                     # all images of the validation people
    va = va_all[C.val_subset[va_all]]                                        # v3's validation set (thr | P&benign | N-empty)
    tr = np.flatnonzero(~np.isin(C.model, test_people + val_people))
    log(f"fold {fi} seed#{si + 1} (seed {seed}): training on {len(tr)} images, validating on {len(va)}")
    t0 = time.time()
    net, torch, dev, ep, vauc = d.train_fold(C.imgs, C.recs, tr, va, C.thr[va].astype(int), seed=seed)
    t_train = time.time() - t0; t1 = time.time()
    log(f"fold {fi} seed#{si + 1}: best epoch {ep} val A2 AUROC {vauc:.3f}; train {t_train / 60:.1f} min; scoring")
    sets = {"te": (te, score_set(net, torch, dev, C.imgs, C.recs, te, label="test")),
            "va": (va_all, score_set(net, torch, dev, C.imgs, C.recs, va_all, label="val"))}
    spec = C.specs[fi]
    sets["s1"] = (np.array([k for k, _, _ in spec["s1"]], np.int64),
                  [window_probs(net, torch, apply_s1(C.imgs[k], C.imgs[j], boxes), C.recs[k], d.STRIDE_TEST, dev)
                   for k, j, boxes in spec["s1"]])
    log(f"    S1 scored {len(spec['s1'])} images")
    o_w, c_w = [], []
    for k, boxes, ctrl in spec["s2"]:
        io, ic = apply_s2(C.imgs[k], boxes, ctrl)
        o_w.append(window_probs(net, torch, io, C.recs[k], d.STRIDE_TEST, dev)); c_w.append(window_probs(net, torch, ic, C.recs[k], d.STRIDE_TEST, dev))
    s2_idx = np.array([k for k, _, _ in spec["s2"]], np.int64)
    sets["s2o"], sets["s2c"] = (s2_idx, o_w), (s2_idx, c_w)
    log(f"    S2 scored {len(spec['s2'])} images")
    meta = {"version": PART_VERSION, "fold": fi, "seed_index": si, "seed": seed, "epochs": epochs, "best_epoch": ep,
            "val_A2_auroc": float(vauc), "train_min": t_train / 60, "score_min": (time.time() - t1) / 60}
    save_part(path, meta, sets)
    log(f"fold {fi} seed#{si + 1}: saved {path} (scoring {(time.time() - t1) / 60:.1f} min)")
    del net, sets, o_w, c_w
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()


# ---------------------------------------------------------------- context
def build_context(recs, partner):
    info = [image_label_info(r) for r in recs]
    model = np.array([r["model"] for r in recs]); flag = np.array([r["exists_flag"] for r in recs])
    acq_id = np.array([f'{r["model"]}_{r["timestamp"]}' for r in recs])
    anyb = np.array([i["any"] for i in info]); thr = np.array([i["threat"] for i in info])
    gun = np.array([i["gun"] for i in info]); ben = np.array([i["benign_only"] for i in info])
    neg = (flag == "N") & ~anyb
    tasks = {"A1_presence": ((flag == "P") & anyb, neg, 0), "A2_threat": (thr, ((flag == "P") & ben) | neg, 1),
             "A3_gun": (gun, ((flag == "P") & ben) | neg, 2)}
    stem_index = {(r["model"], r["timestamp"], r["view"]): k for k, r in enumerate(recs)}
    C = SimpleNamespace(recs=recs, info=info, model=model, flag=flag, acq_id=acq_id, anyb=anyb, thr=thr, gun=gun, ben=ben,
                        neg=neg, tasks=tasks, stem_index=stem_index, val_subset=thr | ((flag == "P") & ben) | neg, imgs=None)
    C.specs = control_specs(recs, partner, stem_index, model, flag, anyb)
    C.person_fold = {p: i for i, tp in enumerate(FOLDS) for p in tp}
    return C


# ---------------------------------------------------------------- analysis
def model_names(n_seeds):
    return [f"seed_{i + 1}" for i in range(n_seeds)] + ["ensemble"]


def assemble(C, parts, folds, n_seeds):
    """parts[(fold, seed_index)] -> {set: (idx, off, flat)}. Returns per-model image scores and per-fold validation scores."""
    N = len(C.recs); names = model_names(n_seeds)
    sc = {m: np.full((N, 3), np.nan) for m in names}
    ctl = {k: np.full((N, 3), np.nan) for k in ("s1", "s2o", "s2c")}               # ensemble only
    val = {m: {} for m in names}
    for fi in folds:
        for setname in ("te", "va", "s1", "s2o", "s2c"):
            packs = [parts[(fi, si)][setname] for si in range(n_seeds)]
            idx = packs[0][0]
            for p in packs[1:]:
                if not np.array_equal(p[0], idx):
                    raise ValueError(f"fold {fi} set {setname}: image indices differ between seeds")
            per = {f"seed_{si + 1}": (packs[si][1], packs[si][2]) for si in range(n_seeds)}
            per["ensemble"] = ensemble_pack([(packs[si][1], packs[si][2]) for si in range(n_seeds)])
            for m in names:
                red = reduce_pack(*per[m])
                if setname == "te":
                    sc[m][idx] = red
                elif setname == "va":
                    val[m][fi] = (idx, red)
                elif m == "ensemble":
                    ctl[setname][idx] = red
    return sc, ctl, val


def thresholds_for(C, val_m, folds):
    """th[fi][task] = 10% quantile of the model's validation positives (stride 16), v3's definition."""
    th = {}
    for fi in folds:
        idx, s = val_m[fi]; vm = C.val_subset[idx]; th[fi] = {}
        for t, (pm, nm, col) in C.tasks.items():
            pos = s[vm & pm[idx], col]
            th[fi][t] = threshold_at_sensitivity(pos, 0.90)
    return th


def task_block(C, scores, th, t, folds, scored):
    pm, nm, col = C.tasks[t]; use = (pm | nm) & scored; y = pm.astype(int)
    per_fold, sens, far_fold = [], [], {}
    far = collections.defaultdict(list)
    for fi in folds:
        m = np.isin(C.model, FOLDS[fi]) & use; thv = th[fi][t]
        per_fold.append(auroc(scores[m, col], y[m]))
        sens.append(float((scores[m & pm, col] >= thv).mean()) if (m & pm).any() else float("nan"))
        alarms = scores[m & ~pm, col] >= thv
        far_fold[fi] = float(alarms.mean()) if len(alarms) else float("nan")
        for k in np.flatnonzero(m & ~pm):
            far["+".join(C.info[k]["classes"]) or "none"].append(bool(scores[k, col] >= thv))
    allfa = [a for v in far.values() for a in v]
    allsens = [bool(scores[k, col] >= th[[f for f in folds if C.model[k] in FOLDS[f]][0]][t]) for k in np.flatnonzero(use & pm)]
    by_type = {k: {"n": len(v), "rate": float(np.mean(v))} for k, v in sorted(far.items())}
    return {"per_fold_auroc": per_fold, "mean_fold_auroc": float(np.nanmean(per_fold)),
            "pooled_auroc": auroc(scores[use, col], y[use]), "pooled_ci95": safe_ci(scores[use, col], y[use], C.acq_id[use]),
            "test_sensitivity_at_val_threshold": sens, "pooled_test_sensitivity": float(np.mean(allsens)) if allsens else float("nan"),
            "false_alarm_by_negative_type": by_type, "false_alarm_all_negatives_pooled": float(np.mean(allfa)) if allfa else float("nan"),
            "false_alarm_all_negatives_per_fold": far_fold,
            "all_negative_types_far_le_0.20": bool(all(v["rate"] <= FAR_BAR for v in by_type.values())) if by_type else None,
            "per_person_auroc": {p: auroc(scores[use & (C.model == p), col], y[use & (C.model == p)]) for p in np.unique(C.model[scored])}}


def controls_block(C, scores, ctl, th, t, folds, scored):
    """S1/S2 for the ensemble, same formulas as v3's main()."""
    pm, nm, col = C.tasks[t]; use = (pm | nm) & scored; y = pm.astype(int)
    s1, s2o, s2c = ctl["s1"], ctl["s2o"], ctl["s2c"]
    fold_of = lambda k: C.person_fold[C.model[k]]
    s1v = np.where(np.isnan(s1[:, col]), scores[:, col], s1[:, col])
    m1 = use & (~np.isnan(s1[:, col]) | ~pm)
    ok = pm & ~np.isnan(s2o[:, col]) & scored
    s2 = None
    if ok.any():
        thk = np.array([th[fold_of(k)][t] for k in np.flatnonzero(ok)])
        s2 = {"n": int(ok.sum()), "unmasked": float((scores[ok, col] >= thk).mean()),
              "object_fill": float((s2o[ok, col] >= thk).mean()), "control_fill": float((s2c[ok, col] >= thk).mean())}
    return {"S1_substituted_pooled_auroc": auroc(s1v[m1], y[m1]), "S2": s2}


def acquisition_block(C, acqs, img_scores, val_m, folds):
    """Q3 + acquisition-level Q4 for one model. Validation acquisitions are scored from the model's validation image
    scores (all images of the validation people)."""
    vscore = np.full(len(C.recs), np.nan)
    for fi in folds:
        idx, s = val_m[fi]; vscore[idx] = s[:, 2]
    test_s = acquisition_scores(acqs, img_scores)
    val_s = acquisition_scores(acqs, vscore)
    ids = [a for a, v in acqs.items() if v["label"] is not None and C.person_fold[v["model"]] in folds and not np.isnan(test_s[a])]
    s = np.array([test_s[a] for a in ids]); y = np.array([acqs[a]["label"] for a in ids]); f = np.array([C.person_fold[acqs[a]["model"]] for a in ids])
    sets = np.array([acqs[a]["set"] for a in ids])
    val_pos = {}
    for fi in folds:
        vp = FOLDS[(fi + 1) % len(FOLDS)]
        vids = [a for a, v in acqs.items() if v["label"] == 1 and v["model"] in vp and not np.isnan(val_s[a])]
        val_pos[fi] = np.array([val_s[a] for a in vids])
    th = {fi: threshold_at_sensitivity(val_pos[fi], 0.90) for fi in folds}
    alarm = s >= np.array([th[x] for x in f])
    per_fold = [auroc(s[f == fi], y[f == fi]) for fi in folds]
    far = {k: {"n": int((sets == k).sum()), "rate": float(alarm[sets == k].mean())} for k in sorted(set(sets[y == 0]))}
    return {"n_acquisitions": int(len(ids)), "n_gun_positive": int(y.sum()), "n_negative": int((y == 0).sum()),
            "per_fold_auroc": per_fold, "mean_fold_auroc": float(np.nanmean(per_fold)), "pooled_auroc": auroc(s, y),
            "pooled_ci95": safe_ci(s, y, np.array(ids)),
            "thresholds_90": {str(fi): th[fi] for fi in folds},
            "test_sensitivity_per_fold": [float(alarm[(f == fi) & (y == 1)].mean()) if ((f == fi) & (y == 1)).any() else float("nan") for fi in folds],
            "pooled_test_sensitivity": float(alarm[y == 1].mean()) if (y == 1).any() else float("nan"),
            "false_alarm_all_negatives_pooled": float(alarm[y == 0].mean()) if (y == 0).any() else float("nan"),
            "false_alarm_by_benign_item_set": far,
            "all_benign_sets_far_le_0.20": bool(all(v["rate"] <= FAR_BAR for v in far.values())) if far else None,
            "q4_curve": far_curve(s, y == 1, y == 0, f, val_pos)}


def seed_variance(blocks, n_seeds, folds):
    """blocks[model][task] from task_block. SD across seeds (ddof=1) of each fold's AUROC; range of pooled FARs."""
    names = [f"seed_{i + 1}" for i in range(n_seeds)]
    if n_seeds < 2:
        return None
    out = {}
    for t in TASK_NAMES:
        a = np.array([blocks[m][t]["per_fold_auroc"] for m in names], float)         # seeds x folds
        sd = np.nanstd(a, axis=0, ddof=1); mean_sd = float(np.nanmean(sd))
        fars = np.array([blocks[m][t]["false_alarm_all_negatives_pooled"] for m in names], float)
        types = sorted({k for m in names for k in blocks[m][t]["false_alarm_by_negative_type"]})
        out[t] = {"per_fold_sd": [float(x) for x in sd], "mean_over_folds_sd": mean_sd, "material_sd_ge_0.02": bool(mean_sd >= 0.02),
                  "two_sd_flag_threshold": 2 * mean_sd,
                  "pooled_false_alarm_per_seed": [float(x) for x in fars], "pooled_false_alarm_range": [float(fars.min()), float(fars.max())],
                  "false_alarm_range_by_negative_type": {k: [float(min(blocks[m][t]["false_alarm_by_negative_type"][k]["rate"] for m in names if k in blocks[m][t]["false_alarm_by_negative_type"])),
                                                              float(max(blocks[m][t]["false_alarm_by_negative_type"][k]["rate"] for m in names if k in blocks[m][t]["false_alarm_by_negative_type"]))]
                                                         for k in types}}
    return out


def ensemble_rule(blocks, n_seeds, folds):
    """Q2: gun task, false alarms over all non-gun negatives at the validation 90% threshold; ensemble vs mean of single seeds."""
    names = [f"seed_{i + 1}" for i in range(n_seeds)]; t = "A3_gun"
    pf_e = [blocks["ensemble"][t]["false_alarm_all_negatives_per_fold"][fi] for fi in folds]
    pf_s = [float(np.mean([blocks[m][t]["false_alarm_all_negatives_per_fold"][fi] for m in names])) for fi in folds]
    pool_e = blocks["ensemble"][t]["false_alarm_all_negatives_pooled"]
    pool_s = float(np.mean([blocks[m][t]["false_alarm_all_negatives_pooled"] for m in names]))
    fell = [bool(e < s) for e, s in zip(pf_e, pf_s)]
    red_pp = 100 * (pool_s - pool_e)
    return {"ensemble_per_fold": pf_e, "single_seed_mean_per_fold": pf_s, "ensemble_pooled": pool_e, "single_seed_mean_pooled": pool_s,
            "pooled_reduction_pp": red_pp, "folds_where_ensemble_lower": int(sum(fell)), "n_folds": len(folds), "per_fold_lower": fell,
            "ensemble_helps": bool(red_pp >= 5.0 and sum(fell) >= 4) if len(folds) == len(FOLDS) else None,
            "note": "rule needs all 5 folds; null when fewer folds were run" if len(folds) != len(FOLDS) else None}


def write_scores_jsonl(path, C, sc, names, folds):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pos = {t: C.tasks[t][0] for t in TASK_NAMES}; neg = {t: C.tasks[t][1] for t in TASK_NAMES}
    n = 0
    with open(path, "w") as f:
        for k, r in enumerate(C.recs):
            if C.person_fold[r["model"]] not in folds:
                continue
            row = {"stem": r["stem"], "model": r["model"], "timestamp": r["timestamp"], "view": r["view"], "acquisition": C.acq_id[k],
                   "fold": C.person_fold[r["model"]], "exists_flag": r["exists_flag"], "classes": C.info[k]["classes"],
                   "labels": {t: (1 if pos[t][k] else 0 if neg[t][k] else None) for t in TASK_NAMES},
                   "scores": {m: [float(x) for x in sc[m][k]] for m in names}, "score_columns": ["presence", "threat", "gun"]}
            f.write(json.dumps(row) + "\n"); n += 1
    return n


# ---------------------------------------------------------------- main
def main(env=None):
    cfg = config_from_env(os.environ if env is None else env)
    paths = output_paths(cfg); folds, n_seeds, epochs = list(cfg["folds"]), cfg["n_seeds"], cfg["epochs"]
    if d.EPOCHS != epochs:
        raise RuntimeError("THZ_EPOCHS mismatch with tools/thz_pretrained_detector.EPOCHS")
    log(f"config {cfg}; outputs {({k: str(v) for k, v in paths.items()})}")
    t_start = time.time()
    recs, partner, bad = load_records()
    C = build_context(recs, partner)
    C.imgs = d.load_full(recs)
    log(f"loaded {len(recs)} images")
    for fi in folds:
        for si, seed in enumerate(seeds_for(fi, n_seeds)):
            p = part_path(paths["parts"], fi, si)
            if part_valid(p, epochs, seed):
                log(f"fold {fi} seed#{si + 1} (seed {seed}): part exists, skipping")
                continue
            run_fold_seed(C, fi, si, seed, epochs, p)
    C.imgs = None
    gc.collect()
    parts = {(fi, si): load_part(part_path(paths["parts"], fi, si)) for fi in folds for si in range(n_seeds)}
    metas = {k: v[0] for k, v in parts.items()}; parts = {k: v[1] for k, v in parts.items()}
    sc, ctl, val = assemble(C, parts, folds, n_seeds)
    names = model_names(n_seeds)
    scored = np.isin(C.model, [p for fi in folds for p in FOLDS[fi]])
    th = {m: thresholds_for(C, val[m], folds) for m in names}
    blocks = {m: {t: task_block(C, sc[m], th[m], t, folds, scored) for t in TASK_NAMES} for m in names}
    log("image-level metrics done")
    acqs = acquisition_table(recs)
    res = {"method": "v4 three-seed ensemble of the v3 pretrained ResNet18 full-resolution patch detector",
           "preregistration": "research/preregistration_thz_liang_v4.md", "config": {**cfg, "folds": list(cfg["folds"])},
           "seeds_per_fold": {str(fi): seeds_for(fi, n_seeds) for fi in folds},
           "fold_seed_log": [{k: m[k] for k in ("fold", "seed_index", "seed", "epochs", "best_epoch", "val_A2_auroc", "train_min", "score_min")}
                             for _, m in sorted(metas.items())],
           "thresholds_90_by_model": {m: {str(fi): th[m][fi] for fi in folds} for m in names}, "models": {}}
    for m in names:
        q4 = {}
        for t in ("A3_gun",):
            pm, nm, col = C.tasks[t]
            use = np.flatnonzero((pm | nm) & scored)
            vpos = {}
            for fi in folds:
                idx, s = val[m][fi]; sel = C.val_subset[idx] & pm[idx]; vpos[fi] = s[sel, col]
            q4[t] = far_curve(sc[m][use, col], pm[use], nm[use], np.array([C.person_fold[C.model[k]] for k in use]), vpos)
        res["models"][m] = {"image_tasks": blocks[m], "Q3_acquisition_gun": acquisition_block(C, acqs, sc[m], val[m], folds),
                            "Q4_image_gun_curve": q4["A3_gun"]}
    res["models"]["ensemble"]["controls"] = {t: controls_block(C, sc["ensemble"], ctl, th["ensemble"], t, folds, scored) for t in TASK_NAMES}
    res["seed_variance_Q1"] = seed_variance(blocks, n_seeds, folds)
    res["ensemble_Q2"] = ensemble_rule(blocks, n_seeds, folds) if n_seeds >= 2 else None
    res["acquisition_counts"] = {"gun_positive": sum(1 for v in acqs.values() if v["label"] == 1), "negative": sum(1 for v in acqs.values() if v["label"] == 0)}
    res["wall_minutes_this_invocation"] = (time.time() - t_start) / 60
    paths["results"].parent.mkdir(parents=True, exist_ok=True)
    paths["results"].write_text(json.dumps(res, indent=1, default=float))
    n_rows = write_scores_jsonl(paths["scores"], C, sc, names, folds)
    log(f"wrote {paths['results']} and {n_rows} rows to {paths['scores']}")
    for m in names:
        g = blocks[m]["A3_gun"]
        log(f"{m}: gun mean-fold AUROC {g['mean_fold_auroc']:.3f} pooled {g['pooled_auroc']:.3f} FAR(all neg) {g['false_alarm_all_negatives_pooled']:.3f} "
            f"| acq gun pooled AUROC {res['models'][m]['Q3_acquisition_gun']['pooled_auroc']:.3f}")


if __name__ == "__main__":
    main()
