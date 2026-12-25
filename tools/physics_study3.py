#!/usr/bin/env python3
"""Desk study 3 runner (physics/PREREGISTRATION_STUDY3.md).

PART A (H1-cal): peak-to-median ratio (PMR) of simulated H1 images for four classes at three body
reflectances vs the same ratio from the Oviedo unique-frame cache.
PART B: walk-through panel B1 at 1 m: 0.4 m single-look reference re-evaluated with the validation
threshold rule (B1-ref), 3-look rotation (B1-look3), 0.6 m and 0.8 m effective apertures.

  python tools/physics_study3.py [--only H1-cal B1-look3 ...] [--draws-scale F] [--evaluate-only]

--draws-scale != 1 is a smoke test: it writes ONLY to cache/physics_study3_smoke and
results/physics/study3_smoke. Study-2 caches/results are only read.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

try:
    from . import physics_model as m
    from . import physics_objects3d as o3
    from . import physics_study2 as s2
    from .physics_configs import SYSTEMS, config, image_snr_db
    from .physics_evaluate import boot_ci, decision, features, fit_cnn, fit_logreg, logmag
    from .physics_motion import rot_y, rotate_scene
    from .physics_simulate import footprint_mask
    from .uclm_baseline import auroc
except ImportError:
    import physics_model as m
    import physics_objects3d as o3
    import physics_study2 as s2
    from physics_configs import SYSTEMS, config, image_snr_db
    from physics_evaluate import boot_ci, decision, features, fit_cnn, fit_logreg, logmag
    from physics_motion import rot_y, rotate_scene
    from physics_simulate import footprint_mask
    from uclm_baseline import auroc

# ---- fixed by the preregistration -------------------------------------------------------------
CONFIG_IDS = ("H1-cal", "B1-ref", "B1-look3", "B1-ap0.6", "B1-ap0.8")
R_VALUES = (0.615, 0.15, 0.04)                       # body power reflectance runs (Part A)
PART_A_CLASSES = ("none", "knife_metal", "knife_ceramic", "pistol3d")
PART_A_WEAPONS = PART_A_CLASSES[1:]
N_PART_A = 100                                       # draws per class per R
OVIEDO_CLASSES = ("Ceramic_Knife", "Flour", "Gun", "Metal_Knife", "NoObject", "Synthetic_Bomb")
OVIEDO_MAP = {"none": "NoObject", "knife_metal": "Metal_Knife", "knife_ceramic": "Ceramic_Knife", "pistol3d": "Gun"}
OVIEDO_FRAMES, OVIEDO_INDEX = Path("cache/oviedo/unique_frames.npy"), Path("cache/oviedo/unique_frames_index.npz")
OVIEDO_PER_CLASS, OVIEDO_PER_BLOCK, OVIEDO_SEED, OVIEDO_BLOCKS = 2000, 400, 2026, 5
OVIEDO_OFFSETS = (128, 122)                          # fixed real / imaginary offsets
N_TRAIN, N_TEST = s2.N_TRAIN, s2.N_TEST             # 300 / 100 per class
VAL_FRACTION_START = 240                             # train indices 240-299 per class are validation
LOOK_ANGLES_DEG = (-10.0, 0.0, 10.0)
AXIS_BEHIND_SURFACE_M = 0.12                         # ASSUMED in the plan
APERTURES = {"B1-ap0.6": 0.6, "B1-ap0.8": 0.8}
B_RANGE_M, B_RUN_INDEX, B_OBJ_OFFSET = 1.0, 1, 0.04  # study 2's B1@1m: run index 1 (scene seeds), obj offset 0.04
H1_RUN_INDEX, H1_OBJ_OFFSET, H1_SNR_DB = 0, 0.03, 60.0
BENIGN = ("none", "keys", "phone_case", "belt_buckle", "wallet_coins", "powerbank_box")
SENS_TARGET, FA_LIMIT, SENS_MIN, LEAK_LIMIT = 0.90, 0.20, 0.85, 0.60
FA_DROP_HELPS = 0.10
TASKS = {k: v for k, v in s2.TASKS.items() if k != "T0_any_object"}   # T1, T2, T3

REAL_DIRS = {"cache": Path("cache/physics_study3"), "out": Path("results/physics/study3")}
SMOKE_DIRS = {"cache": Path("cache/physics_study3_smoke"), "out": Path("results/physics/study3_smoke")}


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def dirs_for(draws_scale):
    """Real paths only for scale == 1.0; any other scale is a smoke test with separate paths."""
    return dict(REAL_DIRS) if draws_scale == 1.0 else dict(SMOKE_DIRS)


def counts(scale):
    if scale == 1.0:
        return N_TRAIN, N_TEST, N_PART_A, OVIEDO_PER_BLOCK
    return (max(10, int(round(N_TRAIN * scale))), max(5, int(round(N_TEST * scale))),
            max(3, int(round(N_PART_A * scale))), max(4, int(round(OVIEDO_PER_BLOCK * scale))))


def val_start(n_train):
    """First validation index within each class's training draws (240 for 300)."""
    return VAL_FRACTION_START if n_train == N_TRAIN else int(round(0.8 * n_train))


# ---- PART A ------------------------------------------------------------------------------------
def pmr_batch(images):
    """Peak-to-median ratio p99 / median of image magnitude, per image (n, h, w)."""
    a = np.abs(np.asarray(images)).reshape(len(images), -1).astype(np.float64)
    return np.percentile(a, 99, axis=1) / np.median(a, axis=1)


def oviedo_pmr(per_block, frames_path=OVIEDO_FRAMES, index_path=OVIEDO_INDEX, seed=OVIEDO_SEED):
    """Real PMR per mapped class and clothing block from `per_block` random unique frames each."""
    u = np.load(frames_path, mmap_mode="r")
    ix = np.load(index_path)
    cls, blk = ix["u_class"], ix["u_block"]
    rng = np.random.default_rng(seed)
    out = {}
    for kind in PART_A_CLASSES:
        ci = OVIEDO_CLASSES.index(OVIEDO_MAP[kind])
        out[kind] = {}
        for b in range(OVIEDO_BLOCKS):
            cand = np.flatnonzero((cls == ci) & (blk == b))
            sel = np.sort(rng.choice(cand, per_block, replace=False))
            fr = np.asarray(u[sel]).astype(np.float32)
            h = fr.shape[1] // 2
            mag = np.sqrt((fr[:, :h] - OVIEDO_OFFSETS[0]) ** 2 + (fr[:, h:] - OVIEDO_OFFSETS[1]) ** 2)
            out[kind][b] = pmr_batch(mag)
    return out


def simulate_part_a(cache, n):
    parts = cache / "parts"; parts.mkdir(parents=True, exist_ok=True)
    rid, cfg, _, _, _, _ = s2.runs()[0]
    t0 = time.time(); pool = None
    for kind in PART_A_CLASSES:
        part = parts / f"H1-cal__{kind}.npz"
        if part.exists():
            continue
        if pool is None:
            pool = m.noise_pool_auto(cfg, 64, seed=100 + H1_RUN_INDEX)
        ci = o3.CLASSES2.index(kind)
        pmr = np.zeros((len(R_VALUES), n))
        for i in range(n):
            seed = s2.seed_for(H1_RUN_INDEX, ci, i, "test")          # study 2's H1 test-style seeds
            for ri, R in enumerate(R_VALUES):
                img, _, _ = o3.simulate3d(kind, cfg, seed, H1_SNR_DB, pool, obj_offset=H1_OBJ_OFFSET, params={"body_refl": R})
                pmr[ri, i] = pmr_batch(img[None])[0]
        tmp = part.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, pmr=pmr, R=np.array(R_VALUES), seconds=time.time() - t0)
        tmp.rename(part)
        log(f"H1-cal {kind} done ({n} draws x {len(R_VALUES)} R) {time.time() - t0:.0f}s")


def part_a_decisions(sim_pmr, real_pmr):
    """sim_pmr[kind] -> (len(R_VALUES), n); real_pmr[kind][block] -> (n,). Applies the plan's rules."""
    sim_mean = {R: {k: float(sim_pmr[k][ri].mean()) for k in PART_A_CLASSES} for ri, R in enumerate(R_VALUES)}
    sim_ratio = {R: {k: sim_mean[R][k] / sim_mean[R]["none"] for k in PART_A_WEAPONS} for R in R_VALUES}
    real_all = {k: np.concatenate([real_pmr[k][b] for b in sorted(real_pmr[k])]) for k in PART_A_CLASSES}
    real_mean = {k: float(real_all[k].mean()) for k in PART_A_CLASSES}
    real_ratio = {k: real_mean[k] / real_mean["none"] for k in PART_A_WEAPONS}
    real_block_ratio = {k: {int(b): float(real_pmr[k][b].mean() / real_pmr["none"][b].mean()) for b in real_pmr[k]} for k in PART_A_WEAPONS}
    rank = lambda r: sorted(PART_A_WEAPONS, key=lambda k: -r[k])
    order_real = rank(real_ratio)
    per_R = {}
    for R in R_VALUES:
        err = {k: math.log(sim_ratio[R][k] / real_ratio[k]) for k in PART_A_WEAPONS}
        per_R[str(R)] = {"mean_pmr": sim_mean[R], "ratio_vs_none": sim_ratio[R], "order": rank(sim_ratio[R]),
                         "ordering_agrees": rank(sim_ratio[R]) == order_real,
                         "log_ratio_error": err, "mean_abs_log_ratio_error": float(np.mean([abs(e) for e in err.values()]))}
    best_R = min(R_VALUES, key=lambda R: per_R[str(R)]["mean_abs_log_ratio_error"])
    agree = [R for R in R_VALUES if per_R[str(R)]["ordering_agrees"]]
    out = {"R_values": list(R_VALUES), "real": {"mean_pmr": real_mean, "ratio_vs_none": real_ratio, "order": order_real,
                                                "ratio_vs_none_by_block": real_block_ratio, "n_frames_per_class": int(len(real_all["none"]))},
           "sim": per_R, "best_R": best_R, "best_R_is_skin": best_R == R_VALUES[0],
           "ordering_agrees_at": agree, "no_R_reproduces_ordering": len(agree) == 0}
    if best_R != R_VALUES[0]:
        sk, bs = sim_ratio[R_VALUES[0]], sim_ratio[best_R]
        out["transfer_discount"] = {
            "conclusion": "Oviedo's objects stand out more than they would on a person (best match is a weaker reflector than skin)",
            "mean_abs_log_error_at_skin": per_R[str(R_VALUES[0])]["mean_abs_log_ratio_error"],
            "mean_abs_log_error_at_best_R": per_R[str(best_R)]["mean_abs_log_ratio_error"],
            "sim_ratio_best_R_over_skin_by_class": {k: bs[k] / sk[k] for k in PART_A_WEAPONS},
            "sim_ratio_best_R_over_skin_geomean": float(np.exp(np.mean([math.log(bs[k] / sk[k]) for k in PART_A_WEAPONS]))),
            "real_ratio_over_sim_skin_by_class": {k: real_ratio[k] / sk[k] for k in PART_A_WEAPONS}}
    elif out["no_R_reproduces_ordering"]:
        out["transfer_discount"] = None
    else:
        out["transfer_discount"] = None
    if out["no_R_reproduces_ordering"]:
        out["flag"] = "object models NOT calibrated for this sensor; interpret S3-B with extra caution"
    return out


def evaluate_part_a(cache, scale):
    n = counts(scale)[2]
    sim, secs = {}, 0.0
    for kind in PART_A_CLASSES:
        d = np.load(cache / "parts" / f"H1-cal__{kind}.npz")
        sim[kind] = d["pmr"]; secs = max(secs, float(d["seconds"]))
    real = oviedo_pmr(counts(scale)[3])
    res = part_a_decisions(sim, real)
    res.update(config="H1-cal", n_draws_per_class_per_R=int(sim["none"].shape[1]), seconds=secs, smoke=scale != 1.0,
               sim_mean_pmr_by_class={str(R): {k: float(sim[k][ri].mean()) for k in PART_A_CLASSES} for ri, R in enumerate(R_VALUES)})
    return res


# ---- PART B simulation --------------------------------------------------------------------------
def b1_snr_db(D, range_m=B_RANGE_M, cap=60.0):
    """physics_configs.image_snr_db's formula for B1's link budget, with the effective aperture D x D."""
    s = SYSTEMS["B1"]
    fe, g, nrx, t = s["link"]
    dx, dy, _ = m.resolution_cell(s["f"], range_m, D, D, s["bw"])
    sigma = m.SKIN_REFLECTANCE_MEAN * m.DIFFUSE_SIGMA0 * min(dx, 0.3) * min(dy, 0.3)
    p = m.FRONT_ENDS[fe]
    return min(cap, m.fmcw_snr_db(p["pt_dbm"], g, g, s["f"], sigma, range_m, nrx, t, p["nf_db"]))


def b_config(cid):
    """(cfg, snr_db, angles_deg or None) for a Part B simulation config."""
    if cid == "B1-look3":
        return config("B1", B_RANGE_M), image_snr_db("B1", B_RANGE_M), LOOK_ANGLES_DEG
    D = APERTURES[cid]
    s = SYSTEMS["B1"]
    return m.make_config(f"{cid}@1m", s["f"], s["bw"], B_RANGE_M, ("sparse", D, D)), b1_snr_db(D), None


def look_noise_indices(noise_seed, pool_len, angles_deg):
    """Distinct pool entries per look. The 0 deg look uses study 2's entry (noise_seed % len), so that look
    reproduces the study-2 single-look image exactly; the other looks draw different entries."""
    base = noise_seed % pool_len
    others = [int(j) for j in np.random.default_rng(noise_seed).permutation(pool_len) if j != base]
    out, k = [], 0
    for a in angles_deg:
        if a == 0:
            out.append(base)
        else:
            out.append(others[k]); k += 1
    return out


def rotated_footprint_mask(meta, cfg, dil, angles_rad, axis_z):
    """Union over looks of the dilated object footprint on the image grid."""
    P = meta["footprint_xyz"]
    n = len(cfg["grid"])
    mask = np.zeros((n, n), bool)
    if len(P) == 0:
        return mask
    for a in angles_rad:
        Q = P if a == 0 else rot_y(P, a, axis_z)
        mask |= footprint_mask({"footprint_xy": Q[:, :2]}, cfg, dil)
    return mask


def simulate_looks(kind, cfg, seed, snr_db, pool, angles_deg, with_matched_empty, dil, obj_offset=B_OBJ_OFFSET):
    """Rigid rotation of body+object about a vertical axis `AXIS_BEHIND_SURFACE_M` behind the body surface.
    Each look: noise-free image of the rotated scene + independent noise at the single-look SNR (scaled to that
    look's own median magnitude). Image = mean of the look magnitudes on the same grid. Returns (img, empty, mask)."""
    ss = np.random.SeedSequence(seed).spawn(3)
    body_seed, obj_seed, noise_seed = (int(x.generate_state(1)[0]) for x in ss)
    scene, meta = o3.make_scene3d(kind, cfg, body_seed, obj_seed, obj_offset=obj_offset)
    scene_e = o3.make_scene3d(kind, cfg, body_seed, obj_seed, include_object=False, obj_offset=obj_offset)[0] \
        if (with_matched_empty and kind != "none") else None
    axis_z = meta["range_true"] + AXIS_BEHIND_SURFACE_M
    angles = [math.radians(a) for a in angles_deg]
    idx = look_noise_indices(noise_seed, len(pool), angles_deg)
    mags, emags = [], []
    for a, ui in zip(angles, idx):
        unit = pool[ui]
        rot = (lambda sc: sc) if a == 0 else (lambda sc, a=a: rotate_scene(sc, a, axis_z))
        img0 = m.backproject_auto(m.forward_auto(rot(scene), cfg), cfg)
        scale = np.median(np.abs(img0)) / 10 ** (snr_db / 20) / (np.sqrt(np.mean(np.abs(unit) ** 2)) + 1e-30)
        mags.append(np.abs(img0 + scale * unit))
        if scene_e is not None:
            emags.append(np.abs(m.backproject_auto(m.forward_auto(rot(scene_e), cfg), cfg) + scale * unit))
    img = np.mean(mags, axis=0)
    emp = np.mean(emags, axis=0) if scene_e is not None else None
    return img, emp, rotated_footprint_mask(meta, cfg, dil, angles, axis_z)


def simulate_part_b(cid, cache, n_train, n_test):
    parts = cache / "parts"; parts.mkdir(parents=True, exist_ok=True)
    cfg, snr, angles = b_config(cid)
    todo = [k for k in o3.CLASSES2 if not (parts / f"{cid}__{k}.npz").exists()]
    if not todo:
        return
    t0 = time.time()
    pool = m.noise_pool_auto(cfg, 64, seed=100 + B_RUN_INDEX)        # study 2's pool seed rule for B1@1m
    dx, dy, _ = m.resolution_cell(cfg["f_c"], cfg["range"], *cfg["aperture_m"], cfg["bandwidth"])
    dil = min(max(dx, dy), 0.3) + (cfg["grid"][1] - cfg["grid"][0])
    log(f"{cid}: {len(cfg['elements'])} elements, aperture {cfg['aperture_m']}, snr {snr:.2f} dB, "
        f"{len(todo)} classes to do, pool built in {time.time() - t0:.0f}s")
    for ci, kind in enumerate(o3.CLASSES2):
        part = parts / f"{cid}__{kind}.npz"
        if part.exists():
            continue
        tk = time.time()
        imgs, emps, masks, splits = [], [], [], []
        for split, n in (("train", n_train), ("test", n_test)):
            for i in range(n):
                seed = s2.seed_for(B_RUN_INDEX, ci, i, split)         # study 2's B1@1m scene seeds
                if angles is None:
                    img, emp, meta = o3.simulate3d(kind, cfg, seed, snr, pool, with_matched_empty=(split == "test"), obj_offset=B_OBJ_OFFSET)
                    mask = footprint_mask(meta, cfg, dil)
                    img = img.astype(np.complex64); emp = (emp if emp is not None else img).astype(np.complex64)
                else:
                    img, emp, mask = simulate_looks(kind, cfg, seed, snr, pool, angles, split == "test", dil)
                    img = img.astype(np.float32); emp = (emp if emp is not None else img).astype(np.float32)
                imgs.append(img); emps.append(emp); masks.append(mask); splits.append(split)
                if (i + 1) % 25 == 0:
                    log(f"{cid} {kind} {split} {i + 1}/{n} ({time.time() - tk:.0f}s)")
        tmp = part.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, images=np.stack(imgs), matched_empty=np.stack(emps), masks=np.stack(masks),
                            labels=np.full(len(imgs), ci), splits=np.array(splits), seconds=time.time() - tk,
                            n_train=n_train, n_test=n_test)
        tmp.rename(part)
        log(f"{cid} {kind} done in {time.time() - tk:.0f}s (config total {time.time() - t0:.0f}s)")


def load_parts(cid, cache):
    P = [np.load(cache / "parts" / f"{cid}__{k}.npz") for k in o3.CLASSES2]
    cat = lambda key: np.concatenate([q[key] for q in P])
    return (cat("images"), cat("matched_empty"), cat("masks"), cat("labels"), cat("splits"),
            sum(float(q["seconds"]) for q in P), int(P[0]["n_train"]))


def parts_complete(cid, cache):
    if cid == "H1-cal":
        return all((cache / "parts" / f"H1-cal__{k}.npz").exists() for k in PART_A_CLASSES)
    return all((cache / "parts" / f"{cid}__{k}.npz").exists() for k in o3.CLASSES2)


# ---- PART B evaluation (new threshold rule) ------------------------------------------------------
def split_roles(labels, splits, n_train):
    """'fit' (train idx < val_start), 'val' (train idx >= val_start within each class), 'test'."""
    roles = np.empty(len(labels), dtype=object)
    vs = val_start(n_train)
    for c in np.unique(labels):
        tr = np.flatnonzero((labels == c) & (splits == "train"))
        roles[tr] = np.where(np.arange(len(tr)) >= vs, "val", "fit")
    roles[splits == "test"] = "test"
    return roles


def _learner_result(s_val, s_te, s_te_masked, yv, yte, nte):
    thr = float(np.quantile(s_val[yv == 1], 1 - SENS_TARGET))        # 90% weapon sensitivity on VALIDATION
    far = {c: float((s_te[nte == c] >= thr).mean()) for c in np.unique(nte[yte == 0])}
    sens = float((s_te[yte == 1] >= thr).mean())
    masked = auroc(s_te_masked, yte)
    return {"val_auroc": auroc(s_val, yv), "auroc": auroc(s_te, yte), "ci95": boot_ci(s_te, yte),
            "leakage_masked_auroc": masked, "val_threshold": thr, "test_sensitivity_at_val_threshold": sens,
            "false_alarm_by_class": far, "mean_benign_false_alarm": float(np.mean(list(far.values()))),
            "max_benign_false_alarm": float(max(far.values())),
            "screening_ready": bool(max(far.values()) <= FA_LIMIT and sens >= SENS_MIN and masked < LEAK_LIMIT)}


def evaluate_images(images, empties, masks, labels, splits, n_train):
    names = np.array(o3.CLASSES2)[labels]
    roles = split_roles(labels, splits, n_train)
    L = logmag(images)
    Lm = logmag(np.where(masks, empties, images))
    F, Fm = features(L), features(Lm)
    out = {}
    for task, (pos, incl) in TASKS.items():
        use = np.array([incl(c) for c in names])
        y = np.array([pos(c) for c in names]).astype(int)
        fit, val, te = use & (roles == "fit"), use & (roles == "val"), use & (roles == "test")
        lr = fit_logreg(F[fit], y[fit]); cnn = fit_cnn(L[fit], y[fit])
        res = {"n_fit": int(fit.sum()), "n_val": int(val.sum()), "n_test": int(te.sum())}
        scores = {"image_L1": (lr(F[val]), lr(F[te]), lr(Fm[te])), "image_L2": (cnn(L[val]), cnn(L[te]), cnn(Lm[te]))}
        for k, (sv, st, sm) in scores.items():
            res[k] = _learner_result(sv, st, sm, y[val], y[te], names[te])
        best = max(("image_L1", "image_L2"), key=lambda k: res[k]["val_auroc"])      # by VALIDATION AUROC
        r = res[best]
        res["image_bound"] = {"learner": best, **{k: r[k] for k in ("auroc", "ci95", "leakage_masked_auroc", "val_auroc",
                                                                       "test_sensitivity_at_val_threshold", "false_alarm_by_class",
                                                                       "mean_benign_false_alarm", "max_benign_false_alarm", "screening_ready")},
                              "decision": decision(r["auroc"], r["leakage_masked_auroc"])}
        out[task] = res
    return out


def evaluate_part_b(cid, cache, scale):
    n_train, n_test = counts(scale)[:2]
    if cid == "B1-ref":
        d = np.load(s2.CACHE / "B1@1m.npz")                        # study 2's cache, read only
        labels, splits = d["labels"], d["splits"]
        keep = np.ones(len(labels), bool)
        if scale != 1.0:                                           # smoke: first n_train/n_test draws of each class
            keep = np.zeros(len(labels), bool)
            for c in np.unique(labels):
                tr, te = np.flatnonzero((labels == c) & (splits == "train")), np.flatnonzero((labels == c) & (splits == "test"))
                keep[tr[:n_train]] = True; keep[te[:n_test]] = True
        data = (d["images"][keep], d["matched_empty"][keep], d["masks"][keep], labels[keep], splits[keep])
        secs = float(json.loads(str(d["meta"]))["seconds"]); snr = float(json.loads(str(d["meta"]))["snr_db"])
        cfg = config("B1", B_RANGE_M); angles = None
    else:
        images, empties, masks, labels, splits, secs, n_train = load_parts(cid, cache)
        data = (images, empties, masks, labels, splits)
        cfg, snr, angles = b_config(cid)
    res = evaluate_images(*data, n_train)
    dx, dy, _ = m.resolution_cell(cfg["f_c"], cfg["range"], *cfg["aperture_m"], cfg["bandwidth"])
    return {"config": cid, "snr_db": snr, "aperture_m": list(cfg["aperture_m"]), "n_elements": len(cfg["elements"]),
            "res_cross_m": [dx, dy], "looks_deg": list(angles) if angles else [0.0], "n_train_per_class": n_train,
            "validation_train_indices": [val_start(n_train), n_train - 1], "sim_seconds": secs,
            "source": "study-2 cache cache/physics_study2/B1@1m.npz (re-evaluated)" if cid == "B1-ref" else "simulated in study 3",
            "smoke": scale != 1.0, **res}


# ---- summary ------------------------------------------------------------------------------------
def make_summary(out_dir):
    res = {}
    for cid in CONFIG_IDS:
        p = out_dir / f"{cid}.json"
        if p.exists():
            res[cid] = json.loads(p.read_text())
    s = {"configs_present": list(res)}
    if "H1-cal" in res:
        a = res["H1-cal"]
        s["part_a"] = {k: a.get(k) for k in ("best_R", "best_R_is_skin", "ordering_agrees_at", "no_R_reproduces_ordering",
                                              "transfer_discount", "flag", "real", "sim", "sim_mean_pmr_by_class")}
    b = {}
    for cid in CONFIG_IDS[1:]:
        if cid not in res:
            continue
        t1 = res[cid]["T1_weapon_vs_nonweapon"]["image_bound"]
        b[cid] = {"aperture_m": res[cid]["aperture_m"], "looks_deg": res[cid]["looks_deg"], "snr_db": res[cid]["snr_db"],
                  "T1_learner": t1["learner"], "T1_auroc": t1["auroc"], "T1_ci95": t1["ci95"], "band": t1["decision"],
                  "leakage_masked_auroc": t1["leakage_masked_auroc"], "sensitivity_at_val_threshold": t1["test_sensitivity_at_val_threshold"],
                  "false_alarm_by_class": t1["false_alarm_by_class"], "mean_benign_false_alarm": t1["mean_benign_false_alarm"],
                  "max_benign_false_alarm": t1["max_benign_false_alarm"], "screening_ready": t1["screening_ready"],
                  "T2_auroc": res[cid]["T2_pistol_vs_nonweapon"]["image_bound"]["auroc"],
                  "T3_auroc": res[cid]["T3_knives_vs_nonweapon"]["image_bound"]["auroc"]}
    s["part_b"] = b
    order = [("B1-ref", 0.4), ("B1-ap0.6", 0.6), ("B1-ap0.8", 0.8)]
    if all(c in b for c, _ in order):
        ready = [D for c, D in order if b[c]["screening_ready"]]
        s["aperture_answer"] = f"{ready[0]} m" if ready else "none up to 0.8 m"
    else:
        s["aperture_answer"] = "incomplete (missing: " + ", ".join(c for c, _ in order if c not in b) + ")"
    if "B1-look3" in b and "B1-ref" in b:
        drop = b["B1-ref"]["mean_benign_false_alarm"] - b["B1-look3"]["mean_benign_false_alarm"]
        s["multi_look_answer"] = {"verdict": "decisive" if b["B1-look3"]["screening_ready"] else ("helps" if drop >= FA_DROP_HELPS else "does not help"),
                                  "mean_benign_FA_drop_vs_ref_pp": 100 * drop}
    else:
        s["multi_look_answer"] = "incomplete"
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=CONFIG_IDS, help="config ids to run (default all, in preregistered order)")
    ap.add_argument("--draws-scale", type=float, default=1.0, help="smoke-test scale; != 1 writes to the *_smoke paths")
    ap.add_argument("--evaluate-only", action="store_true", help="do not simulate; evaluate whatever is cached")
    a = ap.parse_args(argv)
    d = dirs_for(a.draws_scale)
    cache, out = d["cache"], d["out"]
    assert (a.draws_scale == 1.0) == (cache == REAL_DIRS["cache"] and out == REAL_DIRS["out"])
    cache.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    n_train, n_test, n_a, _ = counts(a.draws_scale)
    log(f"study 3 start: draws-scale {a.draws_scale} ({'SMOKE' if a.draws_scale != 1.0 else 'REAL'}), cache {cache}, out {out}, "
        f"train/test {n_train}/{n_test}, part A draws {n_a}")
    ids = [c for c in CONFIG_IDS if not a.only or c in a.only]
    for cid in ids:
        t0 = time.time()
        if not a.evaluate_only:
            if cid == "H1-cal":
                simulate_part_a(cache, n_a)
            elif cid != "B1-ref":
                simulate_part_b(cid, cache, n_train, n_test)
        if cid != "B1-ref" and not parts_complete(cid, cache):
            log(f"{cid}: parts incomplete, skipping evaluation")
            continue
        log(f"{cid}: evaluating")
        r = evaluate_part_a(cache, a.draws_scale) if cid == "H1-cal" else evaluate_part_b(cid, cache, a.draws_scale)
        (out / f"{cid}.json").write_text(json.dumps(r, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        if cid == "H1-cal":
            log(f"{cid}: best R {r['best_R']}, ordering agrees at {r['ordering_agrees_at']}, real ratios {r['real']['ratio_vs_none']}")
        else:
            t1 = r["T1_weapon_vs_nonweapon"]["image_bound"]
            log(f"{cid}: T1 {t1['learner']} AUROC {t1['auroc']:.3f} masked {t1['leakage_masked_auroc']:.3f} sens {t1['test_sensitivity_at_val_threshold']:.2f} "
                f"maxFA {t1['max_benign_false_alarm']:.2f} ready {t1['screening_ready']} [{t1['decision']}]")
        log(f"{cid}: finished in {time.time() - t0:.0f}s")
    s = make_summary(out)
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log(f"summary written: aperture answer = {s['aperture_answer']}; multi-look = {s['multi_look_answer']}")


if __name__ == "__main__":
    main()
