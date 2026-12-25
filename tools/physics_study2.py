#!/usr/bin/env python3
"""Desk study 2 runner (physics/PREREGISTRATION_STUDY2.md): simulate, then evaluate imaging, metal
detector (MD) and fusion on 9 classes for H1@0.2m, B1@1m and B1@0.5m.

  python tools/physics_study2.py simulate [--only RUN ...]
  python tools/physics_study2.py evaluate
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

try:
    from . import physics_model as m
    from . import physics_objects3d as o3
    from .physics_configs import config, image_snr_db
    from .physics_evaluate import boot_ci, decision, features, fit_cnn, fit_logreg, logmag
    from .physics_simulate import footprint_mask
    from .uclm_baseline import auroc
except ImportError:
    import physics_model as m
    import physics_objects3d as o3
    from physics_configs import config, image_snr_db
    from physics_evaluate import boot_ci, decision, features, fit_cnn, fit_logreg, logmag
    from physics_simulate import footprint_mask
    from uclm_baseline import auroc

N_TRAIN, N_TEST = 300, 100
CACHE = Path("cache/physics_study2")
OUT = Path("results/physics/study2")


def runs():
    h1 = m.make_config("H1@0.2m", 65.15e9, 9.5e9, 0.2, (44, 44, m.C / 65.15e9 / 2, m.C / 65.15e9 / 2),
                       scene_half=0.10, image_half=0.065, n_pix=40)
    return [("H1@0.2m", h1, 60.0, 0.03, "wand", 0),
            ("B1@1m", config("B1", 1.0), image_snr_db("B1", 1.0), 0.04, "portal", 1),
            ("B1@0.5m", config("B1", 0.5), image_snr_db("B1", 0.5), 0.04, "portal", 2)]


def seed_for(run_index, ci, i, split):
    return int(np.random.SeedSequence([2027, run_index, ci, i, 0 if split == "train" else 1]).generate_state(1)[0])


def simulate(only=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    for rid, cfg, snr, off, geom, ri in runs():
        path = CACHE / f"{rid}.npz"
        if path.exists() or (only and rid not in only):
            continue
        t0 = time.time()
        pool = m.noise_pool_auto(cfg, 64, seed=100 + ri)
        dx, dy, _ = m.resolution_cell(cfg["f_c"], cfg["range"], *cfg["aperture_m"], cfg["bandwidth"])
        dil = min(max(dx, dy), 0.3) + (cfg["grid"][1] - cfg["grid"][0])
        parts = CACHE / "parts"; parts.mkdir(exist_ok=True)
        for ci, kind in enumerate(o3.CLASSES2):            # checkpoint per class: a stop loses <= 1 class
            part = parts / f"{rid}__{kind}.npz"
            if part.exists():
                continue
            imgs, emps, masks, labels, splits, mdf = [], [], [], [], [], []
            for split, n in (("train", N_TRAIN), ("test", N_TEST)):
                for i in range(n):
                    s = seed_for(ri, ci, i, split)
                    img, emp, meta = o3.simulate3d(kind, cfg, s, snr, pool, with_matched_empty=(split == "test"), obj_offset=off)
                    imgs.append(img.astype(np.complex64)); emps.append((emp if emp is not None else img).astype(np.complex64))
                    masks.append(footprint_mask(meta, cfg, dil)); labels.append(ci); splits.append(split)
                    mdf.append(o3.md_features(kind, s + 1, geom))
            tmp = part.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, images=np.stack(imgs), matched_empty=np.stack(emps), masks=np.stack(masks),
                                labels=np.array(labels), splits=np.array(splits), md=np.stack(mdf))
            tmp.rename(part)
            print(rid, kind, "done", round(time.time() - t0), "s", flush=True)
        P = [np.load(parts / f"{rid}__{k}.npz") for k in o3.CLASSES2]
        cat = lambda key: np.concatenate([q[key] for q in P])
        imgs, emps, masks, labels, splits, mdf = (cat(k) for k in ("images", "matched_empty", "masks", "labels", "splits", "md"))
        np.savez_compressed(path, images=np.stack(imgs), matched_empty=np.stack(emps), masks=np.stack(masks),
                            labels=np.array(labels), splits=np.array(splits), md=np.stack(mdf),
                            meta=json.dumps({"run": rid, "snr_db": snr, "md_geometry": geom, "aperture_m": cfg["aperture_m"],
                                             "n_elements": len(cfg["elements"]), "res_cross_m": [dx, dy],
                                             "classes": o3.CLASSES2, "seconds": time.time() - t0}))


TASKS = {
    "T0_any_object": (lambda c: c != "none", lambda c: True),
    "T1_weapon_vs_nonweapon": (lambda c: c in o3.WEAPONS, lambda c: True),
    "T2_pistol_vs_nonweapon": (lambda c: c == "pistol3d", lambda c: c == "pistol3d" or c not in o3.WEAPONS),
    "T3_knives_vs_nonweapon": (lambda c: c in ("knife_metal", "knife_ceramic"), lambda c: c != "pistol3d"),
}


def _std(X, ref):
    mu, sd = ref.mean(0), ref.std(0) + 1e-9
    return (X - mu) / sd


def evaluate_file(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    names = np.array(o3.CLASSES2)[d["labels"]]
    sp = d["splits"]
    L = logmag(d["images"])
    Lm = logmag(np.where(d["masks"], d["matched_empty"], d["images"]))
    F, Fm = features(L), features(Lm)
    MD = d["md"]
    out = {k: meta[k] for k in ("run", "snr_db", "md_geometry", "aperture_m", "n_elements", "res_cross_m")}
    for task, (pos, incl) in TASKS.items():
        use = np.array([incl(c) for c in names])
        y = np.array([pos(c) for c in names]).astype(int)
        tr, te = use & (sp == "train"), use & (sp == "test")
        lr = fit_logreg(F[tr], y[tr]); cnn = fit_cnn(L[tr], y[tr])
        md = fit_logreg(MD[tr], y[tr])
        fus = fit_logreg(np.c_[F[tr], MD[tr]], y[tr])
        scores = {
            "image_L1": (lr(F[te]), lr(Fm[te]), lr(F[tr])),
            "image_L2": (cnn(L[te]), cnn(Lm[te]), cnn(L[tr])),
            "metal_detector": (md(MD[te]), md(MD[te]), md(MD[tr])),
            "fusion_early": (fus(np.c_[F[te], MD[te]]), fus(np.c_[Fm[te], MD[te]]), fus(np.c_[F[tr], MD[tr]])),
        }
        s_late = (scores["image_L2"][0] + scores["metal_detector"][0]) / 2
        scores["fusion_late"] = (s_late, (scores["image_L2"][1] + scores["metal_detector"][1]) / 2,
                                 (scores["image_L2"][2] + scores["metal_detector"][2]) / 2)
        yte, nte, ytr = y[te], names[te], y[tr]
        res = {}
        for k, (s, s_masked, s_train) in scores.items():
            thr = np.quantile(s_train[ytr == 1], 0.10)            # 90% sensitivity on TRAIN (preregistered)
            far = {c: float((s[nte == c] >= thr).mean()) for c in np.unique(nte[yte == 0])}
            pw = {f"{p}_vs_{c}": auroc(np.r_[s[nte == p], s[nte == c]], np.r_[np.ones((nte == p).sum()), np.zeros((nte == c).sum())])
                  for p in np.unique(nte[yte == 1]) for c in np.unique(nte[yte == 0])}
            res[k] = {"auroc": auroc(s, yte), "ci95": boot_ci(s, yte),
                      "leakage_masked_auroc": auroc(s_masked, yte) if k != "metal_detector" else None,
                      "test_sensitivity_at_train_threshold": float((s[yte == 1] >= thr).mean()),
                      "false_alarm_by_class": far, "pairwise": pw,
                      "screening_ready": bool(max(far.values()) <= 0.20) if far else None}
        best_img = max(("image_L1", "image_L2"), key=lambda k: res[k]["auroc"])
        best_fus = max(("fusion_early", "fusion_late"), key=lambda k: res[k]["auroc"])
        for k, b in (("image_bound", best_img), ("fusion_bound", best_fus)):
            r = res[b]
            res[k] = {"learner": b, "auroc": r["auroc"], "ci95": r["ci95"], "leakage_masked_auroc": r["leakage_masked_auroc"],
                      "decision": decision(r["auroc"], r["leakage_masked_auroc"]), "screening_ready": r["screening_ready"]}
        md = res["metal_detector"]
        res["md_bound"] = {"auroc": md["auroc"], "ci95": md["ci95"], "decision": decision(md["auroc"], 0.5),
                           "screening_ready": md["screening_ready"]}
        out[task] = res
    return out


def evaluate():
    OUT.mkdir(parents=True, exist_ok=True)
    for p in sorted(CACHE.glob("*.npz")):
        r = evaluate_file(p)
        (OUT / f"{p.stem}.json").write_text(json.dumps(r, indent=1))
        print(r["run"], {t: (round(r[t]["image_bound"]["auroc"], 3), round(r[t]["md_bound"]["auroc"], 3),
                             round(r[t]["fusion_bound"]["auroc"], 3), r[t]["image_bound"]["decision"]) for t in TASKS}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("simulate", "evaluate"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    simulate(a.only) if a.cmd == "simulate" else evaluate()
