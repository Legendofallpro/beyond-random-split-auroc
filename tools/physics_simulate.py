#!/usr/bin/env python3
"""Stage 1 of Q3: simulate images for every preregistered run (physics/PREREGISTRATION.md).

Writes cache/physics/<run>.npz with complex images, labels, matched-empty test images and object
footprints. Cheap runs first. Resumable: existing files are skipped. Stage 2 is physics_evaluate.py.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

try:
    from . import physics_model as m
    from .physics_configs import SYSTEMS, all_runs, config, image_snr_db
except ImportError:
    import physics_model as m
    from physics_configs import SYSTEMS, all_runs, config, image_snr_db

N_TRAIN, N_TEST = 300, 100


def run_id(sid, r):
    return f"{sid}@{r:g}m"


def seed_for(run_index, cls_index, i, split):
    return int(np.random.SeedSequence([2026, run_index, cls_index, i, 0 if split == "train" else 1]).generate_state(1)[0])


def footprint_mask(meta, cfg, dilate_m):
    g = cfg["grid"]; n = len(g)
    mask = np.zeros((n, n), bool)
    fp = meta["footprint_xy"]
    if len(fp) == 0:
        return mask
    X, Y = np.meshgrid(g, g, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    for s0 in range(0, len(fp), 200):
        d = np.linalg.norm(pts[:, None, :] - fp[None, s0:s0 + 200], axis=2).min(1)
        mask |= (d <= dilate_m).reshape(n, n)
    return mask


def simulate_run(sid, r, run_index, out_dir, n_train=N_TRAIN, n_test=N_TEST, pool_size=64):
    rid = run_id(sid, r)
    path = Path(out_dir) / f"{rid}.npz"
    if path.exists():
        return path
    cfg = config(sid, r)
    snr = image_snr_db(sid, r)
    t0 = time.time()
    pool = m.noise_pool_auto(cfg, pool_size, seed=run_index)
    dx, dy, _ = m.resolution_cell(cfg["f_c"], r, *cfg["aperture_m"], cfg["bandwidth"])
    dil = min(max(dx, dy), 0.3) + (cfg["grid"][1] - cfg["grid"][0])
    imgs, labels, splits, empties, masks, metas = [], [], [], [], [], []
    for ci, kind in enumerate(m.CLASSES):
        for split, n in (("train", n_train), ("test", n_test)):
            for i in range(n):
                img, emp, meta = m.simulate(kind, cfg, seed_for(run_index, ci, i, split), snr, pool,
                                            with_matched_empty=(split == "test"))
                imgs.append(img.astype(np.complex64)); labels.append(ci); splits.append(split)
                empties.append((emp if emp is not None else img).astype(np.complex64))
                masks.append(footprint_mask(meta, cfg, dil))
                metas.append({k: v for k, v in meta.items() if k != "footprint_xy"})
    np.savez_compressed(path, images=np.stack(imgs), labels=np.array(labels), splits=np.array(splits),
                        matched_empty=np.stack(empties), masks=np.stack(masks),
                        meta=json.dumps({"run": rid, "system": sid, "range_m": r, "snr_db": snr,
                                         "aperture_m": cfg["aperture_m"], "n_elements": len(cfg["elements"]),
                                         "res_cross_m": [dx, dy], "mask_dilation_m": dil,
                                         "classes": m.CLASSES, "seconds": time.time() - t0, "draws": metas}))
    print(rid, "done", round(time.time() - t0, 1), "s", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cache/physics")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--first", nargs="*", default=[], help="run these ids first (execution order only)")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    runs = all_runs()
    order = sorted(range(len(runs)), key=lambda i: (run_id(*runs[i]) not in a.first, len(config(*runs[i])["elements"])))
    for i in order:
        sid, r = runs[i]
        if a.only and run_id(sid, r) not in a.only:
            continue
        simulate_run(sid, r, i, a.out)


if __name__ == "__main__":
    main()
