#!/usr/bin/env python3
"""Addendum 1: person rotation as aperture (physics/PREREGISTRATION_ADDENDUM_MOTION.md).

The scene rotates rigidly about the torso axis; each look is simulated with the fixed array.
Processing variants: incoherent (mean |image| over looks, each focused with the fixed array),
coherent_known (body-frame back-projection, exact rotation), coherent_jitter (unknown per-look range
offset ~N(0, 1 mm)). Output npz files match physics_simulate.py so physics_evaluate.py applies.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

try:
    from . import physics_model as m
    from .physics_configs import config, image_snr_db
    from .physics_simulate import N_TEST, N_TRAIN, footprint_mask
except ImportError:
    import physics_model as m
    from physics_configs import config, image_snr_db
    from physics_simulate import N_TEST, N_TRAIN, footprint_mask

STEP_DEG = 0.35
JITTER_M = 0.001


def rot_y(points, angle, axis_z):
    c, s = math.cos(angle), math.sin(angle)
    p = points.copy()
    x, z = p[:, 0], p[:, 2] - axis_z
    p[:, 0], p[:, 2] = c * x + s * z, -s * x + c * z + axis_z
    return p


def rot_vec(v, angle):
    return rot_y(v, angle, 0.0)


def rotate_scene(scene, angle, axis_z):
    cen, nrm, uax, vax, su, sv, gam = scene
    return [rot_y(cen, angle, axis_z), rot_vec(nrm, angle), rot_vec(uax, angle), rot_vec(vax, angle), su, sv, gam]


def looks(span_deg):
    n = int(round(2 * span_deg / STEP_DEG)) + 1
    return np.radians(np.linspace(-span_deg, span_deg, n))


def motion_images(scene, cfg, axis_z, angles, jitter):
    """Return (incoherent, coherent_known, coherent_jitter) complex/real images of shape (n, n)."""
    E = cfg["elements"]
    datas, elems = [], []
    inc = 0.0
    for a in angles:
        d = m.forward_auto(rotate_scene(scene, a, axis_z), cfg)
        datas.append(d)
        inc = inc + np.abs(m.backproject_auto(d, cfg))
        elems.append(rot_y(E, -a, axis_z))           # array position seen from the body frame
    big = dict(cfg); big["elements"] = np.concatenate(elems)
    D = np.concatenate(datas, axis=1)
    coh = m.backproject_auto(D, big)
    ks = 2 * np.pi * cfg["freqs"] / m.C
    ph = np.concatenate([np.repeat(np.exp(-2j * ks[:, None] * j), len(E), axis=1) for j in jitter], axis=1)
    cohj = m.backproject_auto(D * ph, big)
    return inc / len(angles), coh, cohj, big


def run(sid, r, span, run_index, out_dir="cache/physics_motion"):
    rid = f"{sid}@{r:g}m_rot{span:g}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    paths = {v: Path(out_dir) / f"{rid}_{v}.npz" for v in ("incoherent", "coherent_known", "coherent_jitter")}
    if all(p.exists() for p in paths.values()):
        return
    cfg = config(sid, r)
    snr = image_snr_db(sid, r)
    angles = looks(span)
    t0 = time.time()
    dx, dy, _ = m.resolution_cell(cfg["f_c"], r, *cfg["aperture_m"], cfg["bandwidth"])
    dil = min(max(dx, dy), 0.3) + (cfg["grid"][1] - cfg["grid"][0])
    store = {v: {"images": [], "empty": []} for v in paths}
    labels, splits, masks = [], [], []
    rng_pool = None
    for ci, kind in enumerate(m.CLASSES):
        for split, n in (("train", N_TRAIN), ("test", N_TEST)):
            for i in range(n):
                seed = int(np.random.SeedSequence([31, run_index, ci, i, split == "test"]).generate_state(1)[0])
                ss = np.random.SeedSequence(seed).spawn(4)
                bs, os_, ns, js = (int(x.generate_state(1)[0]) for x in ss)
                scene, meta = m.make_scene(kind, cfg, bs, os_)
                axis_z = meta["range_true"] + meta["body_radius"]
                jitter = np.random.default_rng(js).normal(0, JITTER_M, len(angles))
                imgs = motion_images(scene, cfg, axis_z, angles, jitter)
                big = imgs[3]
                if rng_pool is None:  # one noise pool per variant geometry (class-independent)
                    rng_pool = {"small": m.noise_pool_auto(cfg, 32, run_index), "big": m.noise_pool_auto(big, 32, run_index + 1)}
                nz = np.random.default_rng(ns)
                variants = {"incoherent": (imgs[0], rng_pool["small"]), "coherent_known": (imgs[1], rng_pool["big"]),
                            "coherent_jitter": (imgs[2], rng_pool["big"])}
                empties = None
                if split == "test" and kind != "none":
                    sc_e, _ = m.make_scene(kind, cfg, bs, os_, include_object=False)
                    empties = motion_images(sc_e, cfg, axis_z, angles, jitter)
                k = int(nz.integers(1 << 30))
                for vi, (v, (img, pool)) in enumerate(variants.items()):
                    unit = pool[k % len(pool)]
                    scale = np.median(np.abs(img)) / 10 ** (snr / 20) / np.sqrt(np.mean(np.abs(unit) ** 2))
                    noisy = img + scale * (np.abs(unit) if v == "incoherent" else unit) / (math.sqrt(len(angles)) if v == "incoherent" else 1)
                    store[v]["images"].append(noisy.astype(np.complex64))
                    e = empties[vi] if empties is not None else img
                    store[v]["empty"].append((e + scale * (np.abs(unit) if v == "incoherent" else unit) /
                                              (math.sqrt(len(angles)) if v == "incoherent" else 1)).astype(np.complex64))
                labels.append(ci); splits.append(split); masks.append(footprint_mask(meta, cfg, dil))
    for v, p in paths.items():
        np.savez_compressed(p, images=np.stack(store[v]["images"]), labels=np.array(labels), splits=np.array(splits),
                            matched_empty=np.stack(store[v]["empty"]), masks=np.stack(masks),
                            meta=json.dumps({"run": f"{rid}_{v}", "system": sid, "range_m": r, "snr_db": snr,
                                             "aperture_m": cfg["aperture_m"], "n_elements": len(cfg["elements"]),
                                             "res_cross_m": [dx, dy], "looks": len(angles), "span_deg": span,
                                             "variant": v, "seconds": time.time() - t0}))
    print(rid, "done", round(time.time() - t0, 1), "s", flush=True)


def main():
    for i, (sid, r, span) in enumerate([("A2", 1, 5), ("A2", 1, 15), ("C1_78G_D1", 15, 5)]):
        run(sid, r, span, 500 + i)


if __name__ == "__main__":
    main()
