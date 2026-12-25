#!/usr/bin/env python3
"""POST-HOC (not preregistered): compact radars judged on their native information.

The preregistered Q3 uses focused images, which may under-use what a compact radar measures. Here
A1/A2 are evaluated on (i) range profiles aligned to the body return, (ii) the azimuth angle
spectrum (A2), and (iii) absolute received power (no per-sample normalisation, so object
reflectivity counts but is confounded by skin reflectance and clothing loss).
Same scene model, classes, sample sizes and learner (L1 logistic regression).
"""
import json
from pathlib import Path

import numpy as np

try:
    from . import physics_model as m
    from .physics_configs import config, image_snr_db
    from .physics_evaluate import boot_ci, fit_logreg
    from .physics_simulate import N_TEST, N_TRAIN
    from .uclm_baseline import auroc
except ImportError:
    import physics_model as m
    from physics_configs import config, image_snr_db
    from physics_evaluate import boot_ci, fit_logreg
    from physics_simulate import N_TEST, N_TRAIN
    from uclm_baseline import auroc

NPAD = 128


def native_features(data, nx, ny):
    """Range-profile (aligned, normalised), azimuth spectrum, and absolute log-power features."""
    rp = np.fft.ifft(data, n=NPAD, axis=0)                     # (range bins, elements)
    prof = (np.abs(rp) ** 2).sum(1)
    peak = int(np.argmax(prof))
    win = np.roll(prof, NPAD // 2 - peak)[NPAD // 2 - 12: NPAD // 2 + 12]   # +-12 bins around body peak
    win_n = np.log10(win / win.max() + 1e-12)
    cube = rp[peak].reshape(nx, ny)
    ang = np.abs(np.fft.fftshift(np.fft.fft(cube.sum(1), n=16))) ** 2
    ang_n = np.log10(ang / ang.max() + 1e-12)
    abs_pow = [np.log10(prof.sum())]
    return win_n, ang_n, np.array(abs_pow)


def run(sid, r, run_index, classes=m.CLASSES):
    cfg = config(sid, r)
    nx = 3 if sid == "A1" else 8
    ny = 1 if sid == "A1" else 2
    snr = image_snr_db(sid, r)
    rows, lab, split = [], [], []
    for ci, kind in enumerate(classes):
        for sp, n in (("train", N_TRAIN), ("test", N_TEST)):
            for i in range(n):
                seed = int(np.random.SeedSequence([7, run_index, ci, i, sp == "test"]).generate_state(1)[0])
                ss = np.random.SeedSequence(seed).spawn(3)
                bs, os_, ns = (int(x.generate_state(1)[0]) for x in ss)
                scene, _ = m.make_scene(kind, cfg, bs, os_)
                d = m.forward_fast(scene, cfg)
                sig = np.sqrt(np.mean(np.abs(d) ** 2)) / 10 ** (snr / 20)
                nrng = np.random.default_rng(ns)
                d = d + sig * (nrng.normal(size=d.shape) + 1j * nrng.normal(size=d.shape)) / np.sqrt(2)
                rows.append(native_features(d, nx, ny)); lab.append(ci); split.append(sp)
    lab, split = np.array(lab), np.array(split)
    tr, te = split == "train", split == "test"
    out = {"run": f"{sid}@{r:g}m", "status": "POST_HOC"}
    variants = {"range_profile": lambda f: f[0], "range_profile+angle": lambda f: np.r_[f[0], f[1]],
                "range_profile+angle+absolute_power": lambda f: np.r_[f[0], f[1], f[2]]}
    for vname, sel in variants.items():
        X = np.stack([sel(f) for f in rows])
        for task, fy in (("a_anomaly", lambda y: (y > 0).astype(int)), ("b_weapon_vs_benign", lambda y: (y == 1).astype(int))):
            ytr, yte = fy(lab[tr]), fy(lab[te])
            s = fit_logreg(X[tr], ytr)(X[te])
            out[f"{task}:{vname}"] = {"auroc": auroc(s, yte), "ci95": boot_ci(s, yte)}
            if task == "b_weapon_vs_benign":
                lt = lab[te]
                out[f"{task}:{vname}"]["pairwise"] = {
                    f"vs_{classes[k]}": auroc(np.r_[s[lt == 1], s[lt == k]], np.r_[np.ones((lt == 1).sum()), np.zeros((lt == k).sum())])
                    for k in range(len(classes)) if k != 1}
    return out


def main_powerbank():
    """POST-HOC confounder check: add a 2.5 cm-thick metal power bank as a benign class."""
    classes = m.CLASSES + ("powerbank",)
    res = []
    for i, (sid, r) in enumerate([("A2", 0.5), ("A2", 1), ("A1", 0.5)]):
        o = run(sid, r, 100 + i, classes)
        res.append(o)
        k = "b_weapon_vs_benign:range_profile+angle+absolute_power"
        print(o["run"], round(o[k]["auroc"], 3), {a: round(b, 3) for a, b in o[k]["pairwise"].items()}, flush=True)
    Path("results/physics/posthoc_compact_powerbank.json").write_text(json.dumps(res, indent=1))


def main():
    res = []
    for i, (sid, r) in enumerate([(s, r) for s in ("A1", "A2") for r in (0.5, 1, 2, 3)]):
        o = run(sid, r, i)
        res.append(o)
        print(o["run"], {k: round(v["auroc"], 3) for k, v in o.items() if isinstance(v, dict)}, flush=True)
    p = Path("results/physics"); p.mkdir(parents=True, exist_ok=True)
    (p / "posthoc_compact_native.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    import sys
    main_powerbank() if "--powerbank" in sys.argv else main()
