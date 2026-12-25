#!/usr/bin/env python3
"""Study 4 Active 78 GHz D=2.0 m, R=8.0 m L2_deep sanity check (physics/PREREGISTRATION_STUDY4_D2_CNN_CHECK.md).

Regenerates exact Study 4 Part B D=2.0 m, R=8.0 m (0.77 cm resolution, 37.2 dB SNR, n_elem=38809, physics_metal_exact)
with matched-empty scenes for all rows, and evaluates L1_legacy, L1_signed, and 3-seed L2_deep on T1 and T0.
Never modifies results/physics/study4/. Supports --max-blocks 1 for initial timing/memory check.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import physics_metal_exact as pm_exact  # noqa: E402
from tools import physics_model as m  # noqa: E402
from tools import physics_study4 as s4  # noqa: E402
from tools import physics_study4_geometry as geo  # noqa: E402
from tools import physics_study9 as s9  # noqa: E402
from tools.uclm_baseline import auroc  # noqa: E402

D_M = 2.0
R_M = 8.0
IA_D2 = 1  # index of 2.0 m in s4.APERTURES = (1.0, 2.0)
IL_R8 = 2  # index of 8.0 m in s4.RANGES = (25.0, 15.0, 8.0)
POOL_SEED = 4000 + 10 * IA_D2 + IL_R8  # 4012
CACHE = ROOT / "cache/physics_study4_d2_cnn_check"
OUT = ROOT / "results/physics/study4_d2_cnn_check"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_ref_and_pool(cfg, cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ref_p = cache_dir / "ref_pool_D2_R8.npz"
    if ref_p.exists():
        z = np.load(ref_p)
        return float(z["ref"]), z["pool"]

    vals = []
    for k in range(s4.N_REF):
        ss = np.random.SeedSequence([s4.SEED_ROOT, 9, k]).spawn(2)
        body_seed = int(ss[0].generate_state(1)[0])
        yaw = np.random.default_rng(ss[1]).uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
        scene, _ = geo.make_scene_b("none", cfg, body_seed, 0, s4.MODES[0], yaw_deg=yaw)
        img0 = pm_exact.backproject_metal(pm_exact.forward_metal(scene, cfg), cfg)
        vals.append(s4.ref_level(img0, cfg)[0])
    ref = float(np.median(vals))

    rng = np.random.default_rng(POOL_SEED)
    shape = (len(cfg["freqs"]), len(cfg["elements"]))
    pool = np.stack([
        pm_exact.backproject_metal(
            ((rng.normal(size=shape) + 1j * rng.normal(size=shape)) / math.sqrt(2)).astype(np.complex64), cfg
        )
        for _ in range(s4.POOL_N)
    ])
    np.savez(ref_p, ref=np.float64(ref), pool=pool)
    log(f"Built D=2 R=8 ref={ref:.4g} and {s4.POOL_N}-image noise pool (seed {POOL_SEED}, n_elem={len(cfg['elements'])})")
    return ref, pool


def simulate_all(cache_dir=CACHE, n_train=s4.N_TRAIN, n_test=s4.N_TEST, max_blocks=None):
    s4.check_disk(cache_dir, "before Study 4 D=2.0 active CNN check")
    cfg = s4.b_cfg(D_M, R_M)
    snr = s4.b_snr(D_M, R_M)
    ref, pool = build_ref_and_pool(cfg, cache_dir)
    dx = m.C / s4.F_C * R_M / (2.0 * D_M)
    dil = min(dx, 0.3) + 2.0 * s4.REGION_HALF / (s4.N_OUT - 1)
    t_all = time.time()
    blocks_done = 0

    for ci, kind in enumerate(s4.CLASSES_B):
        modes = {sp: s4.modes_for(ci, sp, n) for sp, n in (("train", n_train), ("test", n_test))}
        for split, st, en in s4.block_list(n_train, n_test):
            if max_blocks is not None and blocks_done >= max_blocks:
                log(f"Stopped early at max_blocks={max_blocks} ({time.time() - t_all:.1f}s total)")
                return
            pf = Path(cache_dir) / "parts" / f"S4d2__D2R8__{kind}__{split}{st:03d}.npz"
            if pf.exists():
                blocks_done += 1
                continue
            pf.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            n_b = en - st
            L = np.zeros((n_b, s4.N_OUT, s4.N_OUT), np.float16)
            med = np.zeros(n_b, np.float32)
            Le = np.zeros_like(L)
            med_e = np.zeros_like(med)
            mask = np.zeros((n_b, s4.N_OUT, s4.N_OUT), bool)

            for idx_local, i in enumerate(range(st, en)):
                seed = s4.seed_for(4, ci, i, split)
                ss = np.random.SeedSequence(seed).spawn(4)
                body_seed, obj_seed, noise_seed, yaw_seed = (int(x.generate_state(1)[0]) for x in ss)
                ry = np.random.default_rng(yaw_seed)
                yaw = ry.uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
                jit = ry.uniform(-geo.YAW_LOOK_DEG, geo.YAW_LOOK_DEG, len(s4.RANGES))
                yaw_r8 = float(yaw + jit[IL_R8])
                perm = np.random.default_rng(noise_seed).permutation(s4.POOL_N)
                unit = pool[perm[IL_R8]]
                scale = ref / 10 ** (snr / 20.0) / (float(np.sqrt(np.mean(np.abs(unit) ** 2))) + 1e-30)

                mode = s4.MODES[modes[split][i]]
                scene, meta = geo.make_scene_b(kind, cfg, body_seed, obj_seed, mode, yaw_deg=yaw_r8)
                img0 = pm_exact.backproject_metal(pm_exact.forward_metal(scene, cfg), cfg)
                L[idx_local], med[idx_local] = s4.to_log(s4.resample(np.abs(img0 + scale * unit)))

                if kind != "none":
                    scene_e, _ = geo.make_scene_b(kind, cfg, body_seed, obj_seed, mode, yaw_deg=yaw_r8, include_object=False)
                    img_e = pm_exact.backproject_metal(pm_exact.forward_metal(scene_e, cfg), cfg)
                    Le[idx_local], med_e[idx_local] = s4.to_log(s4.resample(np.abs(img_e + scale * unit)))
                    if split == "test":
                        mask[idx_local] = s4.raster_mask(meta["footprint_xy"], dil)
                else:
                    Le[idx_local], med_e[idx_local] = L[idx_local], med[idx_local]

            tmp = pf.with_suffix(".tmp.npz")
            save = dict(L=L, med=med, mode=modes[split][st:en], split=split)
            if kind != "none":
                save.update(Le=Le, med_e=med_e)
            if split == "test":
                save["mask"] = mask
            np.savez_compressed(tmp, **save)
            tmp.rename(pf)
            blocks_done += 1
            free = s4.check_disk(cache_dir, f"after D2 {kind} {split}[{st}:{en}]")
            log(f"S4d2 {kind} {split}[{st}:{en}] done in {time.time() - t0:.1f}s (free {free:.0f} GB)")
    log(f"Study 4 D=2 R=8 simulation finished in {time.time() - t_all:.1f}s")


def evaluate_all(cache_dir=CACHE, out_dir=OUT, epochs=s9.CNN_EPOCHS):
    t_all = time.time()
    L_list, med_list, Le_list, mede_list, mask_te, modes_list, labels, splits = [], [], [], [], [], [], [], []
    for ci, kind in enumerate(s4.CLASSES_B):
        for split, st, en in s4.block_list(s4.N_TRAIN, s4.N_TEST):
            d = np.load(Path(cache_dir) / "parts" / f"S4d2__D2R8__{kind}__{split}{st:03d}.npz")
            L_list.append(d["L"])
            med_list.append(d["med"])
            Le_list.append(d["L"] if kind == "none" else d["Le"])
            mede_list.append(d["med"] if kind == "none" else d["med_e"])
            modes_list.append(d["mode"])
            if split == "test":
                mask_te.append(d["mask"])
            labels += [ci] * (en - st)
            splits += [split] * (en - st)

    L = np.concatenate(L_list).astype(np.float32)
    med = np.concatenate(med_list).astype(np.float32)
    Le = np.concatenate(Le_list).astype(np.float32)
    med_e = np.concatenate(mede_list).astype(np.float32)
    mask = np.concatenate(mask_te)
    modes_all = np.concatenate(modes_list)
    labels = np.array(labels)
    splits = np.array(splits)

    names = np.array(s4.CLASSES_B)[labels]
    roles = s4.split_roles(labels, splits, s4.N_TRAIN)
    te_rows = np.flatnonzero(splits == "test")
    fit, val, te = (roles == "fit"), (roles == "val"), (roles == "test")

    Lm_te = s4.masked_log(L[te_rows], med[te_rows], Le[te_rows], med_e[te_rows], mask)
    F_leg, Fm_leg, Fe_leg = s4.features_chunked(L), s4.features_chunked(Lm_te), s4.features_chunked(Le)
    F_sig, Fm_sig, Fe_sig = s9.features_signed_chunked(L), s9.features_signed_chunked(Lm_te), s9.features_signed_chunked(Le)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"preregistration": "physics/PREREGISTRATION_STUDY4_D2_CNN_CHECK.md", "config": "active_78G_D2_R8m", "tasks": {}}

    for task, is_t1 in (("T1", True), ("T0", False)):
        y = np.array([(c in s4.LONG_GUNS) if is_t1 else (c != "none") for c in names], dtype=int)
        yv, yte, nte, mte = y[val], y[te], names[te], modes_all[te_rows]

        lr1 = s4.fit_logreg_logit(F_leg[fit], y[fit])
        lr1_e = s4.fit_logreg_logit(Fe_leg[fit], y[fit])
        sc_leg = (lr1(F_leg[val]), lr1(F_leg[te]), lr1(Fm_leg), lr1(Fe_leg[te]))
        ct_leg = lr1_e(Fe_leg[te])

        lrs = s4.fit_logreg_logit(F_sig[fit], y[fit])
        lrs_e = s4.fit_logreg_logit(Fe_sig[fit], y[fit])
        sc_sig = (lrs(F_sig[val]), lrs(F_sig[te]), lrs(Fm_sig), lrs(Fe_sig[te]))
        ct_sig = lrs_e(Fe_sig[te])

        t0 = time.time()
        cnn = s9.fit_cnn_deep_ens(L[fit], y[fit], seeds=s9.CNN_SEEDS, epochs=epochs)
        sc_deep = (cnn(L[val]), cnn(L[te]), cnn(Lm_te), cnn(Le[te]))
        cnn_e = s9.fit_cnn_deep_ens(Le[fit], y[fit], seeds=s9.CNN_SEEDS, epochs=epochs)
        ct_deep = cnn_e(Le[te])
        log(f"Active 78G D=2 R=8 {task} L2_deep + empty done in {time.time() - t0:.1f}s: "
            f"AUROC={auroc(sc_deep[1], yte):.4f} ctrl={auroc(ct_deep, yte):.3f}")

        np.savez(
            out_dir / f"scores_active_D2_R8_{task}.npz",
            names_te=nte, modes_te=mte,
            L1_legacy_val=sc_leg[0], L1_legacy_te=sc_leg[1], L1_legacy_tem=sc_leg[2], L1_legacy_we=sc_leg[3], ctrl_L1_legacy_te=ct_leg,
            L1_signed_val=sc_sig[0], L1_signed_te=sc_sig[1], L1_signed_tem=sc_sig[2], L1_signed_we=sc_sig[3], ctrl_L1_signed_te=ct_sig,
            L2_deep_val=sc_deep[0], L2_deep_te=sc_deep[1], L2_deep_tem=sc_deep[2], L2_deep_we=sc_deep[3], ctrl_L2_deep_te=ct_deep,
        )
        res["tasks"][task] = {
            "L1_legacy": s9.finish_stage_s9(*sc_leg, ct_leg, yv, yte, nte, mte, is_t1=is_t1),
            "L1_signed": s9.finish_stage_s9(*sc_sig, ct_sig, yv, yte, nte, mte, is_t1=is_t1),
            "L2_deep": s9.finish_stage_s9(*sc_deep, ct_deep, yv, yte, nte, mte, is_t1=is_t1),
        }

    res["wall_seconds"] = round(time.time() - t_all, 1)
    s4.jdump(res, out_dir / "results_active_D2_R8.json")
    log("DONE Study 4 D=2 active CNN check: T1 L2_deep AUROC=%.4f maxFA=%.0f%%" % (
        res["tasks"]["T1"]["L2_deep"]["auroc"], 100 * res["tasks"]["T1"]["L2_deep"]["max_benign_false_alarm"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("sim", "eval", "all"))
    ap.add_argument("--epochs", type=int, default=s9.CNN_EPOCHS)
    ap.add_argument("--max-blocks", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd in ("sim", "all"):
        simulate_all(max_blocks=a.max_blocks)
    if a.cmd in ("eval", "all"):
        evaluate_all(epochs=a.epochs)


if __name__ == "__main__":
    main()
