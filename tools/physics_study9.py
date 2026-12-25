#!/usr/bin/env python3
"""Desk study 9 driver (physics/PREREGISTRATION_STUDY9.md):
  Part A: Learner (L1_legacy, L1_signed, L2_deep), polarity (HOT_ONLY / COLD_ONLY), and T0 / mask-dilation audit on Study 8 cache.
  Part B: Fresh simulation with realistic dielectric-balanced benign objects (8-class matched + 10-class extended with Study 5 confusers).
  Part C: Exact 2x2 Study 7 -> Study 8 mechanism ablation at a_coat = 0.7 (1-path vs 2-path x object-only coat vs coat-on-skin).

Never modifies any Study 1-8 cache, score file, JSON, or report.

Usage:
  python tools/physics_study9.py sim-partB [--workers 4]
  python tools/physics_study9.py sim-partC [--workers 4]
  python tools/physics_study9.py eval-partA
  python tools/physics_study9.py eval-partB
  python tools/physics_study9.py eval-partC
  python tools/physics_study9.py finalize
"""
import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

try:
    from . import physics_model as m
    from . import physics_study4 as s4
    from . import physics_study4_geometry as geo
    from . import physics_study5_geometry as s5
    from . import physics_study7 as s7
    from . import physics_study8 as s8
    from .physics_motion import rot_y, rotate_scene
    from .uclm_baseline import auroc
except ImportError:
    import physics_model as m
    import physics_study4 as s4
    import physics_study4_geometry as geo
    import physics_study5_geometry as s5
    import physics_study7 as s7
    import physics_study8 as s8
    from physics_motion import rot_y, rotate_scene
    from uclm_baseline import auroc

# ---- preregistered constants ---------------------------------------------------------------------
VERSION = "S9-1"
F_HZ = s8.F_HZ
F_GARMENT_K = s8.F_GARMENT_K
RANGES = s8.RANGES                                        # (25.0, 15.0, 8.0)
N_OUT = s8.N_OUT                                          # 128
N_TRAIN, N_TEST = s8.N_TRAIN, s8.N_TEST                   # 300, 100
MODES = s8.MODES
CLASSES_B = s8.CLASSES_B                                  # 8 core classes
EXTRA_CLASSES = ("guitar_case", "hockey_stick")
CLASSES_S9 = CLASSES_B + EXTRA_CLASSES                    # 10 classes
LONG_GUNS = s8.LONG_GUNS
NETD_K = 1.0
CNN_SEEDS = (2026, 2027, 2028)
CNN_EPOCHS = 30
CTRL_LO, CTRL_HI = 0.40, 0.60
AUROC_MIN, FA_LIMIT, SENS_MIN = s4.AUROC_MIN, s4.FA_LIMIT, s4.SENS_MIN

# Surface reflectances
POLY_R = geo.POLY_R                                       # 0.07
WOOD_R = geo.WOOD_R                                       # ~0.029
COMPOSITE_R = s5.COMPOSITE_R                              # 0.10
WATER_R = 0.40                                            # 94 GHz liquid-water normal Fresnel reflectance

# Config sets
PART_A_CONFIGS = ("94G_D1_outdoor_a0.9", "94G_D1_outdoor_a0.7", "94G_D1_outdoor_a0.5", "94G_D1_indoor_a0.9")
PART_B_CONFIGS = PART_A_CONFIGS
PART_C_CONFIGS = (
    "C00_1path_objOnly",
    "C10_2path_objOnly",
    "C01_1path_coatOnSkin",
    "C11_2path_coatOnSkin",
)
PART_C_A_COAT = 0.7

STAGES_SINGLE = tuple(f"{R:g}" for R in RANGES)
STAGES_CUM = tuple("+".join(f"{RANGES[il]:g}" for il in st) for st in s4.FUSION_STAGES)
GE15_LITERAL = (("single_look", "15"), ("cumulative", "25+15"))
GE15_WITH_25 = GE15_LITERAL + (("single_look", "25"),)
GE8_ANY = tuple(("single_look", s) for s in STAGES_SINGLE) + tuple(("cumulative", s) for s in STAGES_CUM[1:])

REAL = dict(
    s8_cache=Path("cache/physics_study8"),
    cache_b=Path("cache/physics_study9_partB"),
    cache_c=Path("cache/physics_study9_partC"),
    out=Path("results/physics/study9"),
    log=Path("results/logs/physics_study9.log"),
)


def paths_for(root):
    if root is None:
        return dict(REAL)
    root = Path(root)
    return dict(
        s8_cache=REAL["s8_cache"],
        cache_b=root / "cache_partB",
        cache_c=root / "cache_partC",
        out=root / "results",
        log=root / "log.txt",
    )


def log(msg):
    s4.log(msg)


# ======================================================================================================
# 1. Passive-appropriate learners: L1_signed (61 features) and L2_deep (unclipped 5-block BN CNN)
# ======================================================================================================
def features_signed(L):
    """61 rotation/translation-tolerant signed passive features covering both cold sky reflections and warm dielectric emission."""
    L = np.asarray(L, dtype=np.float32)
    n = len(L)
    flat = L.reshape(n, -1)
    hist_cold = np.stack([np.histogram(x, bins=12, range=(-16.0, -1.0))[0] for x in flat]) / flat.shape[1]
    hist_mid = np.stack([np.histogram(x, bins=16, range=(-1.0, 3.0))[0] for x in flat]) / flat.shape[1]
    q = np.percentile(flat, [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100], axis=1).T
    F = np.abs(np.fft.fftshift(np.fft.fft2(L - L.mean(axis=(1, 2), keepdims=True)), axes=(1, 2))) ** 2
    h, w = L.shape[1:]
    yy, xx = np.indices((h, w))
    rr = np.hypot(yy - h // 2, xx - w // 2)
    edges = np.linspace(0, rr.max() + 1e-9, 9)
    psd = np.stack([np.log1p(F[:, (rr >= a) & (rr < b)].mean(1)) for a, b in zip(edges[:-1], edges[1:])], 1)
    area_cold = np.stack([(flat < t).mean(1) for t in (-6.0, -3.0, -1.5, -0.5)], 1)
    area_hot = np.stack([(flat > t).mean(1) for t in (0.3, 0.6, 1.0, 1.5)], 1)

    def _inertia(x, wgt):
        s = wgt.sum() + 1e-9
        cy, cx = (yy * wgt).sum() / s, (xx * wgt).sum() / s
        cov = np.array([
            [((yy - cy) ** 2 * wgt).sum(), ((yy - cy) * (xx - cx) * wgt).sum()],
            [((yy - cy) * (xx - cx) * wgt).sum(), ((xx - cx) ** 2 * wgt).sum()],
        ]) / s
        ev = np.sqrt(np.clip(np.sort(np.linalg.eigvalsh(cov))[::-1], 0.0, None))
        return [ev[0], ev[1], ev[1] / (ev[0] + 1e-9)]

    shape_cold, shape_hot = [], []
    for x in L:
        p10, p90 = np.percentile(x, [10, 90])
        shape_cold.append(_inertia(x, np.clip(p10 - x, 0.0, None)))
        shape_hot.append(_inertia(x, np.clip(x - p90, 0.0, None)))
    return np.concatenate([
        hist_cold, hist_mid, q, psd, area_cold, area_hot,
        np.array(shape_cold), np.array(shape_hot),
    ], axis=1).astype(np.float64)


def features_signed_chunked(L, chunk=256):
    return np.concatenate([features_signed(L[i:i + chunk]) for i in range(0, len(L), chunk)], axis=0)


def fit_cnn_deep(Ltr, ytr, seed=2026, epochs=CNN_EPOCHS, batch_size=64):
    """Unclipped 5-block BatchNorm CNN with horizontal-only flip and CosineAnnealingLR (returns pre-sigmoid logits)."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Ltr))
    nv = max(1, len(idx) // 5)
    va, tr = idx[:nv], idx[nv:]
    dev = "cuda" if torch.cuda.is_available() else ("mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu")
    nn = torch.nn

    def block(i, o, pool=True):
        layers = [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
        if pool:
            layers.append(nn.MaxPool2d(2))
        return layers

    net = nn.Sequential(
        *block(1, 16, True),
        *block(16, 32, True),
        *block(32, 64, True),
        *block(64, 128, True),
        *block(128, 128, False),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(0.2),
        nn.Linear(128, 1),
    ).to(dev)

    X_np = np.asarray(Ltr, dtype=np.float32)[:, None]
    X = torch.from_numpy(X_np).to(dev)
    Y = torch.tensor(ytr, dtype=torch.float32, device=dev)
    pw = torch.tensor(float((ytr[tr] == 0).sum() / max((ytr[tr] == 1).sum(), 1)), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    best = (-1.0, None)
    g = torch.Generator().manual_seed(seed)

    def _eval_batch(Xt):
        outs = []
        with torch.no_grad():
            for i in range(0, len(Xt), 256):
                outs.append(net(Xt[i:i + 256]).squeeze(1).cpu().numpy())
        return np.concatenate(outs)

    for _ in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        for i in range(0, len(perm), batch_size):
            b = perm[i:i + batch_size]
            xb = X[b]
            if torch.rand(1, generator=g).item() < 0.5:
                xb = xb.flip(3)  # horizontal flip ONLY (preserves sky-up / ground-down geometry)
            loss = lossf(net(xb).squeeze(1), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        v_logits = _eval_batch(X[va])
        v = auroc(v_logits, ytr[va]) if 0 < ytr[va].sum() < len(va) else 0.5
        if v > best[0]:
            best = (v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()})

    if best[1] is not None:
        net.load_state_dict({k: t.to(dev) for k, t in best[1].items()})
    net.eval()

    def predict(L):
        L_arr = np.asarray(L, dtype=np.float32)[:, None]
        outs = []
        with torch.no_grad():
            for i in range(0, len(L_arr), 256):
                xb = torch.from_numpy(L_arr[i:i + 256]).to(dev)
                outs.append(net(xb).squeeze(1).cpu().numpy())
        return np.concatenate(outs).astype(np.float64)

    return predict


def fit_cnn_deep_ens(Ltr, ytr, seeds=CNN_SEEDS, epochs=CNN_EPOCHS):
    members = [fit_cnn_deep(Ltr, ytr, seed=sd, epochs=epochs) for sd in seeds]
    return lambda L: np.mean([f(L) for f in members], axis=0)


# ======================================================================================================
# 2. Part B geometry: realistic dielectric-balanced benign objects (guns bit-identical to Study 4/7/8)
# ======================================================================================================
def long_object_s9(kind, rng, obj_seed, jitter=geo.DIM_JITTER):
    """Realistic benign materials while keeping rifle & shotgun bit-identical to geo.long_object.
    Material choices draw from an independent deterministic stream SeedSequence([obj_seed, 901]),
    so geometry, RNG state for place_long, and object poses on classes 0..7 are bit-identical to Study 8."""
    if kind in EXTRA_CLASSES:
        obj = s5.long_object_s5(kind, rng, jitter)
        obj["material_variant"] = "study5_default"
        return obj
    obj = geo.long_object(kind, rng, jitter)
    if kind in LONG_GUNS:
        obj["material_variant"] = "study4_gun_unchanged"
        return obj

    mat_rng = np.random.default_rng(np.random.SeedSequence([int(obj_seed), 901]))
    u = float(mat_rng.random())

    if kind == "umbrella":
        if u < 0.5:
            # Wrap rib bundle with a folded polyester/nylon canopy cylinder (r=2.0 cm), leaving shaft/tip & handle exposed
            ribs = obj["cyls"][2:]
            r_cx = float(np.mean([c["c"][0] for c in ribs]))
            r_L = float(ribs[0]["L"])
            obj["cyls"].append(geo._cyl(0.020, r_L, (r_cx, 0.0, 0.0), refl=POLY_R, metal=False))
            obj["material_variant"] = "sleeved_canopy"
        else:
            obj["material_variant"] = "bare_ribs"
    elif kind == "crutch":
        # Forearm cuff is always polymer/padded (never bare aluminum)
        for fc in obj["faces"]:
            fc["refl"] = POLY_R
            fc["metal"] = False
        if u < 0.5:
            obj["cyls"][0]["refl"] = WOOD_R
            obj["cyls"][0]["metal"] = False
            obj["material_variant"] = "wood_poly_cuff"
        else:
            obj["material_variant"] = "alum_poly_cuff"
    elif kind == "tripod":
        if u < 0.5:
            for fc in obj["faces"]:
                fc["refl"] = POLY_R
                fc["metal"] = False
            obj["material_variant"] = "alum_poly_head"
        else:
            for cy in obj["cyls"]:
                cy["refl"] = COMPOSITE_R
                cy["metal"] = False
            obj["material_variant"] = "composite_metal_head"
    elif kind == "laptop":
        if u < 0.5:
            for fc in obj["faces"]:
                fc["refl"] = POLY_R
                fc["metal"] = False
            obj["material_variant"] = "polymer_shell"
        else:
            obj["material_variant"] = "metal_shell"
    elif kind == "water_bottle":
        if u < 0.5:
            obj["material_variant"] = "stainless"
        elif u < 0.75:
            obj["cyls"][0]["refl"] = POLY_R
            obj["cyls"][0]["metal"] = False
            obj["material_variant"] = "polymer_insulated"
        else:
            obj["cyls"][0]["refl"] = WATER_R
            obj["cyls"][0]["metal"] = False
            obj["material_variant"] = "water_filled_plastic"
    return obj


def build_passive_facets_s9(kind, mode, body_seed, obj_seed, yaw_deg, range_m=15.0, include_object=True):
    """Same as Study 8 build_passive_facets, using long_object_s9 for Part B."""
    cfg_dummy = dict(f_c=s4.F_C, range=float(range_m), scene_half=s7.REGION_HALF)
    body, bm = geo.make_body_full(cfg_dummy, body_seed)
    ns = bm["n_skin"]
    skin_arr = [a[:ns].copy() for a in body]
    covered = np.zeros(ns, dtype=bool)
    for name, (i0, i1) in bm["part_ranges"].items():
        if name == "torso" or name.startswith("arm"):
            covered[i0:i1] = True

    obj_arrs, fp = [], np.zeros((0, 3))
    coat_2w_db = 0.0
    obj_refl = []
    if kind != "none" and include_object:
        o = np.random.default_rng(obj_seed)
        obj = long_object_s9(kind, o, obj_seed, geo.DIM_JITTER)
        G, P0, coat_2w_db = geo.place_long(kind, mode, bm, obj["standoff"], o)
        obj_arrs, fp, _ = geo.build_object_facets(obj, G, P0, s4.F_C, o)
        for cy in obj["cyls"]:
            obj_refl.append(float(cy["refl"]))
        for fc in obj["faces"]:
            obj_refl.append(float(fc["refl"]))

    axis_z, ang = bm["axis_z"], math.radians(yaw_deg)
    if ang != 0.0:
        skin_arr = rotate_scene(skin_arr, ang, axis_z)
        obj_arrs = [rotate_scene(list(a), ang, axis_z) for a in obj_arrs]
        fp = rot_y(fp, ang, axis_z) if len(fp) else fp

    parts = [skin_arr] + [list(a) for a in obj_arrs]
    cen = np.concatenate([p[0] for p in parts])
    nrm = np.concatenate([p[1] for p in parts])
    uax = np.concatenate([p[2] for p in parts])
    vax = np.concatenate([p[3] for p in parts])
    su = np.concatenate([p[4] for p in parts])
    sv = np.concatenate([p[5] for p in parts])

    is_obj = np.zeros(len(cen), dtype=bool)
    refl_base = np.zeros(len(cen), dtype=np.float64)
    refl_base[:ns] = bm["skin_reflectance"]
    cov_all = np.zeros(len(cen), dtype=bool)
    cov_all[:ns] = covered
    idx0 = ns
    for a, r_part in zip(obj_arrs, obj_refl):
        m_len = len(a[0])
        is_obj[idx0:idx0 + m_len] = True
        refl_base[idx0:idx0 + m_len] = r_part
        idx0 += m_len

    _, ry, cos_ob = s7.specular_reflection_dir(cen, nrm)
    vis = cos_ob > 0.0
    geom = dict(
        cen=cen[vis], nrm=nrm[vis], uax=uax[vis], vax=vax[vis], su=su[vis], sv=sv[vis],
        ry=ry[vis], is_obj=is_obj[vis], refl_base=refl_base[vis], covered_skin=cov_all[vis],
    )
    meta = dict(
        range_true=bm["range_true"], skin_refl_94=bm["skin_reflectance"],
        cloth_2w_db=bm["cloth_loss_db"], coat_2w_db=float(coat_2w_db),
        mode=mode, kind=kind if include_object else "none",
        footprint_xy=fp[:, :2] if len(fp) else np.zeros((0, 2)),
    )
    return geom, meta


# ======================================================================================================
# 3. Part C 2x2 radiative transfer ablation (1-path vs 2-path x object-only vs coat-on-skin)
# ======================================================================================================
def apparent_temp_ablation(geom, meta, win_facet, two_path, coat_on_skin, a_coat=PART_C_A_COAT, scene_kind="outdoor"):
    """Evaluate 240x240 apparent temperature for one cell of the 2x2 Study 7 -> Study 8 ablation (F=301 K, r_cloth=0)."""
    t_bg = s7.T_INDOOR_K if scene_kind == "indoor" else s7.T_GROUND_K
    ry, is_obj = geom["ry"], geom["is_obj"]
    refl = geom["refl_base"].copy()
    r_skin, _ = s7.skin_refl_and_emissivity(meta["skin_refl_94"], F_HZ)
    refl[~is_obj] = r_skin
    t_phys = np.where(is_obj, s7.T_OBJ_SIDE_K if meta["mode"] == "side_leg" else s7.T_OBJ_COAT_K, s7.T_SKIN_K)

    a_base = s8.a_base_from_meta(meta, F_HZ)
    a = np.empty(len(is_obj), dtype=np.float64)
    if coat_on_skin:
        a[~is_obj] = a_base * np.where(geom["covered_skin"][~is_obj], float(a_coat), 1.0)
    else:
        a[~is_obj] = a_base
    a[is_obj] = 1.0 if meta["mode"] == "side_leg" else a_base * float(a_coat)

    e_env = s7.env_temperature(ry, scene_kind, F_HZ)
    if two_path:
        t_app = s8.two_path_apparent_temp(e_env, refl, t_phys, a, f_garment=F_GARMENT_K)
    else:
        t_surf = (1.0 - refl) * t_phys + refl * e_env
        t_app = a * t_surf + (1.0 - a) * F_GARMENT_K
    grid = np.where(win_facet >= 0, t_app[np.maximum(win_facet, 0)], t_bg)
    return grid.astype(np.float64)


def parse_partc_cell(cid):
    mapping = {
        "C00_1path_objOnly": (False, False),
        "C10_2path_objOnly": (True, False),
        "C01_1path_coatOnSkin": (False, True),
        "C11_2path_coatOnSkin": (True, True),
    }
    return mapping[cid]


# ======================================================================================================
# 4. Simulation engines for Part B and Part C (checkpointed, resumable, 4 workers)
# ======================================================================================================
def simulate_draw_partB(kind, mode, seed, configs=PART_B_CONFIGS):
    parsed = [s8.parse_config_id(c) for c in configs]
    ss = np.random.SeedSequence(seed).spawn(4)
    body_seed, obj_seed, noise_seed, yaw_seed = (int(x.generate_state(1)[0]) for x in ss)
    ry = np.random.default_rng(yaw_seed)
    yaw = ry.uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
    jit = ry.uniform(-geo.YAW_LOOK_DEG, geo.YAW_LOOK_DEG, len(RANGES))
    yaws = np.array([yaw + jit[il] for il in range(len(RANGES))], dtype=np.float32)

    nc, nl = len(configs), len(RANGES)
    T0 = np.zeros((nc, nl, N_OUT, N_OUT), dtype=np.float32)
    T0_e = np.zeros_like(T0)
    masks = np.zeros((nc, nl, N_OUT, N_OUT), dtype=bool)
    contrast_k = np.zeros((nc, nl), dtype=np.float32)

    for il, R in enumerate(RANGES):
        geom, meta = build_passive_facets_s9(kind, mode, body_seed, obj_seed, float(yaws[il]), range_m=R, include_object=True)
        win = s7.zbuffer_winner_map(geom)
        if kind != "none":
            geom_e, meta_e = build_passive_facets_s9(kind, mode, body_seed, obj_seed, float(yaws[il]), range_m=R, include_object=False)
            win_e = s7.zbuffer_winner_map(geom_e)
        else:
            geom_e, meta_e, win_e = geom, meta, win

        unb, unb_e = {}, {}
        for p in parsed:
            key = (p["scene"], p["a_coat"])
            if key not in unb:
                unb[key] = s8.eval_apparent_temp_on_winner_map(geom, meta, win, p["scene"], p["a_coat"])
                unb_e[key] = unb[key] if kind == "none" else s8.eval_apparent_temp_on_winner_map(geom_e, meta_e, win_e, p["scene"], p["a_coat"])

        for ic, p in enumerate(parsed):
            key = (p["scene"], p["a_coat"])
            bg_t = s7.T_INDOOR_K if p["scene"] == "indoor" else s7.T_GROUND_K
            _, H = s7.psf_and_fft(p["f_hz"], p["aperture_m"], R)
            b_img = s4.resample(s7.convolve_psf(unb[key], H, bg_t), N_OUT)
            T0[ic, il] = b_img.astype(np.float32)
            be_img = b_img if kind == "none" else s4.resample(s7.convolve_psf(unb_e[key], H, bg_t), N_OUT)
            T0_e[ic, il] = be_img.astype(np.float32)
            if kind != "none":
                dx_passive = (m.C / p["f_hz"]) * R / p["aperture_m"]
                dil = min(dx_passive, 0.3) + 2 * s7.REGION_HALF / (N_OUT - 1)
                mask = s4.raster_mask(meta["footprint_xy"], dil)
                masks[ic, il] = mask
                if mask.any():
                    contrast_k[ic, il] = float(np.mean(b_img[mask] - be_img[mask]))
    return dict(T0=T0, T0_e=T0_e, mask=masks, yaw=yaws, noise_seed=np.int64(noise_seed), contrast_k=contrast_k)


def simulate_draw_partC(kind, mode, seed, configs=PART_C_CONFIGS):
    ss = np.random.SeedSequence(seed).spawn(4)
    body_seed, obj_seed, noise_seed, yaw_seed = (int(x.generate_state(1)[0]) for x in ss)
    ry = np.random.default_rng(yaw_seed)
    yaw = ry.uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
    jit = ry.uniform(-geo.YAW_LOOK_DEG, geo.YAW_LOOK_DEG, len(RANGES))
    yaws = np.array([yaw + jit[il] for il in range(len(RANGES))], dtype=np.float32)

    nc, nl = len(configs), len(RANGES)
    T0 = np.zeros((nc, nl, N_OUT, N_OUT), dtype=np.float32)
    T0_e = np.zeros_like(T0)
    masks = np.zeros((nc, nl, N_OUT, N_OUT), dtype=bool)
    contrast_k = np.zeros((nc, nl), dtype=np.float32)

    for il, R in enumerate(RANGES):
        geom, meta = s8.build_passive_facets(kind, mode, body_seed, obj_seed, float(yaws[il]), range_m=R, include_object=True)
        win = s7.zbuffer_winner_map(geom)
        if kind != "none":
            geom_e, meta_e = s8.build_passive_facets(kind, mode, body_seed, obj_seed, float(yaws[il]), range_m=R, include_object=False)
            win_e = s7.zbuffer_winner_map(geom_e)
        else:
            geom_e, meta_e, win_e = geom, meta, win

        _, H = s7.psf_and_fft(F_HZ, 1.0, R)
        dx_passive = (m.C / F_HZ) * R / 1.0
        dil = min(dx_passive, 0.3) + 2 * s7.REGION_HALF / (N_OUT - 1)
        mask = s4.raster_mask(meta["footprint_xy"], dil) if kind != "none" else np.zeros((N_OUT, N_OUT), dtype=bool)
        bg_t = s7.T_GROUND_K

        for ic, cid in enumerate(configs):
            two_path, coat_on_skin = parse_partc_cell(cid)
            unb = apparent_temp_ablation(geom, meta, win, two_path, coat_on_skin, a_coat=PART_C_A_COAT)
            unb_e = unb if kind == "none" else apparent_temp_ablation(geom_e, meta_e, win_e, two_path, coat_on_skin, a_coat=PART_C_A_COAT)
            b_img = s4.resample(s7.convolve_psf(unb, H, bg_t), N_OUT)
            T0[ic, il] = b_img.astype(np.float32)
            be_img = b_img if kind == "none" else s4.resample(s7.convolve_psf(unb_e, H, bg_t), N_OUT)
            T0_e[ic, il] = be_img.astype(np.float32)
            if kind != "none":
                masks[ic, il] = mask
                if mask.any():
                    contrast_k[ic, il] = float(np.mean(b_img[mask] - be_img[mask]))
    return dict(T0=T0, T0_e=T0_e, mask=masks, yaw=yaws, noise_seed=np.int64(noise_seed), contrast_k=contrast_k)


def part_file(cache, tag, kind, split, st):
    return Path(cache) / "parts" / f"{tag}__{kind}__{split}{st:03d}.npz"


def _sim_block_job(args):
    tag, kind, ci, split, st, en, modes_block, configs, pfile = args
    t0 = time.time()
    fn = simulate_draw_partB if tag == "S9B" else simulate_draw_partC
    rows = [fn(kind, MODES[modes_block[i - st]], s4.seed_for(4, ci, i, split), configs=configs) for i in range(st, en)]
    stack = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if kind == "none":
        stack.pop("T0_e")
    if split != "test":
        stack.pop("mask")
    tmp = Path(pfile).with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, mode=modes_block, index=np.arange(st, en), split=split,
        configs=np.array(configs), version=VERSION, seconds=time.time() - t0, **stack,
    )
    tmp.rename(pfile)
    return tag, kind, split, st, en, time.time() - t0


def run_sim_generic(cache, tag, classes, configs, n_train=N_TRAIN, n_test=N_TEST, workers=4):
    cache = Path(cache)
    s4.check_disk(cache, f"before {tag}")
    t_all = time.time()
    jobs = []
    for ci, kind in enumerate(classes):
        modes = {s: s4.modes_for(ci, s, n) for s, n in (("train", n_train), ("test", n_test))}
        for split, st, en in s4.block_list(n_train, n_test):
            pf = part_file(cache, tag, kind, split, st)
            if pf.exists():
                z = np.load(pf)
                if [str(x) for x in z["configs"]] != list(configs) or str(z["version"]) != VERSION:
                    raise SystemExit(f"ABORT: existing {pf} differs in configs/version")
                continue
            pf.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((tag, kind, ci, split, st, en, modes[split][st:en], tuple(configs), pf))
    log(f"{tag} simulation: {len(jobs)} blocks to run, workers={workers}")
    done = 0

    def report(res):
        nonlocal done
        tg, kind, split, st, en, sec = res
        done += 1
        free = s4.check_disk(cache, f"after {tg} {kind} {split}[{st}:{en}]")
        log(f"{tg} {kind} {split}[{st}:{en}] done in {sec:.1f}s ({done}/{len(jobs)}, free {free:.0f} GB)")

    if workers <= 1:
        for j in jobs:
            report(_sim_block_job(j))
    else:
        ctxm = mp.get_context("spawn")
        with ctxm.Pool(workers) as pool:
            for res in pool.imap_unordered(_sim_block_job, jobs):
                report(res)
    log(f"{tag} simulation finished in {time.time() - t_all:.1f}s")


def load_sim_generic(cache, tag, classes, n_train=N_TRAIN, n_test=N_TEST, ic=None):
    small = ("yaw", "noise_seed", "contrast_k", "mode")
    cols = {k: [] for k in small}
    big = {k: [] for k in ("T0", "T0_e")}
    mask_te = []
    labels, splits = [], []
    stored = None
    for ci, kind in enumerate(classes):
        for split, st, en in s4.block_list(n_train, n_test):
            d = np.load(part_file(cache, tag, kind, split, st))
            if stored is None:
                stored = [str(x) for x in d["configs"]]
            for k in small:
                cols[k].append(d[k])
            if ic is not None:
                t0 = d["T0"][:, ic]
                big["T0"].append(t0)
                big["T0_e"].append(t0 if kind == "none" else d["T0_e"][:, ic])
                if split == "test":
                    mask_te.append(np.zeros(t0.shape, dtype=bool) if kind == "none" else d["mask"][:, ic])
            labels += [ci] * (en - st)
            splits += [split] * (en - st)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    if ic is not None:
        out["T0"], out["T0_e"] = np.concatenate(big["T0"]), np.concatenate(big["T0_e"])
        out["mask"] = np.concatenate(mask_te)
    out["labels"], out["splits"], out["configs"] = np.array(labels), np.array(splits), stored
    return out


# ======================================================================================================
# 5. Mask dilation, scoring, and Study-9 decision logic
# ======================================================================================================
def dilate_masks_by_m(masks, extra_m, half=s7.REGION_HALF):
    """Expand boolean masks (N, H, W) by a disk of radius `extra_m` (in metres)."""
    if extra_m <= 0.0:
        return masks.copy()
    N, H, W = masks.shape
    pitch = 2.0 * half / (H - 1)
    r = int(math.ceil(extra_m / pitch))
    out = masks.copy()
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if (di * pitch) ** 2 + (dj * pitch) ** 2 <= extra_m ** 2 + 1e-12:
                out[:, max(0, di):H + min(0, di), max(0, dj):W + min(0, dj)] |= (
                    masks[:, max(0, -di):H - max(0, di), max(0, -dj):W - max(0, dj)]
                )
    return out


def in_window(x):
    return bool(CTRL_LO <= x <= CTRL_HI)


def finish_stage_s9(sv, st, sm1, sw, s_ctrl, yv, yte, nte, mte, is_t1=True):
    """Compute all Study-9 metrics and decision flags for one stage."""
    r = s4.stage_result(sv, st, sm1, yv, yte, nte, mte, is_t1)
    core = bool(
        r["auroc"] >= AUROC_MIN
        and r["max_benign_false_alarm"] <= FA_LIMIT
        and r["test_sensitivity_at_val_threshold"] >= SENS_MIN
    )
    r["core_criteria_pass"] = core
    r["masked_1x_auroc"] = r["leakage_masked_auroc"]
    r["masked_1x_in_window"] = in_window(r["masked_1x_auroc"])
    r["whole_empty_auroc"] = auroc(sw, yte)
    r["whole_empty_in_window"] = in_window(r["whole_empty_auroc"])
    if s_ctrl is not None:
        r["learnable_empty_auroc"] = auroc(s_ctrl, yte)
        r["learnable_empty_in_window"] = in_window(r["learnable_empty_auroc"])
    else:
        r["learnable_empty_auroc"] = None
        r["learnable_empty_in_window"] = None
    exact_ctrls_ok = bool(r["whole_empty_in_window"] and (r["learnable_empty_in_window"] is True))
    r["exact_controls_ok"] = exact_ctrls_ok
    r["flagged_invalid"] = bool(not exact_ctrls_ok)
    r["detectable"] = bool(core and exact_ctrls_ok)
    if is_t1:
        r["by_gun"] = s8.gun_breakdown(st, r["val_threshold"], yte, nte)
    return r


def _eval_block(
    L, med, Le, med_e, mask, labels, splits, modes_all, classes,
    tag_prefix, cache_dir, task="T1", learners=("L1_legacy", "L1_signed", "L2_deep"),
    transform_fn=None, epochs=CNN_EPOCHS,
):
    """Fit/load all requested learners + learnable-empty controls per range; return complete stage summaries."""
    names = np.array(classes)[labels]
    roles = s4.split_roles(labels, splits, N_TRAIN)
    te_rows = np.flatnonzero(splits == "test")
    fit, val, te = (roles == "fit"), (roles == "val"), (roles == "test")
    is_t1 = (task == "T1")
    y = np.array([(c in LONG_GUNS) if is_t1 else (c != "none") for c in names], dtype=int)
    yv, yte, nte, mte = y[val], y[te], names[te], modes_all[te_rows]

    scores = {}
    ctrls = {}
    for il, R in enumerate(RANGES):
        L_il = L[:, il].astype(np.float32)
        Le_il = Le[:, il].astype(np.float32)
        Lm_te = s7.masked_log_passive(L_il[te_rows], med[te_rows, il], Le_il[te_rows], med_e[te_rows, il], mask[:, il])
        if transform_fn is not None:
            L_il = transform_fn(L_il)
            Le_il = transform_fn(Le_il)
            Lm_te = transform_fn(Lm_te)

        cf = Path(cache_dir) / f"scores_{tag_prefix}_R{R:g}_{task}.npz"
        have_all = False
        if cf.exists():
            z = np.load(cf)
            if all(f"{lrn}_te" in z.files and f"ctrl_{lrn}_te" in z.files for lrn in learners):
                scores[il] = {lrn: (z[f"{lrn}_val"], z[f"{lrn}_te"], z[f"{lrn}_tem"], z[f"{lrn}_we"]) for lrn in learners}
                ctrls[il] = {lrn: z[f"ctrl_{lrn}_te"] for lrn in learners}
                have_all = True
        if have_all:
            continue

        sc, ct = {}, {}
        if "L1_legacy" in learners:
            F_il = s4.features_chunked(L_il)
            Fm_te = s4.features_chunked(Lm_te)
            Fe_il = s4.features_chunked(Le_il)
            lr = s4.fit_logreg_logit(F_il[fit], y[fit])
            sc["L1_legacy"] = (lr(F_il[val]), lr(F_il[te]), lr(Fm_te), lr(Fe_il[te]))
            lr_e = s4.fit_logreg_logit(Fe_il[fit], y[fit])
            ct["L1_legacy"] = lr_e(Fe_il[te])

        if "L1_signed" in learners:
            Fs_il = features_signed_chunked(L_il)
            Fsm_te = features_signed_chunked(Lm_te)
            Fse_il = features_signed_chunked(Le_il)
            lrs = s4.fit_logreg_logit(Fs_il[fit], y[fit])
            sc["L1_signed"] = (lrs(Fs_il[val]), lrs(Fs_il[te]), lrs(Fsm_te), lrs(Fse_il[te]))
            lrs_e = s4.fit_logreg_logit(Fse_il[fit], y[fit])
            ct["L1_signed"] = lrs_e(Fse_il[te])

        if "L2_deep" in learners:
            t0 = time.time()
            cnn = fit_cnn_deep_ens(L_il[fit], y[fit], seeds=CNN_SEEDS, epochs=epochs)
            sc["L2_deep"] = (cnn(L_il[val]), cnn(L_il[te]), cnn(Lm_te), cnn(Le_il[te]))
            cnn_e = fit_cnn_deep_ens(Le_il[fit], y[fit], seeds=CNN_SEEDS, epochs=epochs)
            ct["L2_deep"] = cnn_e(Le_il[te])
            log(f"  {tag_prefix} R={R:g} {task} L2_deep + empty done in {time.time() - t0:.1f}s: "
                f"AUROC={auroc(sc['L2_deep'][1], yte):.4f} ctrl={auroc(ct['L2_deep'], yte):.3f}")

        cf.parent.mkdir(parents=True, exist_ok=True)
        save = {f"{lrn}_{k}": v for lrn, tup in sc.items() for k, v in zip(("val", "te", "tem", "we"), tup)}
        save.update({f"ctrl_{lrn}_te": v for lrn, v in ct.items()})
        np.savez(cf, names_te=nte, modes_te=mte, classes=np.array(classes), **save)
        scores[il], ctrls[il] = sc, ct

    # Summarize per-learner and chosen-passive ({L1_signed, L2_deep}) across single looks and cumulative stages
    out = {"by_learner": {}, "chosen_passive": {"single_look": {}, "cumulative": {}}}
    for lrn in learners:
        lr_res = {"single_look": {}, "cumulative": {}}
        for il, R in enumerate(RANGES):
            sv, st, sm1, sw = scores[il][lrn]
            lr_res["single_look"][f"{R:g}"] = finish_stage_s9(sv, st, sm1, sw, ctrls[il][lrn], yv, yte, nte, mte, is_t1=is_t1)
        for stage in s4.FUSION_STAGES:
            fused = tuple(np.mean([scores[il][lrn][j] for il in stage], axis=0) for j in range(4))
            fc = np.mean([ctrls[il][lrn] for il in stage], axis=0)
            st_name = "+".join(f"{RANGES[il]:g}" for il in stage)
            lr_res["cumulative"][st_name] = finish_stage_s9(*fused, fc, yv, yte, nte, mte, is_t1=is_t1)
        out["by_learner"][lrn] = lr_res

    # Chosen passive learner per range: L2_deep if val_auroc > L1_signed else L1_signed
    passive_cands = [k for k in ("L1_signed", "L2_deep") if k in learners]
    if passive_cands:
        chosen_sc, chosen_ct = {}, {}
        for il, R in enumerate(RANGES):
            if "L1_signed" in passive_cands and "L2_deep" in passive_cands:
                va1 = auroc(scores[il]["L1_signed"][0], yv)
                va2 = auroc(scores[il]["L2_deep"][0], yv)
                pick = "L2_deep" if va2 > va1 else "L1_signed"
            else:
                pick = passive_cands[0]
                va1 = auroc(scores[il][pick][0], yv)
                va2 = va1
            chosen_sc[il] = scores[il][pick]
            chosen_ct[il] = ctrls[il][pick]
            r = finish_stage_s9(*chosen_sc[il], chosen_ct[il], yv, yte, nte, mte, is_t1=is_t1)
            r["learner"] = pick
            r["val_auroc_L1_signed"] = va1
            r["val_auroc_L2_deep"] = va2
            out["chosen_passive"]["single_look"][f"{R:g}"] = r
        for stage in s4.FUSION_STAGES:
            fused = tuple(np.mean([chosen_sc[il][j] for il in stage], axis=0) for j in range(4))
            fc = np.mean([chosen_ct[il] for il in stage], axis=0)
            st_name = "+".join(f"{RANGES[il]:g}" for il in stage)
            out["chosen_passive"]["cumulative"][st_name] = finish_stage_s9(*fused, fc, yv, yte, nte, mte, is_t1=is_t1)
    return out


def primary_threshold_summary(by_cfg, coats=(0.9, 0.7, 0.5), prefix="94G_D1_outdoor_a"):
    out = {"levels_checked": sorted(coats), "sets": {}}
    for name, stages in (("ge15_literal", GE15_LITERAL), ("ge15_incl_25", GE15_WITH_25), ("ge8_any_stage", GE8_ANY)):
        passing = {}
        for a in sorted(coats):
            cid = f"{prefix}{a:g}"
            if cid not in by_cfg:
                continue
            cp = by_cfg[cid]["chosen_passive"]
            passing[f"{a:g}"] = [f"{k}:{s}" for k, s in stages if cp[k][s]["detectable"]]
        ok = [float(a) for a, v in passing.items() if v]
        out["sets"][name] = {
            "detectable_stages_by_a_coat": passing,
            "lowest_a_coat_passing": min(ok) if ok else None,
        }
    p09 = out["sets"]["ge8_any_stage"]["detectable_stages_by_a_coat"].get("0.9")
    out["supported_at_a_coat_0.9"] = bool(p09)
    return out


# ======================================================================================================
# 6. Part A, Part B, Part C top-level evaluation runners
# ======================================================================================================
def _get_pools_d1():
    ctx = s8.Ctx8(PART_A_CONFIGS)
    ctx.ensure_pools()
    return [ctx.pools[("94G", 1.0, float(R))] for R in RANGES]


def eval_partA(P, epochs=CNN_EPOCHS):
    t_all = time.time()
    s8_cache = Path(P["s8_cache"])
    cd = Path(P["out"]) / "eval_cache"
    pools = _get_pools_d1()
    meta_d = s8.load_sim(s8_cache, N_TRAIN, N_TEST)
    all_cfgs = meta_d["configs"]

    configs_res = {}
    polarity_res = {}
    t0_audit = {}

    for cid in PART_A_CONFIGS:
        ic = all_cfgs.index(cid)
        d = s8.load_sim(s8_cache, N_TRAIN, N_TEST, ic=ic)
        L, med, Le, med_e = s8.to_noisy_standardized(d["T0"], d["T0_e"], d["noise_seed"], pools, NETD_K)
        log(f"Part A: evaluating {cid} on exact Study 8 cache")
        configs_res[cid] = _eval_block(
            L, med, Le, med_e, d["mask"], d["labels"], d["splits"], d["mode"], CLASSES_B,
            f"partA_{cid}", cd, task="T1", learners=("L1_legacy", "L1_signed", "L2_deep"), epochs=epochs,
        )

        if cid == "94G_D1_outdoor_a0.9":
            # Polarity ablation: HOT_ONLY vs COLD_ONLY
            for pname, tfn in (("HOT_ONLY", lambda x: np.maximum(x, 0.0)), ("COLD_ONLY", lambda x: np.minimum(x, 0.0))):
                log(f"Part A polarity ablation: {pname} on {cid}")
                polarity_res[pname] = _eval_block(
                    L, med, Le, med_e, d["mask"], d["labels"], d["splits"], d["mode"], CLASSES_B,
                    f"partA_{cid}_{pname}", cd, task="T1", learners=("L1_signed", "L2_deep"),
                    transform_fn=tfn, epochs=epochs,
                )

            # T0 & mask-dilation audit (1x, 2x, 3x, whole_empty, learnable_empty)
            log(f"Part A T0 & mask-dilation audit on {cid}")
            t0_main = _eval_block(
                L, med, Le, med_e, d["mask"], d["labels"], d["splits"], d["mode"], CLASSES_B,
                f"partA_{cid}_T0audit", cd, task="T0", learners=("L1_legacy", "L1_signed", "L2_deep"), epochs=epochs,
            )
            # Re-score L1_legacy and L1_signed across mask dilations 1x, 2x, 3x + outside-mask residual K
            te_rows = np.flatnonzero(d["splits"] == "test")
            names = np.array(CLASSES_B)[d["labels"]]
            roles = s4.split_roles(d["labels"], d["splits"], N_TRAIN)
            fit, te = (roles == "fit"), (roles == "test")
            y0 = (names != "none").astype(int)
            y1 = np.isin(names, LONG_GUNS).astype(int)
            nonempty_te = names[te] != "none"

            dil_audit = {}
            for il, R in enumerate(RANGES):
                dx_p = (m.C / F_HZ) * R / 1.0
                L_il = L[:, il].astype(np.float32)
                Le_il = Le[:, il].astype(np.float32)
                F_il = s4.features_chunked(L_il)
                lr0 = s4.fit_logreg_logit(F_il[fit], y0[fit])
                lr1 = s4.fit_logreg_logit(F_il[fit], y1[fit])
                Fs_il = features_signed_chunked(L_il)
                lrs0 = s4.fit_logreg_logit(Fs_il[fit], y0[fit])
                lrs1 = s4.fit_logreg_logit(Fs_il[fit], y1[fit])

                row = {}
                for mult in (1, 2, 3):
                    mk = dilate_masks_by_m(d["mask"][:, il], (mult - 1) * dx_p)
                    diff_out = np.abs(d["T0"][te_rows, il] - d["T0_e"][te_rows, il])
                    max_out_k = float(np.where(~mk, diff_out, 0.0)[nonempty_te].max())
                    mean_out_k = float(np.where(~mk, diff_out, 0.0)[nonempty_te].mean())
                    Lm = s7.masked_log_passive(L_il[te_rows], med[te_rows, il], Le_il[te_rows], med_e[te_rows, il], mk)
                    Fm = s4.features_chunked(Lm)
                    Fsm = features_signed_chunked(Lm)
                    row[f"mask_{mult}x"] = {
                        "mask_fraction_nonempty": float(mk[nonempty_te].mean()),
                        "max_abs_outside_mask_K": max_out_k,
                        "mean_abs_outside_mask_K": mean_out_k,
                        "T0_L1_legacy_masked_auroc": auroc(lr0(Fm), y0[te]),
                        "T1_L1_legacy_masked_auroc": auroc(lr1(Fm), y1[te]),
                        "T0_L1_signed_masked_auroc": auroc(lrs0(Fsm), y0[te]),
                        "T1_L1_signed_masked_auroc": auroc(lrs1(Fsm), y1[te]),
                    }
                Fe_te = s4.features_chunked(Le_il[te_rows])
                Fse_te = features_signed_chunked(Le_il[te_rows])
                row["whole_empty_Le"] = {
                    "T0_L1_legacy_auroc": auroc(lr0(Fe_te), y0[te]),
                    "T1_L1_legacy_auroc": auroc(lr1(Fe_te), y1[te]),
                    "T0_L1_signed_auroc": auroc(lrs0(Fse_te), y0[te]),
                    "T1_L1_signed_auroc": auroc(lrs1(Fse_te), y1[te]),
                }
                dil_audit[f"{R:g}m"] = row
            t0_audit = {"T0_learners": t0_main, "mask_dilation_audit": dil_audit}
        del d

    out = {
        "meta": {"version": VERSION, "source_cache": str(s8_cache), "configs": list(PART_A_CONFIGS), "seconds": time.time() - t_all},
        "primary_summary": primary_threshold_summary(configs_res),
        "configs": configs_res,
        "polarity_ablation_a0.9": polarity_res,
        "t0_and_mask_dilation_audit_a0.9": t0_audit,
    }
    s4.jdump(out, Path(P["out"]) / "partA.json")
    log(f"Part A finished in {time.time() - t_all:.1f}s")
    return out


def eval_partB(P, epochs=CNN_EPOCHS):
    t_all = time.time()
    cache = Path(P["cache_b"])
    cd = Path(P["out"]) / "eval_cache"
    pools = _get_pools_d1()

    res8, res10 = {}, {}
    contrast8, contrast10 = {}, {}
    for ic, cid in enumerate(PART_B_CONFIGS):
        d10 = load_sim_generic(cache, "S9B", CLASSES_S9, N_TRAIN, N_TEST, ic=ic)
        L10, med10, Le10, med_e10 = s8.to_noisy_standardized(d10["T0"], d10["T0_e"], d10["noise_seed"], pools, NETD_K)

        # Slice exact 8-class matched subset (classes 0..7)
        sel8 = d10["labels"] < len(CLASSES_B)
        te_all = np.flatnonzero(d10["splits"] == "test")
        sel8_te = d10["labels"][te_all] < len(CLASSES_B)

        log(f"Part B (8-class matched): evaluating {cid}")
        res8[cid] = _eval_block(
            L10[sel8], med10[sel8], Le10[sel8], med_e10[sel8], d10["mask"][sel8_te],
            d10["labels"][sel8], d10["splits"][sel8], d10["mode"][sel8], CLASSES_B,
            f"partB8_{cid}", cd, task="T1", learners=("L1_legacy", "L1_signed", "L2_deep"), epochs=epochs,
        )

        log(f"Part B (10-class extended): evaluating {cid}")
        res10[cid] = _eval_block(
            L10, med10, Le10, med_e10, d10["mask"],
            d10["labels"], d10["splits"], d10["mode"], CLASSES_S9,
            f"partB10_{cid}", cd, task="T1", learners=("L1_legacy", "L1_signed", "L2_deep"), epochs=epochs,
        )

        # Contrast diagnostics on test rows
        names_te = np.array(CLASSES_S9)[d10["labels"][te_all]]
        modes_te = d10["mode"][te_all]
        ck_te = d10["contrast_k"][te_all, ic]
        c_dict = {}
        for kind in CLASSES_S9[1:]:
            c_dict[kind] = {}
            for mi, mn in enumerate(MODES):
                s = (names_te == kind) & (modes_te == mi)
                if s.any():
                    c_dict[kind][mn] = {f"{RANGES[il]:g}m": round(float(ck_te[s, il].mean()), 2) for il in range(len(RANGES))}
        contrast10[cid] = c_dict
        contrast8[cid] = {k: c_dict[k] for k in CLASSES_B[1:]}
        del d10, L10, Le10

    out8 = {
        "meta": {"version": VERSION, "classes": list(CLASSES_B), "configs": list(PART_B_CONFIGS), "seconds": time.time() - t_all},
        "primary_summary": primary_threshold_summary(res8),
        "configs": res8,
        "contrast_diagnostics_K": contrast8,
    }
    out10 = {
        "meta": {"version": VERSION, "classes": list(CLASSES_S9), "configs": list(PART_B_CONFIGS), "seconds": time.time() - t_all},
        "primary_summary": primary_threshold_summary(res10),
        "configs": res10,
        "contrast_diagnostics_K": contrast10,
    }
    s4.jdump(out8, Path(P["out"]) / "partB_8class.json")
    s4.jdump(out10, Path(P["out"]) / "partB_10class.json")
    log(f"Part B finished in {time.time() - t_all:.1f}s")
    return out8, out10


def eval_partC(P, epochs=CNN_EPOCHS):
    t_all = time.time()
    cache = Path(P["cache_c"])
    cd = Path(P["out"]) / "eval_cache"
    pools = _get_pools_d1()

    cells = {}
    contrast = {}
    for ic, cid in enumerate(PART_C_CONFIGS):
        d = load_sim_generic(cache, "S9C", CLASSES_B, N_TRAIN, N_TEST, ic=ic)
        L, med, Le, med_e = s8.to_noisy_standardized(d["T0"], d["T0_e"], d["noise_seed"], pools, NETD_K)
        log(f"Part C (2x2 ablation): evaluating {cid}")
        cells[cid] = _eval_block(
            L, med, Le, med_e, d["mask"], d["labels"], d["splits"], d["mode"], CLASSES_B,
            f"partC_{cid}", cd, task="T1", learners=("L1_legacy", "L1_signed", "L2_deep"), epochs=epochs,
        )
        te_all = np.flatnonzero(d["splits"] == "test")
        names_te = np.array(CLASSES_B)[d["labels"][te_all]]
        modes_te = d["mode"][te_all]
        ck_te = d["contrast_k"][te_all, ic]
        c_dict = {}
        for kind in CLASSES_B[1:]:
            c_dict[kind] = {}
            for mi, mn in enumerate(MODES):
                s = (names_te == kind) & (modes_te == mi)
                if s.any():
                    c_dict[kind][mn] = {f"{RANGES[il]:g}m": round(float(ck_te[s, il].mean()), 2) for il in range(len(RANGES))}
        contrast[cid] = c_dict
        del d, L, Le

    # Causal decomposition summary on cumulative 25+15+8
    decomp = {}
    for lrn in ("L1_legacy", "L1_signed", "L2_deep"):
        vals = {c: cells[c]["by_learner"][lrn]["cumulative"]["25+15+8"] for c in PART_C_CONFIGS}
        a00, a10, a01, a11 = (vals[c]["auroc"] for c in PART_C_CONFIGS)
        f00, f10, f01, f11 = (vals[c]["max_benign_false_alarm"] for c in PART_C_CONFIGS)
        decomp[lrn] = {
            "auroc": {"C00": a00, "C10": a10, "C01": a01, "C11": a11},
            "max_FA": {"C00": f00, "C10": f10, "C01": f01, "C11": f11},
            "effect_2path_given_objOnly_auroc": a10 - a00,
            "effect_coatOnSkin_given_1path_auroc": a01 - a00,
            "effect_2path_given_coatOnSkin_auroc": a11 - a01,
            "effect_coatOnSkin_given_2path_auroc": a11 - a10,
            "interaction_auroc": (a11 - a10) - (a01 - a00),
            "total_drop_auroc": a11 - a00,
            "total_change_max_FA": f11 - f00,
        }

    out = {
        "meta": {"version": VERSION, "a_coat": PART_C_A_COAT, "cells": list(PART_C_CONFIGS), "seconds": time.time() - t_all},
        "decomposition_cum_25_15_8": decomp,
        "cells": cells,
        "contrast_diagnostics_K": contrast,
    }
    s4.jdump(out, Path(P["out"]) / "partC_ablation.json")
    log(f"Part C finished in {time.time() - t_all:.1f}s")
    return out


def finalize_study9(P):
    out_dir = Path(P["out"])
    pa = json.loads((out_dir / "partA.json").read_text()) if (out_dir / "partA.json").exists() else None
    pb8 = json.loads((out_dir / "partB_8class.json").read_text()) if (out_dir / "partB_8class.json").exists() else None
    pb10 = json.loads((out_dir / "partB_10class.json").read_text()) if (out_dir / "partB_10class.json").exists() else None
    pc = json.loads((out_dir / "partC_ablation.json").read_text()) if (out_dir / "partC_ablation.json").exists() else None
    summary = {
        "meta": {"version": VERSION, "preregistration": "physics/PREREGISTRATION_STUDY9.md"},
        "partA_summary": pa["primary_summary"] if pa else None,
        "partB_8class_summary": pb8["primary_summary"] if pb8 else None,
        "partB_10class_summary": pb10["primary_summary"] if pb10 else None,
        "partC_decomposition": pc["decomposition_cum_25_15_8"] if pc else None,
    }
    s4.jdump(summary, out_dir / "study9.json")
    log("Study 9 finalized: " + json.dumps(summary))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("sim-partB", "sim-partC", "eval-partA", "eval-partB", "eval-partC", "finalize"))
    ap.add_argument("--root", help="scratch root directory (default: real paths)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=CNN_EPOCHS)
    a = ap.parse_args(argv)
    P = paths_for(a.root)
    s4._LOG["path"] = P["log"]
    if a.cmd == "sim-partB":
        run_sim_generic(P["cache_b"], "S9B", CLASSES_S9, PART_B_CONFIGS, workers=a.workers)
    elif a.cmd == "sim-partC":
        run_sim_generic(P["cache_c"], "S9C", CLASSES_B, PART_C_CONFIGS, workers=a.workers)
    elif a.cmd == "eval-partA":
        eval_partA(P, epochs=a.epochs)
    elif a.cmd == "eval-partB":
        eval_partB(P, epochs=a.epochs)
    elif a.cmd == "eval-partC":
        eval_partC(P, epochs=a.epochs)
    elif a.cmd == "finalize":
        finalize_study9(P)


if __name__ == "__main__":
    main()
