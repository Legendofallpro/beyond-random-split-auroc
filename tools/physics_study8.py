#!/usr/bin/env python3
"""Desk study 8 driver (physics/PREREGISTRATION_STUDY8.md): passive 94 GHz with corrected two-path garment physics;
how much coat can the long-gun signal survive?

  python tools/physics_study8.py smoke --root DIR            # 2 + 2 draws per class, scratch only, no metric logged
  python tools/physics_study8.py run [--workers N]           # prints a cost projection, then simulates 3,200 draws (checkpointed, resumable)
  python tools/physics_study8.py evaluate                    # primary NETD 1 K + controls + sweep {0.5, 2} K, decision rules

Configurations (9): {outdoor D=1 m (primary), outdoor D=0.5 m, indoor D=1 m} x coat one-way power transmission a_coat in {0.9, 0.7, 0.5}.
Everything not changed by the preregistration is imported from tools/physics_study7.py (and study 4).

Model changes vs study 7 (see PREREGISTRATION_STUDY8.md):
  * base layer (a_base from study 7's base-loss draw) on torso, arms, legs; coat (a_coat) on torso and arms, every draw, both scenes;
  * two-path transfer for every facet:  E_in = a E + (1-a) F ;  T_out = a [(1-R) P + R E_in] + (1-a) F ,  F = 301 K, no garment reflection;
  * under-coat objects use the covered-region a = a_base a_coat; side_leg objects a = 1.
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
    from . import physics_study7 as s7
    from .physics_motion import rot_y, rotate_scene
    from .uclm_baseline import auroc
except ImportError:
    import physics_model as m
    import physics_study4 as s4
    import physics_study4_geometry as geo
    import physics_study7 as s7
    from physics_motion import rot_y, rotate_scene
    from uclm_baseline import auroc

# ---- fixed by the preregistration (physics/PREREGISTRATION_STUDY8.md) --------------------------
BAND = "94G"
F_HZ = 94e9
COAT_LEVELS = (0.9, 0.7, 0.5)                         # swept one-way coat power transmission a_coat
SETTINGS = (("outdoor", 1.0), ("outdoor", 0.5), ("indoor", 1.0))   # (scene, aperture D in m); first = primary
CONFIGS = tuple(f"{BAND}_D{D:g}_{sc}_a{a:g}" for sc, D in SETTINGS for a in COAT_LEVELS)
PRIMARY_SETTING = ("outdoor", 1.0)
F_GARMENT_K = 301.0                                   # garment emission temperature, both layers
RANGES = s7.RANGES
CLASSES_B, LONG_GUNS, MODES, UNDER_COAT = geo.CLASSES_B, geo.LONG_GUNS, geo.MODES, geo.UNDER_COAT
NETD_PRIMARY_K = 1.0
NETD_SWEEP_K = (0.5, 1.0, 2.0)
CTRL_LO, CTRL_HI = 0.40, 0.60                         # two-sided control window (masked and learnable-empty AUROC)
AUROC_MIN, FA_LIMIT, SENS_MIN = s4.AUROC_MIN, s4.FA_LIMIT, s4.SENS_MIN
N_TRAIN, N_TEST = s4.N_TRAIN, s4.N_TEST
CNN_SEEDS, CNN_EPOCHS = s4.CNN_SEEDS, s7.CNN_EPOCHS
N_OUT = s7.N_OUT
VERSION = "S8-1"
STAGES_SINGLE = tuple(f"{R:g}" for R in RANGES)       # "25", "15", "8"
STAGES_CUM = tuple("+".join(f"{RANGES[il]:g}" for il in st) for st in s4.FUSION_STAGES)   # "25", "25+15", "25+15+8"
# Primary-answer stage sets (the prereg's "stage at >= 15 m (single 15 m look or cumulative 25+15)" is read literally; see report)
GE15_LITERAL = (("single_look", "15"), ("cumulative", "25+15"))
GE15_WITH_25 = GE15_LITERAL + (("single_look", "25"),)
GE8_ANY = tuple(("single_look", s) for s in STAGES_SINGLE) + tuple(("cumulative", s) for s in STAGES_CUM[1:])

REAL = dict(cache=Path("cache/physics_study8"), out=Path("results/physics/study8"), log=Path("results/logs/physics_study8.log"))


def paths_for(root):
    if root is None:
        return dict(REAL)
    root = Path(root)
    return dict(cache=root / "cache", out=root / "results", log=root / "log.txt")


def log(msg):
    s4.log(msg)


def parse_config_id(cid):
    band, ap, sc, a = cid.split("_")
    return dict(id=cid, band=band, f_hz=BANDS_HZ[band], aperture_m=float(ap[1:]), scene=sc, a_coat=float(a[1:]))


BANDS_HZ = {BAND: F_HZ}


# ======================================================================================================
# 1. Two-path garment physics
# ======================================================================================================
def two_path_apparent_temp(e_env, refl, t_phys, a, f_garment=F_GARMENT_K):
    """Two-path transfer through a nonreflecting enclosing garment of one-way power transmission `a` (incoming = outgoing):
       E_in  = a E + (1 - a) F
       T_out = a [(1 - R) P + R E_in] + (1 - a) F
    `e_env` is the environment brightness in the facet's specular direction. For a == 1 this is exactly (1-R) P + R E (study 7, tau = 1)."""
    e_in = a * e_env + (1.0 - a) * f_garment
    t_surf = (1.0 - refl) * t_phys + refl * e_in
    return a * t_surf + (1.0 - a) * f_garment


def a_base_from_meta(meta, f_hz=F_HZ):
    """One-way base-layer power transmission from study 7's base-loss draw (study-4 clothing loss, 0.5x at 94 GHz)."""
    return 10.0 ** (-s7.one_way_loss_db(meta["cloth_2w_db"], f_hz) / 10.0)


def garment_layers(meta, a_coat):
    """The per-draw garment description. Depends only on the body draw and a_coat, never on the object."""
    return dict(a_base=a_base_from_meta(meta), a_coat=float(a_coat), f_k=F_GARMENT_K)


def facet_transmission(geom, meta, a_coat):
    """Per-facet one-way transmission a (F,). Skin: a_base on torso/arms/legs and a_coat additionally on torso+arms.
    Under-coat object facets: covered-region a = a_base a_coat. side_leg object facets: a = 1."""
    lay = garment_layers(meta, a_coat)
    is_obj = geom["is_obj"]
    a = np.empty(len(is_obj), dtype=np.float64)
    a[~is_obj] = lay["a_base"] * np.where(geom["covered_skin"][~is_obj], lay["a_coat"], 1.0)
    a[is_obj] = 1.0 if meta["mode"] == "side_leg" else lay["a_base"] * lay["a_coat"]
    return a


# ======================================================================================================
# 2. Facets (study 7's build_passive_facets plus a covered-skin label) and rendering
# ======================================================================================================
def build_passive_facets(kind, mode, body_seed, obj_seed, yaw_deg, range_m=15.0, include_object=True):
    """Identical to study 7's build_passive_facets (same draws, order, culling) and additionally returns
    geom['covered_skin'] (True for torso and arm skin facets, False for legs and objects)."""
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
        obj = geo.long_object(kind, o, geo.DIM_JITTER)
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
    geom = dict(cen=cen[vis], nrm=nrm[vis], uax=uax[vis], vax=vax[vis], su=su[vis], sv=sv[vis], ry=ry[vis],
                is_obj=is_obj[vis], refl_base=refl_base[vis], covered_skin=cov_all[vis])
    meta = dict(range_true=bm["range_true"], skin_refl_94=bm["skin_reflectance"], cloth_2w_db=bm["cloth_loss_db"],
                coat_2w_db=float(coat_2w_db), mode=mode, kind=kind if include_object else "none",
                footprint_xy=fp[:, :2] if len(fp) else np.zeros((0, 2)))
    return geom, meta


def eval_apparent_temp_on_winner_map(geom, meta, win_facet, scene_kind, a_coat, f_hz=F_HZ):
    """Apparent temperature T_app (240, 240) of the winner map for a coat transmission `a_coat` (two-path transfer)."""
    t_bg = s7.T_INDOOR_K if scene_kind == "indoor" else s7.T_GROUND_K
    ry, is_obj = geom["ry"], geom["is_obj"]
    refl = geom["refl_base"].copy()
    r_skin, _ = s7.skin_refl_and_emissivity(meta["skin_refl_94"], f_hz)
    refl[~is_obj] = r_skin
    t_phys = np.where(is_obj, s7.T_OBJ_SIDE_K if meta["mode"] == "side_leg" else s7.T_OBJ_COAT_K, s7.T_SKIN_K)
    a = facet_transmission(geom, meta, a_coat)
    e_env = s7.env_temperature(ry, scene_kind, f_hz)
    t_app = two_path_apparent_temp(e_env, refl, t_phys, a)
    grid = np.where(win_facet >= 0, t_app[np.maximum(win_facet, 0)], t_bg)
    return grid.astype(np.float64)


# ======================================================================================================
# 3. Simulation
# ======================================================================================================
class Ctx8(s7.Ctx7):
    def __init__(self, configs=CONFIGS, pool_n=s7.POOL_N):
        self.configs = list(configs)
        self.parsed = [parse_config_id(c) for c in self.configs]
        self.pool_n = pool_n
        self.pools = {}


def simulate_draw8(kind, mode, seed, ctx, with_empty=True):
    """One draw across all configs and the 3 looks. Seeds/yaws as study 7. Returns noise-free blurred resampled maps T0
    (nc, nl, 128, 128) for the object scene and T0_e for the matched empty scene (always computed here; the same body,
    same garment layers, no object), the test-mask and the mean footprint contrast."""
    ss = np.random.SeedSequence(seed).spawn(4)
    body_seed, obj_seed, noise_seed, yaw_seed = (int(x.generate_state(1)[0]) for x in ss)
    ry = np.random.default_rng(yaw_seed)
    yaw = ry.uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
    jit = ry.uniform(-geo.YAW_LOOK_DEG, geo.YAW_LOOK_DEG, len(RANGES))
    yaws = np.array([yaw + jit[il] for il in range(len(RANGES))], dtype=np.float32)

    nc, nl = len(ctx.configs), len(RANGES)
    T0 = np.zeros((nc, nl, N_OUT, N_OUT), dtype=np.float32)
    T0_e = np.zeros_like(T0)
    masks = np.zeros((nc, nl, N_OUT, N_OUT), dtype=bool)
    contrast_k = np.zeros((nc, nl), dtype=np.float32)

    for il, R in enumerate(RANGES):
        geom, meta = build_passive_facets(kind, mode, body_seed, obj_seed, float(yaws[il]), range_m=R, include_object=True)
        win = s7.zbuffer_winner_map(geom)
        if kind != "none":
            geom_e, meta_e = build_passive_facets(kind, mode, body_seed, obj_seed, float(yaws[il]), range_m=R, include_object=False)
            win_e = s7.zbuffer_winner_map(geom_e)
        else:
            geom_e, meta_e, win_e = geom, meta, win
        unb, unb_e = {}, {}
        for p in ctx.parsed:
            key = (p["scene"], p["a_coat"])
            if key not in unb:
                unb[key] = eval_apparent_temp_on_winner_map(geom, meta, win, p["scene"], p["a_coat"])
                unb_e[key] = unb[key] if kind == "none" else eval_apparent_temp_on_winner_map(geom_e, meta_e, win_e, p["scene"], p["a_coat"])
        for ic, p in enumerate(ctx.parsed):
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


# ---- cache layout and checkpointed simulation ---------------------------------------------------------
def part_path(cache, kind, split, st):
    return Path(cache) / "parts" / f"S8__{kind}__{split}{st:03d}.npz"


def _block_job(args):
    kind, ci, split, st, en, modes_block, configs, part, with_dummy = args
    ctx = Ctx8(configs)
    t0 = time.time()
    rows = [simulate_draw8(kind, MODES[modes_block[i - st]], s4.seed_for(4, ci, i, split), ctx) for i in range(st, en)]
    stack = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if kind == "none":
        stack.pop("T0_e")                       # identical to T0 for the no-object class; rebuilt at load time
    if split != "test":
        stack.pop("mask")                       # masks are only used on test rows
    tmp = Path(part).with_suffix(".tmp.npz")
    np.savez_compressed(tmp, mode=modes_block, index=np.arange(st, en), split=split, configs=np.array(configs),
                        version=VERSION, seconds=time.time() - t0, **stack)
    tmp.rename(part)
    return kind, split, st, en, time.time() - t0


def run_sim(P, configs, n_train, n_test, workers=1):
    cache = Path(P["cache"])
    s4.check_disk(cache, "before Study 8")
    t_all = time.time()
    jobs = []
    for ci, kind in enumerate(CLASSES_B):
        modes = {s: s4.modes_for(ci, s, n) for s, n in (("train", n_train), ("test", n_test))}
        for split, st, en in s4.block_list(n_train, n_test):
            part = part_path(cache, kind, split, st)
            if part.exists():
                z = np.load(part)
                if [str(x) for x in z["configs"]] != list(configs) or str(z["version"]) != VERSION:
                    raise SystemExit(f"ABORT: existing part {part} was produced with different configs/version; resume refused")
                continue
            part.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((kind, ci, split, st, en, modes[split][st:en], tuple(configs), part, None))
    log(f"Study 8 simulation: {len(jobs)} blocks to run, workers={workers}")
    last_class = None
    done = 0

    def report(res):
        nonlocal done, last_class
        kind, split, st, en, sec = res
        done += 1
        free = s4.check_disk(cache, f"after block {kind} {split}[{st}:{en}]")
        log(f"S8 {kind} {split}[{st}:{en}] done in {sec:.1f}s ({done}/{len(jobs)} blocks, free disk {free:.0f} GB)")

    if workers <= 1:
        for j in jobs:
            s4.check_disk(cache, f"before class {j[0]}")
            report(_block_job(j))
    else:
        ctxm = mp.get_context("spawn")
        with ctxm.Pool(workers) as pool:
            for res in pool.imap_unordered(_block_job, jobs):
                report(res)
    log(f"Study 8 simulation finished in {time.time() - t_all:.1f}s")


def sim_complete(cache, n_train, n_test):
    return all(part_path(cache, k, s, st).exists() for k in CLASSES_B for s, st, _ in s4.block_list(n_train, n_test))


def load_sim(cache, n_train, n_test, ic=None):
    """Small arrays for all configs; when `ic` is given also T0, T0_e (all rows) and mask (test rows) of that config only.
    Rows of the no-object class get T0_e = T0 and an all-False mask."""
    small = ("yaw", "noise_seed", "contrast_k", "mode")
    cols = {k: [] for k in small}
    big = {k: [] for k in ("T0", "T0_e")}
    mask_te = []
    labels, splits = [], []
    stored = None
    for ci, kind in enumerate(CLASSES_B):
        for split, st, en in s4.block_list(n_train, n_test):
            d = np.load(part_path(cache, kind, split, st))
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


def to_noisy_standardized(T0, T0_e, noise_seeds, pool, netd_k):
    """As study 7's to_noisy_standardized, but the matched-empty images are produced for EVERY row (needed for the learnable control),
    with the same noise field as the object image. Returns L, med, Le, med_e (all (N, nl, ...) / (N, nl))."""
    N, nl = T0.shape[:2]
    L = np.empty((N, nl, N_OUT, N_OUT), dtype=np.float16)
    Le = np.empty((N, nl, N_OUT, N_OUT), dtype=np.float16)
    med = np.empty((N, nl), dtype=np.float32)
    med_e = np.empty((N, nl), dtype=np.float32)
    pool_n = pool[0].shape[0]
    perms = np.array([np.random.default_rng(int(ns)).permutation(pool_n)[:nl] for ns in noise_seeds])
    for il in range(nl):
        noise = float(netd_k) * pool[il][perms[:, il]]
        noisy = T0[:, il] + noise
        m_il = np.median(noisy, axis=(1, 2))
        med[:, il] = m_il
        L[:, il] = ((noisy - m_il[:, None, None]) / s7.T_SCALE_K).astype(np.float16)
        noisy_e = T0_e[:, il] + noise
        me_il = np.median(noisy_e, axis=(1, 2))
        med_e[:, il] = me_il
        Le[:, il] = ((noisy_e - me_il[:, None, None]) / s7.T_SCALE_K).astype(np.float16)
    return L, med, Le, med_e


# ======================================================================================================
# 4. Evaluation: study-7 learners, two-sided masked control, learnable empty control, decision rules
# ======================================================================================================
def in_window(x):
    return bool(CTRL_LO <= x <= CTRL_HI)


def finish_stage(r, sv_ctrl_te, yte):
    """Apply the study-8 rules to a stage_result: core criteria (AUROC, sensitivity, false alarms) AND both controls in [0.40, 0.60]."""
    core = bool(r["auroc"] >= AUROC_MIN and r["max_benign_false_alarm"] <= FA_LIMIT and r["test_sensitivity_at_val_threshold"] >= SENS_MIN)
    r["detectable_study4_definition_with_one_sided_leak"] = bool(r.get("detectable", False))
    r["core_criteria_pass"] = core
    r["masked_auroc_in_window"] = in_window(r["leakage_masked_auroc"])
    if sv_ctrl_te is not None:
        r["empty_control_auroc"] = auroc(sv_ctrl_te, yte)
        r["empty_control_in_window"] = in_window(r["empty_control_auroc"])
    else:
        r["empty_control_auroc"], r["empty_control_in_window"] = None, None
    controls_ok = r["masked_auroc_in_window"] and (r["empty_control_in_window"] is not False)
    r["controls_ok"] = bool(controls_ok)
    r["flagged_invalid"] = bool(not controls_ok)
    r["detectable"] = bool(core and controls_ok and r["empty_control_in_window"] is not None)
    return r


def gun_breakdown(st, thr, yte, nte):
    """Rifle and shotgun separately: AUROC vs all benign test rows and sensitivity at the validation threshold."""
    benign = yte == 0
    out = {}
    for g in LONG_GUNS:
        sel = nte == g
        out[g] = {"auroc_vs_benign": auroc(np.r_[st[sel], st[benign]], np.r_[np.ones(sel.sum()), np.zeros(benign.sum())]),
                  "sensitivity": float((st[sel] >= thr).mean())}
    return out


def evaluate_config_netd(d, cid, netd_k, ctx, n_train, n_test, eval_cache_dir=None, smoke=False, tasks=("T1", "T0"), control=True):
    """Evaluate one configuration at NETD `netd_k`. `d` is load_sim(..., ic=...) output (config-sliced)."""
    p = parse_config_id(cid)
    pools = [ctx.pools[(p["band"], p["aperture_m"], float(R))] for R in RANGES]
    L, med, Le, med_e = to_noisy_standardized(d["T0"], d["T0_e"], d["noise_seed"], pools, netd_k)
    names = np.array(CLASSES_B)[d["labels"]]
    roles = s4.split_roles(d["labels"], d["splits"], n_train)
    te_rows = np.flatnonzero(d["splits"] == "test")
    modes_all = d["mode"]
    fit, val, te = (roles == "fit"), (roles == "val"), (roles == "test")
    task_fns = {"T1": (lambda c: c in LONG_GUNS), "T0": (lambda c: c != "none")}
    yT = {t: np.array([task_fns[t](c) for c in names]).astype(int) for t in tasks}

    scores, ctrl = {}, {}
    for il, R in enumerate(RANGES):
        L_il = L[:, il].astype(np.float32)
        Le_il = Le[:, il].astype(np.float32)
        F_il = s4.features_chunked(L_il)
        Lm_te = s7.masked_log_passive(L_il[te_rows], med[te_rows, il], Le[te_rows, il], med_e[te_rows, il], d["mask"][:, il])
        Fm_te = s4.features_chunked(Lm_te)
        Fe_il = None
        for task in tasks:
            y = yT[task]
            cf = None if (smoke or eval_cache_dir is None) else Path(eval_cache_dir) / f"scores_{cid}_dT{netd_k:g}_R{R:g}_{task}_ens{len(CNN_SEEDS)}.npz"
            want_ctrl = control and task == "T1"
            if cf is not None and cf.exists():
                z = np.load(cf)
                if (not want_ctrl) or "ctrl_image_L1_te" in z.files:
                    scores[(il, task)] = {k: (z[f"{k}_val"], z[f"{k}_te"], z[f"{k}_tem"]) for k in ("image_L1", "image_L2")}
                    if want_ctrl:
                        ctrl[(il, task)] = {k: z[f"ctrl_{k}_te"] for k in ("image_L1", "image_L2")}
                    continue
            lr = s4.fit_logreg_logit(F_il[fit], y[fit])
            cnn = s4.ensemble(lambda a, b, seed: s7.fit_cnn_fast(a, b, seed=seed, epochs=CNN_EPOCHS), L_il[fit], y[fit], seeds=CNN_SEEDS)
            sc = {"image_L1": (lr(F_il[val]), lr(F_il[te]), lr(Fm_te)), "image_L2": (cnn(L_il[val]), cnn(L_il[te]), cnn(Lm_te))}
            save = {f"{k}_{n}": v for k, t in sc.items() for n, v in zip(("val", "te", "tem"), t)}
            if want_ctrl:
                # Learnable empty control: the same recipe, trained on matched-EMPTY fit images labelled with the paired object's class,
                # scored on the matched-empty test images.
                if Fe_il is None:
                    Fe_il = s4.features_chunked(Le_il)
                lr_e = s4.fit_logreg_logit(Fe_il[fit], y[fit])
                cnn_e = s4.ensemble(lambda a, b, seed: s7.fit_cnn_fast(a, b, seed=seed, epochs=CNN_EPOCHS), Le_il[fit], y[fit], seeds=CNN_SEEDS)
                ctrl[(il, task)] = {"image_L1": lr_e(Fe_il[te]), "image_L2": cnn_e(Le_il[te])}
                save.update({f"ctrl_{k}_te": v for k, v in ctrl[(il, task)].items()})
            if cf is not None:
                cf.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cf, names_te=names[te], modes_te=modes_all[te_rows], **save)
            scores[(il, task)] = sc

    if smoke:
        for sc in scores.values():
            for k in ("image_L1", "image_L2"):
                assert all(np.isfinite(x).all() for x in sc[k])
        for sc in ctrl.values():
            assert all(np.isfinite(x).all() for x in sc.values())
        return {"ok": True}

    ares = {"config": cid, "netd_k": float(netd_k), "band": p["band"], "f_hz": p["f_hz"], "aperture_m": p["aperture_m"],
            "scene": p["scene"], "a_coat": p["a_coat"], "controls_run": bool(control), "single_look": {}, "cumulative": {}}
    for task in tasks:
        yv, yte, nte, mte = yT[task][val], yT[task][te], names[te], modes_all[te_rows]
        chosen, chosen_c = {}, {}
        for il, R in enumerate(RANGES):
            sc = scores[(il, task)]
            va1, va2 = auroc(sc["image_L1"][0], yv), auroc(sc["image_L2"][0], yv)
            lrn = "image_L2" if va2 > va1 else "image_L1"                      # ties to L1, as study 7
            chosen[il] = sc[lrn]
            cs = ctrl[(il, task)][lrn] if (il, task) in ctrl else None
            chosen_c[il] = cs
            r = s4.stage_result(*sc[lrn], yv, yte, nte, mte, task == "T1")
            r.update(learner=lrn, val_auroc_L1=va1, val_auroc_L2=va2)
            finish_stage(r, cs, yte)
            if task == "T1":
                r["by_gun"] = gun_breakdown(sc[lrn][1], r["val_threshold"], yte, nte)
            ares["single_look"].setdefault(f"{R:g}", {})[task] = r
        for stage in s4.FUSION_STAGES:
            fused = tuple(np.mean([chosen[il][j] for il in stage], axis=0) for j in range(3))
            fc = None if chosen_c[stage[0]] is None else np.mean([chosen_c[il] for il in stage], axis=0)
            r = s4.stage_result(*fused, yv, yte, nte, mte, task == "T1")
            finish_stage(r, fc, yte)
            if task == "T1":
                r["by_gun"] = gun_breakdown(fused[1], r["val_threshold"], yte, nte)
            ares["cumulative"].setdefault("+".join(f"{RANGES[il]:g}" for il in stage), {})[task] = r
    ares["answer"] = s4.answers(ares)
    if "T1" in tasks and control:
        bad = [f"{k}:{st}" for k in ("single_look", "cumulative") for st, v in ares[k].items() if v["T1"]["flagged_invalid"]]
        ares["config_flagged_invalid"] = bool(bad)
        ares["invalid_stages"] = bad
    return ares


def compute_contrast_diagnostics(d):
    """Mean object contrast (K) in the dilated footprint vs the matched empty scene, per config, class, mode and range (test rows)."""
    te_rows = np.flatnonzero(d["splits"] == "test")
    names_te = np.array(CLASSES_B)[d["labels"][te_rows]]
    modes_te = d["mode"][te_rows]
    ck = d["contrast_k"][te_rows]
    out = {}
    for ic, cid in enumerate(d["configs"]):
        out[cid] = {}
        for kind in CLASSES_B[1:]:
            out[cid][kind] = {}
            for mi, mname in enumerate(MODES):
                sel = (names_te == kind) & (modes_te == mi)
                if sel.any():
                    out[cid][kind][mname] = {f"{RANGES[il]:g}m": round(float(ck[sel, ic, il].mean()), 2) for il in range(len(RANGES))}
    return out


def primary_answer(res):
    """Outdoor D = 1 m: the lowest coat transmission at which a stage is detectable (all rules incl. both controls)."""
    sc, D = PRIMARY_SETTING
    levels = sorted(COAT_LEVELS)
    out = {"setting": f"{sc} D={D:g} m, NETD {NETD_PRIMARY_K:g} K", "levels_checked": levels, "sets": {}}
    for name, stages in (("ge15_literal_single15_or_cum25+15", GE15_LITERAL), ("ge15_incl_single25", GE15_WITH_25), ("ge8_any_stage", GE8_ANY)):
        passing = {}
        for a in levels:
            cid = f"{BAND}_D{D:g}_{sc}_a{a:g}"
            if cid not in res:
                continue
            passing[f"{a:g}"] = [f"{k}:{s}" for k, s in stages if res[cid][k][s]["T1"]["detectable"]]
        ok_levels = [float(a) for a, v in passing.items() if v]
        lowest = min(ok_levels) if ok_levels else None
        monotone = bool(ok_levels) and all((a in ok_levels) for a in levels if a >= lowest and f"{a:g}" in passing)
        out["sets"][name] = {"detectable_stages_by_a_coat": passing, "lowest_a_coat_passing": lowest, "monotone_in_a_coat": monotone}
    p09 = out["sets"]["ge8_any_stage"]["detectable_stages_by_a_coat"].get("0.9")
    out["supported_at_a_coat_0.9"] = bool(p09)
    out["verdict"] = ("corrected passive approach layer NOT SUPPORTED for concealed carry in this model (nothing detectable at a_coat = 0.9)"
                      if p09 is not None and not p09 else
                      ("see sets: threshold = lowest a_coat passing; conditional on the idealized model" if p09 else "a_coat 0.9 not evaluated"))
    return out


def evaluate_all(P, n_train, n_test, configs=None, sweep_controls=False, sweep_all_d1=False):
    t_all = time.time()
    cache = Path(P["cache"])
    meta_d = load_sim(cache, n_train, n_test)
    all_cfgs = meta_d["configs"]
    configs = list(configs) if configs else all_cfgs
    ctx = Ctx8(all_cfgs)
    ctx.ensure_pools()
    cd = Path(P["out"]) / "eval_cache"
    cd.mkdir(parents=True, exist_ok=True)
    primary, sweep = {}, {}
    for cid in configs:
        ic = all_cfgs.index(cid)
        p = parse_config_id(cid)
        t0 = time.time()
        d = load_sim(cache, n_train, n_test, ic=ic)
        ares = evaluate_config_netd(d, cid, NETD_PRIMARY_K, ctx, n_train, n_test, eval_cache_dir=cd)
        primary[cid] = ares
        s4.jdump(ares, Path(P["out"]) / f"{cid}_dT1.json")
        log(f"eval {cid} (dT=1.0 K) done in {time.time() - t0:.1f}s; invalid={ares.get('config_flagged_invalid')}; "
            f"detectable stages: single {ares['answer']['single_look']['detectable_stages']} cum {ares['answer']['cumulative']['detectable_stages']}")
        in_sweep = (sweep_all_d1 and p["aperture_m"] == 1.0) or ((p["scene"], p["aperture_m"]) == PRIMARY_SETTING)
        if in_sweep:
            sweep[cid] = {}
            for dt_k in NETD_SWEEP_K:
                if dt_k == NETD_PRIMARY_K:
                    a2 = ares
                else:
                    t1 = time.time()
                    a2 = evaluate_config_netd(d, cid, dt_k, ctx, n_train, n_test, eval_cache_dir=cd, tasks=("T1",), control=sweep_controls)
                    log(f"eval sweep {cid} (dT={dt_k:g} K) done in {time.time() - t1:.1f}s")
                keys = ("auroc", "max_benign_false_alarm", "test_sensitivity_at_val_threshold", "leakage_masked_auroc", "empty_control_auroc", "detectable")
                sweep[cid][f"dT_{dt_k:g}K"] = {f"{k}:{s}": {q: a2[k][s]["T1"].get(q) for q in keys}
                                              for k in ("single_look", "cumulative") for s in a2[k]}
        del d
    summary = {
        "meta": {"version": VERSION, "n_train": n_train, "n_test": n_test, "configs": configs, "ranges_m": list(RANGES),
                 "coat_levels": list(COAT_LEVELS), "netd_primary_k": NETD_PRIMARY_K, "netd_sweep_k": list(NETD_SWEEP_K),
                 "sweep_controls": bool(sweep_controls), "garment_F_K": F_GARMENT_K, "control_window": [CTRL_LO, CTRL_HI],
                 "seconds": time.time() - t_all},
        "primary_answer": primary_answer(primary) if all(f"{BAND}_D1_outdoor_a{a:g}" in primary for a in COAT_LEVELS) else None,
        "invalid_configurations": [c for c, r in primary.items() if r.get("config_flagged_invalid")],
        "primary_dT1K": primary,
        "netd_sensitivity_sweep": sweep,
        "contrast_diagnostics_K": None,
    }
    s4.jdump(summary, Path(P["out"]) / "study8.json")
    return summary


def contrast_from_cache(P, n_train, n_test):
    """Contrast diagnostics only need small arrays (contrast_k, labels, modes)."""
    d = load_sim(Path(P["cache"]), n_train, n_test)
    return compute_contrast_diagnostics(d)


# ======================================================================================================
# 5. Cost projection and smoke (Gate G2)
# ======================================================================================================
def n_cnn_fits(n_configs=len(CONFIGS), sweep_configs=len(COAT_LEVELS), control=True, sweep_controls=False):
    main = n_configs * len(RANGES) * (2 + (1 if control else 0)) * len(CNN_SEEDS)
    sw = sweep_configs * 2 * len(RANGES) * (1 + (1 if sweep_controls else 0)) * len(CNN_SEEDS)
    return main + sw


def bench_cnn(n=2240, epochs=CNN_EPOCHS):
    """Wall time of one fit_cnn_fast call at the real training size on synthetic random input (timing only, no metric)."""
    rng = np.random.default_rng(0)
    X = rng.normal(0, 0.3, size=(n, N_OUT, N_OUT)).astype(np.float32)
    y = (rng.random(n) < 0.25).astype(int)
    t0 = time.time()
    s7.fit_cnn_fast(X, y, seed=1, epochs=epochs)
    return time.time() - t0


def projection(sec_per_draw, cnn_sec, workers=1, n_cfg=len(CONFIGS)):
    n_draws = len(CLASSES_B) * (N_TRAIN + N_TEST)
    sim_h = sec_per_draw * n_draws / max(workers, 1) / 3600.0
    fits = n_cnn_fits(n_cfg, min(n_cfg, len(COAT_LEVELS)))
    cnn_h = fits * cnn_sec / 3600.0
    return dict(n_draws=n_draws, sim_hours=sim_h, cnn_fits=fits, cnn_sec_per_fit=cnn_sec, cnn_hours=cnn_h, total_hours=sim_h + cnn_h,
                workers=workers, exceeds_12h=bool(sim_h + cnn_h > 12.0))


def calibrate_sim(configs=CONFIGS, n=2):
    ctx = Ctx8(configs)
    t0 = time.time()
    for ci, kind in ((1, "rifle"), (3, "umbrella")):
        for i in range(n):
            simulate_draw8(kind, MODES[i % 3], s4.seed_for(4, ci, 9000 + i, "train"), ctx)
    return (time.time() - t0) / (2 * n)


def print_projection(spd, cnn_sec, workers):
    pr = projection(spd, cnn_sec, workers)
    log(f"Study 8 cost projection: sim {spd:.2f} s/draw x {pr['n_draws']} draws / {workers} worker(s) = {pr['sim_hours']:.2f} h; "
        f"CNN {pr['cnn_fits']} fits x {cnn_sec:.0f} s = {pr['cnn_hours']:.2f} h; total {pr['total_hours']:.2f} h"
        f"{'  (> 12 h: use a pod with the same code, stamped)' if pr['exceeds_12h'] else ''}")
    return pr


def tile_dataset8(d, reps):
    """Smoke only: repeat every class's train rows and test rows `reps` times so the learners have enough samples."""
    lab, sp = d["labels"], d["splits"]
    test_rank = np.cumsum(sp == "test") - 1
    rows = []
    for c in np.unique(lab):
        rows += [np.tile(np.flatnonzero((lab == c) & (sp == s_)), reps) for s_ in ("train", "test")]
    rows = np.concatenate(rows)
    new_te = rows[sp[rows] == "test"]
    out = {k: v[rows] for k, v in d.items() if k not in ("mask", "configs")}
    out["mask"] = d["mask"][test_rank[new_te]]
    out["configs"] = d["configs"]
    return out


def smoke(P, configs=CONFIGS, n=2, pool_n=8, reps=10, bench=True):
    log(f"Study 8 smoke: {n}+{n} draws per class, {len(configs)} configs, under {Path(P['out']).parent} (no metric is logged)")
    t0 = time.time()
    run_sim(P, configs, n, n)
    t_sim = time.time() - t0
    d0 = load_sim(P["cache"], n, n)
    assert d0["configs"] == list(configs)
    ctx = Ctx8(configs, pool_n=pool_n)
    ctx.ensure_pools()
    for ic, cid in enumerate(configs):
        d = load_sim(P["cache"], n, n, ic=ic)
        for k in ("T0", "T0_e", "contrast_k"):
            assert np.isfinite(d[k]).all(), f"non-finite values in {k}"
        tiled = tile_dataset8(d, reps)
        evaluate_config_netd(tiled, cid, NETD_PRIMARY_K, ctx, n * reps, n * reps, smoke=True)
    n_draws = len(CLASSES_B) * 2 * n
    spd = t_sim / n_draws
    cnn_sec = bench_cnn() if bench else float("nan")
    pr = projection(spd, cnn_sec if bench else 0.0)
    rep = {"n_draws_per_class_split": n, "configs_tested": list(configs), "smoke_sim_seconds": t_sim, "seconds_per_draw": spd,
           "cnn_seconds_per_fit_benchmark": cnn_sec, "projection": pr, "cache_bytes": sum(f.stat().st_size for f in Path(P["cache"]).rglob("*.npz"))}
    s4.jdump(rep, Path(P["out"]) / "smoke_report.json")
    log(f"Study 8 smoke finished in {time.time() - t0:.1f}s in total (simulation {t_sim:.1f}s); {spd:.2f} s/draw -> {pr['sim_hours']:.2f} h simulation, "
        f"{pr['cnn_hours']:.2f} h CNN ({pr['cnn_fits']} fits x {cnn_sec:.0f} s), total {pr['total_hours']:.2f} h")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("smoke", "run", "evaluate"))
    ap.add_argument("--config", action="append", choices=CONFIGS, help="subset of configs (default: all 9)")
    ap.add_argument("--root", help="write cache/results/log under this directory (required for smoke and reduced counts)")
    ap.add_argument("--smoke-draws", type=int, default=2)
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--n-test", type=int, default=N_TEST)
    ap.add_argument("--workers", type=int, default=1, help="processes for the simulation (spawn); default 1")
    ap.add_argument("--no-projection", action="store_true", help="skip the timing calibration printed before `run`")
    ap.add_argument("--sweep-controls", action="store_true", help="also run the learnable empty control in the NETD sweep")
    ap.add_argument("--sweep-all-d1", action="store_true", help="NETD sweep also for the indoor D=1 m configs (default: outdoor D=1 m only)")
    a = ap.parse_args(argv)
    reduced = (a.n_train, a.n_test) != (N_TRAIN, N_TEST) or a.cmd == "smoke" or a.config is not None
    if reduced and a.root is None:
        ap.error("--root is required for smoke, reduced draw counts, or --config subsets")
    P = paths_for(a.root)
    s4._LOG["path"] = P["log"]
    configs = tuple(a.config) if a.config else CONFIGS
    if a.cmd == "smoke":
        smoke(P, configs=configs, n=a.smoke_draws)
    elif a.cmd == "run":
        s4.check_disk(P["cache"], "before Study 8 run")
        if not a.no_projection:
            spd = calibrate_sim(configs)
            print_projection(spd, bench_cnn(), a.workers)
        run_sim(P, configs, a.n_train, a.n_test, workers=a.workers)
    elif a.cmd == "evaluate":
        if not sim_complete(P["cache"], a.n_train, a.n_test):
            raise SystemExit("ABORT: Study 8 cache is incomplete; run simulation first")
        summ = evaluate_all(P, a.n_train, a.n_test, configs=a.config, sweep_controls=a.sweep_controls, sweep_all_d1=a.sweep_all_d1)
        summ["contrast_diagnostics_K"] = contrast_from_cache(P, a.n_train, a.n_test)
        s4.jdump(summ, Path(P["out"]) / "study8.json")
        log(f"Study 8 primary answer: {json.dumps(summ['primary_answer'])}")


if __name__ == "__main__":
    main()
