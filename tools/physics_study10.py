#!/usr/bin/env python3
"""Desk Study 10 driver (physics/PREREGISTRATION_STUDY10.md):
  Part A: NETD sensitivity sweep ({0.5, 1.0, 2.0} K) on Study 9 Part B cache (a_coat in {0.9, 0.7}, 8- and 10-class).
  Part B: Deployment & realism stress test at a_coat=0.9 (D=0.5m, overcast, heavy cloud, canopy, gait+crowd,
          thermal+wrinkle planar cavity, and combined realism_all; 10-class matched & 12-class extended).

Usage:
  .venv/bin/python -m tools.physics_study10 sim [--workers 4]
  .venv/bin/python -m tools.physics_study10 eval
  .venv/bin/python -m tools.physics_study10 all [--workers 4]
"""
import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

try:
    from . import passive_transfer_reference as ptr
    from . import physics_model as m
    from . import physics_study4 as s4
    from . import physics_study4_geometry as geo
    from . import physics_study5_geometry as s5
    from . import physics_study7 as s7
    from . import physics_study8 as s8
    from . import physics_study9 as s9
    from .physics_motion import rot_y, rotate_scene
    from .uclm_baseline import auroc
except ImportError:
    import passive_transfer_reference as ptr
    import physics_model as m
    import physics_study4 as s4
    import physics_study4_geometry as geo
    import physics_study5_geometry as s5
    import physics_study7 as s7
    import physics_study8 as s8
    import physics_study9 as s9
    from physics_motion import rot_y, rotate_scene
    from uclm_baseline import auroc

VERSION = "S10-1"
F_HZ = s9.F_HZ
A_COAT = 0.9
RANGES = s9.RANGES
N_OUT = s9.N_OUT
N_TRAIN, N_TEST = s9.N_TRAIN, s9.N_TEST
MODES = s9.MODES
CLASSES_B = s9.CLASSES_B
CLASSES_S9 = s9.CLASSES_S9
EXTRA_S10 = ("walking_stick", "golf_club")
CLASSES_S10 = CLASSES_S9 + EXTRA_S10
LONG_GUNS = s9.LONG_GUNS
CNN_SEEDS = s9.CNN_SEEDS
CNN_EPOCHS = s9.CNN_EPOCHS
LEARNERS = ("L1_signed", "L2_deep")

PART_A_CONFIGS = ("94G_D1_outdoor_a0.9", "94G_D1_outdoor_a0.7")
PART_A_NETDS = (0.5, 1.0, 2.0)

PART_B_CONFIGS = (
    "S10_D0.5_clear",
    "S10_D1_overcast",
    "S10_D1_heavycloud",
    "S10_D1_canopy",
    "S10_D1_gait_crowd",
    "S10_D1_thermal_wrinkle",
    "S10_D1_realism_all",
)
T_OFFSET_K = 285.0
RHO_CLOTH = 0.03
WRINKLE_SD_DEG = 10.0

CFG_SPECS = {
    "S10_D0.5_clear": dict(aperture=0.5, tau_z=0.22, canopy=False, gait_crowd=False, thermal_wrinkle=False),
    "S10_D1_overcast": dict(aperture=1.0, tau_z=0.70, canopy=False, gait_crowd=False, thermal_wrinkle=False),
    "S10_D1_heavycloud": dict(aperture=1.0, tau_z=1.20, canopy=False, gait_crowd=False, thermal_wrinkle=False),
    "S10_D1_canopy": dict(aperture=1.0, tau_z=0.22, canopy=True, gait_crowd=False, thermal_wrinkle=False),
    "S10_D1_gait_crowd": dict(aperture=1.0, tau_z=0.22, canopy=False, gait_crowd=True, thermal_wrinkle=False),
    "S10_D1_thermal_wrinkle": dict(aperture=1.0, tau_z=0.22, canopy=False, gait_crowd=False, thermal_wrinkle=True),
    "S10_D1_realism_all": dict(aperture=1.0, tau_z=0.22, canopy=False, gait_crowd=True, thermal_wrinkle=True),
}

REAL = dict(
    s9_cache_b=Path("cache/physics_study9_partB"),
    cache=Path("cache/physics_study10"),
    out=Path("results/physics/study10"),
    log=Path("results/logs/physics_study10.log"),
)

CANOPY_SIN_LO = math.sin(math.radians(25.0))
CANOPY_SIN_HI = math.sin(math.radians(50.0))
T_CANOPY_ROOF_K = 295.0
T_WALL_HORIZ_K = 290.0


def paths_for(root):
    if root is None:
        return dict(REAL)
    root = Path(root)
    return dict(s9_cache_b=REAL["s9_cache_b"], cache=root / "cache", out=root / "results", log=root / "log.txt")


def log(msg):
    s4.log(msg)


def env_temp_s10(r_y, tau_z=0.22, canopy=False):
    """Outdoor 94 GHz brightness temperature with configurable zenith optical depth tau_z and optional canopy/walls."""
    ry = np.asarray(r_y, dtype=np.float64)
    out = np.empty(ry.shape, dtype=np.float64)
    down = ry <= 0.0
    out[down] = s7.T_GROUND_K

    if not canopy:
        t_sky_10 = s7.T_ATM_K * (1.0 - math.exp(-tau_z / s7.HORIZON_SIN)) + s7.T_CMB_K * math.exp(-tau_z / s7.HORIZON_SIN)
        horiz = (ry > 0.0) & (ry <= s7.HORIZON_SIN)
        sky = ry > s7.HORIZON_SIN
        if np.any(horiz):
            out[horiz] = s7.T_GROUND_K + (ry[horiz] / s7.HORIZON_SIN) * (t_sky_10 - s7.T_GROUND_K)
        if np.any(sky):
            tr = np.exp(-tau_z / ry[sky])
            out[sky] = s7.T_ATM_K * (1.0 - tr) + s7.T_CMB_K * tr
        return out

    # School entrance overhang / urban canyon: wall band 0..25 deg (285 -> 290 K), sky window 25..50 deg, canopy roof >50 deg (295 K)
    wall = (ry > 0.0) & (ry <= CANOPY_SIN_LO)
    win = (ry > CANOPY_SIN_LO) & (ry <= CANOPY_SIN_HI)
    roof = ry > CANOPY_SIN_HI
    if np.any(wall):
        out[wall] = s7.T_GROUND_K + (ry[wall] / CANOPY_SIN_LO) * (T_WALL_HORIZ_K - s7.T_GROUND_K)
    if np.any(win):
        tr = np.exp(-tau_z / ry[win])
        out[win] = s7.T_ATM_K * (1.0 - tr) + s7.T_CMB_K * tr
    out[roof] = T_CANOPY_ROOF_K
    return out


def planar_cavity_vec(tau, rho, alpha, refl, t_phys, f_garment, e_env):
    """Vectorized Kirchhoff-consistent opaque-object / cloth planar cavity matching passive_transfer_reference.planar_cavity."""
    tau = np.asarray(tau, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    r = np.asarray(refl, dtype=np.float64)
    denom = 1.0 - rho * r
    wp = (1.0 - r) / denom
    we = r * tau / denom
    wf = r * alpha / denom
    leaving = wp * t_phys + we * e_env + wf * f_garment
    return tau * leaving + alpha * f_garment + rho * e_env


def long_object_s10(kind, rng, obj_seed, jitter=geo.DIM_JITTER):
    """Classes 0..9 match Study 9 Part B; Study 10 adds walking_stick & golf_club from physics_study5_geometry."""
    if kind in EXTRA_S10:
        obj = s5.long_object_s5(kind, rng, jitter)
        obj["material_variant"] = "study5_default"
        return obj
    return s9.long_object_s9(kind, rng, obj_seed, jitter)


def draw_s10_env_params(body_seed):
    """Draw all Study 10 realism stressors strictly from body_seed so object/none scenes share bit-identical env draws."""
    rng = np.random.default_rng(np.random.SeedSequence([int(body_seed), 1001]))
    gait_phases = rng.uniform(0.0, 1.0, size=len(RANGES))
    sways_deg = rng.uniform(-s5.SWAY_DEG, s5.SWAY_DEG, size=len(RANGES))
    has_second = bool(rng.random() < s5.P_SECOND)
    second_spec = None
    if has_second:
        second_spec = {
            "seed": int(rng.integers(0, 2**31 - 1)),
            "yaw_deg": float(rng.uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)),
            "dx": float(rng.uniform(0.3, 0.9) * (-1.0 if rng.random() < 0.5 else 1.0)),
            "dz": float(rng.uniform(0.5, 2.0)),
            "phases": rng.uniform(0.0, 1.0, size=len(RANGES)),
        }
    f_garment = float(rng.uniform(290.0, 298.0))
    t_obj_coat = float(rng.uniform(288.0, 298.0))
    bg_bias = float(rng.uniform(-2.0, 4.0))
    bg_gx = float(rng.uniform(-6.0, 6.0))
    bg_gy = float(rng.uniform(-6.0, 6.0))
    wrinkle_skin_seed = int(rng.integers(0, 2**31 - 1))
    wrinkle_obj_seed = int(rng.integers(0, 2**31 - 1))
    return dict(
        gait_phases=gait_phases, sways_deg=sways_deg, second_spec=second_spec,
        f_garment=f_garment, t_obj_coat=t_obj_coat,
        bg_bias=bg_bias, bg_gx=bg_gx, bg_gy=bg_gy,
        wrinkle_skin_seed=wrinkle_skin_seed, wrinkle_obj_seed=wrinkle_obj_seed,
    )


def build_passive_facets_s10(kind, mode, body_seed, obj_seed, yaw_deg, range_m, il, env_p, include_object=True, gait_crowd=False):
    """Build passive facet geometry for Study 10 (supports F2 walking gait, F3 bystander, and wrinkle reflection normals)."""
    cfg_dummy = dict(f_c=s4.F_C, range=float(range_m), scene_half=s7.REGION_HALF)
    body, bm = geo.make_body_full(cfg_dummy, body_seed)
    ns = bm["n_skin"]
    pose = s5.gait_angles(float(env_p["gait_phases"][il])) if gait_crowd else None
    if gait_crowd:
        body = s5.pose_body(body, bm, pose)
    skin_arr = [a[:ns].copy() for a in body]

    covered1 = np.zeros(ns, dtype=bool)
    for name, (i0, i1) in bm["part_ranges"].items():
        if name == "torso" or name.startswith("arm"):
            covered1[i0:i1] = True

    obj_arrs, fp, obj_refl = [], np.zeros((0, 3)), []
    coat_2w_db = 0.0
    if kind != "none" and include_object:
        o = np.random.default_rng(obj_seed)
        obj = long_object_s10(kind, o, obj_seed, geo.DIM_JITTER)
        G, P0, coat_2w_db = geo.place_long(kind, mode, bm, obj["standoff"], o)
        obj_arrs, fp, _ = geo.build_object_facets(obj, G, P0, s4.F_C, o)
        if gait_crowd:
            Rm_o, H_o, t_o = s5.object_xform(mode, P0, bm, pose, float(env_p["sways_deg"][il]))
            obj_arrs = [s5._xarrays(a, Rm_o, H_o, t_o) for a in obj_arrs]
            fp = s5._xp(fp, Rm_o, H_o, t_o) if len(fp) else fp
        for cy in obj["cyls"]:
            obj_refl.append(float(cy["refl"]))
        for fc in obj["faces"]:
            obj_refl.append(float(fc["refl"]))

    axis_z, ang = bm["axis_z"], math.radians(yaw_deg)
    if ang != 0.0:
        skin_arr = rotate_scene(skin_arr, ang, axis_z)
        obj_arrs = [rotate_scene(list(a), ang, axis_z) for a in obj_arrs]
        fp = rot_y(fp, ang, axis_z) if len(fp) else fp

    # Independent wrinkle normal jitter for garment exterior reflection direction (body_seed stream only!)
    wr_rng_skin = np.random.default_rng(np.random.SeedSequence([env_p["wrinkle_skin_seed"], il]))
    wr_nrm_skin = m._jitter_normals(skin_arr[1].copy(), WRINKLE_SD_DEG, wr_rng_skin)

    parts = [skin_arr]
    wr_nrm_parts = [wr_nrm_skin]

    # Object facets
    wr_rng_obj = np.random.default_rng(np.random.SeedSequence([env_p["wrinkle_obj_seed"], il]))
    for a in obj_arrs:
        parts.append(list(a))
        wr_nrm_parts.append(m._jitter_normals(a[1].copy(), WRINKLE_SD_DEG, wr_rng_obj))

    n_p1_skin = ns
    n_p1_obj = sum(len(a[0]) for a in obj_arrs)

    # Optional second person (F3) under gait_crowd (strictly seeded from body_seed!)
    n_p2 = 0
    refl2 = 0.0
    a_base2 = 1.0
    cov2 = np.zeros(0, dtype=bool)
    if gait_crowd and env_p["second_spec"] is not None:
        sp = env_p["second_spec"]
        body2, bm2 = geo.make_body_full(cfg_dummy, sp["seed"])
        ns2 = bm2["n_skin"]
        body2 = s5.pose_body(body2, bm2, s5.gait_angles(float(sp["phases"][il])))
        skin2 = [a[:ns2].copy() for a in body2]
        ang2 = math.radians(sp["yaw_deg"])
        if ang2 != 0.0:
            skin2 = rotate_scene(skin2, ang2, bm2["axis_z"])
        skin2[0] = skin2[0] + np.array([sp["dx"], 0.0, sp["dz"]])
        cov2 = np.zeros(ns2, dtype=bool)
        for name, (i0, i1) in bm2["part_ranges"].items():
            if name == "torso" or name.startswith("arm"):
                cov2[i0:i1] = True
        wr_rng_p2 = np.random.default_rng(np.random.SeedSequence([sp["seed"], 1009, il]))
        wr_nrm_p2 = m._jitter_normals(skin2[1].copy(), WRINKLE_SD_DEG, wr_rng_p2)
        parts.append(skin2)
        wr_nrm_parts.append(wr_nrm_p2)
        n_p2 = ns2
        refl2, _ = s7.skin_refl_and_emissivity(bm2["skin_reflectance"], F_HZ)
        a_base2 = 10.0 ** (-s7.one_way_loss_db(bm2["cloth_loss_db"], F_HZ) / 10.0)

    cen = np.concatenate([p[0] for p in parts])
    nrm = np.concatenate([p[1] for p in parts])
    uax = np.concatenate([p[2] for p in parts])
    vax = np.concatenate([p[3] for p in parts])
    su = np.concatenate([p[4] for p in parts])
    sv = np.concatenate([p[5] for p in parts])
    wr_nrm = np.concatenate(wr_nrm_parts)

    Ftot = len(cen)
    is_obj = np.zeros(Ftot, dtype=bool)
    refl_base = np.zeros(Ftot, dtype=np.float64)
    a_base_arr = np.empty(Ftot, dtype=np.float64)
    covered_all = np.zeros(Ftot, dtype=bool)

    r_skin1, _ = s7.skin_refl_and_emissivity(bm["skin_reflectance"], F_HZ)
    a_base1 = 10.0 ** (-s7.one_way_loss_db(bm["cloth_loss_db"], F_HZ) / 10.0)

    refl_base[:n_p1_skin] = r_skin1
    a_base_arr[:n_p1_skin] = a_base1
    covered_all[:n_p1_skin] = covered1

    idx0 = n_p1_skin
    for a, r_part in zip(obj_arrs, obj_refl):
        m_len = len(a[0])
        is_obj[idx0:idx0 + m_len] = True
        refl_base[idx0:idx0 + m_len] = r_part
        a_base_arr[idx0:idx0 + m_len] = 1.0 if mode == "side_leg" else a_base1
        covered_all[idx0:idx0 + m_len] = (mode != "side_leg")
        idx0 += m_len

    if n_p2 > 0:
        refl_base[idx0:idx0 + n_p2] = refl2
        a_base_arr[idx0:idx0 + n_p2] = a_base2
        covered_all[idx0:idx0 + n_p2] = cov2

    _, ry, cos_ob = s7.specular_reflection_dir(cen, nrm)
    _, ry_wrinkle, _ = s7.specular_reflection_dir(cen, wr_nrm)
    vis = cos_ob > 0.0
    geom = dict(
        cen=cen[vis], nrm=nrm[vis], uax=uax[vis], vax=vax[vis], su=su[vis], sv=sv[vis],
        ry=ry[vis], ry_wrinkle=ry_wrinkle[vis], is_obj=is_obj[vis],
        refl_base=refl_base[vis], a_base=a_base_arr[vis], covered=covered_all[vis],
    )
    meta = dict(
        range_true=bm["range_true"], mode=mode, kind=kind if include_object else "none",
        footprint_xy=fp[:, :2] if len(fp) else np.zeros((0, 2)),
    )
    return geom, meta


def eval_temp_s10(geom, meta, win_facet, spec, env_p):
    """Evaluate 240x240 apparent temperature map for one Study 10 config."""
    is_obj = geom["is_obj"]
    covered = geom["covered"]
    refl = geom["refl_base"]
    a = geom["a_base"] * np.where(covered, A_COAT, 1.0)

    if spec["thermal_wrinkle"]:
        f_garment = env_p["f_garment"]
        t_obj_coat = env_p["t_obj_coat"]
        # Use wrinkled ray direction for covered facets; surface facets remain near geometry normal
        ry_eff = np.where(covered, geom["ry_wrinkle"], geom["ry"])
        e_env = env_temp_s10(ry_eff, tau_z=spec["tau_z"], canopy=spec["canopy"])
        rho = np.where(covered, np.minimum(RHO_CLOTH, np.maximum(1.0 - a, 0.0)), 0.0)
        alpha = np.maximum(1.0 - a - rho, 0.0)
        t_phys = np.where(is_obj, s7.T_OBJ_SIDE_K if meta["mode"] == "side_leg" else t_obj_coat, s7.T_SKIN_K)
        t_app = planar_cavity_vec(a, rho, alpha, refl, t_phys, f_garment, e_env)
        coords = (np.arange(s7.N_GRID, dtype=np.float64) + 0.5) / s7.N_GRID - 0.5
        X, Y = np.meshgrid(coords, coords, indexing="ij")
        t_bg_grid = s7.T_GROUND_K + env_p["bg_bias"] + env_p["bg_gx"] * X + env_p["bg_gy"] * Y
    else:
        ry_eff = geom["ry"]
        e_env = env_temp_s10(ry_eff, tau_z=spec["tau_z"], canopy=spec["canopy"])
        t_phys = np.where(is_obj, s7.T_OBJ_SIDE_K if meta["mode"] == "side_leg" else s7.T_OBJ_COAT_K, s7.T_SKIN_K)
        t_app = s8.two_path_apparent_temp(e_env, refl, t_phys, a, f_garment=s8.F_GARMENT_K)
        t_bg_grid = s7.T_GROUND_K

    return np.where(win_facet >= 0, t_app[np.maximum(win_facet, 0)], t_bg_grid).astype(np.float64)


def convolve_edge_psf(T_grid, H_fft, pad=s7.PSF_PAD):
    padded = np.pad(T_grid, pad, mode="edge")
    blurred = np.fft.irfft2(np.fft.rfft2(padded) * H_fft, s=padded.shape)
    return blurred[pad:pad + T_grid.shape[0], pad:pad + T_grid.shape[1]]


def simulate_draw_s10(kind, mode, seed, configs=PART_B_CONFIGS):
    ss = np.random.SeedSequence(seed).spawn(4)
    body_seed, obj_seed, noise_seed, yaw_seed = (int(x.generate_state(1)[0]) for x in ss)
    ry = np.random.default_rng(yaw_seed)
    yaw = ry.uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
    jit = ry.uniform(-geo.YAW_LOOK_DEG, geo.YAW_LOOK_DEG, len(RANGES))
    yaws = np.array([yaw + jit[il] for il in range(len(RANGES))], dtype=np.float32)
    env_p = draw_s10_env_params(body_seed)

    nc, nl = len(configs), len(RANGES)
    T0_delta = np.zeros((nc, nl, N_OUT, N_OUT), dtype=np.float16)
    T0_e_delta = np.zeros_like(T0_delta)
    masks = np.zeros((nc, nl, N_OUT, N_OUT), dtype=bool)
    contrast_k = np.zeros((nc, nl), dtype=np.float32)

    for il, R in enumerate(RANGES):
        # Cache the 2 geometry modes (rigid vs gait_crowd)
        geoms, metas, wins = {}, {}, {}
        geoms_e, metas_e, wins_e = {}, {}, {}
        for is_dyn in (False, True):
            g, mt = build_passive_facets_s10(kind, mode, body_seed, obj_seed, float(yaws[il]), R, il, env_p,
                                             include_object=True, gait_crowd=is_dyn)
            w = s7.zbuffer_winner_map(g)
            geoms[is_dyn], metas[is_dyn], wins[is_dyn] = g, mt, w
            if kind != "none":
                ge, mte = build_passive_facets_s10(kind, mode, body_seed, obj_seed, float(yaws[il]), R, il, env_p,
                                                   include_object=False, gait_crowd=is_dyn)
                we = s7.zbuffer_winner_map(ge)
                geoms_e[is_dyn], metas_e[is_dyn], wins_e[is_dyn] = ge, mte, we
            else:
                geoms_e[is_dyn], metas_e[is_dyn], wins_e[is_dyn] = g, mt, w

        for ic, cid in enumerate(configs):
            sp = CFG_SPECS[cid]
            is_dyn = sp["gait_crowd"]
            unb = eval_temp_s10(geoms[is_dyn], metas[is_dyn], wins[is_dyn], sp, env_p)
            unb_e = unb if kind == "none" else eval_temp_s10(geoms_e[is_dyn], metas_e[is_dyn], wins_e[is_dyn], sp, env_p)
            _, H = s7.psf_and_fft(F_HZ, sp["aperture"], R)
            if sp["thermal_wrinkle"]:
                b_img = s4.resample(convolve_edge_psf(unb, H), N_OUT)
                be_img = b_img if kind == "none" else s4.resample(convolve_edge_psf(unb_e, H), N_OUT)
            else:
                b_img = s4.resample(s7.convolve_psf(unb, H, s7.T_GROUND_K), N_OUT)
                be_img = b_img if kind == "none" else s4.resample(s7.convolve_psf(unb_e, H, s7.T_GROUND_K), N_OUT)
            T0_delta[ic, il] = (b_img - T_OFFSET_K).astype(np.float16)
            T0_e_delta[ic, il] = (be_img - T_OFFSET_K).astype(np.float16)
            if kind != "none":
                dx_passive = (m.C / F_HZ) * R / sp["aperture"]
                dil = min(dx_passive, 0.3) + 2.0 * s7.REGION_HALF / (N_OUT - 1)
                mask = s4.raster_mask(metas[is_dyn]["footprint_xy"], dil)
                masks[ic, il] = mask
                if mask.any():
                    contrast_k[ic, il] = float(np.mean(b_img[mask] - be_img[mask]))
    return dict(T0_delta=T0_delta, T0_e_delta=T0_e_delta, mask=masks, yaw=yaws,
                noise_seed=np.int64(noise_seed), contrast_k=contrast_k)


def _sim_job(args):
    kind, ci, split, st, en, modes_block, configs, pfile = args
    t0 = time.time()
    rows = [simulate_draw_s10(kind, MODES[modes_block[i - st]], s4.seed_for(4, ci, i, split), configs=configs) for i in range(st, en)]
    stack = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if kind == "none":
        stack.pop("T0_e_delta")
    if split != "test":
        stack.pop("mask")
    tmp = Path(pfile).with_suffix(".tmp.npz")
    np.savez_compressed(tmp, mode=modes_block, index=np.arange(st, en), split=split,
                        configs=np.array(configs), version=VERSION, seconds=time.time() - t0, **stack)
    tmp.rename(pfile)
    return kind, split, st, en, time.time() - t0


def run_sim(cache, classes=CLASSES_S10, configs=PART_B_CONFIGS, n_train=N_TRAIN, n_test=N_TEST, workers=4):
    cache = Path(cache)
    s4.check_disk(cache, "before Study 10 sim")
    t_all = time.time()
    jobs = []
    for ci, kind in enumerate(classes):
        modes = {s: s4.modes_for(ci, s, n) for s, n in (("train", n_train), ("test", n_test))}
        for split, st, en in s4.block_list(n_train, n_test):
            pf = cache / "parts" / f"S10__{kind}__{split}{st:03d}.npz"
            if pf.exists():
                z = np.load(pf)
                if [str(x) for x in z["configs"]] != list(configs) or str(z["version"]) != VERSION:
                    raise SystemExit(f"ABORT: existing {pf} differs in configs/version")
                continue
            pf.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((kind, ci, split, st, en, modes[split][st:en], tuple(configs), pf))
    log(f"Study 10 sim: {len(jobs)} blocks to run, workers={workers}")
    done = 0

    def report(res):
        nonlocal done
        kind, split, st, en, sec = res
        done += 1
        free = s4.check_disk(cache, f"after S10 {kind} {split}[{st}:{en}]")
        log(f"S10 {kind} {split}[{st}:{en}] done in {sec:.1f}s ({done}/{len(jobs)}, free {free:.0f} GB)")

    if workers <= 1:
        for j in jobs:
            report(_sim_job(j))
    else:
        ctxm = mp.get_context("spawn")
        with ctxm.Pool(workers) as pool:
            for res in pool.imap_unordered(_sim_job, jobs):
                report(res)
    log(f"Study 10 simulation finished in {time.time() - t_all:.1f}s")


def load_sim_s10(cache, classes=CLASSES_S10, n_train=N_TRAIN, n_test=N_TEST, ic=0):
    small = ("yaw", "noise_seed", "contrast_k", "mode")
    cols = {k: [] for k in small}
    big_t0, big_t0e, mask_te = [], [], []
    labels, splits = [], []
    stored = None
    for ci, kind in enumerate(classes):
        for split, st, en in s4.block_list(n_train, n_test):
            d = np.load(Path(cache) / "parts" / f"S10__{kind}__{split}{st:03d}.npz")
            if stored is None:
                stored = [str(x) for x in d["configs"]]
            for k in small:
                cols[k].append(d[k])
            t0 = T_OFFSET_K + d["T0_delta"][:, ic].astype(np.float32)
            big_t0.append(t0)
            big_t0e.append(t0 if kind == "none" else (T_OFFSET_K + d["T0_e_delta"][:, ic].astype(np.float32)))
            if split == "test":
                mask_te.append(np.zeros(t0.shape, dtype=bool) if kind == "none" else d["mask"][:, ic])
            labels += [ci] * (en - st)
            splits += [split] * (en - st)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["T0"] = np.concatenate(big_t0)
    out["T0_e"] = np.concatenate(big_t0e)
    out["mask"] = np.concatenate(mask_te)
    out["labels"], out["splits"], out["configs"] = np.array(labels), np.array(splits), stored
    return out


def _pools_for_aperture(D_m):
    ctx = s7.Ctx7([f"94G_D{D_m:g}_outdoor"])
    ctx.ensure_pools()
    return [ctx.pools[("94G", float(D_m), float(R))] for R in RANGES]


def eval_partA(P, epochs=CNN_EPOCHS):
    t_all = time.time()
    cache = Path(P["s9_cache_b"])
    cd = Path(P["out"]) / "eval_cache"
    pools = _pools_for_aperture(1.0)
    meta_d = s9.load_sim_generic(cache, "S9B", CLASSES_S9, N_TRAIN, N_TEST)
    all_cfgs = meta_d["configs"]

    res8, res10 = {}, {}
    for cid in PART_A_CONFIGS:
        ic = all_cfgs.index(cid)
        d10 = s9.load_sim_generic(cache, "S9B", CLASSES_S9, N_TRAIN, N_TEST, ic=ic)
        sel8 = d10["labels"] < len(CLASSES_B)
        te_all = np.flatnonzero(d10["splits"] == "test")
        sel8_te = d10["labels"][te_all] < len(CLASSES_B)

        res8[cid], res10[cid] = {}, {}
        for netd in PART_A_NETDS:
            L10, med10, Le10, med_e10 = s8.to_noisy_standardized(d10["T0"], d10["T0_e"], d10["noise_seed"], pools, netd)
            tag8 = f"partA8_{cid}_dT{netd:g}"
            tag10 = f"partA10_{cid}_dT{netd:g}"
            log(f"Study 10 Part A: {cid} NETD={netd} K (8-class & 10-class)")
            res8[cid][f"dT_{netd:g}K"] = s9._eval_block(
                L10[sel8], med10[sel8], Le10[sel8], med_e10[sel8], d10["mask"][sel8_te],
                d10["labels"][sel8], d10["splits"][sel8], d10["mode"][sel8], CLASSES_B,
                tag8, cd, task="T1", learners=LEARNERS, epochs=epochs,
            )
            res10[cid][f"dT_{netd:g}K"] = s9._eval_block(
                L10, med10, Le10, med_e10, d10["mask"],
                d10["labels"], d10["splits"], d10["mode"], CLASSES_S9,
                tag10, cd, task="T1", learners=LEARNERS, epochs=epochs,
            )
        del d10
    out = {
        "meta": {"version": VERSION, "source_cache": str(cache), "netd_sweep_K": list(PART_A_NETDS), "seconds": time.time() - t_all},
        "8class": res8,
        "10class": res10,
    }
    s4.jdump(out, Path(P["out"]) / "partA_netd.json")
    log(f"Study 10 Part A finished in {time.time() - t_all:.1f}s")
    return out


def eval_partB(P, epochs=CNN_EPOCHS):
    t_all = time.time()
    cache = Path(P["cache"])
    cd = Path(P["out"]) / "eval_cache"
    pools_by_D = {0.5: _pools_for_aperture(0.5), 1.0: _pools_for_aperture(1.0)}

    res10, res12, c10, c12 = {}, {}, {}, {}
    t0_realism = None
    for ic, cid in enumerate(PART_B_CONFIGS):
        sp = CFG_SPECS[cid]
        d12 = load_sim_s10(cache, CLASSES_S10, N_TRAIN, N_TEST, ic=ic)
        L12, med12, Le12, med_e12 = s8.to_noisy_standardized(d12["T0"], d12["T0_e"], d12["noise_seed"], pools_by_D[sp["aperture"]], 1.0)
        sel10 = d12["labels"] < len(CLASSES_S9)
        te_all = np.flatnonzero(d12["splits"] == "test")
        sel10_te = d12["labels"][te_all] < len(CLASSES_S9)

        log(f"Study 10 Part B (10-class matched): {cid}")
        res10[cid] = s9._eval_block(
            L12[sel10], med12[sel10], Le12[sel10], med_e12[sel10], d12["mask"][sel10_te],
            d12["labels"][sel10], d12["splits"][sel10], d12["mode"][sel10], CLASSES_S9,
            f"partB10_{cid}", cd, task="T1", learners=LEARNERS, epochs=epochs,
        )
        log(f"Study 10 Part B (12-class extended): {cid}")
        res12[cid] = s9._eval_block(
            L12, med12, Le12, med_e12, d12["mask"],
            d12["labels"], d12["splits"], d12["mode"], CLASSES_S10,
            f"partB12_{cid}", cd, task="T1", learners=LEARNERS, epochs=epochs,
        )
        if cid == "S10_D1_realism_all":
            log("Study 10 Part B T0 (any object vs none) on S10_D1_realism_all")
            t0_realism = s9._eval_block(
                L12, med12, Le12, med_e12, d12["mask"],
                d12["labels"], d12["splits"], d12["mode"], CLASSES_S10,
                f"partB12_{cid}_T0", cd, task="T0", learners=LEARNERS, epochs=epochs,
            )

        names_te = np.array(CLASSES_S10)[d12["labels"][te_all]]
        modes_te = d12["mode"][te_all]
        ck_te = d12["contrast_k"][te_all, ic]
        cd_map = {}
        for kind in CLASSES_S10[1:]:
            cd_map[kind] = {}
            for mi, mn in enumerate(MODES):
                sel = (names_te == kind) & (modes_te == mi)
                if sel.any():
                    cd_map[kind][mn] = {f"{RANGES[il]:g}m": round(float(ck_te[sel, il].mean()), 2) for il in range(len(RANGES))}
        c12[cid] = cd_map
        c10[cid] = {k: cd_map[k] for k in CLASSES_S9[1:]}
        del d12, L12, Le12

    out10 = {"meta": {"version": VERSION, "classes": list(CLASSES_S9), "configs": list(PART_B_CONFIGS), "seconds": time.time() - t_all},
             "configs": res10, "contrast_diagnostics_K": c10}
    out12 = {"meta": {"version": VERSION, "classes": list(CLASSES_S10), "configs": list(PART_B_CONFIGS), "seconds": time.time() - t_all},
             "configs": res12, "T0_realism_all": t0_realism, "contrast_diagnostics_K": c12}
    s4.jdump(out10, Path(P["out"]) / "partB_10class.json")
    s4.jdump(out12, Path(P["out"]) / "partB_12class.json")
    summary = {
        "meta": {"version": VERSION, "preregistration": "physics/PREREGISTRATION_STUDY10.md"},
        "partB_10class_detectable_stages": {
            cid: [f"{g}:{st}" for g in ("single_look", "cumulative") for st, r in res10[cid]["chosen_passive"][g].items() if r["detectable"]]
            for cid in PART_B_CONFIGS
        },
        "partB_12class_detectable_stages": {
            cid: [f"{g}:{st}" for g in ("single_look", "cumulative") for st, r in res12[cid]["chosen_passive"][g].items() if r["detectable"]]
            for cid in PART_B_CONFIGS
        },
    }
    s4.jdump(summary, Path(P["out"]) / "study10.json")
    log(f"Study 10 Part B finished in {time.time() - t_all:.1f}s")
    return out10, out12, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("sim", "eval-partA", "eval-partB", "eval", "all"))
    ap.add_argument("--root", help="scratch root directory")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=CNN_EPOCHS)
    a = ap.parse_args(argv)
    P = paths_for(a.root)
    s4._LOG["path"] = P["log"]
    if a.cmd in ("sim", "all"):
        run_sim(P["cache"], workers=a.workers)
    if a.cmd in ("eval-partA", "eval", "all"):
        eval_partA(P, epochs=a.epochs)
    if a.cmd in ("eval-partB", "eval", "all"):
        eval_partB(P, epochs=a.epochs)


if __name__ == "__main__":
    main()
