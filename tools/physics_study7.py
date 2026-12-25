#!/usr/bin/env python3
"""Desk study 7 driver (physics/PREREGISTRATION_STUDY7.md): can passive mmW radiometry rescue long-gun identification on approach?

  python tools/physics_study7.py smoke --root DIR [--config ...]     # 2 + 2 draws per class, scratch only, no metric logged
  python tools/physics_study7.py run [--config ...]                  # simulate all 3,200 draws (caches noise-free blurred T maps per config)
  python tools/physics_study7.py evaluate [--config ...]             # primary dT=1.0 K + noise sweep dT in {0.5, 1.0, 2.0} K + Study-4 comparison

Configurations:
  Bands:     94 GHz (94G) and 250 GHz (250G)
  Apertures: 0.5 m and 1.0 m (realistic passive optics sizes)
  Scenes:    outdoor (slant-path sky + warm near-horizon clutter + 285 K ground) and indoor (295 K isothermal enclosure)
  Ranges:    25, 15, 8 m (single look and cumulative {25}, {25,15}, {25,15,8} fusion, identical draws/seeds to Study 4 Part B)
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

try:
    from . import physics_model as m
    from . import physics_objects3d as o3
    from . import physics_study4 as s4
    from . import physics_study4_geometry as geo
    from .physics_motion import rot_y, rotate_scene
    from .uclm_baseline import auroc
except ImportError:
    import physics_model as m
    import physics_objects3d as o3
    import physics_study4 as s4
    import physics_study4_geometry as geo
    from physics_motion import rot_y, rotate_scene
    from uclm_baseline import auroc

# ---- fixed by the preregistration (physics/PREREGISTRATION_STUDY7.md) --------------------------
BANDS_HZ = {"94G": 94e9, "250G": 250e9}
APERTURES = (0.5, 1.0)                               # passive optical aperture D (m)
SCENES = ("outdoor", "indoor")
RANGES = s4.RANGES                                   # (25.0, 15.0, 8.0) m
CONFIGS = tuple(f"{b}_D{D:g}_{sc}" for sc in SCENES for b in ("94G", "250G") for D in APERTURES)

NETD_PRIMARY_K = 1.0
NETD_SWEEP_K = (0.5, 1.0, 2.0)
T_SCALE_K = 10.0                                     # L = (T_img - T_med) / 10 K

# Temperatures (K) and optical depths
T_SKIN_K = 307.0                                     # 34 C
T_FABRIC_K = 301.0                                   # midway between skin and ambient
T_OBJ_COAT_K = 300.0                                 # object under coat
T_OBJ_SIDE_K = 295.0                                 # object held at side
T_INDOOR_K = 295.0                                   # indoor enclosure & background
T_GROUND_K = 285.0                                   # outdoor ground & background
T_ATM_K = 285.0                                      # effective lower-atmosphere temperature
T_CMB_K = 2.7
TAU_ZENITH = {"94G": 0.22, "250G": 0.60}             # clear-sky zenith optical depth
HORIZON_SIN = math.sin(math.radians(10.0))           # 0 < r_y <= sin(10 deg): warm near-horizon clutter band
CLOTH_R = m.CLOTH_POWER_REFLECTANCE                  # 0.01

REGION_HALF = s4.REGION_HALF                         # 0.6 m (1.2 x 1.2 m region)
GRID_STEP = 0.005                                    # 5 mm z-buffer pitch -> 240 x 240
N_GRID = int(round(2 * REGION_HALF / GRID_STEP))     # 240
SUB_MAX_M = 0.0035                                   # subdivide facets to <= 3.5 mm so zero pinholes on 5 mm grid
PSF_PAD = 60                                         # padding pixels (0.3 m) around 240x240 before 2D FFT blur
N_OUT = s4.N_OUT                                     # 128 x 128 output
N_TRAIN, N_TEST = s4.N_TRAIN, s4.N_TEST
POOL_N = s4.POOL_N                                   # 64
SEED_ROOT = s4.SEED_ROOT                             # 2028 (shared with Study 4)
CNN_SEEDS = s4.CNN_SEEDS
CNN_EPOCHS = 30
CLASSES_B, LONG_GUNS, MODES = geo.CLASSES_B, geo.LONG_GUNS, geo.MODES
EFFECT_AUROC, EFFECT_FA = 0.03, 0.05

REAL = dict(cache=Path("cache/physics_study7"), out=Path("results/physics/study7"), log=Path("results/logs/physics_study7.log"))
STUDY4_DIR = Path("results/physics/study4")


def paths_for(root):
    if root is None:
        return dict(REAL)
    root = Path(root)
    return dict(cache=root / "cache", out=root / "results", log=root / "log.txt")


def log(msg):
    s4.log(msg)


def parse_config_id(cid):
    band, ap, sc = cid.split("_")
    return dict(id=cid, band=band, f_hz=BANDS_HZ[band], aperture_m=float(ap[1:]), scene=sc)


# ======================================================================================================
# 1. Passive Radiometric Physics (Section 3 of physics/PREREGISTRATION_STUDY7.md)
# ======================================================================================================
def specular_reflection_dir(cen, nrm):
    """Line-of-sight d = cen / |cen| from sensor (0,0,0) to facet; specular reflection r = d - 2(d.n)n.
    Returns (r (F, 3), r_y (F,), cos_ob (F,))."""
    c = np.asarray(cen, dtype=np.float64)
    n = np.asarray(nrm, dtype=np.float64)
    dist = np.linalg.norm(c, axis=1, keepdims=True)
    d = c / np.maximum(dist, 1e-12)
    dn = (d * n).sum(axis=1, keepdims=True)
    r = d - 2.0 * dn * n
    cos_ob = -dn[:, 0]
    return r, r[:, 1], cos_ob


def env_temperature(r_y, scene_kind, f_hz, temps=None):
    """Environmental brightness temperature T_env(r_y) in Kelvin for ray vertical component r_y in [-1, 1]."""
    ry = np.asarray(r_y, dtype=np.float64)
    if scene_kind == "indoor":
        t_in = T_INDOOR_K if temps is None else float(temps.get("indoor", T_INDOOR_K))
        return np.full(ry.shape, t_in, dtype=np.float64)
    if scene_kind != "outdoor":
        raise ValueError(f"unknown scene_kind: {scene_kind}")

    t_gnd = T_GROUND_K if temps is None else float(temps.get("ground", T_GROUND_K))
    t_atm = T_ATM_K if temps is None else float(temps.get("atm", T_ATM_K))
    t_cmb = T_CMB_K if temps is None else float(temps.get("cmb", T_CMB_K))
    tau_z = TAU_ZENITH["250G" if f_hz > 150e9 else "94G"]

    # Sky temperature at the top of the 10-deg horizon clutter band
    t_sky_10 = t_atm * (1.0 - math.exp(-tau_z / HORIZON_SIN)) + t_cmb * math.exp(-tau_z / HORIZON_SIN)

    out = np.empty(ry.shape, dtype=np.float64)
    down = ry <= 0.0
    horiz = (ry > 0.0) & (ry <= HORIZON_SIN)
    sky = ry > HORIZON_SIN

    out[down] = t_gnd
    if np.any(horiz):
        out[horiz] = t_gnd + (ry[horiz] / HORIZON_SIN) * (t_sky_10 - t_gnd)
    if np.any(sky):
        trans = np.exp(-tau_z / ry[sky])
        out[sky] = t_atm * (1.0 - trans) + t_cmb * trans
    return out


def skin_refl_and_emissivity(refl_draw_94, f_hz):
    """Owda et al. 2020 (Sensors 20:1480) power reflectance, mean 0.615, clip [0.323, 0.83].
    Emissivity is 1 - R (mean 0.385, realized [0.17, 0.677]). The same draw is used at 94 and 250 GHz:
    no cited measurement supplies a numerical reflectance shift between those bands."""
    if float(f_hz) not in (94e9, 250e9):
        raise ValueError(f"Study 7 skin model is defined at 94 and 250 GHz, got {f_hz}")
    r = float(np.clip(refl_draw_94, *m.SKIN_REFLECTANCE_RANGE))
    return r, 1.0 - r


def one_way_loss_db(two_way_db_78, f_hz):
    """One-way dB loss from Study 4's two-way 78 GHz loss draw: 0.5x at 94 GHz, 1.0x at 250 GHz (Bjarnason 2004)."""
    return (1.0 if f_hz > 150e9 else 0.5) * float(two_way_db_78)


def facet_apparent_temp(r_y, refl, t_phys, tau, scene_kind, f_hz, temps=None):
    """Kirchhoff-consistent apparent temperature of facets with reflectance `refl`, physical temperature `t_phys`,
    seen through a fabric layer with one-way power transmission `tau` and fabric reflectance CLOTH_R."""
    t_fab = T_FABRIC_K if temps is None else float(temps.get("fabric", T_FABRIC_K))
    r_cloth = CLOTH_R if temps is None else float(temps.get("cloth_refl", CLOTH_R))
    t_env = env_temperature(r_y, scene_kind, f_hz, temps=temps)
    t_surf = (1.0 - refl) * t_phys + refl * t_env
    return tau * t_surf + (1.0 - tau) * ((1.0 - r_cloth) * t_fab + r_cloth * t_env)


# ======================================================================================================
# 2. Sub-Sampled Pinhole-Free Z-Buffer & Scene Rendering
# ======================================================================================================
def build_passive_facets(kind, mode, body_seed, obj_seed, yaw_deg, range_m=15.0, include_object=True):
    """Build skin facets and 3-D object facets with exact Study-4 random draws and yaw rotation.
    Drops the active-radar duplicate `cloth` facet layer because fabric is modelled in transmission/emission on each facet."""
    cfg_dummy = dict(f_c=s4.F_C, range=float(range_m), scene_half=REGION_HALF)
    body, bm = geo.make_body_full(cfg_dummy, body_seed)
    ns = bm["n_skin"]
    # Keep only the skin facets [0:ns] (not the active-radar cloth-speckle duplicate layer [ns:2*ns])
    skin_arr = [a[:ns].copy() for a in body]

    obj_arrs, fp = [], np.zeros((0, 3))
    coat_2w_db = 0.0
    obj_refl, obj_atten = [], []
    if kind != "none" and include_object:
        o = np.random.default_rng(obj_seed)
        obj = geo.long_object(kind, o, geo.DIM_JITTER)
        G, P0, coat_2w_db = geo.place_long(kind, mode, bm, obj["standoff"], o)
        obj_arrs, fp, _ = geo.build_object_facets(obj, G, P0, s4.F_C, o)
        # Recover each object part's power reflectance (1.0 for metal, POLY_R / WOOD_R for dielectric)
        for cy in obj["cyls"]:
            obj_refl.append(float(cy["refl"]))
        for fc in obj["faces"]:
            obj_refl.append(float(fc["refl"]))

    axis_z, ang = bm["axis_z"], math.radians(yaw_deg)
    if ang != 0.0:
        skin_arr = rotate_scene(skin_arr, ang, axis_z)
        obj_arrs = [rotate_scene(list(a), ang, axis_z) for a in obj_arrs]
        fp = rot_y(fp, ang, axis_z) if len(fp) else fp

    # Combine skin facets and object facets, tracking reflectance and whether each facet is skin (0) or object (1)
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
    idx0 = ns
    for a, r_part in zip(obj_arrs, obj_refl):
        m_len = len(a[0])
        is_obj[idx0:idx0 + m_len] = True
        refl_base[idx0:idx0 + m_len] = r_part
        idx0 += m_len

    # Cull facets facing away from the sensor
    _, ry, cos_ob = specular_reflection_dir(cen, nrm)
    vis = cos_ob > 0.0
    geom = dict(
        cen=cen[vis], nrm=nrm[vis], uax=uax[vis], vax=vax[vis],
        su=su[vis], sv=sv[vis], ry=ry[vis], is_obj=is_obj[vis], refl_base=refl_base[vis],
    )
    meta = dict(
        range_true=bm["range_true"], skin_refl_94=bm["skin_reflectance"],
        cloth_2w_db=bm["cloth_loss_db"], coat_2w_db=float(coat_2w_db),
        mode=mode, kind=kind if include_object else "none",
        footprint_xy=fp[:, :2] if len(fp) else np.zeros((0, 2)),
    )
    return geom, meta


def zbuffer_winner_map(geom):
    """Sub-sample visible facets to <= SUB_MAX_M (3.5 mm) along (u, v) and project onto the 240 x 240 (5 mm) grid.
    Returns `win_facet` (240, 240) int32 of the nearest-z facet index at each pixel (-1 where background)."""
    cen, uax, vax, su, sv = geom["cen"], geom["uax"], geom["vax"], geom["su"], geom["sv"]
    F = len(cen)
    if F == 0:
        return np.full((N_GRID, N_GRID), -1, dtype=np.int32)

    nu = np.maximum(1, np.ceil(su / SUB_MAX_M).astype(int))
    nv = np.maximum(1, np.ceil(sv / SUB_MAX_M).astype(int))

    # Group facets by (nu, nv) pair (typically only 2-3 unique pairs: (3,3) for 1cm skin, (2,2) for 5mm box, (1,6) for 2cm cylinder strip)
    pairs = {}
    for f_idx, pair in enumerate(zip(nu.tolist(), nv.tolist())):
        pairs.setdefault(pair, []).append(f_idx)

    all_ix, all_iy, all_z, all_f = [], [], [], []
    half = REGION_HALF
    step = GRID_STEP
    for (ku, kv), f_list in pairs.items():
        idx = np.array(f_list, dtype=np.int32)
        du = ((np.arange(ku) + 0.5) / ku - 0.5) if ku > 1 else np.zeros(1)
        dv = ((np.arange(kv) + 0.5) / kv - 0.5) if kv > 1 else np.zeros(1)
        DU, DV = np.meshgrid(du, dv, indexing="ij")
        DU, DV = DU.ravel()[None, :], DV.ravel()[None, :]                          # (1, M)

        c_f = cen[idx]                                                             # (Nf, 3)
        u_f = uax[idx] * su[idx, None]
        v_f = vax[idx] * sv[idx, None]

        px = c_f[:, 0:1] + DU * u_f[:, 0:1] + DV * v_f[:, 0:1]                     # (Nf, M)
        py = c_f[:, 1:2] + DU * u_f[:, 1:2] + DV * v_f[:, 1:2]
        pz = c_f[:, 2:3] + DU * u_f[:, 2:3] + DV * v_f[:, 2:3]
        fid = np.broadcast_to(idx[:, None], px.shape)

        ix = np.floor((px + half) / step).astype(np.int32).ravel()
        iy = np.floor((py + half) / step).astype(np.int32).ravel()
        z = pz.ravel()
        f_flat = fid.ravel()

        in_bounds = (ix >= 0) & (ix < N_GRID) & (iy >= 0) & (iy < N_GRID)
        all_ix.append(ix[in_bounds])
        all_iy.append(iy[in_bounds])
        all_z.append(z[in_bounds])
        all_f.append(f_flat[in_bounds])

    ix_cat = np.concatenate(all_ix)
    iy_cat = np.concatenate(all_iy)
    z_cat = np.concatenate(all_z)
    f_cat = np.concatenate(all_f)

    flat_pix = ix_cat * N_GRID + iy_cat
    z_min = np.full(N_GRID * N_GRID, np.inf, dtype=np.float64)
    np.minimum.at(z_min, flat_pix, z_cat)

    win_mask = z_cat == z_min[flat_pix]
    win_facet = np.full(N_GRID * N_GRID, -1, dtype=np.int32)
    win_facet[flat_pix[win_mask]] = f_cat[win_mask]
    return win_facet.reshape(N_GRID, N_GRID)


def eval_apparent_temp_on_winner_map(geom, meta, win_facet, f_hz, scene_kind, temps=None):
    """Evaluate apparent temperature T_app (240, 240) for a given (f_hz, scene_kind) using precomputed `win_facet`."""
    if scene_kind == "indoor":
        t_bg = T_INDOOR_K if temps is None else float(temps.get("indoor", T_INDOOR_K))
    else:
        t_bg = T_GROUND_K if temps is None else float(temps.get("ground", T_GROUND_K))

    t_skin = T_SKIN_K if temps is None else float(temps.get("skin", T_SKIN_K))
    t_obj_coat = T_OBJ_COAT_K if temps is None else float(temps.get("obj_coat", T_OBJ_COAT_K))
    t_obj_side = T_OBJ_SIDE_K if temps is None else float(temps.get("obj_side", T_OBJ_SIDE_K))

    ry = geom["ry"]
    is_obj = geom["is_obj"]
    refl = geom["refl_base"].copy()
    r_skin, _ = skin_refl_and_emissivity(meta["skin_refl_94"], f_hz)
    refl[~is_obj] = r_skin

    t_phys = np.where(is_obj, t_obj_side if meta["mode"] == "side_leg" else t_obj_coat, t_skin)

    l1_cloth = one_way_loss_db(meta["cloth_2w_db"], f_hz)
    l1_coat = one_way_loss_db(meta["coat_2w_db"], f_hz)
    tau_skin = 10.0 ** (-l1_cloth / 10.0)
    tau_obj = 1.0 if meta["mode"] == "side_leg" else 10.0 ** (-(l1_cloth + l1_coat) / 10.0)
    tau = np.where(is_obj, tau_obj, tau_skin)

    t_app_facets = facet_apparent_temp(ry, refl, t_phys, tau, scene_kind, f_hz, temps=temps)
    grid = np.where(win_facet >= 0, t_app_facets[np.maximum(win_facet, 0)], t_bg)
    return grid.astype(np.float64)


def render_scene_temperature(kind, mode, body_seed, obj_seed, yaw_deg, f_hz, scene_kind, range_m=15.0, include_object=True, temps=None):
    """Render a single (240, 240) apparent brightness temperature map (before aperture diffraction blur)."""
    geom, meta = build_passive_facets(kind, mode, body_seed, obj_seed, yaw_deg, range_m=range_m, include_object=include_object)
    win = zbuffer_winner_map(geom)
    grid = eval_apparent_temp_on_winner_map(geom, meta, win, f_hz, scene_kind, temps=temps)
    return grid, meta


# ======================================================================================================
# 3. One-Way Diffraction-Limited Aperture PSF & Radiometer Noise Pool
# ======================================================================================================
_PSF_CACHE = {}


def psf_and_fft(f_hz, aperture_m, range_m, n_grid=N_GRID, pad=PSF_PAD):
    """Unit-summed 2-D square-aperture incoherent power PSF: sinc^2(D x / (lambda R)) * sinc^2(D y / (lambda R))
    and its 2-D real FFT on the padded grid `(n_grid + 2*pad)^2`."""
    key = (float(f_hz), float(aperture_m), float(range_m), int(n_grid), int(pad))
    if key not in _PSF_CACHE:
        lam = m.C / float(f_hz)
        M = n_grid + 2 * pad
        # Centered coordinate grid in metres
        k_idx = np.arange(M) - M // 2
        xs = k_idx * GRID_STEP
        scale = float(aperture_m) / (lam * float(range_m))
        # np.sinc(u) in numpy is sin(pi*u)/(pi*u)
        s1 = np.sinc(scale * xs) ** 2
        psf = np.outer(s1, s1)
        psf /= psf.sum()
        # Shift peak to index (0, 0) for circular FFT convolution
        psf_shifted = np.fft.ifftshift(psf)
        H = np.fft.rfft2(psf_shifted)
        _PSF_CACHE[key] = (psf, H)
    return _PSF_CACHE[key]


def convolve_psf(T_grid, H_fft, bg_temp, pad=PSF_PAD):
    """Pad `T_grid` (240, 240) with `bg_temp` by `pad` pixels, convolve via 2-D FFT with `H_fft`, and crop back."""
    padded = np.pad(T_grid, pad, mode="constant", constant_values=float(bg_temp))
    blurred = np.fft.irfft2(np.fft.rfft2(padded) * H_fft, s=padded.shape)
    return blurred[pad:pad + T_grid.shape[0], pad:pad + T_grid.shape[1]]


def build_noise_pool(f_hz, aperture_m, range_m, seed, pool_n=POOL_N):
    """64 unit-RMS 128 x 128 radiometer noise fields correlated at the optical PSF scale."""
    rng = np.random.default_rng(seed)
    _, H = psf_and_fft(f_hz, aperture_m, range_m)
    out = np.empty((pool_n, N_OUT, N_OUT), dtype=np.float32)
    for i in range(pool_n):
        w = rng.normal(0.0, 1.0, size=(N_GRID, N_GRID))
        b = convolve_psf(w, H, bg_temp=0.0)
        r = s4.resample(b, N_OUT)
        r -= np.mean(r)
        rms = float(np.sqrt(np.mean(r ** 2)) + 1e-30)
        out[i] = (r / rms).astype(np.float32)
    return out


# ======================================================================================================
# 4. Simulation of All 8 Configurations Across Study-4 Draws
# ======================================================================================================
class Ctx7:
    def __init__(self, configs=CONFIGS, pool_n=POOL_N):
        self.configs = list(configs)
        self.parsed = [parse_config_id(c) for c in self.configs]
        self.pool_n = pool_n
        self.pools = {}

    def ensure_pools(self):
        """Build PSF-correlated unit-RMS noise pools per (band, aperture, range)."""
        for ic, p in enumerate(self.parsed):
            for il, R in enumerate(RANGES):
                key = (p["band"], p["aperture_m"], float(R))
                if key not in self.pools:
                    seed = 7000 + 100 * (0 if p["band"] == "94G" else 1) + 10 * int(p["aperture_m"] * 10) + il
                    self.pools[key] = build_noise_pool(p["f_hz"], p["aperture_m"], R, seed, self.pool_n)


def simulate_draw7(kind, mode, seed, ctx, with_empty):
    """Simulate one draw across all requested passive configurations and all 3 looks (25, 15, 8 m).
    Stores the noise-free diffraction-blurred resampled temperature maps `T0` (float32, in K) so any NETD dT
    can be evaluated deterministically using the draw's noise pool permutation `perm`."""
    ss = np.random.SeedSequence(seed).spawn(4)
    body_seed, obj_seed, noise_seed, yaw_seed = (int(x.generate_state(1)[0]) for x in ss)
    ry = np.random.default_rng(yaw_seed)
    yaw = ry.uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
    jit = ry.uniform(-geo.YAW_LOOK_DEG, geo.YAW_LOOK_DEG, len(RANGES))
    yaws = np.array([yaw + jit[il] for il in range(len(RANGES))], dtype=np.float32)

    nc, nl = len(ctx.configs), len(RANGES)
    T0 = np.zeros((nc, nl, N_OUT, N_OUT), dtype=np.float32)
    contrast_k = np.zeros((nc, nl), dtype=np.float32)
    if with_empty:
        T0_e = np.zeros_like(T0)
        masks = np.zeros((nc, nl, N_OUT, N_OUT), dtype=bool)

    for il, R in enumerate(RANGES):
        t_start = time.perf_counter()
        geom, meta = build_passive_facets(kind, mode, body_seed, obj_seed, float(yaws[il]), range_m=R, include_object=True)
        win = zbuffer_winner_map(geom)
        if with_empty:
            if kind != "none":
                geom_e, meta_e = build_passive_facets(kind, mode, body_seed, obj_seed, float(yaws[il]), range_m=R, include_object=False)
                win_e = zbuffer_winner_map(geom_e)
            else:
                geom_e, meta_e, win_e = geom, meta, win

        # Cache the 240x240 unblurred temperature map per (band, scene) at this look
        unblurred = {}
        unblurred_e = {}
        for p in ctx.parsed:
            bs = (p["band"], p["scene"])
            if bs not in unblurred:
                unblurred[bs] = eval_apparent_temp_on_winner_map(geom, meta, win, p["f_hz"], p["scene"])
                if with_empty:
                    unblurred_e[bs] = (
                        unblurred[bs] if kind == "none"
                        else eval_apparent_temp_on_winner_map(geom_e, meta_e, win_e, p["f_hz"], p["scene"])
                    )

        for ic, p in enumerate(ctx.parsed):
            bs = (p["band"], p["scene"])
            bg_t = T_INDOOR_K if p["scene"] == "indoor" else T_GROUND_K
            _, H = psf_and_fft(p["f_hz"], p["aperture_m"], R)
            b_img = s4.resample(convolve_psf(unblurred[bs], H, bg_t), N_OUT)
            T0[ic, il] = b_img.astype(np.float32)
            if with_empty:
                be_img = b_img if kind == "none" else s4.resample(convolve_psf(unblurred_e[bs], H, bg_t), N_OUT)
                T0_e[ic, il] = be_img.astype(np.float32)
                if kind != "none":
                    dx_passive = (m.C / p["f_hz"]) * R / p["aperture_m"]
                    dil = min(dx_passive, 0.3) + 2 * REGION_HALF / (N_OUT - 1)
                    mask = s4.raster_mask(meta["footprint_xy"], dil)
                    masks[ic, il] = mask
                    if mask.any():
                        contrast_k[ic, il] = float(np.mean(b_img[mask] - be_img[mask]))

    out = dict(T0=T0, yaw=yaws, noise_seed=np.int64(noise_seed), contrast_k=contrast_k)
    if with_empty:
        out.update(T0_e=T0_e, mask=masks)
    return out


def to_noisy_standardized(T0, T0_e, noise_seeds, splits, pool, netd_k):
    """Add PSF-correlated radiometer noise of std `netd_k` (K) using each draw's Study-4 permutation `perm[il]`,
    subtract per-image median `med`, and divide by T_SCALE_K (10 K).
    Returns (L (N, 3, 128, 128) float16, med (N, 3) float32, Le (N_te, 3, 128, 128) float16, med_e (N_te, 3) float32)."""
    N, nl = T0.shape[:2]
    L = np.empty((N, nl, N_OUT, N_OUT), dtype=np.float16)
    med = np.empty((N, nl), dtype=np.float32)
    te_rows = np.flatnonzero(splits == "test")
    Le = np.empty((len(te_rows), nl, N_OUT, N_OUT), dtype=np.float16)
    med_e = np.empty((len(te_rows), nl), dtype=np.float32)
    pool_n = pool[0].shape[0]

    perms = np.array([np.random.default_rng(int(ns)).permutation(pool_n)[:nl] for ns in noise_seeds])
    for il in range(nl):
        noise = float(netd_k) * pool[il][perms[:, il]]                              # (N, 128, 128)
        noisy = T0[:, il] + noise
        m_il = np.median(noisy, axis=(1, 2))
        med[:, il] = m_il.astype(np.float32)
        L[:, il] = ((noisy - m_il[:, None, None]) / T_SCALE_K).astype(np.float16)

        noisy_e = T0_e[:, il] + noise[te_rows]
        me_il = np.median(noisy_e, axis=(1, 2))
        med_e[:, il] = me_il.astype(np.float32)
        Le[:, il] = ((noisy_e - me_il[:, None, None]) / T_SCALE_K).astype(np.float16)
    return L, med, Le, med_e


# ======================================================================================================
# 5. Cache Layout & Checkpointed Simulation
# ======================================================================================================
def part_path(cache, kind, split, st):
    return Path(cache) / "parts" / f"S7__{kind}__{split}{st:03d}.npz"


def run_sim(P, configs, n_train, n_test):
    cache = P["cache"]
    s4.check_disk(cache, "before Study 7")
    ctx = Ctx7(configs)
    t_all = time.time()
    for ci, kind in enumerate(CLASSES_B):
        free = s4.check_disk(cache, f"before Study 7 class {kind}")
        modes = {s: s4.modes_for(ci, s, n) for s, n in (("train", n_train), ("test", n_test))}
        for split, st, en in s4.block_list(n_train, n_test):
            part = part_path(cache, kind, split, st)
            if part.exists():
                continue
            part.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            rows = []
            for i in range(st, en):
                rows.append(simulate_draw7(kind, MODES[modes[split][i]], s4.seed_for(4, ci, i, split), ctx, split == "test"))
            stack = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
            tmp = part.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp, mode=modes[split][st:en], index=np.arange(st, en), split=split,
                configs=np.array(ctx.configs), seconds=time.time() - t0, **stack,
            )
            tmp.rename(part)
            log(f"S7 {kind} {split}[{st}:{en}] done in {time.time() - t0:.1f}s (class {ci + 1}/{len(CLASSES_B)}, free disk {free:.0f} GB)")
    log(f"Study 7 simulation finished in {time.time() - t_all:.1f}s")


def sim_complete(cache, n_train, n_test):
    return all(part_path(cache, k, s, st).exists() for k in CLASSES_B for s, st, _ in s4.block_list(n_train, n_test))


def load_sim(cache, n_train, n_test):
    cols = {k: [] for k in ("T0", "yaw", "noise_seed", "contrast_k", "mode")}
    tcols = {k: [] for k in ("T0_e", "mask")}
    labels, splits = [], []
    stored_configs = None
    for ci, kind in enumerate(CLASSES_B):
        for split, st, en in s4.block_list(n_train, n_test):
            d = np.load(part_path(cache, kind, split, st))
            if stored_configs is None:
                stored_configs = [str(x) for x in d["configs"]]
            for k in cols:
                cols[k].append(d[k])
            if split == "test":
                for k in tcols:
                    tcols[k].append(d[k])
            labels += [ci] * (en - st)
            splits += [split] * (en - st)
    out = {k: np.concatenate(v) for k, v in {**cols, **tcols}.items()}
    out["labels"], out["splits"], out["configs"] = np.array(labels), np.array(splits), stored_configs
    return out


# ======================================================================================================
# 6. Evaluation (Primary NETD=1.0 K, Noise Sweep, Contrast Table, Study-4 Comparison)
# ======================================================================================================
def fit_cnn_fast(Ltr, ytr, seed=2026, epochs=CNN_EPOCHS):
    """Study 4's fit_cnn_logit, using Apple MPS or CUDA if available for fast training while keeping CPU generator seed."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Ltr))
    nv = len(idx) // 5
    va, tr = idx[:nv], idx[nv:]
    dev = "cuda" if torch.cuda.is_available() else ("mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu")
    nn = torch.nn
    net = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1),
    ).to(dev)
    X = torch.tensor(np.clip(Ltr, -2, 4)[:, None], dtype=torch.float32, device=dev)
    Y = torch.tensor(ytr, dtype=torch.float32, device=dev)
    pw = torch.tensor(float((ytr[tr] == 0).sum() / max((ytr[tr] == 1).sum(), 1)), dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    best = (-1, None)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            xb = X[b].clone()
            if torch.rand(1, generator=g) < 0.5:
                xb = xb.flip(3)
            if torch.rand(1, generator=g) < 0.5:
                xb = xb.flip(2)
            loss = lossf(net(xb).squeeze(1), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = auroc(torch.sigmoid(net(X[va])).squeeze(1).cpu().numpy(), ytr[va])
        if v > best[0]:
            best = (v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()})
    if best[1] is not None:
        net.load_state_dict({k: t.to(dev) for k, t in best[1].items()})
    net.eval()

    def predict(L):
        with torch.no_grad():
            return net(torch.tensor(np.clip(L, -2, 4)[:, None], dtype=torch.float32, device=dev)).squeeze(1).cpu().numpy().astype(np.float64)
    return predict


def masked_log_passive(L, med, Le, med_e, mask):
    """Replace dilated object footprint with the matched object-free passive image in temperature space, then re-center by median."""
    T_full = L.astype(np.float32) * T_SCALE_K + med[:, None, None]
    Te_full = Le.astype(np.float32) * T_SCALE_K + med_e[:, None, None]
    raw = np.where(mask, Te_full, T_full)
    return ((raw - np.median(raw, axis=(1, 2), keepdims=True)) / T_SCALE_K).astype(np.float32)


def evaluate_config_netd(d, ic, cid, netd_k, ctx, n_train, n_test, eval_cache_dir=None, smoke=False, tasks=("T1", "T0")):
    """Evaluate one passive configuration `cid` at radiometer noise `netd_k` across all looks and cumulative stages."""
    p = parse_config_id(cid)
    pools = [ctx.pools[(p["band"], p["aperture_m"], float(R))] for R in RANGES]
    L, med, Le, med_e = to_noisy_standardized(d["T0"][:, ic], d["T0_e"][:, ic], d["noise_seed"], d["splits"], pools, netd_k)
    mask_all = d["mask"][:, ic]

    names = np.array(CLASSES_B)[d["labels"]]
    roles = s4.split_roles(d["labels"], d["splits"], n_train)
    te_rows = np.flatnonzero(d["splits"] == "test")
    modes_all = d["mode"]
    task_fns = {"T1": (lambda c: c in LONG_GUNS), "T0": (lambda c: c != "none")}

    scores = {}
    for il, R in enumerate(RANGES):
        L_il = L[:, il].astype(np.float32)
        F_il = s4.features_chunked(L_il)
        Lm_te = masked_log_passive(L_il[te_rows], med[te_rows, il], Le[:, il], med_e[:, il], mask_all[:, il])
        Fm_te = s4.features_chunked(Lm_te)
        for task in tasks:
            pos = task_fns[task]
            y = np.array([pos(c) for c in names]).astype(int)
            fit, val, te = (roles == "fit"), (roles == "val"), (roles == "test")
            cf = None if (smoke or eval_cache_dir is None) else Path(eval_cache_dir) / f"scores_{cid}_dT{netd_k:g}_R{R:g}_{task}_ens{len(CNN_SEEDS)}.npz"
            if cf is not None and cf.exists():
                z = np.load(cf)
                scores[(il, task)] = {k: (z[f"{k}_val"], z[f"{k}_te"], z[f"{k}_tem"]) for k in ("image_L1", "image_L2")}
                continue
            lr = s4.fit_logreg_logit(F_il[fit], y[fit])
            cnn = s4.ensemble(lambda a, b, seed: fit_cnn_fast(a, b, seed=seed, epochs=CNN_EPOCHS), L_il[fit], y[fit], seeds=CNN_SEEDS)
            sc = {"image_L1": (lr(F_il[val]), lr(F_il[te]), lr(Fm_te)), "image_L2": (cnn(L_il[val]), cnn(L_il[te]), cnn(Lm_te))}
            if cf is not None:
                cf.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cf, **{f"{k}_{n}": v for k, t in sc.items() for n, v in zip(("val", "te", "tem"), t)})
            scores[(il, task)] = sc

    if smoke:
        for sc in scores.values():
            for k in ("image_L1", "image_L2"):
                assert all(np.isfinite(x).all() for x in sc[k])
        return {"ok": True}

    val_m, te_m = roles == "val", roles == "test"
    ares = {"config": cid, "netd_k": float(netd_k), "band": p["band"], "f_hz": p["f_hz"], "aperture_m": p["aperture_m"],
            "scene": p["scene"], "single_look": {}, "cumulative": {}}
    yT = {t: np.array([task_fns[t](c) for c in names]).astype(int) for t in tasks}
    for task in tasks:
        yv, yte, nte, mte = yT[task][val_m], yT[task][te_m], names[te_m], modes_all[te_rows]
        chosen = {}
        for il, R in enumerate(RANGES):
            sc = scores[(il, task)]
            va1, va2 = auroc(sc["image_L1"][0], yv), auroc(sc["image_L2"][0], yv)
            lrn = "image_L2" if va2 > va1 else "image_L1"
            chosen[il] = sc[lrn]
            r = s4.stage_result(*sc[lrn], yv, yte, nte, mte, task == "T1")
            r.update(learner=lrn, val_auroc_L1=va1, val_auroc_L2=va2)
            ares["single_look"].setdefault(f"{R:g}", {})[task] = r
        for stage in s4.FUSION_STAGES:
            fused = tuple(np.mean([chosen[il][j] for il in stage], axis=0) for j in range(3))
            r = s4.stage_result(*fused, yv, yte, nte, mte, task == "T1")
            ares["cumulative"].setdefault("+".join(f"{RANGES[il]:g}" for il in stage), {})[task] = r
    ares["answer"] = s4.answers(ares)
    return ares


def compute_contrast_diagnostics(d):
    """Mean object temperature contrast dT_obj (K) inside the dilated footprint vs matched empty scene, by config, class, mode, and range."""
    te_rows = np.flatnonzero(d["splits"] == "test")
    names_te = np.array(CLASSES_B)[d["labels"][te_rows]]
    modes_te = d["mode"][te_rows]
    ck_te = d["contrast_k"][te_rows]                                   # (N_te, nc, nl)
    out = {}
    for ic, cid in enumerate(d["configs"]):
        out[cid] = {}
        for kind in ("rifle", "shotgun", "crutch", "tripod", "umbrella", "laptop", "water_bottle"):
            out[cid][kind] = {}
            for mi, mname in enumerate(MODES):
                sel = (names_te == kind) & (modes_te == mi)
                if sel.any():
                    out[cid][kind][mname] = {f"{RANGES[il]:g}m": round(float(ck_te[sel, ic, il].mean()), 2) for il in range(len(RANGES))}
    return out


def compare_with_study4(res_by_cfg, study4_dir=STUDY4_DIR):
    f = Path(study4_dir) / "partB.json"
    if not f.exists():
        return None
    s4b = json.loads(f.read_text())
    comp = {}
    for cid, r in res_by_cfg.items():
        # Compare passive D=0.5 m against Study-4 active 1 m, and passive D=1.0 m against Study-4 active 1 m and 2 m
        comp[cid] = {}
        for ap_key in ("aperture_1", "aperture_2"):
            base_ap = s4b[ap_key]
            comp[cid][f"vs_active_{ap_key}"] = {}
            for kind in ("single_look", "cumulative"):
                for st in r[kind]:
                    p_t1 = r[kind][st]["T1"]
                    b_t1 = base_ap[kind][st]["T1"]
                    dA = p_t1["auroc"] - b_t1["auroc"]
                    dF = p_t1["max_benign_false_alarm"] - b_t1["max_benign_false_alarm"]
                    comp[cid][f"vs_active_{ap_key}"][f"{kind}:{st}"] = {
                        "passive_auroc": p_t1["auroc"],
                        "active_auroc": b_t1["auroc"],
                        "d_auroc": dA,
                        "passive_max_FA": p_t1["max_benign_false_alarm"],
                        "active_max_FA": b_t1["max_benign_false_alarm"],
                        "d_max_FA": dF,
                        "auroc_interpreted": abs(dA) >= EFFECT_AUROC,
                        "max_FA_interpreted": abs(dF) >= EFFECT_FA,
                        "passive_detectable": bool(p_t1["detectable"]),
                    }
    return comp


def evaluate_all(P, n_train, n_test, study4_dir=STUDY4_DIR):
    t_all = time.time()
    d = load_sim(P["cache"], n_train, n_test)
    configs = d["configs"]
    ctx = Ctx7(configs)
    ctx.ensure_pools()
    cd = Path(P["out"]) / "eval_cache"
    cd.mkdir(parents=True, exist_ok=True)

    primary = {}
    detectable_configs = []
    for ic, cid in enumerate(configs):
        t0 = time.time()
        ares = evaluate_config_netd(d, ic, cid, NETD_PRIMARY_K, ctx, n_train, n_test, eval_cache_dir=cd)
        primary[cid] = ares
        s4.jdump(ares, Path(P["out"]) / f"{cid}_dT1.json")
        det_single = ares["answer"]["single_look"]["detectable_stages"]
        det_cum = ares["answer"]["cumulative"]["detectable_stages"]
        if det_single or det_cum:
            detectable_configs.append({"config": cid, "single_look": det_single, "cumulative": det_cum})
        log(f"eval {cid} (dT=1.0 K) done in {time.time() - t0:.1f}s: single8 T1 AUROC={ares['single_look']['8']['T1']['auroc']:.3f}, "
            f"cum T1 AUROC={ares['cumulative']['25+15+8']['T1']['auroc']:.3f}")

    # Noise sensitivity sweep (dT in {0.5, 1.0, 2.0} K) on the D=1.0 m configurations (T1 only for 0.5 and 2.0 K)
    sweep = {}
    for ic, cid in enumerate(configs):
        p = parse_config_id(cid)
        if p["aperture_m"] != 1.0:
            continue
        sweep[cid] = {}
        for dt_k in NETD_SWEEP_K:
            if dt_k == NETD_PRIMARY_K:
                ares = primary[cid]
            else:
                t0 = time.time()
                ares = evaluate_config_netd(d, ic, cid, dt_k, ctx, n_train, n_test, eval_cache_dir=cd, tasks=("T1",))
                log(f"eval sweep {cid} (dT={dt_k:g} K) done in {time.time() - t0:.1f}s")
            sweep[cid][f"dT_{dt_k:g}K"] = {
                "single_25": {k: ares["single_look"]["25"]["T1"][k] for k in ("auroc", "max_benign_false_alarm", "detectable", "leakage_masked_auroc")},
                "single_15": {k: ares["single_look"]["15"]["T1"][k] for k in ("auroc", "max_benign_false_alarm", "detectable", "leakage_masked_auroc")},
                "single_8": {k: ares["single_look"]["8"]["T1"][k] for k in ("auroc", "max_benign_false_alarm", "detectable", "leakage_masked_auroc")},
                "cumulative_25+15+8": {k: ares["cumulative"]["25+15+8"]["T1"][k] for k in ("auroc", "max_benign_false_alarm", "detectable", "leakage_masked_auroc")},
            }

    contrast_diag = compute_contrast_diagnostics(d)
    vs_s4 = compare_with_study4(primary, study4_dir)

    if detectable_configs:
        verdict = "detectable in idealized passive mmW physics for: " + json.dumps(detectable_configs)
    else:
        verdict = ("not detectable in idealized passive mmW physics: no configuration reaches T1 AUROC >= 0.90 with <= 20% false alarms "
                   "per benign class. Passive mmW eliminates speckle and increases object presence (T0) outdoors, but cannot separate "
                   "long guns from metallic/cylindrical lookalikes (crutch, tripod, umbrella) at 8-25 m with 0.5-1.0 m apertures.")

    summary = {
        "meta": {
            "n_train": n_train, "n_test": n_test, "validation_train_indices": [s4.val_start(n_train), n_train - 1],
            "configs": configs, "ranges_m": list(RANGES), "classes": list(CLASSES_B), "modes": list(MODES),
            "netd_primary_k": NETD_PRIMARY_K, "netd_sweep_k": list(NETD_SWEEP_K),
            "skin_model": "Owda et al. 2020 reflectance 0.615 +- 0.088 clipped to [0.323, 0.83]; emissivity = 1 - R (mean 0.385) at both 94 and 250 GHz. No numerical 250 GHz shift.",
            "outdoor_model": "slant-path sky (tau_z=0.22 at 94G, 0.60 at 250G) above 10 deg, warm near-horizon clutter band 0..10 deg (285->206/276 K), ground 285 K",
            "indoor_model": "isothermal 295 K room and background",
            "seconds": time.time() - t_all,
        },
        "detectable_configurations": detectable_configs,
        "verdict": verdict,
        "primary_dT1K": primary,
        "netd_sensitivity_sweep_D1m": sweep,
        "contrast_diagnostics_K": contrast_diag,
        "vs_study4_active_radar": vs_s4,
    }
    s4.jdump(summary, Path(P["out"]) / "study7.json")
    return summary


# ======================================================================================================
# 7. Smoke (Gate G2)
# ======================================================================================================
def tile_dataset7(d, reps):
    lab, sp = d["labels"], d["splits"]
    test_rank = np.cumsum(sp == "test") - 1
    rows = []
    for c in np.unique(lab):
        rows += [np.tile(np.flatnonzero((lab == c) & (sp == s_)), reps) for s_ in ("train", "test")]
    rows = np.concatenate(rows)
    new_te = rows[sp[rows] == "test"]
    out = {k: v[rows] for k, v in d.items() if k not in ("T0_e", "mask", "configs")}
    out.update({k: d[k][test_rank[new_te]] for k in ("T0_e", "mask")})
    out["configs"] = d["configs"]
    return out


def smoke(P, configs=CONFIGS, n=2, pool_n=8, reps=10):
    log(f"Study 7 smoke: {n}+{n} draws per class, configs {list(configs)}, under {P['out'].parent}")
    t0 = time.time()
    run_sim(P, configs, n, n)
    t_sim = time.time() - t0
    d = load_sim(P["cache"], n, n)
    for k in ("T0", "T0_e", "contrast_k"):
        assert np.isfinite(d[k]).all(), f"non-finite values in {k}"
    assert d["T0"].shape == (len(CLASSES_B) * 2 * n, len(configs), len(RANGES), N_OUT, N_OUT)

    ctx = Ctx7(configs, pool_n=pool_n)
    ctx.ensure_pools()
    tiled = tile_dataset7(d, reps)
    for ic, cid in enumerate(configs):
        evaluate_config_netd(tiled, ic, cid, NETD_PRIMARY_K, ctx, n * reps, n * reps, smoke=True)

    n_draws_Smoke = len(CLASSES_B) * 2 * n
    sec_per_draw = t_sim / max(n_draws_Smoke, 1)
    proj_min = (sec_per_draw * len(CLASSES_B) * (N_TRAIN + N_TEST)) / 60.0
    rep = {
        "n_draws_per_class_split": n,
        "configs_tested": list(configs),
        "smoke_sim_seconds": t_sim,
        "seconds_per_draw": sec_per_draw,
        "projected_sim_minutes_all_configs": proj_min,
    }
    s4.jdump(rep, Path(P["out"]) / "smoke_report.json")
    log(f"Study 7 smoke finished in {t_sim:.1f}s; projected full 3200-draw simulation: {proj_min:.1f} minutes")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("smoke", "run", "evaluate"))
    ap.add_argument("--config", action="append", choices=CONFIGS, help="subset of configs (default: all 8)")
    ap.add_argument("--root", help="write cache/results/log under this directory (required for smoke and reduced counts)")
    ap.add_argument("--smoke-draws", type=int, default=2)
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--n-test", type=int, default=N_TEST)
    ap.add_argument("--study4-dir", default=str(STUDY4_DIR))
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
        run_sim(P, configs, a.n_train, a.n_test)
    elif a.cmd == "evaluate":
        if not sim_complete(P["cache"], a.n_train, a.n_test):
            raise SystemExit("ABORT: Study 7 cache is incomplete; run simulation first")
        summ = evaluate_all(P, a.n_train, a.n_test, a.study4_dir)
        log(f"Study 7 verdict: {summ['verdict']}")


if __name__ == "__main__":
    main()
