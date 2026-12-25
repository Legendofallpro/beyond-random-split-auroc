#!/usr/bin/env python3
"""Physical-optics (PO) facet simulator for concealed-object feasibility (physics/PREREGISTRATION.md).

SIMULATION UPPER BOUNDS, not measured performance. Monostatic-equivalent virtual array in the
plane z=0 looking along +z; a torso patch (cylinder) at range R; metal objects placed on it;
stepped-frequency data; focused back-projection onto a plane near the object.

Each flat facet contributes the far-field PO integral of a rectangular plate:
  a = Gamma * sqrt(4*pi) * A / lambda * cos(obliquity) * sinc(q.u * su/2) * sinc(q.v * sv/2)
with q = k (d_i - d_s), so a large flat plate built from facets reproduces its specular lobe
(sigma = 4*pi*A^2/lambda^2 at normal incidence). Not modelled: polarization, edge diffraction
beyond PO, multiple scattering, element patterns, motion.
"""
import math

import numpy as np

C = 299_792_458.0
K_BOLTZ = 1.380649e-23
T0 = 290.0

# ---- Sourced parameters (see physics/PREREGISTRATION.md) ---------------------------------
SKIN_REFLECTANCE_MEAN = 0.615   # Owda et al. 2020, 80-100 GHz, n=50
SKIN_REFLECTANCE_SD = 0.088
SKIN_REFLECTANCE_RANGE = (0.323, 0.83)
CLOTHING_TWO_WAY_LOSS_DB = (0.0, 6.0)  # Bjarnason 2004: <3 dB one-way for common fabrics <=300 GHz
FRONT_ENDS = {  # datasheet values; BGT60 Tx power from distributor listing (unverified)
    "BGT60TR13C": {"pt_dbm": 14.5, "nf_db": 12.0, "source": "Tx: distributor listing (UNVERIFIED); NF: ASSUMED = IWR6843"},
    "IWR6843": {"pt_dbm": 12.0, "nf_db": 12.0, "source": "TI SWRS219F"},
    "AWR2243": {"pt_dbm": 13.0, "nf_db": 13.0, "source": "TI AWR2243 datasheet"},
}

# ---- ASSUMED parameters (no primary source; swept or flagged) ------------------------------
FACET_TILT_SD_DEG = 3.0       # skin/torso contour irregularity
FACET_DEPTH_SD_M = 0.001
CLOTH_POWER_REFLECTANCE = 0.01
CLOTH_TILT_SD_DEG = 10.0
DIFFUSE_SIGMA0 = 0.1          # backscatter coefficient for the diffuse SNR bound
SYSTEM_LOSS_DB = 3.0


def sinc(x):
    return np.sinc(x / np.pi)  # sin(x)/x


# ---- Link budget (Q1) ----------------------------------------------------------------------
def fmcw_snr_db(pt_dbm, gt_dbi, gr_dbi, f_hz, sigma_m2, range_m, n_rx, t_active_s, nf_db, loss_db=SYSTEM_LOSS_DB):
    """Coherent-integration radar equation: SNR = Pt Gt Gr lambda^2 sigma (N_rx T) / ((4pi)^3 R^4 k T0 F L)."""
    lam = C / f_hz
    num = 10 ** ((pt_dbm - 30) / 10) * 10 ** ((gt_dbi + gr_dbi) / 10) * lam ** 2 * sigma_m2 * n_rx * t_active_s
    den = (4 * math.pi) ** 3 * range_m ** 4 * K_BOLTZ * T0 * 10 ** ((nf_db + loss_db) / 10)
    return 10 * math.log10(num / den)


def plate_rcs(area_m2, f_hz, reflectance=1.0):
    """Normal-incidence PO RCS of a flat plate: 4 pi A^2 / lambda^2 (times power reflectance)."""
    return reflectance * 4 * math.pi * area_m2 ** 2 / (C / f_hz) ** 2


def resolution_cell(f_hz, range_m, aperture_x, aperture_y, bandwidth_hz):
    """Monostatic-equivalent cross-range lambda R/(2D) per axis and range resolution c/(2B)."""
    lam = C / f_hz
    return lam * range_m / (2 * aperture_x), lam * range_m / (2 * aperture_y), C / (2 * bandwidth_hz)


# ---- Front-end configurations ------------------------------------------------------------
def planar_array(nx, ny, dx, dy):
    xs = (np.arange(nx) - (nx - 1) / 2) * dx
    ys = (np.arange(ny) - (ny - 1) / 2) * dy
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)


def make_config(cid, f_c, bandwidth, range_m, aperture=None, n_freq=16, scene_half=0.15, image_half=0.10, n_pix=40):
    """Build a configuration. `aperture` = (nx, ny, dx, dy) for filled arrays, or ('sparse', Dx, Dy)
    for large apertures sampled just finely enough to keep grating lobes outside the scene."""
    lam = C / f_c
    if aperture[0] == "sparse":
        _, Dx, Dy = aperture
        dmax = 0.8 * range_m * lam / (2 * (scene_half + image_half))  # two-way grating period > scene+image
        nx = max(2, int(math.ceil(Dx / dmax)) + 1)
        ny = max(2, int(math.ceil(Dy / dmax)) + 1)
        elems = planar_array(nx, ny, Dx / (nx - 1), Dy / (ny - 1))
        ap_x, ap_y = Dx, Dy
    else:
        nx, ny, dx, dy = aperture
        elems = planar_array(nx, ny, dx, dy)
        ap_x, ap_y = max(nx - 1, 1) * dx + dx, max(ny - 1, 1) * dy + dy
    freqs = f_c + (np.arange(n_freq) - (n_freq - 1) / 2) * bandwidth / n_freq
    g = np.linspace(-image_half, image_half, n_pix)
    return {"id": cid, "f_c": f_c, "bandwidth": bandwidth, "range": range_m, "elements": elems,
            "aperture_m": (ap_x, ap_y), "freqs": freqs, "grid": g, "scene_half": scene_half, "n_pix": n_pix}


# ---- Scene ------------------------------------------------------------------------------
def _rot(axis, ang):
    axis = np.asarray(axis, float); axis /= np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _jitter_normals(n, sd_deg, rng):
    if sd_deg <= 0:
        return n
    p = n + rng.normal(0, math.radians(sd_deg), n.shape)
    p -= (p * n).sum(1, keepdims=True) * n  # tangential perturbation
    out = n + p
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def rect_facets(width, height, step):
    """Facet centres/sizes tiling a width x height rectangle in its local (u, v) plane."""
    nu, nv = max(1, int(math.ceil(width / step))), max(1, int(math.ceil(height / step)))
    su, sv = width / nu, height / nv
    u = (np.arange(nu) - (nu - 1) / 2) * su
    v = (np.arange(nv) - (nv - 1) / 2) * sv
    U, V = np.meshgrid(u, v, indexing="ij")
    return np.stack([U.ravel(), V.ravel()], 1), su, sv


# Object shapes as lists of (centre_u, centre_v, width, height, rot_deg) rectangles in object frame (m).
SHAPES = {
    "handgun": {"rects": [(0.0, 0.0, 0.185, 0.035, 0.0),            # slide
                          (-0.055, -0.055, 0.055, 0.090, 20.0)],    # grip, raked
                "standoff": 0.030, "tilt_sd": 5.0},
    "phone": {"rects": [(0.0, 0.0, 0.150, 0.072, 0.0)], "standoff": 0.008, "tilt_sd": 1.0},
    # POST-HOC benign confounder: metal-cased power bank, as thick as the pistol is proud of the skin
    "powerbank": {"rects": [(0.0, 0.0, 0.140, 0.070, 0.0)], "standoff": 0.025, "tilt_sd": 1.0},
    "knife": {"rects": [(0.055, 0.0, 0.110, 0.025, 0.0), (-0.050, 0.0, 0.100, 0.025, 0.0)],
              "standoff": 0.010, "tilt_sd": 2.0},
}
CLASSES = ("none", "handgun", "phone", "keys")


def object_rects(kind, rng):
    if kind == "keys":
        n = rng.integers(3, 6)
        return [(rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), 0.06, 0.02, rng.uniform(0, 180),
                 rng.uniform(-30, 30), rng.uniform(0.005, 0.015)) for _ in range(n)]
    s = SHAPES[kind]
    return [(cu, cv, w, h, r, None, s["standoff"]) for cu, cv, w, h, r in s["rects"]]


def make_scene(kind, cfg, body_seed, obj_seed, params=None, include_object=True):
    """Facet arrays (centres, normals, u-axes, v-axes, su, sv, amplitude) plus metadata.

    The body/clothing draw depends only on `body_seed` and the object draw only on `obj_seed`, so
    include_object=False reproduces exactly the same body with the object removed (leakage control).
    """
    p = {"tilt_sd": FACET_TILT_SD_DEG, "depth_sd": FACET_DEPTH_SD_M, "cloth_refl": CLOTH_POWER_REFLECTANCE,
         "body_refl": None,   # body_refl (study 3): fixed torso power reflectance; None = study-1/2 skin draw
         "step": 0.01}        # body facet pitch in m (study 4 spike: 0.02 = coarse); 0.01 reproduces studies 1-3
    p.update(params or {})
    rb_rng = np.random.default_rng(body_seed)
    R = cfg["range"] + rb_rng.uniform(-0.03, 0.03)          # true range differs from focus range
    rb = rb_rng.uniform(0.12, 0.20)
    refl = float(np.clip(rb_rng.normal(SKIN_REFLECTANCE_MEAN, SKIN_REFLECTANCE_SD), *SKIN_REFLECTANCE_RANGE))
    if p["body_refl"] is not None:     # the skin draw above is still consumed so all other draws are unchanged
        refl = float(p["body_refl"])
    loss_db = rb_rng.uniform(*CLOTHING_TWO_WAY_LOSS_DB)
    t_amp = 10 ** (-loss_db / 20)
    half, step = cfg["scene_half"], p["step"]
    xs = np.arange(-half + step / 2, half, step)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    X, Y = X.ravel(), Y.ravel()
    phi = X / rb
    cen = np.stack([rb * np.sin(phi), Y, R + rb - rb * np.cos(phi)], 1)
    nrm = np.stack([np.sin(phi), np.zeros_like(phi), -np.cos(phi)], 1)   # points toward the sensor
    nrm = _jitter_normals(nrm, p["tilt_sd"], rb_rng)
    cen = cen + nrm * rb_rng.normal(0, p["depth_sd"], (len(cen), 1))
    uax = np.stack([np.cos(phi), np.zeros_like(phi), np.sin(phi)], 1)
    cloth_off = rb_rng.uniform(0.01, 0.02, (len(cen), 1))
    cloth_n = _jitter_normals(nrm.copy(), CLOTH_TILT_SD_DEG, rb_rng)
    keep = np.ones(len(cen), bool)
    meta = {"kind": kind if include_object else "none", "range_true": R, "skin_reflectance": refl,
            "cloth_loss_db": loss_db, "body_radius": rb}
    obj_facets, footprint = [], []
    if kind != "none" and include_object:
        o = np.random.default_rng(obj_seed)
        oc = np.array([o.uniform(-0.04, 0.04), o.uniform(-0.04, 0.04)])
        rot = math.radians(o.uniform(-45, 45))
        tilt_axis = o.normal(size=3); tilt_axis[2] = 0
        tilt = math.radians(o.normal(0, 5.0))  # ~95% within +-10 deg
        ph0 = oc[0] / rb
        base_c = np.array([rb * math.sin(ph0), oc[1], R + rb - rb * math.cos(ph0)])
        base_n = np.array([math.sin(ph0), 0.0, -math.cos(ph0)])
        base_u = np.array([math.cos(ph0), 0.0, math.sin(ph0)])
        base_v = np.cross(base_n, base_u)
        Rt = _rot(tilt_axis, tilt) @ _rot(base_n, rot)
        n0, u0, v0 = Rt @ base_n, Rt @ base_u, Rt @ base_v
        tilt_sd = SHAPES.get(kind, {"tilt_sd": 3.0})["tilt_sd"]
        for cu, cv, w, h, rdeg, extra_tilt, standoff in object_rects(kind, o):
            Rr = _rot(n0, math.radians(rdeg))
            uu, vv, nn = Rr @ u0, Rr @ v0, n0.copy()
            if extra_tilt is not None:
                Rk = _rot(uu, math.radians(extra_tilt)); vv, nn = Rk @ vv, Rk @ nn
            loc, su, sv = rect_facets(w, h, 0.005)
            centre = base_c + cu * u0 + cv * v0 + standoff * base_n       # proud of the skin, toward sensor
            c3 = centre + loc[:, :1] * uu + loc[:, 1:] * vv
            nn_all = _jitter_normals(np.repeat(nn[None], len(c3), 0), tilt_sd, o)
            obj_facets.append((c3, nn_all, np.repeat(uu[None], len(c3), 0), np.repeat(vv[None], len(c3), 0),
                               np.full(len(c3), su), np.full(len(c3), sv), np.full(len(c3), t_amp)))
            footprint.append(c3[:, :2])
            uh, vh = uu[:2] / np.linalg.norm(uu[:2]), vv[:2] / np.linalg.norm(vv[:2])
            rel = np.stack([X, Y], 1) - centre[:2][None]
            keep &= ~((np.abs(rel @ uh) <= w / 2) & (np.abs(rel @ vh) <= h / 2))   # skin shadowed by object
        meta.update(object_centre=oc.tolist(), rotation_deg=math.degrees(rot), tilt_deg=math.degrees(tilt))
    vax = np.cross(nrm, uax)
    facets = [(cen[keep], nrm[keep], uax[keep], vax[keep], np.full(keep.sum(), step), np.full(keep.sum(), step),
               np.full(keep.sum(), math.sqrt(refl) * t_amp))] + obj_facets
    if p["cloth_refl"] > 0:
        facets.append((cen + nrm * cloth_off, cloth_n, uax, np.cross(cloth_n, uax), np.full(len(cen), step),
                       np.full(len(cen), step), np.full(len(cen), math.sqrt(p["cloth_refl"]))))
    out = [np.concatenate([f[i] for f in facets]) for i in range(7)]
    meta["footprint_xy"] = np.concatenate(footprint) if footprint else np.zeros((0, 2))
    return out, meta


# ---- Forward model and imaging ------------------------------------------------------------
def forward(scene, cfg, chunk=256):
    """Monostatic-equivalent stepped-frequency data s[k, e] (complex64)."""
    cen, nrm, uax, vax, su, sv, gam = scene
    E = cfg["elements"]
    out = np.zeros((len(cfg["freqs"]), len(E)), np.complex64)
    area = (su * sv)[:, None]
    for s0 in range(0, len(cen), chunk):
        c = cen[s0:s0 + chunk]
        d = c[:, None, :] - E[None, :, :]                 # facet <- element vector (F, E, 3)
        dist = np.linalg.norm(d, axis=2)
        di = d / dist[..., None]                            # incident direction (element -> facet)
        n = nrm[s0:s0 + chunk][:, None, :]
        cosob = np.clip(-(di * n).sum(2), 0, None)          # facet must face the element
        qu = (di * uax[s0:s0 + chunk][:, None, :]).sum(2)   # q = k (d_i - d_s) = 2k d_i (monostatic)
        qv = (di * vax[s0:s0 + chunk][:, None, :]).sum(2)
        g = (gam[s0:s0 + chunk, None] * area[s0:s0 + chunk] * cosob / dist ** 2).astype(np.float32)
        for ki, f in enumerate(cfg["freqs"]):
            k = 2 * math.pi * f / C
            pat = sinc(k * qu * su[s0:s0 + chunk, None]) * sinc(k * qv * sv[s0:s0 + chunk, None])
            amp = g * pat * (math.sqrt(4 * math.pi) * f / C)
            out[ki] += (amp * np.exp(-2j * k * dist)).sum(0).astype(np.complex64)
    return out


def image_plane(cfg, focus_offset=-0.015):
    g = cfg["grid"]
    X, Y = np.meshgrid(g, g, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), np.full(X.size, cfg["range"] + focus_offset)], 1)


def backproject(data, cfg, pix=None, chunk=512):
    """Focused back-projection with R^2 compensation; returns complex image (n_pix, n_pix)."""
    pix = image_plane(cfg) if pix is None else pix
    E = cfg["elements"]
    img = np.zeros(len(pix), np.complex128)
    for p0 in range(0, len(pix), chunk):
        d = np.linalg.norm(pix[p0:p0 + chunk, None, :] - E[None], axis=2)
        w = d ** 2
        for ki, f in enumerate(cfg["freqs"]):
            k = 2 * math.pi * f / C
            img[p0:p0 + chunk] += (w * np.exp(2j * k * d)) @ data[ki]
    n = cfg["n_pix"]
    return img.reshape(n, n) if len(img) == n * n else img


def noise_image(cfg, rng, sigma, pix=None):
    """Back-projected complex white noise of per-sample std `sigma` (linear, so added separately)."""
    shape = (len(cfg["freqs"]), len(cfg["elements"]))
    n = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64) * (sigma / math.sqrt(2))
    return backproject(n, cfg, pix)


def simulate_image(kind, cfg, seed, snr_db, params=None, with_matched_empty=False, unit_noise=None):
    """Noisy complex image for one draw (seed -> body, object and noise seeds).

    Noise is scaled so the median noise-free image magnitude (skin-dominated) sits snr_db above
    the image-noise RMS. The matched empty image reuses the identical body, clothing and noise.
    """
    ss = np.random.SeedSequence(seed).spawn(3)
    body_seed, obj_seed, noise_seed = (int(x.generate_state(1)[0]) for x in ss)
    scene, meta = make_scene(kind, cfg, body_seed, obj_seed, params)
    img0 = backproject(forward(scene, cfg), cfg)
    unit = noise_image(cfg, np.random.default_rng(noise_seed), 1.0) if unit_noise is None else unit_noise
    ref = np.median(np.abs(img0))
    scale = ref / 10 ** (snr_db / 20) / (np.sqrt(np.mean(np.abs(unit) ** 2)) + 1e-30)
    img = img0 + scale * unit
    empty = None
    if with_matched_empty and kind != "none":
        scene_e, _ = make_scene(kind, cfg, body_seed, obj_seed, params, include_object=False)
        empty = backproject(forward(scene_e, cfg), cfg) + scale * unit
    return img, empty, meta


# ---- Torch backend (multithreaded CPU); numerically checked against the numpy reference ------
def _torch():
    try:
        import torch
        return torch
    except ImportError:  # pragma: no cover
        return None


def _phase(torch, k, d64):
    """exp(j*k*d) with the phase wrapped in float64 before casting (keeps precision at 15 m)."""
    ph = torch.remainder(k * d64, 2 * math.pi).float()
    return torch.polar(torch.ones_like(ph), ph)


def backproject_fast(data, cfg, pix=None, chunk=256):
    torch = _torch()
    if torch is None:
        return backproject(data, cfg, pix)
    pix = image_plane(cfg) if pix is None else pix
    E = torch.tensor(cfg["elements"], dtype=torch.float64)
    P = torch.tensor(pix, dtype=torch.float64)
    D = torch.tensor(np.asarray(data, np.complex64))
    out = torch.zeros(len(pix), dtype=torch.complex64)
    for p0 in range(0, len(pix), chunk):
        d = torch.cdist(P[p0:p0 + chunk], E)
        w = (d ** 2).float()
        for ki, f in enumerate(cfg["freqs"]):
            out[p0:p0 + chunk] += (w * _phase(torch, 2 * (2 * math.pi * f / C), d)) @ D[ki]
    n = cfg["n_pix"]
    return out.reshape(n, n).numpy().astype(np.complex128)


def forward_fast(scene, cfg, chunk=128):
    torch = _torch()
    if torch is None:
        return forward(scene, cfg)
    cen, nrm, uax, vax, su, sv, gam = (torch.tensor(np.asarray(a), dtype=torch.float64) for a in scene)
    E = torch.tensor(cfg["elements"], dtype=torch.float64)
    out = torch.zeros((len(cfg["freqs"]), len(E)), dtype=torch.complex64)
    for s0 in range(0, len(cen), chunk):
        sl = slice(s0, s0 + chunk)
        d = cen[sl, None, :] - E[None]
        dist = torch.linalg.norm(d, dim=2)
        di = d / dist[..., None]
        cosob = torch.clamp(-(di * nrm[sl, None, :]).sum(2), min=0)
        qu = (di * uax[sl, None, :]).sum(2)
        qv = (di * vax[sl, None, :]).sum(2)
        g = gam[sl, None] * (su[sl] * sv[sl])[:, None] * cosob / dist ** 2
        for ki, f in enumerate(cfg["freqs"]):
            k = 2 * math.pi * f / C
            pat = torch.sinc(k * qu * su[sl, None] / math.pi) * torch.sinc(k * qv * sv[sl, None] / math.pi)
            amp = (g * pat * (math.sqrt(4 * math.pi) * f / C)).float()
            out[ki] += (amp * _phase(torch, -2 * k, dist)).sum(0)
    return out.numpy()


def noise_pool(cfg, n, seed):
    """n back-projected unit-variance white-noise images (class-independent, reused across draws)."""
    rng = np.random.default_rng(seed)
    shape = (len(cfg["freqs"]), len(cfg["elements"]))
    pool = []
    for _ in range(n):
        z = ((rng.normal(size=shape) + 1j * rng.normal(size=shape)) / math.sqrt(2)).astype(np.complex64)
        pool.append(backproject_fast(z, cfg))
    return pool


def simulate_fast(kind, cfg, seed, snr_db, pool, params=None, with_matched_empty=False):
    """simulate_image using the torch backend and a precomputed noise pool."""
    ss = np.random.SeedSequence(seed).spawn(3)
    body_seed, obj_seed, noise_seed = (int(x.generate_state(1)[0]) for x in ss)
    scene, meta = make_scene(kind, cfg, body_seed, obj_seed, params)
    img0 = backproject_fast(forward_fast(scene, cfg), cfg)
    unit = pool[noise_seed % len(pool)]
    scale = np.median(np.abs(img0)) / 10 ** (snr_db / 20) / (np.sqrt(np.mean(np.abs(unit) ** 2)) + 1e-30)
    img = img0 + scale * unit
    empty = None
    if with_matched_empty and kind != "none":
        scene_e, _ = make_scene(kind, cfg, body_seed, obj_seed, params, include_object=False)
        empty = backproject_fast(forward_fast(scene_e, cfg), cfg) + scale * unit
    return img, empty, meta


# ---- Apple-GPU (MPS) backend: float32 with the common range removed from the phase ---------------
# Checked against the float64 reference: <1e-4 relative error at 0.5 m, ~3e-3 at 15 m / 140 GHz.
def _mps():
    torch = _torch()
    if torch is not None and torch.backends.mps.is_available():
        return torch
    return None


def forward_gpu(scene, cfg, chunk=512):
    torch = _mps()
    if torch is None:
        return forward_fast(scene, cfg)
    dev = "mps"
    cen, nrm, uax, vax, su, sv, gam = (torch.tensor(np.asarray(a), dtype=torch.float32, device=dev) for a in scene)
    E = torch.tensor(cfg["elements"], dtype=torch.float32, device=dev)
    K = len(cfg["freqs"])
    re = torch.zeros((K, len(E)), device=dev); im = torch.zeros((K, len(E)), device=dev)
    ref = float(cfg["range"])
    for s0 in range(0, len(cen), chunk):
        sl = slice(s0, s0 + chunk)
        d = cen[sl, None, :] - E[None]
        dist = torch.linalg.norm(d, dim=2)
        di = d / dist[..., None]
        cosob = torch.clamp(-(di * nrm[sl, None, :]).sum(2), min=0)
        qu = (di * uax[sl, None, :]).sum(2); qv = (di * vax[sl, None, :]).sum(2)
        g = gam[sl, None] * (su[sl] * sv[sl])[:, None] * cosob / dist ** 2
        dd = dist - ref
        for ki, f in enumerate(cfg["freqs"]):
            k = 2 * math.pi * f / C
            pat = torch.sinc(k * qu * su[sl, None] / math.pi) * torch.sinc(k * qv * sv[sl, None] / math.pi)
            amp = g * pat * (math.sqrt(4 * math.pi) * f / C)
            ph = -2 * k * dd
            re[ki] += (amp * torch.cos(ph)).sum(0); im[ki] += (amp * torch.sin(ph)).sum(0)
    out = re.cpu().numpy() + 1j * im.cpu().numpy()
    ks = 2 * np.pi * cfg["freqs"] / C
    return (out * np.exp(-2j * ks * ref)[:, None]).astype(np.complex64)


def backproject_gpu(data, cfg, pix=None, chunk=1024):
    torch = _mps()
    if torch is None:
        return backproject_fast(data, cfg, pix)
    dev = "mps"
    pix = image_plane(cfg) if pix is None else pix
    ref = float(cfg["range"])
    ks = 2 * np.pi * cfg["freqs"] / C
    data = np.asarray(data) * np.exp(2j * ks * ref)[:, None]          # undo common phase (float64)
    E = torch.tensor(cfg["elements"], dtype=torch.float32, device=dev)
    P = torch.tensor(pix, dtype=torch.float32, device=dev)
    Dr = torch.tensor(data.real, dtype=torch.float32, device=dev)
    Di = torch.tensor(data.imag, dtype=torch.float32, device=dev)
    out_r = torch.zeros(len(pix), device=dev); out_i = torch.zeros(len(pix), device=dev)
    for p0 in range(0, len(pix), chunk):
        d = torch.cdist(P[p0:p0 + chunk], E)
        w = d ** 2
        dd = d - ref
        for ki in range(len(ks)):
            ph = 2 * float(ks[ki]) * dd
            c, s = w * torch.cos(ph), w * torch.sin(ph)
            out_r[p0:p0 + chunk] += c @ Dr[ki] - s @ Di[ki]
            out_i[p0:p0 + chunk] += s @ Dr[ki] + c @ Di[ki]
    n = cfg["n_pix"]
    return (out_r.cpu().numpy() + 1j * out_i.cpu().numpy()).astype(np.complex128).reshape(n, n)


def forward_auto(scene, cfg):
    return forward_gpu(scene, cfg) if len(cfg["elements"]) > 3000 else forward_fast(scene, cfg)


def backproject_auto(data, cfg):
    return backproject_gpu(data, cfg) if len(cfg["elements"]) > 3000 else backproject_fast(data, cfg)


def simulate(kind, cfg, seed, snr_db, pool, params=None, with_matched_empty=False):
    """Production path: auto backend + noise pool. Returns (image, matched_empty_or_None, meta)."""
    ss = np.random.SeedSequence(seed).spawn(3)
    body_seed, obj_seed, noise_seed = (int(x.generate_state(1)[0]) for x in ss)
    scene, meta = make_scene(kind, cfg, body_seed, obj_seed, params)
    img0 = backproject_auto(forward_auto(scene, cfg), cfg)
    unit = pool[noise_seed % len(pool)]
    scale = np.median(np.abs(img0)) / 10 ** (snr_db / 20) / (np.sqrt(np.mean(np.abs(unit) ** 2)) + 1e-30)
    img = img0 + scale * unit
    empty = None
    if with_matched_empty and kind != "none":
        scene_e, _ = make_scene(kind, cfg, body_seed, obj_seed, params, include_object=False)
        empty = backproject_auto(forward_auto(scene_e, cfg), cfg) + scale * unit
    return img, empty, meta


def noise_pool_auto(cfg, n, seed):
    rng = np.random.default_rng(seed)
    shape = (len(cfg["freqs"]), len(cfg["elements"]))
    return [backproject_auto(((rng.normal(size=shape) + 1j * rng.normal(size=shape)) / math.sqrt(2)).astype(np.complex64), cfg)
            for _ in range(n)]
