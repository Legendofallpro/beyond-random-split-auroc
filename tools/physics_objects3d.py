#!/usr/bin/env python3
"""Desk study 2 object library (physics/PREREGISTRATION_STUDY2.md).

3-D objects as sets of flat faces (metal or lossless dielectric) on the study-1 torso model, plus an
analytic eddy-current metal-detector surrogate. Study-1 code paths are untouched: the body comes from
physics_model.make_scene('none', ...) with the same seeds, so matched object-free draws stay exact.

Object frame: u along the object's length, v "up", n toward the sensor (out of the body), in cm.
"""
import math

import numpy as np

try:
    from . import physics_model as m
except ImportError:
    import physics_model as m

POLYMER_R = 0.07    # power reflectance of eps_r ~3 polymer at normal incidence: ((sqrt3-1)/(sqrt3+1))^2
LEATHER_R = 0.05    # ASSUMED
CLASSES2 = ("none", "keys", "phone_case", "belt_buckle", "wallet_coins", "powerbank_box",
            "pistol3d", "knife_metal", "knife_ceramic")
WEAPONS = ("pistol3d", "knife_metal", "knife_ceramic")
N_, U_, V_ = (0, 0, 1), (1, 0, 0), (0, 1, 0)


def slab_reflectance(eps_r, thickness_m, f_hz):
    """Normal-incidence power reflectance of a lossless dielectric slab in air (Airy formula)."""
    n = math.sqrt(eps_r)
    r0 = ((n - 1) / (n + 1)) ** 2
    F = 4 * r0 / (1 - r0) ** 2
    delta = 2 * math.pi * n * thickness_m * f_hz / m.C
    s2 = math.sin(delta) ** 2
    return F * s2 / (1 + F * s2)


def face(c, nrm, uax, w, h, refl=1.0, atten=1.0, metal=True, tilt_sd=2.0):
    """c in cm (u, v, n); w, h in cm; refl = power reflectance; atten = extra amplitude factor
    for faces seen through a dielectric in front of them."""
    return dict(c=np.array(c, float) / 100, n=np.array(nrm, float), u=np.array(uax, float),
                w=w / 100, h=h / 100, refl=refl, atten=atten, metal=metal, tilt_sd=tilt_sd)


def _rot_uv(deg):
    a = math.radians(deg)
    return (math.cos(a), math.sin(a), 0.0)


def object_faces(kind, rng, f_hz):
    F = []
    if kind == "keys":
        for _ in range(rng.integers(3, 6)):
            rot, tilt = rng.uniform(0, 180), math.radians(rng.uniform(-30, 30))
            u = np.array(_rot_uv(rot)); vv = np.cross(N_, u)
            n = np.array(N_) * math.cos(tilt) + vv * math.sin(tilt)
            F.append(face((rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(0.5, 1.5)), n, u, 6, 2, tilt_sd=1))
    elif kind == "phone_case":
        F += [face((0, 0, 1.0), N_, U_, 14.8, 7.1, atten=1 - POLYMER_R),
              face((0, 0, 1.4), N_, U_, 15.5, 7.8, refl=POLYMER_R, metal=False)]
        for s in (1, -1):
            F.append(face((s * 7.75, 0, 0.7), (s, 0, 0), V_, 7.8, 1.4, refl=POLYMER_R, metal=False))
            F.append(face((0, s * 3.9, 0.7), (0, s, 0), U_, 15.5, 1.4, refl=POLYMER_R, metal=False))
    elif kind == "belt_buckle":
        F += [face((0, 1.9, 1.0), N_, U_, 7, 1.2), face((0, -1.9, 1.0), N_, U_, 7, 1.2),
              face((-2.9, 0, 1.0), N_, U_, 1.2, 2.6), face((2.9, 0, 1.0), N_, U_, 1.2, 2.6),
              face((0, 0, 0.8), N_, U_, 0.4, 2.6)]
        for s in (1, -1):   # rounded bar profile: faces tilted +-40 deg about u
            t = math.radians(40)
            F.append(face((0, s * 2.4, 0.8), (0, s * math.sin(t), math.cos(t)), U_, 7, 0.5))
    elif kind == "wallet_coins":
        F.append(face((0, 0, 1.8), N_, U_, 11, 9, refl=LEATHER_R, metal=False))
        for _ in range(rng.integers(4, 9)):
            ax = rng.normal(size=3); ax[2] = 0; ax /= np.linalg.norm(ax)
            Rk = m._rot(ax, math.radians(rng.uniform(-15, 15)))
            F.append(face((rng.uniform(-4.5, 4.5), rng.uniform(-3.5, 3.5), rng.uniform(1.2, 1.6)),
                          Rk @ np.array(N_, float), Rk @ np.array(U_, float), 2.4, 2.4, atten=1 - LEATHER_R, tilt_sd=0))
    elif kind == "powerbank_box":
        F.append(face((0, 0, 2.5), N_, U_, 14, 7))
        for s in (1, -1):
            F.append(face((s * 7, 0, 1.25), (s, 0, 0), V_, 7, 2.5))
            F.append(face((0, s * 3.5, 1.25), (0, s, 0), U_, 14, 2.5))
    elif kind == "pistol3d":
        g = _rot_uv(20.0)
        F += [face((0, 0, 3.0), N_, U_, 18.5, 2.8),                       # steel slide side
              face((0, 1.4, 1.5), V_, U_, 18.5, 3.0),                     # slide top
              face((9.25, 0, 1.5), U_, V_, 2.8, 3.0),                     # muzzle face
              face((-9.25, 0, 1.5), (-1, 0, 0), V_, 2.8, 3.0),            # rear of slide
              face((3.0, -2.0, 2.8), N_, U_, 11, 1.2, refl=POLYMER_R, metal=False),    # dust cover
              face((1.5, -4.6, 2.6), N_, U_, 5.0, 0.6, refl=POLYMER_R, metal=False),   # trigger guard bottom
              face((3.7, -3.6, 2.6), N_, U_, 0.6, 2.0, refl=POLYMER_R, metal=False),   # trigger guard front
              face((0.8, -3.3, 2.0), N_, U_, 0.6, 1.4),                   # steel trigger
              face((-6.2, -5.6, 2.8), N_, g, 3.0, 9.0, refl=POLYMER_R, metal=False),   # raked polymer grip
              face((-6.2, -5.6, 1.5), N_, g, 2.4, 8.5, atten=1 - POLYMER_R)]           # steel magazine inside
    elif kind in ("knife_metal", "knife_ceramic"):
        if kind == "knife_metal":
            bl = dict(refl=1.0, metal=True)
        else:
            R = slab_reflectance(rng.uniform(20, 35), rng.uniform(1.5e-3, 2.5e-3), f_hz)
            bl = dict(refl=R, metal=False)
        F += [face((5.5, 0, 1.0), N_, U_, 11, 2.5, **bl),
              face((5.5, 1.25, 0.9), V_, U_, 11, 0.2, **bl),
              face((-5.0, 0, 1.4), N_, U_, 10, 2.5, refl=LEATHER_R, metal=False)]
    elif kind != "none":
        raise ValueError(f"unknown class {kind}")
    return F


def make_scene3d(kind, cfg, body_seed, obj_seed, params=None, include_object=True, obj_offset=0.04):
    """Torso + clothing exactly as physics_model.make_scene('none'), plus faced 3-D object."""
    body, meta = m.make_scene("none", cfg, body_seed, obj_seed, params)
    half, step = cfg["scene_half"], float((params or {}).get("step", 0.01))   # must match make_scene's body pitch
    xs = np.arange(-half + step / 2, half, step)
    X, Y = np.meshgrid(xs, xs, indexing="ij"); X, Y = X.ravel(), Y.ravel()
    N = X.size
    cen, nrm, uax, vax, su, sv, gam = (a.copy() for a in body)
    skin_amp = np.ones(N)
    meta = dict(meta); meta["kind"] = kind if include_object else "none"
    faces_out, footprint, footprint3 = [], [], []
    if kind != "none" and include_object:
        o = np.random.default_rng(obj_seed)
        rb, R = meta["body_radius"], meta["range_true"]
        oc = np.array([o.uniform(-obj_offset, obj_offset), o.uniform(-obj_offset, obj_offset)])
        rot = math.radians(o.uniform(-45, 45))
        mirror = o.random() < 0.5
        tilt_axis = o.normal(size=3); tilt_axis[2] = 0
        tilt = math.radians(o.normal(0, 5.0))
        ph0 = oc[0] / rb
        base_c = np.array([rb * math.sin(ph0), oc[1], R + rb - rb * math.cos(ph0)])
        base_n = np.array([math.sin(ph0), 0.0, -math.cos(ph0)])
        base_u = np.array([math.cos(ph0), 0.0, math.sin(ph0)])
        base_v = np.cross(base_n, base_u)
        Rt = m._rot(tilt_axis, tilt) @ m._rot(base_n, rot)
        u0, v0, n0 = Rt @ base_u, Rt @ base_v, Rt @ base_n
        if mirror:
            u0 = -u0
        M = np.stack([u0, v0, n0], 1)               # object frame -> world
        for fc in object_faces(kind, o, cfg["f_c"]):
            fn, fu = M @ (fc["n"] / np.linalg.norm(fc["n"])), M @ (fc["u"] / np.linalg.norm(fc["u"]))
            fv = np.cross(fn, fu)
            centre = base_c + M @ fc["c"]
            loc, a, b = m.rect_facets(fc["w"], fc["h"], 0.005)
            c3 = centre + loc[:, :1] * fu + loc[:, 1:] * fv
            nn = m._jitter_normals(np.repeat(fn[None], len(c3), 0), fc["tilt_sd"], o)
            amp = math.sqrt(fc["refl"]) * fc["atten"]
            faces_out.append((c3, nn, np.repeat(fu[None], len(c3), 0), np.cross(nn, np.repeat(fu[None], len(c3), 0)),
                              np.full(len(c3), a), np.full(len(c3), b), np.full(len(c3), amp)))
            footprint.append(c3[:, :2]); footprint3.append(c3)
            if abs(fn @ base_n) > 0.7:             # faces lying against the body shadow / attenuate skin
                uh, vh = fu[:2] / (np.linalg.norm(fu[:2]) + 1e-12), fv[:2] / (np.linalg.norm(fv[:2]) + 1e-12)
                rel = np.stack([X, Y], 1) - centre[:2][None]
                inside = (np.abs(rel @ uh) <= fc["w"] / 2) & (np.abs(rel @ vh) <= fc["h"] / 2)
                skin_amp[inside] *= 0.0 if fc["metal"] else (1 - fc["refl"])
        meta.update(object_centre=oc.tolist(), rotation_deg=math.degrees(rot), tilt_deg=math.degrees(tilt), mirror=bool(mirror))
    # Clothing amplitude/loss already in gam; scale skin facets (first N) by transparency/shadowing.
    gam[:N] = gam[:N] * skin_amp
    keep = np.ones(len(cen), bool); keep[:N] = skin_amp > 0
    body_parts = [a[keep] for a in (cen, nrm, uax, vax, su, sv, gam)]
    t_amp = 10 ** (-meta["cloth_loss_db"] / 20)
    obj = [(f[0], f[1], f[2], f[3], f[4], f[5], f[6] * t_amp) for f in faces_out]
    out = [np.concatenate([body_parts[i]] + [f[i] for f in obj]) for i in range(7)]
    meta["footprint_xy"] = np.concatenate(footprint) if footprint else np.zeros((0, 2))
    meta["footprint_xyz"] = np.concatenate(footprint3) if footprint3 else np.zeros((0, 3))   # study 3: for rotated looks
    return out, meta


def simulate3d(kind, cfg, seed, snr_db, pool, with_matched_empty=False, obj_offset=0.04, params=None):
    ss = np.random.SeedSequence(seed).spawn(3)
    body_seed, obj_seed, noise_seed = (int(x.generate_state(1)[0]) for x in ss)
    scene, meta = make_scene3d(kind, cfg, body_seed, obj_seed, params=params, obj_offset=obj_offset)
    img0 = m.backproject_auto(m.forward_auto(scene, cfg), cfg)
    unit = pool[noise_seed % len(pool)]
    scale = np.median(np.abs(img0)) / 10 ** (snr_db / 20) / (np.sqrt(np.mean(np.abs(unit) ** 2)) + 1e-30)
    img = img0 + scale * unit
    empty = None
    if with_matched_empty and kind != "none":
        sc_e, _ = make_scene3d(kind, cfg, body_seed, obj_seed, params=params, include_object=False, obj_offset=obj_offset)
        empty = m.backproject_auto(m.forward_auto(sc_e, cfg), cfg) + scale * unit
    return img, empty, meta


# ---- Study 4 spike: faceted cylinders (long-gun barrels, umbrella shafts) --------------------------
# Not wired into object_faces()/make_scene3d(): no new object class exists yet. A cylinder is returned
# as the 7 facet arrays that physics_model.forward*() consume, ready to be concatenated onto a scene.
def dielectric_reflectance(eps_r):
    """Normal-incidence power reflectance of a lossless half-space, ((sqrt(eps)-1)/(sqrt(eps)+1))^2."""
    n = math.sqrt(eps_r)
    return ((n - 1) / (n + 1)) ** 2


def _perp_frame(axis):
    s = np.asarray(axis, float); s = s / np.linalg.norm(s)
    ref = np.array([1.0, 0, 0]) if abs(s[0]) < 0.9 else np.array([0.0, 1, 0])
    e1 = np.cross(s, ref); e1 /= np.linalg.norm(e1)
    return s, e1, np.cross(s, e1)               # e1 x e2 = s (right-handed)


def cylinder_facets(a, L, centre, axis, f_hz, refl=1.0, atten=1.0, width_frac=0.25, seg_len=0.02,
                    toward=None, cull_cos=-0.1):
    """Facet a circular cylinder (radius a, length L, centre, axis direction; metres) into PO strips.

    Strips run along the axis: N = ceil(2 pi a / (width_frac * lambda)) around the circumference, so each
    flat strip is <= lambda/4 wide. Why lambda/4: replacing the curved surface by a tangent flat strip of
    arc width w costs a one-way path error w^2/(8a) at the strip edge; at w = lambda/4 the round-trip
    phase error is k w^2/(4a) = pi lambda/(32 a) rad (0.10 rad for a = 4 mm at 78 GHz; smaller for larger a).
    Each strip is also cut along the axis into segments of <= `seg_len` (default 2 cm; the PO sinc is
    a far-field-of-the-facet pattern, valid when the segment satisfies 2 seg^2/lambda < range, i.e. seg
    <= 0.1 m at 5 m): the quadratic phase over a segment at range R is k seg^2/(4R) = 0.03 rad at 5 m.
    `refl` = power reflectance (1 = PEC; dielectric_reflectance(eps_r) for a solid polymer, applied as the
    air/dielectric surface Fresnel loss only: no transmission through the shaft, no oblique-angle dependence).
    `toward` (unit vector object -> sensor) optionally drops strips with n.toward < cull_cos (strips facing
    away contribute exactly 0 in forward(), so this only saves compute). Returns (arrays, meta) with
    arrays = (cen, nrm, uax, vax, su, sv, gam) like make_scene.
    """
    lam = m.C / f_hz
    s, e1, e2 = _perp_frame(axis)
    n_phi = max(8, int(math.ceil(2 * math.pi * a / (width_frac * lam))))
    n_seg = max(1, int(math.ceil(L / seg_len)))
    w, ell = 2 * math.pi * a / n_phi, L / n_seg
    phi = (np.arange(n_phi) + 0.5) * 2 * math.pi / n_phi
    nrm_ring = np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2            # outward normals (n_phi, 3)
    if toward is not None:
        t = np.asarray(toward, float); t = t / np.linalg.norm(t)
        nrm_ring = nrm_ring[nrm_ring @ t >= cull_cos]
    z = (np.arange(n_seg) - (n_seg - 1) / 2) * ell
    nrm = np.repeat(nrm_ring, n_seg, 0)
    cen = np.asarray(centre, float) + a * nrm + np.tile(z, len(nrm_ring))[:, None] * s
    uax = np.cross(s, nrm); uax /= np.linalg.norm(uax, axis=1, keepdims=True)     # tangent (width direction)
    vax = np.cross(nrm, uax)                                                       # = +-axis
    k = len(cen)
    arrays = (cen, nrm, uax, vax, np.full(k, w), np.full(k, ell), np.full(k, math.sqrt(refl) * atten))
    meta = dict(n_phi=n_phi, n_visible_strips=len(nrm_ring), n_seg=n_seg, strip_width=w, seg_len=ell, n_facets=k)
    return arrays, meta


def concat_scenes(*scenes):
    """Concatenate facet-array tuples (cen, nrm, uax, vax, su, sv, gam)."""
    return [np.concatenate([sc[i] for sc in scenes]) for i in range(7)]


# ---- Metal-detector surrogate (eddy-current dipole scaling; ASSUMED parameters) --------------------
MATERIALS = {  # sigma (MS/m), effective mu, polarizability factor
    "steel": (6.0, 20.0, 2.0), "stainless_ferritic": (1.5, 20.0, 1.8), "aluminum": (37.0, 1.0, 1.0),
    "brass": (15.0, 1.0, 1.0), "coin": (3.0, 5.0, 1.2),
}


def md_pieces(kind, rng):
    """Conductive pieces: (projected area cm^2, thickness cm, material)."""
    if kind == "keys":
        return [(12.0, 0.2, "brass") for _ in range(rng.integers(3, 6))]
    if kind == "phone_case":
        return [(14.8 * 7.1, 0.05, "aluminum")]
    if kind == "belt_buckle":
        return [(7 * 5.0, 0.4, "steel")]            # closed frame acts as a loop of its outer area
    if kind == "wallet_coins":
        return [(4.5, 0.2, "coin") for _ in range(rng.integers(4, 9))]
    if kind == "powerbank_box":
        return [(14 * 7.0, 0.1, "aluminum")] + [(11.7, 0.03, "steel") for _ in range(rng.integers(2, 4))]
    if kind == "pistol3d":
        return [(18.5 * 2.8, 0.4, "steel"), (12 * 3.0, 0.1, "steel")]
    if kind == "knife_metal":
        return [(11 * 2.5, 0.2, "stainless_ferritic")]
    if kind in ("knife_ceramic", "none"):
        return []
    raise ValueError(kind)


def md_geometry_gain(geometry, rng):
    if geometry == "portal":
        r, W = rng.uniform(0.15, 0.55), 0.7
        return r ** -6 + (W - r) ** -6
    if geometry == "wand":
        return rng.uniform(0.03, 0.10) ** -6
    raise ValueError(geometry)


def md_floor(geometry):
    """Detector floor: 0.3 x a single coin face-on at the weakest typical position."""
    a = MATERIALS["coin"][2] * 4.5 ** 1.5
    g = 2 * 0.35 ** -6 if geometry == "portal" else 0.10 ** -6
    return 0.3 * a * g


def md_features(kind, seed, geometry):
    """(log10 amplitude, log10 decay constant) with 1.5 dB and 10% measurement noise."""
    rng = np.random.default_rng(seed)
    pieces = md_pieces(kind, rng)
    G = md_geometry_gain(geometry, rng)
    A, best, tau = 0.0, 0.0, None
    for area, t, mat in pieces:
        sigma, mu, fac = MATERIALS[mat]
        a = fac * area ** 1.5 * max(abs(rng.uniform(0, 1)), 0.2)
        A += a
        if a > best:
            best, tau = a, mu * sigma * t * math.sqrt(area)
    A = A * G + md_floor(geometry) * abs(rng.normal(0, 1))       # additive detector noise
    A *= 10 ** (rng.normal(0, 1.5) / 20)
    if tau is None or A < md_floor(geometry):
        tau = 10 ** rng.uniform(-1, 2)                             # no reliable decay estimate
    tau *= max(1 + rng.normal(0, 0.1), 0.05)
    return np.array([math.log10(A), math.log10(tau)])
