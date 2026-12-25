#!/usr/bin/env python3
"""Desk study 4 geometry (physics/PREREGISTRATION_STUDY4.md): full body, long-gun / confuser objects, school items.

Nothing in physics_model.py or physics_objects3d.py is changed: make_scene / make_scene3d stay bit-identical and are
reused for the study-2 torso (Part A). Everything here is new and ASSUMED where the preregistration says so.

Frames. World: x right, y up, z away from the sensor (sensor plane z = 0, looking along +z), metres.
Part B body (frontal, before yaw): torso cylinder axis at (x = 0, z = R + rb); torso y in [Y_HIP, Y_TOP] (shoulders to crotch),
upper legs y in [Y_KNEE, Y_HIP], arms y in [ARM_TOP - ARM_LEN, ARM_TOP]. Yaw rotates body and object rigidly about the vertical
axis (x = 0, z = R + rb).
Object ("gun") frame: a along the object's longest axis, h "up", l "lateral, toward the sensor"; (a, h, l) is right-handed.
Part A objects use study 2's (u, v, n) frame (n toward the sensor) with study 2's placement draws.
"""
import math

import numpy as np

try:
    from . import physics_model as m
    from . import physics_objects3d as o3
    from .physics_motion import rot_vec, rot_y, rotate_scene
except ImportError:
    import physics_model as m
    import physics_objects3d as o3
    from physics_motion import rot_vec, rot_y, rotate_scene

# ---- fixed by the preregistration -------------------------------------------------------------
CLASSES_B = ("none", "rifle", "shotgun", "umbrella", "crutch", "tripod", "laptop", "water_bottle")
LONG_GUNS = ("rifle", "shotgun")
MODES = ("front_vertical", "front_diagonal", "side_leg")
UNDER_COAT = ("front_vertical", "front_diagonal")
COAT_LOSS_DB = (1.0, 5.0)                 # extra two-way loss for under-coat modes (ASSUMED in the plan)
DIM_JITTER = 0.10                         # +-10 % per draw
YAW_DRAW_DEG, YAW_LOOK_DEG = 20.0, 5.0
LEG_RADIUS, LEG_GAP = (0.07, 0.09), (0.02, 0.06)
ARM_RADIUS, ARM_GAP = (0.04, 0.05), (0.0, 0.08)
PART_A_NEW = ("chromebook", "binder_rings", "water_bottle", "compact_umbrella")
WOOD_R = o3.dielectric_reflectance(2.0)   # eps_r = 2.0, lossless (upper bound), from the plan

# ---- choices where the plan is silent (reported) -----------------------------------------------
BODY_STEP = 0.01
PHI_HALF = math.radians(80.0)             # torso / limb patches cover the front +-80 deg of each cylinder
Y_TOP, Y_HIP, Y_KNEE = 0.60, -0.15, -0.60 # shoulders at the top of the 1.2 m region, knees at the bottom, array centre y = 0
ARM_TOP, ARM_LEN = 0.58, 0.60             # shoulder -> wrist
Y_CHEST, Y_SIDE = 0.10, -0.10             # nominal object centre height: under the coat / held at the side
ROLL_DEG = 30.0                           # object roll about its long axis, around "side faces the sensor"
STANDOFF = {"rifle": 0.03, "shotgun": 0.03, "umbrella": 0.02, "crutch": 0.02, "tripod": 0.035, "laptop": 0.012,
            "water_bottle": 0.04}
FACE_STEP = 0.005                         # existing box faceting (physics_objects3d.make_scene3d)
CULL_NZ = 0.3                             # spike section 3.2: facets with outward n_z >= 0.3 cannot face any array element
POLY_R = o3.POLYMER_R


# ======================================================================================================
# Full body
# ======================================================================================================
def _rows(y0, y1, step):
    n = max(1, int(round((y1 - y0) / step)))
    return y0 + (np.arange(n) + 0.5) * (y1 - y0) / n, (y1 - y0) / n


def _patch(xc, zc, r, y0, y1, step, rng, p):
    """Front patch (|phi| <= PHI_HALF) of a vertical cylinder of radius r, same recipe as physics_model.make_scene's torso."""
    n_arc = max(1, int(2 * PHI_HALF * r / step))
    phi = (np.arange(n_arc) - (n_arc - 1) / 2) * step / r
    ys, sv = _rows(y0, y1, step)
    PHI, Y = np.meshgrid(phi, ys, indexing="ij")
    PHI, Y = PHI.ravel(), Y.ravel()
    cen = np.stack([xc + r * np.sin(PHI), Y, zc - r * np.cos(PHI)], 1)
    nrm = np.stack([np.sin(PHI), np.zeros_like(PHI), -np.cos(PHI)], 1)             # toward the sensor
    nrm = m._jitter_normals(nrm, p["tilt_sd"], rng)
    cen = cen + nrm * rng.normal(0, p["depth_sd"], (len(cen), 1))
    uax = np.stack([np.cos(PHI), np.zeros_like(PHI), np.sin(PHI)], 1)
    cloth_off = rng.uniform(0.01, 0.02, (len(cen), 1))
    cloth_n = m._jitter_normals(nrm.copy(), m.CLOTH_TILT_SD_DEG, rng)
    return dict(cen=cen, nrm=nrm, uax=uax, cloth_off=cloth_off, cloth_n=cloth_n, su=step, sv=sv)


def make_body_full(cfg, body_seed, params=None):
    """Torso + two upper legs + two arms (study 4), skin / roughness / clothing as physics_model.make_scene.

    The first four draws (range jitter, torso radius, skin reflectance, clothing loss) are made in the same order as
    make_scene, so meta values for the same body_seed agree. Returns (facet arrays, meta); skin facets first
    (meta['n_skin']), then the clothing layer (one clothing facet per skin facet)."""
    p = {"tilt_sd": m.FACET_TILT_SD_DEG, "depth_sd": m.FACET_DEPTH_SD_M, "cloth_refl": m.CLOTH_POWER_REFLECTANCE,
         "body_refl": None, "step": BODY_STEP}
    p.update(params or {})
    rng = np.random.default_rng(body_seed)
    R = cfg["range"] + rng.uniform(-0.03, 0.03)
    rb = rng.uniform(0.12, 0.20)
    refl = float(np.clip(rng.normal(m.SKIN_REFLECTANCE_MEAN, m.SKIN_REFLECTANCE_SD), *m.SKIN_REFLECTANCE_RANGE))
    if p["body_refl"] is not None:
        refl = float(p["body_refl"])
    loss_db = rng.uniform(*m.CLOTHING_TWO_WAY_LOSS_DB)
    t_amp = 10 ** (-loss_db / 20)
    r_leg = rng.uniform(*LEG_RADIUS, 2)
    gap_leg = rng.uniform(*LEG_GAP)
    r_arm = rng.uniform(*ARM_RADIUS, 2)
    gap_arm = rng.uniform(*ARM_GAP, 2)
    x_leg = np.array([-(gap_leg / 2 + r_leg[0]), gap_leg / 2 + r_leg[1]])
    x_arm = np.array([-(rb + gap_arm[0] + r_arm[0]), rb + gap_arm[1] + r_arm[1]])
    st = p["step"]
    specs = [("torso", 0.0, R + rb, rb, Y_HIP, Y_TOP)]
    specs += [(f"leg{i}", x_leg[i], R + r_leg[i], r_leg[i], Y_KNEE, Y_HIP) for i in range(2)]
    specs += [(f"arm{i}", x_arm[i], R + rb, r_arm[i], ARM_TOP - ARM_LEN, ARM_TOP) for i in range(2)]
    skin, cloth, ranges, n0 = [], [], {}, 0
    for name, xc, zc, r, y0, y1 in specs:
        q = _patch(xc, zc, r, y0, y1, st, rng, p)
        n = len(q["cen"])
        su, sv = np.full(n, st), np.full(n, q["sv"])
        skin.append((q["cen"], q["nrm"], q["uax"], np.cross(q["nrm"], q["uax"]), su, sv, np.full(n, math.sqrt(refl) * t_amp)))
        cloth.append((q["cen"] + q["nrm"] * q["cloth_off"], q["cloth_n"], q["uax"], np.cross(q["cloth_n"], q["uax"]), su, sv,
                      np.full(n, math.sqrt(p["cloth_refl"]))))
        ranges[name] = (n0, n0 + n); n0 += n
    arrays = [np.concatenate([f[i] for f in skin + cloth]) for i in range(7)]
    meta = {"range_true": R, "skin_reflectance": refl, "cloth_loss_db": loss_db, "body_radius": rb, "axis_z": R + rb,
            "n_skin": n0, "part_ranges": ranges, "leg_radius": r_leg.tolist(), "leg_gap": float(gap_leg), "x_leg": x_leg.tolist(),
            "arm_radius": r_arm.tolist(), "arm_gap": gap_arm.tolist(), "x_arm": x_arm.tolist()}
    return arrays, meta


# ======================================================================================================
# Object parts. Cylinders: dict(a, L, c, axis, refl, atten, metal). Faces: dict(c, n, u, w, h, refl, atten, metal, tilt_sd).
# All lengths in metres, vectors in the object's own frame.
# ======================================================================================================
def _face(c, n, u, w, h, refl=1.0, atten=1.0, metal=True, tilt_sd=2.0):
    return dict(c=np.asarray(c, float), n=np.asarray(n, float), u=np.asarray(u, float), w=float(w), h=float(h), refl=refl,
                atten=atten, metal=metal, tilt_sd=tilt_sd)


def box_faces(c, dims, B=None, **kw):
    """Six faces of a box with centre c, side lengths dims along the columns of B (default identity)."""
    B = np.eye(3) if B is None else np.asarray(B, float)
    out = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for s in (1.0, -1.0):
            n = s * B[:, i]
            out.append(_face(np.asarray(c, float) + n * dims[i] / 2, n, B[:, j], dims[j], dims[k], **kw))
    return out


def _cyl(a, L, c, axis=(1.0, 0.0, 0.0), refl=1.0, atten=1.0, metal=True):
    ax = np.asarray(axis, float)
    return dict(a=float(a), L=float(L), c=np.asarray(c, float), axis=ax / np.linalg.norm(ax), refl=refl, atten=atten, metal=metal)


def object_area(obj):
    """Analytic surface area of all parts (lateral area of cylinders, all six faces of every box)."""
    return sum(2 * math.pi * c["a"] * c["L"] for c in obj["cyls"]) + sum(f["w"] * f["h"] for f in obj["faces"])


def long_object(kind, rng, jitter=DIM_JITTER):
    """Part B object in the gun frame, positions measured from the object's mid-length; every dimension x U(1 - j, 1 + j)."""
    J = (lambda x: float(x)) if jitter == 0 else (lambda x: float(x) * rng.uniform(1 - jitter, 1 + jitter))
    cyls, faces = [], []
    if kind == "rifle":
        br, bL, hr, hL = J(0.0095), J(0.41), J(0.020), J(0.30)
        rec, mag, stk = (J(0.20), J(0.08), J(0.03)), (J(0.07), J(0.18), J(0.025)), (J(0.25), J(0.10), J(0.04))
        total = stk[0] + rec[0] + bL
        x0 = -total / 2                                   # butt end
        rec_c = x0 + stk[0] + rec[0] / 2
        bar0 = x0 + stk[0] + rec[0]                       # barrel starts at the receiver front
        cyls += [_cyl(br, bL, (bar0 + bL / 2, 0, 0)),                                      # steel barrel
                 _cyl(hr, hL, (bar0 + hL / 2, 0, 0))]                                      # aluminium handguard over the rear barrel
        top = 0.01
        faces += box_faces((rec_c, top - rec[1] / 2, 0), rec)                                # aluminium receiver
        beta = math.radians(10.0)
        B = np.array([[math.cos(beta), -math.sin(beta), 0], [math.sin(beta), math.cos(beta), 0], [0, 0, 1.0]])
        mag_top = np.array([rec_c + 0.02, top - rec[1]])
        mag_c = mag_top - B[:2, 1] * mag[1] / 2                                             # magazine hangs down, 10 deg forward-leaning
        faces += box_faces((mag_c[0], mag_c[1], 0), mag, B=B)                                # steel magazine box (a=7, h=18, l=2.5)
        faces += box_faces((x0 + stk[0] / 2, -0.02, 0), stk, refl=POLY_R, metal=False)       # polymer stock
    elif kind == "shotgun":
        br, bL, tr, tL = J(0.011), J(0.48), J(0.011), J(0.45)
        rec, stk = (J(0.22), J(0.07), J(0.035)), (J(0.35), J(0.12), J(0.04))
        bar0 = stk[0] + rec[0] - 0.05
        total = bar0 + bL
        x0 = -total / 2
        cyls += [_cyl(br, bL, (x0 + bar0 + bL / 2, 0, 0)),                                  # steel barrel
                 _cyl(tr, tL, (x0 + bar0 + 0.03 + tL / 2, -(br + tr + 0.004), 0))]          # steel magazine tube under the barrel
        faces += box_faces((x0 + stk[0] + rec[0] / 2, 0.015 - rec[1] / 2, 0), rec)           # steel receiver
        faces += box_faces((x0 + stk[0] / 2, -0.02, 0), stk, refl=WOOD_R, metal=False)       # wooden stock
    elif kind == "umbrella":
        sr, sL, rr, rL = J(0.004), J(0.80), J(0.001), J(0.55)
        hr, hL = J(0.012), J(0.12)                                                           # polymer handle: dimensions ASSUMED
        cyls.append(_cyl(sr, sL, (0, 0, 0)))
        cyls.append(_cyl(hr, hL, (-sL / 2 - hL / 2, 0, 0), refl=POLY_R, metal=False))
        for _ in range(8):                                                                   # 8 ribs bundled within 1.5 cm of the shaft
            rho, ph, drop = rng.uniform(0.005, 0.015), rng.uniform(0, 2 * math.pi), rng.uniform(0.0, 0.05)
            cyls.append(_cyl(rr, rL, (sL / 2 - drop - rL / 2, rho * math.cos(ph), rho * math.sin(ph))))
        shift = hL / 2
        cyls = [dict(c, c=c["c"] + np.array([shift, 0, 0])) for c in cyls]
    elif kind == "crutch":
        tr, tL, cuff = J(0.011), J(1.00), (J(0.10), J(0.06), J(0.03))
        cyls.append(_cyl(tr, tL, (0, 0, 0)))
        faces += box_faces((0.15 * tL, tr + cuff[1] / 2 - 0.01, 0), cuff)                    # aluminium cuff (dimensions: a, h, l)
    elif kind == "tripod":
        tr, tL, head = J(0.012), J(0.60), (J(0.08), J(0.06), J(0.06))
        psi = rng.uniform(0, 2 * math.pi)
        rho = 2 * tr / math.sqrt(3)
        for i in range(3):                                                                   # 3 touching tubes
            ang = psi + i * 2 * math.pi / 3
            cyls.append(_cyl(tr, tL, (rng.uniform(-0.02, 0.02), rho * math.cos(ang), rho * math.sin(ang))))
        faces += box_faces((tL / 2 + head[0] / 2, 0, 0), head)                               # metal head
    elif kind == "laptop":
        faces += box_faces((0, 0, 0), (J(0.33), J(0.23), J(0.016)))
    elif kind == "water_bottle":
        cyls.append(_cyl(J(0.035), J(0.25), (0, 0, 0)))
    else:
        raise ValueError(f"unknown Part B object {kind}")
    return dict(kind=kind, cyls=cyls, faces=faces, standoff=STANDOFF[kind])


def part_a_object(kind, rng):
    """Study-4 Part A school items in study 2's object frame (u along length, v, n toward the sensor), nominal dimensions."""
    cyls, faces = [], []
    cm = 0.01
    if kind == "chromebook":
        faces += box_faces((0, 0, 0.9 * cm), (29 * cm, 20 * cm, 1.8 * cm), refl=POLY_R, metal=False)       # polymer shell
        faces += box_faces((0, 0, 0.9 * cm), (25 * cm, 17 * cm, 0.1 * cm), atten=1 - POLY_R)               # aluminium plate
        faces += box_faces((0, -3 * cm, 0.5 * cm), (20 * cm, 6 * cm, 0.6 * cm), atten=1 - POLY_R)           # battery
    elif kind == "binder_rings":
        faces += box_faces((0, 0, 0.5 * cm), (25 * cm, 3 * cm, 0.1 * cm))                                   # steel plate
        rr, wr, n_seg = 1.9 * cm, 0.15 * cm, 16
        th = np.radians(np.linspace(-135.0, 135.0, n_seg + 1))                                              # 270 deg arc, gap toward the plate
        for u0 in (-10.8 * cm, 0.0, 10.8 * cm):
            pts = np.stack([np.full_like(th, u0), rr * np.sin(th), (0.55 * cm + wr + rr) + rr * np.cos(th)], 1)
            for p0, p1 in zip(pts[:-1], pts[1:]):
                cyls.append(_cyl(wr, np.linalg.norm(p1 - p0), (p0 + p1) / 2, p1 - p0))
    elif kind == "water_bottle":
        cyls.append(_cyl(3.5 * cm, 25 * cm, (0, 0, 3.8 * cm)))
    elif kind == "compact_umbrella":
        cyls.append(_cyl(0.5 * cm, 25 * cm, (0, 0, 0.8 * cm)))
        for _ in range(8):
            rho, ph, shift = rng.uniform(0.6 * cm, 1.5 * cm), rng.uniform(0, 2 * math.pi), rng.uniform(-1 * cm, 1 * cm)
            cyls.append(_cyl(0.1 * cm, 22 * cm, (shift, rho * math.sin(ph), 0.8 * cm + rho * math.cos(ph))))
    else:
        raise ValueError(f"unknown Part A object {kind}")
    return dict(kind=kind, cyls=cyls, faces=faces, standoff=0.0)


# ======================================================================================================
# Facets, footprint and shadowing
# ======================================================================================================
def build_object_facets(obj, G, P0, f_hz, rng):
    """Facet an object placed with rotation G (object frame -> world) and origin P0.

    Returns (arrays, footprint_xyz, shadow_records). Cylinders: physics_objects3d.cylinder_facets (no culling here);
    faces: m.rect_facets at 5 mm with per-facet normal jitter, as physics_objects3d.make_scene3d."""
    arrs, fp, shadows = [], [], []
    for cy in obj["cyls"]:
        c, ax = P0 + G @ cy["c"], G @ cy["axis"]
        A, _ = o3.cylinder_facets(cy["a"], cy["L"], c, ax, f_hz, refl=cy["refl"], atten=cy["atten"])
        arrs.append(A)
        t = np.arange(-cy["L"] / 2, cy["L"] / 2 + 1e-9, 0.003)
        fp.append(c + t[:, None] * ax)
        shadows.append(("cyl", c, ax, cy["a"], cy["L"], cy["metal"], cy["refl"]))
    for fc in obj["faces"]:
        fn, fu = G @ fc["n"], G @ fc["u"]
        fn, fu = fn / np.linalg.norm(fn), fu / np.linalg.norm(fu)
        fv = np.cross(fn, fu)
        centre = P0 + G @ fc["c"]
        loc, a, b = m.rect_facets(fc["w"], fc["h"], FACE_STEP)
        c3 = centre + loc[:, :1] * fu + loc[:, 1:] * fv
        nn = m._jitter_normals(np.repeat(fn[None], len(c3), 0), fc["tilt_sd"], rng)
        uu = np.repeat(fu[None], len(c3), 0)
        arrs.append((c3, nn, uu, np.cross(nn, uu), np.full(len(c3), a), np.full(len(c3), b),
                     np.full(len(c3), math.sqrt(fc["refl"]) * fc["atten"])))
        fp.append(c3)
        shadows.append(("face", centre, fn, fu, fv, fc["w"], fc["h"], fc["metal"], fc["refl"]))
    return arrs, (np.concatenate(fp) if fp else np.zeros((0, 3))), shadows


def rotate_shadows(shadows, angle, axis_z):
    out = []
    for s in shadows:
        if s[0] == "cyl":
            out.append(("cyl", rot_y(s[1][None], angle, axis_z)[0], rot_vec(s[2][None], angle)[0]) + tuple(s[3:]))
        else:
            out.append(("face", rot_y(s[1][None], angle, axis_z)[0]) + tuple(rot_vec(v[None], angle)[0] for v in s[2:5]) + tuple(s[5:]))
    return out


def apply_shadows(skin_xy, skin_z, skin_amp, shadows, ref_dir, z_behind, face_cos=0.7):
    """Multiply skin_amp by 0 (metal) or (1 - refl) (dielectric) for skin facets whose (x, y) lies inside a part's projection.
    Faces count when they face ref_dir (cos > face_cos); cylinders always. z_behind: only skin farther from the sensor."""
    for s in shadows:
        if s[0] == "cyl":
            _, c, ax, a, L, metal, refl = s
            sxy = ax[:2]; ln = np.linalg.norm(sxy)
            rel = skin_xy - c[:2]
            if ln > 1e-6:
                ph = sxy / ln; qh = np.array([-ph[1], ph[0]])
                inside = (np.abs(rel @ ph) <= L * ln / 2 + a * abs(ax[2])) & (np.abs(rel @ qh) <= a)
            else:
                inside = np.linalg.norm(rel, axis=1) <= a
            zc = c[2]
        else:
            _, c, fn, fu, fv, w, h, metal, refl = s
            if fn @ ref_dir <= face_cos:
                continue
            E1, E2 = w * fu[:2], h * fv[:2]
            det = E1[0] * E2[1] - E1[1] * E2[0]
            if abs(det) < 1e-9:
                continue
            rel = skin_xy - c[:2]
            al = (rel[:, 0] * E2[1] - rel[:, 1] * E2[0]) / det
            be = (E1[0] * rel[:, 1] - E1[1] * rel[:, 0]) / det
            inside = (np.abs(al) <= 0.5) & (np.abs(be) <= 0.5)
            zc = c[2]
        if z_behind:
            inside &= skin_z >= zc - 0.02
        skin_amp[inside] *= 0.0 if metal else (1 - refl)


# ======================================================================================================
# Part B scene
# ======================================================================================================
def place_long(kind, mode, bm, standoff, rng):
    """Pose of a Part B object: (G, P0, coat_loss_db). G columns are the world directions of (a, h, l)."""
    R, rb = bm["range_true"], bm["body_radius"]
    if mode in UNDER_COAT:
        x0, y0 = rng.uniform(-0.05, 0.05), Y_CHEST + rng.uniform(-0.05, 0.05)
        ph = x0 / rb
        base_c = np.array([rb * math.sin(ph), y0, R + rb - rb * math.cos(ph)])
        n_s, e_t = np.array([math.sin(ph), 0.0, -math.cos(ph)]), np.array([math.cos(ph), 0.0, math.sin(ph)])
        if mode == "front_vertical":
            th = math.radians(rng.uniform(-15, 15))
        else:
            th = math.radians(rng.uniform(30, 60)) * (1 if rng.random() < 0.5 else -1)
        coat = rng.uniform(*COAT_LOSS_DB)
    else:                                                                                     # side_leg
        s = 1 if rng.random() < 0.5 else -1
        i = 0 if s < 0 else 1
        x = s * (abs(bm["x_arm"][i]) + bm["arm_radius"][i] + 0.06)
        base_c = np.array([x, Y_SIDE + rng.uniform(-0.05, 0.05), R + 0.05])
        n_s, e_t = np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])
        th = math.radians(rng.uniform(-15, 15))
        coat = 0.0
    A = math.cos(th) * np.array([0.0, 1.0, 0.0]) + math.sin(th) * e_t
    if rng.random() < 0.5:
        A = -A                                                                                # muzzle / tip up or down
    roll = math.radians(rng.uniform(-ROLL_DEG, ROLL_DEG)) + (math.pi if rng.random() < 0.5 else 0.0)
    L = m._rot(A, roll) @ n_s
    H = np.cross(L, A)
    G = np.stack([A, H, L], 1)
    tilt_axis = rng.normal(size=3); tilt_axis[2] = 0
    tilt = math.radians(rng.normal(0, 5.0))
    G = m._rot(tilt_axis, tilt) @ G
    return G, base_c + n_s * standoff, coat


def make_scene_b(kind, cfg, body_seed, obj_seed, mode, yaw_deg=0.0, include_object=True, params=None, cull=True,
                 jitter=DIM_JITTER):
    """Full body (+ one Part B object) at body yaw `yaw_deg`. Body draws depend only on body_seed, object / pose draws only on
    obj_seed, so include_object=False gives the identical body (leakage control). meta['footprint_xy'] = object footprint."""
    body, bm = make_body_full(cfg, body_seed, params)
    ns = bm["n_skin"]
    arr = [a.copy() for a in body]
    meta = dict(bm); meta.update(kind=kind if include_object else "none", mode=mode, yaw_deg=float(yaw_deg), coat_db=0.0)
    obj_arrs, shadows, fp = [], [], np.zeros((0, 3))
    axis_z, ang = bm["axis_z"], math.radians(yaw_deg)
    if kind != "none" and include_object:
        o = np.random.default_rng(obj_seed)
        obj = long_object(kind, o, jitter)
        G, P0, coat = place_long(kind, mode, bm, obj["standoff"], o)
        obj_arrs, fp, shadows = build_object_facets(obj, G, P0, cfg["f_c"], o)
        amp = 10 ** (-bm["cloth_loss_db"] / 20) * 10 ** (-coat / 20)
        obj_arrs = [(a[0], a[1], a[2], a[3], a[4], a[5], a[6] * amp) for a in obj_arrs]
        meta.update(coat_db=float(coat), object_area=object_area(obj), object_pose_axis=G[:, 0].tolist())
    if ang != 0.0:
        arr = rotate_scene(arr, ang, axis_z)
        obj_arrs = [rotate_scene(list(a), ang, axis_z) for a in obj_arrs]
        shadows = rotate_shadows(shadows, ang, axis_z)
        fp = rot_y(fp, ang, axis_z) if len(fp) else fp
    skin_amp = np.ones(ns)
    if shadows:
        apply_shadows(arr[0][:ns, :2], arr[0][:ns, 2], skin_amp, shadows, np.array([0.0, 0.0, -1.0]), True)
    arr[6][:ns] = arr[6][:ns] * skin_amp
    keep = np.ones(len(arr[0]), bool); keep[:ns] = skin_amp > 0
    parts = [[a[keep] for a in arr]] + [list(o_) for o_ in obj_arrs]
    out = [np.concatenate([p_[i] for p_ in parts]) for i in range(7)]
    if cull:
        k = out[1][:, 2] < CULL_NZ
        out = [a[k] for a in out]
    meta["footprint_xy"] = fp[:, :2] if len(fp) else np.zeros((0, 2))
    meta["footprint_xyz"] = fp
    meta["n_object_facets"] = int(sum(len(a[0]) for a in obj_arrs))
    return out, meta


# ======================================================================================================
# Part A scene (study 2 torso, study 2 placement draws; old classes delegate to make_scene3d unchanged)
# ======================================================================================================
def make_scene_a(kind, cfg, body_seed, obj_seed, params=None, include_object=True, obj_offset=0.04):
    if kind in o3.CLASSES2:
        return o3.make_scene3d(kind, cfg, body_seed, obj_seed, params=params, include_object=include_object, obj_offset=obj_offset)
    if kind not in PART_A_NEW:
        raise ValueError(f"unknown Part A class {kind}")
    if not include_object:
        return o3.make_scene3d("none", cfg, body_seed, obj_seed, params=params, obj_offset=obj_offset)
    body, meta = m.make_scene("none", cfg, body_seed, obj_seed, params)
    half, step = cfg["scene_half"], float((params or {}).get("step", 0.01))
    xs = np.arange(-half + step / 2, half, step)
    X, Y = np.meshgrid(xs, xs, indexing="ij"); X, Y = X.ravel(), Y.ravel()
    N = X.size
    cen, nrm, uax, vax, su, sv, gam = (a.copy() for a in body)
    meta = dict(meta); meta["kind"] = kind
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
    M = np.stack([u0, v0, n0], 1)
    obj = part_a_object(kind, o)
    arrs, fp3, shadows = build_object_facets(obj, M, base_c, cfg["f_c"], o)
    skin_amp = np.ones(N)
    apply_shadows(cen[:N, :2], cen[:N, 2], skin_amp, shadows, base_n, False)
    gam[:N] = gam[:N] * skin_amp
    keep = np.ones(len(cen), bool); keep[:N] = skin_amp > 0
    t_amp = 10 ** (-meta["cloth_loss_db"] / 20)
    parts = [[a[keep] for a in (cen, nrm, uax, vax, su, sv, gam)]] + [[x for x in a[:6]] + [a[6] * t_amp] for a in arrs]
    out = [np.concatenate([p_[i] for p_ in parts]) for i in range(7)]
    meta.update(object_centre=oc.tolist(), rotation_deg=math.degrees(rot), tilt_deg=math.degrees(tilt), mirror=bool(mirror),
                footprint_xy=fp3[:, :2], footprint_xyz=fp3)
    return out, meta
