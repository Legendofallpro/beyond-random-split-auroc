#!/usr/bin/env python3
"""Desk study 5 geometry (physics/PREREGISTRATION_STUDY5.md): realism factors on top of study 4's approach-layer scene.

Nothing in the study-1..4 files is changed. With every factor off, make_scene_s5 returns exactly
physics_study4_geometry.make_scene_b's output (it calls it) for the eight study-4 classes.

F1 ground reflection (image method). A flat smooth ground at y = GROUND_Y (array centre at 1.2 m height, world y = 0 is the
   array centre). The scene arrays are NOT changed: the ground is a property of the forward model (meta['ground']), because the
   single-bounce paths are bistatic and cannot be written as facets of a monostatic scene. Three path families per
   (element, facet) pair, with the facet's mirror image T' below the ground and P the specular point:
     direct        E -> T -> E              amplitude 1       (the unchanged study-4 forward)
     single-bounce E -> P -> T -> E  (+ the reverse path, equal by reciprocity)   amplitude 2 Gamma, phase k (|ET| + |ET'|)
     double-bounce E -> P -> T -> P -> E    amplitude Gamma^2, phase 2 k |ET'|  (= the monostatic return of the mirrored facet)
   Gamma = Fresnel reflection coefficient of a lossless half-space (eps_r) at the actual grazing angle of that path, TE and TM
   averaged (ASSUMED; no polarimetry). Closed forms: ground_forward_cpu (float64 reference), physics_study5_metal (GPU).
F2 walking: gait phase -> leg / arm swing about hip / shoulder, torso bob; side_leg objects rotate with the arm, under-coat
   objects follow the torso bob plus a sway about the vertical torso axis. Residual motion error (meta['motion_err']) is applied
   to the forward data by forward-model code in the driver (motion_phase).
F3 second person: second make_body_full body, lateral offset and extra range, nearer person shadows it (perspective silhouette).
F4 new benign classes: golf_club, guitar_case, walking_stick, hockey_stick (dimensions ASSUMED, +-10 % jitter).

Frames as in physics_study4_geometry: x right, y up (array centre y = 0), z away from the sensor.
"""
import math

import numpy as np

try:
    from . import physics_model as m
    from . import physics_objects3d as o3
    from . import physics_study4_geometry as geo
    from .physics_motion import rot_vec, rot_y, rotate_scene
except ImportError:
    import physics_model as m
    import physics_objects3d as o3
    import physics_study4_geometry as geo
    from physics_motion import rot_vec, rot_y, rotate_scene

# ---- fixed by the preregistration -------------------------------------------------------------
GROUND_Y = -1.2                        # array centre at 1.2 m height: ground plane at world y = -1.2
EPS_R_RANGE = (4.0, 6.0)               # dry concrete / asphalt at 78 GHz
LEG_SWING_DEG, ARM_SWING_DEG, BOB_M = 20.0, 15.0, 0.02
SWAY_DEG = 5.0                         # extra sway of under-coat objects
RANGE_ERR_SD_M, PHASE_SD_DEG = 0.002, 10.0
P_SECOND = 0.5
SECOND_DX, SECOND_DZ = (0.3, 0.9), (0.5, 2.0)
NEW_CLASSES = ("golf_club", "guitar_case", "walking_stick", "hockey_stick")
CLASSES_S5 = geo.CLASSES_B + NEW_CLASSES               # 12 classes; new ones get class indices 8..11 (own seeds)
BENIGN_NEW = NEW_CLASSES
POLY_R = o3.POLYMER_R
COMPOSITE_R = 0.1                      # hockey stick, power reflectance (plan)

# ---- choices where the plan is silent (reported in the study-5 implementation report) ----------
STANDOFF_NEW = {"golf_club": 0.02, "guitar_case": 0.065, "walking_stick": 0.015, "hockey_stick": 0.015}
GOLF_HEAD = (0.04, 0.10, 0.03)         # (a, h, l): 10 cm heel-to-toe along h, 4 cm along the shaft, 3 cm deep
GUITAR_STRING_PITCH = 0.009
CROOK_RADIUS = 0.04                    # walking stick: 4 chords on a half circle of this radius (ASSUMED)
HOCKEY_SHAFT_R, HOCKEY_SHAFT_L = 0.014, 1.20           # shaft + 30 cm blade = 150 cm overall (ASSUMED split)
SHADOW_CELL = 0.01                     # silhouette raster cell for person-to-person shadowing (m at the occluder's range)


# ======================================================================================================
# F4: new objects
# ======================================================================================================
def long_object_s5(kind, rng, jitter=geo.DIM_JITTER):
    """Study-4 objects delegate to geo.long_object (same rng consumption); the four new ones are built here."""
    if kind not in NEW_CLASSES:
        return geo.long_object(kind, rng, jitter)
    J = (lambda x: float(x)) if jitter == 0 else (lambda x: float(x) * rng.uniform(1 - jitter, 1 + jitter))
    cyls, faces = [], []
    if kind == "golf_club":
        r, L = J(0.006), J(1.00)
        head = (J(GOLF_HEAD[0]), J(GOLF_HEAD[1]), J(GOLF_HEAD[2]))
        cyls.append(geo._cyl(r, L, (0, 0, 0)))                                            # steel shaft
        faces += geo.box_faces((-L / 2 - head[0] / 2 + 0.01, 0, 0), head)                 # metal head at the lower end (1 cm overlap)
    elif kind == "guitar_case":
        dims = (J(1.00), J(0.38), J(0.12))
        faces += geo.box_faces((0, 0, 0), dims, refl=POLY_R, metal=False)                 # dielectric shell
        sr, sL = J(0.0005), J(0.65)
        for i in range(6):                                                                # strings inside, seen through the front wall
            cyls.append(geo._cyl(sr, sL, (dims[0] / 2 - 0.05 - sL / 2, (i - 2.5) * GUITAR_STRING_PITCH, 0),
                                 atten=1 - POLY_R))
        lat = (J(0.03), J(0.02), J(0.01))
        for sa in (1, -1):                                                                # 4 latches on the front face
            for sh in (1, -1):
                faces += geo.box_faces((sa * 0.25 * dims[0], sh * (dims[1] / 2 - 0.03), dims[2] / 2 + lat[2] / 2), lat)
    elif kind == "walking_stick":
        r, L, rho = J(0.010), J(0.90), J(CROOK_RADIUS)
        cyls.append(geo._cyl(r, L, (0, 0, 0)))                                            # aluminium tube
        th = np.arange(5) * math.pi / 4
        P = np.stack([L / 2 + rho * np.sin(th), rho * (1 - np.cos(th)), np.zeros(5)], 1)  # half-circle crook from the top end
        for p0, p1 in zip(P[:-1], P[1:]):
            cyls.append(geo._cyl(r, np.linalg.norm(p1 - p0), (p0 + p1) / 2, p1 - p0))
    elif kind == "hockey_stick":
        sr, sL = J(HOCKEY_SHAFT_R), J(HOCKEY_SHAFT_L)
        blade = (J(0.30), J(0.07), J(0.02))
        total = sL + blade[0]
        x0 = -total / 2
        cyls.append(geo._cyl(sr, sL, (x0 + sL / 2, 0, 0), refl=COMPOSITE_R, metal=False))     # composite shaft
        faces += geo.box_faces((x0 + sL + blade[0] / 2, 0, 0), blade, refl=COMPOSITE_R, metal=False)   # composite blade
    return dict(kind=kind, cyls=cyls, faces=faces, standoff=STANDOFF_NEW[kind])


# ======================================================================================================
# F1: ground (Fresnel, image-method mirror, float64 reference forward)
# ======================================================================================================
def fresnel_gamma(eps_r, sin_graze):
    """Real Fresnel amplitude coefficient of a lossless half-space at grazing angle with sine `sin_graze`; TE and TM averaged."""
    s = np.asarray(sin_graze, float)
    root = np.sqrt(eps_r - (1.0 - s * s))
    te = (s - root) / (s + root)
    tm = (eps_r * s - root) / (eps_r * s + root)
    return 0.5 * (te + tm)


def mirror_scene(scene, y_ground=GROUND_Y, gain=1.0):
    """Mirror image of every facet across the ground plane (position, normal and axes), amplitude x `gain`. A monostatic forward of
    this scene with gain = Gamma^2 is the double-bounce term when Gamma is the same for all pairs."""
    cen, nrm, uax, vax, su, sv, gam = scene
    f = np.array([1.0, -1.0, 1.0])
    c2 = cen.copy(); c2[:, 1] = 2 * y_ground - cen[:, 1]
    return [c2, nrm * f, uax * f, vax * f, su, sv, gam * gain]


def ground_forward_cpu(scene, cfg, ground, chunk=128, terms=("cross", "double")):
    """Float64 numpy reference of the single-bounce ('cross') and double-bounce terms, absolute phases (like physics_model.forward).
    ground = dict(eps_r, y_ground, gamma=None); a numeric `gamma` replaces the Fresnel value (tests)."""
    cen, nrm, uax, vax, su, sv, gam = (np.asarray(a, float) for a in scene)
    E = np.asarray(cfg["elements"], float)
    yg, eps, gfix = ground["y_ground"], ground["eps_r"], ground.get("gamma")
    out = np.zeros((len(cfg["freqs"]), len(E)), np.complex128)
    flip = np.array([1.0, -1.0, 1.0])
    for s0 in range(0, len(cen), chunk):
        sl = slice(s0, s0 + chunk)
        c = cen[sl][:, None, :]
        d1 = c - E[None]
        dist = np.linalg.norm(d1, axis=2); di = d1 / dist[..., None]
        c2 = c.copy(); c2[..., 1] = 2 * yg - c[..., 1]
        d2 = c2 - E[None]
        dist2 = np.linalg.norm(d2, axis=2); di2 = d2 / dist2[..., None]
        dg = di2 * flip                                             # arrival direction at the facet after the specular bounce
        n = nrm[sl][:, None, :]
        cos1, cosg = -(di * n).sum(2), -(dg * n).sum(2)
        G = np.full(dist.shape, gfix) if gfix is not None else fresnel_gamma(eps, -di2[..., 1])
        u, v = uax[sl][:, None, :], vax[sl][:, None, :]
        area = (su[sl] * sv[sl] * gam[sl])[:, None]
        qud, qvd = (dg * u).sum(2), (dg * v).sum(2)
        quc, qvc = ((dg + di) * u).sum(2) / 2, ((dg + di) * v).sum(2) / 2
        okd = cosg > 0
        okc = okd & (cos1 > 0)
        cd = np.where(okd, G ** 2 * area * cosg / dist2 ** 2, 0.0) if "double" in terms else 0.0
        cc = np.where(okc, 2 * G * area * 0.5 * (cos1 + cosg) / (dist * dist2), 0.0) if "cross" in terms else 0.0
        for ki, f in enumerate(cfg["freqs"]):
            k = 2 * math.pi * f / m.C
            pre = math.sqrt(4 * math.pi) * f / m.C
            ad = cd * m.sinc(k * qud * su[sl][:, None]) * m.sinc(k * qvd * sv[sl][:, None]) * pre
            ac = cc * m.sinc(k * quc * su[sl][:, None]) * m.sinc(k * qvc * sv[sl][:, None]) * pre
            out[ki] += (ad * np.exp(-2j * k * dist2) + ac * np.exp(-1j * k * (dist + dist2))).sum(0)
    return out


# ======================================================================================================
# F2: gait and motion error
# ======================================================================================================
def gait_angles(phase):
    """Pose for gait phase in [0, 1): legs in antiphase, each arm opposite to its same-side leg, bob at twice the gait frequency.
    Returns radians and metres (deterministic)."""
    s = math.sin(2 * math.pi * phase)
    return {"leg": np.radians([LEG_SWING_DEG * s, -LEG_SWING_DEG * s]), "arm": np.radians([-ARM_SWING_DEG * s, ARM_SWING_DEG * s]),
            "bob": BOB_M * math.cos(4 * math.pi * phase)}


def _Rx(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _Ry(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def _xp(p, Rm, H, t):
    return H + (np.asarray(p) - H) @ Rm.T + t


def _xv(v, Rm):
    return np.asarray(v) @ Rm.T


def _xarrays(a, Rm, H, t):
    return [_xp(a[0], Rm, H, t), _xv(a[1], Rm), _xv(a[2], Rm), _xv(a[3], Rm), a[4], a[5], a[6]]


def _xshadows(shadows, Rm, H, t):
    out = []
    for s in shadows:
        if s[0] == "cyl":
            out.append(("cyl", _xp(s[1], Rm, H, t), _xv(s[2], Rm)) + tuple(s[3:]))
        else:
            out.append(("face", _xp(s[1], Rm, H, t)) + tuple(_xv(v, Rm) for v in s[2:5]) + tuple(s[5:]))
    return out


def pose_body(arr, bm, pose):
    """Apply a gait pose to full-body arrays (skin facets first, then the clothing layer): legs about the hip, arms about the
    shoulder (rotation about the lateral x axis through the joint), whole-body vertical bob."""
    ns, R, rb = bm["n_skin"], bm["range_true"], bm["body_radius"]
    out = [np.array(a, copy=True) for a in arr]
    for name, (s, e) in bm["part_ranges"].items():
        if name.startswith("leg"):
            i = int(name[3:]); th = pose["leg"][i]
            H = np.array([bm["x_leg"][i], geo.Y_HIP, R + bm["leg_radius"][i]])
        elif name.startswith("arm"):
            i = int(name[3:]); th = pose["arm"][i]
            H = np.array([bm["x_arm"][i], geo.ARM_TOP, R + rb])
        else:
            continue
        Rm = _Rx(th)
        for sl in (slice(s, e), slice(ns + s, ns + e)):
            out[0][sl] = _xp(out[0][sl], Rm, H, 0.0)
            for j in (1, 2, 3):
                out[j][sl] = _xv(out[j][sl], Rm)
    out[0][:, 1] += pose["bob"]
    return out


def object_xform(mode, P0, bm, pose, sway_deg):
    """Rigid motion (Rm, H, t) of the carried object: side_leg follows its arm; under-coat objects follow the torso (bob) plus a sway
    about the vertical torso axis."""
    t = np.array([0.0, pose["bob"], 0.0])
    if mode == "side_leg":
        i = 1 if P0[0] > 0 else 0
        return _Rx(pose["arm"][i]), np.array([bm["x_arm"][i], geo.ARM_TOP, bm["range_true"] + bm["body_radius"]]), t
    return _Ry(math.radians(sway_deg)), np.array([0.0, 0.0, bm["axis_z"]]), t


# ======================================================================================================
# F3: second person
# ======================================================================================================
def _cell_keys(cen, rref, cell):
    u = cen[:, 0] / cen[:, 2] * rref
    v = cen[:, 1] / cen[:, 2] * rref
    return (np.floor(u / cell).astype(np.int64) + 20000) * 40000 + np.floor(v / cell).astype(np.int64) + 20000


def shadowed_by(occ_cen, tgt_cen, rref, cell=SHADOW_CELL):
    """Boolean mask over target facets whose line of sight from the array centre passes through the occluder's silhouette
    (perspective raster at the occluder's range, 1-cell dilation). Targets must be farther than the occluder."""
    keys = _cell_keys(occ_cen, rref, cell)
    cells = np.unique(keys)
    dil = np.unique(np.concatenate([cells + di * 40000 + dj for di in (-1, 0, 1) for dj in (-1, 0, 1)]))
    return np.isin(_cell_keys(tgt_cen, rref, cell), dil)


def build_second_person(cfg, spec, params, occ_cen, rref):
    """Second body: own seed, own yaw, optional gait, translated by (dx, 0, dz), skin facets hidden behind the first person's
    silhouette are removed (opaque at 78 GHz). Returns facet arrays after culling by shadowing."""
    body, bm = geo.make_body_full(cfg, spec["seed"], params)
    ns = bm["n_skin"]
    arr = [a.copy() for a in body]
    if spec.get("gait") is not None:
        arr = pose_body(arr, bm, gait_angles(spec["gait"]["phase"]))
    ang = math.radians(spec["yaw_deg"])
    if ang != 0.0:
        arr = rotate_scene(arr, ang, bm["axis_z"])
    arr[0] = arr[0] + np.array([spec["dx"], 0.0, spec["dz"]])
    hide = shadowed_by(occ_cen, arr[0][:ns], rref)
    keep = np.ones(len(arr[0]), bool); keep[:ns] = ~hide
    return [a[keep] for a in arr], int(hide.sum())


# ======================================================================================================
# Scene
# ======================================================================================================
def factors_off(factors):
    return not factors or not any(factors.get(k) is not None and factors.get(k) is not False for k in ("ground", "gait", "second", "motion_err"))


def make_scene_s5(kind, cfg, body_seed, obj_seed, mode, yaw_deg=0.0, factors=None, include_object=True, params=None, cull=True,
                  jitter=geo.DIM_JITTER):
    """Study-5 scene. factors (all optional, None = off):
        ground:     dict(eps_r, y_ground)                  -> meta['ground'] (used by forward_s5; scene arrays unchanged)
        gait:       dict(phase, sway_deg)                  -> posed body and object
        second:     dict(seed, dx, dz, yaw_deg, gait)      -> second person (gait: None or dict(phase))
        motion_err: dict(range_m, seed)                    -> meta['motion_err'] (applied to the forward data)
    With every factor off and a study-4 class this IS geo.make_scene_b (bit-identical)."""
    F = factors or {}
    body_changes = F.get("gait") is not None or F.get("second") is not None
    if kind not in NEW_CLASSES and not body_changes:
        out, meta = geo.make_scene_b(kind, cfg, body_seed, obj_seed, mode, yaw_deg, include_object, params, cull, jitter)
        if F.get("ground") is not None:
            meta = dict(meta); meta["ground"] = dict(F["ground"])
        if F.get("motion_err") is not None:
            meta = dict(meta); meta["motion_err"] = dict(F["motion_err"])
        return out, meta
    return _pipeline(kind, cfg, body_seed, obj_seed, mode, yaw_deg, include_object, params, cull, jitter, F)


def _pipeline(kind, cfg, body_seed, obj_seed, mode, yaw_deg, include_object, params, cull, jitter, F):
    """Same operation order as geo.make_scene_b (tested equal for study-4 classes), with pose / second-person hooks."""
    body, bm = geo.make_body_full(cfg, body_seed, params)
    ns = bm["n_skin"]
    arr = [a.copy() for a in body]
    meta = dict(bm); meta.update(kind=kind if include_object else "none", mode=mode, yaw_deg=float(yaw_deg), coat_db=0.0)
    obj_arrs, shadows, fp = [], [], np.zeros((0, 3))
    axis_z, ang = bm["axis_z"], math.radians(yaw_deg)
    gait = F.get("gait")
    pose = gait_angles(gait["phase"]) if gait is not None else None
    if kind != "none" and include_object:
        o = np.random.default_rng(obj_seed)
        obj = long_object_s5(kind, o, jitter)
        G, P0, coat = geo.place_long(kind, mode, bm, obj["standoff"], o)
        obj_arrs, fp, shadows = geo.build_object_facets(obj, G, P0, cfg["f_c"], o)
        amp = 10 ** (-bm["cloth_loss_db"] / 20) * 10 ** (-coat / 20)
        obj_arrs = [(a[0], a[1], a[2], a[3], a[4], a[5], a[6] * amp) for a in obj_arrs]
        meta.update(coat_db=float(coat), object_area=geo.object_area(obj), object_pose_axis=G[:, 0].tolist())
        if pose is not None:
            Rm, H, t = object_xform(mode, P0, bm, pose, gait.get("sway_deg", 0.0))
            obj_arrs = [_xarrays(a, Rm, H, t) for a in obj_arrs]
            fp = _xp(fp, Rm, H, t)
            shadows = _xshadows(shadows, Rm, H, t)
    if pose is not None:
        arr = pose_body(arr, bm, pose)
    if ang != 0.0:
        arr = rotate_scene(arr, ang, axis_z)
        obj_arrs = [rotate_scene(list(a), ang, axis_z) for a in obj_arrs]
        shadows = rotate_shadows(shadows, ang, axis_z)
        fp = rot_y(fp, ang, axis_z) if len(fp) else fp
    skin_amp = np.ones(ns)
    if shadows:
        geo.apply_shadows(arr[0][:ns, :2], arr[0][:ns, 2], skin_amp, shadows, np.array([0.0, 0.0, -1.0]), True)
    arr[6][:ns] = arr[6][:ns] * skin_amp
    keep = np.ones(len(arr[0]), bool); keep[:ns] = skin_amp > 0
    parts = [[a[keep] for a in arr]] + [list(o_) for o_ in obj_arrs]
    sec = F.get("second")
    if sec is not None:
        arr2, n_hidden = build_second_person(cfg, sec, params, arr[0][:ns], bm["range_true"])
        parts.append(arr2)
        meta.update(second_present=True, second_dx=float(sec["dx"]), second_dz=float(sec["dz"]), second_hidden_facets=n_hidden)
    out = [np.concatenate([p_[i] for p_ in parts]) for i in range(7)]
    if cull:
        k = out[1][:, 2] < geo.CULL_NZ
        out = [a[k] for a in out]
    meta["footprint_xy"] = fp[:, :2] if len(fp) else np.zeros((0, 2))
    meta["footprint_xyz"] = fp
    meta["n_object_facets"] = int(sum(len(a[0]) for a in obj_arrs))
    if F.get("ground") is not None:
        meta["ground"] = dict(F["ground"])
    if F.get("motion_err") is not None:
        meta["motion_err"] = dict(F["motion_err"])
    return out, meta


def rotate_shadows(shadows, angle, axis_z):
    return geo.rotate_shadows(shadows, angle, axis_z)


# ======================================================================================================
# Per-draw factor draws (deterministic per seed, independent of which factors are on)
# ======================================================================================================
def draw_factors(seed, n_looks):
    """All factor random numbers of one draw, from streams independent of study 4's (body, object, noise, yaw) seeds. Every factor is
    always drawn, so a draw has the same epsilon_r / gait phases / second person in every run that uses it."""
    ss = np.random.SeedSequence([int(seed), 5, 2028])
    rg, ro, rs, rm = (np.random.default_rng(c) for c in ss.spawn(4))
    d = {"ground": {"eps_r": float(rg.uniform(*EPS_R_RANGE)), "y_ground": GROUND_Y},
         "gait": [{"phase": float(ro.uniform(0, 1)), "sway_deg": float(ro.uniform(-SWAY_DEG, SWAY_DEG))} for _ in range(n_looks)]}
    present = bool(rs.random() < P_SECOND)
    sec = {"seed": int(rs.integers(0, 2 ** 31 - 1)), "dx": float(rs.uniform(*SECOND_DX) * (1 if rs.random() < 0.5 else -1)),
           "dz": float(rs.uniform(*SECOND_DZ)), "yaw_deg": float(rs.uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)),
           "yaw_look": [float(x) for x in rs.uniform(-geo.YAW_LOOK_DEG, geo.YAW_LOOK_DEG, n_looks)],
           "gait": [{"phase": float(rs.uniform(0, 1))} for _ in range(n_looks)]}
    d["second"] = sec if present else None
    d["motion"] = [{"range_m": float(rm.normal(0, RANGE_ERR_SD_M)), "seed": int(rm.integers(0, 2 ** 31 - 1))} for _ in range(n_looks)]
    return d


def look_factors(draws, il, flags):
    """Factors dict for look `il` of a draw, restricted to the flags {'ground','gait','second','motion'} that are on."""
    F = {}
    if "ground" in flags:
        F["ground"] = dict(draws["ground"])
    if "gait" in flags:
        F["gait"] = dict(draws["gait"][il])
    if "second" in flags and draws["second"] is not None:
        s = draws["second"]
        F["second"] = {"seed": s["seed"], "dx": s["dx"], "dz": s["dz"], "yaw_deg": s["yaw_deg"] + s["yaw_look"][il],
                       "gait": dict(s["gait"][il]) if "gait" in flags else None}
    if "motion" in flags:
        F["motion_err"] = dict(draws["motion"][il])
    return F


def motion_phase(cfg, me):
    """Residual motion error as a complex factor [n_freq, n_elem]: a range error me['range_m'] that ramps linearly across the
    aperture in x (phase 2 k dr x / D; ASSUMED reading of 'per-element phase ramp') plus white per-element phase noise N(0, 10 deg)
    shared by all frequencies (seeded by me['seed'])."""
    E = np.asarray(cfg["elements"], float)
    x = E[:, 0]
    span = x.max() - x.min()
    u = (x - 0.5 * (x.max() + x.min())) / span if span > 0 else np.zeros_like(x)
    ks = 2 * math.pi * np.asarray(cfg["freqs"], float) / m.C
    rng = np.random.default_rng(me["seed"])
    noise = np.radians(PHASE_SD_DEG) * rng.normal(size=len(E))
    return np.exp(1j * (2 * ks[:, None] * me["range_m"] * u[None, :] + noise[None, :]))
