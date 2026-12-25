#!/usr/bin/env python3
"""Desk study 6 geometry helpers (physics/PREREGISTRATION_STUDY6.md): multi-array azimuth, the walk-past path and 3-D depth slices.

Nothing in studies 1-5 is changed; scenes still come from physics_study4_geometry.make_scene_b.

Array azimuth. World frame of study 4: sensor plane z = 0 looking along +z, the person's vertical axis at (x, z) = (0, axis_z), the
frontal array at the origin. An array at azimuth alpha about the person's axis, at the same distance D = axis_z, sits at
    pos = axis + D (sin alpha, -cos alpha)   (x, z),   boresight b = (-sin alpha, cos alpha)  (toward the axis).
Rotating the whole scene about the axis by the angle alpha with physics_motion.rot_y maps this array onto the frontal one
(x' = cos(a) x + sin(a) z, z' = -sin(a) x + cos(a) z, relative to the axis): the image the array at alpha records of the unrotated scene
equals the image the frontal array records of the scene rotated by +alpha. So azimuth enters the simulation as an extra yaw of
alpha degrees (make_scene_b(..., yaw_deg=yaw + alpha)). array_frame_coords() is an independent derivation used by the unit tests.

Depth slices. The 2-D study-4 image is back-projected onto the plane z = range - 0.015 m (physics_model.image_plane default). Slice j is the
same pixel grid on the plane z = range - 0.015 + dz_j with dz in -8..+8 cm, 2 cm steps (negative = toward the sensor); dz = 0 uses the
identical call as the 2-D image.
"""
import math

import numpy as np

try:
    from . import physics_model as m
except ImportError:
    import physics_model as m

# ---- fixed by the preregistration -------------------------------------------------------------
AZIMUTHS_DEG = (0.0, 45.0, -45.0)                   # L-angle arrays (frontal first)
PATH_N = 7
PATH_ASPECT_DEG = (-40.0, 40.0)                     # evenly spaced, 7 values
PATH_RANGE_M = (15.0, 8.0)                          # linear, first look -> last look
PATH_JITTER_DEG = 5.0                               # U(-5, +5) per look
DEPTH_STEP_M = 0.02
DEPTH_N = 9                                         # -8 .. +8 cm
FOCUS_OFFSET_2D = -0.015                            # physics_model.image_plane default (the study-4 image plane)

# ---- choices where the plan is silent (reported) -----------------------------------------------
ADD_DRAW_YAW_TO_PATH = False                        # path aspect = grid value + jitter only; study 4's per-draw yaw U(-20, 20) is not added


# ---- arrays ---------------------------------------------------------------------------------------
def array_world_pose(az_deg, axis_xz, dist):
    """(position (x, z), boresight unit vector (x, z)) of the array at azimuth `az_deg` about the axis point, at distance `dist`."""
    a = math.radians(az_deg)
    rel = dist * np.array([math.sin(a), -math.cos(a)])
    return np.asarray(axis_xz, float) + rel, -rel / dist


def scene_yaw_for_array(az_deg):
    """Extra rotation (degrees, physics_motion.rot_y sense) to apply to the scene so that the frontal array images it as the array at az_deg would."""
    return float(az_deg)


def array_frame_coords(points_xz, az_deg, axis_xz, dist):
    """Coordinates (u along the array's x axis, w along its boresight) of world points (x, z) as the array at az_deg sees them, by an explicit
    rigid transform that does not use physics_motion (test reference for the rotate-the-scene equivalence)."""
    pos, b = array_world_pose(az_deg, axis_xz, dist)
    a = math.radians(az_deg)
    xhat = np.array([math.cos(a), math.sin(a)])
    rel = np.asarray(points_xz, float) - pos
    return np.stack([rel @ xhat, rel @ b], 1)


# ---- path -----------------------------------------------------------------------------------------
def path_ranges():
    return np.linspace(PATH_RANGE_M[0], PATH_RANGE_M[1], PATH_N)


def path_aspects(rng=None):
    """Aspect angle (degrees) of each look: 7 values evenly spaced -40..+40, plus U(-5, +5) jitter when an rng is given."""
    base = np.linspace(PATH_ASPECT_DEG[0], PATH_ASPECT_DEG[1], PATH_N)
    return base if rng is None else base + rng.uniform(-PATH_JITTER_DEG, PATH_JITTER_DEG, PATH_N)


# ---- depth ----------------------------------------------------------------------------------------
def depth_offsets(n=DEPTH_N, step=DEPTH_STEP_M):
    """dz of each slice (m), symmetric about 0, ascending (index (n-1)/2 is the 2-D plane)."""
    return (np.arange(n) - (n - 1) / 2) * step


def slice_pixels(cfg, dz):
    return m.image_plane(cfg, focus_offset=FOCUS_OFFSET_2D + float(dz))


def backproject_slices(data, cfg, bp, offsets):
    """Back-project `data` to one image per offset with the function bp(data, cfg, pix=None) -> (n, n) complex image.
    dz == 0 uses the default call, so that slice is the study-4 2-D image bit for bit. Returns (len(offsets), n, n) complex128."""
    n = cfg["n_pix"]
    out = np.empty((len(offsets), n, n), np.complex128)
    for j, dz in enumerate(offsets):
        if dz == 0:
            out[j] = bp(data, cfg)
        else:
            out[j] = np.asarray(bp(data, cfg, pix=slice_pixels(cfg, dz))).reshape(n, n)
    return out


def noise_pool_slices(cfg, n, seed, offsets, bp):
    """Study 4's noise pool (physics_study4.noise_pool_metal draw sequence, so slice dz = 0 is identical to it) back-projected to every slice.
    Returns (n, len(offsets), n_pix, n_pix) complex128: one element-domain noise realisation per pool entry, imaged at every depth."""
    rng = np.random.default_rng(seed)
    shape = (len(cfg["freqs"]), len(cfg["elements"]))
    out = np.empty((n, len(offsets), cfg["n_pix"], cfg["n_pix"]), np.complex128)
    for i in range(n):
        data = ((rng.normal(size=shape) + 1j * rng.normal(size=shape)) / math.sqrt(2)).astype(np.complex64)
        out[i] = backproject_slices(data, cfg, bp, offsets)
    return out


# ---- full-circle body for oblique views (PREREGISTRATION_STUDY6_ADDENDUM_1 item 2) -------------------
try:
    from . import physics_study4_geometry as geo
except ImportError:
    import physics_study4_geometry as geo

PHI_HALF_FULL = math.pi                              # +-180 deg
_BODY_FULL = geo.make_body_full                      # study 4's builder, captured before any temporary swap


def make_body_phi(cfg, body_seed, phi_half=geo.PHI_HALF, params=None):
    """geo.make_body_full with torso / limb patches covering +-phi_half of each cylinder (study 6 builder; study 4 files untouched)."""
    if phi_half == geo.PHI_HALF:
        return _BODY_FULL(cfg, body_seed, params)
    old = geo.PHI_HALF
    geo.PHI_HALF = phi_half
    try:
        return _BODY_FULL(cfg, body_seed, params)
    finally:
        geo.PHI_HALF = old


def make_scene_b6(kind, cfg, body_seed, obj_seed, mode, yaw_deg=0.0, include_object=True, phi_half=geo.PHI_HALF, **kw):
    """geo.make_scene_b with the body built by make_body_phi. phi_half = 80 deg is bit-identical to geo.make_scene_b."""
    if phi_half == geo.PHI_HALF:
        return geo.make_scene_b(kind, cfg, body_seed, obj_seed, mode, yaw_deg=yaw_deg, include_object=include_object, **kw)
    old = geo.make_body_full
    geo.make_body_full = lambda c, s, p=None: make_body_phi(c, s, phi_half, p)
    try:
        return geo.make_scene_b(kind, cfg, body_seed, obj_seed, mode, yaw_deg=yaw_deg, include_object=include_object, **kw)
    finally:
        geo.make_body_full = old
