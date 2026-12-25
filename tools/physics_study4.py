#!/usr/bin/env python3
"""Desk study 4 driver (physics/PREREGISTRATION_STUDY4.md): long guns on an approaching person (Part B) and the school
entrance (Part A). Fused Metal kernels (tools/physics_metal.py) for every scene and noise pool.

  python tools/physics_study4.py gate0a                  # backend error vs float64 CPU reference (40 scenes)
  python tools/physics_study4.py gate0b                  # re-simulate study 3's B1-ref with Metal, compare T1
  python tools/physics_study4.py smoke --root DIR        # 2 + 2 draws per class, everything under DIR, metrics not logged
  python tools/physics_study4.py partB | partA           # simulate (checkpoint per class and 100-draw block, resumable)
  python tools/physics_study4.py evaluate [--part A|B|both]

Real paths: cache/physics_study4, results/physics/study4, results/logs/physics_study4.log. Any run with a non-default draw
count or --root writes only under --root. Study 1-3 caches and results are only read.
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

try:
    from . import physics_metal as pm
    from . import physics_metal_exact as pm_exact
    from . import physics_model as m
    from . import physics_objects3d as o3
    from . import physics_study2 as s2
    from . import physics_study3 as s3
    from . import physics_study4_geometry as geo
    from .physics_configs import config, image_snr_db
    from .physics_evaluate import boot_ci, decision, features, fit_cnn, fit_logreg, logmag
    from .physics_simulate import footprint_mask
    from .uclm_baseline import auroc
except ImportError:
    import physics_metal as pm
    import physics_metal_exact as pm_exact
    import physics_model as m
    import physics_objects3d as o3
    import physics_study2 as s2
    import physics_study3 as s3
    import physics_study4_geometry as geo
    from physics_configs import config, image_snr_db
    from physics_evaluate import boot_ci, decision, features, fit_cnn, fit_logreg, logmag
    from physics_simulate import footprint_mask
    from uclm_baseline import auroc

# ---- fixed by the preregistration -------------------------------------------------------------
F_C, BW, N_FREQ = 78e9, 4e9, 16
APERTURES = (1.0, 2.0)                      # effective square apertures D (m)
RANGES = (25.0, 15.0, 8.0)                  # looks (m)
REGION_HALF, N_OUT = 0.6, 128               # 1.2 x 1.2 m region, resampled to 128 x 128
N_TRAIN, N_TEST = 300, 100
VAL_START = 240
POOL_N = 64
N_REF = 24                                   # body-only scenes per configuration for the noise reference (addendum 1)
MIN_FREE_GB = 40.0
CLASSES_B = geo.CLASSES_B
LONG_GUNS = geo.LONG_GUNS
MODES = geo.MODES
CLASSES_A = ("none", "keys", "phone_case", "chromebook", "binder_rings", "water_bottle", "compact_umbrella",
             "pistol3d", "knife_metal", "knife_ceramic")
WEAPONS_A = o3.WEAPONS
PANEL_CANDIDATES = ("B1-look3", "B1-ap0.6", "B1-ap0.8")        # tie order: less hardware first
AUROC_MIN, FA_LIMIT, SENS_MIN, LEAK_LIMIT, SENS_TARGET = 0.90, 0.20, 0.85, 0.60, 0.90
EFFECT_MIN = 0.03
CHUNK = 100                                 # draws per checkpoint block
# ---- choices where the plan is silent (reported) ----------------------------------------------
SKIN_REF_X, SKIN_REF_Y = 0.08, (0.05, 0.55)  # noise reference: median |image| over this central-torso box (see ref_level)
SEED_ROOT = 2028
FUSION_STAGES = ((0,), (0, 1), (0, 1, 2))

REAL = dict(cache=Path("cache/physics_study4"), out=Path("results/physics/study4"), log=Path("results/logs/physics_study4.log"))
STUDY3_DIR = Path("results/physics/study3")
_LOG = {"path": None}


def paths_for(root):
    if root is None:
        return dict(REAL)
    root = Path(root)
    return dict(cache=root / "cache", out=root / "results", log=root / "log.txt")


def log(msg, quiet=False):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG["path"] is not None:
        _LOG["path"].parent.mkdir(parents=True, exist_ok=True)
        with open(_LOG["path"], "a") as f:
            f.write(line + "\n")


def check_disk(path, where=""):
    Path(path).mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free / 1e9
    if free < MIN_FREE_GB:
        raise SystemExit(f"ABORT: only {free:.1f} GB free (< {MIN_FREE_GB:.0f} GB) {where}")
    return free


def jdump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    tmp.rename(path)


# ======================================================================================================
# Configs, noise, seeds
# ======================================================================================================
def b_cfg(D, R):
    """C1 78 GHz / 4 GHz / 16 freq, effective D x D aperture, 1.2 x 1.2 m region, pixel pitch = resolution / 2 (spike 3.1)."""
    res = m.C / F_C * R / (2 * D)
    n = int(math.ceil(REGION_HALF * 2 / (res / 2) - 1e-9))
    return m.make_config(f"S4-D{D:g}@{R:g}m", F_C, BW, R, ("sparse", D, D), n_freq=N_FREQ, scene_half=REGION_HALF,
                         image_half=REGION_HALF, n_pix=n)


def b_snr(D, R):
    """Study-1 C1 link budget (AWR2243-class, 15 dBi, 64 Rx, 100 ms) at this look's range and aperture."""
    return image_snr_db(f"C1_78G_D{D:g}", R)


def seed_for(part, ci, i, split):
    return int(np.random.SeedSequence([SEED_ROOT, part, ci, i, 0 if split == "train" else 1]).generate_state(1)[0])


def modes_for(ci, split, n):
    """Carry mode per draw: a seeded permutation of [0, 1, 2, 0, 1, 2, ...] -> uniform, independent of class, balanced per class and split."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED_ROOT, 4, ci, 0 if split == "train" else 1, 7]))
    return rng.permutation(np.arange(n) % 3)


def noise_pool_metal(cfg, n, seed):
    rng = np.random.default_rng(seed)
    shape = (len(cfg["freqs"]), len(cfg["elements"]))
    return [pm.backproject_metal(((rng.normal(size=shape) + 1j * rng.normal(size=shape)) / math.sqrt(2)).astype(np.complex64), cfg)
            for _ in range(n)]


def set_kernel(module):
    global pm
    pm = module


def kernel_name():
    if pm.__name__.endswith("physics_cuda_exact"):
        return "cuda_exact"
    return "exact" if pm.__name__.endswith("physics_metal_exact") else "spike"


def check_kernel_resume(part):
    """Refuse to mix kernels inside one study: an existing checkpoint must come from the kernel now selected."""
    k = str(np.load(part)["kernel"])
    if k != kernel_name():
        raise SystemExit(f"ABORT: {part.name} was simulated with the '{k}' kernel, this run uses '{kernel_name()}'")


def sim_scene(scene, cfg):
    t0 = time.perf_counter()
    data = pm.forward_metal(scene, cfg)
    t1 = time.perf_counter()
    img = pm.backproject_metal(data, cfg)
    return img, t1 - t0, time.perf_counter() - t1


# ---- image conversion --------------------------------------------------------------------------------
_W = {}


def _wmat(n, n_out):
    if (n, n_out) not in _W:
        t = np.linspace(0, n - 1, n_out)
        i0 = np.minimum(np.floor(t).astype(int), n - 1); i1 = np.minimum(i0 + 1, n - 1); w = t - i0
        W = np.zeros((n_out, n)); W[np.arange(n_out), i0] += 1 - w; W[np.arange(n_out), i1] += w
        _W[(n, n_out)] = W
    return _W[(n, n_out)]


def resample(mag, n_out=N_OUT):
    W = _wmat(mag.shape[0], n_out)
    return W @ mag @ W.T


def to_log(mag):
    """log10 magnitude minus its median (float16) and that median (float32): study 2's logmag, stored compactly."""
    L = np.log10(np.abs(mag) + 1e-30)
    med = float(np.median(L))
    return (L - med).astype(np.float16), np.float32(med)


def raster_mask(pts_xy, dil_m, n=N_OUT, half=REGION_HALF):
    """Footprint points -> pixels on the n x n region grid, dilated by dil_m (disk). Axis 0 = x, axis 1 = y (image_plane order)."""
    mask = np.zeros((n, n), bool)
    if len(pts_xy) == 0:
        return mask
    pitch = 2 * half / (n - 1)
    ix, iy = np.rint((pts_xy[:, 0] + half) / pitch).astype(int), np.rint((pts_xy[:, 1] + half) / pitch).astype(int)
    ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    base = np.zeros((n, n), bool); base[ix[ok], iy[ok]] = True
    r = int(math.ceil(dil_m / pitch))
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if (di * pitch) ** 2 + (dj * pitch) ** 2 <= dil_m ** 2 + 1e-12:
                mask[max(0, di):n + min(0, di), max(0, dj):n + min(0, dj)] |= base[max(0, -di):n - max(0, di), max(0, -dj):n - max(0, dj)]
    return mask


def ref_level(img0, cfg):
    """Noise-scale reference. Studies 1-3 used the median |image| because the image was all skin. Here the 1.2 m region is
    about half background, so the whole-image median is not a skin level: the median over a fixed central-torso box
    (|x| <= 0.08 m, 0.05 <= y <= 0.55 m, inside the torso for every draw) is used instead. Returns (box median, whole-image median)."""
    g = cfg["grid"]
    ix, iy = np.flatnonzero(np.abs(g) <= SKIN_REF_X), np.flatnonzero((g >= SKIN_REF_Y[0]) & (g <= SKIN_REF_Y[1]))
    a = np.abs(img0)
    return float(np.median(a[np.ix_(ix, iy)])), float(np.median(a))


# ======================================================================================================
# Part B simulation
# ======================================================================================================
class BCtx:
    def __init__(self):
        self.cfg = [[b_cfg(D, R) for R in RANGES] for D in APERTURES]
        self.snr = [[b_snr(D, R) for R in RANGES] for D in APERTURES]
        self.pool = [[None] * len(RANGES) for _ in APERTURES]
        self.pool_seconds = {}
        self.ref = None

    def build_refs(self, cache=None):
        """Class-independent noise reference per (aperture, range), PREREGISTRATION_STUDY4_ADDENDUM_1 item 2: the median, over
        N_REF seeded body-only scenes (own seeds, yaw drawn as in Part B), of the central-torso-box median |image|. Thermal noise
        does not depend on what the person carries, so every draw of a configuration gets the same absolute noise level.
        Persisted to <cache>/noise_ref.json (with the kernel name) so a resumed run reuses the same values."""
        f = Path(cache) / "noise_ref.json" if cache is not None else None
        if f is not None and f.exists():
            d = json.loads(f.read_text())
            if d["kernel"] != kernel_name():
                raise SystemExit(f"ABORT: {f} was computed with the '{d['kernel']}' kernel, this run uses '{kernel_name()}'")
            self.ref = d["ref"]
            return
        t = time.time()
        self.ref = [[None] * len(RANGES) for _ in APERTURES]
        for ia, D in enumerate(APERTURES):
            for il, R in enumerate(RANGES):
                vals = []
                for k in range(N_REF):
                    ss = np.random.SeedSequence([SEED_ROOT, 9, k]).spawn(2)
                    body_seed = int(ss[0].generate_state(1)[0])
                    yaw = np.random.default_rng(ss[1]).uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
                    scene, _ = geo.make_scene_b("none", self.cfg[ia][il], body_seed, 0, MODES[0], yaw_deg=yaw)
                    img0, _, _ = sim_scene(scene, self.cfg[ia][il])
                    vals.append(ref_level(img0, self.cfg[ia][il])[0])
                self.ref[ia][il] = float(np.median(vals))
                log(f"noise reference D={D:g} R={R:g}: median torso-box |image| over {N_REF} body-only scenes = {self.ref[ia][il]:.4g} "
                    f"(spread {np.min(vals):.3g}-{np.max(vals):.3g})")
        if f is not None:
            jdump({"kernel": kernel_name(), "n_ref": N_REF, "ref": self.ref, "seconds": time.time() - t}, f)

    def build_pools(self):
        for ia, D in enumerate(APERTURES):
            for il, R in enumerate(RANGES):
                if self.pool[ia][il] is None:
                    t = time.time()
                    self.pool[ia][il] = noise_pool_metal(self.cfg[ia][il], POOL_N, 4000 + 10 * ia + il)
                    self.pool_seconds[f"D{D:g}@{R:g}"] = time.time() - t
                    log(f"noise pool D={D:g} R={R:g}: {POOL_N} images of {self.cfg[ia][il]['n_pix']}^2 px, "
                        f"{len(self.cfg[ia][il]['elements'])} elements, snr {self.snr[ia][il]:.2f} dB, {time.time() - t:.0f}s")


def simulate_b_draw(kind, mode, seed, ctx, with_empty):
    """One draw: 2 apertures x 3 looks. Returns dict of arrays (leading axes aperture, look)."""
    ss = np.random.SeedSequence(seed).spawn(4)
    body_seed, obj_seed, noise_seed, yaw_seed = (int(x.generate_state(1)[0]) for x in ss)
    ry = np.random.default_rng(yaw_seed)
    yaw = ry.uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
    jit = ry.uniform(-geo.YAW_LOOK_DEG, geo.YAW_LOOK_DEG, len(RANGES))
    perm = np.random.default_rng(noise_seed).permutation(POOL_N)
    na, nl = len(APERTURES), len(RANGES)
    if ctx.ref is None:
        ctx.build_refs()
    out = dict(L=np.zeros((na, nl, N_OUT, N_OUT), np.float16), med=np.zeros((na, nl), np.float32),
               timing=np.zeros((na, nl, 4)), nfac=np.zeros((na, nl), np.int32), diag=np.zeros((na, nl, 2)),
               yaw=np.array([yaw + jit[il] for il in range(nl)]))
    if with_empty:
        out.update(Le=np.zeros_like(out["L"]), med_e=np.zeros_like(out["med"]), mask=np.zeros((na, nl, N_OUT, N_OUT), bool))
    for ia, D in enumerate(APERTURES):
        for il, R in enumerate(RANGES):
            cfg = ctx.cfg[ia][il]
            t0 = time.perf_counter()
            scene, meta = geo.make_scene_b(kind, cfg, body_seed, obj_seed, mode, yaw_deg=out["yaw"][il])
            img0, tf, tb = sim_scene(scene, cfg)
            box_med, med_all = ref_level(img0, cfg)                            # per-image values kept as diagnostics only
            ref = ctx.ref[ia][il]                                              # class-independent noise reference (addendum 1)
            unit = ctx.pool[ia][il][perm[il]]
            scale = ref / 10 ** (ctx.snr[ia][il] / 20) / (np.sqrt(np.mean(np.abs(unit) ** 2)) + 1e-30)
            out["L"][ia, il], out["med"][ia, il] = to_log(resample(np.abs(img0 + scale * unit)))
            out["nfac"][ia, il] = len(scene[0]); out["diag"][ia, il] = (box_med, med_all)
            t_obj = time.perf_counter() - t0                                   # object scene incl. host work
            if with_empty:
                if kind != "none":
                    scene_e, _ = geo.make_scene_b(kind, cfg, body_seed, obj_seed, mode, yaw_deg=out["yaw"][il], include_object=False)
                    img_e, tf2, tb2 = sim_scene(scene_e, cfg)
                    tf, tb = tf + tf2, tb + tb2
                    out["Le"][ia, il], out["med_e"][ia, il] = to_log(resample(np.abs(img_e + scale * unit)))
                    dx = m.C / F_C * R / (2 * D)
                    dil = min(dx, 0.3) + 2 * REGION_HALF / (N_OUT - 1)
                    out["mask"][ia, il] = raster_mask(meta["footprint_xy"], dil)
                else:
                    out["Le"][ia, il], out["med_e"][ia, il] = out["L"][ia, il], out["med"][ia, il]
            out["timing"][ia, il] = (tf, tb, t_obj, time.perf_counter() - t0)
    out["coat_db"] = np.float32(meta["coat_db"]); out["range_true"] = np.float32(meta["range_true"])
    return out


def block_list(n_train, n_test):
    return [(s, st, min(st + CHUNK, n)) for s, n in (("train", n_train), ("test", n_test)) for st in range(0, n, CHUNK)]


def b_part(cache, kind, split, st):
    return cache / "parts" / f"B__{kind}__{split}{st:03d}.npz"


def run_part_b(P, n_train, n_test, ctx, classes=CLASSES_B, quiet=False):
    cache = P["cache"]
    check_disk(cache, "before Part B")
    t_all = time.time()
    for ci, kind in enumerate(CLASSES_B):
        if kind not in classes:
            continue
        free = check_disk(cache, f"before class {kind}")
        modes = {s: modes_for(ci, s, n) for s, n in (("train", n_train), ("test", n_test))}
        for split, st, en in block_list(n_train, n_test):
            part = b_part(cache, kind, split, st)
            if part.exists():
                check_kernel_resume(part)
                continue
            part.parent.mkdir(parents=True, exist_ok=True)
            if ctx.pool[0][0] is None:
                ctx.build_pools()
            if ctx.ref is None:
                ctx.build_refs(cache)
            t0 = time.time(); rows = []
            for i in range(st, en):
                rows.append(simulate_b_draw(kind, MODES[modes[split][i]], seed_for(4, ci, i, split), ctx, split == "test"))
                if (i - st + 1) % 25 == 0:
                    log(f"B {kind} {split} {i + 1}/{en} ({time.time() - t0:.0f}s)")
            stack = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
            tmp = part.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, mode=modes[split][st:en], index=np.arange(st, en), split=split, seconds=time.time() - t0,
                                kernel=kernel_name(), **stack)
            tmp.rename(part)
            log(f"B {kind} {split}[{st}:{en}] done in {time.time() - t0:.0f}s (class {ci + 1}/{len(CLASSES_B)}, free disk {free:.0f} GB)")
    log(f"Part B simulation finished in {time.time() - t_all:.0f}s")


def load_b(cache, n_train, n_test):
    """All Part B chunks in class / split / draw order. Test-only arrays (Le, med_e, mask) are aligned with split == 'test'."""
    cols = {k: [] for k in ("L", "med", "mode", "timing", "nfac", "diag", "yaw", "coat_db")}
    tcols = {k: [] for k in ("Le", "med_e", "mask")}
    labels, splits = [], []
    for ci, kind in enumerate(CLASSES_B):
        for split, st, en in block_list(n_train, n_test):
            d = np.load(b_part(cache, kind, split, st))
            for k in cols:
                cols[k].append(d[k])
            if split == "test":
                for k in tcols:
                    tcols[k].append(d[k])
            labels += [ci] * (en - st); splits += [split] * (en - st)
    out = {k: np.concatenate(v) for k, v in {**cols, **tcols}.items()}
    out["labels"], out["splits"] = np.array(labels), np.array(splits)
    return out


def b_complete(cache, n_train, n_test):
    return all(b_part(cache, k, s, st).exists() for k in CLASSES_B for s, st, _ in block_list(n_train, n_test))


# ======================================================================================================
# Part A: panel rule and simulation
# ======================================================================================================
class PanelUnavailable(Exception):
    pass


def resolve_panel(study3_dir=STUDY3_DIR):
    """Prereg rule: of {B1-look3, B1-ap0.6, B1-ap0.8}, the lowest maximum benign false alarm for T1 (study 3's decision learner =
    image_bound); ties go to look3, then 0.6, then 0.8. Read from study 3's JSON files at run time."""
    study3_dir = Path(study3_dir)
    vals, learner = {}, {}
    missing = [c for c in PANEL_CANDIDATES if not (study3_dir / f"{c}.json").exists()]
    if missing:
        raise PanelUnavailable(f"study 3 results missing: {missing}")
    for c in PANEL_CANDIDATES:
        r = json.loads((study3_dir / f"{c}.json").read_text())
        if r.get("smoke"):
            raise PanelUnavailable(f"{c}.json is a smoke result")
        b = r["T1_weapon_vs_nonweapon"]["image_bound"]
        vals[c], learner[c] = float(b["max_benign_false_alarm"]), b["learner"]
    best = PANEL_CANDIDATES[0]
    for c in PANEL_CANDIDATES[1:]:
        if vals[c] < vals[best]:
            best = c
    return {"panel": best, "max_benign_false_alarm_T1": vals, "decision_learner": learner,
            "rule": "lowest max benign FA (T1, image_bound); ties: look3, 0.6, 0.8", "source": str(study3_dir)}


def a_part(cache, cid, kind, split, st):
    return cache / "parts" / f"A__{cid}__{kind}__{split}{st:03d}.npz"


def a_pool(cid, cfg):
    return noise_pool_metal(cfg, POOL_N, 5000 + PANEL_CANDIDATES.index(cid))


def simulate_a_draw(kind, seed, cfg, snr, angles, pool, with_empty, dil):
    """Study 3 Part B machinery (rotated looks about an axis 0.12 m behind the surface, mean of look magnitudes) on Metal."""
    ss = np.random.SeedSequence(seed).spawn(3)
    body_seed, obj_seed, noise_seed = (int(x.generate_state(1)[0]) for x in ss)
    t0 = time.perf_counter()
    scene, meta = geo.make_scene_a(kind, cfg, body_seed, obj_seed)
    scene_e = geo.make_scene_a(kind, cfg, body_seed, obj_seed, include_object=False)[0] if (with_empty and kind != "none") else None
    axis_z = meta["range_true"] + s3.AXIS_BEHIND_SURFACE_M
    looks = [0.0] if angles is None else list(angles)
    idx = [noise_seed % len(pool)] if angles is None else s3.look_noise_indices(noise_seed, len(pool), looks)
    mags, emags, tf, tb = [], [], 0.0, 0.0
    for a_deg, ui in zip(looks, idx):
        a = math.radians(a_deg)
        rot = (lambda sc: sc) if a == 0 else (lambda sc, a=a: s3.rotate_scene(sc, a, axis_z))
        img0, f, b = sim_scene(rot(scene), cfg); tf += f; tb += b
        unit = pool[ui]
        scale = np.median(np.abs(img0)) / 10 ** (snr / 20) / (np.sqrt(np.mean(np.abs(unit) ** 2)) + 1e-30)
        mags.append(np.abs(img0 + scale * unit))
        if scene_e is not None:
            img_e, f, b = sim_scene(rot(scene_e), cfg); tf += f; tb += b
            emags.append(np.abs(img_e + scale * unit))
    L, med = to_log(np.mean(mags, axis=0))
    if scene_e is not None:
        Le, med_e = to_log(np.mean(emags, axis=0))
        mask = footprint_mask(meta, cfg, dil) if angles is None else s3.rotated_footprint_mask(meta, cfg, dil, [math.radians(a) for a in looks], axis_z)
    else:
        Le, med_e, mask = L, med, np.zeros(L.shape, bool)
    return dict(L=L, med=med, Le=Le, med_e=med_e, mask=mask, timing=np.array([tf, tb, time.perf_counter() - t0]),
                nfac=np.int32(len(scene[0])))


def run_part_a(P, cid, n_train, n_test, quiet=False):
    cache = P["cache"]
    check_disk(cache, "before Part A")
    cfg, snr, angles = s3.b_config(cid)
    dx, dy, _ = m.resolution_cell(cfg["f_c"], cfg["range"], *cfg["aperture_m"], cfg["bandwidth"])
    dil = min(max(dx, dy), 0.3) + (cfg["grid"][1] - cfg["grid"][0])
    pool, t_all = None, time.time()
    for ci, kind in enumerate(CLASSES_A):
        free = check_disk(cache, f"before class {kind}")
        for split, st, en in block_list(n_train, n_test):
            part = a_part(cache, cid, kind, split, st)
            if part.exists():
                check_kernel_resume(part)
                continue
            part.parent.mkdir(parents=True, exist_ok=True)
            if pool is None:
                t = time.time(); pool = a_pool(cid, cfg)
                log(f"A {cid}: {len(cfg['elements'])} elements, aperture {cfg['aperture_m']}, snr {snr:.2f} dB, looks {angles}, pool {time.time() - t:.0f}s")
            t0 = time.time(); rows = []
            for i in range(st, en):
                rows.append(simulate_a_draw(kind, seed_for(5, ci, i, split), cfg, snr, angles, pool, split == "test", dil))
            stack = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
            tmp = part.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, index=np.arange(st, en), split=split, seconds=time.time() - t0, kernel=kernel_name(), **stack)
            tmp.rename(part)
            log(f"A {cid} {kind} {split}[{st}:{en}] done in {time.time() - t0:.0f}s (class {ci + 1}/{len(CLASSES_A)}, free disk {free:.0f} GB)")
    log(f"Part A {cid} simulation finished in {time.time() - t_all:.0f}s")


def a_complete(cache, cid, n_train, n_test):
    return all(a_part(cache, cid, k, s, st).exists() for k in CLASSES_A for s, st, _ in block_list(n_train, n_test))


def load_a(cache, cid, n_train, n_test):
    cols = {k: [] for k in ("L", "med", "timing", "nfac")}
    tcols = {k: [] for k in ("Le", "med_e", "mask")}
    labels, splits = [], []
    for ci, kind in enumerate(CLASSES_A):
        for split, st, en in block_list(n_train, n_test):
            d = np.load(a_part(cache, cid, kind, split, st))
            for k in cols:
                cols[k].append(d[k])
            if split == "test":
                for k in tcols:
                    tcols[k].append(d[k])
            labels += [ci] * (en - st); splits += [split] * (en - st)
    out = {k: np.concatenate(v) for k, v in {**cols, **tcols}.items()}
    out["labels"], out["splits"] = np.array(labels), np.array(splits)
    return out


# ======================================================================================================
# Learners (study 2's L1 and L2; logit-returning twins so fused scores do not saturate)
# ======================================================================================================
def val_start(n_train):
    """First validation index inside each class's training draws: 240 of 300 (study 3); the last fifth for other counts."""
    return VAL_START if n_train == N_TRAIN else max(1, n_train - max(1, n_train // 5))


def split_roles(labels, splits, n_train):
    roles = np.empty(len(labels), dtype=object)
    vs = val_start(n_train)
    for c in np.unique(labels):
        tr = np.flatnonzero((labels == c) & (splits == "train"))
        roles[tr] = np.where(np.arange(len(tr)) >= vs, "val", "fit")
    roles[splits == "test"] = "test"
    return roles


def features_chunked(L, chunk=256):
    return np.concatenate([features(L[i:i + chunk]) for i in range(0, len(L), chunk)])


def fit_logreg_logit(X, y, l2=1e-2, iters=3000, lr=0.2):
    """physics_evaluate.fit_logreg returning the logit (identical training)."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A = (X - mu) / sd
    w = np.zeros(A.shape[1]); b = 0.0
    pw = (y == 0).sum() / max((y == 1).sum(), 1)
    sw = np.where(y == 1, pw, 1.0); sw /= sw.mean()
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A @ w + b)))
        g = sw * (p - y)
        w -= lr * (A.T @ g / len(A) + l2 * w); b -= lr * g.mean()
    return lambda Z: np.clip(((Z - mu) / sd) @ w + b, -50, 50)


CNN_SEEDS = (2026, 2027, 2028)                # L2 = mean over these seeds (PREREGISTRATION_STUDY4_ADDENDUM_2)


def ensemble(fit_fn, Ltr, ytr, seeds=CNN_SEEDS):
    """Fit fit_fn once per seed; the returned predictor averages the members' outputs (logits for fit_cnn_logit,
    probabilities for physics_evaluate.fit_cnn)."""
    members = [fit_fn(Ltr, ytr, seed=sd) for sd in seeds]
    return lambda L: np.mean([f(L) for f in members], axis=0)


def fit_cnn_logit(Ltr, ytr, seed=2026, epochs=30):
    """physics_evaluate.fit_cnn (same architecture, split, augmentation, optimiser, epoch selection by validation AUROC of the
    sigmoid output) returning the pre-sigmoid logit."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Ltr)); nv = len(idx) // 5
    va, tr = idx[:nv], idx[nv:]
    nn = torch.nn
    net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))
    X = torch.tensor(np.clip(Ltr, -2, 4)[:, None]); Y = torch.tensor(ytr, dtype=torch.float32)
    pw = torch.tensor(float((ytr[tr] == 0).sum() / max((ytr[tr] == 1).sum(), 1)))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    best = (-1, None)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]; xb = X[b].clone()
            if torch.rand(1, generator=g) < 0.5: xb = xb.flip(3)
            if torch.rand(1, generator=g) < 0.5: xb = xb.flip(2)
            loss = lossf(net(xb).squeeze(1), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = auroc(torch.sigmoid(net(X[va])).squeeze(1).numpy(), ytr[va])
        if v > best[0]:
            best = (v, {k: t.clone() for k, t in net.state_dict().items()})
    net.load_state_dict(best[1]); net.eval()

    def predict(L):
        with torch.no_grad():
            return net(torch.tensor(np.clip(L, -2, 4)[:, None])).squeeze(1).numpy().astype(np.float64)
    return predict


def masked_log(L, med, Le, med_e, mask):
    """Leakage control (study 2/3): object footprint (+ dilation) replaced by the matched object-free image, in magnitude, then logmag."""
    raw = np.where(mask, Le.astype(np.float32) + med_e[:, None, None], L.astype(np.float32) + med[:, None, None])
    return (raw - np.median(raw, axis=(1, 2), keepdims=True)).astype(np.float32)


# ======================================================================================================
# Part B evaluation
# ======================================================================================================
def mode_breakdown(s_te, thr, yte, nte, mte):
    out = {}
    for mi, mn in enumerate(MODES):
        sel = mte == mi
        ys, ss, ns = yte[sel], s_te[sel], nte[sel]
        out[mn] = {"n": int(sel.sum()), "auroc": auroc(ss, ys) if 0 < ys.sum() < len(ys) else None,
                   "sensitivity": float((ss[ys == 1] >= thr).mean()) if (ys == 1).any() else None,
                   "false_alarm_by_class": {c: float((ss[ns == c] >= thr).mean()) for c in np.unique(ns[ys == 0])}}
    return out


def detectable(r):
    return bool(r["auroc"] >= AUROC_MIN and r["max_benign_false_alarm"] <= FA_LIMIT
                and r["test_sensitivity_at_val_threshold"] >= SENS_MIN and r["leakage_masked_auroc"] < LEAK_LIMIT)


def stage_result(sv, st, sm, yv, yte, nte, mte, rifle_pairs):
    r = s3._learner_result(sv, st, sm, yv, yte, nte)
    r.pop("screening_ready", None)
    r["detectable"] = detectable(r)
    r["band"] = decision(r["auroc"], r["leakage_masked_auroc"])
    r["by_mode"] = mode_breakdown(st, r["val_threshold"], yte, nte, mte)
    if rifle_pairs:
        r["pairwise_auroc_rifle_vs"] = {c: auroc(np.r_[st[nte == "rifle"], st[nte == c]], np.r_[np.ones((nte == "rifle").sum()), np.zeros((nte == c).sum())])
                                        for c in ("umbrella", "crutch", "tripod")}
    return r


def tile_dataset(d, reps):
    """Smoke only: repeat every class's train rows and test rows `reps` times (so the learners have enough samples to run).
    Test-only arrays (Le, med_e, mask) follow the test rows. Returns (new dict, n_train, n_test)."""
    lab, sp = d["labels"], d["splits"]
    test_rank = np.cumsum(sp == "test") - 1
    rows = []
    for c in np.unique(lab):
        rows += [np.tile(np.flatnonzero((lab == c) & (sp == s_)), reps) for s_ in ("train", "test")]
    rows = np.concatenate(rows)
    new_te = rows[sp[rows] == "test"]
    out = {k: v[rows] for k, v in d.items() if k not in ("Le", "med_e", "mask")}
    out.update({k: d[k][test_rank[new_te]] for k in ("Le", "med_e", "mask")})
    return out


def evaluate_part_b(P, n_train, n_test, d=None):
    cache, out_dir = P["cache"], P["out"]
    t_all = time.time()
    d = load_b(cache, n_train, n_test) if d is None else d
    names = np.array(CLASSES_B)[d["labels"]]
    roles = split_roles(d["labels"], d["splits"], n_train)
    tests = {"T1": (lambda c: c in LONG_GUNS), "T0": (lambda c: c != "none")}
    te_rows = np.flatnonzero(d["splits"] == "test")
    modes_all = d["mode"]
    cd = Path(out_dir) / "eval_cache"; cd.mkdir(parents=True, exist_ok=True)
    scores = {}
    for ia, D in enumerate(APERTURES):
        for il, R in enumerate(RANGES):
            L = d["L"][:, ia, il].astype(np.float32)
            F = features_chunked(L)
            Lm_te = masked_log(L[te_rows], d["med"][te_rows, ia, il], d["Le"][:, ia, il], d["med_e"][:, ia, il], d["mask"][:, ia, il])
            Fm_te = features_chunked(Lm_te)
            for task, pos in tests.items():
                key = cd / f"scores_B_D{D:g}_R{R:g}_{task}_ens{len(CNN_SEEDS)}.npz"
                use = np.ones(len(names), bool)
                y = np.array([pos(c) for c in names]).astype(int)
                fit, val, te = use & (roles == "fit"), use & (roles == "val"), use & (roles == "test")
                if key.exists():
                    z = np.load(key)
                    scores[(ia, il, task)] = {k: (z[f"{k}_val"], z[f"{k}_te"], z[f"{k}_tem"]) for k in ("image_L1", "image_L2")}
                    continue
                t0 = time.time()
                lr = fit_logreg_logit(F[fit], y[fit]); cnn = ensemble(fit_cnn_logit, L[fit], y[fit])
                sc = {"image_L1": (lr(F[val]), lr(F[te]), lr(Fm_te)), "image_L2": (cnn(L[val]), cnn(L[te]), cnn(Lm_te))}
                np.savez(key, **{f"{k}_{n}": v for k, t in sc.items() for n, v in zip(("val", "te", "tem"), t)})
                scores[(ia, il, task)] = sc
                log(f"eval B D={D:g} R={R:g} {task}: learners fitted ({time.time() - t0:.0f}s)")
    res = {"meta": {"n_train": n_train, "n_test": n_test, "validation_train_indices": [val_start(n_train), n_train - 1],
                    "apertures_m": list(APERTURES), "ranges_m": list(RANGES), "classes": list(CLASSES_B), "modes": list(MODES),
                    "learner_rule": "chosen per (aperture, range, task) by validation AUROC; ties to L1",
                    "L2": f"mean of {len(CNN_SEEDS)} CNN seeds {list(CNN_SEEDS)} (addendum 2)",
                    "fusion": "mean of the chosen learners' per-look logits over {25}, {25,15}, {25,15,8}",
                    "seconds": time.time() - t_all}}
    val_m, te_m = roles == "val", roles == "test"
    for ia, D in enumerate(APERTURES):
        ares = {"single_look": {}, "cumulative": {}}
        yT = {t: np.array([p(c) for c in names]).astype(int) for t, p in tests.items()}
        for task in tests:
            yv, yte, nte, mte = yT[task][val_m], yT[task][te_m], names[te_m], modes_all[te_rows]
            chosen = {}
            for il, R in enumerate(RANGES):
                sc = scores[(ia, il, task)]
                va1, va2 = auroc(sc["image_L1"][0], yv), auroc(sc["image_L2"][0], yv)
                lrn = "image_L2" if va2 > va1 else "image_L1"
                chosen[il] = sc[lrn]
                r = stage_result(*sc[lrn], yv, yte, nte, mte, task == "T1")
                r.update(learner=lrn, val_auroc_L1=va1, val_auroc_L2=va2)
                ares["single_look"].setdefault(f"{R:g}", {})[task] = r
            for stage in FUSION_STAGES:
                fused = tuple(np.mean([chosen[il][j] for il in stage], axis=0) for j in range(3))
                r = stage_result(*fused, yv, yte, nte, mte, task == "T1")
                ares["cumulative"].setdefault("+".join(f"{RANGES[il]:g}" for il in stage), {})[task] = r
        ares["answer"] = answers(ares)
        res[f"aperture_{D:g}"] = ares
    a1, a2 = res["aperture_1"], res["aperture_2"]
    eff = {}
    for kind in ("single_look", "cumulative"):
        for st in a1[kind]:
            r1, r2 = a1[kind][st]["T1"], a2[kind][st]["T1"]
            dA, dF = r2["auroc"] - r1["auroc"], r2["max_benign_false_alarm"] - r1["max_benign_false_alarm"]
            eff[f"{kind}:{st}"] = {"d_auroc_2m_minus_1m": dA, "d_max_FA_2m_minus_1m": dF,
                                   "auroc_interpreted": abs(dA) >= EFFECT_MIN, "max_FA_interpreted": abs(dF) >= EFFECT_MIN}
    res["aperture_effect"] = eff
    jdump(res, Path(out_dir) / "partB.json")
    return res


def answers(ares):
    """Farthest detectable stage per kind (stages listed far to near), weakest link there, plus the same table for every stage."""
    out = {}
    for kind in ("single_look", "cumulative"):
        det = [st for st, v in ares[kind].items() if v["T1"]["detectable"]]
        far = det[0] if det else None
        wl = None
        if far is not None:
            fa = ares[kind][far]["T1"]["false_alarm_by_class"]
            wl = {"class": max(fa, key=fa.get), "false_alarm": max(fa.values()), "stage": far}
        last = list(ares[kind])[-1]
        fa = ares[kind][last]["T1"]["false_alarm_by_class"]
        out[kind] = {"farthest_detectable_stage": far if far is not None else "not detectable by 8 m",
                     "detectable_stages": det, "weakest_link_at_farthest_detectable": wl,
                     "descriptive_max_FA_class_at_last_stage": {"stage": last, "class": max(fa, key=fa.get), "false_alarm": max(fa.values())}}
    return out


# ======================================================================================================
# Part A evaluation (study 3 Part B machinery with the study-4 class list)
# ======================================================================================================
def evaluate_images_a(d, n_train):
    names = np.array(CLASSES_A)[d["labels"]]
    roles = split_roles(d["labels"], d["splits"], n_train)
    te_rows = np.flatnonzero(d["splits"] == "test")
    L = d["L"].astype(np.float32)
    Lm = masked_log(L[te_rows], d["med"][te_rows], d["Le"], d["med_e"], d["mask"])
    F, Fm = features_chunked(L), features_chunked(Lm)
    out = {}
    for task, (pos, incl) in s3.TASKS.items():
        use = np.array([incl(c) for c in names])
        y = np.array([pos(c) for c in names]).astype(int)
        fit, val, te = use & (roles == "fit"), use & (roles == "val"), use & (roles == "test")
        keep_te = use[te_rows]                                  # rows of the test-only arrays that belong to this task
        lr = fit_logreg(F[fit], y[fit]); cnn = ensemble(fit_cnn, L[fit], y[fit])
        res = {"n_fit": int(fit.sum()), "n_val": int(val.sum()), "n_test": int(te.sum())}
        scores = {"image_L1": (lr(F[val]), lr(F[te]), lr(Fm[keep_te])), "image_L2": (cnn(L[val]), cnn(L[te]), cnn(Lm[keep_te]))}
        for k, (sv, st, sm) in scores.items():
            res[k] = s3._learner_result(sv, st, sm, y[val], y[te], names[te])
        best = max(("image_L1", "image_L2"), key=lambda k: res[k]["val_auroc"])
        r = res[best]
        res["image_bound"] = {"learner": best, **{k: r[k] for k in ("auroc", "ci95", "leakage_masked_auroc", "val_auroc", "test_sensitivity_at_val_threshold",
                                                                      "false_alarm_by_class", "mean_benign_false_alarm", "max_benign_false_alarm", "screening_ready")},
                              "decision": decision(r["auroc"], r["leakage_masked_auroc"])}
        out[task] = res
    return out


def evaluate_part_a(P, cid, n_train, n_test, panel_info=None, d=None):
    d = load_a(P["cache"], cid, n_train, n_test) if d is None else d
    res = evaluate_images_a(d, n_train)
    cfg, snr, angles = s3.b_config(cid)
    t1 = res["T1_weapon_vs_nonweapon"]["image_bound"]
    out = {"config": cid, "snr_db": snr, "aperture_m": list(cfg["aperture_m"]), "looks_deg": list(angles) if angles else [0.0],
           "classes": list(CLASSES_A), "n_train_per_class": n_train, "validation_train_indices": [val_start(n_train), n_train - 1],
           "panel_selection": panel_info, "screening_ready": t1["screening_ready"],
           "false_alarm_by_class": t1["false_alarm_by_class"], "max_benign_false_alarm": t1["max_benign_false_alarm"], **res}
    jdump(out, Path(P["out"]) / f"partA_{cid}.json")
    return out


# ======================================================================================================
# Gates
# ======================================================================================================
def rel_err(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b))


def gate0a_scenes(study3_dir):
    """40 scenes: Part B (6 aperture x range configs x 5 scenes = 30) + Part A panel scenes (10)."""
    ctx = BCtx()
    kinds = ["rifle", "umbrella", "laptop", "shotgun", "water_bottle"]
    sc = []
    for ia, D in enumerate(APERTURES):
        for il, R in enumerate(RANGES):
            for j, k in enumerate(kinds):
                cfg = ctx.cfg[ia][il]
                s, _ = geo.make_scene_b(k, cfg, 9000 + j, 9100 + j, MODES[j % 3], yaw_deg=-15 + 7.5 * j)
                sc.append((f"B {k} {MODES[j % 3]} D={D:g} R={R:g}", s, cfg))
    try:
        info = resolve_panel(study3_dir)
        panels = [(info["panel"], 10)]
    except PanelUnavailable as e:
        info = {"panel": None, "note": f"panel not yet decided ({e}); all three candidates used"}
        panels = [("B1-look3", 4), ("B1-ap0.6", 3), ("B1-ap0.8", 3)]
    j = 0
    for cid, cnt in panels:
        cfg = s3.b_config(cid)[0]
        for _ in range(cnt):
            k = CLASSES_A[j % len(CLASSES_A)]
            s, _m = geo.make_scene_a(k, cfg, 9200 + j, 9300 + j)
            sc.append((f"A {k} {cid}", s, cfg)); j += 1
    return sc, info


def gate0a(P, study3_dir, n_elem=192, n_pix_side=12):
    """Metal vs float64 CPU reference vs torch-MPS: relative L2 errors on 40 scenes. Forward is evaluated on a random subset of
    elements; back-projection (full element set, Metal-forward data as common input) on a random 12 x 12 subset of pixels, because the
    float64 reference over every pixel of the largest configs would take hours. Same subsets for all three implementations."""
    scenes, info = gate0a_scenes(study3_dir)
    rng = np.random.default_rng(4041)
    rows = []
    for si, (label, scene, cfg) in enumerate(scenes):
        t0 = time.time()
        E = cfg["elements"]
        sub = np.sort(rng.choice(len(E), min(n_elem, len(E)), replace=False))
        cfg_e = dict(cfg); cfg_e["elements"] = E[sub]
        ref_f = m.forward(scene, cfg_e)
        e_fm, e_fg = rel_err(pm.forward_metal(scene, cfg_e), ref_f), rel_err(m.forward_gpu(scene, cfg_e), ref_f)
        data = pm.forward_metal(scene, cfg)
        pix_all = m.image_plane(cfg)
        pix = pix_all[np.sort(rng.choice(len(pix_all), n_pix_side ** 2, replace=False))]
        cfg_p = dict(cfg); cfg_p["n_pix"] = n_pix_side
        ref_b = m.backproject(data, cfg_p, pix=pix, chunk=32)
        e_bm, e_bg = rel_err(pm.backproject_metal(data, cfg_p, pix=pix), ref_b), rel_err(m.backproject_gpu(data, cfg_p, pix=pix), ref_b)
        rows.append(dict(scene=label, n_facets=len(scene[0]), n_elements=len(E), n_pixels=len(pix_all),
                         fwd_metal=e_fm, fwd_mps=e_fg, bp_metal=e_bm, bp_mps=e_bg))
        log(f"gate0a {si + 1}/{len(scenes)} {label}: fwd metal {e_fm:.2e} mps {e_fg:.2e}; bp metal {e_bm:.2e} mps {e_bg:.2e} ({time.time() - t0:.0f}s)")
    summ = {}
    for k in ("fwd", "bp"):
        a, g = np.array([r[f"{k}_metal"] for r in rows]), np.array([r[f"{k}_mps"] for r in rows])
        summ[k] = {"metal_max": float(a.max()), "metal_median": float(np.median(a)), "metal_mean": float(a.mean()),
                   "mps_max": float(g.max()), "mps_mean": float(g.mean()),
                   "n_scenes_metal_gt_2x_mps": int((a > 2 * g).sum()),
                   "pass_abs_5e-3": bool(a.max() <= 5e-3), "pass_vs_mps_2x_on_mean": bool(a.mean() <= 2 * g.mean())}
        summ[k]["pass"] = summ[k]["pass_abs_5e-3"] and summ[k]["pass_vs_mps_2x_on_mean"]
    out = {"n_scenes": len(rows), "panel": info, "rule": "every scene: Metal rel-L2 <= 5e-3; mean over scenes of Metal <= 2 x mean of torch-MPS (per-scene exceedances also listed)",
           "method": f"forward on {n_elem} random elements vs float64 numpy m.forward; back-projection on {n_pix_side}^2 random pixels, all elements, "
                     "Metal-forward data as common input, vs float64 numpy m.backproject",
           "summary": summ, "gate0a_pass": bool(summ["fwd"]["pass"] and summ["bp"]["pass"]), "scenes": rows}
    out["kernel"] = "exact" if pm.__name__.endswith("physics_metal_exact") else "spike (tools/physics_metal.py)"
    jdump(out, Path(P["out"]) / ("gate0a_exact.json" if out["kernel"] == "exact" else "gate0a.json"))
    log(f"gate0a: forward max {summ['fwd']['metal_max']:.2e} (mps max {summ['fwd']['mps_max']:.2e}), back-projection max "
        f"{summ['bp']['metal_max']:.2e} (mps max {summ['bp']['mps_max']:.2e}); PASS = {out['gate0a_pass']}")
    return out


def gate0b(P, n_train, n_test, quiet=False):
    """Re-simulate study 3's B1-ref (0.4 m aperture, 1 m, single look; study 2's seeds, objects, SNR, pool seed) with Metal and
    evaluate T1 with study 3's evaluate_images; compare with the stored B1-ref.json."""
    cfg, snr = config("B1", 1.0), image_snr_db("B1", 1.0)
    parts = Path(P["cache"]) / "gate0b"; parts.mkdir(parents=True, exist_ok=True)
    check_disk(P["cache"], "before gate0b")
    dx, dy, _ = m.resolution_cell(cfg["f_c"], cfg["range"], *cfg["aperture_m"], cfg["bandwidth"])
    dil = min(max(dx, dy), 0.3) + (cfg["grid"][1] - cfg["grid"][0])
    pool, t_all = None, time.time()
    for ci, kind in enumerate(o3.CLASSES2):
        part = parts / f"{kind}.npz"
        if part.exists():
            check_kernel_resume(part)
            continue
        if pool is None:
            pool = noise_pool_metal(cfg, 64, 100 + s3.B_RUN_INDEX)                  # study 2's pool seed rule for B1@1m
        t0 = time.time(); imgs, emps, masks, splits = [], [], [], []
        for split, n in (("train", n_train), ("test", n_test)):
            for i in range(n):
                seed = s2.seed_for(s3.B_RUN_INDEX, ci, i, split)
                ss = np.random.SeedSequence(seed).spawn(3)
                body_seed, obj_seed, noise_seed = (int(x.generate_state(1)[0]) for x in ss)
                scene, meta = o3.make_scene3d(kind, cfg, body_seed, obj_seed, obj_offset=s3.B_OBJ_OFFSET)
                img0, _, _ = sim_scene(scene, cfg)
                unit = pool[noise_seed % len(pool)]
                scale = np.median(np.abs(img0)) / 10 ** (snr / 20) / (np.sqrt(np.mean(np.abs(unit) ** 2)) + 1e-30)
                img = (img0 + scale * unit).astype(np.complex64)
                emp = img
                if split == "test" and kind != "none":
                    sc_e, _ = o3.make_scene3d(kind, cfg, body_seed, obj_seed, include_object=False, obj_offset=s3.B_OBJ_OFFSET)
                    emp = (sim_scene(sc_e, cfg)[0] + scale * unit).astype(np.complex64)
                imgs.append(img); emps.append(emp); masks.append(footprint_mask(meta, cfg, dil)); splits.append(split)
        tmp = parts / f"{kind}.tmp.npz"
        np.savez_compressed(tmp, images=np.stack(imgs), matched_empty=np.stack(emps), masks=np.stack(masks), splits=np.array(splits),
                            labels=np.full(len(imgs), ci), seconds=time.time() - t0, kernel=kernel_name())
        tmp.rename(part)
        log(f"gate0b {kind} done in {time.time() - t0:.0f}s")
    Q = [np.load(parts / f"{k}.npz") for k in o3.CLASSES2]
    cat = lambda key: np.concatenate([q[key] for q in Q])
    log("gate0b: evaluating T1/T2/T3 with study 3's evaluate_images")
    res = s3.evaluate_images(cat("images"), cat("matched_empty"), cat("masks"), cat("labels"), cat("splits"), n_train)
    t1 = res["T1_weapon_vs_nonweapon"]["image_bound"]
    out = {"n_train_per_class": n_train, "n_test_per_class": n_test, "seconds": time.time() - t_all, "T1_image_bound_metal": {
        k: t1[k] for k in ("learner", "auroc", "mean_benign_false_alarm", "max_benign_false_alarm", "leakage_masked_auroc")}}
    ref_path = STUDY3_DIR / "B1-ref.json"
    if n_train == N_TRAIN and n_test == N_TEST and ref_path.exists():
        ref = json.loads(ref_path.read_text())["T1_weapon_vs_nonweapon"]["image_bound"]
        dA, dF = t1["auroc"] - ref["auroc"], t1["mean_benign_false_alarm"] - ref["mean_benign_false_alarm"]
        out["T1_image_bound_stored"] = {k: ref[k] for k in ("learner", "auroc", "mean_benign_false_alarm")}
        out.update(d_auroc=dA, d_mean_benign_FA_pp=100 * dF, pass_auroc_within_0p02=bool(abs(dA) <= 0.02),
                   pass_mean_FA_within_5pp=bool(abs(dF) <= 0.05), gate0b_pass=bool(abs(dA) <= 0.02 and abs(dF) <= 0.05))
        log(f"gate0b: Metal AUROC {t1['auroc']:.4f} vs stored {ref['auroc']:.4f} (d {dA:+.4f}); mean benign FA {t1['mean_benign_false_alarm']:.3f} "
            f"vs {ref['mean_benign_false_alarm']:.3f} (d {100 * dF:+.1f} pp); PASS = {out['gate0b_pass']}")
    else:
        out["note"] = "reduced draw count: no comparison with the stored B1-ref.json"
        log("gate0b (reduced draw count): evaluated, metrics not logged" if quiet else f"gate0b reduced run: AUROC {t1['auroc']:.4f}")
    jdump(out, Path(P["out"]) / "gate0b.json")
    return out


# ======================================================================================================
# Smoke (G2): shapes, timing, NaNs. No metric is logged.
# ======================================================================================================
def project_hours(d, ctx, n_train=N_TRAIN, n_test=N_TEST):
    """Part B simulation hours from measured seconds: every draw needs 6 object scenes; test draws of the 7 object classes also need
    6 matched-empty scenes (extra seconds measured on those draws). Noise pools excluded (reported separately)."""
    tm, lab, sp = d["timing"], d["labels"], d["splits"]
    n_draw = len(CLASSES_B) * (n_train + n_test)
    n_empty = (len(CLASSES_B) - 1) * n_test
    ex = (lab != 0) & (sp == "test")
    obj = tm[..., 2].mean(axis=0)                                     # (aperture, look)
    extra = (tm[ex][..., 3] - tm[ex][..., 2]).mean(axis=0)
    per = {f"D{D:g}@R{R:g}": dict(object_scene_s=float(obj[ia, il]), matched_empty_extra_s=float(extra[ia, il]),
                                  hours=float((obj[ia, il] * n_draw + extra[ia, il] * n_empty) / 3600))
           for ia, D in enumerate(APERTURES) for il, R in enumerate(RANGES)}
    return sum(v["hours"] for v in per.values()), per


def smoke(P, study3_dir, n=2):
    log(f"smoke: {n}+{n} draws per class, everything under {P['out'].parent}; no metric is logged")
    ctx = BCtx()
    t0 = time.time(); ctx.build_pools(); t_pool = time.time() - t0
    warm = geo.make_scene_b("rifle", ctx.cfg[0][0], 1, 2, MODES[0])[0]
    for ia in range(len(APERTURES)):                       # shader compile / first-call cost excluded from timings
        sim_scene(warm, ctx.cfg[ia][0])
    t0 = time.time()
    run_part_b(P, n, n, ctx)
    t_b = time.time() - t0
    d = load_b(P["cache"], n, n)
    for k, v in d.items():
        if v.dtype.kind == "f":
            assert np.isfinite(v).all(), f"non-finite values in Part B array {k}"
    assert d["L"].shape == (len(CLASSES_B) * 2 * n, len(APERTURES), len(RANGES), N_OUT, N_OUT) and d["L"].dtype == np.float16
    assert d["mask"].shape[0] == len(CLASSES_B) * n and d["Le"].shape == d["mask"].shape
    reps = 10                                               # dry run of the evaluation code on repeated draws; its metrics are not logged
    evaluate_part_b(P, n * reps, n * reps, d=tile_dataset(d, reps))
    hrs, per = project_hours(d, ctx)
    by_cfg = {f"D{D:g}@R{R:g}": {**per[f"D{D:g}@R{R:g}"], "forward_s": float(d["timing"][:, ia, il, 0].mean()),
                                 "backproject_s": float(d["timing"][:, ia, il, 1].mean()), "scene_facets_mean": float(d["nfac"][:, ia, il].mean()),
                                 "n_pix": ctx.cfg[ia][il]["n_pix"], "n_elements": len(ctx.cfg[ia][il]["elements"]), "snr_db": ctx.snr[ia][il],
                                 "ref_box_median_over_whole_image_median": float(np.mean(d["diag"][:, ia, il, 0] / d["diag"][:, ia, il, 1]))}
              for ia, D in enumerate(APERTURES) for il, R in enumerate(RANGES)}
    rep = {"part_b": {"seconds_total": t_b, "pool_build_seconds": ctx.pool_seconds, "by_aperture_range": by_cfg,
                      "projected_hours_part_b_sim": hrs, "projected_hours_pools": sum(ctx.pool_seconds.values()) / 3600,
                      "projection_basis": "smoke seconds per object scene (incl. host work) x 3200 draws + matched-empty extra x 700 test draws, per (aperture, look)"}}
    # Part A
    try:
        panels = [resolve_panel(study3_dir)["panel"]]
        rep["part_a_panel_resolved"] = panels[0]
    except PanelUnavailable as e:
        panels = list(PANEL_CANDIDATES)
        rep["part_a_panel_resolved"] = f"no ({e}); all three candidates smoke-tested for timing"
    rep["part_a"] = {}
    for cid in panels:
        t0 = time.time()
        run_part_a(P, cid, n, n)
        t_a = time.time() - t0
        da = load_a(P["cache"], cid, n, n)
        for k, v in da.items():
            if v.dtype.kind == "f":
                assert np.isfinite(v).all(), f"non-finite values in Part A array {k}"
        evaluate_part_a(P, cid, n * reps, n * reps, d=tile_dataset(da, reps))
        cfg, snr, angles = s3.b_config(cid)
        n_looks = 1 if angles is None else len(angles)
        lab, sp = da["labels"], da["splits"]
        n_scenes = len(lab) * n_looks + int(((lab != 0) & (sp == "test")).sum()) * n_looks
        rep["part_a"][cid] = {"seconds_total_incl_pool": t_a, "n_elements": len(cfg["elements"]), "looks": n_looks,
                              "mean_seconds_per_scene": float(da["timing"][:, 2].sum() / n_scenes),
                              "projected_hours_part_a_sim": float(da["timing"][:, 2].sum() / n_scenes * n_looks
                                                                   * (len(CLASSES_A) * (N_TRAIN + N_TEST) + (len(CLASSES_A) - 1) * N_TEST) / 3600)}
    jdump(rep, Path(P["out"]) / "smoke_report.json")
    log(f"smoke finished: Part B {t_b:.0f}s, projected Part B simulation {hrs:.1f} h; Part A projected hours "
        + ", ".join(f"{c}: {v['projected_hours_part_a_sim']:.2f}" for c, v in rep["part_a"].items()))
    return rep


# ======================================================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("gate0a", "gate0b", "smoke", "partB", "partA", "evaluate"))
    ap.add_argument("--root", help="write cache/results/log under this directory (required for smoke or reduced draw counts)")
    ap.add_argument("--smoke-draws", type=int, default=2, help="smoke: draws per class and split")
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--n-test", type=int, default=N_TEST)
    ap.add_argument("--study3-dir", default=str(STUDY3_DIR))
    ap.add_argument("--metal", choices=("spike", "exact"), default="exact",
                    help="kernel: 'exact' = tools/physics_metal_exact.py, the study-4 backend (PREREGISTRATION_STUDY4_ADDENDUM_1 item 1); "
                         "'spike' = tools/physics_metal.py, kept only to reproduce gate0a; results are written under a different name for gate0a")
    ap.add_argument("--part", choices=("A", "B", "both"), default="both", help="evaluate only")
    ap.add_argument("--panel", choices=PANEL_CANDIDATES, help="smoke / reduced-count runs only: force a Part A panel instead of the preregistered rule")
    a = ap.parse_args(argv)
    reduced = (a.n_train, a.n_test) != (N_TRAIN, N_TEST) or a.cmd == "smoke"
    if (reduced or a.panel) and a.root is None:
        ap.error("--root is required for smoke, reduced draw counts or --panel (real paths are only written by full runs)")
    if a.panel and not reduced:
        ap.error("--panel is only allowed for smoke / reduced runs; the real panel comes from the preregistered rule")
    if a.metal == "exact":
        set_kernel(pm_exact)
    P = paths_for(a.root)
    _LOG["path"] = P["log"]
    s3dir = Path(a.study3_dir)
    nt, ne = (a.smoke_draws, a.smoke_draws) if a.cmd == "smoke" else (a.n_train, a.n_test)
    log(f"study 4 {a.cmd}: cache {P['cache']}, out {P['out']}, train/test {nt}/{ne}")
    if a.cmd == "smoke":
        smoke(P, s3dir, a.smoke_draws)
    elif a.cmd == "gate0a":
        gate0a(P, s3dir)
    elif a.cmd == "gate0b":
        gate0b(P, a.n_train, a.n_test, quiet=reduced)
    elif a.cmd == "partB":
        ctx = BCtx()
        run_part_b(P, a.n_train, a.n_test, ctx)
        jdump({"configs": {f"D{D:g}@R{R:g}": {"n_pix": ctx.cfg[ia][il]["n_pix"], "n_elements": len(ctx.cfg[ia][il]["elements"]), "snr_db": ctx.snr[ia][il]}
                           for ia, D in enumerate(APERTURES) for il, R in enumerate(RANGES)}, "pool_seconds": ctx.pool_seconds},
              P["out"] / "partB_sim.json")
    elif a.cmd == "partA":
        try:
            info = ({"panel": a.panel, "rule": "forced (reduced run)"} if a.panel else resolve_panel(s3dir))
        except PanelUnavailable as e:
            raise SystemExit(f"ABORT: the Part A panel rule cannot be applied yet: {e}")
        jdump(info, P["out"] / "partA_panel.json")
        log(f"Part A panel: {info['panel']} (max benign FA by candidate: {info.get('max_benign_false_alarm_T1')})")
        run_part_a(P, info["panel"], a.n_train, a.n_test)
    elif a.cmd == "evaluate":
        if a.part in ("B", "both"):
            if not b_complete(P["cache"], a.n_train, a.n_test):
                log("Part B cache incomplete: skipping Part B evaluation")
            else:
                r = evaluate_part_b(P, a.n_train, a.n_test)
                for kind in ("single_look", "cumulative"):
                    log(f"Part B {kind}: {r['aperture_1']['answer'][kind]['farthest_detectable_stage']} (1 m), "
                        f"{r['aperture_2']['answer'][kind]['farthest_detectable_stage']} (2 m)")
        if a.part in ("A", "both"):
            pj = P["out"] / "partA_panel.json"
            if not pj.exists():
                log("no partA_panel.json: Part A not simulated, skipping Part A evaluation")
            else:
                info = json.loads(pj.read_text())
                if not a_complete(P["cache"], info["panel"], a.n_train, a.n_test):
                    log("Part A cache incomplete: skipping Part A evaluation")
                else:
                    r = evaluate_part_a(P, info["panel"], a.n_train, a.n_test, info)
                    log(f"Part A {info['panel']}: screening-ready {r['screening_ready']}; max benign FA {r['max_benign_false_alarm']:.2f}; FA by class {r['false_alarm_by_class']}")


if __name__ == "__main__":
    main()
