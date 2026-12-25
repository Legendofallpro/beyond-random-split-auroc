#!/usr/bin/env python3
"""Desk study 6 driver (physics/PREREGISTRATION_STUDY6.md): can design levers rescue long-gun identification on approach?

  python tools/physics_study6.py smoke --root DIR [--lever ...]        # 2 + 2 draws per class, scratch only, no metric read or logged
  python tools/physics_study6.py run --lever {angle,path,depth,combo,all}     # projection printed first; order angle, path, depth, then combo only if a single lever helped (addendum 1); resumable
  python tools/physics_study6.py evaluate [--lever ...]                # needs the finished caches (and study 4's partB.json for baselines)

Levers (all: 2 m effective aperture, ranges 15 and 8 m, study 4's classes / draws / seeds / noise model / precise Metal kernel):
  angle  three arrays at azimuth 0, +45, -45 deg about the person (scene rotated by the array azimuth), own learners, mean-logit fusion
  path   7 looks, aspect -40..+40 deg (+U(-5,5)), range 15 -> 8 m linear, one shared learner, mean-logit fusion
  depth  frontal array, 9 depth slices dz = -8..+8 cm (step 2 cm); 9-channel CNN, L1 on features of max-over-depth and argmax-depth maps
  combo  angle x depth

Real paths: cache/physics_study6, results/physics/study6, results/logs/physics_study6.log. smoke / reduced draw counts write only under
--root. Study 1-5 caches and results are only read.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

try:
    from . import physics_cuda_exact as pcx
    from . import physics_metal_exact as pmx
    from . import physics_model as m
    from . import physics_study4 as s4
    from . import physics_study4_geometry as geo
    from . import physics_study6_geometry as g6
    from .physics_evaluate import features
    from .uclm_baseline import auroc
except ImportError:
    import physics_cuda_exact as pcx
    import physics_metal_exact as pmx
    import physics_model as m
    import physics_study4 as s4
    import physics_study4_geometry as geo
    import physics_study6_geometry as g6
    from physics_evaluate import features
    from uclm_baseline import auroc

_PMX_METAL = pmx


def set_backend(backend="auto"):
    """Select 'metal' (Apple MPS, KERNEL='exact') or 'cuda' (NVIDIA CUDA, KERNEL='cuda_exact'); 'auto' picks whichever is available."""
    global pmx, KERNEL
    if backend == "auto":
        backend = "metal" if _PMX_METAL.available() else ("cuda" if pcx.available() else "metal")
    if backend == "metal":
        pmx = _PMX_METAL
        KERNEL = "exact"
        s4.set_kernel(_PMX_METAL)
    elif backend == "cuda":
        pmx = pcx
        KERNEL = "cuda_exact"
        s4.set_kernel(pcx)
    else:
        raise ValueError(f"unknown backend {backend}")
    return backend

# ---- fixed by the preregistration -------------------------------------------------------------
APERTURE = 2.0                                       # effective square aperture D (m): 2 m only
RANGES = (15.0, 8.0)                                 # m: angle / depth / combo
S4_RANGES = s4.RANGES                                # (25, 15, 8): study 4's look index of each range (seed streams, jitter, baseline)
LEVERS = ("angle", "path", "depth", "combo")         # run order (addendum 1): combo only conditionally
BASE_LEVERS = ("angle", "path", "depth")
COMBO_MIN_GAIN = 0.05                                # addendum 1: angle or depth alone must gain >= 0.05 T1 AUROC at the same range
BUDGET_H = None                                      # the 20 h rule was replaced by addendum 1
PHI_HALF_OBLIQUE = g6.PHI_HALF_FULL                  # body patches for views with non-zero azimuth / aspect
CACHE_MAX_GB = 15.0
N_TRAIN, N_TEST = s4.N_TRAIN, s4.N_TEST
N_OUT, REGION_HALF = s4.N_OUT, s4.REGION_HALF
CLASSES_B, LONG_GUNS, MODES = geo.CLASSES_B, geo.LONG_GUNS, geo.MODES
AZ = g6.AZIMUTHS_DEG
EFFECT_AUROC, EFFECT_FA = 0.03, 0.05                 # differences below these are not interpreted (seed noise)
SEED_ROOT = s4.SEED_ROOT                             # study 4's seed root: draws shared with the baseline
CNN_SEEDS = s4.CNN_SEEDS
KERNEL = "exact"
CNN_EPOCHS = 30                                      # study 2's training rule (tests shorten it)
POOL_N = s4.POOL_N
N_REF = s4.N_REF

# ---- choices where the plan is silent (reported) -----------------------------------------------
STUDY4_POOL_SEED = {15.0: 4000 + 10 * 1 + 1, 8.0: 4000 + 10 * 1 + 2}      # study 4's pool seeds for D = 2 m (4000 + 10 ia + il)
PATH_POOL_SEED0 = 4100                               # own pool seeds for the intermediate path ranges
S4_BASELINE_APERTURE_KEY = "aperture_2"

REAL = dict(cache=Path("cache/physics_study6"), out=Path("results/physics/study6"), log=Path("results/logs/physics_study6.log"))
STUDY4_DIR = Path("results/physics/study4")
STUDY4_CACHE = Path("cache/physics_study4")


def paths_for(root):
    if root is None:
        return dict(REAL)
    root = Path(root)
    return dict(cache=root / "cache", out=root / "results", log=root / "log.txt")


def log(msg):
    s4.log(msg)


def rkey(R):
    return f"{float(R):.4f}"


def n_slices(lever):
    return g6.DEPTH_N if lever in ("depth", "combo") else 1


def slice_offsets(lever):
    return g6.depth_offsets() if n_slices(lever) > 1 else np.zeros(1)


def lever_ranges(lever):
    return [float(r) for r in g6.path_ranges()] if lever == "path" else list(RANGES)


def all_ranges(levers=LEVERS):
    seen = {}
    for lv in levers:
        for R in lever_ranges(lv):
            seen[rkey(R)] = R
    return list(seen.values())


# ======================================================================================================
# Views: what one draw images, per lever
# ======================================================================================================
def view_table(lever):
    """Static list of the views stored per draw: dict(R, array, az, slot, look). `slot` = index into the draw's permutation of the noise pool;
    the frontal arrays use study 4's slot for that range (its look index), so their noise realisation is study 4's."""
    tab = []
    if lever in ("angle", "combo"):
        nxt = len(S4_RANGES)
        for R in RANGES:
            for k, az in enumerate(AZ):
                if k == 0:
                    slot = S4_RANGES.index(R)
                else:
                    slot = nxt; nxt += 1
                tab.append(dict(R=R, array=k, az=az, slot=slot, look=None))
    elif lever == "depth":
        tab = [dict(R=R, array=0, az=0.0, slot=S4_RANGES.index(R), look=None) for R in RANGES]
    elif lever == "path":
        tab = [dict(R=float(R), array=0, az=0.0, slot=k, look=k) for k, R in enumerate(g6.path_ranges())]
    else:
        raise ValueError(lever)
    return tab


def draw_streams(seed, pool_n=POOL_N):
    """Study 4's seed streams for one draw (identical to physics_study4.simulate_b_draw): body / object / noise / yaw seeds, the per-draw yaw,
    the three per-look jitters (25, 15, 8 m) and the noise-pool permutation."""
    ss = np.random.SeedSequence(seed).spawn(4)
    body_seed, obj_seed, noise_seed, yaw_seed = (int(x.generate_state(1)[0]) for x in ss)
    ry = np.random.default_rng(yaw_seed)
    yaw = ry.uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
    jit = ry.uniform(-geo.YAW_LOOK_DEG, geo.YAW_LOOK_DEG, len(S4_RANGES))
    perm = np.random.default_rng(noise_seed).permutation(pool_n)
    return dict(body_seed=body_seed, obj_seed=obj_seed, yaw_seed=yaw_seed, yaw=yaw, jit=jit, perm=perm)


def view_phi_half(lever, v):
    """Body patch half-angle (addendum 1 item 2): full circle for views with non-zero azimuth (angle / combo) and for every path look
    (non-zero aspect); frontal views keep study 4's +-80 deg body, so they stay bit-identical to study 4."""
    return PHI_HALF_OBLIQUE if (v["az"] != 0.0 or lever == "path") else geo.PHI_HALF


def view_yaws(lever, tab, st):
    """Body yaw passed to make_scene_b for every view (degrees). angle / depth / combo: study 4's yaw + that range's look jitter + the array azimuth.
    path: aspect grid value + U(-5, 5) jitter (own stream), without the per-draw yaw unless g6.ADD_DRAW_YAW_TO_PATH."""
    if lever == "path":
        rj = np.random.default_rng(np.random.SeedSequence([SEED_ROOT, 6, st["yaw_seed"]]))
        asp = g6.path_aspects(rj)
        return np.array([asp[v["look"]] + (st["yaw"] if g6.ADD_DRAW_YAW_TO_PATH else 0.0) for v in tab])
    return np.array([st["yaw"] + st["jit"][S4_RANGES.index(v["R"])] + g6.scene_yaw_for_array(v["az"]) for v in tab])


# ======================================================================================================
# Context: configs, noise pools, class-independent noise reference
# ======================================================================================================
def sim_scene(scene, cfg, offsets):
    """Forward (precise Metal) once, then back-projection to every depth slice. Returns (images (S, n, n) complex, seconds fwd, seconds bp)."""
    t0 = time.perf_counter()
    data = pmx.forward_metal(scene, cfg)
    t1 = time.perf_counter()
    img = g6.backproject_slices(data, cfg, pmx.backproject_metal, offsets)
    return img, t1 - t0, time.perf_counter() - t1


class Ctx:
    def __init__(self, ranges, pool_n=POOL_N):
        self.pool_n = pool_n
        self.ranges = {rkey(R): float(R) for R in ranges}
        self.cfg = {k: s4.b_cfg(APERTURE, R) for k, R in self.ranges.items()}
        self.snr = {k: s4.b_snr(APERTURE, R) for k, R in self.ranges.items()}
        self.pool, self.pool_slices, self.pool_seconds, self.ref, self.ref_info = {}, {}, {}, {}, {}

    def pool_seed(self, R):
        if float(R) in STUDY4_POOL_SEED:
            return STUDY4_POOL_SEED[float(R)]
        return PATH_POOL_SEED0 + int(np.argmin(np.abs(g6.path_ranges() - float(R))))          # by path look index, independent of which levers are built

    def ensure_pools(self, levers):
        """One element-domain noise realisation per pool entry, imaged at every needed slice (9 for depth / combo, 1 otherwise). Slice dz = 0 of
        the 15 and 8 m pools is study 4's pool (same seed, same draw sequence)."""
        for lv in levers:
            for R in lever_ranges(lv):
                k = rkey(R)
                need = n_slices(lv)
                if self.pool.get(k) is not None and self.pool_slices[k] >= need:
                    continue
                t = time.time()
                offs = g6.depth_offsets() if need > 1 else np.zeros(1)
                self.pool[k] = g6.noise_pool_slices(self.cfg[k], self.pool_n, self.pool_seed(R), offs, pmx.backproject_metal)
                self.pool_slices[k] = need
                self.pool_seconds[f"R{R:g}x{need}"] = time.time() - t
                log(f"noise pool R={R:.4f}: {self.pool_n} images x {need} slice(s) of {self.cfg[k]['n_pix']}^2 px, "
                    f"{len(self.cfg[k]['elements'])} elements, snr {self.snr[k]:.2f} dB, {time.time() - t:.0f}s")

    def pool_unit(self, k, idx, S):
        """Pool entry `idx` of range key k as (S, n, n): all slices when S > 1 (pool built with the same S), the dz = 0 slice when S == 1."""
        P_ = self.pool[k][idx]
        if S == 1:
            z = zero_idx(self.pool_slices[k])
            return P_[z:z + 1]
        assert P_.shape[0] == S, (P_.shape, S)
        return P_

    def build_refs(self, cache, study4_cache, n_ref=N_REF, levers=LEVERS):
        """Class-independent noise reference per range (study 4 addendum 1 item 2). 15 and 8 m (the frontal configurations): study 4's
        noise_ref.json values (D = 2 m), copied with provenance. Other ranges (path looks): the same recipe (median over n_ref seeded body-only
        scenes of the central-torso-box median |image| at the focal plane, same seeds [SEED_ROOT, 9, k]) with this study's kernel.
        Persisted in <cache>/noise_ref.json; a resumed run reuses it."""
        own = Path(cache) / "noise_ref.json"
        d = json.loads(own.read_text()) if own.exists() else {"kernel": KERNEL, "refs": {}}
        if d["kernel"] != KERNEL:
            raise SystemExit(f"ABORT: {own} was computed with kernel {d['kernel']}, study 6 uses '{KERNEL}'")
        for R in all_ranges(levers):
            k = rkey(R)
            if k in d["refs"]:
                continue
            src = Path(study4_cache) / "noise_ref.json" if study4_cache is not None else None
            if float(R) in STUDY4_POOL_SEED and src is not None and src.exists():
                s4d = json.loads(src.read_text())
                if s4d.get("kernel") not in ("exact", "cuda_exact"):
                    raise SystemExit(f"ABORT: {src} was computed with kernel {s4d.get('kernel')}, study 6 uses '{KERNEL}'")
                v = s4d["ref"][s4.APERTURES.index(APERTURE)][S4_RANGES.index(R)]
                d["refs"][k] = {"value": v, "source": f"copied from {src} (D={APERTURE:g} m, R={R:g} m)"}
            elif float(R) in STUDY4_POOL_SEED and src is not None:
                raise SystemExit(f"ABORT: study 4 noise reference {src} not found; refusing to invent a different noise level for the frontal configurations")
            else:
                t = time.time(); vals = []
                cfg = self.cfg[k]
                for i in range(n_ref):
                    ss = np.random.SeedSequence([SEED_ROOT, 9, i]).spawn(2)
                    body_seed = int(ss[0].generate_state(1)[0])
                    yaw = np.random.default_rng(ss[1]).uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
                    scene, _ = geo.make_scene_b("none", cfg, body_seed, 0, MODES[0], yaw_deg=yaw)
                    img0, _, _ = sim_scene(scene, cfg, np.zeros(1))
                    vals.append(s4.ref_level(img0[0], cfg)[0])
                d["refs"][k] = {"value": float(np.median(vals)), "source": f"computed: median over {n_ref} body-only scenes (study 4 recipe, kernel {KERNEL})",
                                "n_ref": n_ref, "spread": [float(np.min(vals)), float(np.max(vals))], "seconds": time.time() - t}
                log(f"noise reference R={R:.4f}: {d['refs'][k]['value']:.4g} (computed, {n_ref} scenes, {time.time() - t:.0f}s)")
        s4.jdump(d, own)
        self.ref = {k: v["value"] for k, v in d["refs"].items()}
        self.ref_info = d["refs"]


# ======================================================================================================
# One draw
# ======================================================================================================
def zero_idx(S):
    """Index of the dz = 0 slice (the study-4 focal plane) among S symmetric slices; 0 when S == 1."""
    return S // 2


def to_log_shared(mags):
    """Slice-wise log10 magnitude minus ONE median (that of the dz = 0 slice), float16. The dz = 0 channel is bit-identical to study 4's to_log
    image; the other slices keep their level relative to it (the depth information). Returns ((S, N, N) float16, median float32)."""
    z = zero_idx(len(mags))
    med = float(np.median(np.log10(np.abs(mags[z]) + 1e-30)))
    out = np.empty((len(mags), N_OUT, N_OUT), np.float16)
    for j in range(len(mags)):
        out[j] = (np.log10(np.abs(mags[j]) + 1e-30) - med).astype(np.float16)
    return out, np.float32(med)


def noisy_log(imgs, unit, scale):
    """imgs, unit: (S, n, n) complex. Same noise scale at every slice (element-domain noise has no depth), |image + noise|, resampled to 128, logged."""
    return to_log_shared([s4.resample(np.abs(imgs[j] + scale * unit[j])) for j in range(len(imgs))])


def simulate_draw(lever, kind, mode, seed, ctx, with_empty):
    st = draw_streams(seed, ctx.pool_n)
    tab = view_table(lever)
    yaws = view_yaws(lever, tab, st)
    offs = slice_offsets(lever)
    S, nv, N = len(offs), len(tab), N_OUT
    out = dict(L=np.zeros((nv, S, N, N), np.float16), med=np.zeros(nv, np.float32), timing=np.zeros((nv, 4)), nfac=np.zeros(nv, np.int32),
               diag=np.zeros((nv, 2)), yaw=yaws.astype(np.float32))
    if with_empty:
        out.update(Le=np.zeros_like(out["L"]), med_e=np.zeros(nv, np.float32), mask=np.zeros((nv, N, N), bool))
    meta = {"coat_db": 0.0, "range_true": 0.0}
    for iv, v in enumerate(tab):
        k = rkey(v["R"]); cfg = ctx.cfg[k]
        t0 = time.perf_counter()
        phi = view_phi_half(lever, v)
        scene, meta = g6.make_scene_b6(kind, cfg, st["body_seed"], st["obj_seed"], mode, yaw_deg=float(yaws[iv]), phi_half=phi)
        imgs, tf, tb = sim_scene(scene, cfg, offs)
        zi = zero_idx(S)
        out["diag"][iv] = s4.ref_level(imgs[zi], cfg)                           # per-image values kept as diagnostics only
        unit = ctx.pool_unit(k, st["perm"][v["slot"]], S)
        scale = ctx.ref[k] / 10 ** (ctx.snr[k] / 20) / (np.sqrt(np.mean(np.abs(unit[zi]) ** 2)) + 1e-30)    # study 4's formula (dz = 0 slice rms)
        out["L"][iv], out["med"][iv] = noisy_log(imgs, unit, scale)
        out["nfac"][iv] = len(scene[0])
        t_obj = time.perf_counter() - t0
        if with_empty:
            if kind != "none":
                scene_e, _ = g6.make_scene_b6(kind, cfg, st["body_seed"], st["obj_seed"], mode, yaw_deg=float(yaws[iv]), include_object=False, phi_half=phi)
                img_e, tf2, tb2 = sim_scene(scene_e, cfg, offs)
                tf, tb = tf + tf2, tb + tb2
                out["Le"][iv], out["med_e"][iv] = noisy_log(img_e, unit, scale)
                dil = min(m.C / s4.F_C * v["R"] / (2 * APERTURE), 0.3) + 2 * REGION_HALF / (N_OUT - 1)
                out["mask"][iv] = s4.raster_mask(meta["footprint_xy"], dil)
            else:
                out["Le"][iv], out["med_e"][iv] = out["L"][iv], out["med"][iv]
        out["timing"][iv] = (tf, tb, t_obj, time.perf_counter() - t0)
    out["coat_db"] = np.float32(meta["coat_db"]); out["range_true"] = np.float32(meta["range_true"])
    return out


# ======================================================================================================
# Cache layout, checkpointed simulation
# ======================================================================================================
def part_path(cache, lever, kind, split, st):
    return Path(cache) / lever / "parts" / f"{kind}__{split}{st:03d}.npz"


def cache_gb(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9 if Path(path).exists() else 0.0


def check_cache_cap(cache):
    used = cache_gb(cache)
    if used > CACHE_MAX_GB:
        raise SystemExit(f"ABORT: study-6 cache is {used:.1f} GB (> {CACHE_MAX_GB:.0f} GB cap)")
    return used


def raw_cache_gb(lever, n_train=N_TRAIN, n_test=N_TEST):
    """Uncompressed size of a lever's cache (float16 images; Le for test draws; 2-D bool masks), GB; compression only lowers it."""
    nd, nt = len(CLASSES_B) * (n_train + n_test), len(CLASSES_B) * n_test
    nv, S = len(view_table(lever)), n_slices(lever)
    return (nd * nv * S * N_OUT * N_OUT * 2 + nt * nv * S * N_OUT * N_OUT * 2 + nt * nv * N_OUT * N_OUT) / 1e9


def config_stamp(lever):
    tab = view_table(lever)
    return {"lever": lever, "kernel": KERNEL, "classes": list(CLASSES_B), "aperture": APERTURE, "n_slices": n_slices(lever),
            "slice_offsets_m": [float(x) for x in slice_offsets(lever)],
            "views": [{"R": rkey(v["R"]), "array": v["array"], "az": v["az"], "slot": v["slot"]} for v in tab],
            "azimuths_deg": list(AZ), "path": {"aspects": list(g6.PATH_ASPECT_DEG), "n": g6.PATH_N, "jitter": g6.PATH_JITTER_DEG,
                                                "ranges": list(g6.PATH_RANGE_M), "add_draw_yaw": g6.ADD_DRAW_YAW_TO_PATH},
            "seed_root": SEED_ROOT, "pool_n": POOL_N}


def stamp_cache(cache, lever):
    """Resume safety: a different configuration, kernel or constant set under the same cache directory aborts."""
    f = Path(cache) / lever / "config.json"
    st = config_stamp(lever)
    if f.exists():
        old = json.loads(f.read_text())
        if old != json.loads(json.dumps(st)):
            raise SystemExit(f"ABORT: {f} was written for a different configuration:\n  stored {old}\n  now    {st}")
    else:
        s4.jdump(st, f)


def check_kernel_resume(part):
    k = str(np.load(part)["kernel"])
    if k != KERNEL:
        raise SystemExit(f"ABORT: {Path(part).name} was simulated with the '{k}' kernel, this run uses '{KERNEL}'")


def run_lever(P, lever, n_train, n_test, ctx):
    cache = P["cache"]
    s4.check_disk(cache, f"before {lever}")
    stamp_cache(cache, lever)
    t_all = time.time()
    for ci, kind in enumerate(CLASSES_B):
        free = s4.check_disk(cache, f"before {lever} class {kind}")
        used = check_cache_cap(cache)
        modes = {s: s4.modes_for(ci, s, n) for s, n in (("train", n_train), ("test", n_test))}
        for split, st, en in s4.block_list(n_train, n_test):
            part = part_path(cache, lever, kind, split, st)
            if part.exists():
                check_kernel_resume(part)
                continue
            part.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time(); rows = []
            for i in range(st, en):
                rows.append(simulate_draw(lever, kind, MODES[modes[split][i]], s4.seed_for(4, ci, i, split), ctx, split == "test"))
                if (i - st + 1) % 25 == 0:
                    log(f"{lever} {kind} {split} {i + 1}/{en} ({time.time() - t0:.0f}s)")
            stack = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
            tmp = part.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, mode=modes[split][st:en], index=np.arange(st, en), split=split, seconds=time.time() - t0, kernel=KERNEL, **stack)
            tmp.rename(part)
            log(f"{lever} {kind} {split}[{st}:{en}] done in {time.time() - t0:.0f}s (class {ci + 1}/{len(CLASSES_B)}, free disk {free:.0f} GB, cache {used:.1f} GB)")
    log(f"{lever} simulation finished in {time.time() - t_all:.0f}s")


def lever_complete(cache, lever, n_train, n_test):
    return all(part_path(cache, lever, k, s, st).exists() for k in CLASSES_B for s, st, _ in s4.block_list(n_train, n_test))


def load_lever(cache, lever, n_train, n_test, views=None):
    """All blocks of a lever in class / split / draw order, restricted to the chosen views (default all). L is (N, V, S, 128, 128) float16; the
    test-only arrays (Le, med_e, mask) are aligned with split == 'test'."""
    vs = list(range(len(view_table(lever)))) if views is None else list(views)
    cols = {k: [] for k in ("L", "med", "mode", "timing", "nfac", "diag", "yaw", "coat_db")}
    tcols = {k: [] for k in ("Le", "med_e", "mask")}
    labels, splits = [], []
    for ci, kind in enumerate(CLASSES_B):
        for split, st, en in s4.block_list(n_train, n_test):
            d = np.load(part_path(cache, lever, kind, split, st))
            for k in cols:
                cols[k].append(d[k][:, vs] if d[k].ndim >= 2 and k != "coat_db" else d[k])
            if split == "test":
                for k in tcols:
                    tcols[k].append(d[k][:, vs])
            labels += [ci] * (en - st); splits += [split] * (en - st)
    out = {k: np.concatenate(v) for k, v in {**cols, **tcols}.items()}
    out["labels"], out["splits"] = np.array(labels), np.array(splits)
    return out


# ======================================================================================================
# Projection and the 20 h rule
# ======================================================================================================
def project_hours(timing, labels, splits, n_train=N_TRAIN, n_test=N_TEST):
    """Simulation hours of one lever from measured seconds: every draw costs one object scene per view; test draws of the 7 object classes add a
    matched-empty scene per view (extra seconds measured on those draws). Pools and noise references are excluded (reported separately)."""
    n_draw = len(CLASSES_B) * (n_train + n_test)
    n_empty = (len(CLASSES_B) - 1) * n_test
    ex = (labels != 0) & (splits == "test")
    obj = timing[..., 2].mean(axis=0)
    extra = (timing[ex][..., 3] - timing[ex][..., 2]).mean(axis=0) if ex.any() else np.zeros_like(obj)
    per_view = obj * n_draw + extra * n_empty
    return float(per_view.sum() / 3600), obj, extra


def make_plan(proj_hours):
    """Addendum 1: angle, path, depth run in that order; combo is conditional (decided after those runs, see combo_decision)."""
    plan = []
    for lv in LEVERS:
        st = "run" if lv in BASE_LEVERS else "pending (run only if angle or depth alone gains >= 0.05 T1 AUROC at the same range)"
        plan.append({"lever": lv, "projected_hours": proj_hours[lv], "status": st})
    base = sum(proj_hours[lv] for lv in BASE_LEVERS)
    return {"total_projected_hours": sum(proj_hours.values()), "base_projected_hours": base, "budget_hours": None, "over_budget": False,
            "order": list(LEVERS), "combo_decision": None, "plan": plan}


def combo_decision(P, plan, n_train, n_test, study4_dir=STUDY4_DIR):
    """Addendum 1 item 1: combo runs only if angle or depth alone improves T1 AUROC by >= 0.05 over study 4's single frontal look at the same
    range (15 or 8 m). Evaluates angle and depth if needed. Records the decision in the plan (and returns it)."""
    base = load_baselines(study4_dir)
    if base is None:
        raise SystemExit("ABORT: study 4's partB.json is needed for the combo condition")
    gains = {}
    for lv in ("angle", "depth"):
        f = Path(P["out"]) / f"{lv}.json"
        if not f.exists():
            if not lever_complete(P["cache"], lv, n_train, n_test):
                raise SystemExit(f"ABORT: {lv} is not simulated; the combo condition cannot be evaluated")
            evaluate_lever(P, lv, n_train, n_test)
        r = json.loads(f.read_text())
        for gname, g in r["groups"].items():
            gains[f"{lv} @ {gname[1:]} m"] = g["fused"]["T1"]["auroc"] - base[f"single_look_{gname[1:]}"]["auroc"]
    ok = [k for k, v in gains.items() if v >= COMBO_MIN_GAIN]
    dec = {"run_combo": bool(ok), "d_auroc_T1_vs_study4_same_range": gains, "stages_meeting_condition": ok, "threshold": COMBO_MIN_GAIN}
    for p in plan["plan"]:
        if p["lever"] == "combo":
            p["status"] = "run" if ok else "not run (no single lever helped)"
    plan["combo_decision"] = dec
    s4.jdump(plan, Path(P["out"]) / "plan.json")
    return dec


def calibrate(ctx, lever, n_draws=2, n_train=N_TRAIN, n_test=N_TEST):
    """A few real test-split draws (not stored) of a long-gun class to measure seconds per view for the projection printed before a real run."""
    ci = CLASSES_B.index("rifle")
    rows = [simulate_draw(lever, "rifle", MODES[i % 3], s4.seed_for(4, ci, i, "test"), ctx, True) for i in range(n_draws)]
    tm = np.stack([r["timing"] for r in rows])
    return project_hours(tm, np.full(n_draws, 1), np.full(n_draws, "test"), n_train, n_test)


def warmup(ctx):
    """Shader compilation / first-call cost excluded from timings."""
    k = rkey(RANGES[0])
    scene = geo.make_scene_b("rifle", ctx.cfg[k], 1, 2, MODES[0])[0]
    sim_scene(scene, ctx.cfg[k], np.zeros(2) + [0.0, 0.02])


# ======================================================================================================
# Learners: study 2's L1 and L2 (3-seed ensemble), extended to multi-channel depth input
# ======================================================================================================
def depth_summary(x):
    """x (n, S, H, W) float32 log images (shared median). Max-over-depth image (re-centred on its own median, as study 2's logmag) and the
    argmax-depth map, mapped linearly onto [-1, 3] (the range study 2's histogram features expect): first slice (most toward the sensor) -> -1, last -> +3."""
    mx = x.max(1)
    mx = mx - np.median(mx, axis=(1, 2), keepdims=True)
    dm = -1.0 + 4.0 * x.argmax(1).astype(np.float32) / max(x.shape[1] - 1, 1)
    return mx.astype(np.float32), dm.astype(np.float32)


def feat_chunk(x):
    """L1 features of (n, S, H, W) float32: S == 1 -> study 2's features of the image; S > 1 -> features of the max-over-depth image
    concatenated with the features of the argmax-depth map."""
    if x.shape[1] == 1:
        return features(x[:, 0])
    mx, dm = depth_summary(x)
    return np.concatenate([features(mx), features(dm)], 1)


def features_ch(L, chunk=128):
    return np.concatenate([feat_chunk(L[i:i + chunk].astype(np.float32)) for i in range(0, len(L), chunk)])


def masked_log_ch(L, med, Le, med_e, mask):
    """Leakage control (study 2/3/4 masked_log) on (n, S, H, W): object footprint replaced by the matched object-free image, per slice, then ONE
    median (that of the dz = 0 slice) subtracted. For S == 1 identical to physics_study4.masked_log."""
    raw = np.where(mask[:, None], Le.astype(np.float32) + med_e[:, None, None, None], L.astype(np.float32) + med[:, None, None, None])
    return (raw - np.median(raw[:, zero_idx(raw.shape[1])], axis=(1, 2), keepdims=True)[:, None]).astype(np.float32)


def fit_cnn_logit_ch(Ltr, ytr, seed=2026, epochs=30, groups=None):
    """physics_study4.fit_cnn_logit with a C-channel input: first conv C -> 16, everything else (architecture, 20 % inner split for epoch selection,
    flips, Adam 1e-3, 30 epochs, pos_weight, selection by validation AUROC of the sigmoid) identical; for C == 1 the fitted function equals
    fit_cnn_logit's. Ltr (n, C, H, W). `groups` (optional, one id per row): the inner split is made by group, used when several rows come from one
    draw (path looks), so a draw never sits in both the inner-train and inner-validation parts."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.permutation(len(Ltr)); nv = len(idx) // 5
        va, tr = idx[:nv], idx[nv:]
    else:
        ug = np.unique(groups); pg = rng.permutation(len(ug)); nv = len(ug) // 5
        is_va = np.isin(groups, ug[pg[:nv]])
        va, tr = np.flatnonzero(is_va), np.flatnonzero(~is_va)
    nn = torch.nn
    dev = "cuda" if (KERNEL == "cuda_exact" and torch.cuda.is_available()) else "cpu"
    C = Ltr.shape[1]
    net = nn.Sequential(nn.Conv2d(C, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1)).to(dev)
    X = torch.tensor(np.clip(Ltr.astype(np.float32), -2, 4), device=dev); Y = torch.tensor(ytr, dtype=torch.float32, device=dev)
    pw = torch.tensor(float((ytr[tr] == 0).sum() / max((ytr[tr] == 1).sum(), 1)), device=dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    best = (-1, None)
    g = torch.Generator().manual_seed(seed)

    def val_scores():
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(net(X[va[i:i + 256]])).squeeze(1).cpu().numpy() for i in range(0, len(va), 256)])
    for ep in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]; xb = X[b].clone()
            if torch.rand(1, generator=g) < 0.5: xb = xb.flip(3)
            if torch.rand(1, generator=g) < 0.5: xb = xb.flip(2)
            loss = lossf(net(xb).squeeze(1), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        v = auroc(val_scores(), ytr[va])
        if v > best[0]:
            best = (v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()})
    if best[1] is not None:                              # None only if the inner validation set held one class every epoch (tiny smoke / test data)
        net.load_state_dict({k: t.to(dev) for k, t in best[1].items()})
    net.eval()

    def predict(L):
        outs = []
        with torch.no_grad():
            for i in range(0, len(L), 128):
                outs.append(net(torch.tensor(np.clip(L[i:i + 128].astype(np.float32), -2, 4), device=dev)).squeeze(1).cpu().numpy())
        return np.concatenate(outs).astype(np.float64)
    return predict


# ======================================================================================================
# Evaluation
# ======================================================================================================
TASKS = {"T1": lambda c: c in LONG_GUNS, "T0": lambda c: c != "none"}


def lever_units(lever):
    """Learner units: (unit name, group name, view indices). One unit = one set of learners. angle / combo: one per (range, array), grouped by range
    for mean-logit fusion across arrays; depth: one per range; path: ONE unit over all 7 looks."""
    tab = view_table(lever)
    if lever == "path":
        return [dict(name="path", group="path", views=list(range(len(tab))), label="15 -> 8 m approach")]
    return [dict(name=f"R{v['R']:g}_a{v['array']}", group=f"R{v['R']:g}", views=[iv], label=f"{v['R']:g} m, array {v['az']:+g} deg")
            for iv, v in enumerate(tab)]


def score_unit(d, unit, tasks, n_train, cache_dir=None, lever=""):
    """Fit L1 and the 3-seed L2 ensemble on the fit rows (all views of the unit pooled, look index not given) and score validation, test and the
    leakage-masked test images. Returns {task: {learner: (val, te, tem)}} with arrays (V, n)."""
    names = np.array(CLASSES_B)[d["labels"]]
    roles = s4.split_roles(d["labels"], d["splits"], n_train)
    te_rows = np.flatnonzero(d["splits"] == "test")
    L = d["L"]
    N, V, S = L.shape[:3]
    res, todo = {}, []
    for task in tasks:
        f = None if cache_dir is None else Path(cache_dir) / f"scores_{lever}_{unit['name']}_{task}_ens{len(CNN_SEEDS)}.npz"
        if f is not None and f.exists():
            z = np.load(f)
            res[task] = {k: (z[f"{k}_val"], z[f"{k}_te"], z[f"{k}_tem"]) for k in ("image_L1", "image_L2")}
        else:
            todo.append((task, f))
    if not todo:
        return res
    val_m, te_m, fit_m = roles == "val", roles == "test", roles == "fit"
    F = np.stack([features_ch(L[:, v]) for v in range(V)], 1)                                   # (N, V, nf)
    Lm = [masked_log_ch(L[te_rows, v], d["med"][te_rows, v], d["Le"][:, v], d["med_e"][:, v], d["mask"][:, v]) for v in range(V)]
    Fm = np.stack([features_ch(x) for x in Lm], 1)
    nf = F.shape[2]
    draw_id = np.repeat(np.flatnonzero(fit_m), V)
    for task, f in todo:
        pos = TASKS[task]
        y = np.array([pos(c) for c in names]).astype(int)
        yfit = np.repeat(y[fit_m], V)
        lr = s4.fit_logreg_logit(F[fit_m].reshape(-1, nf), yfit)
        Xfit = L[fit_m].reshape(-1, S, N_OUT, N_OUT)
        cnn = s4.ensemble(lambda a, b, seed: fit_cnn_logit_ch(a, b, seed=seed, epochs=CNN_EPOCHS, groups=draw_id if V > 1 else None), Xfit, yfit)
        sc = {}

        def l1(Fx):
            return lr(Fx.reshape(-1, nf)).reshape(Fx.shape[0], V).T

        def l2(Lx):                                   # Lx (n, V, S, H, W)
            return cnn(Lx.reshape(-1, S, N_OUT, N_OUT)).reshape(Lx.shape[0], V).T
        Lm_arr = np.stack(Lm, 1)                       # (n_test, V, S, H, W)
        sc["image_L1"] = (l1(F[val_m]), l1(F[te_m]), l1(Fm))
        sc["image_L2"] = (l2(L[val_m]), l2(L[te_m]), l2(Lm_arr))
        res[task] = sc
        if f is not None:
            Path(f).parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, **{f"{k}_{n}": v for k, t in sc.items() for n, v in zip(("val", "te", "tem"), t)})
    return res


def choose(sc, yv):
    """Learner by validation AUROC of the unit's (mean-over-views) score; ties go to L1. Returns (name, scores (val, te, tem) as (V, n), va1, va2)."""
    va1, va2 = auroc(sc["image_L1"][0].mean(0), yv), auroc(sc["image_L2"][0].mean(0), yv)
    name = "image_L2" if va2 > va1 else "image_L1"
    return name, sc[name], va1, va2


def fused_stage(chosen_scores, yv, yte, nte, mte, task):
    """Mean of the units' mean-over-views logits (arrays of a group, or the looks of the path unit) -> stage result."""
    fused = tuple(np.mean([s[j].mean(0) for s in chosen_scores], axis=0) for j in range(3))
    return s4.stage_result(*fused, yv, yte, nte, mte, task == "T1")


def evaluate_lever(P, lever, n_train, n_test, loader=None, smoke=False):
    """All units of a lever, T1 and T0, fused per group. smoke=True: code path only (no cache, no output; asserts the scores are finite)."""
    t_all = time.time()
    units = lever_units(lever)
    loader = loader or (lambda views: load_lever(P["cache"], lever, n_train, n_test, views))
    cd = Path(P["out"]) / "eval_cache"
    cache_dir = None if smoke else cd
    scores, meta_d = {}, None
    for u in units:
        d = loader(u["views"])
        if meta_d is None:
            meta_d = {k: d[k] for k in ("labels", "splits", "mode")}
        scores[u["name"]] = score_unit(d, u, TASKS, n_train, cache_dir, lever)
        del d
        log(f"eval {lever} {u['name']}: learners fitted/loaded ({time.time() - t_all:.0f}s)")
    names = np.array(CLASSES_B)[meta_d["labels"]]
    roles = s4.split_roles(meta_d["labels"], meta_d["splits"], n_train)
    val_m, te_m = roles == "val", roles == "test"
    te_rows = np.flatnonzero(meta_d["splits"] == "test")
    mte = meta_d["mode"][te_rows]
    res = {"lever": lever, "n_train": n_train, "n_test": n_test, "validation_train_indices": [s4.val_start(n_train), n_train - 1],
           "aperture_m": APERTURE, "classes": list(CLASSES_B), "views": [dict(v, R=float(v["R"])) for v in view_table(lever)],
           "n_slices": n_slices(lever), "slice_offsets_m": [float(x) for x in slice_offsets(lever)],
           "learner_rule": "per unit by validation AUROC of the unit's mean-over-views score; ties to L1",
           "L2": f"mean of {len(CNN_SEEDS)} CNN seeds {list(CNN_SEEDS)} (study 4 addendum 2); C-channel first conv for depth",
           "fusion": "mean of the units' logits (arrays of a group; for the path unit the mean over its 7 looks)", "groups": {}}
    groups = {}
    for u in units:
        groups.setdefault(u["group"], []).append(u)
    for gname, us in groups.items():
        gres = {"units": {}, "fused": {}}
        for task in TASKS:
            yv = np.array([TASKS[task](c) for c in names]).astype(int)
            yte, nte, yvv = yv[te_m], names[te_m], yv[val_m]
            chosen = []
            for u in us:
                nm, sc, va1, va2 = choose(scores[u["name"]][task], yvv)
                chosen.append(sc)
                if smoke:
                    assert all(np.isfinite(x).all() for x in sc)
                    continue
                r = s4.stage_result(*tuple(x.mean(0) for x in sc), yvv, yte, nte, mte, task == "T1")
                r.update(learner=nm, val_auroc_L1=va1, val_auroc_L2=va2, label=u["label"])
                if lever == "path" and task == "T1":
                    r["descriptive_per_look_auroc"] = [auroc(sc[1][v], yte) for v in range(sc[1].shape[0])]
                    r["descriptive_cumulative_looks_auroc"] = [auroc(sc[1][:v + 1].mean(0), yte) for v in range(sc[1].shape[0])]
                gres["units"].setdefault(u["name"], {})[task] = r
            if smoke:
                continue
            fr = fused_stage(chosen, yvv, yte, nte, mte, task)
            fr["learners"] = {u["name"]: gres["units"][u["name"]][task]["learner"] for u in us}
            gres["fused"][task] = fr
        res["groups"][gname] = gres
    res["seconds"] = time.time() - t_all
    if not smoke:
        s4.jdump(res, Path(P["out"]) / f"{lever}.json")
    return res


# ---- baselines and the rescue rule ------------------------------------------------------------------
def load_baselines(study4_dir=STUDY4_DIR):
    """Study 4's single frontal look at 2 m (partB.json) at 15 and 8 m, plus its cumulative {25, 15, 8} stage, T1. None if unavailable."""
    f = Path(study4_dir) / "partB.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    a = r[S4_BASELINE_APERTURE_KEY]
    keys = ("auroc", "max_benign_false_alarm", "detectable", "test_sensitivity_at_val_threshold", "leakage_masked_auroc", "false_alarm_by_class")
    pick = lambda x: {k: x["T1"][k] for k in keys}
    return {"single_look_15": pick(a["single_look"]["15"]), "single_look_8": pick(a["single_look"]["8"]),
            "cumulative_25+15+8": pick(a["cumulative"]["25+15+8"]), "source": str(f)}


def delta_vs(base, r):
    dA, dF = r["auroc"] - base["auroc"], r["max_benign_false_alarm"] - base["max_benign_false_alarm"]
    return {"d_auroc": dA, "d_max_benign_false_alarm": dF, "auroc_interpreted": abs(dA) >= EFFECT_AUROC, "max_FA_interpreted": abs(dF) >= EFFECT_FA,
            "improved_beyond_seed_noise": bool(dA >= EFFECT_AUROC or dF <= -EFFECT_FA), "baseline_detectable": bool(base["detectable"])}


def headline_stages(lever, res):
    """The fused T1 results that decide 'rescue': angle / depth / combo at 15 and 8 m; path = the 15 -> 8 m approach."""
    out = {}
    for gname, g in res["groups"].items():
        key = "15 -> 8 m approach" if lever == "path" else f"{lever} @ {gname[1:]} m"
        out[key] = (g["fused"]["T1"], gname)
    return out


def summarize(P, levers, n_train, n_test, plan, study4_dir=STUDY4_DIR):
    base = load_baselines(study4_dir)
    status, table, rescued = {}, {}, []
    for lv in levers:
        planned = None if plan is None else next((p for p in plan["plan"] if p["lever"] == lv), None)
        f = Path(P["out"]) / f"{lv}.json"
        if planned is not None and planned["status"] != "run":
            status[lv] = planned["status"]; continue
        if not f.exists():
            status[lv] = "not run (no result file)"; continue
        res = json.loads(f.read_text())
        status[lv] = "evaluated"
        table[lv] = {}
        for key, (r, gname) in headline_stages(lv, res).items():
            row = {"auroc": r["auroc"], "ci95": r["ci95"], "max_benign_false_alarm": r["max_benign_false_alarm"], "false_alarm_by_class": r["false_alarm_by_class"],
                   "test_sensitivity_at_val_threshold": r["test_sensitivity_at_val_threshold"], "leakage_masked_auroc": r["leakage_masked_auroc"],
                   "detectable": r["detectable"], "pairwise_auroc_rifle_vs": r.get("pairwise_auroc_rifle_vs")}
            if base is not None:
                comp = {"15": "single_look_15", "8": "single_look_8"}
                bk = comp.get(gname[1:]) if lv != "path" else None
                if bk:
                    row["vs_baseline"] = {"baseline": bk, **delta_vs(base[bk], r)}
                else:
                    row["vs_baseline"] = {b: delta_vs(base[b], r) for b in ("single_look_15", "single_look_8", "cumulative_25+15+8")}
            table[lv][key] = row
            if r["detectable"]:
                rescued.append(key)
    all_evaluated = all(status.get(lv) == "evaluated" for lv in LEVERS)
    if rescued:
        verdict = "rescued in idealized physics by: " + ", ".join(rescued) + " (still subject to study 5's realism factors and real measurements)"
    elif all_evaluated:
        verdict = ("not supported in idealized physics for these designs: no lever is detectable at 15 or 8 m (path: 15 -> 8 m approach). The approach layer "
                   "becomes 'long metal object present' plus camera fusion; physics work on long-gun identification stops (prereg rule)")
    else:
        verdict = "no evaluated lever is detectable, but not all levers were run/evaluated: " + json.dumps(status)
    summary = {"run_status": status, "table": table, "rescuing_stages": rescued, "verdict": verdict, "baselines_study4": base,
               "seed_noise_note": "differences under 0.03 AUROC or 5 pp false alarms are not interpreted (prereg; study 4 addendum 2)",
               "limits": "idealized physical optics, simplified body (front +-80 deg patches), ASSUMED objects; arrays at +-45 deg assume clear lines of sight "
                         "and synchronised imaging; L-path assumes perfect tracking of position and aspect"}
    s4.jdump(summary, Path(P["out"]) / "study6.json")
    return summary


# ======================================================================================================
# Smoke (G2): shapes, timing, NaNs, projection. No metric is read, logged or written.
# ======================================================================================================
def time_cnn_epoch(C, n=192):
    """Seconds per sample-epoch of the CNN training loop with C input channels (synthetic data): scales the evaluation-time estimate."""
    import torch
    nn = torch.nn
    dev = "cuda" if (KERNEL == "cuda_exact" and torch.cuda.is_available()) else "cpu"
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(C, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1)).to(dev)
    X = torch.randn(n, C, N_OUT, N_OUT, device=dev); Y = (torch.rand(n, device=dev) > 0.5).float()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    t = time.time()
    for i in range(0, n, 64):
        loss = nn.BCEWithLogitsLoss()(net(X[i:i + 64]).squeeze(1), Y[i:i + 64]); opt.zero_grad(); loss.backward(); opt.step()
    if dev == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t) / n


def eval_hours_estimate(lever, spe_by_C, n_train=N_TRAIN):
    """CPU hours of the CNN fits in evaluate: units x tasks x seeds x 30 epochs x fit rows (x looks for the shared path unit)."""
    nfit = len(CLASSES_B) * s4.val_start(n_train) * 0.8                    # 80 % of the fit rows enter the CNN training part (inner 20 % split)
    units = lever_units(lever)
    tot = 0.0
    for u in units:
        rows = nfit * len(u["views"])
        tot += len(TASKS) * len(CNN_SEEDS) * 30 * rows * spe_by_C[n_slices(lever)]
    return tot / 3600


def smoke(P, levers, n=2, study4_cache=STUDY4_CACHE, pool_n=8, n_ref=3, reps=10):
    log(f"smoke: {n}+{n} draws per class, levers {list(levers)}, everything under {P['out'].parent}; no metric is logged or written")
    ctx = Ctx(all_ranges(levers), pool_n=pool_n)
    t0 = time.time(); ctx.build_refs(P["cache"], study4_cache, n_ref=n_ref, levers=levers); t_ref = time.time() - t0
    t0 = time.time(); ctx.ensure_pools(levers); t_pool = time.time() - t0
    warmup(ctx)
    rep = {"n_draws_per_class_split": n, "pool_n_smoke": pool_n, "noise_ref_n_smoke": n_ref, "noise_ref_seconds": t_ref, "pool_build_seconds_smoke": ctx.pool_seconds,
           "pool_build_seconds_full_64_projected": {k: v * POOL_N / pool_n for k, v in ctx.pool_seconds.items()},
           "noise_ref_sources": {k: v["source"] for k, v in ctx.ref_info.items()}, "levers": {}}
    spe = {1: time_cnn_epoch(1), 9: time_cnn_epoch(9)}
    rep["cnn_seconds_per_sample_epoch"] = spe
    for lv in levers:
        t0 = time.time()
        run_lever(P, lv, n, n, ctx)
        t_run = time.time() - t0
        d = load_lever(P["cache"], lv, n, n)
        for k, v in d.items():
            if v.dtype.kind == "f":
                assert np.isfinite(v).all(), f"non-finite values in {lv} array {k}"
        nd, nv, S = len(CLASSES_B) * 2 * n, len(view_table(lv)), n_slices(lv)
        assert d["L"].shape == (nd, nv, S, N_OUT, N_OUT) and d["L"].dtype == np.float16, d["L"].shape
        assert d["mask"].shape == (len(CLASSES_B) * n, nv, N_OUT, N_OUT) and d["Le"].shape == (len(CLASSES_B) * n, nv, S, N_OUT, N_OUT)
        tiled = lambda views, d=d: s4.tile_dataset({k: (v[:, views] if k in ("L", "med", "Le", "med_e", "mask") else v) for k, v in d.items()}, reps)
        evaluate_lever(P, lv, n * reps, n * reps, loader=tiled, smoke=True)      # code path only; nothing is read out
        hrs, obj, extra = project_hours(d["timing"], d["labels"], d["splits"])
        tab = view_table(lv)
        per_view = [{"R": v["R"], "az": v["az"], "object_scene_s": float(obj[i]), "matched_empty_extra_s": float(extra[i]),
                     "forward_s": float(d["timing"][:, i, 0].mean()), "backproject_s_all_slices": float(d["timing"][:, i, 1].mean()),
                     "facets_mean": float(d["nfac"][:, i].mean()), "n_pix": ctx.cfg[rkey(v["R"])]["n_pix"],
                     "n_elements": len(ctx.cfg[rkey(v["R"])]["elements"])} for i, v in enumerate(tab)]
        rep["levers"][lv] = {"seconds_total_smoke": t_run, "n_views": nv, "n_slices": S, "per_view": per_view, "projected_sim_hours": hrs,
                             "raw_cache_gb": raw_cache_gb(lv), "eval_cnn_cpu_hours_estimate": eval_hours_estimate(lv, spe),
                             "projection_basis": "smoke seconds per object scene (incl. host work) x 3200 draws + matched-empty extra x 700 test draws, per view"}
        log(f"smoke {lv}: {t_run:.0f}s; projected simulation {hrs:.1f} h; raw cache {raw_cache_gb(lv):.2f} GB; eval CNN estimate "
            f"{rep['levers'][lv]['eval_cnn_cpu_hours_estimate']:.1f} h")
    plan = make_plan({lv: rep["levers"][lv]["projected_sim_hours"] for lv in LEVERS}) if set(levers) == set(LEVERS) else None
    rep["plan"] = plan
    rep["one_time_overhead_hours_projected"] = (sum(v * POOL_N / pool_n for v in ctx.pool_seconds.values()) + t_ref * N_REF / n_ref * 0.0) / 3600
    s4.jdump(rep, Path(P["out"]) / "smoke_report.json")
    log("smoke finished: projected simulation hours " + ", ".join(f"{lv}: {v['projected_sim_hours']:.1f}" for lv, v in rep["levers"].items()))
    return rep


# ======================================================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("smoke", "run", "evaluate"))
    ap.add_argument("--lever", default="all", choices=("all",) + LEVERS)
    ap.add_argument("--root", help="write cache/results/log under this directory (required for smoke and reduced draw counts)")
    ap.add_argument("--smoke-draws", type=int, default=2)
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--n-test", type=int, default=N_TEST)
    ap.add_argument("--study4-dir", default=str(STUDY4_DIR), help="where study 4's partB.json (baselines) is read from")
    ap.add_argument("--study4-cache", default=str(STUDY4_CACHE), help="study 4 cache: noise_ref.json is read (copied with provenance)")
    ap.add_argument("--backend", default="auto", choices=("auto", "metal", "cuda"), help="GPU backend: metal (exact) or cuda (cuda_exact)")
    a = ap.parse_args(argv)
    reduced = (a.n_train, a.n_test) != (N_TRAIN, N_TEST) or a.cmd == "smoke"
    if reduced and a.root is None:
        ap.error("--root is required for smoke and reduced draw counts (real paths are only written by full runs)")
    chosen_backend = set_backend(a.backend)
    if a.cmd != "evaluate" and not pmx.available():
        raise SystemExit(f"ABORT: backend '{chosen_backend}' is not available on this machine (needs Apple MPS or NVIDIA CUDA)")
    P = paths_for(a.root)
    s4._LOG["path"] = P["log"]
    levers = LEVERS if a.lever == "all" else (a.lever,)
    if a.cmd == "smoke":
        smoke(P, levers, a.smoke_draws, study4_cache=Path(a.study4_cache))
        return
    log(f"study 6 {a.cmd}: levers {list(levers)}, cache {P['cache']}, out {P['out']}, train/test {a.n_train}/{a.n_test}")
    if a.cmd == "run":
        s4.check_disk(P["cache"], "before study 6")
        ctx = Ctx(all_ranges(LEVERS))
        ctx.build_refs(P["cache"], Path(a.study4_cache))
        ctx.ensure_pools(LEVERS)
        warmup(ctx)
        plan_f = Path(P["out"]) / "plan.json"
        if plan_f.exists():
            plan = json.loads(plan_f.read_text())
            log(f"resuming with the stored plan {plan_f}")
        else:
            proj, details = {}, {}
            for lv in LEVERS:
                h, obj, extra = calibrate(ctx, lv, n_train=a.n_train, n_test=a.n_test)
                proj[lv] = h * (1.0)
                details[lv] = {"object_scene_s_per_view": obj.tolist(), "matched_empty_extra_s_per_view": extra.tolist(), "raw_cache_gb": raw_cache_gb(lv, a.n_train, a.n_test)}
                log(f"projection {lv}: {h:.2f} h simulation, raw cache {raw_cache_gb(lv, a.n_train, a.n_test):.2f} GB")
            plan = make_plan(proj)
            plan.update(pool_seconds=ctx.pool_seconds, details=details)
            s4.jdump(plan, plan_f)
        log(f"projected simulation: angle+path+depth {plan['base_projected_hours']:.1f} h, total incl. combo {plan['total_projected_hours']:.1f} h")
        for p in plan["plan"]:
            log(f"  {p['lever']}: {p['projected_hours']:.2f} h -> {p['status']}")
        for lv in BASE_LEVERS:
            if lv in levers:
                run_lever(P, lv, a.n_train, a.n_test, ctx)
        if "combo" in levers:
            if plan.get("combo_decision") is None:
                if not all(lever_complete(P["cache"], lv, a.n_train, a.n_test) for lv in ("angle", "depth")):
                    log("combo: angle and depth are not both simulated: decision deferred")
                    return
                dec = combo_decision(P, plan, a.n_train, a.n_test, a.study4_dir)
                log(f"combo decision: {dec}")
            if next(p for p in plan["plan"] if p["lever"] == "combo")["status"] == "run":
                run_lever(P, "combo", a.n_train, a.n_test, ctx)
            else:
                log("combo: not run (no single lever helped)")
    elif a.cmd == "evaluate":
        plan_f = Path(P["out"]) / "plan.json"
        plan = json.loads(plan_f.read_text()) if plan_f.exists() else None
        for lv in levers:
            planned = None if plan is None else next((p for p in plan["plan"] if p["lever"] == lv), None)
            if planned is not None and planned["status"] != "run":
                log(f"{lv}: {planned['status']}: skipped")
            elif not lever_complete(P["cache"], lv, a.n_train, a.n_test):
                log(f"{lv}: cache incomplete: skipped")
            else:
                evaluate_lever(P, lv, a.n_train, a.n_test)
                log(f"{lv}: evaluated -> {Path(P['out']) / (lv + '.json')}")
        summ = summarize(P, LEVERS, a.n_train, a.n_test, plan, a.study4_dir)
        log(f"run status: {summ['run_status']}")
        log(f"verdict: {summ['verdict']}")


if __name__ == "__main__":
    main()
