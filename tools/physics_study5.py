#!/usr/bin/env python3
"""Desk study 5 driver (physics/PREREGISTRATION_STUDY5.md): realism stress test of study 4's long-gun approach layer.

  python tools/physics_study5.py smoke --root DIR [--config D,stage ...] [--factor all|F1|F2|F3|F4|Fall]   # 2 draws per class, scratch only
  python tools/physics_study5.py run [--factor all|F1|F2|F3|F4|Fall]    # needs results/physics/study4/partB.json (aborts cleanly if missing)
  python tools/physics_study5.py evaluate                              # per-factor deltas against study 4's identical-seed baseline

Configuration rule (prereg): per aperture (1 m, 2 m) the farthest detectable stage in study 4's partB.json -> answer (single look or
cumulative; ties go to the single look); no detectable stage -> the cumulative {25, 15, 8} stage. Read at run time, never hard-coded.
Real paths: cache/physics_study5/<run>/, results/physics/study5/, results/logs/physics_study5.log. smoke / reduced counts / --config
write only under --root. Study 1-4 files are only read.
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
    from . import physics_cuda_exact as pcx
    from . import physics_metal_exact as pm_exact
    from . import physics_model as m
    from . import physics_study4 as s4
    from . import physics_study4_geometry as geo
    from . import physics_study5_geometry as g5
    from . import physics_study5_metal as pm5
    from .uclm_baseline import auroc
except ImportError:
    import physics_cuda_exact as pcx
    import physics_metal_exact as pm_exact
    import physics_model as m
    import physics_study4 as s4
    import physics_study4_geometry as geo
    import physics_study5_geometry as g5
    import physics_study5_metal as pm5
    from uclm_baseline import auroc

_PM_METAL = pm_exact
_PM5_METAL = pm5


def set_backend(backend="auto"):
    """Select 'metal' (Apple MPS, kernel 'exact') or 'cuda' (NVIDIA CUDA, kernel 'cuda_exact'); 'auto' picks whichever is available."""
    global pm_exact, pm5
    if backend == "auto":
        backend = "metal" if _PM_METAL.available() else ("cuda" if pcx.available() else "metal")
    if backend == "metal":
        pm_exact, pm5 = _PM_METAL, _PM5_METAL
        s4.set_kernel(_PM_METAL)
    elif backend == "cuda":
        pm_exact, pm5 = pcx, pcx
        s4.set_kernel(pcx)
    else:
        raise ValueError(f"unknown backend {backend}")
    return backend

# ---- fixed by the preregistration -------------------------------------------------------------
APERTURES, RANGES = s4.APERTURES, s4.RANGES
N_TRAIN, N_TEST = s4.N_TRAIN, s4.N_TEST
RUNS = ("F1", "F2", "F3", "F4", "Fall")
FLAGS = {"F1": {"ground"}, "F2": {"gait", "motion"}, "F3": {"second"}, "F4": set(), "Fall": {"ground", "gait", "motion", "second"}}
BUDGET_H = 16.0                                   # prereg: projection above this -> F-all first, then F2, F1, F3, F4
ORDER_OVER_BUDGET = ("Fall", "F2", "F1", "F3", "F4")
ORDER_NORMAL = ("F1", "F2", "F3", "F4", "Fall")   # prereg silent below the budget: factor order, F-all last (ASSUMED)
CACHE_MAX_GB = 10.0
DELTA_AUROC, DELTA_FA = 0.03, 0.05                # "degrades"; also the seed-noise floor (study 4 addendum 2)
LONG_GUNS = geo.LONG_GUNS
SEED_ROOT = s4.SEED_ROOT                          # study 4's seed root: baseline draws identical
CLASSES_S5 = g5.CLASSES_S5

REAL = dict(cache=Path("cache/physics_study5"), out=Path("results/physics/study5"), log=Path("results/logs/physics_study5.log"))
STUDY4_DIR = Path("results/physics/study4")
STUDY4_CACHE = Path("cache/physics_study4")


class ConfigUnavailable(Exception):
    pass


def paths_for(root):
    if root is None:
        return dict(REAL)
    root = Path(root)
    return dict(cache=root / "cache", out=root / "results", log=root / "log.txt")


def run_classes(run):
    return CLASSES_S5 if run in ("F4", "Fall") else geo.CLASSES_B


def log(msg):
    s4.log(msg)


# ======================================================================================================
# Configuration rule (reads study 4's partB.json at run time)
# ======================================================================================================
def stage_ranges(stage):
    return [float(x) for x in stage.split("+")]


def resolve_configs(study4_dir=STUDY4_DIR):
    """Per aperture: the farthest detectable stage of study 4 (single look or cumulative; by the closest range of the stage's looks;
    ties go to the single look), else the cumulative {25, 15, 8} stage. Raises ConfigUnavailable if partB.json is missing or not a
    full-design result."""
    f = Path(study4_dir) / "partB.json"
    if not f.exists():
        raise ConfigUnavailable(f"{f} does not exist (study 4 Part B has not been evaluated)")
    r = json.loads(f.read_text())
    meta = r.get("meta", {})
    if meta.get("n_train") != N_TRAIN or meta.get("n_test") != N_TEST:
        raise ConfigUnavailable(f"{f} is not a full-design result (n_train/n_test = {meta.get('n_train')}/{meta.get('n_test')})")
    out = {}
    for ia, D in enumerate(APERTURES):
        ares = r[f"aperture_{D:g}"]
        cands = []
        for kind in ("single_look", "cumulative"):
            far = ares["answer"][kind]["farthest_detectable_stage"]
            if not str(far).startswith("not detectable"):
                cands.append((min(stage_ranges(far)), 0 if kind == "single_look" else 1, kind, far))
        if cands:
            _, _, kind, stage = sorted(cands, key=lambda c: (-c[0], c[1]))[0]
            why = "farthest detectable stage in study 4 " + ", ".join(f"{k}: {s}" for _, _, k, s in cands)
            fallback = False
        else:
            kind, stage, why, fallback = "cumulative", "25+15+8", "no detectable stage: cumulative {25, 15, 8}", True
        if kind == "cumulative" and "+" not in stage:
            kind = "single_look"                                   # cumulative {25} is the 25 m single look
        b = ares[kind][stage]["T1"]
        out[f"{D:g}"] = {"aperture": D, "ia": ia, "kind": kind, "stage": stage, "ranges": stage_ranges(stage), "rule": why,
                         "fallback_no_detectable_stage": fallback,
                         "baseline": {k: b[k] for k in ("auroc", "max_benign_false_alarm", "false_alarm_by_class", "detectable",
                                                        "test_sensitivity_at_val_threshold", "leakage_masked_auroc") if k in b}}
    return out


def parse_config_arg(s):
    """--config D,stage  (smoke only), e.g. '1,25' or '2,25+15+8'."""
    d, st = s.split(",")
    D = float(d)
    if D not in APERTURES:
        raise ValueError(f"aperture {D} not in {APERTURES}")
    rngs = stage_ranges(st)
    if any(r not in RANGES for r in rngs):
        raise ValueError(f"stage {st}: ranges must come from {RANGES}")
    kind = "cumulative" if len(rngs) > 1 else "single_look"
    return f"{D:g}", {"aperture": D, "ia": APERTURES.index(D), "kind": kind, "stage": st, "ranges": rngs, "rule": "smoke override",
                      "fallback_no_detectable_stage": False, "baseline": None}


def need_mask(cfgs):
    need = np.zeros((len(APERTURES), len(RANGES)), bool)
    for c in cfgs.values():
        for r in c["ranges"]:
            need[c["ia"], RANGES.index(r)] = True
    return need


# ======================================================================================================
# Forward model with the study-5 factors
# ======================================================================================================
def forward_s5(scene, cfg, meta):
    """Study-4 precise direct term + ground terms (F1) x residual motion error (F2). With neither in `meta` this is exactly
    physics_metal_exact.forward_metal."""
    data = pm_exact.forward_metal(scene, cfg)
    g = meta.get("ground")
    if g:
        data = (data + pm5.ground_forward_metal(scene, cfg, g)).astype(np.complex64)
    me = meta.get("motion_err")
    if me:
        data = (data * g5.motion_phase(cfg, me)).astype(np.complex64)
    return data


def sim_scene_s5(scene, meta, cfg):
    t0 = time.perf_counter()
    data = forward_s5(scene, cfg, meta)
    t1 = time.perf_counter()
    img = pm_exact.backproject_metal(data, cfg)
    return img, t1 - t0, time.perf_counter() - t1


class Ctx:
    """Configs, noise pools and class-independent noise references for the needed (aperture, look) pairs only."""

    def __init__(self, need, pool_n=s4.POOL_N):
        self.need, self.pool_n = need, pool_n
        self.cfg = [[s4.b_cfg(D, R) for R in RANGES] for D in APERTURES]
        self.snr = [[s4.b_snr(D, R) for R in RANGES] for D in APERTURES]
        self.pool = [[None] * len(RANGES) for _ in APERTURES]
        self.ref = [[None] * len(RANGES) for _ in APERTURES]
        self.pool_seconds = {}

    def build_pools(self):
        for ia, D in enumerate(APERTURES):
            for il, R in enumerate(RANGES):
                if self.need[ia, il] and self.pool[ia][il] is None:
                    t = time.time()
                    self.pool[ia][il] = s4.noise_pool_metal(self.cfg[ia][il], self.pool_n, 4000 + 10 * ia + il)   # study 4's pool seeds
                    self.pool_seconds[f"D{D:g}@{R:g}"] = time.time() - t
                    log(f"noise pool D={D:g} R={R:g}: {self.pool_n} images, {time.time() - t:.0f}s")

    def load_study4_refs(self, study4_cache, own_cache):
        """Real runs: the noise reference of study 4 (class-independent constants, addendum 1 item 2), read from its cache and copied
        into this study's cache with provenance, so factor runs have exactly study 4's absolute noise level."""
        own = Path(own_cache) / "noise_ref.json"
        src = Path(study4_cache) / "noise_ref.json"
        if own.exists():
            d = json.loads(own.read_text())
        else:
            if not src.exists():
                raise SystemExit(f"ABORT: study 4 noise reference {src} not found; refusing to invent a different noise level")
            d = json.loads(src.read_text())
            if d.get("kernel") not in ("exact", "cuda_exact"):
                raise SystemExit(f"ABORT: {src} was computed with kernel {d.get('kernel')}, study 5 uses '{s4.kernel_name()}'")
            d = {**d, "kernel": s4.kernel_name(), "copied_from": str(src)}
            s4.jdump(d, own)
        self.ref = d["ref"]

    def compute_refs(self, n_ref):
        """Smoke only: the same recipe as study 4's BCtx.build_refs with n_ref body-only scenes, for the needed pairs."""
        for ia, D in enumerate(APERTURES):
            for il, R in enumerate(RANGES):
                if not self.need[ia, il]:
                    continue
                vals = []
                for k in range(n_ref):
                    ss = np.random.SeedSequence([SEED_ROOT, 9, k]).spawn(2)
                    body_seed = int(ss[0].generate_state(1)[0])
                    yaw = np.random.default_rng(ss[1]).uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
                    scene, _ = geo.make_scene_b("none", self.cfg[ia][il], body_seed, 0, s4.MODES[0], yaw_deg=yaw)
                    img0, _, _ = s4.sim_scene(scene, self.cfg[ia][il])
                    vals.append(s4.ref_level(img0, self.cfg[ia][il])[0])
                self.ref[ia][il] = float(np.median(vals))


def simulate_draw(kind, mode, seed, ctx, with_empty, flags):
    """One draw: needed (aperture, look) pairs only; same seed streams as study 4's simulate_b_draw for body / object / noise / yaw,
    plus independent factor streams (g5.draw_factors)."""
    ss = np.random.SeedSequence(seed).spawn(4)
    body_seed, obj_seed, noise_seed, yaw_seed = (int(x.generate_state(1)[0]) for x in ss)
    ry = np.random.default_rng(yaw_seed)
    yaw = ry.uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
    jit = ry.uniform(-geo.YAW_LOOK_DEG, geo.YAW_LOOK_DEG, len(RANGES))
    perm = np.random.default_rng(noise_seed).permutation(ctx.pool_n)
    na, nl = len(APERTURES), len(RANGES)
    draws = g5.draw_factors(seed, nl)
    N = s4.N_OUT
    out = dict(L=np.zeros((na, nl, N, N), np.float16), med=np.zeros((na, nl), np.float32), timing=np.zeros((na, nl, 4)),
               nfac=np.zeros((na, nl), np.int32), diag=np.zeros((na, nl, 2)), yaw=np.array([yaw + jit[il] for il in range(nl)]),
               sim=ctx.need.copy())
    if with_empty:
        out.update(Le=np.zeros_like(out["L"]), med_e=np.zeros_like(out["med"]), mask=np.zeros((na, nl, N, N), bool))
    meta = {"coat_db": 0.0, "range_true": 0.0}
    for ia, D in enumerate(APERTURES):
        for il, R in enumerate(RANGES):
            if not ctx.need[ia, il]:
                continue
            cfg = ctx.cfg[ia][il]
            F = g5.look_factors(draws, il, flags)
            t0 = time.perf_counter()
            scene, meta = g5.make_scene_s5(kind, cfg, body_seed, obj_seed, mode, yaw_deg=out["yaw"][il], factors=F)
            img0, tf, tb = sim_scene_s5(scene, meta, cfg)
            box_med, med_all = s4.ref_level(img0, cfg)
            unit = ctx.pool[ia][il][perm[il]]
            scale = ctx.ref[ia][il] / 10 ** (ctx.snr[ia][il] / 20) / (np.sqrt(np.mean(np.abs(unit) ** 2)) + 1e-30)
            out["L"][ia, il], out["med"][ia, il] = s4.to_log(s4.resample(np.abs(img0 + scale * unit)))
            out["nfac"][ia, il] = len(scene[0]); out["diag"][ia, il] = (box_med, med_all)
            t_obj = time.perf_counter() - t0
            if with_empty:
                if kind != "none":
                    scene_e, _ = g5.make_scene_s5(kind, cfg, body_seed, obj_seed, mode, yaw_deg=out["yaw"][il], factors=F,
                                                  include_object=False)
                    img_e, tf2, tb2 = sim_scene_s5(scene_e, meta, cfg)            # same ground / motion error: only the object is removed
                    tf, tb = tf + tf2, tb + tb2
                    out["Le"][ia, il], out["med_e"][ia, il] = s4.to_log(s4.resample(np.abs(img_e + scale * unit)))
                    dil = min(m.C / s4.F_C * R / (2 * D), 0.3) + 2 * s4.REGION_HALF / (s4.N_OUT - 1)
                    out["mask"][ia, il] = s4.raster_mask(meta["footprint_xy"], dil)
                else:
                    out["Le"][ia, il], out["med_e"][ia, il] = out["L"][ia, il], out["med"][ia, il]
            out["timing"][ia, il] = (tf, tb, t_obj, time.perf_counter() - t0)
    out["coat_db"] = np.float32(meta.get("coat_db", 0.0)); out["range_true"] = np.float32(meta.get("range_true", 0.0))
    out["second_present"] = np.bool_(draws["second"] is not None and "second" in flags)
    return out


# ======================================================================================================
# Cache layout, checkpointed simulation
# ======================================================================================================
def part_path(cache, run, kind, split, st):
    return Path(cache) / run / "parts" / f"B__{kind}__{split}{st:03d}.npz"


def study4_reusable(run, kind, study4_cache, n_train, n_test):
    """F4 only: the eight study-4 classes are, by the plan, the identical draws; their cached study-4 images are used directly (read-only)
    when every block exists, was written by the 'exact' kernel and covers all apertures and looks."""
    if run != "F4" or study4_cache is None or kind not in geo.CLASSES_B:
        return False
    for split, st, _ in s4.block_list(n_train, n_test):
        p = s4.b_part(Path(study4_cache), kind, split, st)
        if not p.exists():
            return False
        if str(np.load(p)["kernel"]) != "exact":
            return False
    return True


def resolve_part(cache, run, kind, split, st, study4_cache, n_train, n_test):
    if study4_reusable(run, kind, study4_cache, n_train, n_test):
        return s4.b_part(Path(study4_cache), kind, split, st)
    return part_path(cache, run, kind, split, st)


def cache_gb(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9 if Path(path).exists() else 0.0


def check_cache_cap(cache):
    used = cache_gb(cache)
    if used > CACHE_MAX_GB:
        raise SystemExit(f"ABORT: study-5 cache is {used:.1f} GB (> {CACHE_MAX_GB:.0f} GB cap)")
    return used


def config_stamp(cfgs, run):
    return {"run": run, "flags": sorted(FLAGS[run]), "classes": list(run_classes(run)), "kernel": s4.kernel_name(),
            "configs": {k: {"stage": c["stage"], "kind": c["kind"], "ranges": c["ranges"]} for k, c in cfgs.items()}}


def stamp_cache(cache, run, cfgs):
    """Per-run config stamp: a resume under a different configuration, factor set or kernel aborts."""
    f = Path(cache) / run / "config.json"
    st = config_stamp(cfgs, run)
    if f.exists():
        old = json.loads(f.read_text())
        if old != st:
            raise SystemExit(f"ABORT: {f} was written for a different configuration:\n  stored {old}\n  now    {st}")
    else:
        s4.jdump(st, f)


def sim_classes(run, study4_cache, n_train, n_test):
    return [k for k in run_classes(run) if not study4_reusable(run, k, study4_cache, n_train, n_test)]


def run_factor(P, run, cfgs, ctx, n_train, n_test, study4_cache=None):
    cache = P["cache"]
    s4.check_disk(cache, f"before {run}")
    stamp_cache(cache, run, cfgs)
    flags = FLAGS[run]
    ctx.build_pools()
    t_all = time.time()
    for kind in run_classes(run):
        ci = CLASSES_S5.index(kind)
        free = s4.check_disk(cache, f"before {run} class {kind}")
        used = check_cache_cap(cache)
        if study4_reusable(run, kind, study4_cache, n_train, n_test):
            log(f"{run} {kind}: reusing study-4 cached images (identical draws, read-only)")
            continue
        modes = {s: s4.modes_for(ci, s, n) for s, n in (("train", n_train), ("test", n_test))}
        for split, st, en in s4.block_list(n_train, n_test):
            part = part_path(cache, run, kind, split, st)
            if part.exists():
                s4.check_kernel_resume(part)
                continue
            part.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time(); rows = []
            for i in range(st, en):
                rows.append(simulate_draw(kind, s4.MODES[modes[split][i]], s4.seed_for(4, ci, i, split), ctx, split == "test", flags))
                if (i - st + 1) % 25 == 0:
                    log(f"{run} {kind} {split} {i + 1}/{en} ({time.time() - t0:.0f}s)")
            stack = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
            tmp = part.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, mode=modes[split][st:en], index=np.arange(st, en), split=split, seconds=time.time() - t0,
                                kernel=s4.kernel_name(), **stack)
            tmp.rename(part)
            log(f"{run} {kind} {split}[{st}:{en}] done in {time.time() - t0:.0f}s (free disk {free:.0f} GB, cache {used:.1f} GB)")
    log(f"{run} simulation finished in {time.time() - t_all:.0f}s")


def run_complete(cache, run, n_train, n_test, study4_cache=None):
    return all(resolve_part(cache, run, k, s, st, study4_cache, n_train, n_test).exists()
               for k in run_classes(run) for s, st, _ in s4.block_list(n_train, n_test))


def load_run(cache, run, n_train, n_test, study4_cache=None):
    """All blocks of a run in class / split / draw order (study 4's load_b layout; arrays of unsimulated pairs are zero)."""
    cols = {k: [] for k in ("L", "med", "mode", "timing", "nfac", "diag", "yaw", "coat_db")}
    tcols = {k: [] for k in ("Le", "med_e", "mask")}
    opt = {"second_present": []}
    labels, splits = [], []
    for ci, kind in enumerate(run_classes(run)):
        for split, st, en in s4.block_list(n_train, n_test):
            d = np.load(resolve_part(cache, run, kind, split, st, study4_cache, n_train, n_test))
            for k in cols:
                cols[k].append(d[k])
            opt["second_present"].append(d["second_present"] if "second_present" in d.files else np.zeros(en - st, bool))
            if split == "test":
                for k in tcols:
                    tcols[k].append(d[k])
            labels += [ci] * (en - st); splits += [split] * (en - st)
    out = {k: np.concatenate(v) for k, v in {**cols, **tcols, **opt}.items()}
    out["labels"], out["splits"] = np.array(labels), np.array(splits)
    return out


# ======================================================================================================
# Cost projection and the 16 h rule
# ======================================================================================================
def timings_by_pair(d):
    """Mean seconds per object scene (incl. host work) and per matched-empty extra, per simulated (aperture, look) pair."""
    tm, lab, sp = d["timing"], d["labels"], d["splits"]
    ex = (lab != 0) & (sp == "test")
    obj = tm[..., 2].mean(axis=0)
    extra = (tm[ex][..., 3] - tm[ex][..., 2]).mean(axis=0) if ex.any() else np.zeros_like(obj)
    return obj, extra


def project_hours(obj, extra, need, n_sim_classes, n_obj_sim_classes, n_train=N_TRAIN, n_test=N_TEST):
    """Hours for the needed pairs: every draw costs one object scene per pair; test draws of object classes add a matched-empty scene."""
    n_draw = n_sim_classes * (n_train + n_test)
    n_empty = n_obj_sim_classes * n_test
    h = np.where(need, (obj * n_draw + extra * n_empty) / 3600.0, 0.0)
    return float(h.sum()), h


def n_sim(run, study4_cache=None, n_train=N_TRAIN, n_test=N_TEST):
    cl = sim_classes(run, study4_cache, n_train, n_test)
    return len(cl), len([k for k in cl if k != "none"])


def calibrate(ctx, run, cfgs, n_draws=2, study4_cache=None):
    """A few real draws (not stored) per run to measure seconds per scene for the projection that is printed before a real run."""
    need = need_mask(cfgs)
    kinds = [k for k in sim_classes(run, study4_cache, N_TRAIN, N_TEST) if k != "none"][:1] or ["rifle"]
    rows = []
    for i in range(n_draws):
        kind = kinds[0]
        ci = CLASSES_S5.index(kind)
        rows.append(simulate_draw(kind, s4.MODES[i % 3], s4.seed_for(4, ci, i, "test"), ctx, True, FLAGS[run]))
    tm = np.stack([r["timing"] for r in rows])
    obj = tm[..., 2].mean(axis=0)
    extra = (tm[..., 3] - tm[..., 2]).mean(axis=0)
    return obj, extra, need


def make_plan(proj_hours, budget=BUDGET_H):
    """Prereg rule. Total projection <= budget: every run, in ORDER_NORMAL. Above it: ORDER_OVER_BUDGET, greedy in that priority order
    within the budget; runs that do not fit are 'not run'."""
    total = sum(proj_hours.values())
    over = total > budget
    order = ORDER_OVER_BUDGET if over else ORDER_NORMAL
    used, plan = 0.0, []
    for r in order:
        h = proj_hours[r]
        if not over or used + h <= budget:
            plan.append({"run": r, "projected_hours": h, "status": "run"}); used += h
        else:
            plan.append({"run": r, "projected_hours": h, "status": "not run (16 h rule)"})
    return {"total_projected_hours": total, "budget_hours": budget, "over_budget": over, "order": list(order), "plan": plan}


# ======================================================================================================
# Evaluation (T1 only, at the configured stage; study-4 functions)
# ======================================================================================================
def look_scores(d, names, roles, ia, il, cache_file=None):
    if cache_file is not None and Path(cache_file).exists():
        z = np.load(cache_file)
        return {k: (z[f"{k}_val"], z[f"{k}_te"], z[f"{k}_tem"]) for k in ("image_L1", "image_L2")}
    te_rows = np.flatnonzero(d["splits"] == "test")
    L = d["L"][:, ia, il].astype(np.float32)
    F = s4.features_chunked(L)
    Lm_te = s4.masked_log(L[te_rows], d["med"][te_rows, ia, il], d["Le"][:, ia, il], d["med_e"][:, ia, il], d["mask"][:, ia, il])
    Fm_te = s4.features_chunked(Lm_te)
    y = np.isin(names, LONG_GUNS).astype(int)
    fit, val, te = roles == "fit", roles == "val", roles == "test"
    lr = s4.fit_logreg_logit(F[fit], y[fit]); cnn = s4.ensemble(s4.fit_cnn_logit, L[fit], y[fit])
    sc = {"image_L1": (lr(F[val]), lr(F[te]), lr(Fm_te)), "image_L2": (cnn(L[val]), cnn(L[te]), cnn(Lm_te))}
    if cache_file is not None:
        np.savez(cache_file, **{f"{k}_{n}": v for k, t in sc.items() for n, v in zip(("val", "te", "tem"), t)})
    return sc


def classify(base, r):
    """Prereg: 'breaks' = a detectable stage becomes not detectable; else 'degrades' if dAUROC <= -0.03 or d max FA >= +5 pp; else negligible."""
    dA = r["auroc"] - base["auroc"]
    dF = r["max_benign_false_alarm"] - base["max_benign_false_alarm"]
    if base.get("detectable") and not r["detectable"]:
        label = "breaks"
    elif dA <= -DELTA_AUROC or dF >= DELTA_FA:
        label = "degrades"
    else:
        label = "negligible"
    return {"label": label, "d_auroc": dA, "d_max_benign_false_alarm": dF, "improved_beyond_seed_noise": bool(dA >= DELTA_AUROC or dF <= -DELTA_FA),
            "baseline_detectable": bool(base.get("detectable")), "detectable_now": bool(r["detectable"])}


def evaluate_run(P, run, cfgs, n_train, n_test, d=None, study4_cache=None, smoke=False):
    """T1 at the configured stage per aperture. smoke=True only checks that the code runs and is finite; no metric is returned or written."""
    t_all = time.time()
    d = load_run(P["cache"], run, n_train, n_test, study4_cache) if d is None else d
    classes = run_classes(run)
    names = np.array(classes)[d["labels"]]
    roles = s4.split_roles(d["labels"], d["splits"], n_train)
    val_m, te_m = roles == "val", roles == "test"
    te_rows = np.flatnonzero(d["splits"] == "test")
    cd = Path(P["out"]) / "eval_cache"
    if not smoke:
        cd.mkdir(parents=True, exist_ok=True)
    y = np.isin(names, LONG_GUNS).astype(int)
    yv, yte, nte, mte = y[val_m], y[te_m], names[te_m], d["mode"][te_rows]
    res = {"run": run, "flags": sorted(FLAGS[run]), "classes": list(classes), "n_train": n_train, "n_test": n_test,
           "L2": f"mean of {len(s4.CNN_SEEDS)} CNN seeds {list(s4.CNN_SEEDS)} (study 4 addendum 2)", "apertures": {}}
    for key, c in cfgs.items():
        ia, D = c["ia"], c["aperture"]
        chosen = {}
        for r in c["ranges"]:
            il = RANGES.index(r)
            cf = None if smoke else cd / f"scores_{run}_D{D:g}_R{r:g}_T1_ens{len(s4.CNN_SEEDS)}.npz"
            sc = look_scores(d, names, roles, ia, il, cf)
            va1, va2 = auroc(sc["image_L1"][0], yv), auroc(sc["image_L2"][0], yv)
            chosen[r] = (sc["image_L2"] if va2 > va1 else sc["image_L1"], "image_L2" if va2 > va1 else "image_L1", va1, va2)
        fused = tuple(np.mean([chosen[r][0][j] for r in c["ranges"]], axis=0) for j in range(3))
        r_ = s4.stage_result(*fused, yv, yte, nte, mte, True)
        r_["learners_per_look"] = {f"{r:g}": {"learner": chosen[r][1], "val_auroc_L1": chosen[r][2], "val_auroc_L2": chosen[r][3]} for r in c["ranges"]}
        if smoke:
            assert np.isfinite(fused[1]).all() and np.isfinite(fused[2]).all()
            res["apertures"][key] = {"ok": True}
            continue
        entry = {"stage": c["stage"], "kind": c["kind"], "rule": c["rule"], "fallback_no_detectable_stage": c["fallback_no_detectable_stage"],
                 "result": r_}
        fa = r_["false_alarm_by_class"]
        entry["worst_benign_class"] = {"class": max(fa, key=fa.get), "false_alarm": max(fa.values())}
        if c.get("baseline"):
            b = c["baseline"]
            entry["baseline_study4"] = b
            entry["delta"] = classify(b, r_)
            bfa = b["false_alarm_by_class"]
            entry["baseline_worst_benign_class"] = {"class": max(bfa, key=bfa.get), "false_alarm": max(bfa.values())}
        res["apertures"][key] = entry
    res["seconds"] = time.time() - t_all
    if not smoke:
        s4.jdump(res, Path(P["out"]) / f"{run}.json")
    return res


def verdicts(results, cfgs):
    """Prereg overall verdict per aperture from F-all: robust (still detectable), fragile (detectable at baseline, not with F-all), not detectable."""
    out = {}
    for key, c in cfgs.items():
        base_det = bool(c["baseline"] and c["baseline"].get("detectable"))
        fa = results.get("Fall")
        if fa is None:
            out[key] = {"verdict": "F-all not run", "baseline_detectable": base_det}
            continue
        now = bool(fa["apertures"][key]["result"]["detectable"])
        v = "robust in simulation" if now and base_det else "fragile" if base_det and not now else "not detectable" if not now and not base_det \
            else "detectable with the factors but not at baseline (unexpected; reported as is)"
        out[key] = {"verdict": v, "baseline_detectable": base_det, "fall_detectable": now}
    return out


def summarize(P, cfgs, plan, n_train, n_test, study4_cache):
    results, status = {}, {}
    for run in RUNS:
        planned = None if plan is None else next((p for p in plan["plan"] if p["run"] == run), None)
        if planned is not None and planned["status"] != "run":
            status[run] = planned["status"]; continue
        if not run_complete(P["cache"], run, n_train, n_test, study4_cache):
            status[run] = "not run (cache incomplete)"; continue
        results[run] = evaluate_run(P, run, cfgs, n_train, n_test, study4_cache=study4_cache)
        status[run] = "evaluated"
    table = {}
    for run, r in results.items():
        table[run] = {}
        for key, e in r["apertures"].items():
            row = {"auroc": e["result"]["auroc"], "max_benign_false_alarm": e["result"]["max_benign_false_alarm"],
                   "detectable": e["result"]["detectable"], "worst_benign_class": e["worst_benign_class"]}
            if "delta" in e:
                row.update(e["delta"])
            table[run][key] = row
    summary = {"configs": {k: {x: c[x] for x in ("stage", "kind", "rule", "fallback_no_detectable_stage", "baseline")} for k, c in cfgs.items()},
               "run_status": status, "table": table, "overall_verdict": verdicts(results, cfgs),
               "seed_noise_note": "differences under 0.03 AUROC or 5 pp false alarms are not interpreted (study 4 addendum 2)",
               "limits": "simulation only: physical optics, flat smooth ground, coarse gait sampler, unmeasured object models; a robust result still needs measurements"}
    s4.jdump(summary, Path(P["out"]) / "study5.json")
    return summary


# ======================================================================================================
# Smoke (G2): shapes, timing, NaNs, projection. No metric is read, logged or written.
# ======================================================================================================
def smoke(P, cfgs, runs, n=2, n_ref=3, pool_n=8, reps=10):
    log(f"smoke: {n}+{n} draws per class, runs {list(runs)}, everything under {P['out'].parent}; no metric is logged or written")
    need = need_mask(cfgs)
    ctx = Ctx(need, pool_n=pool_n)
    t0 = time.time(); ctx.build_pools(); ctx.compute_refs(n_ref)
    log(f"smoke setup (pools {pool_n} images, {n_ref}-scene noise reference): {time.time() - t0:.0f}s")
    warm, wmeta = g5.make_scene_s5("rifle", ctx.cfg[0][0], 1, 2, s4.MODES[0], 0.0)
    for ia in range(len(APERTURES)):                         # shader compile cost excluded from timings
        for il in range(len(RANGES)):
            if need[ia, il]:
                sim_scene_s5(warm, {"ground": {"eps_r": 5.0, "y_ground": g5.GROUND_Y}}, ctx.cfg[ia][il])
                break
    rep = {"configs": {k: {x: c[x] for x in ("stage", "kind", "ranges")} for k, c in cfgs.items()}, "runs": {}}
    for run in runs:
        t0 = time.time()
        run_factor(P, run, cfgs, ctx, n, n, study4_cache=None)
        t_run = time.time() - t0
        d = load_run(P["cache"], run, n, n)
        for k, v in d.items():
            if v.dtype.kind == "f":
                assert np.isfinite(v).all(), f"non-finite values in {run} array {k}"
        nc = len(run_classes(run))
        assert d["L"].shape == (nc * 2 * n, len(APERTURES), len(RANGES), s4.N_OUT, s4.N_OUT) and d["L"].dtype == np.float16
        assert d["mask"].shape[0] == nc * n and d["Le"].shape == d["mask"].shape
        evaluate_run(P, run, cfgs, n * reps, n * reps, d=s4.tile_dataset(d, reps), smoke=True)      # code path only; nothing is read out
        obj, extra = timings_by_pair(d)
        per_pair = {f"D{D:g}@R{R:g}": {"object_scene_s": float(obj[ia, il]), "matched_empty_extra_s": float(extra[ia, il]),
                                        "forward_s": float(d["timing"][:, ia, il, 0].mean()), "backproject_s": float(d["timing"][:, ia, il, 1].mean()),
                                        "facets_mean": float(d["nfac"][:, ia, il].mean()), "n_pix": ctx.cfg[ia][il]["n_pix"],
                                        "n_elements": len(ctx.cfg[ia][il]["elements"])}
                    for ia, D in enumerate(APERTURES) for il, R in enumerate(RANGES) if need[ia, il]}
        ncs, nco = n_sim(run, None)
        proj = {}
        for label, stages in STAGE_OPTIONS.items():
            nd = np.zeros_like(need)
            for ia in range(len(APERTURES)):
                for r in stages:
                    nd[ia, RANGES.index(r)] = True
            if (nd & ~need).any():
                continue                                       # that stage needs a pair that was not smoke-simulated
            proj[label] = project_hours(obj, extra, nd, ncs, nco)[0]
        rep["runs"][run] = {"seconds_total": t_run, "classes": nc, "per_pair": per_pair,
                            "draws_with_second_person": int(d["second_present"].sum()),
                            "projected_hours_for_stage_option_both_apertures": proj,
                            "projection_basis": "smoke seconds per object scene x full draw count x simulated classes + matched-empty extra x 100 test draws x object classes"}
        log(f"smoke {run}: {t_run:.0f}s; projected hours by stage option " + ", ".join(f"{k}: {v:.1f}" for k, v in proj.items()))
    rep["pool_build_seconds"] = ctx.pool_seconds
    s4.jdump(rep, Path(P["out"]) / "smoke_report.json")
    return rep


STAGE_OPTIONS = {"single 25": (25.0,), "single 15": (15.0,), "single 8": (8.0,), "cumulative 25+15": (25.0, 15.0),
                 "cumulative 25+15+8": (25.0, 15.0, 8.0)}


# ======================================================================================================
def require_configs(study4_dir):
    try:
        return resolve_configs(study4_dir)
    except ConfigUnavailable as e:
        raise SystemExit(f"ABORT: the study-5 configuration rule cannot be applied: {e}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("smoke", "run", "evaluate"))
    ap.add_argument("--root", help="write cache/results/log under this directory (required for smoke, reduced counts and --config)")
    ap.add_argument("--factor", default="all", choices=("all",) + RUNS)
    ap.add_argument("--config", action="append", help="smoke only: D,stage (e.g. 1,25 or 2,25+15+8); repeat per aperture")
    ap.add_argument("--smoke-draws", type=int, default=2)
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--n-test", type=int, default=N_TEST)
    ap.add_argument("--study4-dir", default=str(STUDY4_DIR), help="where study 4's partB.json is read from")
    ap.add_argument("--study4-cache", default=str(STUDY4_CACHE), help="study 4 cache (noise reference, F4 image reuse), read-only")
    ap.add_argument("--no-reuse", action="store_true", help="F4: simulate the eight study-4 classes instead of reusing study 4's cached images")
    ap.add_argument("--backend", default="auto", choices=("auto", "metal", "cuda"), help="GPU backend: metal (exact) or cuda (cuda_exact)")
    a = ap.parse_args(argv)
    reduced = (a.n_train, a.n_test) != (N_TRAIN, N_TEST) or a.cmd == "smoke"
    if (reduced or a.config) and a.root is None:
        ap.error("--root is required for smoke, reduced draw counts or --config (real paths are only written by full runs)")
    if a.config and a.cmd != "smoke":
        ap.error("--config is only allowed with smoke (the real configuration comes from study 4's partB.json)")
    set_backend(a.backend)
    P = paths_for(a.root)
    s4._LOG["path"] = P["log"]
    study4_cache = None if a.root is not None else Path(a.study4_cache)
    reuse_cache = None if a.no_reuse else study4_cache
    if a.cmd == "smoke":
        if a.config:
            cfgs = dict(parse_config_arg(c) for c in a.config)
        else:
            cfgs = dict(parse_config_arg(f"{D:g},25+15+8") for D in APERTURES)
        runs = RUNS if a.factor == "all" else (a.factor,)
        log(f"study 5 smoke: cache {P['cache']}, out {P['out']}")
        smoke(P, cfgs, runs, a.smoke_draws)
        return
    cfgs = require_configs(a.study4_dir)                      # aborts cleanly if partB.json does not exist yet
    log(f"study 5 {a.cmd}: cache {P['cache']}, out {P['out']}, train/test {a.n_train}/{a.n_test}")
    for k, c in cfgs.items():
        log(f"aperture {k} m: stage {c['stage']} ({c['kind']}); {c['rule']}")
    s4.jdump({k: {x: v for x, v in c.items()} for k, c in cfgs.items()}, Path(P["out"]) / "configs.json")
    if a.cmd == "run":
        need = need_mask(cfgs)
        ctx = Ctx(need)
        ctx.load_study4_refs(a.study4_cache, Path(P["cache"]))
        ctx.build_pools()
        runs = RUNS if a.factor == "all" else (a.factor,)
        plan_f = Path(P["out"]) / "plan.json"
        if plan_f.exists():
            plan = json.loads(plan_f.read_text())
            log(f"resuming with the stored plan {plan_f}")
        else:
            proj = {}
            for r in RUNS:
                obj, extra, nd = calibrate(ctx, r, cfgs, study4_cache=reuse_cache)
                ncs, nco = n_sim(r, reuse_cache, a.n_train, a.n_test)
                proj[r] = project_hours(obj, extra, nd, ncs, nco, a.n_train, a.n_test)[0]
                log(f"projection {r}: {proj[r]:.2f} h ({ncs} classes simulated)")
            plan = make_plan(proj)
            plan["pool_seconds"] = ctx.pool_seconds
            s4.jdump(plan, plan_f)
        log(f"projected total {plan['total_projected_hours']:.1f} h (budget {plan['budget_hours']:.0f} h): "
            + ("OVER -> order " + " ".join(plan["order"]) if plan["over_budget"] else "within budget, order " + " ".join(plan["order"])))
        for p in plan["plan"]:
            log(f"  {p['run']}: {p['projected_hours']:.2f} h -> {p['status']}")
        t_start = time.time()
        for p in plan["plan"]:
            if p["run"] not in runs:
                continue
            if p["status"] != "run":
                log(f"{p['run']}: {p['status']} (reported as not run)")
                continue
            elapsed = (time.time() - t_start) / 3600
            if plan["over_budget"] and a.factor == "all" and elapsed + p["projected_hours"] > plan["budget_hours"]:
                log(f"{p['run']}: elapsed {elapsed:.1f} h + projected {p['projected_hours']:.1f} h exceeds {plan['budget_hours']:.0f} h: not run")
                continue
            run_factor(P, p["run"], cfgs, ctx, a.n_train, a.n_test, study4_cache=reuse_cache)
    elif a.cmd == "evaluate":
        plan_f = Path(P["out"]) / "plan.json"
        plan = json.loads(plan_f.read_text()) if plan_f.exists() else None
        summary = summarize(P, cfgs, plan, a.n_train, a.n_test, reuse_cache)
        log(f"run status: {summary['run_status']}")
        log(f"overall verdict per aperture: {summary['overall_verdict']}")


if __name__ == "__main__":
    main()
