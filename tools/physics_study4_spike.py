#!/usr/bin/env python3
"""Study-4 FEASIBILITY SPIKE: compute-cost benchmark for a long-gun standoff study (no classification).

Times object-free body scenes and single-cylinder scenes only (forward + back-projection) for effective
apertures D x R at 78 GHz / 4 GHz / 16 frequencies, using the production code paths. Writes
results/physics/study4_spike/cost.json. Timings are wall-clock on a SHARED Apple GPU.

Region: 0.7 m wide x 1.2 m tall (torso + rifle). The code only supports square scenes/images, so
  * "square"  = minimal square cover 1.2 x 1.2 m, run through the production make_config/make_scene/MPS paths;
  * "aniso"   = what a rectangular implementation would cost: same facet count (0.7 x 1.2 / step^2, x2 for
                the clothing layer), same pixel count (Nx*Ny) and the per-axis grating rule, timed on equal-count
                proxies (wall time depends only on the counts: facets x elements x freqs and pixels x elements x
                freqs).
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import physics_model as m
from tools import physics_objects3d as o3

F_C, BW, NF = 78e9, 4e9, 16
LAM = m.C / F_C
REG_W, REG_H = 0.7, 1.2
APERTURES = {"1.0x1.0": (1.0, 1.0), "2.0x2.0": (2.0, 2.0), "2.0x1.0": (2.0, 1.0)}
RANGES = (25.0, 15.0, 8.0)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "physics", "study4_spike")


def counts(R, Dx, Dy):
    """Element/pixel/facet counts for the production (square) and rectangular (aniso) layouts."""
    resx, resy = LAM * R / (2 * Dx), LAM * R / (2 * Dy)         # effective-aperture convention lambda R / (2 D)
    pitch = min(resx, resy) / 2                                  # square pixels (code requirement): finer axis
    n_sq = int(math.ceil(1.2 / pitch))
    cfg = m.make_config("s4", F_C, BW, R, ("sparse", Dx, Dy), n_freq=NF, scene_half=0.6, image_half=0.6, n_pix=n_sq)
    dmx = 0.8 * R * LAM / (2 * (REG_W / 2 + REG_W / 2)); dmy = 0.8 * R * LAM / (2 * (REG_H / 2 + REG_H / 2))
    nx = max(2, int(math.ceil(Dx / dmx)) + 1); ny = max(2, int(math.ceil(Dy / dmy)) + 1)
    nxa, nya = int(math.ceil(REG_W / (resx / 2))), int(math.ceil(REG_H / (resy / 2)))   # per-axis pixel pitch
    return dict(R=R, Dx=Dx, Dy=Dy, res_x_m=resx, res_y_m=resy, n_elem_square=len(cfg["elements"]),
                n_elem_aniso=nx * ny, n_pix_square=n_sq * n_sq, n_pix_aniso_perAxisPitch=nxa * nya,
                n_pix_aniso_squarePitch=int(math.ceil(REG_W / pitch)) * int(math.ceil(REG_H / pitch)),
                n_pix_side_square=n_sq, cfg=cfg, aniso_nx_ny=(nx, ny), aniso_pix_xy=(nxa, nya))


def body_facets(step):
    """Skin + clothing facet counts: square cover and 0.7 x 1.2 rectangle."""
    sq = (2 * int(round(0.6 / step))) ** 2
    ra = int(math.ceil(REG_W / step - 1e-9)) * int(math.ceil(REG_H / step - 1e-9))
    return dict(skin_square=sq, total_square=2 * sq, skin_rect=ra, total_rect=2 * ra)


def tmin(fn, reps_small=2, small_s=10.0):
    t = time.perf_counter(); out = fn(); dt = time.perf_counter() - t
    if dt < small_s:
        for _ in range(reps_small - 1):
            t = time.perf_counter(); out = fn(); dt = min(dt, time.perf_counter() - t)
    return dt, out


def time_scene(scene, cfg, backend="gpu", reps_small=2):
    if backend == "metal":
        from tools import physics_metal as pm
        f, b = pm.forward_metal, pm.backproject_metal
    else:
        f = m.forward_gpu if backend == "gpu" else m.forward_fast
        b = m.backproject_gpu if backend == "gpu" else m.backproject_fast
    t_f, d = tmin(lambda: f(scene, cfg), reps_small)
    t_b, _ = tmin(lambda: b(d, cfg), reps_small)
    return t_f, t_b


def aniso_proxy_cfg(c, step):
    """Equal-count proxy for the rectangular layout: scene sized to the same facet count, aniso elements, same pixel count."""
    nx, ny = c["aniso_nx_ny"]
    Dx, Dy = c["Dx"], c["Dy"]
    cfg = dict(c["cfg"])
    cfg["elements"] = m.planar_array(nx, ny, Dx / (nx - 1), Dy / (ny - 1))
    npix = int(round(math.sqrt(c["n_pix_aniso_perAxisPitch"])))
    cfg["n_pix"] = npix; cfg["scene_half"] = math.sqrt(REG_W * REG_H) / 2; cfg["grid"] = np.linspace(-0.3, 0.3, npix)
    return cfg


def run_metal():
    """Same grid as run(), timed with the prototype fused Metal kernels (tools/physics_metal.py)."""
    os.makedirs(OUT, exist_ok=True)
    res = {"meta": dict(note="prototype fused Metal kernels; Apple GPU shared with PID 86548",
                        date=time.strftime("%Y-%m-%d %H:%M")), "rows": []}
    w = counts(25.0, 1.0, 1.0); sc, _ = m.make_scene("none", w["cfg"], 1, 2); time_scene(sc, w["cfg"], "metal")
    for name, (Dx, Dy) in APERTURES.items():
        for R in RANGES:
            c = counts(R, Dx, Dy); cfg = c["cfg"]
            row = dict(aperture=name, R=R, n_elem_square=c["n_elem_square"], n_pix_square=c["n_pix_square"])
            for step in (0.01, 0.02):
                sc, _ = m.make_scene("none", cfg, 1, 2, params={"step": step})
                t_f, t_b = time_scene(sc, cfg, "metal", reps_small=3)
                row[f"square_step{step}"] = dict(t_fwd=t_f, t_bp=t_b, t_scene=t_f + t_b)
                pc = aniso_proxy_cfg(c, step)
                sc2, _ = m.make_scene("none", pc, 1, 2, params={"step": step})
                t_f, t_b = time_scene(sc2, pc, "metal", reps_small=3)
                row[f"aniso_step{step}"] = dict(t_fwd=t_f, t_bp=t_b, t_scene=t_f + t_b)
            cyl, _ = o3.cylinder_facets(0.01, 0.40, (0, 0, R), (0, 1, 0), F_C, toward=(0, 0, -1))
            t_f, t_b = time_scene(cyl, cfg, "metal", reps_small=3)
            row["cylinder_barrel_square"] = dict(t_fwd=t_f, t_bp=t_b, t_scene=t_f + t_b)
            res["rows"].append(row)
            print(f"[metal] {name} R={R}: " + " ".join(f"{k}={row[k]['t_scene']:.2f}s" for k in row if isinstance(row[k], dict)), flush=True)
    with open(os.path.join(OUT, "cost_metal.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    return res


def run_extra():
    """R = 10 m (all four layouts) and forward times with an exact(ish) back-face cull on the square cover, baseline backend.
    cull = keep facets with n_z < 0.3 (outward normal not facing away from the array; margin covers off-axis elements)."""
    os.makedirs(OUT, exist_ok=True)
    res = {"meta": dict(note="baseline torch-MPS; Apple GPU shared with PID 86548", date=time.strftime("%Y-%m-%d %H:%M")), "rows": []}
    for name, (Dx, Dy) in APERTURES.items():
        for R in (10.0, 25.0, 15.0, 8.0):
            c = counts(R, Dx, Dy); cfg = c["cfg"]
            row = dict(aperture=name, R=R, n_elem_square=c["n_elem_square"], n_elem_aniso=c["n_elem_aniso"],
                       n_pix_square=c["n_pix_square"], n_pix_aniso_perAxisPitch=c["n_pix_aniso_perAxisPitch"])
            for step in (0.01, 0.02):
                sc, _ = m.make_scene("none", cfg, 1, 2, params={"step": step})
                keep = sc[1][:, 2] < 0.3
                scc = [a[keep] for a in sc]
                full_data = None
                if R == 10.0:
                    t_f, t_b = time_scene(sc, cfg)
                    row[f"square_step{step}"] = dict(t_fwd=t_f, t_bp=t_b, t_scene=t_f + t_b)
                    pc = aniso_proxy_cfg(c, step)
                    sc2, _ = m.make_scene("none", pc, 1, 2, params={"step": step})
                    t_f, t_b = time_scene(sc2, pc)
                    row[f"aniso_step{step}"] = dict(t_fwd=t_f, t_bp=t_b, t_scene=t_f + t_b, n_fac_proxy=len(sc2[0]))
                t_f, _ = tmin(lambda: m.forward_gpu(scc, cfg))
                row[f"square_step{step}_cullfwd"] = dict(t_fwd=t_f, n_kept=int(keep.sum()), n_total=len(keep))
            res["rows"].append(row)
            print(f"[extra] {name} R={R}", {k: (round(v['t_fwd'], 2) if 't_fwd' in v else v) for k, v in row.items() if isinstance(v, dict)}, flush=True)
            with open(os.path.join(OUT, "cost_extra.json"), "w") as f:
                json.dump(res, f, indent=1, default=float)
    return res


def run(fast=False):
    os.makedirs(OUT, exist_ok=True)
    res = {"meta": dict(f_c=F_C, bw=BW, n_freq=NF, region=(REG_W, REG_H), date=time.strftime("%Y-%m-%d %H:%M"),
                        note="timings on an Apple GPU SHARED with another job (PID 86548, study 3)",
                        load_start=os.popen("ps -o %cpu= -p 86548").read().strip()), "rows": []}
    # warm-up (MPS kernel compilation)
    w = counts(25.0, 1.0, 1.0); sc, _ = m.make_scene("none", w["cfg"], 1, 2); time_scene(sc, w["cfg"])
    barrel, bmeta = o3.cylinder_facets(0.01, 0.40, (0, 0, 15.0), (0, 1, 0), F_C, toward=(0, 0, -1))
    for name, (Dx, Dy) in APERTURES.items():
        for R in RANGES:
            c = counts(R, Dx, Dy)
            cfg = c["cfg"]
            row = {k: v for k, v in c.items() if k != "cfg"}
            row["aperture"] = name
            row["facets"] = {str(s): body_facets(s) for s in (0.01, 0.02)}
            for step in (0.01, 0.02):
                sc, _ = m.make_scene("none", cfg, 1, 2, params={"step": step})
                assert len(sc[0]) == row["facets"][str(step)]["total_square"], (len(sc[0]), row["facets"])
                t_f, t_b = time_scene(sc, cfg)
                row[f"square_step{step}"] = dict(t_fwd=t_f, t_bp=t_b, t_scene=t_f + t_b)
                pc = aniso_proxy_cfg(c, step)
                sc2, _ = m.make_scene("none", pc, 1, 2, params={"step": step})
                t_f, t_b = time_scene(sc2, pc)
                row[f"aniso_step{step}"] = dict(t_fwd=t_f, t_bp=t_b, t_scene=t_f + t_b, n_fac_proxy=len(sc2[0]),
                                                n_elem=len(pc["elements"]), n_pix=pc["n_pix"] ** 2)
            # single cylinder (rifle barrel a=1 cm, L=0.4 m, sensor-facing strips only), square layout
            cyl, _ = o3.cylinder_facets(0.01, 0.40, (0, 0, R), (0, 1, 0), F_C, toward=(0, 0, -1))
            t_f, t_b = time_scene(cyl, cfg)
            row["cylinder_barrel_square"] = dict(t_fwd=t_f, t_bp=t_b, t_scene=t_f + t_b, n_facets=len(cyl[0]))
            if c["n_elem_square"] <= 4200 and not fast:     # CPU torch path (what forward_auto would pick for < 3000 elements)
                sc, _ = m.make_scene("none", cfg, 1, 2)
                t_f, t_b = time_scene(sc, cfg, "cpu")
                row["square_step0.01_cpu"] = dict(t_fwd=t_f, t_bp=t_b, t_scene=t_f + t_b)
            res["rows"].append(row)
            print(f"{name} R={R}: E={c['n_elem_square']} px={c['n_pix_square']} "
                  f"1cm {row['square_step0.01']['t_scene']:.1f}s 2cm {row['square_step0.02']['t_scene']:.1f}s "
                  f"aniso1cm {row['aniso_step0.01']['t_scene']:.1f}s aniso2cm {row['aniso_step0.02']['t_scene']:.1f}s "
                  f"cyl {row['cylinder_barrel_square']['t_scene']:.1f}s", flush=True)
            res["meta"]["load_end"] = os.popen("ps -o %cpu= -p 86548").read().strip()
            with open(os.path.join(OUT, "cost.json"), "w") as f:
                json.dump(res, f, indent=1, default=float)
    return res


# ---- Cost model fitted to the measurements, and study-size estimates ------------------------------
OBJ_FACETS = 2500          # assumed facets of a full rifle (barrel + receiver + stock, sensor-facing strips only)
HOST_S = 0.1               # per scene: scene generation, array conversion, image bookkeeping (CPU)


def fit_model(path=None):
    """ns per (facet, element) for forward (16 freq) and per (pixel, element) for back-projection, median over rows."""
    d = json.load(open(path or os.path.join(OUT, "cost.json")))
    f, b = [], []
    for r in d["rows"]:
        for step in ("0.01", "0.02"):
            q = r[f"square_step{step}"]
            f.append(q["t_fwd"] / (r["facets"][step]["total_square"] * r["n_elem_square"]))
            b.append(q["t_bp"] / (r["n_pix_square"] * r["n_elem_square"]))
            a = r[f"aniso_step{step}"]
            f.append(a["t_fwd"] / (a["n_fac_proxy"] * a["n_elem"])); b.append(a["t_bp"] / (a["n_pix"] * a["n_elem"]))
    f, b = np.array(f), np.array(b)
    return dict(fwd_ns=float(np.median(f) * 1e9), fwd_ns_range=(float(f.min() * 1e9), float(f.max() * 1e9)),
                bp_ns=float(np.median(b) * 1e9), bp_ns_range=(float(b.min() * 1e9), float(b.max() * 1e9)))


def _load(name):
    with open(os.path.join(OUT, name)) as f:
        return json.load(f)


def scene_time(aperture, R, step, layout, backend="base", cull=False):
    """Seconds for one body + rifle scene from MEASURED rows: forward scaled by (body + OBJ_FACETS)/body facets, + HOST_S.
    cull (base backend, square layout only) uses the measured forward time on the back-face-culled body."""
    key = f"{layout}_step{step}"
    if backend == "metal":
        row = [r for r in _load("cost_metal.json")["rows"] if r["aperture"] == aperture and r["R"] == R][0]
        q = row[key]; nb = body_facets(step)["total_square" if layout == "square" else "total_rect"]
        return q["t_bp"] + q["t_fwd"] * (nb + OBJ_FACETS) / nb + HOST_S
    rows = _load("cost.json")["rows"] + [r for r in _load("cost_extra.json")["rows"] if key in r]
    row = [r for r in rows if r["aperture"] == aperture and r["R"] == R and key in r][0]
    q = row[key]; nb = body_facets(step)["total_square" if layout == "square" else "total_rect"]
    if cull:
        ex = [r for r in _load("cost_extra.json")["rows"] if r["aperture"] == aperture and r["R"] == R][0][f"{key}_cullfwd"]
        return q["t_bp"] + ex["t_fwd"] * (ex["n_kept"] + OBJ_FACETS) / ex["n_kept"] + HOST_S
    return q["t_bp"] + q["t_fwd"] * (nb + OBJ_FACETS) / nb + HOST_S


def design_hours(apertures, ranges, step, layout, backend="base", cull=False, draws=3200):
    return draws * sum(scene_time(a, R, step, layout, backend, cull) for a in apertures for R in ranges) / 3600


if __name__ == "__main__":
    if "--model" in sys.argv:
        print(fit_model())
    elif "--metal" in sys.argv:
        run_metal()
    elif "--extra" in sys.argv:
        run_extra()
    else:
        run(fast="--fast" in sys.argv)
