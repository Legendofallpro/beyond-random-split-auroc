#!/usr/bin/env python3
"""Mac-to-Pod Verification Gate for the exact CUDA backend (Task C).

  python tools/physics_cuda_gate.py save-refs [--out results/physics/cuda_gate]
  python tools/physics_cuda_gate.py verify [--ref results/physics/cuda_gate] [--backend {auto,cuda,cpp,torch}]

1. `save-refs` (run on Mac): builds 12 deterministic seeded scenes spanning Study 4 (1 m & 2 m apertures at 25, 15, 8 m),
   Study 5 (ground-bounce single + double bounce), and Study 6 (oblique +-45 deg full-circle body + 9-slice 3-D depth),
   plus a reproduced mini Study-4 slice (D = 2 m, R = 15 m), saving float64 CPU and Apple Metal exact outputs into
   `results/physics/cuda_gate/mac_reference.npz`.
2. `verify` (the authorizing run is `--backend cuda` on an NVIDIA GPU, before Study 5 or Study 6): recomputes every
   scene and the mini Study-4 slice with `physics_cuda_exact` and gates on rel-L2 <= 1e-4 vs both the saved Mac
   references and float64 CPU. Aborts non-zero on any exceedance. A pass with `--backend cpp` or `--backend torch`
   on CPU sets `gate_pass` true and `authorizes_study_use` false: it checks the equations, and it does not
   authorize `--backend cuda`.
"""
import argparse
import json
from pathlib import Path

import numpy as np

try:
    from . import physics_cuda_exact as pcx
    from . import physics_metal_exact as pmx
    from . import physics_model as m
    from . import physics_study4 as s4
    from . import physics_study4_geometry as geo
    from . import physics_study5_geometry as g5
    from . import physics_study5_metal as pm5
    from . import physics_study6_geometry as g6
except ImportError:
    import physics_cuda_exact as pcx
    import physics_metal_exact as pmx
    import physics_model as m
    import physics_study4 as s4
    import physics_study4_geometry as geo
    import physics_study5_geometry as g5
    import physics_study5_metal as pm5
    import physics_study6_geometry as g6

DEFAULT_DIR = Path("results/physics/cuda_gate")
GATE_TOL = 1e-4
N_ELEM_SUB = 160
N_PIX_SUB = 12


def rel_err(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b)))


def study_use_authorized(dev, mode, gate_pass):
    """True only when verify ran on NVIDIA CUDA and met the tolerance.

    `cpu:cpp` and `cpu:torch` check the shared equations on the host. A passing host
    check does not authorize `--backend cuda` for Study 5 or Study 6.
    """
    return bool(gate_pass) and dev == "cuda" and mode == "cuda"


def gate_scene_specs():
    """12 deterministic seeded scenes covering Studies 4, 5, and 6."""
    return [
        # 0-5: Study 4 Part B scenes across apertures (1, 2 m), ranges (25, 15, 8 m), classes, and carry modes
        dict(id="s0_s4_rifle_D1_R25", study=4, D=1.0, R=25.0, kind="rifle", mode="front_vertical", yaw=-12.0, bseed=9001, oseed=9101),
        dict(id="s1_s4_shotgun_D1_R15", study=4, D=1.0, R=15.0, kind="shotgun", mode="front_diagonal", yaw=8.5, bseed=9002, oseed=9102),
        dict(id="s2_s4_crutch_D1_R8", study=4, D=1.0, R=8.0, kind="crutch", mode="side_leg", yaw=14.0, bseed=9003, oseed=9103),
        dict(id="s3_s4_umbrella_D2_R25", study=4, D=2.0, R=25.0, kind="umbrella", mode="front_diagonal", yaw=-6.0, bseed=9004, oseed=9104),
        dict(id="s4_s4_tripod_D2_R15", study=4, D=2.0, R=15.0, kind="tripod", mode="side_leg", yaw=11.0, bseed=9005, oseed=9105),
        dict(id="s5_s4_laptop_D2_R8", study=4, D=2.0, R=8.0, kind="laptop", mode="front_vertical", yaw=-4.5, bseed=9006, oseed=9106),
        # 6-8: Study 5 F1 ground-bounce scenes (eps_r 4.0, 5.2, 6.0)
        dict(id="s6_s5_ground_R25", study=5, D=2.0, R=25.0, kind="rifle", mode="front_diagonal", yaw=5.0, bseed=9007, oseed=9107, eps_r=4.0),
        dict(id="s7_s5_ground_R15", study=5, D=2.0, R=15.0, kind="shotgun", mode="side_leg", yaw=-9.0, bseed=9008, oseed=9108, eps_r=5.2),
        dict(id="s8_s5_ground_R8", study=5, D=1.0, R=8.0, kind="crutch", mode="front_vertical", yaw=7.0, bseed=9009, oseed=9109, eps_r=6.0),
        # 9-11: Study 6 oblique full-circle body (+45, -45 deg) and 9-slice 3-D depth
        dict(id="s9_s6_oblique_pos45_R15", study=6, D=2.0, R=15.0, kind="rifle", mode="front_vertical", yaw=45.0, bseed=9010, oseed=9110, full_body=True, slices=1),
        dict(id="s10_s6_oblique_neg45_R8", study=6, D=2.0, R=8.0, kind="umbrella", mode="side_leg", yaw=-45.0, bseed=9011, oseed=9111, full_body=True, slices=1),
        dict(id="s11_s6_depth9_R8", study=6, D=2.0, R=8.0, kind="rifle", mode="front_diagonal", yaw=6.0, bseed=9012, oseed=9112, full_body=False, slices=9),
    ]


def build_scene_and_cfg(sp, idx):
    """Build deterministic subsampled config and facet scene for gate spec `sp`."""
    cfg_full = s4.b_cfg(sp["D"], sp["R"])
    rng = np.random.default_rng(7000 + idx)
    el_idx = np.sort(rng.choice(len(cfg_full["elements"]), min(N_ELEM_SUB, len(cfg_full["elements"])), replace=False))
    cfg = dict(cfg_full)
    cfg["elements"] = cfg_full["elements"][el_idx]
    cfg["n_pix"] = N_PIX_SUB
    cfg["grid"] = np.linspace(-s4.REGION_HALF, s4.REGION_HALF, N_PIX_SUB)

    phi = g6.PHI_HALF_FULL if sp.get("full_body") else geo.PHI_HALF
    sc, meta = g6.make_scene_b6(sp["kind"], cfg, sp["bseed"], sp["oseed"], sp["mode"], yaw_deg=sp["yaw"], phi_half=phi)
    # Subsample facets by 3x so CPU float64 reference finishes in seconds while keeping ~5,000-10,000 facets
    sc_sub = [a[::3] for a in sc]
    return sc_sub, cfg, meta


def mini_study4_slice(fwd_fn, bp_fn):
    """Mini Study-4 slice (D = 2 m, R = 15 m, 4 classes x 2 draws) returning (L float16, med float32, diag float64)."""
    cfg_full = s4.b_cfg(2.0, 15.0)
    rng = np.random.default_rng(7500)
    el_idx = np.sort(rng.choice(len(cfg_full["elements"]), min(192, len(cfg_full["elements"])), replace=False))
    cfg = dict(cfg_full)
    cfg["elements"] = cfg_full["elements"][el_idx]
    cfg["n_pix"] = 24
    cfg["grid"] = np.linspace(-s4.REGION_HALF, s4.REGION_HALF, 24)
    snr_db = s4.b_snr(2.0, 15.0)

    # 2 unit noise images in pool
    rng_n = np.random.default_rng(4011)
    shape = (len(cfg["freqs"]), len(cfg["elements"]))
    pool = [bp_fn(((rng_n.normal(size=shape) + 1j * rng_n.normal(size=shape)) / np.sqrt(2)).astype(np.complex64), cfg) for _ in range(2)]

    # Reference level from 2 body-only scenes
    ref_vals = []
    for k in range(2):
        sc0, _ = geo.make_scene_b("none", cfg, 8000 + k, 0, geo.MODES[0], yaw_deg=0.0)
        sc0 = [a[::4] for a in sc0]
        img0 = bp_fn(fwd_fn(sc0, cfg), cfg)
        ref_vals.append(s4.ref_level(img0, cfg)[0])
    ref = float(np.median(ref_vals))

    Ls, meds, diags = [], [], []
    for ci, kind in enumerate(("none", "rifle", "umbrella", "crutch")):
        for i in range(2):
            seed = s4.seed_for(4, ci, i, "test")
            ss = np.random.SeedSequence(seed).spawn(4)
            bseed, oseed, nseed, yseed = (int(x.generate_state(1)[0]) for x in ss)
            yaw = np.random.default_rng(yseed).uniform(-geo.YAW_DRAW_DEG, geo.YAW_DRAW_DEG)
            sc, _ = geo.make_scene_b(kind, cfg, bseed, oseed, geo.MODES[(ci + i) % 3], yaw_deg=yaw)
            sc = [a[::4] for a in sc]
            img0 = bp_fn(fwd_fn(sc, cfg), cfg)
            box_med, med_all = s4.ref_level(img0, cfg)
            unit = pool[nseed % len(pool)]
            scale = ref / 10 ** (snr_db / 20) / (np.sqrt(np.mean(np.abs(unit) ** 2)) + 1e-30)
            L, med = s4.to_log(s4.resample(np.abs(img0 + scale * unit)))
            Ls.append(L)
            meds.append(med)
            diags.append((box_med, med_all))
    return np.stack(Ls), np.array(meds, np.float32), np.array(diags, np.float64)


def save_references(out_dir=DEFAULT_DIR, use_metal=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if use_metal is None:
        use_metal = pmx.available() and pm5.available()
    arrays = {}
    meta_rows = []
    specs = gate_scene_specs()
    for idx, sp in enumerate(specs):
        sc, cfg, _ = build_scene_and_cfg(sp, idx)
        fwd_cpu = m.forward(sc, cfg)
        fwd_ref = pmx.forward_metal(sc, cfg) if use_metal else pcx.forward_cuda(sc, cfg, device="cpu", mode="cpp" if pcx.cpp_cpu_available() else "torch")
        arrays[f"s{idx}_fwd_cpu64"] = fwd_cpu
        arrays[f"s{idx}_fwd_ref"] = fwd_ref

        if sp.get("slices", 1) > 1:
            offs = g6.depth_offsets()
            bp_cpu = g6.backproject_slices(fwd_cpu, cfg, lambda d, c, pix=None: m.backproject(d, c, pix=pix), offs)
            bp_fn = pmx.backproject_metal if use_metal else (lambda d, c, pix=None: pcx.backproject_cuda(d, c, pix=pix, device="cpu", mode="cpp" if pcx.cpp_cpu_available() else "torch"))
            bp_ref = g6.backproject_slices(fwd_ref, cfg, bp_fn, offs)
        else:
            bp_cpu = m.backproject(fwd_cpu, cfg)
            bp_ref = pmx.backproject_metal(fwd_ref, cfg) if use_metal else pcx.backproject_cuda(fwd_ref, cfg, device="cpu", mode="cpp" if pcx.cpp_cpu_available() else "torch")
        arrays[f"s{idx}_bp_cpu64"] = bp_cpu
        arrays[f"s{idx}_bp_ref"] = bp_ref

        if sp["study"] == 5:
            gr = {"eps_r": sp["eps_r"], "y_ground": g5.GROUND_Y}
            g_cpu = g5.ground_forward_cpu(sc, cfg, gr).astype(np.complex64)
            g_ref = pm5.ground_forward_metal(sc, cfg, gr) if use_metal else pcx.ground_forward_cuda(sc, cfg, gr, device="cpu", mode="cpp" if pcx.cpp_cpu_available() else "torch")
            arrays[f"s{idx}_gnd_cpu64"] = g_cpu
            arrays[f"s{idx}_gnd_ref"] = g_ref

        meta_rows.append({
            "index": idx,
            "id": sp["id"],
            "study": sp["study"],
            "n_facets": len(sc[0]),
            "n_elements": len(cfg["elements"]),
            "n_pix": cfg["n_pix"],
            "slices": sp.get("slices", 1),
            "fwd_ref_vs_cpu64": rel_err(fwd_ref, fwd_cpu),
            "bp_ref_vs_cpu64": rel_err(bp_ref, bp_cpu),
        })

    if use_metal:
        L_ref, med_ref, diag_ref = mini_study4_slice(pmx.forward_metal, pmx.backproject_metal)
    else:
        m_mode = "cpp" if pcx.cpp_cpu_available() else "torch"
        L_ref, med_ref, diag_ref = mini_study4_slice(
            lambda s, c: pcx.forward_cuda(s, c, device="cpu", mode=m_mode),
            lambda d, c, pix=None: pcx.backproject_cuda(d, c, pix=pix, device="cpu", mode=m_mode),
        )
    arrays["mini_s4_L"] = L_ref
    arrays["mini_s4_med"] = med_ref
    arrays["mini_s4_diag"] = diag_ref

    np.savez_compressed(out_dir / "mac_reference.npz", **arrays)
    meta = {
        "reference_backend": "apple_metal_exact" if use_metal else "host_cpp_exact",
        "gate_tolerance_rel_l2": GATE_TOL,
        "scenes": meta_rows,
    }
    s4.jdump(meta, out_dir / "mac_reference_meta.json")
    return meta


def verify_gate(ref_dir=DEFAULT_DIR, backend="auto", out_report=None):
    ref_dir = Path(ref_dir)
    npz_path = ref_dir / "mac_reference.npz"
    if not npz_path.exists():
        raise SystemExit(f"ABORT: reference file {npz_path} not found")
    ref = np.load(npz_path)

    if backend == "auto":
        if pcx.available():
            dev, mode = "cuda", "cuda"
        elif pcx.cpp_cpu_available():
            dev, mode = "cpu", "cpp"
        else:
            dev, mode = "cpu", "torch"
    elif backend == "cuda":
        if not pcx.available():
            raise SystemExit("ABORT: --backend cuda requested, but torch.cuda.is_available() is False")
        dev, mode = "cuda", "cuda"
    elif backend == "cpp":
        dev, mode = "cpu", "cpp"
    elif backend == "torch":
        dev = "cuda" if pcx.available() else "cpu"
        mode = "torch"
    else:
        raise ValueError(backend)

    fwd_fn = lambda s, c: pcx.forward_cuda(s, c, device=dev, mode=mode)
    bp_fn = lambda d, c, pix=None: pcx.backproject_cuda(d, c, pix=pix, device=dev, mode=mode)
    gnd_fn = lambda s, c, g: pcx.ground_forward_cuda(s, c, g, device=dev, mode=mode)

    specs = gate_scene_specs()
    scene_reports = []
    max_err = {
        "forward_vs_ref": 0.0, "forward_vs_cpu64": 0.0,
        "backproject_vs_ref": 0.0, "backproject_vs_cpu64": 0.0,
        "ground_vs_ref": 0.0, "ground_vs_cpu64": 0.0,
    }

    for idx, sp in enumerate(specs):
        sc, cfg, _ = build_scene_and_cfg(sp, idx)
        got_f = fwd_fn(sc, cfg)
        ef_ref = rel_err(got_f, ref[f"s{idx}_fwd_ref"])
        ef_cpu = rel_err(got_f, ref[f"s{idx}_fwd_cpu64"])
        max_err["forward_vs_ref"] = max(max_err["forward_vs_ref"], ef_ref)
        max_err["forward_vs_cpu64"] = max(max_err["forward_vs_cpu64"], ef_cpu)

        if sp.get("slices", 1) > 1:
            got_b = g6.backproject_slices(got_f, cfg, bp_fn, g6.depth_offsets())
        else:
            got_b = bp_fn(got_f, cfg)
        eb_ref = rel_err(got_b, ref[f"s{idx}_bp_ref"])
        eb_cpu = rel_err(got_b, ref[f"s{idx}_bp_cpu64"])
        max_err["backproject_vs_ref"] = max(max_err["backproject_vs_ref"], eb_ref)
        max_err["backproject_vs_cpu64"] = max(max_err["backproject_vs_cpu64"], eb_cpu)

        row = {"id": sp["id"], "fwd_vs_ref": ef_ref, "fwd_vs_cpu64": ef_cpu, "bp_vs_ref": eb_ref, "bp_vs_cpu64": eb_cpu}
        if sp["study"] == 5:
            gr = {"eps_r": sp["eps_r"], "y_ground": g5.GROUND_Y}
            got_g = gnd_fn(sc, cfg, gr)
            eg_ref = rel_err(got_g, ref[f"s{idx}_gnd_ref"])
            eg_cpu = rel_err(got_g, ref[f"s{idx}_gnd_cpu64"])
            max_err["ground_vs_ref"] = max(max_err["ground_vs_ref"], eg_ref)
            max_err["ground_vs_cpu64"] = max(max_err["ground_vs_cpu64"], eg_cpu)
            row.update(gnd_vs_ref=eg_ref, gnd_vs_cpu64=eg_cpu)
        scene_reports.append(row)

    L_got, med_got, diag_got = mini_study4_slice(fwd_fn, bp_fn)
    diag_err = rel_err(diag_got, ref["mini_s4_diag"])
    med_err = rel_err(med_got, ref["mini_s4_med"])
    L_max_abs = float(np.max(np.abs(L_got.astype(np.float32) - ref["mini_s4_L"].astype(np.float32))))

    passed = (
        all(v <= GATE_TOL for v in max_err.values())
        and diag_err <= GATE_TOL
        and med_err <= GATE_TOL
        and L_max_abs <= 2e-3
    )
    rep = {
        "backend_tested": f"{dev}:{mode}",
        "tolerance_rel_l2": GATE_TOL,
        "max_rel_l2": max_err,
        "mini_study4_slice": {
            "diag_rel_l2": diag_err,
            "med_rel_l2": med_err,
            "L_float16_max_abs_diff": L_max_abs,
        },
        "gate_pass": bool(passed),
        "authorizes_study_use": study_use_authorized(dev, mode, passed),
        "scenes": scene_reports,
    }
    if out_report is not None:
        s4.jdump(rep, out_report)
    if not passed:
        raise SystemExit(f"ABORT: CUDA gate failed: max_rel_l2={max_err}, mini_study4={rep['mini_study4_slice']}")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("save-refs", "verify"))
    ap.add_argument("--out", default=str(DEFAULT_DIR), help="directory for mac_reference.npz")
    ap.add_argument("--ref", default=str(DEFAULT_DIR), help="directory containing mac_reference.npz")
    ap.add_argument("--backend", default="auto", choices=("auto", "cuda", "cpp", "torch"))
    a = ap.parse_args(argv)
    if a.cmd == "save-refs":
        meta = save_references(Path(a.out))
        print(f"Saved Mac references ({meta['reference_backend']}) to {a.out}/mac_reference.npz")
    else:
        out_f = Path(a.ref) / "pod_gate_report.json"
        rep = verify_gate(Path(a.ref), backend=a.backend, out_report=out_f)
        nums = f"max rel-L2 = {rep['max_rel_l2']}, mini-S4 diag rel-L2 = {rep['mini_study4_slice']['diag_rel_l2']:.2e}"
        if rep["authorizes_study_use"]:
            print(f"Gate PASS ({rep['backend_tested']}): {nums}. authorizes_study_use=true")
        else:
            print(
                f"MATH CHECK PASS ({rep['backend_tested']}): {nums}. "
                "authorizes_study_use=false. Run `verify --backend cuda` on an NVIDIA GPU before any study uses --backend cuda."
            )


if __name__ == "__main__":
    main()
