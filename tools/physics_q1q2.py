#!/usr/bin/env python3
"""Q1 link budget and Q2 specular-coverage tables (analytic). Writes results/physics/q1q2.json."""
import json
import math
from pathlib import Path

import numpy as np

try:
    from . import physics_model as m
    from .physics_configs import SYSTEMS, config, image_snr_db
except ImportError:
    import physics_model as m
    from physics_configs import SYSTEMS, config, image_snr_db

TARGETS = {  # face-on areas (m^2) of the modelled objects
    "handgun_side_face": 0.185 * 0.035 + 0.055 * 0.090,
    "phone_face": 0.150 * 0.072,
    "single_key": 0.06 * 0.02,
}


def specular_visible_fraction(aperture_m, range_m, f_hz, plate_len_m, tilt_sd_deg, n=200_000, seed=0):
    """Fraction of random plate orientations whose monostatic specular lobe hits the aperture.

    Plate normal tilt ~ isotropic Gaussian (sd per axis). Visible if, on both axes, the normal angle is
    within the aperture half-angle plus the plate's lobe half-width lambda/(2L) (first-null scale).
    """
    rng = np.random.default_rng(seed)
    lam = m.C / f_hz
    lobe = math.degrees(lam / (2 * plate_len_m))
    out = []
    for ap in aperture_m:
        half = math.degrees(math.atan(ap / (2 * range_m)))
        t = rng.normal(0, tilt_sd_deg, (n, 2))
        out.append(float(np.mean(np.all(np.abs(t) <= half + lobe, axis=1))))
    return out


def main():
    res = {"status": "ANALYTIC; ASSUMED gains/integration times flagged in physics_configs.py", "q1": [], "q2": []}
    for sid, s in SYSTEMS.items():
        fe, g, nrx, t = s["link"]
        p = m.FRONT_ENDS[fe]
        for r in s["ranges"]:
            cfg = config(sid, r)
            dx, dy, dr = m.resolution_cell(s["f"], r, *cfg["aperture_m"], s["bw"])
            row = {"system": sid, "range_m": r, "aperture_m": [round(a, 4) for a in cfg["aperture_m"]],
                   "cross_range_res_m": [round(dx, 4), round(dy, 4)], "range_res_m": round(dr, 4),
                   "skin_cell_snr_diffuse_db": round(image_snr_db(sid, r, cap=1e9), 1)}
            for name, a in TARGETS.items():
                row[f"{name}_specular_snr_db"] = round(m.fmcw_snr_db(p["pt_dbm"], g, g, s["f"], m.plate_rcs(a, s["f"]),
                                                                     r, nrx, t, p["nf_db"]), 1)
            gun_cells = TARGETS["handgun_side_face"] / (min(dx, 0.3) * min(dy, 0.3))
            row["resolution_cells_on_handgun"] = round(gun_cells, 2)
            res["q1"].append(row)
            for sd in (5.0, 10.0, 20.0):
                vis = specular_visible_fraction([max(cfg["aperture_m"])], r, s["f"], 0.15, sd)[0]
                res["q2"].append({"system": sid, "range_m": r, "tilt_sd_deg": sd,
                                  "phone_specular_visible_fraction": round(vis, 3)})
    out = Path("results/physics"); out.mkdir(parents=True, exist_ok=True)
    (out / "q1q2.json").write_text(json.dumps(res, indent=1))
    for row in res["q1"]:
        print(row["system"], row["range_m"], "res", row["cross_range_res_m"], "skinSNR", row["skin_cell_snr_diffuse_db"],
              "gunSNR", row["handgun_side_face_specular_snr_db"], "cells", row["resolution_cells_on_handgun"])
    for row in res["q2"]:
        if row["tilt_sd_deg"] == 10.0:
            print("Q2", row["system"], row["range_m"], row["phone_specular_visible_fraction"])


if __name__ == "__main__":
    main()
