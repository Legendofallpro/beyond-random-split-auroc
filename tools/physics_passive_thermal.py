#!/usr/bin/env python3
"""Q4 passive-mmW radiometric contrast and Q5 thermal-IR transient (analytic; PREREGISTRATION.md).

Q4: a metal object reflects its surroundings (emissivity ~0); skin emits with eps = 1 - reflectance.
Behind clothing with one-way power transmission tau (clothing emission adds equally to both and
cancels in the difference):  dT = tau * eps_skin * (T_skin - T_illum).
Passive imaging is one-way, so cross-range resolution is lambda R / D (twice the active monostatic
value lambda R / (2D)).

Q5: lumped-capacitance warming of an object pressed against skin through fabric. ASSUMED parameters
are swept; the output is a time scale, not a detection rate.
"""
import json
import math
from pathlib import Path

try:
    from . import physics_model as m
except ImportError:
    import physics_model as m

NETD_K = {"10Hz": 3.0, "1Hz": 1.0}          # Williams & Vaidya, SPIE 5789 (2005): <3 K at 10 Hz, <1 K at 1 Hz
T_SKIN_K = 307.0                             # ASSUMED skin surface ~34 C
T_INDOOR_K = 295.0                           # ASSUMED room ~22 C (Owda's ambient hot load ~295 K)


def passive_contrast(tau, reflectance, t_skin=T_SKIN_K, t_illum=T_INDOOR_K):
    return tau * (1 - reflectance) * (t_skin - t_illum)


def passive_resolution(f_hz, range_m, aperture_m):
    return m.C / f_hz * range_m / aperture_m


def thermal_transient(mc_j_per_k, area_m2, h_in, h_out, t_skin_c=34.0, t_amb_c=22.0):
    """Object starts at ambient; returns (time constant s, equilibrium C, time to within 0.5 K of eq)."""
    tau = mc_j_per_k / ((h_in + h_out) * area_m2)
    t_eq = (h_in * t_skin_c + h_out * t_amb_c) / (h_in + h_out)
    dt0 = abs(t_eq - t_amb_c)
    t_half_k = tau * math.log(dt0 / 0.5) if dt0 > 0.5 else 0.0
    return tau, t_eq, t_half_k


def main():
    out = {"status": "ANALYTIC; ASSUMED temperatures/thermal parameters swept", "q4": [], "q4_resolution": [], "q5": []}
    for scene, t_illum in (("indoor_ambient_295K", 295.0), ("outdoor_illum_250K", 250.0), ("outdoor_illum_150K", 150.0)):
        for tau_db in (0.0, 1.5, 3.0):
            tau = 10 ** (-tau_db / 10)
            for label, refl in (("skin_mean", m.SKIN_REFLECTANCE_MEAN), ("skin_low_emissivity", 0.83),
                                ("skin_high_emissivity", 0.323)):
                dT = passive_contrast(tau, refl, T_SKIN_K, t_illum)
                out["q4"].append({"scene": scene, "cloth_one_way_loss_db": tau_db, "skin": label,
                                  "skin_emissivity": round(1 - refl, 3), "contrast_K": round(dT, 2),
                                  "contrast_to_NETD_10Hz": round(dT / NETD_K["10Hz"], 2),
                                  "contrast_to_NETD_1Hz": round(dT / NETD_K["1Hz"], 2)})
    for f in (94e9, 140e9, 350e9):
        for D in (0.3, 0.5, 1.0, 2.0):
            out["q4_resolution"].append({"f_GHz": f / 1e9, "aperture_m": D,
                                         **{f"res_at_{r}m_cm": round(100 * passive_resolution(f, r, D), 2) for r in (2, 5, 10, 15)}})
    for mc in (200.0, 480.0, 800.0):          # J/K: ~0.25-1 kg steel/polymer mix (ASSUMED)
        for h_in in (30.0, 100.0, 300.0):      # W/m2K through fabric (ASSUMED)
            tau, teq, t05 = thermal_transient(mc, 0.01, h_in, 10.0)
            out["q5"].append({"mc_J_per_K": mc, "h_in_W_m2K": h_in, "time_constant_min": round(tau / 60, 1),
                              "equilibrium_C": round(teq, 2), "minutes_to_within_0p5K": round(t05 / 60, 1)})
    p = Path("results/physics"); p.mkdir(parents=True, exist_ok=True)
    (p / "q4q5.json").write_text(json.dumps(out, indent=1))
    for r in out["q4"]:
        if r["skin"] == "skin_mean":
            print("Q4", r["scene"], r["cloth_one_way_loss_db"], r["contrast_K"], r["contrast_to_NETD_10Hz"], r["contrast_to_NETD_1Hz"])
    for r in out["q4_resolution"]:
        print("res", r)
    for r in out["q5"]:
        print("Q5", r)


if __name__ == "__main__":
    main()
