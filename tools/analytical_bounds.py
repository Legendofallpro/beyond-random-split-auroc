#!/usr/bin/env python3
"""Deterministic analytical physics & queueing bounds for the CWD manuscript.

Computes exact closed-form scaling laws and operational capacity numbers for:
  1. Magnetic/inductive standoff decay (R^-3 passive field, R^-4 gradient, R^-6 active EMI/MPT voltage).
  2. Interferometric / synthetic-aperture passive radiometry fill-factor NETD penalty.
  3. Two-stage entrance tandem queueing capacity and Bayesian PPV vs false-alarm rate.

Outputs:
  results/physics/analytical_bounds_2026-11-26.json
  research/ANALYTICAL_BOUNDS_2026-11-26.md
"""
import argparse
import json
import math
from pathlib import Path

C = 299_792_458.0
ROOT = Path(__file__).resolve().parent.parent


def compute_magnetic_bounds(ref_radii=(0.45, 1.0), target_radii=(1.0, 2.0, 8.0, 15.0, 25.0)):
    """Compute passive magnetostatic (R^-3, R^-4) and active inductive MPT (R^-6) attenuation vs walk-through."""
    out = {}
    for r0 in ref_radii:
        rows = []
        for r in target_radii:
            ratio = r / r0
            b_atten = ratio ** 3
            grad_atten = ratio ** 4
            v_atten = ratio ** 6
            rows.append({
                "range_m": float(r),
                "radius_ratio": float(ratio),
                "passive_field_atten": float(b_atten),
                "passive_field_drop_db": float(-20.0 * math.log10(b_atten)),
                "passive_grad_atten": float(grad_atten),
                "passive_grad_drop_db": float(-20.0 * math.log10(grad_atten)),
                "active_emi_voltage_atten": float(v_atten),
                "active_emi_voltage_drop_db": float(-20.0 * math.log10(v_atten)),
                "required_tx_power_multiplier": float(v_atten ** 2),  # P_tx ~ I_tx^2 ~ (R/R0)^12
            })
        out[f"ref_{r0:g}m"] = rows
    return out


def compute_interferometric_bounds(
    d_m=1.0,
    freqs_ghz=(35.0, 94.0),
    ranges_m=(8.0, 15.0, 25.0),
    n_receivers=(100, 500, 1000),
    filled_netd_k=0.1,
):
    """Compute Nyquist receiver count (2D/lambda)^2 and thinned fill-factor NETD penalty."""
    out = {}
    for fg in freqs_ghz:
        lam = C / (fg * 1e9)
        n_nyq = (2.0 * d_m / lam) ** 2
        spots = {f"{r:g}m": float(lam * r / d_m) for r in ranges_m}
        thinning = []
        for n_rx in n_receivers:
            fill = min(1.0, n_rx / n_nyq)
            penalty = n_nyq / n_rx
            thinning.append({
                "n_receivers": int(n_rx),
                "fill_factor": float(fill),
                "fill_factor_pct": float(100.0 * fill),
                "netd_penalty_factor": float(penalty),
                "effective_netd_if_filled_0p1K": float(filled_netd_k * penalty),
            })
        out[f"{fg:g}GHz"] = {
            "aperture_m": float(d_m),
            "wavelength_mm": float(lam * 1e3),
            "nyquist_receivers": float(n_nyq),
            "diffraction_spot_m": spots,
            "thinning_sweep": thinning,
        }
    return out


def compute_queueing_and_ppv(
    n_entrants=600,
    window_min=20.0,
    mu1_pax_per_min=30.0,
    t_sec_list=(30.0, 45.0, 60.0),
    far_list=(0.01, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75),
    prevalences=(1e-4, 1e-3),
    tpr=0.90,
    s_fixed=2,
):
    """Compute tandem primary/secondary throughput, staffing requirements, and Bayesian PPV."""
    lam = n_entrants / window_min  # arrival rate (pax/min)
    t_primary_min = 1.0 / mu1_pax_per_min
    queue_by_tsec = {}
    for t_s in t_sec_list:
        t_sec_min = t_s / 60.0
        rows = []
        for p in far_list:
            theta_blocked = 1.0 / (t_primary_min + p * t_sec_min)
            s_req_exact = lam * p * t_sec_min
            s_req_ceil = max(1, math.ceil(s_req_exact))
            theta_decoupled_s2 = mu1_pax_per_min if p == 0.0 else min(mu1_pax_per_min, s_fixed / (p * t_sec_min))
            cleared_20m_s2 = min(float(n_entrants), theta_decoupled_s2 * window_min)
            queued_after_20m_s2 = max(0.0, n_entrants - cleared_20m_s2)
            p_max_s2 = min(1.0, s_fixed / (lam * t_sec_min))
            rows.append({
                "far": float(p),
                "blocked_throughput_pax_min": float(theta_blocked),
                "blocked_clear_time_min": float(n_entrants / theta_blocked),
                "required_secondary_officers_exact": float(s_req_exact),
                "required_secondary_officers_ceil": int(s_req_ceil),
                "decoupled_s2_throughput_pax_min": float(theta_decoupled_s2),
                "decoupled_s2_cleared_20min": float(cleared_20m_s2),
                "decoupled_s2_queued_outside_after_20min": float(queued_after_20m_s2),
                "max_viable_far_for_s2": float(p_max_s2),
            })
        queue_by_tsec[f"Tsec_{t_s:g}s"] = rows

    ppv_rows = []
    for pi in prevalences:
        for p in far_list:
            tp = pi * tpr
            fp = (1.0 - pi) * p
            ppv = tp / (tp + fp)
            fa_per_tp = fp / tp
            ppv_rows.append({
                "prevalence": float(pi),
                "tpr": float(tpr),
                "far": float(p),
                "ppv": float(ppv),
                "ppv_pct": float(100.0 * ppv),
                "false_alarms_per_true_threat": float(fa_per_tp),
            })

    return {
        "scenario": {
            "n_entrants": int(n_entrants),
            "window_min": float(window_min),
            "arrival_rate_pax_min": float(lam),
            "mu1_pax_per_min": float(mu1_pax_per_min),
            "s_fixed_secondary": int(s_fixed),
        },
        "queueing": queue_by_tsec,
        "bayesian_ppv": ppv_rows,
    }


def render_markdown(res):
    m045 = res["magnetic_inductive"]["ref_0.45m"]
    inter = res["interferometric_pmmw"]
    q45 = res["screening_operations"]["queueing"]["Tsec_45s"]
    ppv = [r for r in res["screening_operations"]["bayesian_ppv"] if abs(r["prevalence"] - 1e-4) < 1e-12]

    lines = [
        "# Analytical Physics & Screening Operations Bounds (2026-11-26)",
        "",
        "Generated deterministically by `tools/analytical_bounds.py` (`results/physics/analytical_bounds_2026-11-26.json`).",
        "",
        "## 1. Magnetic / Inductive Portal Standoff Decay (vs. 0.45 m Portal Half-Width)",
        "",
        "| Range R (m) | R / R_0 | Passive Field Attenuation (R^-3) | Field Drop (dB) | Active EMI Voltage Attenuation (R^-6) | Voltage Drop (dB) | Required TX Power Multiplier (R^12) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in m045:
        lines.append(
            f"| {r['range_m']:.0f} | {r['radius_ratio']:.2f} | {r['passive_field_atten']:.3g} | "
            f"{r['passive_field_drop_db']:.1f} | {r['active_emi_voltage_atten']:.3g} | "
            f"{r['active_emi_voltage_drop_db']:.1f} | {r['required_tx_power_multiplier']:.2e} |"
        )
    lines += [
        "",
        "At 8 m standoff, active inductive / magnetic polarizability tensor (MPT) return voltage drops by **3.15e7x (-150.0 dB)** relative to a 0.9 m walk-through portal (half-width 0.45 m), requiring **~9.9e14x** transmit power.",
        "",
        "## 2. Interferometric Synthetic-Aperture Passive Radiometry (D = 1.0 m, Filled NETD = 0.1 K)",
        "",
        "| Band | Nyquist Receivers (lambda/2) | 15 m Spot (m) | N = 100 Penalty (NETD) | N = 500 Penalty (NETD) | N = 1000 Penalty (NETD) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, d in inter.items():
        sw = {x["n_receivers"]: x for x in d["thinning_sweep"]}
        lines.append(
            f"| {k} | {d['nyquist_receivers']:,.0f} | {d['diffraction_spot_m']['15m']:.3f} | "
            f"{sw[100]['netd_penalty_factor']:.0f}x ({sw[100]['effective_netd_if_filled_0p1K']:.1f} K) | "
            f"{sw[500]['netd_penalty_factor']:.0f}x ({sw[500]['effective_netd_if_filled_0p1K']:.1f} K) | "
            f"{sw[1000]['netd_penalty_factor']:.0f}x ({sw[1000]['effective_netd_if_filled_0p1K']:.1f} K) |"
        )
    lines += [
        "",
        "## 3. Entrance Tandem Queueing (600 Entrants / 20 min = 30 pax/min, T_sec = 45 s) & PPV (pi = 10^-4, TPR = 0.90)",
        "",
        "| FAR p | Blocked Throughput (pax/min) | Blocked Clear Time (min) | Secondary Officers Needed (lambda * p * T_sec) | s=2 Throughput (pax/min) | s=2 Queued After 20 min | PPV (%) | FA per True Threat |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ppv_by_far = {r["far"]: r for r in ppv}
    for r in q45:
        pr = ppv_by_far[r["far"]]
        lines.append(
            f"| {r['far']:.0%} | {r['blocked_throughput_pax_min']:.2f} | {r['blocked_clear_time_min']:.1f} | "
            f"{r['required_secondary_officers_exact']:.2f} (ceil {r['required_secondary_officers_ceil']}) | "
            f"{r['decoupled_s2_throughput_pax_min']:.2f} | {r['decoupled_s2_queued_outside_after_20min']:.0f} | "
            f"{pr['ppv_pct']:.4f}% | {pr['false_alarms_per_true_threat']:,.0f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", default=str(ROOT / "results/physics/analytical_bounds_2026-11-26.json"))
    ap.add_argument("--out-md", default=str(ROOT / "research/ANALYTICAL_BOUNDS_2026-11-26.md"))
    a = ap.parse_args(argv)

    res = {
        "magnetic_inductive": compute_magnetic_bounds(),
        "interferometric_pmmw": compute_interferometric_bounds(),
        "screening_operations": compute_queueing_and_ppv(),
    }
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(res, indent=1) + "\n")
    Path(a.out_md).write_text(render_markdown(res))
    print(f"Wrote {a.out_json} and {a.out_md}")


if __name__ == "__main__":
    main()
