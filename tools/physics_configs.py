#!/usr/bin/env python3
"""Front-end configurations and link-budget parameters for the physics study (PREREGISTRATION.md).

Datasheet values come from tools/physics_model.FRONT_ENDS. Values marked ASSUMED have no primary
source here (antenna element gain, active integration time for hypothetical arrays).
"""
try:
    from . import physics_model as m
except ImportError:
    import physics_model as m

C = m.C
HALF = lambda f: C / f / 2

# link: (front_end, element gain dBi [ASSUMED], N_rx, active integration time s, note)
SYSTEMS = {
    "A1": dict(f=60e9, bw=4e9, ap=lambda f: (3, 1, HALF(f), HALF(f)), link=("BGT60TR13C", 6.0, 3, 5e-3),
               desc="Compact 60 GHz 1Tx/3Rx (BGT60-class)", ranges=(0.5, 1, 2, 3)),
    "A2": dict(f=62e9, bw=4e9, ap=lambda f: (8, 2, HALF(f), HALF(f)), link=("IWR6843", 7.0, 4, 10e-3),
               desc="60 GHz 3Tx/4Rx (IWR6843-class)", ranges=(0.5, 1, 2, 3)),
    "A3": dict(f=78e9, bw=4e9, ap=lambda f: (86, 7, HALF(f), HALF(f)), link=("AWR2243", 10.0, 16, 61 * 12 * 45e-6),
               desc="77 GHz 12Tx/16Rx cascade (MMWCAS-class; Gao config timing)", ranges=(0.5, 1, 2, 3)),
    "B1": dict(f=78e9, bw=4e9, ap=lambda f: ("sparse", 0.4, 0.4), link=("AWR2243", 10.0, 64, 50e-3),
               desc="Walk-through 0.4 x 0.4 m planar panel (hypothetical 64-Rx MIMO)", ranges=(0.5, 1)),
}
for f in (78e9, 140e9):
    for D in (0.5, 1.0, 2.0):
        SYSTEMS[f"C1_{int(f/1e9)}G_D{D:g}"] = dict(
            f=f, bw=4e9, ap=(lambda D: (lambda f: ("sparse", D, D)))(D), link=("AWR2243", 15.0, 64, 100e-3),
            desc=f"Standoff {D:g} m square aperture at {f/1e9:g} GHz (hypothetical 64-Rx MIMO; 140 GHz uses "
                 "77 GHz-class Tx/NF as an optimistic placeholder)", ranges=(5, 10, 15))


def config(sid, range_m, n_freq=16):
    s = SYSTEMS[sid]
    return m.make_config(f"{sid}@{range_m:g}m", s["f"], s["bw"], range_m, s["ap"](s["f"]), n_freq=n_freq)


def all_runs():
    return [(sid, r) for sid, s in SYSTEMS.items() for r in s["ranges"]]


def image_snr_db(sid, range_m, cap=60.0):
    """Diffuse-bound SNR of one skin resolution cell (conservative), used to set simulated noise."""
    s = SYSTEMS[sid]
    fe, g, nrx, t = s["link"]
    cfg = config(sid, range_m)
    dx, dy, _ = m.resolution_cell(s["f"], range_m, *cfg["aperture_m"], s["bw"])
    area = min(dx, 0.3) * min(dy, 0.3)
    sigma = m.SKIN_REFLECTANCE_MEAN * m.DIFFUSE_SIGMA0 * area
    p = m.FRONT_ENDS[fe]
    return min(cap, m.fmcw_snr_db(p["pt_dbm"], g, g, s["f"], sigma, range_m, nrx, t, p["nf_db"]))
