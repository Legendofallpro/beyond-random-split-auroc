#!/usr/bin/env python3
"""Idealized diffraction-limited cross-range numbers (lambda*R/D) used in SENSING_ARCHITECTURES.md.

Ideal far-field point-target geometry only; ignores near-field focusing, SNR, multipath,
clothing loss and object aspect. Not a recognition-accuracy estimate.
"""
import json
C = 299_792_458.0

def cross_range(f_hz, r_m, aperture_m): return C / f_hz * r_m / aperture_m
def aperture_needed(f_hz, r_m, res_m): return C / f_hz * r_m / res_m

def table():
    gao_d = 42.5 * C / 77e9
    rows = {"gao_77ghz_aperture_m": gao_d, "cross_range_m": {}, "aperture_needed_m": {}}
    for r in (0.5, 1, 2, 3, 6, 15):
        rows["cross_range_m"][str(r)] = {"gao_77ghz_cascade": cross_range(77e9, r, gao_d),
                                          "compact_60ghz_3rx_1p5lambda": cross_range(60e9, r, 1.5 * C / 60e9)}
    for f in (77e9, 140e9, 340e9):
        for res in (0.05, 0.02):
            for r in (2, 15):
                rows["aperture_needed_m"][f"{f/1e9:g}GHz_{res}m_at_{r}m"] = aperture_needed(f, r, res)
    return rows

if __name__ == "__main__":
    print(json.dumps(table(), indent=2))
